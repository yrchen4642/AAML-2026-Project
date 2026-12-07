`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// npu_axi_rd：AXI4 burst 讀取引擎
//
// 從 word 對齊的位址開始讀 nwords 個 32-bit word，
// 每收到一個 beat 就經由 wr_en / wr_idx / wr_data 寫進 buffer
// （wr_idx = 從起點算起第幾個 word）。
//
// 整段讀取會切成多個合法的 INCR burst：
//   * 每個 burst 最多 256 beats（ARLEN 上限）
//   * 不跨 4KB 邊界
//   * 位址必須在 0x6000_0000..0x67ff_ffff
//     （burst 不跨 4KB，而 0x6800_0000 剛好 4KB 對齊，所以只檢查起始位址就夠）
// 同一時間只會有一個 burst 在進行。
//
// 錯誤處理（err 和 done 同一拍有效）：
//   err[0] RLAST 太早出現：第 B 個 beat 之前就 RLAST -> 直接結束
//   err[1] 少了 RLAST    ：第 B 個 beat 沒有 RLAST -> 停止寫入，一直收到 RLAST 才結束
//   err[2] RRESP 不是 OKAY：停止寫入，等這個 burst 的 RLAST 才結束
//   err[3] 位址不合法    ：不送 AR，直接結束
//////////////////////////////////////////////////////////////////////////////////
module npu_axi_rd #(
    parameter IDX_W = 16                // word 數 / index 的位寬（至少 9）
) (
    input                  clk,
    input                  rst_n,

    // 命令
    input                  start,       // 一拍 pulse，只在 idle 時接受
    input      [31:0]      addr,        // 起始位址（忽略 [1:0]）
    input      [IDX_W-1:0] nwords,      // 要讀幾個 word，0 = 不用讀
    output reg             done,        // 讀完時一拍 pulse
    output reg [3:0]       err,         // 見上方說明，和 done 同拍有效

    // 寫進 buffer（每個 beat 一個 word）
    output                 wr_en,
    output     [IDX_W-1:0] wr_idx,
    output     [31:0]      wr_data,

    // AXI4 AR / R channel
    output reg [31:0]      araddr,
    output reg [7:0]       arlen,
    output reg             arvalid,
    input                  arready,
    input      [31:0]      rdata,
    input      [1:0]       rresp,
    input                  rlast,
    input                  rvalid,
    output                 rready
);
    localparam S_IDLE  = 3'd0;  // 等 start
    localparam S_PREP  = 3'd1;  // 算下一個 burst 長度、檢查位址
    localparam S_ADDR  = 3'd2;  // ARVALID 拉高，等 ARREADY
    localparam S_DATA  = 3'd3;  // 收這個 burst 的 beat
    localparam S_DRAIN = 3'd4;  // 少了 RLAST：丟掉資料直到 RLAST

    reg [2:0]       state;
    reg [31:0]      cur_addr;   // 下一個 burst 的位址
    reg [IDX_W-1:0] remaining;  // 還沒發出請求的 word 數
    reg [IDX_W-1:0] idx;        // 下一個要寫的 word index
    reg [8:0]       burst_len;  // 目前 burst 的 beat 數（1..256）
    reg [7:0]       beat;       // 目前 burst 已收到幾個 beat
    reg             bad_resp;   // 這個 burst 出現過非 OKAY 的 beat

    // ---- 下一個 burst 長度 = min(剩下的 word, 到 4KB 邊界的 word, 256) ----
    wire [10:0] to_4k  = 11'd1024 - {1'b0, cur_addr[11:2]};      // 1..1024
    wire [8:0]  max_b  = (to_4k >= 11'd256) ? 9'd256 : to_4k[8:0];
    wire [8:0]  blen   = (remaining >= {{(IDX_W-9){1'b0}}, max_b}) ?
                         max_b : remaining[8:0];
    wire        addr_ok = (cur_addr[31:27] == 5'b01100);         // 0x60..0x67

    // ---- R channel ----
    assign rready = (state == S_DATA) || (state == S_DRAIN);
    wire   beat_hs  = (state == S_DATA) && rvalid;               // 這時 rready 一定是 1
    wire   last_exp = ({1'b0, beat} == burst_len - 9'd1);        // 這是第 B 個 beat
    wire   resp_bad = (rresp != 2'b00);

    assign wr_en   = beat_hs && !resp_bad && !bad_resp;
    assign wr_idx  = idx;
    assign wr_data = rdata;                                      // little-endian

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            done      <= 1'b0;
            err       <= 4'd0;
            araddr    <= 32'd0;
            arlen     <= 8'd0;
            arvalid   <= 1'b0;
            cur_addr  <= 32'd0;
            remaining <= {IDX_W{1'b0}};
            idx       <= {IDX_W{1'b0}};
            burst_len <= 9'd0;
            beat      <= 8'd0;
            bad_resp  <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        cur_addr  <= {addr[31:2], 2'b00};
                        remaining <= nwords;
                        idx       <= {IDX_W{1'b0}};
                        err       <= 4'd0;
                        state     <= S_PREP;
                    end
                end

                S_PREP: begin
                    if (remaining == {IDX_W{1'b0}}) begin
                        done  <= 1'b1;                 // 沒有（剩下）要讀的
                        state <= S_IDLE;
                    end else if (!addr_ok) begin
                        err[3] <= 1'b1;                // 不合法的位址絕不送 AR
                        done   <= 1'b1;
                        state  <= S_IDLE;
                    end else begin
                        araddr    <= cur_addr;
                        arlen     <= blen[7:0] - 8'd1; // ARLEN = B - 1
                        arvalid   <= 1'b1;
                        burst_len <= blen;
                        beat      <= 8'd0;
                        bad_resp  <= 1'b0;
                        state     <= S_ADDR;
                    end
                end

                S_ADDR: begin
                    // handshake 完成前 ARADDR / ARLEN 保持不變
                    if (arready) begin
                        arvalid <= 1'b0;
                        state   <= S_DATA;
                    end
                end

                S_DATA: begin
                    if (rvalid) begin
                        beat <= beat + 8'd1;
                        idx  <= idx + {{(IDX_W-1){1'b0}}, 1'b1};
                        if (resp_bad) begin
                            bad_resp <= 1'b1;
                            err[2]   <= 1'b1;
                        end

                        if (rlast && !last_exp) begin
                            err[0] <= 1'b1;            // RLAST 太早
                            done   <= 1'b1;
                            state  <= S_IDLE;
                        end else if (last_exp && !rlast) begin
                            err[1] <= 1'b1;            // 少了 RLAST
                            state  <= S_DRAIN;
                        end else if (last_exp) begin   // 第 B 個 beat 且有 RLAST
                            cur_addr  <= cur_addr + {21'd0, burst_len, 2'b00};
                            remaining <= remaining - {{(IDX_W-9){1'b0}}, burst_len};
                            if (bad_resp || resp_bad ||
                                remaining == {{(IDX_W-9){1'b0}}, burst_len}) begin
                                done  <= 1'b1;
                                state <= S_IDLE;
                            end else begin
                                state <= S_PREP;       // 下一個 burst
                            end
                        end
                    end
                end

                S_DRAIN: begin
                    if (rvalid && rlast) begin
                        done  <= 1'b1;
                        state <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_ok = &{1'b0, addr[1:0]};   // 起始位址強制 word 對齊，所以不用 [1:0]
    /* verilator lint_on UNUSEDSIGNAL */
endmodule
