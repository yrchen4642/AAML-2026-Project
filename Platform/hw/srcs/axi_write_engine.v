`timescale 1ns / 1ps

// 把一段連續的 32-bit words 寫回 DDR。gemm_engine 用它把每個 token 的 C（M words）寫到 C + n·ldc·4。
// 規則和 axi_read_engine 對稱：每個 burst 最多 256 beats、不跨 4 KiB，v3 Opt J 支援最多 4 個 outstanding B responses。
// 每個 burst 仍維持 AW handshake → W beats（最後一拍 WLAST），送完 WLAST 不必等 B 即可發下一個 burst；
// 所有發出的 burst 都收到 B response 後才 done，所以 done 時資料一定已經被 slave 接受。
module axi_write_engine #(
    parameter MAX_OUT = 4               // 最多同時等待 B response 的 bursts（1–4）
) (
    input               clk,
    input               rst_n,

    // busy_o = 0 時拉高一個 cycle 開始；busy 時忽略。
    input               start_i,
    /* verilator lint_off UNUSEDSIGNAL */
    input      [31:0]   addr_i,     // word aligned（addr[1:0] 忽略）
    /* verilator lint_on UNUSEDSIGNAL */
    input      [10:0]   len_i,      // words，1–1024
    output              busy_o,
    output              done_o,     // pulse 一個 cycle
    output              err_o,      // done 時有效：有 burst 收到非 OKAY 的 BRESP

    // 要寫的資料：和 AXI 一樣，valid 拉高後 data 要保持到 ready。
    // 第 n 次 handshake 的資料寫到 addr_i + 4n。
    input               wdata_valid_i,
    input      [31:0]   wdata_i,
    output              wdata_ready_o,

    // AXI4 AW channel（AWSIZE、AWBURST 等固定值留在 NPU.v）
    output reg [31:0]   M_AXI_AWADDR,
    output reg [ 7:0]   M_AXI_AWLEN,
    output reg          M_AXI_AWVALID,
    input               M_AXI_AWREADY,

    // AXI4 W channel（WSTRB 由 gemm_engine 給）
    output     [31:0]   M_AXI_WDATA,
    output              M_AXI_WLAST,
    output              M_AXI_WVALID,
    input               M_AXI_WREADY,

    // AXI4 B channel
    input      [ 1:0]   M_AXI_BRESP,
    input               M_AXI_BVALID,
    output              M_AXI_BREADY
);

    localparam STATE_IDLE       = 3'd0;
    localparam STATE_PLAN       = 3'd1;
    localparam STATE_WRITE_ADDR = 3'd2;
    localparam STATE_WRITE_DATA = 3'd3;
    localparam STATE_WAIT_RESP  = 3'd4;
    localparam STATE_DONE       = 3'd5;

    localparam RESP_OKAY = 2'b00;
    localparam [2:0] MAX_OUT_3 = MAX_OUT[2:0];

    reg [ 2:0] state_r;
    reg [31:0] addr_r;          // 下一個 burst 的起始 address
    reg [10:0] remaining_r;     // 還沒發出 request 的 words
    reg [ 8:0] burst_left_r;    // 目前 burst 還沒送出的 W beats，1–256
    reg [ 2:0] b_pending_r;     // 已接受 AW 但還沒收到 B 的 bursts（0–MAX_OUT）
    reg        err_r;

    // 這個 burst 的長度 = min(remaining, 256, 到 4 KiB boundary 的 words)。
    wire [10:0] beats_to_4k = 11'd1024 - {1'b0, addr_r[11:2]};
    /* verilator lint_off UNUSEDSIGNAL */
    reg  [10:0] burst_calc;
    /* verilator lint_on UNUSEDSIGNAL */
    always @(*) begin
        burst_calc = remaining_r;
        if (burst_calc > 11'd256)
            burst_calc = 11'd256;
        if (burst_calc > beats_to_4k)
            burst_calc = beats_to_4k;
    end

    wire in_active     = (state_r != STATE_IDLE) && (state_r != STATE_DONE);
    wire in_write_data = (state_r == STATE_WRITE_DATA);

    assign M_AXI_WVALID  = in_write_data && wdata_valid_i;
    assign M_AXI_WDATA   = wdata_i;
    assign M_AXI_WLAST   = (burst_left_r == 9'd1);
    assign wdata_ready_o = in_write_data && M_AXI_WREADY;
    assign M_AXI_BREADY  = in_active && (b_pending_r != 3'd0);

    wire       aw_fire        = M_AXI_AWVALID && M_AXI_AWREADY;
    wire       w_fire         = M_AXI_WVALID && M_AXI_WREADY;
    wire       b_fire         = M_AXI_BVALID && M_AXI_BREADY;
    wire       b_err_now      = b_fire && (M_AXI_BRESP != RESP_OKAY);
    wire       err_next       = err_r || b_err_now;
    wire [2:0] b_pending_next = b_pending_r + {2'd0, aw_fire} - {2'd0, b_fire};

    assign busy_o = (state_r != STATE_IDLE);
    assign done_o = (state_r == STATE_DONE);
    assign err_o  = err_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r       <= STATE_IDLE;
            addr_r        <= 32'd0;
            remaining_r   <= 11'd0;
            burst_left_r  <= 9'd0;
            b_pending_r   <= 3'd0;
            err_r         <= 1'b0;
            M_AXI_AWADDR  <= 32'd0;
            M_AXI_AWLEN   <= 8'd0;
            M_AXI_AWVALID <= 1'b0;
        end else begin
            // B channel 在整個 active 期間持續接收
            if (in_active) begin
                b_pending_r <= b_pending_next;
                if (b_err_now)
                    err_r <= 1'b1;
            end

            case (state_r)
                STATE_IDLE: begin
                    if (start_i) begin
                        addr_r      <= {addr_i[31:2], 2'b00};
                        remaining_r <= len_i;
                        b_pending_r <= 3'd0;
                        err_r       <= 1'b0;
                        state_r     <= STATE_PLAN;
                    end
                end

                STATE_PLAN: begin
                    if ((remaining_r == 11'd0) || err_next) begin
                        state_r <= (b_pending_next == 3'd0) ? STATE_DONE : STATE_WAIT_RESP;
                    end else if (b_pending_r < MAX_OUT_3) begin
                        M_AXI_AWADDR  <= addr_r;
                        M_AXI_AWLEN   <= burst_calc[7:0] - 8'd1;   // 256 → 8'hFF
                        M_AXI_AWVALID <= 1'b1;
                        burst_left_r  <= burst_calc[8:0];
                        addr_r        <= addr_r + {19'd0, burst_calc, 2'b00};
                        remaining_r   <= remaining_r - burst_calc;
                        state_r       <= STATE_WRITE_ADDR;
                    end
                end

                // AWVALID 拉高後 AWADDR/AWLEN 保持不變，直到 handshake。
                STATE_WRITE_ADDR: begin
                    if (M_AXI_AWREADY) begin
                        M_AXI_AWVALID <= 1'b0;
                        state_r       <= STATE_WRITE_DATA;
                    end
                end

                STATE_WRITE_DATA: begin
                    if (w_fire) begin
                        burst_left_r <= burst_left_r - 9'd1;
                        if (M_AXI_WLAST) begin
                            if ((remaining_r == 11'd0) || err_next)
                                state_r <= (b_pending_next == 3'd0) ? STATE_DONE : STATE_WAIT_RESP;
                            else
                                state_r <= STATE_PLAN;
                        end
                    end
                end

                // 等所有已接受 AW 的 burst 都收到 B response
                STATE_WAIT_RESP: begin
                    if (b_pending_next == 3'd0)
                        state_r <= STATE_DONE;
                end

                STATE_DONE: begin
                    state_r <= STATE_IDLE;
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

endmodule
