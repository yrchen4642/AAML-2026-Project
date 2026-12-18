`timescale 1ns / 1ps

// 把一段連續的 bytes 從 DDR 讀回來，raw beats 依 address 順序交給下游。
// gemm_engine 用它讀整個 A tile（最多 131072 bytes）和每個 token 的 B（K4 bytes）。
// 每個 burst 同時受「最多 256 beats」與「不跨 4 KiB」限制，v3 Opt J 支援最多 4 個 outstanding bursts。
module axi_read_engine #(
    parameter MAX_OUT = 4               // 最多同時在途的 AR bursts（1–4）
) (
    input               clk,
    input               rst_n,

    // busy_o = 0 時拉高一個 cycle 開始；busy 時忽略。
    input               start_i,
    input      [31:0]   addr_i,
    input      [17:0]   k_i,        // 長度（bytes），1–131072
    output              busy_o,
    output              done_o,
    output              err_o,

    // raw beat stream，gemm_engine 收下後寫進 A / B buffer。
    output              beat_valid_o,
    input               beat_ready_i,
    output     [31:0]   beat_data_o,

    // AXI4 AR channel（ARSIZE、ARBURST 等固定值留在 NPU.v）
    output reg [31:0]   M_AXI_ARADDR,
    output reg [ 7:0]   M_AXI_ARLEN,
    output reg          M_AXI_ARVALID,
    input               M_AXI_ARREADY,

    // AXI4 R channel
    input      [31:0]   M_AXI_RDATA,
    input      [ 1:0]   M_AXI_RRESP,
    input               M_AXI_RLAST,
    input               M_AXI_RVALID,
    output              M_AXI_RREADY
);

    localparam ST_IDLE   = 2'd0;
    localparam ST_ACTIVE = 2'd1;
    localparam ST_DONE   = 2'd2;

    localparam RESP_OKAY = 2'b00;
    localparam [2:0] MAX_OUT_3 = MAX_OUT[2:0];

    reg [ 1:0] state_r;
    reg [31:0] addr_r;          // 下一個 burst 的 aligned 起始 address
    reg [15:0] remaining_r;     // 還沒發出 request 的 beats，最多 32769
    reg [ 8:0] ar_len_p1_r;     // 目前 ARVALID 的 burst 長度（1–256）
    reg [ 8:0] len_fifo [0:3];  // 已接受、等待 RLAST 的各 burst 長度
    reg [ 1:0] wr_ptr_r;
    reg [ 1:0] rd_ptr_r;
    reg [ 2:0] inflight_r;      // 已接受但尚未收到 RLAST 的 burst 數（0–MAX_OUT）
    reg        r_active_r;      // 1：目前 burst 已收過至少 1 個 beat，看 burst_left_r
    reg [ 8:0] burst_left_r;    // 目前 burst 還沒收到的 beats，1–255
    reg        err_r;

    // beats = ceil((addr[1:0] + 長度) / 4)，address 沒對齊時也算得對。
    /* verilator lint_off UNUSEDSIGNAL */
    wire [18:0] beats_sum  = {17'd0, addr_i[1:0]} + {1'b0, k_i} + 19'd3;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [15:0] beats_calc = beats_sum[17:2];

    // 這個 burst 的長度 = min(remaining, 256, 到 4 KiB boundary 的 beats)。
    // addr_r 已經 aligned，到 boundary 的距離是 1–1024 beats。
    wire [15:0] beats_to_4k = 16'd1024 - {6'b0, addr_r[11:2]};
    /* verilator lint_off UNUSEDSIGNAL */
    reg  [15:0] burst_calc;
    /* verilator lint_on UNUSEDSIGNAL */
    always @(*) begin
        burst_calc = remaining_r;
        if (burst_calc > 16'd256)
            burst_calc = 16'd256;
        if (burst_calc > beats_to_4k)
            burst_calc = beats_to_4k;
    end

    wire       in_active     = (state_r == ST_ACTIVE);
    wire       have_inflight = (inflight_r != 3'd0);
    wire [8:0] cur_left      = r_active_r ? burst_left_r : len_fifo[rd_ptr_r];
    wire       expected_last = (cur_left == 9'd1);
    wire       beat_ok       = (M_AXI_RRESP == RESP_OKAY) && (M_AXI_RLAST == expected_last);

    // 正常 beat 直接轉給下游（零 bubble 銜接下一個 burst）；出錯後不再往下送，但持續收掉所有在途 burst。
    assign beat_valid_o = in_active && have_inflight && !err_r && M_AXI_RVALID && beat_ok;
    assign beat_data_o  = M_AXI_RDATA;
    assign M_AXI_RREADY = in_active && have_inflight && (err_r || !beat_ok || beat_ready_i);

    wire       ar_fire       = M_AXI_ARVALID && M_AXI_ARREADY;
    wire       r_fire        = M_AXI_RVALID && M_AXI_RREADY;
    wire       r_last_fire   = r_fire && M_AXI_RLAST;
    wire       err_fire      = r_fire && !err_r && !beat_ok;
    wire       err_next      = err_r || err_fire;

    // ARVALID 拉高後保持到 ARREADY（即使期間 R 發生錯誤也不撤回）；沒有 AR 在等且未出錯才發下一個。
    wire       ar_launch     = in_active && !M_AXI_ARVALID && !err_next &&
                               (remaining_r != 16'd0) && (inflight_r < MAX_OUT_3);
    wire       arvalid_next  = M_AXI_ARVALID ? !M_AXI_ARREADY : ar_launch;
    wire [2:0] inflight_next = inflight_r + {2'd0, ar_fire} - {2'd0, r_last_fire};
    wire       all_done      = in_active && ((remaining_r == 16'd0) || err_next) &&
                               !arvalid_next && (inflight_next == 3'd0);

    assign busy_o = (state_r != ST_IDLE);
    assign done_o = (state_r == ST_DONE);
    assign err_o  = err_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r       <= ST_IDLE;
            addr_r        <= 32'd0;
            remaining_r   <= 16'd0;
            ar_len_p1_r   <= 9'd0;
            len_fifo[0]   <= 9'd0;
            len_fifo[1]   <= 9'd0;
            len_fifo[2]   <= 9'd0;
            len_fifo[3]   <= 9'd0;
            wr_ptr_r      <= 2'd0;
            rd_ptr_r      <= 2'd0;
            inflight_r    <= 3'd0;
            r_active_r    <= 1'b0;
            burst_left_r  <= 9'd0;
            err_r         <= 1'b0;
            M_AXI_ARADDR  <= 32'd0;
            M_AXI_ARLEN   <= 8'd0;
            M_AXI_ARVALID <= 1'b0;
        end else begin
            case (state_r)
                ST_IDLE: begin
                    if (start_i) begin
                        addr_r      <= {addr_i[31:2], 2'b00};
                        remaining_r <= beats_calc;
                        wr_ptr_r    <= 2'd0;
                        rd_ptr_r    <= 2'd0;
                        inflight_r  <= 3'd0;
                        r_active_r  <= 1'b0;
                        err_r       <= 1'b0;
                        state_r     <= (beats_calc == 16'd0) ? ST_DONE : ST_ACTIVE;
                    end
                end

                ST_ACTIVE: begin
                    inflight_r <= inflight_next;

                    // AR channel
                    if (ar_fire) begin
                        M_AXI_ARVALID      <= 1'b0;
                        len_fifo[wr_ptr_r] <= ar_len_p1_r;
                        wr_ptr_r           <= wr_ptr_r + 2'd1;
                    end else if (ar_launch) begin
                        M_AXI_ARADDR  <= addr_r;
                        M_AXI_ARLEN   <= burst_calc[7:0] - 8'd1;   // 256 → 8'hFF
                        M_AXI_ARVALID <= 1'b1;
                        ar_len_p1_r   <= burst_calc[8:0];
                        addr_r        <= addr_r + {14'd0, burst_calc, 2'b00};
                        remaining_r   <= remaining_r - burst_calc;
                    end

                    // R channel
                    if (r_fire) begin
                        if (err_fire)
                            err_r <= 1'b1;
                        if (M_AXI_RLAST) begin
                            r_active_r <= 1'b0;
                            rd_ptr_r   <= rd_ptr_r + 2'd1;
                        end else begin
                            r_active_r   <= 1'b1;
                            burst_left_r <= cur_left - 9'd1;
                        end
                    end

                    if (all_done)
                        state_r <= ST_DONE;
                end

                ST_DONE: begin
                    state_r <= ST_IDLE;
                end

                default: state_r <= ST_IDLE;
            endcase
        end
    end

endmodule
