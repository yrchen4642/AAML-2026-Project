`timescale 1ns / 1ps

// 把一段連續的 bytes 從 DDR 讀回來，raw beats 依 address 順序交給下游。
// gemm_engine 用它讀整個 A tile（最多 131072 bytes）和每個 token 的 B（K4 bytes）。
// 每個 burst 同時受「最多 256 beats」與「不跨 4 KiB」限制，一次只有一個 burst 在途。
module axi_read_engine (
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

    localparam STATE_IDLE      = 3'd0;
    localparam STATE_PLAN      = 3'd1;
    localparam STATE_READ_ADDR = 3'd2;
    localparam STATE_READ_DATA = 3'd3;
    localparam STATE_DRAIN     = 3'd4;
    localparam STATE_DONE      = 3'd5;

    localparam RESP_OKAY = 2'b00;

    reg [ 2:0] state_r;
    reg [31:0] addr_r;          // 下一個 burst 的 aligned 起始 address
    reg [15:0] remaining_r;     // 還沒發出 request 的 beats，最多 32769
    reg [ 8:0] burst_left_r;    // 目前 burst 還沒收到的 beats，1–256
    reg        err_r;

    // beats = ceil((addr[1:0] + 長度) / 4)，address 沒對齊時也算得對。
    /* verilator lint_off UNUSEDSIGNAL */
    wire [18:0] beats_sum  = {17'd0, addr_i[1:0]} + {1'b0, k_i} + 19'd3;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [15:0] beats_calc = beats_sum[17:2];

    // 這個 burst 的長度 = min(remaining, 256, 到 4 KiB boundary 的 beats)。
    // addr_r 已經 aligned，到 boundary 的距離是 1–1024 beats。
    wire [15:0] beats_to_4k = 16'd1024 - {6'b0, addr_r[11:2]};
    reg  [15:0] burst_calc;
    always @(*) begin
        burst_calc = remaining_r;
        if (burst_calc > 16'd256)
            burst_calc = 16'd256;
        if (burst_calc > beats_to_4k)
            burst_calc = beats_to_4k;
    end

    // 正常的 beat：RRESP 是 OKAY，而且 RLAST 剛好出現在這個 burst 的最後一個 beat。
    wire expected_last = (burst_left_r == 9'd1);
    wire beat_ok       = (M_AXI_RRESP == RESP_OKAY) && (M_AXI_RLAST == expected_last);
    wire in_read_data  = (state_r == STATE_READ_DATA);
    wire in_drain      = (state_r == STATE_DRAIN);

    // 正常 beat 直接轉給 aligner，RREADY 跟著下游；錯誤 beat 不往下送，但仍要收掉。
    assign beat_valid_o = in_read_data && M_AXI_RVALID && beat_ok;
    assign beat_data_o  = M_AXI_RDATA;
    assign M_AXI_RREADY = in_drain || (in_read_data && (beat_ok ? beat_ready_i : 1'b1));

    wire r_fire = M_AXI_RVALID && M_AXI_RREADY;

    assign busy_o = (state_r != STATE_IDLE);
    assign done_o = (state_r == STATE_DONE);
    assign err_o  = err_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r       <= STATE_IDLE;
            addr_r        <= 32'd0;
            remaining_r   <= 16'd0;
            burst_left_r  <= 9'd0;
            err_r         <= 1'b0;
            M_AXI_ARADDR  <= 32'd0;
            M_AXI_ARLEN   <= 8'd0;
            M_AXI_ARVALID <= 1'b0;
        end else begin
            case (state_r)
                STATE_IDLE: begin
                    if (start_i) begin
                        addr_r      <= {addr_i[31:2], 2'b00};
                        remaining_r <= beats_calc;
                        err_r       <= 1'b0;
                        state_r     <= STATE_PLAN;
                    end
                end

                STATE_PLAN: begin
                    if (remaining_r == 16'd0) begin
                        state_r <= STATE_DONE;
                    end else begin
                        M_AXI_ARADDR  <= addr_r;
                        M_AXI_ARLEN   <= burst_calc[7:0] - 8'd1;   // 256 → 8'hFF
                        M_AXI_ARVALID <= 1'b1;
                        burst_left_r  <= burst_calc[8:0];
                        addr_r        <= addr_r + {14'd0, burst_calc, 2'b00};
                        remaining_r   <= remaining_r - burst_calc;
                        state_r       <= STATE_READ_ADDR;
                    end
                end

                // ARVALID 拉高後 ARADDR/ARLEN 保持不變，直到 handshake。
                STATE_READ_ADDR: begin
                    if (M_AXI_ARREADY) begin
                        M_AXI_ARVALID <= 1'b0;
                        state_r       <= STATE_READ_DATA;
                    end
                end

                STATE_READ_DATA: begin
                    if (r_fire) begin
                        if (beat_ok) begin
                            burst_left_r <= burst_left_r - 9'd1;
                            if (expected_last)
                                state_r <= (remaining_r == 16'd0) ? STATE_DONE : STATE_PLAN;
                        end else begin
                            // SLVERR/DECERR、提早 RLAST、缺少 RLAST：不再發後面的 bursts。
                            err_r   <= 1'b1;
                            state_r <= M_AXI_RLAST ? STATE_DONE : STATE_DRAIN;
                        end
                    end
                end

                // 把目前這個 burst 收到真正的 RLAST 為止。
                STATE_DRAIN: begin
                    if (M_AXI_RVALID && M_AXI_RLAST)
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
