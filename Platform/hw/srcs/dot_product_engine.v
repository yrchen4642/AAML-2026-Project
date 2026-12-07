`timescale 1ns / 1ps

// 一筆 command 算一個 INT8 dot product：
//   LHS phase：axi_read_engine → vector_aligner → lhs_buffer
//   RHS phase：axi_read_engine → vector_aligner ─┐
//              lhs_buffer（預讀下一組） ──────────┴→ dot_product_unit
// 對外就是 internal command interface（cmd_* / rsp_*），controller FSM 寫在這裡。
module dot_product_engine (
    input                       clk,
    input                       rst_n,

    // internal command interface
    input                       cmd_valid_i,
    output                      cmd_ready_o,
    input      [31:0]           cmd_lhs_addr_i,
    input      [31:0]           cmd_rhs_addr_i,
    input      [11:0]           cmd_k_i,
    input  signed [8:0]         cmd_lhs_offset_i,
    input  signed [8:0]         cmd_rhs_offset_i,

    output                      busy_o,
    output                      rsp_valid_o,
    output reg signed [31:0]    rsp_result_o,
    output reg [ 1:0]           rsp_err_o,

    // AXI4 AR / R channel（ARSIZE、ARBURST 等固定值留在 NPU.v）
    output     [31:0]           M_AXI_ARADDR,
    output     [ 7:0]           M_AXI_ARLEN,
    output                      M_AXI_ARVALID,
    input                       M_AXI_ARREADY,
    input      [31:0]           M_AXI_RDATA,
    input      [ 1:0]           M_AXI_RRESP,
    input                       M_AXI_RLAST,
    input                       M_AXI_RVALID,
    output                      M_AXI_RREADY
);

    localparam STATE_IDLE      = 3'd0;
    localparam STATE_LHS_START = 3'd1;
    localparam STATE_LHS_RUN   = 3'd2;
    localparam STATE_RHS_START = 3'd3;
    localparam STATE_RHS_RUN   = 3'd4;
    localparam STATE_RESP      = 3'd5;

    localparam ERR_OK      = 2'b00;
    localparam ERR_BAD_K   = 2'b01;
    localparam ERR_AXI     = 2'b10;

    localparam K_MAX = 12'd2048;

    reg [2:0] state_r;

    // command 被接收時 latch，之後 top-level 怎麼改都不影響這筆運算。
    reg [31:0]          lhs_addr_r;
    reg [31:0]          rhs_addr_r;
    reg [11:0]          k_r;
    reg signed [8:0]    lhs_offset_r;
    reg signed [8:0]    rhs_offset_r;

    reg [9:0] lhs_cnt_r;        // 已寫進 buffer 的 LHS groups
    reg [9:0] rhs_cnt_r;        // 已送進 MAC 的 RHS groups

    // 每個 phase 要等兩個 pulse，誰先誰後不一定，所以各用一個 flag 記住。
    reg eng_done_seen_r;
    reg last_seen_r;            // LHS phase：aligner 最後一組已寫入
    reg mac_done_seen_r;        // RHS phase：dot_product_unit 已輸出 result

    wire in_idle      = (state_r == STATE_IDLE);
    wire in_lhs_run   = (state_r == STATE_LHS_RUN);
    wire in_rhs_run   = (state_r == STATE_RHS_RUN);
    wire phase_start  = (state_r == STATE_LHS_START) || (state_r == STATE_RHS_START);
    wire [31:0] phase_addr = (state_r == STATE_LHS_START) ? lhs_addr_r : rhs_addr_r;

    assign cmd_ready_o = in_idle;
    assign busy_o      = !in_idle;
    assign rsp_valid_o = (state_r == STATE_RESP);

    wire cmd_fire = cmd_valid_i && cmd_ready_o;
    wire k_bad    = (cmd_k_i == 12'd0) || (cmd_k_i > K_MAX);

    // ---------------- submodules ----------------
    wire        eng_done;
    wire        eng_err;
    wire        beat_valid;
    wire        beat_ready;
    wire [31:0] beat_data;

    /* verilator lint_off PINCONNECTEMPTY */
    axi_read_engine u_axi_read_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (phase_start),
        .addr_i        (phase_addr),
        .k_i           (k_r),
        .busy_o        (),
        .done_o        (eng_done),
        .err_o         (eng_err),
        .beat_valid_o  (beat_valid),
        .beat_ready_i  (beat_ready),
        .beat_data_o   (beat_data),
        .M_AXI_ARADDR  (M_AXI_ARADDR),
        .M_AXI_ARLEN   (M_AXI_ARLEN),
        .M_AXI_ARVALID (M_AXI_ARVALID),
        .M_AXI_ARREADY (M_AXI_ARREADY),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (M_AXI_RVALID),
        .M_AXI_RREADY  (M_AXI_RREADY)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    wire        grp_valid;
    wire [31:0] grp_data;
    wire [ 3:0] grp_lane_valid;
    wire        grp_last;

    // 兩個 phase 的下游（buffer 寫入、MAC）每個 cycle 都能收，所以 out_ready 接 1。
    vector_aligner u_vector_aligner (
        .clk              (clk),
        .rst_n            (rst_n),
        .start_i          (phase_start),
        .byte_offset_i    (phase_addr[1:0]),
        .k_i              (k_r),
        .in_valid_i       (beat_valid),
        .in_ready_o       (beat_ready),
        .in_data_i        (beat_data),
        .out_valid_o      (grp_valid),
        .out_ready_i      (1'b1),
        .out_data_o       (grp_data),
        .out_lane_valid_o (grp_lane_valid),
        .out_last_o       (grp_last)
    );

    // LHS phase 寫入；RHS phase 預讀：address 永遠指向下一個 cycle 可能用到的 group。
    // aligner 輸出是 register，group g+1 最快在 g 被收下的下一個 cycle 才出現，剛好等於 BRAM latency。
    wire        lhs_wr_en = in_lhs_run && grp_valid;
    wire        rhs_fire  = in_rhs_run && grp_valid;
    wire [8:0]  rd_index  = rhs_fire ? (rhs_cnt_r[8:0] + 9'd1) : rhs_cnt_r[8:0];
    wire [31:0] lhs_rd_data;

    lhs_buffer u_lhs_buffer (
        .clk       (clk),
        .wr_en_i   (lhs_wr_en),
        .wr_addr_i (lhs_cnt_r[8:0]),
        .wr_data_i (grp_data),
        .rd_addr_i (rd_index),
        .rd_data_o (lhs_rd_data)
    );

    wire signed [31:0] mac_result;
    wire               mac_result_valid;

    // 第一組 RHS 同時拉 acc_clear，accumulator 從 0 開始，不用多花一個 cycle 清。
    dot_product_unit u_dot_product_unit (
        .clk            (clk),
        .rst_n          (rst_n),
        .acc_clear_i    (rhs_fire && (rhs_cnt_r == 10'd0)),
        .group_valid_i  (rhs_fire),
        .last_group_i   (grp_last),
        .lane_valid_i   (grp_lane_valid),
        .lhs_data_i     (lhs_rd_data),
        .rhs_data_i     (grp_data),
        .lhs_offset_i   (lhs_offset_r),
        .rhs_offset_i   (rhs_offset_r),
        .result_o       (mac_result),
        .result_valid_o (mac_result_valid)
    );

    // ---------------- controller ----------------
    wire eng_ok_seen  = eng_done_seen_r || (eng_done && !eng_err);
    wire eng_failed   = eng_done && eng_err;
    wire lhs_complete = eng_ok_seen && (last_seen_r || (lhs_wr_en && grp_last));
    wire rhs_complete = eng_ok_seen && (mac_done_seen_r || mac_result_valid);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r         <= STATE_IDLE;
            lhs_addr_r      <= 32'd0;
            rhs_addr_r      <= 32'd0;
            k_r             <= 12'd0;
            lhs_offset_r    <= 9'sd0;
            rhs_offset_r    <= 9'sd0;
            lhs_cnt_r       <= 10'd0;
            rhs_cnt_r       <= 10'd0;
            eng_done_seen_r <= 1'b0;
            last_seen_r     <= 1'b0;
            mac_done_seen_r <= 1'b0;
            rsp_result_o    <= 32'sd0;
            rsp_err_o       <= ERR_OK;
        end else begin
            case (state_r)
                STATE_IDLE: begin
                    if (cmd_fire) begin
                        lhs_addr_r      <= cmd_lhs_addr_i;
                        rhs_addr_r      <= cmd_rhs_addr_i;
                        k_r             <= cmd_k_i;
                        lhs_offset_r    <= cmd_lhs_offset_i;
                        rhs_offset_r    <= cmd_rhs_offset_i;
                        lhs_cnt_r       <= 10'd0;
                        rhs_cnt_r       <= 10'd0;
                        eng_done_seen_r <= 1'b0;
                        last_seen_r     <= 1'b0;
                        mac_done_seen_r <= 1'b0;
                        if (k_bad) begin
                            // 不發任何 AXI request
                            rsp_result_o <= 32'sd0;
                            rsp_err_o    <= ERR_BAD_K;
                            state_r      <= STATE_RESP;
                        end else begin
                            state_r <= STATE_LHS_START;
                        end
                    end
                end

                STATE_LHS_START: begin
                    state_r <= STATE_LHS_RUN;
                end

                STATE_LHS_RUN: begin
                    if (lhs_wr_en)
                        lhs_cnt_r <= lhs_cnt_r + 10'd1;
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;
                    if (lhs_wr_en && grp_last)
                        last_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_result_o <= 32'sd0;
                        rsp_err_o    <= ERR_AXI;
                        state_r      <= STATE_RESP;
                    end else if (lhs_complete) begin
                        eng_done_seen_r <= 1'b0;
                        state_r         <= STATE_RHS_START;
                    end
                end

                STATE_RHS_START: begin
                    state_r <= STATE_RHS_RUN;
                end

                STATE_RHS_RUN: begin
                    if (rhs_fire)
                        rhs_cnt_r <= rhs_cnt_r + 10'd1;
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;
                    if (mac_result_valid)
                        mac_done_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_result_o <= 32'sd0;
                        rsp_err_o    <= ERR_AXI;
                        state_r      <= STATE_RESP;
                    end else if (rhs_complete) begin
                        // result_o 在 last group 之後一直保持，到這裡讀一定是這筆的結果。
                        rsp_result_o <= mac_result;
                        rsp_err_o    <= ERR_OK;
                        state_r      <= STATE_RESP;
                    end
                end

                STATE_RESP: begin
                    state_r <= STATE_IDLE;
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

endmodule
