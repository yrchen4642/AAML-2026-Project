`timescale 1ns / 1ps

// v1 GEMV：一筆 command = 一次 RUN，C[m] = Σ_k A[m][k] × B[k]，m = 0..M-1。
// 格式照 software 的 NPU_README §4：
//   A：word g*K + k = {A[4g][k], A[4g+1][k], A[4g+2][k], A[4g+3][k]}（MSB → LSB）
//   B：word k 的 [31:24] = B[k]
//   C：word m = C[m]（INT32）
//
// 三個 phase 共用一個 AXI master，依序進行：
//   LOAD_B   ：axi_read_engine 讀 K words → b_buffer（沿用 lhs_buffer）
//   STREAM_A ：axi_read_engine 讀 ceil(M/4)·K words，一邊讀一邊乘，不存 A
//              每拍 4 列 × B[k] → gemv_mac_unit，k = K-1 時 4 個結果寫進 c_buffer
//   WRITE_C  ：axi_write_engine 把 M words 寫回 C
//
// 前提：參數已經由 NPU.v 檢查過（M 1–252、K 1–254、ceil(M/4)·K ≤ 1024、三個 address word aligned）。
module gemv_engine (
    input                       clk,
    input                       rst_n,

    // internal command interface
    input                       cmd_valid_i,
    output                      cmd_ready_o,
    input      [31:0]           cmd_a_addr_i,
    input      [31:0]           cmd_b_addr_i,
    input      [31:0]           cmd_c_addr_i,
    input      [ 7:0]           cmd_m_i,
    input      [ 7:0]           cmd_k_i,

    output                      busy_o,
    output                      rsp_valid_o,    // pulse 一個 cycle
    output reg [ 1:0]           rsp_err_o,      // 00 OK、10 AXI read error、11 AXI write error

    // AXI4 AR / R
    output     [31:0]           M_AXI_ARADDR,
    output     [ 7:0]           M_AXI_ARLEN,
    output                      M_AXI_ARVALID,
    input                       M_AXI_ARREADY,
    input      [31:0]           M_AXI_RDATA,
    input      [ 1:0]           M_AXI_RRESP,
    input                       M_AXI_RLAST,
    input                       M_AXI_RVALID,
    output                      M_AXI_RREADY,

    // AXI4 AW / W / B
    output     [31:0]           M_AXI_AWADDR,
    output     [ 7:0]           M_AXI_AWLEN,
    output                      M_AXI_AWVALID,
    input                       M_AXI_AWREADY,
    output     [31:0]           M_AXI_WDATA,
    output                      M_AXI_WLAST,
    output                      M_AXI_WVALID,
    input                       M_AXI_WREADY,
    input      [ 1:0]           M_AXI_BRESP,
    input                       M_AXI_BVALID,
    output                      M_AXI_BREADY
);

    localparam STATE_IDLE    = 3'd0;
    localparam STATE_B_START = 3'd1;
    localparam STATE_B_RUN   = 3'd2;
    localparam STATE_A_START = 3'd3;
    localparam STATE_A_RUN   = 3'd4;
    localparam STATE_C_START = 3'd5;
    localparam STATE_C_RUN   = 3'd6;
    localparam STATE_RESP    = 3'd7;

    localparam ERR_OK    = 2'b00;
    localparam ERR_READ  = 2'b10;
    localparam ERR_WRITE = 2'b11;

    reg [2:0] state_r;

    // command 被接收時 latch。
    reg [31:0] a_addr_r;
    reg [31:0] b_addr_r;
    reg [31:0] c_addr_r;
    reg [ 7:0] m_r;
    reg [ 7:0] k_r;
    reg [ 5:0] groups_r;        // ceil(M/4)，最多 63
    reg [10:0] a_words_r;       // ceil(M/4)·K，最多 1024

    reg [ 7:0] b_cnt_r;         // LOAD_B：已寫進 b_buffer 的 words
    reg [ 7:0] k_cnt_r;         // STREAM_A：下一個 A beat 的 k
    reg [ 5:0] res_cnt_r;       // STREAM_A：已寫進 c_buffer 的組數
    reg [ 7:0] wr_idx_r;        // WRITE_C：下一個要寫的 C[m]
    reg        eng_done_seen_r; // 這個 read phase 的 axi_read_engine 已經成功結束

    /* verilator lint_off UNUSEDSIGNAL */
    wire [ 8:0] m_plus3      = {1'b0, cmd_m_i} + 9'd3;
    wire [13:0] a_words_calc = m_plus3[7:2] * cmd_k_i;
    /* verilator lint_on UNUSEDSIGNAL */

    wire in_idle  = (state_r == STATE_IDLE);
    wire in_b_run = (state_r == STATE_B_RUN);
    wire in_a_run = (state_r == STATE_A_RUN);
    wire in_c_run = (state_r == STATE_C_RUN);

    assign cmd_ready_o = in_idle;
    assign busy_o      = !in_idle;
    assign rsp_valid_o = (state_r == STATE_RESP);

    wire cmd_fire = cmd_valid_i && cmd_ready_o;

    // ---------------- AXI read（LOAD_B 與 STREAM_A 共用） ----------------
    wire        rd_start = (state_r == STATE_B_START) || (state_r == STATE_A_START);
    wire [31:0] rd_addr  = (state_r == STATE_B_START) ? b_addr_r : a_addr_r;
    wire [12:0] rd_bytes = (state_r == STATE_B_START) ? {3'd0, k_r, 2'b00} : {a_words_r, 2'b00};

    wire        eng_done;
    wire        eng_err;
    wire        beat_valid;
    wire [31:0] beat_data;

    // 下游每個 cycle 都能收（b_buffer 寫入或 MAC），所以 beat_ready 接 1。
    /* verilator lint_off PINCONNECTEMPTY */
    axi_read_engine u_axi_read_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (rd_start),
        .addr_i        (rd_addr),
        .k_i           (rd_bytes),
        .busy_o        (),
        .done_o        (eng_done),
        .err_o         (eng_err),
        .beat_valid_o  (beat_valid),
        .beat_ready_i  (1'b1),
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

    // R channel 的資料先進一級 register，RDATA 直接進 flip-flop，後面的 BRAM / DSP 都從 register 出發。
    reg        beat_v_r;
    reg [31:0] beat_d_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            beat_v_r <= 1'b0;
            beat_d_r <= 32'd0;
        end else begin
            beat_v_r <= beat_valid;
            if (beat_valid)
                beat_d_r <= beat_data;
        end
    end

    // ---------------- b_buffer：LOAD_B 寫、STREAM_A 預讀 ----------------
    wire        b_wr_en  = in_b_run && beat_v_r;
    wire        a_fire   = in_a_run && beat_v_r;
    wire        k_last   = (k_cnt_r == k_r - 8'd1);
    wire [7:0]  k_next   = k_last ? 8'd0 : (k_cnt_r + 8'd1);
    // read address 永遠指向下一個 cycle 可能用到的 k：A beat 被收下的同一個 cycle 就換成 k_next。
    wire [7:0]  b_rd_k   = a_fire ? k_next : k_cnt_r;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] b_rd_data;      // B[k] 只在 [31:24]，其他 bits software 寫 0、硬體不看
    /* verilator lint_on UNUSEDSIGNAL */

    lhs_buffer u_b_buffer (
        .clk       (clk),
        .wr_en_i   (b_wr_en),
        .wr_addr_i ({1'b0, b_cnt_r}),
        .wr_data_i (beat_d_r),
        .rd_addr_i ({1'b0, b_rd_k}),
        .rd_data_o (b_rd_data)
    );

    // ---------------- MAC 與 c_buffer ----------------
    wire signed [31:0] res0;
    wire signed [31:0] res1;
    wire signed [31:0] res2;
    wire signed [31:0] res3;
    wire               res_valid;

    gemv_mac_unit u_gemv_mac_unit (
        .clk            (clk),
        .rst_n          (rst_n),
        .valid_i        (a_fire),
        .first_i        (k_cnt_r == 8'd0),
        .last_i         (k_last),
        .a_word_i       (beat_d_r),
        .b_i            (b_rd_data[31:24]),
        .result0_o      (res0),
        .result1_o      (res1),
        .result2_o      (res2),
        .result3_o      (res3),
        .result_valid_o (res_valid)
    );

    wire        c_wr_en = in_a_run && res_valid;
    wire [31:0] c_rd_data;

    c_buffer u_c_buffer (
        .clk        (clk),
        .wr_en_i    (c_wr_en),
        .wr_group_i (res_cnt_r),
        .wr_data0_i (res0),
        .wr_data1_i (res1),
        .wr_data2_i (res2),
        .wr_data3_i (res3),
        .rd_index_i (wr_idx_r),
        .rd_data_o  (c_rd_data)
    );

    // ---------------- AXI write（WRITE_C） ----------------
    wire wr_done;
    wire wr_err;
    wire wdata_ready;

    /* verilator lint_off PINCONNECTEMPTY */
    axi_write_engine u_axi_write_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (state_r == STATE_C_START),
        .addr_i        (c_addr_r),
        .len_i         ({3'd0, m_r}),
        .busy_o        (),
        .done_o        (wr_done),
        .err_o         (wr_err),
        .wdata_valid_i (in_c_run),
        .wdata_i       (c_rd_data),
        .wdata_ready_o (wdata_ready),
        .M_AXI_AWADDR  (M_AXI_AWADDR),
        .M_AXI_AWLEN   (M_AXI_AWLEN),
        .M_AXI_AWVALID (M_AXI_AWVALID),
        .M_AXI_AWREADY (M_AXI_AWREADY),
        .M_AXI_WDATA   (M_AXI_WDATA),
        .M_AXI_WLAST   (M_AXI_WLAST),
        .M_AXI_WVALID  (M_AXI_WVALID),
        .M_AXI_WREADY  (M_AXI_WREADY),
        .M_AXI_BRESP   (M_AXI_BRESP),
        .M_AXI_BVALID  (M_AXI_BVALID),
        .M_AXI_BREADY  (M_AXI_BREADY)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------------- controller ----------------
    // 每個 read phase 要等兩件事：axi_read_engine 成功結束，以及最後一筆資料真的寫進 buffer。
    // 後者因為 beat register（和 MAC pipeline）一定比 engine done 晚，但不依賴這個相對 latency。
    wire eng_ok_seen = eng_done_seen_r || (eng_done && !eng_err);
    wire eng_failed  = eng_done && eng_err;
    wire b_complete  = eng_ok_seen && (b_cnt_r == k_r);
    wire a_complete  = eng_ok_seen && (res_cnt_r == groups_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r         <= STATE_IDLE;
            a_addr_r        <= 32'd0;
            b_addr_r        <= 32'd0;
            c_addr_r        <= 32'd0;
            m_r             <= 8'd0;
            k_r             <= 8'd0;
            groups_r        <= 6'd0;
            a_words_r       <= 11'd0;
            b_cnt_r         <= 8'd0;
            k_cnt_r         <= 8'd0;
            res_cnt_r       <= 6'd0;
            wr_idx_r        <= 8'd0;
            eng_done_seen_r <= 1'b0;
            rsp_err_o       <= ERR_OK;
        end else begin
            case (state_r)
                STATE_IDLE: begin
                    if (cmd_fire) begin
                        a_addr_r        <= cmd_a_addr_i;
                        b_addr_r        <= cmd_b_addr_i;
                        c_addr_r        <= cmd_c_addr_i;
                        m_r             <= cmd_m_i;
                        k_r             <= cmd_k_i;
                        groups_r        <= m_plus3[7:2];
                        a_words_r       <= a_words_calc[10:0];
                        b_cnt_r         <= 8'd0;
                        k_cnt_r         <= 8'd0;
                        res_cnt_r       <= 6'd0;
                        wr_idx_r        <= 8'd0;
                        eng_done_seen_r <= 1'b0;
                        state_r         <= STATE_B_START;
                    end
                end

                STATE_B_START: begin
                    state_r <= STATE_B_RUN;
                end

                STATE_B_RUN: begin
                    if (b_wr_en)
                        b_cnt_r <= b_cnt_r + 8'd1;
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (b_complete) begin
                        eng_done_seen_r <= 1'b0;
                        state_r         <= STATE_A_START;
                    end
                end

                STATE_A_START: begin
                    state_r <= STATE_A_RUN;
                end

                STATE_A_RUN: begin
                    if (a_fire)
                        k_cnt_r <= k_next;
                    if (c_wr_en)
                        res_cnt_r <= res_cnt_r + 6'd1;
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (a_complete) begin
                        state_r <= STATE_C_START;
                    end
                end

                STATE_C_START: begin
                    state_r <= STATE_C_RUN;
                end

                STATE_C_RUN: begin
                    if (wdata_ready)
                        wr_idx_r <= wr_idx_r + 8'd1;
                    if (wr_done) begin
                        rsp_err_o <= wr_err ? ERR_WRITE : ERR_OK;
                        state_r   <= STATE_RESP;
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
