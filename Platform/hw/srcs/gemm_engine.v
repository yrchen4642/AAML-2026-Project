`timescale 1ns / 1ps

// v2 GEMM：一筆 command = 一次 RUN，對 n = 0..N-1、m = 0..M-1：
//   C[n·ldc + m] = Σ_{k<K} (A[m][k] + a_off)(B[n][k] + b_off)
// A、B 都是 row-major，每列 K4 = roundup(K, 4) bytes；C 是 INT32，第 n 個 token 寫到 C + n·ldc·4。
// 格式照 software 的 NPU_README_v2.md。
//
// 共用一個 AXI master，循序進行：
//   LOAD_A ：axi_read_engine 一次讀 M·K4 bytes → A buffer
//   每個 token：
//     LOAD_B ：讀 B + n·K4 的 K4 bytes → B buffer
//     COMPUTE：A entry 0..M·E-1 依序送進 dot_array（E = ceil(K/P)），每列的結果寫進 C buffer
//     WRITE_C：axi_write_engine 把 M words 寫到 C + n·ldc·4
//   最後一個 token 的 BRESP 收到才回 response。
//
// Opt 3 的 int8 模式（cmd_q8_i = 1，NPU 的 RUN_Q8）：
//   LOAD_A 之前先讀 M 個 int32 bias 進 bias buffer（有 bias 時；phase 算 LOAD_A）。
//   COMPUTE 時 dot_array 的結果加上 bias[m] 送進 requant_unit，6 個 cycle 後的 int8 寫進 C buffer
//   的第 (C + n·ldc) mod 4 + m 個 byte，M 個都寫完才離開 COMPUTE。
//   WRITE_C 寫 ceil(((C + n·ldc) mod 4 + M) / 4) 個 words，第一個和最後一個 beat 用 WSTRB 遮掉這列以外的 bytes。
//   ldc 的單位是 byte，C 可以是任何 byte address。
// phase_o 告訴 NPU.v 現在在哪個 phase，給 4 個 cycle counter 用（START 也算進該 phase）。
//
// Buffer 排法：一個 entry 是同一列的 P 個連續 bytes，每列從新的 entry 開始，
// 第 m 列的 word j 寫到 entry m·E + j/(P/4) 的 slot j%(P/4)，用 counter 算，不用除法。
//
// 前提：參數已經由 NPU.v 檢查過（M 1–256、K 1–2048、M·K4 ≤ 65536、N 1–4096、
// M ≤ ldc ≤ 4096、offset 在 [-128, 128]、A、B word aligned，int32 模式 C 也 word aligned；
// int8 模式 bias word aligned、shift 在 [-31, 0]、act_min ≤ act_max）。
module gemm_engine #(
    parameter P = 32                            // dot_array 的 lanes，4–64
) (
    input                       clk,
    input                       rst_n,

    // internal command interface
    input                       cmd_valid_i,
    output                      cmd_ready_o,
    input      [31:0]           cmd_a_addr_i,
    input      [31:0]           cmd_b_addr_i,
    input      [31:0]           cmd_c_addr_i,
    input      [ 8:0]           cmd_m_i,        // 1–256
    input      [11:0]           cmd_k_i,        // 1–2048
    input      [12:0]           cmd_n_i,        // 1–4096
    input      [12:0]           cmd_ldc_i,      // M–4096（RUN 單位 word，RUN_Q8 單位 byte）
    input      signed [8:0]     cmd_a_off_i,
    input      signed [8:0]     cmd_b_off_i,
    input                       cmd_q8_i,       // 1：int8 模式（RUN_Q8）
    input      [31:0]           cmd_bias_addr_i,
    input                       cmd_bias_en_i,  // int8 模式才有意義
    input      [30:0]           cmd_mult_i,
    input      [ 4:0]           cmd_rshift_i,   // -shift，0–31
    input      signed [7:0]     cmd_out_off_i,
    input      signed [7:0]     cmd_act_min_i,
    input      signed [7:0]     cmd_act_max_i,

    output                      busy_o,
    output     [ 3:0]           phase_o,        // {WRITE_C, COMPUTE, LOAD_B, LOAD_A}，最多一個是 1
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
    output     [ 3:0]           M_AXI_WSTRB,
    output                      M_AXI_WLAST,
    output                      M_AXI_WVALID,
    input                       M_AXI_WREADY,
    input      [ 1:0]           M_AXI_BRESP,
    input                       M_AXI_BVALID,
    output                      M_AXI_BREADY
);

    localparam WORDS   = P / 4;                 // 一個 entry 的 32-bit words
    localparam SLOT_W  = (WORDS > 1) ? $clog2(WORDS) : 1;   // P = 4 時 slot 固定是 0
    localparam LOG_P   = $clog2(P);
    localparam LANE_W  = $clog2(P + 1);
    localparam E_W     = 12 - LOG_P;            // E 最多 2048/P
    localparam A_DEPTH = 65536 / P + ((P > 4) ? 256 : 0);   // P > 4 時每列最多多佔 1 個 entry，M ≤ 256
    localparam A_AW    = $clog2(A_DEPTH);
    localparam B_DEPTH = 2048 / P;
    localparam B_AW    = $clog2(B_DEPTH);

    localparam [LANE_W-1:0] P_LANES = {1'b1, {LOG_P{1'b0}}};   // = P，P 是 2 的次方

    localparam STATE_IDLE    = 4'd0;
    localparam STATE_A_START = 4'd1;
    localparam STATE_A_RUN   = 4'd2;
    localparam STATE_B_START = 4'd3;
    localparam STATE_B_RUN   = 4'd4;
    localparam STATE_COMPUTE = 4'd5;
    localparam STATE_C_START = 4'd6;
    localparam STATE_C_RUN   = 4'd7;
    localparam STATE_RESP    = 4'd8;
    localparam STATE_BIAS_START = 4'd9;
    localparam STATE_BIAS_RUN   = 4'd10;

    localparam ERR_OK    = 2'b00;
    localparam ERR_READ  = 2'b10;
    localparam ERR_WRITE = 2'b11;

    reg [3:0] state_r;

    // command 被接收時 latch。
    reg [31:0]          a_addr_r;
    reg [31:0]          b_addr_r;           // 目前 token 的 B address
    reg [31:0]          c_addr_r;           // 目前 token 的 C address
    reg [ 8:0]          m_r;
    reg [11:0]          k4_r;               // 每列的 bytes
    reg [ 9:0]          w_last_r;           // 每列最後一個 word 的 index，K4/4 - 1
    reg [E_W-1:0]       e_last_r;           // 每列最後一個 entry 的 index，E - 1
    reg [LANE_W-1:0]    lanes_last_r;       // 最後一個 entry 的有效 lanes，K - (E-1)·P
    reg [16:0]          a_bytes_r;          // M·K4
    reg [12:0]          n_last_r;           // N - 1
    reg [14:0]          c_stride_r;         // 下一個 token 的 C 差幾個 bytes：RUN 是 ldc·4，RUN_Q8 是 ldc
    reg signed [8:0]    a_off_r;
    reg signed [8:0]    b_off_r;
    reg                 q8_r;
    reg [31:0]          bias_addr_r;
    reg                 bias_en_r;
    reg [30:0]          rq_mult_r;
    reg [ 4:0]          rq_rshift_r;
    reg [30:0]          rq_mask_r;          // 2^e - 1
    reg signed [7:0]    rq_out_off_r;
    reg signed [7:0]    rq_act_min_r;
    reg signed [7:0]    rq_act_max_r;

    reg [12:0]          n_cnt_r;            // 目前的 token
    reg                 eng_done_seen_r;    // 這個 read phase 的 axi_read_engine 已經成功結束

    /* verilator lint_off UNUSEDSIGNAL */
    wire [12:0] k_plus3      = {1'b0, cmd_k_i} + 13'd3;
    wire [20:0] a_bytes_calc = cmd_m_i * {k_plus3[11:2], 2'b00};
    /* verilator lint_on UNUSEDSIGNAL */
    // E = ceil(K/P)，最後一個 entry 的有效 lanes = K - (E-1)·P
    wire [LOG_P-1:0]  k_mod      = cmd_k_i[LOG_P-1:0];
    wire              k_partial  = (k_mod != {LOG_P{1'b0}});
    wire [E_W-1:0]    e_calc     = cmd_k_i[11:LOG_P] + {{(E_W-1){1'b0}}, k_partial};
    wire [LANE_W-1:0] lanes_calc = k_partial ? {1'b0, k_mod} : P_LANES;

    wire in_idle    = (state_r == STATE_IDLE);
    wire in_a_start = (state_r == STATE_A_START);
    wire in_a_run   = (state_r == STATE_A_RUN);
    wire in_b_start = (state_r == STATE_B_START);
    wire in_b_run   = (state_r == STATE_B_RUN);
    wire in_compute = (state_r == STATE_COMPUTE);
    wire in_c_start = (state_r == STATE_C_START);
    wire in_c_run   = (state_r == STATE_C_RUN);
    wire in_bias_start = (state_r == STATE_BIAS_START);
    wire in_bias_run   = (state_r == STATE_BIAS_RUN);

    assign cmd_ready_o = in_idle;
    assign busy_o      = !in_idle;
    assign phase_o     = {in_c_start || in_c_run, in_compute, in_b_start || in_b_run,
                          in_a_start || in_a_run || in_bias_start || in_bias_run};
    assign rsp_valid_o = (state_r == STATE_RESP);

    wire cmd_fire = cmd_valid_i && cmd_ready_o;

    // ---------------- AXI read（bias、LOAD_A 與 LOAD_B 共用） ----------------
    wire        rd_start = in_a_start || in_b_start || in_bias_start;
    wire [31:0] rd_addr  = in_bias_start ? bias_addr_r : (in_a_start ? a_addr_r : b_addr_r);
    wire [16:0] rd_bytes = in_bias_start ? {6'd0, m_r, 2'b00} : (in_a_start ? a_bytes_r : {5'd0, k4_r});

    wire        eng_done;
    wire        eng_err;
    wire        beat_valid;
    wire [31:0] beat_data;

    // 下游每個 cycle 都能收（寫進 buffer），所以 beat_ready 接 1。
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

    // R channel 的資料先進一級 register，RDATA 直接進 flip-flop，再寫進 buffer。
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

    // ---------------- buffer 寫入：LOAD_A、LOAD_B 共用 counters，START 時清 0 ----------------
    reg [ 9:0]          w_word_r;           // 這列的第幾個 word
    reg [SLOT_W-1:0]    w_slot_r;
    reg [A_AW-1:0]      w_entry_r;
    reg [ 8:0]          w_row_r;            // 已寫完的列數

    wire a_wr_en   = in_a_run && beat_v_r;
    wire b_wr_en   = in_b_run && beat_v_r;
    wire w_row_end = (w_word_r == w_last_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_word_r  <= 10'd0;
            w_slot_r  <= {SLOT_W{1'b0}};
            w_entry_r <= {A_AW{1'b0}};
            w_row_r   <= 9'd0;
        end else if (in_a_start || in_b_start) begin
            w_word_r  <= 10'd0;
            w_slot_r  <= {SLOT_W{1'b0}};
            w_entry_r <= {A_AW{1'b0}};
            w_row_r   <= 9'd0;
        end else if (a_wr_en || b_wr_en) begin
            if (w_row_end) begin
                // 下一列從新的 entry 開始
                w_word_r  <= 10'd0;
                w_slot_r  <= {SLOT_W{1'b0}};
                w_entry_r <= w_entry_r + 1'b1;
                w_row_r   <= w_row_r + 9'd1;
            end else begin
                w_word_r <= w_word_r + 10'd1;
                if (WORDS == 1) begin
                    w_entry_r <= w_entry_r + 1'b1;  // 一個 entry 只有一個 word
                end else begin
                    w_slot_r <= w_slot_r + 1'b1;   // P/4 是 2 的次方，最後一塊之後自然回到 0
                    if (&w_slot_r)
                        w_entry_r <= w_entry_r + 1'b1;
                end
            end
        end
    end

    // ---------------- COMPUTE：依序讀 A entry 0..M·E-1，B entry 0..E-1 循環 ----------------
    reg [A_AW-1:0]      r_entry_r;
    reg [E_W-1:0]       r_e_r;              // 這列的第幾個 entry
    reg [ 8:0]          r_row_r;            // 已送出的列數

    wire issue  = in_compute && (r_row_r != m_r);
    wire r_last = (r_e_r == e_last_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_entry_r <= {A_AW{1'b0}};
            r_e_r     <= {E_W{1'b0}};
            r_row_r   <= 9'd0;
        end else if (in_b_start) begin
            r_entry_r <= {A_AW{1'b0}};
            r_e_r     <= {E_W{1'b0}};
            r_row_r   <= 9'd0;
        end else if (issue) begin
            r_entry_r <= r_entry_r + 1'b1;
            if (r_last) begin
                r_e_r   <= {E_W{1'b0}};
                r_row_r <= r_row_r + 9'd1;
            end else begin
                r_e_r   <= r_e_r + 1'b1;
            end
        end
    end

    // buffer 是 registered read，資料晚一個 cycle 出來，control 也晚一個 cycle 再送進 dot_array。
    reg                 iss_v_r;
    reg                 iss_first_r;
    reg                 iss_last_r;
    reg [LANE_W-1:0]    iss_lanes_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            iss_v_r     <= 1'b0;
            iss_first_r <= 1'b0;
            iss_last_r  <= 1'b0;
            iss_lanes_r <= {LANE_W{1'b0}};
        end else begin
            iss_v_r     <= issue;
            iss_first_r <= (r_e_r == {E_W{1'b0}});
            iss_last_r  <= r_last;
            iss_lanes_r <= r_last ? lanes_last_r : P_LANES;
        end
    end

    wire [8*P-1:0] a_entry;
    wire [8*P-1:0] b_entry;

    tile_buffer #(
        .P     (P),
        .DEPTH (A_DEPTH)
    ) u_a_buffer (
        .clk       (clk),
        .wr_en_i   (a_wr_en),
        .wr_addr_i (w_entry_r),
        .wr_slot_i (w_slot_r),
        .wr_data_i (beat_d_r),
        .rd_addr_i (r_entry_r),
        .rd_data_o (a_entry)
    );

    tile_buffer #(
        .P     (P),
        .DEPTH (B_DEPTH)
    ) u_b_buffer (
        .clk       (clk),
        .wr_en_i   (b_wr_en),
        .wr_addr_i (w_entry_r[B_AW-1:0]),
        .wr_slot_i (w_slot_r),
        .wr_data_i (beat_d_r),
        .rd_addr_i (r_e_r[B_AW-1:0]),
        .rd_data_o (b_entry)
    );

    wire signed [31:0] res;
    wire               res_valid;

    dot_array #(
        .P (P)
    ) u_dot_array (
        .clk            (clk),
        .rst_n          (rst_n),
        .valid_i        (iss_v_r),
        .first_i        (iss_first_r),
        .last_i         (iss_last_r),
        .lanes_i        (iss_lanes_r),
        .a_entry_i      (a_entry),
        .b_entry_i      (b_entry),
        .a_off_i        (a_off_r),
        .b_off_i        (b_off_r),
        .result_o       (res),
        .result_valid_o (res_valid)
    );

    // ---------------- bias buffer（int8 模式）：M 個 int32，LOAD_A 之前讀進來 ----------------
    reg [ 8:0] bias_w_r;        // 已寫進 bias buffer 的 words

    (* ram_style = "distributed" *) reg [31:0] bias_mem [0:255];

    wire bias_wr_en = in_bias_run && beat_v_r;

    always @(posedge clk) begin
        if (bias_wr_en)
            bias_mem[bias_w_r[7:0]] <= beat_d_r;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            bias_w_r <= 9'd0;
        else if (in_bias_start)
            bias_w_r <= 9'd0;
        else if (bias_wr_en)
            bias_w_r <= bias_w_r + 9'd1;
    end

    // ---------------- requant_unit（int8 模式） ----------------
    reg  [ 8:0] res_cnt_r;      // COMPUTE 收到的 dot_array 結果，也是下一個結果的 m

    wire        res_take = in_compute && res_valid;
    wire [31:0] bias_rd  = bias_en_r ? bias_mem[res_cnt_r[7:0]] : 32'd0;
    wire        rq_valid;
    wire [ 7:0] rq_q;

    requant_unit u_requant_unit (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_i   (res_take && q8_r),
        .acc_i     (res),
        .bias_i    (bias_rd),
        .mult_i    (rq_mult_r),
        .rshift_i  (rq_rshift_r),
        .mask_i    (rq_mask_r),
        .out_off_i (rq_out_off_r),
        .act_min_i (rq_act_min_r),
        .act_max_i (rq_act_max_r),
        .valid_o   (rq_valid),
        .q_o       (rq_q)
    );

    // ---------------- C buffer：一個 token 的 M 個結果 ----------------
    // 4 個 byte lane 各一塊 LUTRAM，asynchronous read，WDATA 跟著 index 直接變。
    // int32 模式：結果 m 寫進 word m 的 4 個 lanes。
    // int8 模式：結果 m 寫進 byte c_pos = (C + n·ldc) mod 4 + m，也就是 word c_pos/4 的 lane c_pos%4，
    //            這樣 word 0 就是這列第一個 AXI beat。
    reg  [ 8:0] c_pos_r;        // int8 模式：下一個結果的 byte 位置，0–258
    reg  [ 8:0] q_cnt_r;        // int8 模式：已寫進 C buffer 的結果
    reg  [ 7:0] c_idx_r;        // WRITE_C：下一個要寫的 word

    wire        c_wr32  = res_take && !q8_r;
    wire [ 7:0] c_wr_idx = q8_r ? {1'b0, c_pos_r[8:2]} : res_cnt_r[7:0];
    wire [31:0] c_wr_data = q8_r ? {4{rq_q}} : res;
    wire [ 3:0] c_lane_we = c_wr32 ? 4'b1111 :
                            (rq_valid ? (4'b0001 << c_pos_r[1:0]) : 4'b0000);
    wire [31:0] c_rd_data;

    genvar gl;
    generate
        for (gl = 0; gl < 4; gl = gl + 1) begin : g_c_lane
            (* ram_style = "distributed" *) reg [7:0] lane_mem [0:255];

            always @(posedge clk) begin
                if (c_lane_we[gl])
                    lane_mem[c_wr_idx] <= c_wr_data[8*gl +: 8];
            end

            assign c_rd_data[8*gl +: 8] = lane_mem[c_idx_r];
        end
    endgenerate

    // WRITE_C 的 words 和 WSTRB。int8 模式：這列從 byte c_off 開始、到 c_off + M - 1 結束。
    wire [ 1:0] c_off      = c_addr_r[1:0];
    wire [ 9:0] c_end      = {8'd0, c_off} + {1'b0, m_r} - 10'd1;     // 這列最後一個 byte 的位置
    wire [ 7:0] c_last_idx = c_end[9:2];                               // 最後一個 word
    wire [10:0] wr_len     = q8_r ? {3'd0, c_last_idx} + 11'd1 : {2'd0, m_r};
    wire [ 3:0] strb_first = 4'b1111 << c_off;
    wire [ 3:0] strb_last  = 4'b1111 >> (2'd3 - c_end[1:0]);

    assign M_AXI_WSTRB = !q8_r ? 4'b1111 :
                         ((c_idx_r == 8'd0) ? strb_first : 4'b1111) &
                         ((c_idx_r == c_last_idx) ? strb_last : 4'b1111);

    // ---------------- AXI write（WRITE_C） ----------------
    wire wr_done;
    wire wr_err;
    wire wdata_ready;

    /* verilator lint_off PINCONNECTEMPTY */
    axi_write_engine u_axi_write_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (in_c_start),
        .addr_i        (c_addr_r),
        .len_i         (wr_len),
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

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            res_cnt_r <= 9'd0;
            c_pos_r   <= 9'd0;
            q_cnt_r   <= 9'd0;
            c_idx_r   <= 8'd0;
        end else begin
            if (in_b_start)
                res_cnt_r <= 9'd0;
            else if (res_take)
                res_cnt_r <= res_cnt_r + 9'd1;

            if (in_b_start) begin
                c_pos_r <= {7'd0, c_off};
                q_cnt_r <= 9'd0;
            end else if (rq_valid) begin
                c_pos_r <= c_pos_r + 9'd1;
                q_cnt_r <= q_cnt_r + 9'd1;
            end

            if (in_c_start)
                c_idx_r <= 8'd0;
            else if (in_c_run && wdata_ready)
                c_idx_r <= c_idx_r + 8'd1;
        end
    end

    // ---------------- controller ----------------
    // 每個 read phase 要等兩件事：axi_read_engine 成功結束，以及最後一筆資料真的寫進 buffer。
    wire eng_ok_seen = eng_done_seen_r || (eng_done && !eng_err);
    wire eng_failed  = eng_done && eng_err;
    wire bias_complete = eng_ok_seen && (bias_w_r == m_r);
    wire a_complete  = eng_ok_seen && (w_row_r == m_r);
    wire b_complete  = eng_ok_seen && (w_row_r == 9'd1);
    wire n_last      = (n_cnt_r == n_last_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r         <= STATE_IDLE;
            a_addr_r        <= 32'd0;
            b_addr_r        <= 32'd0;
            c_addr_r        <= 32'd0;
            m_r             <= 9'd0;
            k4_r            <= 12'd0;
            w_last_r        <= 10'd0;
            e_last_r        <= {E_W{1'b0}};
            lanes_last_r    <= {LANE_W{1'b0}};
            a_bytes_r       <= 17'd0;
            n_last_r        <= 13'd0;
            c_stride_r      <= 15'd0;
            a_off_r         <= 9'sd0;
            b_off_r         <= 9'sd0;
            q8_r            <= 1'b0;
            bias_addr_r     <= 32'd0;
            bias_en_r       <= 1'b0;
            rq_mult_r       <= 31'd0;
            rq_rshift_r     <= 5'd0;
            rq_mask_r       <= 31'd0;
            rq_out_off_r    <= 8'sd0;
            rq_act_min_r    <= 8'sd0;
            rq_act_max_r    <= 8'sd0;
            n_cnt_r         <= 13'd0;
            eng_done_seen_r <= 1'b0;
            rsp_err_o       <= ERR_OK;
        end else begin
            case (state_r)
                STATE_IDLE: begin
                    if (cmd_fire) begin
                        a_addr_r     <= cmd_a_addr_i;
                        b_addr_r     <= cmd_b_addr_i;
                        c_addr_r     <= cmd_c_addr_i;
                        m_r          <= cmd_m_i;
                        k4_r         <= {k_plus3[11:2], 2'b00};
                        w_last_r     <= k_plus3[11:2] - 10'd1;
                        e_last_r     <= e_calc - 1'b1;
                        lanes_last_r <= lanes_calc;
                        a_bytes_r    <= a_bytes_calc[16:0];
                        n_last_r     <= cmd_n_i - 13'd1;
                        c_stride_r   <= cmd_q8_i ? {2'd0, cmd_ldc_i} : {cmd_ldc_i, 2'b00};
                        a_off_r      <= cmd_a_off_i;
                        b_off_r      <= cmd_b_off_i;
                        q8_r         <= cmd_q8_i;
                        bias_addr_r  <= cmd_bias_addr_i;
                        bias_en_r    <= cmd_q8_i && cmd_bias_en_i;
                        rq_mult_r    <= cmd_mult_i;
                        rq_rshift_r  <= cmd_rshift_i;
                        rq_mask_r    <= ~(31'h7FFF_FFFF << cmd_rshift_i);
                        rq_out_off_r <= cmd_out_off_i;
                        rq_act_min_r <= cmd_act_min_i;
                        rq_act_max_r <= cmd_act_max_i;
                        n_cnt_r      <= 13'd0;
                        rsp_err_o    <= ERR_OK;
                        state_r      <= (cmd_q8_i && cmd_bias_en_i) ? STATE_BIAS_START : STATE_A_START;
                    end
                end

                STATE_BIAS_START: begin
                    eng_done_seen_r <= 1'b0;
                    state_r         <= STATE_BIAS_RUN;
                end

                STATE_BIAS_RUN: begin
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (bias_complete) begin
                        state_r <= STATE_A_START;
                    end
                end

                STATE_A_START: begin
                    eng_done_seen_r <= 1'b0;
                    state_r         <= STATE_A_RUN;
                end

                STATE_A_RUN: begin
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (a_complete) begin
                        state_r <= STATE_B_START;
                    end
                end

                STATE_B_START: begin
                    eng_done_seen_r <= 1'b0;
                    state_r         <= STATE_B_RUN;
                end

                STATE_B_RUN: begin
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (b_complete) begin
                        state_r <= STATE_COMPUTE;
                    end
                end

                // M 個結果都寫進 C buffer 才開始寫回（int8 模式要等 requant_unit 的 M 個輸出）
                STATE_COMPUTE: begin
                    if (q8_r ? (q_cnt_r == m_r) : (res_cnt_r == m_r))
                        state_r <= STATE_C_START;
                end

                STATE_C_START: begin
                    state_r <= STATE_C_RUN;
                end

                STATE_C_RUN: begin
                    if (wr_done) begin
                        if (wr_err) begin
                            rsp_err_o <= ERR_WRITE;
                            state_r   <= STATE_RESP;
                        end else if (n_last) begin
                            state_r <= STATE_RESP;
                        end else begin
                            n_cnt_r  <= n_cnt_r + 13'd1;
                            b_addr_r <= b_addr_r + {20'd0, k4_r};
                            c_addr_r <= c_addr_r + {17'd0, c_stride_r};
                            state_r  <= STATE_B_START;
                        end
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
