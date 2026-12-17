`timescale 1ns / 1ps

// v3 Opt E：attention 的 softmax 在 NPU 裡做，格式和語意照 software 的 NPU_README.md 第 21 節。
// 一列 C 個 int8（1 ≤ C ≤ 128）：
//   v[c] = LUT[x[c] + 128]（MUL、mask ADD、ADD 疊成的 table），m = max v，d = m - v[c]（0–255）
//   sum  = Σ acc(EXP0[d])，acc(e) = e < 0 ? 0 : (e + 2^11) >> 12
//   ss、e：GetReciprocal(sum, 12) 的 Newton-Raphson，一個 32×32 乘法器依序做 7 次 SRDHM
//   out[c] = EXP0[d] < 0 ? -128 : clamp(RDBPOT(SRDHM(ss, EXP0[d]), e) - 128)
// 和 sw/project/npu_emu.cc 的 sm_row 一樣（那邊有每一步和 TFLM 的對應）。
//
// SM_LOAD 把 table 讀進來（LUT 64 words、EXP0 256 words，各 4 份，一個 cycle 可以查 4 個元素）。
// SM_RUN 時三件事同時進行：
//   reader：整段 input（rows_in·C bytes，連續）用一次 axi_read_engine 讀進 512 bytes 的環形 buffer（IB），
//           寫進去之前先查 LUT，所以 IB 存的是 v。還沒用完的列不會被蓋掉（beat_ready 跟著剩下的空間）。
//   compute：一列分 MAX、SUM、RECIP、OUT 四段，MAX、SUM、OUT 一個 cycle 處理一個 word（4 個元素），
//           OUT 的結果寫進 output buffer（OB，兩個 slot，各 32 words）。
//   writer：OB 的一個 slot 滿了就用 axi_write_engine 寫到 dst + r·stride，最後一個 word 用 WSTRB 只寫 C 以內的 bytes。
// mode bit 0（repeat）：只讀、只算第 0 列，writer 把同一個 slot 寫 rows 次（2c 的 const_row）。
// IB 的列從 r·C 開始，不一定對齊 word：4 個 byte lane 各自算 address，讀出來再轉到 lane 0–3。
//
// 前提：參數已經由 params_ok_o 檢查過（NPU.v 在 SM_RUN 時看）：
//   1 ≤ C ≤ 128、1 ≤ rows ≤ 1024、src、dst word aligned、stride 是 4 的倍數且 < 65536。
//   src 和 dst 的範圍不能重疊（reader 會先讀到後面的列）。
module softmax_engine (
    input               clk,
    input               rst_n,

    // SM_SET：idx 0–5，其他 idx 忽略
    input               set_valid_i,
    input      [31:0]   set_idx_i,
    input      [31:0]   set_val_i,

    output              params_ok_o,

    // internal command interface：IDLE 時一定接收
    input               cmd_valid_i,
    input               cmd_load_i,     // 1：SM_LOAD，0：SM_RUN
    input      [31:0]   cmd_tab_i,      // SM_LOAD 的 table address（word aligned，NPU.v 檢查）
    output              rsp_valid_o,    // pulse 一個 cycle
    output reg [ 1:0]   rsp_err_o,      // 00 OK、10 AXI read error、11 AXI write error

    // AXI4 AR / R
    output     [31:0]   M_AXI_ARADDR,
    output     [ 7:0]   M_AXI_ARLEN,
    output              M_AXI_ARVALID,
    input               M_AXI_ARREADY,
    input      [31:0]   M_AXI_RDATA,
    input      [ 1:0]   M_AXI_RRESP,
    input               M_AXI_RLAST,
    input               M_AXI_RVALID,
    output              M_AXI_RREADY,

    // AXI4 AW / W / B
    output     [31:0]   M_AXI_AWADDR,
    output     [ 7:0]   M_AXI_AWLEN,
    output              M_AXI_AWVALID,
    input               M_AXI_AWREADY,
    output     [31:0]   M_AXI_WDATA,
    output     [ 3:0]   M_AXI_WSTRB,
    output              M_AXI_WLAST,
    output              M_AXI_WVALID,
    input               M_AXI_WREADY,
    input      [ 1:0]   M_AXI_BRESP,
    input               M_AXI_BVALID,
    output              M_AXI_BREADY
);

    localparam STATE_IDLE = 2'd0;
    localparam STATE_LOAD = 2'd1;     // 讀 table
    localparam STATE_RUN  = 2'd2;     // reader、compute、writer 都結束才離開
    localparam STATE_RESP = 2'd3;

    localparam C_IDLE  = 4'd0;
    localparam C_WAIT  = 4'd1;        // 等這一列的 bytes 都進 IB
    localparam C_MAX   = 4'd2;
    localparam C_MAX_D = 4'd3;
    localparam C_SUM   = 4'd4;
    localparam C_SUM_D = 4'd5;
    localparam C_RECIP = 4'd6;
    localparam C_OB    = 4'd7;        // 等 OB 的 slot 空出來
    localparam C_OUT   = 4'd8;
    localparam C_OUT_D = 4'd9;

    localparam W_IDLE = 2'd0;
    localparam W_RUN  = 2'd1;
    localparam W_DONE = 2'd2;

    // RECIP 的步驟：x = 48/17 + SRDHM(hd, -32/17)；三次 {om = 2^29 - SRDHM(hd, x)；x += SAT_SHL2(SRDHM(x, om))}
    localparam R_H     = 3'd0;        // h = clz(sum)、hd
    localparam R_ISSUE = 3'd1;
    localparam R_WAIT  = 3'd2;
    localparam R_CAP   = 3'd3;
    localparam R_FINAL = 3'd4;

    localparam OP_X0 = 2'd0;
    localparam OP_OM = 2'd1;
    localparam OP_X  = 2'd2;

    localparam signed [31:0] K_48_17     = 32'sd1515870810;
    localparam signed [31:0] K_NEG_32_17 = -32'sd1010580540;

    localparam ERR_OK    = 2'b00;
    localparam ERR_READ  = 2'b10;
    localparam ERR_WRITE = 2'b11;

    // ---------------- SM_SET 的參數 ----------------
    reg [31:0] src_r;
    reg [31:0] dst_r;
    reg [31:0] stride_r;
    reg [31:0] cols_r;
    reg [31:0] rows_r;
    /* verilator lint_off UNUSEDSIGNAL */
    reg [31:0] mode_r;                // 只用 bit 0
    /* verilator lint_on UNUSEDSIGNAL */

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            src_r    <= 32'd0;
            dst_r    <= 32'd0;
            stride_r <= 32'd0;
            cols_r   <= 32'd0;
            rows_r   <= 32'd0;
            mode_r   <= 32'd0;
        end else if (set_valid_i) begin
            case (set_idx_i)
                32'd0: src_r    <= set_val_i;
                32'd1: dst_r    <= set_val_i;
                32'd2: stride_r <= set_val_i;
                32'd3: cols_r   <= set_val_i;
                32'd4: rows_r   <= set_val_i;
                32'd5: mode_r   <= set_val_i;
                default: ;
            endcase
        end
    end

    assign params_ok_o = (cols_r != 32'd0) && (cols_r <= 32'd128) && (rows_r != 32'd0) && (rows_r <= 32'd1024) &&
                         (stride_r[1:0] == 2'b00) && (stride_r[31:16] == 16'd0) &&
                         (src_r[1:0] == 2'b00) && (dst_r[1:0] == 2'b00);

    // 下面只在參數檢查過之後用到
    wire        repeat_m = mode_r[0];
    wire [ 7:0] cols     = cols_r[7:0];                       // 1–128
    wire [ 5:0] cw       = cols_r[7:2] + {5'd0, cols_r[1:0] != 2'b00};   // ceil(C / 4)，1–32
    wire [ 5:0] cw_m1    = cw - 6'd1;
    wire [10:0] rows_c   = repeat_m ? 11'd1 : rows_r[10:0];  // 要算的列數
    wire [10:0] rows_w   = rows_r[10:0];                      // 要寫的列數
    /* verilator lint_off UNUSEDSIGNAL */
    wire [18:0] in_bytes = rows_c * {3'd0, cols};             // 最多 131072
    /* verilator lint_on UNUSEDSIGNAL */
    reg  [ 3:0] last_mask;                                    // 一列最後一個 word 的有效 bytes
    always @(*) begin
        case (cols_r[1:0])
            2'd1:    last_mask = 4'b0001;
            2'd2:    last_mask = 4'b0011;
            2'd3:    last_mask = 4'b0111;
            default: last_mask = 4'b1111;
        endcase
    end

    // ---------------- 狀態 ----------------
    reg [1:0]  state_r;
    reg        rd_start_r;
    reg [31:0] rd_addr_r;
    reg [17:0] rd_len_r;
    reg        err_rd_r;
    reg        err_wr_r;
    reg        c_busy_r;
    reg        w_busy_r;
    wire       abort = err_rd_r || err_wr_r;

    wire       loading = (state_r == STATE_LOAD);

    // ---------------- axi_read_engine ----------------
    wire        rd_busy;
    wire        rd_done;
    wire        rd_err;
    wire        rd_beat_valid;
    wire        rd_beat_ready;
    wire [31:0] rd_beat_data;

    axi_read_engine u_rd (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (rd_start_r),
        .addr_i        (rd_addr_r),
        .k_i           (rd_len_r),
        .busy_o        (rd_busy),
        .done_o        (rd_done),
        .err_o         (rd_err),
        .beat_valid_o  (rd_beat_valid),
        .beat_ready_i  (rd_beat_ready),
        .beat_data_o   (rd_beat_data),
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

    // ---------------- reader：beat → LUT → IB ----------------
    reg  [15:0] acc_words_r;          // 收下的 beats
    reg  [15:0] wr_words_r;           // 寫進 IB 的 words
    reg  [16:0] row_base_r;           // 目前這一列在 input 裡的 byte offset（r·C）
    reg         rb_valid_r;
    reg  [31:0] rb_data_r;
    reg  [ 8:0] ld_idx_r;             // SM_LOAD 的第幾個 word

    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] ib_used = acc_words_r - {1'b0, row_base_r[16:2]};
    /* verilator lint_on UNUSEDSIGNAL */
    assign rd_beat_ready = loading || abort || (ib_used[15:7] == 9'd0);   // IB 最多 128 words
    wire   rd_fire       = rd_beat_valid && rd_beat_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rb_valid_r <= 1'b0;
            rb_data_r  <= 32'd0;
        end else begin
            rb_valid_r <= rd_fire;
            if (rd_fire)
                rb_data_r <= rd_beat_data;
        end
    end

    wire       lut_we = loading && rb_valid_r && (ld_idx_r[8:6] == 3'd0);
    wire       exp_we = loading && rb_valid_r && (ld_idx_r[8:6] != 3'd0);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [8:0] ld_eidx = ld_idx_r - 9'd64;
    /* verilator lint_on UNUSEDSIGNAL */
    wire       ib_we  = (state_r == STATE_RUN) && rb_valid_r && !abort;

    // ---------------- compute 的控制 ----------------
    reg  [3:0]  c_state_r;
    reg  [8:0]  s_r;                  // 這一次 issue 的 IB byte address（mod 512）
    reg  [5:0]  iss_i_r;              // 這一次 issue 的 word
    reg  [3:0]  drain_r;
    reg  [10:0] crow_r;               // 已經算完的列
    reg         cs_r;                 // compute 寫的 OB slot
    reg  [1:0]  ob_full_r;
    reg  signed [7:0]  max_r;
    reg  [26:0] sum_r;

    wire issuing   = (c_state_r == C_MAX) || (c_state_r == C_SUM) || (c_state_r == C_OUT);
    wire iss_last  = (iss_i_r == cw_m1);
    wire [3:0] iss_mask = iss_last ? last_mask : 4'b1111;

    // ---------------- IB：4 個 byte lane，各 128 entries ----------------
    wire [6:0] ib_word = s_r[8:2];
    wire [1:0] ib_off  = s_r[1:0];
    reg  [3:0] ib_next;               // bank j < off 的 byte 在下一個 entry
    always @(*) begin
        case (ib_off)
            2'd1:    ib_next = 4'b0001;
            2'd2:    ib_next = 4'b0011;
            2'd3:    ib_next = 4'b0111;
            default: ib_next = 4'b0000;
        endcase
    end
    wire [7:0] ib_q   [0:3];          // bank j 讀出來的 byte
    wire [7:0] lut_b  [0:3];          // reader lane j 查 LUT 的結果
    wire [31:0] e_q   [0:3];          // EXP0 lane j（s2）

    // s1：IB 讀出、轉到 lane 0–3
    reg         s1_valid_r;
    reg  [31:0] s1_v_r;
    reg  [ 3:0] s1_mask_r;
    reg  [ 4:0] s1_wi_r;

    genvar j;
    generate
        for (j = 0; j < 4; j = j + 1) begin : g_lane
            // LUT copy j：64 × 32，SM_LOAD 寫，reader 的 lane j 讀
            (* ram_style = "distributed" *) reg [31:0] lut_mem [0:63];
            wire [7:0]  lidx = rb_data_r[8 * j +: 8] ^ 8'h80;
            wire [5:0]  la   = loading ? ld_idx_r[5:0] : lidx[7:2];
            always @(posedge clk)
                if (lut_we)
                    lut_mem[la] <= rb_data_r;
            wire [31:0] lw   = lut_mem[la];
            assign lut_b[j]  = lw[8 * lidx[1:0] +: 8];

            // IB bank j：bytes 4k + j 放在 entry k mod 128
            (* ram_style = "distributed" *) reg [7:0] ib_mem [0:127];
            always @(posedge clk)
                if (ib_we)
                    ib_mem[wr_words_r[6:0]] <= lut_b[j];
            wire [6:0]  ra   = ib_word + {6'd0, ib_next[j]};
            assign ib_q[j]   = ib_mem[ra];

            // EXP0 copy j：256 × 32，SM_LOAD 寫，SUM、OUT 的 lane j 讀（同步讀，結果在 s2）
            (* ram_style = "distributed" *) reg [31:0] e_mem [0:255];
            wire [7:0]  dd   = max_r - s1_v_r[8 * j +: 8];         // d = m - v，0–255
            wire [7:0]  ea   = loading ? ld_eidx[7:0] : dd;
            reg  [31:0] e_q_r;
            always @(posedge clk) begin
                if (exp_we)
                    e_mem[ea] <= rb_data_r;
                e_q_r <= e_mem[ea];
            end
            assign e_q[j] = e_q_r;
        end
    endgenerate

    // 轉 lane：輸出 lane l = bank (off + l) mod 4
    reg [31:0] ib_rot;
    always @(*) begin
        case (ib_off)
            2'd0:    ib_rot = {ib_q[3], ib_q[2], ib_q[1], ib_q[0]};
            2'd1:    ib_rot = {ib_q[0], ib_q[3], ib_q[2], ib_q[1]};
            2'd2:    ib_rot = {ib_q[1], ib_q[0], ib_q[3], ib_q[2]};
            default: ib_rot = {ib_q[2], ib_q[1], ib_q[0], ib_q[3]};
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid_r <= 1'b0;
            s1_v_r     <= 32'd0;
            s1_mask_r  <= 4'd0;
            s1_wi_r    <= 5'd0;
        end else begin
            s1_valid_r <= issuing;
            if (issuing) begin
                s1_v_r    <= ib_rot;
                s1_mask_r <= iss_mask;
                s1_wi_r   <= iss_i_r[4:0];
            end
        end
    end

    // ---------------- MAX：s1 直接更新 max_r ----------------
    function signed [7:0] max8;
        input signed [7:0] a;
        input signed [7:0] b;
        begin
            max8 = (a > b) ? a : b;
        end
    endfunction

    wire signed [7:0] mv0 = s1_mask_r[0] ? $signed(s1_v_r[ 7: 0]) : -8'sd128;
    wire signed [7:0] mv1 = s1_mask_r[1] ? $signed(s1_v_r[15: 8]) : -8'sd128;
    wire signed [7:0] mv2 = s1_mask_r[2] ? $signed(s1_v_r[23:16]) : -8'sd128;
    wire signed [7:0] mv3 = s1_mask_r[3] ? $signed(s1_v_r[31:24]) : -8'sd128;
    wire signed [7:0] max4 = max8(max8(mv0, mv1), max8(mv2, mv3));

    // ---------------- SUM：s2（EXP0）→ s3（4 個 acc 的和）→ sum_r ----------------
    reg        s2_valid_r;
    reg [3:0]  s2_mask_r;
    reg [4:0]  s2_wi_r;
    reg        s3_valid_r;
    reg [21:0] s3_sum_r;

    /* verilator lint_off UNUSEDSIGNAL */
    function [19:0] acc_of;
        input [31:0] e;
        input        en;
        reg   [31:0] t;
        begin
            t      = e + 32'd2048;
            acc_of = (en && !e[31]) ? t[31:12] : 20'd0;
        end
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    wire [21:0] acc4 = {2'b0, acc_of(e_q[0], s2_mask_r[0])} + {2'b0, acc_of(e_q[1], s2_mask_r[1])} +
                       {2'b0, acc_of(e_q[2], s2_mask_r[2])} + {2'b0, acc_of(e_q[3], s2_mask_r[3])};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid_r <= 1'b0;
            s2_mask_r  <= 4'd0;
            s2_wi_r    <= 5'd0;
            s3_valid_r <= 1'b0;
            s3_sum_r   <= 22'd0;
        end else begin
            s2_valid_r <= s1_valid_r;
            s2_mask_r  <= s1_mask_r;
            s2_wi_r    <= s1_wi_r;
            s3_valid_r <= s2_valid_r && (c_state_r == C_SUM || c_state_r == C_SUM_D);
            s3_sum_r   <= acc4;
        end
    end

    // ---------------- RECIP：一個 signed 32×32 乘法器 ----------------
    reg  [2:0]  r_state_r;
    reg  [1:0]  r_op_r;
    reg  [1:0]  r_iter_r;
    reg  [1:0]  r_wait_r;
    reg  [4:0]  h_r;
    reg  signed [31:0] hd_r;
    reg  signed [31:0] x_r;
    reg  signed [31:0] om_r;
    reg  signed [31:0] ra_r;
    reg  signed [31:0] rb_r;
    reg  signed [63:0] rp1_r;
    reg  signed [63:0] rp2_r;
    reg  signed [31:0] ss_r;
    reg  [4:0]  e_r;
    reg  [30:0] emask_r;              // 2^e - 1

    // SRDHM：floor((a·b + 2^30) / 2^31) 的低 32 bits
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [63:0] rp_round = rp2_r + 64'sd1073741824;
    /* verilator lint_on UNUSEDSIGNAL */
    wire signed [31:0] r_res    = rp_round[62:31];

    // gemmlowp 的 SaturatingRoundingMultiplyByPOT<2>、<1>
    function signed [31:0] sat_shl2;
        input signed [31:0] v;
        begin
            if (v > 32'sd536870911)
                sat_shl2 = 32'sh7FFF_FFFF;
            else if (v < -32'sd536870911)
                sat_shl2 = 32'sh8000_0000;
            else
                sat_shl2 = v <<< 2;
        end
    endfunction

    function signed [31:0] sat_shl1;
        input signed [31:0] v;
        begin
            if (v > 32'sd1073741823)
                sat_shl1 = 32'sh7FFF_FFFF;
            else if (v < -32'sd1073741823)
                sat_shl1 = 32'sh8000_0000;
            else
                sat_shl1 = v <<< 1;
        end
    endfunction

    // h = clz(sum)，sum < 2^27 所以 h ≥ 5；sum = 0 時給 31
    reg [4:0] h_calc;
    integer   b;
    always @(*) begin
        h_calc = 5'd31;
        for (b = 0; b < 27; b = b + 1)
            if (sum_r[b])
                h_calc = 5'd31 - b[4:0];
    end
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] sum_sh = {5'd0, sum_r} << h_calc;
    wire [ 5:0] e_calc = 6'd35 - {1'b0, h_r};               // h ≥ 5，e = 4–30
    /* verilator lint_on UNUSEDSIGNAL */

    always @(posedge clk) begin
        rp1_r <= ra_r * rb_r;
        rp2_r <= rp1_r;
    end

    // ---------------- OUT：s3（乘）→ s4 → s5（SRDHM）→ s6（RDBPOT）→ OB ----------------
    reg         s3o_valid_r;
    reg  [ 4:0] s3o_wi_r;
    reg  [ 3:0] s3o_neg_r;
    reg         s4_valid_r;
    reg  [ 4:0] s4_wi_r;
    reg  [ 3:0] s4_neg_r;
    reg         s5_valid_r;
    reg  [ 4:0] s5_wi_r;
    reg  [ 3:0] s5_neg_r;
    reg         s6_valid_r;
    reg  [ 4:0] s6_wi_r;
    reg  [ 3:0] s6_neg_r;
    wire [ 7:0] o_b [0:3];

    generate
        for (j = 0; j < 4; j = j + 1) begin : g_out
            reg  signed [63:0] m1_r;
            reg  signed [63:0] m2_r;
            reg  signed [31:0] y_r;
            reg  signed [31:0] q_r;
            reg                rnd_r;
            /* verilator lint_off UNUSEDSIGNAL */
            wire signed [63:0] m_round = m2_r + 64'sd1073741824;
            /* verilator lint_on UNUSEDSIGNAL */
            wire        [30:0] rem     = y_r[30:0] & emask_r;
            wire        [31:0] thr     = {2'b0, emask_r[30:1]} + {31'd0, y_r[31]};

            always @(posedge clk) begin
                m1_r  <= ss_r * $signed(e_q[j]);
                m2_r  <= m1_r;
                y_r   <= m_round[62:31];
                q_r   <= y_r >>> e_r;
                rnd_r <= ({1'b0, rem} > thr);
            end

            // z = q + rnd，out = clamp(z - 128)
            /* verilator lint_off UNUSEDSIGNAL */
            wire signed [32:0] z  = {q_r[31], q_r} + {32'd0, rnd_r};
            /* verilator lint_on UNUSEDSIGNAL */
            wire signed [32:0] zo = z - 33'sd128;
            assign o_b[j] = s6_neg_r[j]           ? 8'h80 :
                            (zo < -33'sd128)      ? 8'h80 :
                            (zo > 33'sd127)       ? 8'h7F : zo[7:0];
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3o_valid_r <= 1'b0;
            s3o_wi_r    <= 5'd0;
            s3o_neg_r   <= 4'd0;
            s4_valid_r  <= 1'b0;
            s4_wi_r     <= 5'd0;
            s4_neg_r    <= 4'd0;
            s5_valid_r  <= 1'b0;
            s5_wi_r     <= 5'd0;
            s5_neg_r    <= 4'd0;
            s6_valid_r  <= 1'b0;
            s6_wi_r     <= 5'd0;
            s6_neg_r    <= 4'd0;
        end else begin
            s3o_valid_r <= s2_valid_r && (c_state_r == C_OUT || c_state_r == C_OUT_D);
            s3o_wi_r    <= s2_wi_r;
            s3o_neg_r   <= {e_q[3][31], e_q[2][31], e_q[1][31], e_q[0][31]};
            s4_valid_r  <= s3o_valid_r;
            s4_wi_r     <= s3o_wi_r;
            s4_neg_r    <= s3o_neg_r;
            s5_valid_r  <= s4_valid_r;
            s5_wi_r     <= s4_wi_r;
            s5_neg_r    <= s4_neg_r;
            s6_valid_r  <= s5_valid_r;
            s6_wi_r     <= s5_wi_r;
            s6_neg_r    <= s5_neg_r;
        end
    end

    // ---------------- OB：2 slots × 32 words ----------------
    reg        ws_r;                  // writer 讀的 slot
    reg  [4:0] wi_r;                  // writer 的 word
    (* ram_style = "distributed" *) reg [31:0] ob_mem [0:63];
    always @(posedge clk)
        if (s6_valid_r)
            ob_mem[{cs_r, s6_wi_r}] <= {o_b[3], o_b[2], o_b[1], o_b[0]};
    wire [31:0] ob_q = ob_mem[{ws_r, wi_r}];

    // ---------------- axi_write_engine ----------------
    reg        wr_start_r;
    reg [31:0] waddr_r;
    reg [10:0] wrow_r;
    reg [1:0]  w_state_r;
    wire       wr_busy;
    wire       wr_done;
    wire       wr_err;
    wire       wr_ready;

    axi_write_engine u_wr (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (wr_start_r),
        .addr_i        (waddr_r),
        .len_i         ({5'd0, cw}),
        .busy_o        (wr_busy),
        .done_o        (wr_done),
        .err_o         (wr_err),
        .wdata_valid_i (w_state_r == W_RUN),
        .wdata_i       (ob_q),
        .wdata_ready_o (wr_ready),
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

    assign M_AXI_WSTRB = ({1'b0, wi_r} == cw_m1[5:0]) ? last_mask : 4'b1111;

    // ---------------- 主狀態、reader 計數、compute、writer ----------------
    wire row_ready = ({1'b0, wr_words_r, 2'b00} >= {2'b0, row_base_r} + {11'd0, cols});
    wire c_out_done = (c_state_r == C_OUT_D) && (drain_r == 4'd0);
    wire w_row_done = (w_state_r == W_RUN) && wr_done && !wr_err;

    assign rsp_valid_o = (state_r == STATE_RESP);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r     <= STATE_IDLE;
            rd_start_r  <= 1'b0;
            rd_addr_r   <= 32'd0;
            rd_len_r    <= 18'd0;
            err_rd_r    <= 1'b0;
            err_wr_r    <= 1'b0;
            c_busy_r    <= 1'b0;
            w_busy_r    <= 1'b0;
            rsp_err_o   <= ERR_OK;
            acc_words_r <= 16'd0;
            wr_words_r  <= 16'd0;
            ld_idx_r    <= 9'd0;
            row_base_r  <= 17'd0;
            c_state_r   <= C_IDLE;
            s_r         <= 9'd0;
            iss_i_r     <= 6'd0;
            drain_r     <= 4'd0;
            crow_r      <= 11'd0;
            cs_r        <= 1'b0;
            ob_full_r   <= 2'b00;
            max_r       <= -8'sd128;
            sum_r       <= 27'd0;
            r_state_r   <= R_H;
            r_op_r      <= OP_X0;
            r_iter_r    <= 2'd0;
            r_wait_r    <= 2'd0;
            h_r         <= 5'd0;
            hd_r        <= 32'sd0;
            x_r         <= 32'sd0;
            om_r        <= 32'sd0;
            ra_r        <= 32'sd0;
            rb_r        <= 32'sd0;
            ss_r        <= 32'sd0;
            e_r         <= 5'd0;
            emask_r     <= 31'd0;
            w_state_r   <= W_IDLE;
            ws_r        <= 1'b0;
            wi_r        <= 5'd0;
            wr_start_r  <= 1'b0;
            waddr_r     <= 32'd0;
            wrow_r      <= 11'd0;
        end else begin
            rd_start_r <= 1'b0;
            wr_start_r <= 1'b0;

            // reader 計數
            if (rd_fire)
                acc_words_r <= acc_words_r + 16'd1;
            if (ib_we)
                wr_words_r <= wr_words_r + 16'd1;
            if (loading && rb_valid_r)
                ld_idx_r <= ld_idx_r + 9'd1;
            if (rd_done && rd_err)
                err_rd_r <= 1'b1;

            // ---------------- 主狀態 ----------------
            case (state_r)
                STATE_IDLE: begin
                    if (cmd_valid_i) begin
                        rd_start_r  <= 1'b1;
                        err_rd_r    <= 1'b0;
                        err_wr_r    <= 1'b0;
                        acc_words_r <= 16'd0;
                        wr_words_r  <= 16'd0;
                        ld_idx_r    <= 9'd0;
                        if (cmd_load_i) begin
                            rd_addr_r <= cmd_tab_i;
                            rd_len_r  <= 18'd1280;
                            state_r   <= STATE_LOAD;
                        end else begin
                            rd_addr_r  <= src_r;
                            rd_len_r   <= in_bytes[17:0];
                            row_base_r <= 17'd0;
                            c_busy_r   <= 1'b1;
                            c_state_r  <= C_WAIT;
                            crow_r     <= 11'd0;
                            cs_r       <= 1'b0;
                            ob_full_r  <= 2'b00;
                            w_busy_r   <= 1'b1;
                            w_state_r  <= W_IDLE;
                            ws_r       <= 1'b0;
                            waddr_r    <= dst_r;
                            wrow_r     <= 11'd0;
                            state_r    <= STATE_RUN;
                        end
                    end
                end

                // 最後一個 beat 在 rd_done 同一個 edge 寫進 table
                STATE_LOAD: begin
                    if (rd_done) begin
                        rsp_err_o <= rd_err ? ERR_READ : ERR_OK;
                        state_r   <= STATE_RESP;
                    end
                end

                STATE_RUN: begin
                    if (!c_busy_r && !w_busy_r && !rd_busy && !wr_busy && !rd_start_r) begin
                        rsp_err_o <= err_rd_r ? ERR_READ : (err_wr_r ? ERR_WRITE : ERR_OK);
                        state_r   <= STATE_RESP;
                    end
                end

                default: state_r <= STATE_IDLE;     // STATE_RESP
            endcase

            // ---------------- compute ----------------
            if (issuing) begin
                s_r     <= s_r + 9'd4;
                iss_i_r <= iss_i_r + 6'd1;
            end
            if (s1_valid_r && c_state_r == C_MAX_D)
                max_r <= max8(max_r, max4);
            if (s3_valid_r)
                sum_r <= sum_r + {5'd0, s3_sum_r};
            if (drain_r != 4'd0)
                drain_r <= drain_r - 4'd1;

            case (c_state_r)
                C_WAIT: begin
                    if (abort) begin
                        c_busy_r  <= 1'b0;
                        c_state_r <= C_IDLE;
                    end else if (row_ready) begin
                        s_r       <= row_base_r[8:0];
                        iss_i_r   <= 6'd0;
                        max_r     <= -8'sd128;
                        c_state_r <= C_MAX;
                    end
                end

                // MAX 的 s1 在下一個 cycle（C_MAX_D 的時候也還有）更新 max_r
                C_MAX: begin
                    if (s1_valid_r)
                        max_r <= max8(max_r, max4);
                    if (iss_last) begin
                        drain_r   <= 4'd1;
                        c_state_r <= C_MAX_D;
                    end
                end

                C_MAX_D: begin
                    if (drain_r == 4'd0) begin
                        s_r       <= row_base_r[8:0];
                        iss_i_r   <= 6'd0;
                        sum_r     <= 27'd0;
                        c_state_r <= C_SUM;
                    end
                end

                C_SUM: begin
                    if (iss_last) begin
                        drain_r   <= 4'd4;
                        c_state_r <= C_SUM_D;
                    end
                end

                C_SUM_D: begin
                    if (drain_r == 4'd0) begin
                        r_state_r <= R_H;
                        c_state_r <= C_RECIP;
                    end
                end

                C_RECIP: begin
                    case (r_state_r)
                        R_H: begin
                            h_r       <= h_calc;
                            hd_r      <= $signed({1'b0, sum_sh[31:1]});
                            r_op_r    <= OP_X0;
                            r_iter_r  <= 2'd0;
                            r_state_r <= R_ISSUE;
                        end
                        R_ISSUE: begin
                            case (r_op_r)
                                OP_X0: begin ra_r <= hd_r; rb_r <= K_NEG_32_17; end
                                OP_OM: begin ra_r <= hd_r; rb_r <= x_r;         end
                                default: begin ra_r <= x_r; rb_r <= om_r;       end
                            endcase
                            r_wait_r  <= 2'd2;
                            r_state_r <= R_WAIT;
                        end
                        R_WAIT: begin
                            r_wait_r <= r_wait_r - 2'd1;
                            if (r_wait_r == 2'd1)
                                r_state_r <= R_CAP;
                        end
                        R_CAP: begin
                            case (r_op_r)
                                OP_X0: begin
                                    x_r       <= K_48_17 + r_res;
                                    r_op_r    <= OP_OM;
                                    r_state_r <= R_ISSUE;
                                end
                                OP_OM: begin
                                    om_r      <= 32'sd536870912 - r_res;
                                    r_op_r    <= OP_X;
                                    r_state_r <= R_ISSUE;
                                end
                                default: begin
                                    x_r      <= x_r + sat_shl2(r_res);
                                    r_iter_r <= r_iter_r + 2'd1;
                                    r_op_r   <= OP_OM;
                                    r_state_r <= (r_iter_r == 2'd2) ? R_FINAL : R_ISSUE;
                                end
                            endcase
                        end
                        default: begin                  // R_FINAL
                            ss_r      <= sat_shl1(x_r);
                            e_r       <= e_calc[4:0];
                            emask_r   <= (31'd1 << e_calc[4:0]) - 31'd1;
                            c_state_r <= C_OB;
                        end
                    endcase
                end

                C_OB: begin
                    if (abort) begin
                        c_busy_r  <= 1'b0;
                        c_state_r <= C_IDLE;
                    end else if (!ob_full_r[cs_r]) begin
                        s_r       <= row_base_r[8:0];
                        iss_i_r   <= 6'd0;
                        c_state_r <= C_OUT;
                    end
                end

                C_OUT: begin
                    if (iss_last) begin
                        drain_r   <= 4'd6;
                        c_state_r <= C_OUT_D;
                    end
                end

                C_OUT_D: begin
                    // 最後一個 word 在 drain_r = 1 的那個 cycle 結束時寫進 OB（issue 之後第 6 個 cycle）
                    if (drain_r == 4'd0) begin
                        cs_r       <= ~cs_r;
                        crow_r     <= crow_r + 11'd1;
                        row_base_r <= row_base_r + {9'd0, cols};
                        if (crow_r + 11'd1 == rows_c) begin
                            c_busy_r  <= 1'b0;
                            c_state_r <= C_IDLE;
                        end else begin
                            c_state_r <= C_WAIT;
                        end
                    end
                end

                default: ;
            endcase

            // ---------------- writer ----------------
            case (w_state_r)
                W_IDLE: begin
                    if (w_busy_r) begin
                        if (abort || wrow_r == rows_w) begin
                            w_busy_r  <= 1'b0;
                            w_state_r <= W_DONE;
                        end else if (ob_full_r[ws_r]) begin
                            wr_start_r <= 1'b1;
                            wi_r       <= 5'd0;
                            w_state_r  <= W_RUN;
                        end
                    end
                end

                W_RUN: begin
                    if (wr_ready)
                        wi_r <= wi_r + 5'd1;
                    if (wr_done) begin
                        if (wr_err) begin
                            err_wr_r  <= 1'b1;
                            w_busy_r  <= 1'b0;
                            w_state_r <= W_DONE;
                        end else begin
                            wrow_r    <= wrow_r + 11'd1;
                            waddr_r   <= waddr_r + {16'd0, stride_r[15:0]};
                            if (!repeat_m)
                                ws_r <= ~ws_r;
                            w_state_r <= W_IDLE;
                        end
                    end
                end

                default: w_state_r <= W_IDLE;           // W_DONE：下一次 RUN 再從 IDLE 開始
            endcase

            // OB slot：compute 寫完一列設成滿，writer 寫完一列（repeat 時不清）清掉
            if (c_out_done)
                ob_full_r[cs_r] <= 1'b1;
            if (w_row_done && !repeat_m)
                ob_full_r[ws_r] <= 1'b0;
        end
    end

endmodule
