`timescale 1ns / 1ps

// Opt 5：residual ADD 加上整個 LayerNorm 在 NPU 裡做，格式和語意照 software 的 NPU_README.md 第 14 節。
// 一個 LayerNorm 分三次 LN_RUN（pass），中間 CPU 算每一列的 mean 和 rs：TFLM 在 MEAN 的最後一步用 float，
// RSQRT 也複雜，但一列只算一次，留在 CPU。
//
//   pass 1：讀 in1 的 R·C bytes 進 X buffer；flags[0] = 1 時再讀 in2，X[e] = ADD(in1[e], in2[e])。
//           S[r] = 第 r 列 X 的和（int8 的值直接加）
//   pass 2：d = SQD(X[e], MEAN[r])，S[r] = 第 r 列 d 的和，X 不變
//   pass 3：讀 gamma、beta（各 C bytes），
//           m12 = MUL_A(RS[r], gamma[c])，X[e] = ADD_E(MUL_B(X[e], m12), SUB(beta[c], MUL_C(MEAN[r], m12)))，
//           最後把 X 的 R·C bytes 寫到 out
// e = r·C + c。MEAN、RS 是 CPU 用 LN_SET_MEAN、LN_SET_RS 寫的 int8，S 用 LN_RD_SUM 讀。
//
// v3 Opt I（NPU_README.md 第 25 節）：FLAGS bit 1（pass 1）或 bit 2（pass 2）是 1 時，元素迴圈做完再把每一列的 S
// 量化成 int8（MEAN 或 VAR，常數由 LN_SET idx 8–15 和 FLAGS 的 zero point 給），算法和 fast_ops.cc mean_quant 的
// Q32 判斷一樣：v = S·k + b，離四捨五入的邊界夠遠才算得出來（OK = 1）。Q、OK 用 LN_RD_Q 讀，
// pass 1 的 OK 列同時寫進 MEAN，OK = 0 的列留給 CPU。
//
// 一個 cycle 處理一個元素：issue 讀 X（和 MEAN、RS、gamma、beta），下一個 cycle 送進該 pass 的運算，
// 結果回來時寫回 X 同一個 byte（pass 1、3）或加進這一列的和（pass 1、2）。
// 同一個元素一定先讀後寫，所以 X 可以原地更新。
// X buffer 是 4 個 byte lane 的 BRAM（各 16384 × 8，共 64 KB），元素 e 在 word e/4 的 lane e%4。
//
// 前提：參數已經由 params_ok_o 檢查過（NPU.v 在 LN_RUN 時看）：
//   1 ≤ R ≤ 128、4 ≤ C ≤ 512 且 C % 4 = 0、in1、out、gamma、beta（ADD 開著時加上 in2）word aligned、
//   每個量化參數最後一次 SET 的值都在範圍內。
module ln_engine (
    input               clk,
    input               rst_n,

    // LN_SET：idx 0–7 是 address、shape、flags；16 + 16·op + field 是量化參數；其他 idx 忽略
    input               set_valid_i,
    input      [31:0]   set_idx_i,
    input      [31:0]   set_val_i,

    // LN_SET_MEAN、LN_SET_RS、LN_RD_SUM（row < 128 由 NPU.v 檢查），只在 IDLE 時發生
    input               mean_we_i,
    input               rs_we_i,
    input      [ 6:0]   row_i,
    input      [ 7:0]   row_val_i,
    output     [31:0]   sum_o,          // S[row_i]，組合邏輯
    output     [ 8:0]   q_o,            // {OK[row_i], Q[row_i]}，組合邏輯（v3 Opt I）

    output              params_ok_o,

    // v3 Opt K：FC 的時候 X buffer 借給 sparse_unit 放非 0 的值（這時 ln_engine 一定是 idle）
    input               ext_we_i,
    input      [15:0]   ext_waddr_i,    // byte
    input      [ 7:0]   ext_wdata_i,
    input               ext_sel_i,      // 讀 address 用 ext_raddr_i
    input      [13:0]   ext_raddr_i,    // word，下一個 cycle 的 ext_rdata_o
    output     [31:0]   ext_rdata_o,

    // internal command interface
    input               cmd_valid_i,
    input      [ 1:0]   cmd_pass_i,     // 1、2、3
    output              cmd_ready_o,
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

    // AXI4 AW / W / B（WSTRB 固定 1111，由 NPU.v 接）
    output     [31:0]   M_AXI_AWADDR,
    output     [ 7:0]   M_AXI_AWLEN,
    output              M_AXI_AWVALID,
    input               M_AXI_AWREADY,
    output     [31:0]   M_AXI_WDATA,
    output              M_AXI_WLAST,
    output              M_AXI_WVALID,
    input               M_AXI_WREADY,
    input      [ 1:0]   M_AXI_BRESP,
    input               M_AXI_BVALID,
    output              M_AXI_BREADY
);

    localparam STATE_IDLE       = 4'd0;
    localparam STATE_X_START    = 4'd1;     // pass 1：in1 → X
    localparam STATE_X_RUN      = 4'd2;
    localparam STATE_G_START    = 4'd3;     // pass 3：gamma
    localparam STATE_G_RUN      = 4'd4;
    localparam STATE_B_START    = 4'd5;     // pass 3：beta
    localparam STATE_B_RUN      = 4'd6;
    localparam STATE_LOOP_START = 4'd7;     // 三個 pass 的元素迴圈
    localparam STATE_LOOP       = 4'd8;
    localparam STATE_W_START    = 4'd9;     // pass 3：X → out，一次最多 1024 words
    localparam STATE_W_RUN      = 4'd10;
    localparam STATE_RESP       = 4'd11;    // 等 pipeline 清空才回 response
    localparam STATE_MQ         = 4'd12;    // v3 Opt I：pass 1、2 最後，每一列的 S 量化

    localparam ERR_OK    = 2'b00;
    localparam ERR_READ  = 2'b10;
    localparam ERR_WRITE = 2'b11;

    // 各 pass 從送進運算到結果回來的 cycles（ln_addsub、ln_sqd、ln_tail 的 latency）
    localparam LAT_ADD  = 13;
    localparam LAT_SQD  = 14;
    localparam LAT_TAIL = 42;

    // ---------------- LN_SET 的參數 ----------------
    reg [31:0]          in1_addr_r;
    reg [31:0]          in2_addr_r;
    reg [31:0]          out_addr_r;
    reg [31:0]          gamma_addr_r;
    reg [31:0]          beta_addr_r;
    reg [31:0]          rows_r;
    reg [31:0]          cols_r;
    /* verilator lint_off UNUSEDSIGNAL */
    reg [31:0]          flags_r;            // bit 0 ADD；v3 Opt I：bit 1、2 MEAN、VAR 的量化，[15:8]、[23:16] 它們的 zero point
    /* verilator lint_on UNUSEDSIGNAL */

    // v3 Opt I：idx 8–11 是 MEAN（pass 1）、12–15 是 VAR（pass 2）的 k_lo、k_hi、b_lo、b_hi。
    // k 取 {k_hi[10:0], k_lo}（43 bits），b 取 {b_hi[20:0], b_lo}（53 bits），都是 signed，其他 bits 不看
    reg [31:0]          mq_k_lo_r [0:1];
    reg [10:0]          mq_k_hi_r [0:1];
    reg [31:0]          mq_b_lo_r [0:1];
    reg [20:0]          mq_b_hi_r [0:1];

    // 量化參數：op 0 ADD、1 SQD、2 MUL_A、3 MUL_B、4 MUL_C、5 SUB、6 ADD_E
    // field 0 in1_off、1 in2_off、2 out_off、3/4 in1 mult/shift、5/6 in2 mult/shift、7/8 out mult/shift
    // mult、shift 存在 [op·3 + 0/1/2]（in1/in2/out），shift 存成 e = -shift 和 mask = 2^e - 1。
    reg signed [8:0]    off1_r [0:6];
    reg signed [8:0]    off2_r [0:6];
    reg signed [7:0]    offo_r [0:6];
    reg [30:0]          mult_r [0:20];
    reg [ 4:0]          rsh_r  [0:20];
    reg [30:0]          mask_r [0:20];
    reg [62:0]          perr_r;             // bit op·9 + field：這個 field 最後一次 SET 的值不合法

    // v3 Opt J：LN_SET 輸入先打一拍再解碼與做範圍檢查，切斷 CPU/npu_rs2_r → ln_engine/perr_r 跨晶片路徑。
    // CPU / tb 在 NPU_done 之後至少間隔 2 個 clock edge 才送下一條指令，對外 latency 不變。
    reg        sv_r;
    reg [31:0] sidx_r;
    reg [31:0] sval_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            sv_r <= 1'b0;
        else
            sv_r <= set_valid_i;
    end

    always @(posedge clk) begin
        if (set_valid_i) begin
            sidx_r <= set_idx_i;
            sval_r <= set_val_i;
        end
    end

    wire        q_sel   = (sidx_r[31:7] == 25'd0) && (sidx_r[6:4] != 3'd0) && (sidx_r[3:0] <= 4'd8);
    wire [ 2:0] q_op    = sidx_r[6:4] - 3'd1;
    wire [ 3:0] q_field = sidx_r[3:0];
    wire [ 5:0] q_bit   = {3'd0, q_op} * 6'd9 + {2'd0, q_field};
    /* verilator lint_off UNUSEDSIGNAL */
    wire [ 4:0] q_slot  = {2'd0, q_op} * 5'd3 + ((q_field == 4'd3 || q_field == 4'd4) ? 5'd0 :
                                                (q_field == 4'd5 || q_field == 4'd6) ? 5'd1 : 5'd2);
    wire [31:0] neg_val = 32'd0 - sval_r;            // -shift
    /* verilator lint_on UNUSEDSIGNAL */

    wire        sv         = sv_r;
    wire        out_off_ok = (sval_r[31:7] == {25{sval_r[7]}});                         // [-128, 127]
    wire        in_off_ok  = out_off_ok || (sval_r == 32'd128);                         // [-128, 128]
    wire        mult_ok    = !sval_r[31];                                               // [0, 2^31 - 1]
    wire        shift_ok   = (sval_r == 32'd0) || ((&sval_r[31:5]) && (|sval_r[4:0]));  // [-31, 0]

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in1_addr_r   <= 32'd0;
            in2_addr_r   <= 32'd0;
            out_addr_r   <= 32'd0;
            gamma_addr_r <= 32'd0;
            beta_addr_r  <= 32'd0;
            rows_r       <= 32'd0;
            cols_r       <= 32'd0;
            flags_r      <= 32'd0;
            perr_r       <= 63'd0;
            mq_k_lo_r[0] <= 32'd0;
            mq_k_lo_r[1] <= 32'd0;
            mq_k_hi_r[0] <= 11'd0;
            mq_k_hi_r[1] <= 11'd0;
            mq_b_lo_r[0] <= 32'd0;
            mq_b_lo_r[1] <= 32'd0;
            mq_b_hi_r[0] <= 21'd0;
            mq_b_hi_r[1] <= 21'd0;
        end else if (sv) begin
            if (sidx_r[31:3] == 29'd1) begin
                case (sidx_r[1:0])
                    2'd0:    mq_k_lo_r[sidx_r[2]] <= sval_r;
                    2'd1:    mq_k_hi_r[sidx_r[2]] <= sval_r[10:0];
                    2'd2:    mq_b_lo_r[sidx_r[2]] <= sval_r;
                    default: mq_b_hi_r[sidx_r[2]] <= sval_r[20:0];
                endcase
            end else if (sidx_r[31:3] == 29'd0) begin
                case (sidx_r[2:0])
                    3'd0: in1_addr_r   <= sval_r;
                    3'd1: in2_addr_r   <= sval_r;
                    3'd2: out_addr_r   <= sval_r;
                    3'd3: gamma_addr_r <= sval_r;
                    3'd4: beta_addr_r  <= sval_r;
                    3'd5: rows_r       <= sval_r;
                    3'd6: cols_r       <= sval_r;
                    default: flags_r   <= sval_r;
                endcase
            end else if (q_sel) begin
                case (q_field)
                    4'd0, 4'd1:       perr_r[q_bit] <= !in_off_ok;
                    4'd2:             perr_r[q_bit] <= !out_off_ok;
                    4'd3, 4'd5, 4'd7: perr_r[q_bit] <= !mult_ok;
                    default:          perr_r[q_bit] <= !shift_ok;
                endcase
            end
        end
    end

    // 量化參數本身不接 reset（沒 SET 過就是 X，但 perr 是 0，CPU 一定會先 SET）
    always @(posedge clk) begin
        if (sv && q_sel) begin
            case (q_field)
                4'd0:             off1_r[q_op] <= sval_r[8:0];
                4'd1:             off2_r[q_op] <= sval_r[8:0];
                4'd2:             offo_r[q_op] <= sval_r[7:0];
                4'd3, 4'd5, 4'd7: mult_r[q_slot] <= sval_r[30:0];
                default: begin
                    rsh_r[q_slot]  <= neg_val[4:0];
                    mask_r[q_slot] <= ~(31'h7FFF_FFFF << neg_val[4:0]);
                end
            endcase
        end
    end

    // 每個 op 的參數組成一條 227 bits 的 bus，op k 在 p_bus[227·k +: 227]，切法見 ln_mul.v
    wire [7*227-1:0] p_bus;

    genvar gk;
    generate
        for (gk = 0; gk < 7; gk = gk + 1) begin : g_pbus
            assign p_bus[227*gk +: 227] = {mask_r[3*gk+2], rsh_r[3*gk+2], mult_r[3*gk+2],
                                mask_r[3*gk+1], rsh_r[3*gk+1], mult_r[3*gk+1],
                                mask_r[3*gk],   rsh_r[3*gk],   mult_r[3*gk],
                                offo_r[gk], off2_r[gk], off1_r[gk]};
        end
    endgenerate

    // ---------------- 參數檢查（和 C model 一樣） ----------------
    wire rows_ok  = (rows_r != 32'd0) && (rows_r <= 32'd128);
    wire cols_ok  = (cols_r >= 32'd4) && (cols_r <= 32'd512) && (cols_r[1:0] == 2'b00);
    wire align_ok = (in1_addr_r[1:0] == 2'b00) && (out_addr_r[1:0] == 2'b00) &&
                    (gamma_addr_r[1:0] == 2'b00) && (beta_addr_r[1:0] == 2'b00) &&
                    (!flags_r[0] || (in2_addr_r[1:0] == 2'b00));
    assign params_ok_o = rows_ok && cols_ok && align_ok && (perr_r == 63'd0);

    // ---------------- command ----------------
    reg [3:0]           state_r;
    reg [1:0]           pass_r;
    reg                 add_r;              // pass 1 加 in2
    reg [8:0]           c_last_r;           // C - 1
    reg [16:0]          n_r;                // R·C，1–65536
    reg [ 7:0]          cw_r;               // C / 4，gamma、beta 的 words
    reg                 mq_en_r;            // v3 Opt I：這個 pass 最後做量化
    reg                 mq_sel_r;           // 0：MEAN（pass 1），1：VAR（pass 2）

    /* verilator lint_off UNUSEDSIGNAL */
    wire [17:0] n_calc = rows_r[7:0] * {cols_r[9:2], 2'b00};
    wire [31:0] c_m1   = cols_r - 32'd1;
    /* verilator lint_on UNUSEDSIGNAL */

    wire in_idle       = (state_r == STATE_IDLE);
    wire in_x_start    = (state_r == STATE_X_START);
    wire in_x_run      = (state_r == STATE_X_RUN);
    wire in_g_start    = (state_r == STATE_G_START);
    wire in_g_run      = (state_r == STATE_G_RUN);
    wire in_b_start    = (state_r == STATE_B_START);
    wire in_b_run      = (state_r == STATE_B_RUN);
    wire in_loop_start = (state_r == STATE_LOOP_START);
    wire in_loop       = (state_r == STATE_LOOP);
    wire in_w_start    = (state_r == STATE_W_START);
    wire in_w_run      = (state_r == STATE_W_RUN);
    wire in_resp       = (state_r == STATE_RESP);
    wire in_mq         = (state_r == STATE_MQ);

    wire cmd_fire = cmd_valid_i && in_idle;
    wire pass1    = (pass_r == 2'd1);
    wire pass2    = (pass_r == 2'd2);
    wire need_w2  = pass1 && add_r;         // 迴圈要等 in2 的 word

    reg  [LAT_TAIL:0]   v_sr;               // v_sr[i]：i + 1 個 cycle 前 issue 了一個元素

    assign cmd_ready_o = in_idle;
    assign rsp_valid_o = in_resp && (v_sr == {(LAT_TAIL+1){1'b0}});

    // ---------------- AXI read（in1、in2、gamma、beta 共用） ----------------
    wire        rd_start = in_x_start || in_g_start || in_b_start || (in_loop_start && need_w2);
    wire [31:0] rd_addr  = in_x_start ? in1_addr_r :
                           (in_g_start ? gamma_addr_r : (in_b_start ? beta_addr_r : in2_addr_r));
    wire [16:0] rd_bytes = (in_g_start || in_b_start) ? {7'd0, cw_r, 2'b00} : n_r;

    wire        eng_done;
    wire        eng_err;
    wire        beat_valid;
    wire [31:0] beat_data;
    wire        w2_ready;

    /* verilator lint_off PINCONNECTEMPTY */
    axi_read_engine u_axi_read_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (rd_start),
        .addr_i        (rd_addr),
        .k_i           ({1'b0, rd_bytes}),
        .busy_o        (),
        .done_o        (eng_done),
        .err_o         (eng_err),
        .beat_valid_o  (beat_valid),
        .beat_ready_i  (in_loop ? w2_ready : 1'b1),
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

    // X、gamma、beta 的資料先進一級 register 再寫進 memory（in2 直接進 w2_r）
    reg        beat_v_r;
    reg [31:0] beat_d_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            beat_v_r <= 1'b0;
            beat_d_r <= 32'd0;
        end else begin
            beat_v_r <= beat_valid && !in_loop;
            if (beat_valid)
                beat_d_r <= beat_data;
        end
    end

    // 讀進來的 words（X、gamma、beta 共用），START 時清 0
    reg [14:0] ld_cnt_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            ld_cnt_r <= 15'd0;
        else if (in_x_start || in_g_start || in_b_start)
            ld_cnt_r <= 15'd0;
        else if (beat_v_r)
            ld_cnt_r <= ld_cnt_r + 15'd1;
    end

    // ---------------- 元素迴圈：issue ----------------
    reg [16:0] e_r;                 // 已 issue 的元素，也是下一個的 e
    reg [ 8:0] ic_r;                // 下一個元素的 c
    reg [ 6:0] ir_r;                // 下一個元素的 r
    reg [31:0] w2_r;                // in2 目前的 word
    reg        w2_v_r;

    wire loop_more = (e_r != n_r);
    wire issue     = in_loop && loop_more && (!need_w2 || w2_v_r);
    wire w2_pop    = issue && need_w2 && (e_r[1:0] == 2'd3);
    assign w2_ready = !w2_v_r || w2_pop;
    wire w2_take   = in_loop && beat_valid && w2_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            e_r    <= 17'd0;
            ic_r   <= 9'd0;
            ir_r   <= 7'd0;
            w2_r   <= 32'd0;
            w2_v_r <= 1'b0;
        end else if (in_loop_start) begin
            e_r    <= 17'd0;
            ic_r   <= 9'd0;
            ir_r   <= 7'd0;
            w2_v_r <= 1'b0;
        end else begin
            if (issue) begin
                e_r <= e_r + 17'd1;
                if (ic_r == c_last_r) begin
                    ic_r <= 9'd0;
                    ir_r <= ir_r + 7'd1;
                end else begin
                    ic_r <= ic_r + 9'd1;
                end
            end

            if (w2_take) begin
                w2_r   <= beat_data;
                w2_v_r <= 1'b1;
            end else if (w2_pop) begin
                w2_v_r <= 1'b0;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            v_sr <= {(LAT_TAIL+1){1'b0}};
        else
            v_sr <= {v_sr[LAT_TAIL-1:0], issue};
    end

    // ---------------- row tables 和 gamma、beta（LUTRAM，asynchronous read） ----------------
    (* ram_style = "distributed" *) reg [7:0]  mean_mem [0:127];
    (* ram_style = "distributed" *) reg [7:0]  rs_mem   [0:127];
    (* ram_style = "distributed" *) reg [17:0] sum_mem  [0:127];   // |S| ≤ 512·128

    // v3 Opt I：pass 1 的量化結果 OK 時寫進 MEAN（CPU 只在 IDLE 寫，不會同時發生）
    wire       mq_mean_we;
    wire [7:0] mq_q;
    reg  [6:0] mq_row_r;

    always @(posedge clk) begin
        if (mean_we_i)
            mean_mem[row_i] <= row_val_i;
        else if (mq_mean_we)
            mean_mem[mq_row_r] <= mq_q;
        if (rs_we_i)
            rs_mem[row_i] <= row_val_i;
    end

    assign sum_o = {{14{sum_mem[row_i][17]}}, sum_mem[row_i]};

    // gamma、beta：word w 的 lane l 是第 4w + l 個 byte
    reg  [7:0] gam_d1;
    reg  [7:0] bet_d1;
    wire [7:0] gam_rd [0:3];
    wire [7:0] bet_rd [0:3];
    wire       g_we = in_g_run && beat_v_r;
    wire       b_we = in_b_run && beat_v_r;

    genvar gl;
    generate
        for (gl = 0; gl < 4; gl = gl + 1) begin : g_gb_lane
            (* ram_style = "distributed" *) reg [7:0] g_mem [0:127];
            (* ram_style = "distributed" *) reg [7:0] b_mem [0:127];

            always @(posedge clk) begin
                if (g_we)
                    g_mem[ld_cnt_r[6:0]] <= beat_d_r[8*gl +: 8];
                if (b_we)
                    b_mem[ld_cnt_r[6:0]] <= beat_d_r[8*gl +: 8];
            end

            assign gam_rd[gl] = g_mem[ic_r[8:2]];
            assign bet_rd[gl] = b_mem[ic_r[8:2]];
        end
    endgenerate

    // issue 的下一個 cycle：運算的輸入
    reg [1:0] lane_d1;
    reg [7:0] b2_d1;
    reg [7:0] mean_d1;
    reg [7:0] rs_d1;

    always @(posedge clk) begin
        lane_d1 <= e_r[1:0];
        b2_d1   <= w2_r[8*e_r[1:0] +: 8];
        mean_d1 <= mean_mem[ir_r];
        rs_d1   <= rs_mem[ir_r];
        gam_d1  <= gam_rd[ic_r[1:0]];
        bet_d1  <= bet_rd[ic_r[1:0]];
    end

    // ---------------- X buffer ----------------
    // port B 寫：pass 1 讀 in1 時整個 word，運算結果回來時一個 byte
    // port A 讀：元素迴圈用 e/4；寫回 out 時是下一個要送的 word（見 W_RUN）
    reg  [16:0] wb_e_r;             // 已寫回的元素
    wire        wb_v;
    wire [ 7:0] wb_q;
    wire        x_we_word = in_x_run && beat_v_r;
    wire        x_we_byte = wb_v && in_loop && !pass2;
    wire [13:0] x_wr_addr = ext_we_i ? ext_waddr_i[15:2] : (x_we_word ? ld_cnt_r[13:0] : wb_e_r[15:2]);
    wire [ 3:0] x_lane_we = ext_we_i ? (4'b0001 << ext_waddr_i[1:0]) : x_we_word ? 4'b1111 : (x_we_byte ? (4'b0001 << wb_e_r[1:0]) : 4'b0000);
    wire [31:0] x_wr_data = ext_we_i ? {4{ext_wdata_i}} : x_we_word ? beat_d_r : {4{wb_q}};

    reg  [13:0] rd_idx_r;           // 寫回 out 時，X 的讀出口上正放著的 word
    wire        wdata_ready;
    wire        w_fire    = in_w_run && wdata_ready;
    wire        in_w      = in_w_start || in_w_run;
    wire [13:0] x_rd_addr = ext_sel_i ? ext_raddr_i : in_w ? (w_fire ? rd_idx_r + 14'd1 : rd_idx_r) : e_r[15:2];
    wire [31:0] x_word;

    generate
        for (gl = 0; gl < 4; gl = gl + 1) begin : g_x_lane
            reg [7:0] x_mem [0:16383];
            reg [7:0] x_rd_r;

            always @(posedge clk) begin
                if (x_lane_we[gl])
                    x_mem[x_wr_addr] <= x_wr_data[8*gl +: 8];
                x_rd_r <= x_mem[x_rd_addr];
            end

            assign x_word[8*gl +: 8] = x_rd_r;
        end
    endgenerate

    assign ext_rdata_o = x_word;

    wire [7:0] x_b = x_word[8*lane_d1 +: 8];

    // ---------------- 三個 pass 的運算 ----------------
    wire [7:0] q_add;
    wire [7:0] q_sqd;
    wire [7:0] q_tail;

    ln_addsub #(
        .SUB (0)
    ) u_add (
        .clk (clk),
        .a_i (x_b),
        .b_i (b2_d1),
        .p_i (p_bus[227*0 +: 227]),
        .q_o (q_add)
    );

    // ADD 關掉時 X 不變，一樣延遲 LAT_ADD 個 cycle 再寫回、加進 S
    reg [7:0] byp_dl [0:LAT_ADD-1];
    integer i;

    always @(posedge clk) begin
        byp_dl[0] <= x_b;
        for (i = 1; i < LAT_ADD; i = i + 1)
            byp_dl[i] <= byp_dl[i-1];
    end

    ln_sqd u_sqd (
        .clk (clk),
        .a_i (x_b),
        .b_i (mean_d1),
        .p_i (p_bus[227*1 +: 227]),
        .q_o (q_sqd)
    );

    ln_tail u_tail (
        .clk     (clk),
        .x_i     (x_b),
        .gamma_i (gam_d1),
        .beta_i  (bet_d1),
        .rs_i    (rs_d1),
        .mean_i  (mean_d1),
        .p_a_i   (p_bus[227*2 +: 227]),
        .p_b_i   (p_bus[227*3 +: 227]),
        .p_c_i   (p_bus[227*4 +: 227]),
        .p_d_i   (p_bus[227*5 +: 227]),
        .p_e_i   (p_bus[227*6 +: 227]),
        .q_o     (q_tail)
    );

    assign wb_v = pass1 ? v_sr[LAT_ADD] : (pass2 ? v_sr[LAT_SQD] : v_sr[LAT_TAIL]);
    assign wb_q = pass1 ? (add_r ? q_add : byp_dl[LAT_ADD-1]) : (pass2 ? q_sqd : q_tail);

    // ---------------- 寫回：X 的 byte、每一列的和 ----------------
    reg  [ 8:0] wb_c_r;
    reg  [ 6:0] wb_r_r;
    reg  [17:0] acc_r;

    wire        wb_row_end = (wb_c_r == c_last_r);
    wire [17:0] acc_next   = acc_r + {{10{wb_q[7]}}, wb_q};
    wire        sum_we     = wb_v && in_loop && (pass_r != 2'd3) && wb_row_end;

    always @(posedge clk) begin
        if (sum_we)
            sum_mem[wb_r_r] <= acc_next;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wb_e_r <= 17'd0;
            wb_c_r <= 9'd0;
            wb_r_r <= 7'd0;
            acc_r  <= 18'd0;
        end else if (in_loop_start) begin
            wb_e_r <= 17'd0;
            wb_c_r <= 9'd0;
            wb_r_r <= 7'd0;
            acc_r  <= 18'd0;
        end else if (wb_v && in_loop) begin
            wb_e_r <= wb_e_r + 17'd1;
            if (wb_row_end) begin
                wb_c_r <= 9'd0;
                wb_r_r <= wb_r_r + 7'd1;
                acc_r  <= 18'd0;
            end else begin
                wb_c_r <= wb_c_r + 9'd1;
                acc_r  <= acc_next;
            end
        end
    end

    // ---------------- v3 Opt I：每一列 S 的量化 ----------------
    // fast_ops.cc mean_quant 的 Q32 判斷，margin 比它緊（證明在 npu_emu.cc npu_emu_ln_mq，|S| ≤ 2^16）：
    //   p = S·k，t = p + b + 2^31，fl = t >> 32，frac = t 的低 32 bits，dist = frac 到最近的 2^32 倍數的距離
    //   margin = ((3|p| + |b|) >> 23) + 2^16
    //   OK = dist > margin 而且 -2^16 < fl < 2^16，Q = clamp(fl + zp, -128, 127)（OK = 0 時 Q = 0）
    // 一列 5 個 cycles：0 讀 S、1 乘、2 加 b 和 |p|、3 3|p| + |b|、4 比較並寫 Q、OK（pass 1 OK 時寫 MEAN）
    (* ram_style = "distributed" *) reg [8:0] q_mem [0:127];    // {OK, Q}

    reg  [ 2:0]         mq_ph_r;
    reg  signed [17:0]  mq_s_r;
    reg  signed [60:0]  mq_p_r;
    reg  signed [61:0]  mq_t_r;
    reg  [59:0]         mq_ap_r;
    /* verilator lint_off UNUSEDSIGNAL */
    reg  [61:0]         mq_sum_r;           // 3|p| + |b| < 2^62，只用 [61:23]
    /* verilator lint_on UNUSEDSIGNAL */

    wire signed [42:0]  mq_k  = {mq_k_hi_r[mq_sel_r], mq_k_lo_r[mq_sel_r]};
    wire signed [52:0]  mq_b  = {mq_b_hi_r[mq_sel_r], mq_b_lo_r[mq_sel_r]};
    wire [52:0]         mq_ab = mq_b[52] ? (53'd0 - mq_b) : mq_b;     // |b| ≤ 2^52
    wire signed [7:0]   mq_zp = mq_sel_r ? flags_r[23:16] : flags_r[15:8];
    wire [ 6:0]         mq_last = rows_r[6:0] - 7'd1;                  // R = 128 時是 127

    wire signed [29:0]  mq_fl   = mq_t_r[61:32];
    wire [31:0]         mq_frac = mq_t_r[31:0];
    wire [31:0]         mq_dist = mq_frac[31] ? (32'd0 - mq_frac) : mq_frac;
    wire [39:0]         mq_margin = {1'b0, mq_sum_r[61:23]} + 40'h1_0000;
    wire                mq_fl_ok  = (mq_fl > -30'sd65536) && (mq_fl < 30'sd65536);
    wire                mq_ok     = ({8'd0, mq_dist} > mq_margin) && mq_fl_ok;
    wire signed [17:0]  mq_v      = mq_fl[17:0] + {{10{mq_zp[7]}}, mq_zp};
    assign mq_q = (mq_v < -18'sd128) ? 8'h80 : ((mq_v > 18'sd127) ? 8'h7F : mq_v[7:0]);

    wire mq_wr = in_mq && (mq_ph_r == 3'd4);
    assign mq_mean_we = mq_wr && !mq_sel_r && mq_ok;

    always @(posedge clk) begin
        if (mq_wr)
            q_mem[mq_row_r] <= {mq_ok, mq_ok ? mq_q : 8'd0};       // OK = 0 時 Q = 0
    end

    assign q_o = q_mem[row_i];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mq_row_r <= 7'd0;
            mq_ph_r  <= 3'd0;
            mq_s_r   <= 18'sd0;
            mq_p_r   <= 61'sd0;
            mq_t_r   <= 62'sd0;
            mq_ap_r  <= 60'd0;
            mq_sum_r <= 62'd0;
        end else if (!in_mq) begin
            mq_row_r <= 7'd0;
            mq_ph_r  <= 3'd0;
        end else begin
            case (mq_ph_r)
                3'd0: mq_s_r <= sum_mem[mq_row_r];
                3'd1: mq_p_r <= mq_s_r * mq_k;
                3'd2: begin
                    mq_t_r  <= {mq_p_r[60], mq_p_r} + {{9{mq_b[52]}}, mq_b} + 62'd2147483648;
                    mq_ap_r <= mq_p_r[60] ? (60'd0 - mq_p_r[59:0]) : mq_p_r[59:0];
                end
                3'd3: mq_sum_r <= {1'b0, mq_ap_r, 1'b0} + {2'd0, mq_ap_r} + {9'd0, mq_ab};
                default: ;
            endcase
            if (mq_ph_r == 3'd4) begin
                mq_ph_r  <= 3'd0;
                mq_row_r <= mq_row_r + 7'd1;
            end else begin
                mq_ph_r  <= mq_ph_r + 3'd1;
            end
        end
    end

    // ---------------- AXI write（pass 3 最後：X → out） ----------------
    reg  [14:0] w_rem_r;            // 還沒發出的 words，最多 16384
    reg  [31:0] w_addr_r;
    wire [10:0] w_len = (w_rem_r > 15'd1024) ? 11'd1024 : w_rem_r[10:0];
    wire        wr_done;
    wire        wr_err;

    /* verilator lint_off PINCONNECTEMPTY */
    axi_write_engine u_axi_write_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (in_w_start),
        .addr_i        (w_addr_r),
        .len_i         (w_len),
        .busy_o        (),
        .done_o        (wr_done),
        .err_o         (wr_err),
        .wdata_valid_i (in_w_run),
        .wdata_i       (x_word),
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

    // X 的讀出口：rd_idx_r 的 word 一直放在 x_word 上。W_START 時送 rd_idx_r，
    // 每次 W handshake 改送 rd_idx_r + 1，下一個 cycle x_word 就是下一個 word。
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            rd_idx_r <= 14'd0;
        else if (in_loop_start)
            rd_idx_r <= 14'd0;
        else if (w_fire)
            rd_idx_r <= rd_idx_r + 14'd1;
    end

    // ---------------- controller ----------------
    reg  eng_done_seen_r;
    wire eng_ok_seen = eng_done_seen_r || (eng_done && !eng_err);
    wire eng_failed  = eng_done && eng_err;
    wire x_complete  = eng_ok_seen && (ld_cnt_r == n_r[16:2]);
    wire gb_complete = eng_ok_seen && (ld_cnt_r == {7'd0, cw_r});
    wire loop_done   = (wb_e_r == n_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r         <= STATE_IDLE;
            pass_r          <= 2'd0;
            add_r           <= 1'b0;
            c_last_r        <= 9'd0;
            n_r             <= 17'd0;
            cw_r            <= 8'd0;
            mq_en_r         <= 1'b0;
            mq_sel_r        <= 1'b0;
            w_rem_r         <= 15'd0;
            w_addr_r        <= 32'd0;
            eng_done_seen_r <= 1'b0;
            rsp_err_o       <= ERR_OK;
        end else begin
            case (state_r)
                STATE_IDLE: begin
                    if (cmd_fire) begin
                        pass_r    <= cmd_pass_i;
                        add_r     <= flags_r[0];
                        c_last_r  <= c_m1[8:0];
                        n_r       <= n_calc[16:0];
                        cw_r      <= cols_r[9:2];
                        mq_en_r   <= (cmd_pass_i == 2'd1) ? flags_r[1] : ((cmd_pass_i == 2'd2) ? flags_r[2] : 1'b0);
                        mq_sel_r  <= (cmd_pass_i == 2'd2);
                        rsp_err_o <= ERR_OK;
                        case (cmd_pass_i)
                            2'd1:    state_r <= STATE_X_START;
                            2'd2:    state_r <= STATE_LOOP_START;
                            default: state_r <= STATE_G_START;
                        endcase
                    end
                end

                STATE_X_START, STATE_G_START, STATE_B_START: begin
                    eng_done_seen_r <= 1'b0;
                    state_r         <= state_r + 4'd1;          // 對應的 RUN
                end

                STATE_X_RUN, STATE_G_RUN, STATE_B_RUN: begin
                    if (eng_done && !eng_err)
                        eng_done_seen_r <= 1'b1;

                    if (eng_failed) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (in_x_run ? x_complete : gb_complete) begin
                        state_r <= in_g_run ? STATE_B_START : STATE_LOOP_START;
                    end
                end

                STATE_LOOP_START: begin
                    state_r <= STATE_LOOP;
                end

                STATE_LOOP: begin
                    if (eng_failed) begin                       // pass 1 讀 in2 出錯
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (loop_done) begin
                        if (pass_r == 2'd3) begin
                            w_rem_r  <= n_r[16:2];
                            w_addr_r <= out_addr_r;
                            state_r  <= STATE_W_START;
                        end else begin
                            state_r  <= mq_en_r ? STATE_MQ : STATE_RESP;
                        end
                    end
                end

                STATE_MQ: begin
                    if (mq_wr && (mq_row_r == mq_last))
                        state_r <= STATE_RESP;
                end

                STATE_W_START: begin
                    w_rem_r  <= w_rem_r - {4'd0, w_len};
                    w_addr_r <= w_addr_r + {19'd0, w_len, 2'b00};
                    state_r  <= STATE_W_RUN;
                end

                STATE_W_RUN: begin
                    if (wr_done) begin
                        if (wr_err) begin
                            rsp_err_o <= ERR_WRITE;
                            state_r   <= STATE_RESP;
                        end else if (w_rem_r == 15'd0) begin
                            state_r <= STATE_RESP;
                        end else begin
                            state_r <= STATE_W_START;
                        end
                    end
                end

                STATE_RESP: begin
                    if (v_sr == {(LAT_TAIL+1){1'b0}})
                        state_r <= STATE_IDLE;
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

endmodule
