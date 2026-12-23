`timescale 1ns / 1ps

// NPU top-level：software interface v2（見 Platform/sw/project/NPU_README.md、npu_cmd.h）。
//
//   funct3 = 0  SET_A    rs1 = A tile 第 0 列的 byte address               rd = 0
//   funct3 = 1  SET_B    rs1 = B 第 0 列的 byte address                    rd = 0
//   funct3 = 2  SET_C    rs1 = C[0][0]（int32）的 byte address             rd = 0
//   funct3 = 3  SET_MK   rs1 = M，rs2 = K                                  rd = 0
//   funct3 = 4  RUN      C[n·ldc + m] = Σ_{k<K} (A[m][k] + a_off)(B[n][k] + b_off)，blocking
//                                                                          rd = status
//   funct3 = 5  SET_NL   rs1 = N，rs2 = ldc（words）                       rd = 0
//   funct3 = 6  SET_OFS  rs1 = a_off，rs2 = b_off（signed 32-bit）          rd = 0
//   funct3 = 7  READ_CNT rs1 = counter 編號 0–3，其他值回 0                   rd = counter
// SET_* 的值在 RUN 之後仍然保留。
//
// Opt 3（sw/project/NPU_README.md 第 12 節）：只看 funct7 的 bit 0。funct7[0] = 1 時 funct3 = 0、1、2、4 換成
//   funct3 = 0  SET_BIAS rs1 = bias[0]（int32）的 byte address，0 = 沒有 bias      rd = 0
//               rs2 = bias 的索引（v3 Opt F）：0 = bias[m]，1 = bias[n]（N ≤ 512），其他值 RUN_Q8 回 status 2
//   funct3 = 1  SET_QM   rs1 = output_multiplier，rs2 = output_shift（signed）     rd = 0
//   funct3 = 2  SET_QO   rs1 = output_offset，rs2 = act_min[15:0]、act_max[31:16]  rd = 0
//   funct3 = 4  RUN_Q8   acc 加 bias、requantize 成 int8，寫到 C + n·ldc + m（ldc 單位 byte）
//                                                                          rd = status
// funct3 = 3、5、6、7 不管 funct7 都一樣，所以 SET_A/B/C/MK/NL/OFS 兩種 RUN 共用。
//
// 4 個 32-bit phase cycle counter：0 LOAD_A、1 LOAD_B、2 COMPUTE、3 WRITE_C。
// gemm_engine 每個 cycle 報一個 phase（v3 讀、算、寫重疊之後的定義見 gemm_engine.v），報哪個就加哪一個，
// 跨 RUN 一直累加，只有 rst_n 會清 0，software 取前後的差。
//
// RUN 先用完整 32 bits 檢查參數，規則和 npu_emu.cc 的 params_ok 一樣：
//   1 ≤ M ≤ 256、1 ≤ K ≤ 2048、M·ceil(K/128) ≤ 1024（v3 Opt D，A 最多 128 KB）、1 ≤ N ≤ 4096、M ≤ ldc ≤ 4096、
//   -128 ≤ a_off、b_off ≤ 128、A/B/C 都 word aligned。
// RUN_Q8 的 ldc 單位是 byte、C 不用對齊，另外要 bias word aligned、SET_BIAS 的 rs2 是 0 或 1（1 時 N ≤ 512）、0 ≤ multiplier < 2^31、
//   -31 ≤ shift ≤ 0、-128 ≤ output_offset ≤ 127、-128 ≤ act_min ≤ act_max ≤ 127（都用完整的值檢查）。
// 不符合就回 status 2，不發任何 AXI request，C 不會被改到。
// 通過的話交給 gemm_engine，等最後一個 token 的 BRESP 收到才回 NPU_done；AXI 出錯回 status 1。
//
// Opt 5（sw/project/NPU_README.md 第 14 節）：funct7 的 bit 1 = 1 時是 LayerNorm 的指令（不看 bit 0）：
//   funct3 = 0  LN_SET      rs1 = 參數編號，rs2 = 值                          rd = 0
//   funct3 = 1  LN_RUN      rs1 = pass（1、2、3），blocking                    rd = status
//   funct3 = 2  LN_RD_SUM   rs1 = row（< 128，其他值回 0）                     rd = S[row]（int32）
//   funct3 = 3  LN_SET_MEAN rs1 = row（< 128，其他值忽略），rs2[7:0] = mean     rd = 0
//   funct3 = 4  LN_SET_RS   rs1 = row（< 128，其他值忽略），rs2[7:0] = rs       rd = 0
//   funct3 = 5  LN_RD_Q     rs1 = row（< 128，其他值回 0）                     rd = {OK[row], Q[row]}（v3 Opt I）
//   funct3 = 6 不做事，rd = 0；funct3 = 7 不管 funct7 都是 READ_CNT。
// LN_RUN 的檢查在 ln_engine（params_ok_o），不符合或 pass 不是 1–3 就回 status 2，不發 AXI request。
// v3 Opt I（sw/project/NPU_README.md 第 25 節）：FLAGS 的 bit 1 / bit 2 打開時，pass 1 / pass 2 最後 NPU 把每一列的
//   S 量化成 MEAN / VAR（Q[row]），判斷得出來的列 OK[row] = 1，pass 1 的同時寫進 MEAN[row]。
//
// v3 Opt E（sw/project/NPU_README.md 第 21 節）：funct7 的 bit 2 = 1 時是 softmax 的指令（不看 bit 0、1）：
//   funct3 = 0  SM_SET   rs1 = 參數編號，rs2 = 值                                   rd = 0
//   funct3 = 1  SM_LOAD  rs1 = table 的 byte address（word aligned），blocking         rd = status
//   funct3 = 2  SM_RUN   blocking                                                    rd = status
//   funct3 = 3–6 不做事，rd = 0；funct3 = 7 不管 funct7 都是 READ_CNT。
// SM_RUN 的檢查在 softmax_engine（params_ok_o），SM_LOAD 只檢查 address 對齊，不符合回 status 2，不發 AXI request。
//
// v3 Opt G（sw/project/NPU_README.md 第 23 節）：funct7 的 bit 3 = 1 時（不看 bit 0–2）：
//   funct3 = 0  SET_PF  rs1 = 下一個 A tile 的 byte address（0 = 不 prefetch），rs2 = 下一個 tile 的 M   rd = 0
//   funct3 = 1  SP_CAP  rs1 = tile + 1（0 = 不記錄），下一筆 RUN_Q8 記下不是 −128 的輸出     rd = 0（v3 Opt K）
//   funct3 = 2  RUN_SP  用記下來的值算 FC，跳過 0，blocking                                rd = status（v3 Opt K）
//   funct3 = 3–6 不做事，rd = 0；funct3 = 7 不管 funct7 都是 READ_CNT。
// RUN_SP（第 27 節）要有完整的 list、M ≤ 128、K 和 N 等於 list 的、a_off = 0、b_off = 128、A 對齊 128 bytes、
//   bias 照 m 索引，其他和 RUN_Q8 一樣檢查，不符合回 status 2。
// SET_PF 只給下一筆 RUN / RUN_Q8 用：RUN、RUN_Q8 收到時（不管參數對不對）就清成 0。
// rs1 ≠ 0 時 RUN 另外檢查 rs1 word aligned、1 ≤ rs2 ≤ 256、rs2·ceil(K/128) ≤ 1024（K 是這次 RUN 的 K）。
// 這次 RUN 讀、算、寫時，gemm_engine 把那個 tile 讀進另一個 A bank；下一筆 RUN 的 A、M、K 都一樣時就不用讀 A。
// AXI master 由 gemm_engine、ln_engine、softmax_engine 共用，最後一次接收的 RUN 是哪一種就接哪一個（都 idle 時才切換）。
//
// 每條 CUSTOM-0 都會讓 CPU 停住直到 NPU_done，所以每個 NPU_start 都要剛好回一次 NPU_done。
// CPU 的 EX stage 不檢查 NPU_done 屬於哪條 instruction，多出來的 NPU_done 會讓別的 instruction 提早完成。
module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    //output  [3:0] M_AXI_AWID,
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // AXI 的固定欄位；ADDR/LEN/VALID/READY、WDATA/WLAST 由 gemm_engine 或 ln_engine 驅動。
    assign M_AXI_AWSIZE  = 3'b010;     // 4 bytes per beat
    assign M_AXI_AWBURST = 2'b01;      // INCR
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // 沒用到的 inputs：funct3 只看低 3 bits（CPU 也只送 inst[14:12]），funct7 只看 bit 0–2，RID 不使用。
    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_inputs = &{1'b0, funct3_i[3], funct7_i[31:4], M_AXI_RID};
    /* verilator lint_on UNUSEDSIGNAL */

    wire f7_q8 = funct7_i[0];
    wire f7_ln = funct7_i[1];
    wire f7_sm = funct7_i[2];
    wire f7_pf = funct7_i[3];         // v3 Opt G

    localparam FUNCT3_SET_A   = 3'd0;
    localparam FUNCT3_SET_B   = 3'd1;
    localparam FUNCT3_SET_C   = 3'd2;
    localparam FUNCT3_SET_MK  = 3'd3;
    localparam FUNCT3_RUN     = 3'd4;
    localparam FUNCT3_SET_NL  = 3'd5;
    localparam FUNCT3_SET_OFS = 3'd6;
    localparam FUNCT3_READ_CNT = 3'd7;

    localparam FUNCT3_PF_SET      = 3'd0;     // funct7[3] = 1
    localparam FUNCT3_SP_CAP      = 3'd1;     // v3 Opt K
    localparam FUNCT3_RUN_SP      = 3'd2;

    localparam FUNCT3_LN_SET      = 3'd0;     // funct7[1] = 1
    localparam FUNCT3_LN_RUN      = 3'd1;
    localparam FUNCT3_LN_RD_SUM   = 3'd2;
    localparam FUNCT3_LN_SET_MEAN = 3'd3;
    localparam FUNCT3_LN_SET_RS   = 3'd4;
    localparam FUNCT3_LN_RD_Q     = 3'd5;     // v3 Opt I

    localparam FUNCT3_SM_SET  = 3'd0;     // funct7[2] = 1
    localparam FUNCT3_SM_LOAD = 3'd1;
    localparam FUNCT3_SM_RUN  = 3'd2;

    localparam STATUS_OK        = 32'd0;
    localparam STATUS_AXI_ERR   = 32'd1;
    localparam STATUS_PARAM_ERR = 32'd2;

    localparam STATE_IDLE   = 3'd0;
    localparam STATE_RUN    = 3'd1;   // 等 gemm_engine 的 response
    localparam STATE_LN_RUN = 3'd2;   // 等 ln_engine 的 response
    localparam STATE_SM_RUN = 3'd3;   // 等 softmax_engine 的 response
    localparam STATE_CHECK  = 3'd4;   // v3 Opt J：將 M*ceil(K/128) 與 pf_m*ceil(K/128) 檢查管線化 1 cycle

    reg [2:0] state_r;

    // SET_* 存下來的值，RUN 之後仍然保留。全部存完整 32 bits，RUN 時才檢查範圍。
    reg [31:0] a_addr_r;
    reg [31:0] b_addr_r;
    reg [31:0] c_addr_r;
    reg [31:0] m_r;
    reg [31:0] k_r;
    reg [31:0] n_r;
    reg [31:0] ldc_r;
    reg [31:0] a_off_r;
    reg [31:0] b_off_r;
    reg [31:0] bias_addr_r;
    reg [31:0] bias_mode_r;     // v3 Opt F：SET_BIAS 的 rs2
    reg [31:0] pf_addr_r;       // v3 Opt G：SET_PF
    reg [31:0] pf_m_r;
    reg [31:0] cap_r;           // v3 Opt K：SP_CAP 的 rs1
    reg [31:0] qm_mult_r;
    reg [31:0] qm_shift_r;
    reg [31:0] qo_off_r;
    reg [31:0] qo_act_r;

    reg        cmd_valid_r;
    reg        cmd_q8_r;        // 這次 RUN 是 RUN_Q8
    reg [13:0] chk_a_chunks_r;  // v3 Opt J：STATE_CHECK 用的 latched 乘積與檢查旗標
    reg [13:0] chk_pf_chunks_r;
    reg        chk_pf_en_r;
    reg        chk_other_ok_r;
    reg        chk_q8_r;
    reg        chk_sp_r;        // v3 Opt K：這次是 RUN_SP
    reg        cmd_sp_r;
    reg        sp_inval_r;
    reg        ln_valid_r;
    reg [ 1:0] ln_pass_r;
    reg        ln_sel_r;        // 1：AXI 接 ln_engine
    reg        sm_valid_r;
    reg        sm_load_r;       // 這次是 SM_LOAD
    reg [31:0] sm_tab_r;
    reg        sm_sel_r;        // 1：AXI 接 softmax_engine（ln_sel_r 這時是 0）

    // ---------------- 參數檢查（和 C model 一樣） ----------------
    wire        m_ok       = (m_r != 32'd0) && (m_r <= 32'd256);
    wire        k_ok       = (k_r != 32'd0) && (k_r <= 32'd2048);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [12:0] k_plus127  = {1'b0, k_r[11:0]} + 13'd127;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [13:0] a_chunks   = m_r[8:0] * k_plus127[11:7];          // M·ceil(K/128)，M、K 在範圍內時才有意義
    wire        n_ok       = (n_r != 32'd0) && (n_r <= 32'd4096);
    wire        ldc_ok     = (ldc_r >= m_r) && (ldc_r <= 32'd4096);
    wire        a_off_ok   = ($signed(a_off_r) >= -32'sd128) && ($signed(a_off_r) <= 32'sd128);
    wire        b_off_ok   = ($signed(b_off_r) >= -32'sd128) && ($signed(b_off_r) <= 32'sd128);
    wire        ab_aligned = (a_addr_r[1:0] == 2'b00) && (b_addr_r[1:0] == 2'b00);
    // v3 Opt G：prefetch 的 tile 和這次的 K 一起檢查（乘法結果在 STATE_CHECK 比對）
    wire [13:0] pf_chunks  = pf_m_r[8:0] * k_plus127[11:7];
    wire        pf_nonmul_ok = (pf_addr_r == 32'd0) ||
                               ((pf_addr_r[1:0] == 2'b00) && (pf_m_r != 32'd0) && (pf_m_r <= 32'd256));
    wire        common_ok  = m_ok && k_ok && n_ok && ldc_ok && a_off_ok && b_off_ok && ab_aligned && pf_nonmul_ok;
    wire        params_ok  = common_ok && (c_addr_r[1:0] == 2'b00);

    // RUN_Q8 多出來的檢查
    wire signed [15:0] act_min = qo_act_r[15:0];
    wire signed [15:0] act_max = qo_act_r[31:16];
    wire        bias_ok    = (bias_addr_r[1:0] == 2'b00) &&
                             ((bias_mode_r == 32'd0) || ((bias_mode_r == 32'd1) && (n_r <= 32'd512)));
    wire        mult_ok    = !qm_mult_r[31];
    wire        shift_ok   = ($signed(qm_shift_r) >= -32'sd31) && ($signed(qm_shift_r) <= 32'sd0);
    wire        out_off_ok = ($signed(qo_off_r) >= -32'sd128) && ($signed(qo_off_r) <= 32'sd127);
    wire        act_ok     = (act_min >= -16'sd128) && (act_max <= 16'sd127) && (act_min <= act_max);
    wire        params_ok_q8 = common_ok && bias_ok && mult_ok && shift_ok && out_off_ok && act_ok;

    // v3 Opt K：RUN_SP。list 的狀態由 gemm_engine 裡的 sparse_unit 給
    wire        sp_ok;
    wire [ 3:0] sp_tiles;
    wire [ 7:0] sp_n;
    wire        params_ok_sp = sp_ok && (m_r != 32'd0) && (m_r <= 32'd128) &&
                               (k_r == {20'd0, sp_tiles, 8'd0}) && (k_r != 32'd0) &&
                               (n_r == {24'd0, sp_n}) && ldc_ok &&
                               (a_off_r == 32'd0) && (b_off_r == 32'd128) && (a_addr_r[6:0] == 7'd0) &&
                               (bias_addr_r[1:0] == 2'b00) && (bias_mode_r == 32'd0) &&
                               mult_ok && shift_ok && out_off_ok && act_ok;
    wire [31:0] cap_tile     = cap_r - 32'd1;

    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] rshift     = 32'd0 - qm_shift_r;                        // -shift，檢查過時是 0–31
    /* verilator lint_on UNUSEDSIGNAL */

    // ---------------- gemm_engine ----------------
    // dot_array 的 lanes。Opt 1 用 4（一個 cycle 4 個 MAC，和 v1 一樣），Opt 2 改成 32，Opt 4 改成 64，v3 Opt B 改成 128。
    localparam NPU_P = 128;

    wire       cmd_ready;
    wire       rsp_valid;
    wire [1:0] rsp_err;
    wire [3:0] phase;           // {WRITE_C, COMPUTE, LOAD_B, LOAD_A}

    wire [31:0] g_araddr;
    wire [ 7:0] g_arlen;
    wire        g_arvalid;
    wire        g_rready;
    wire [31:0] g_awaddr;
    wire [ 7:0] g_awlen;
    wire        g_awvalid;
    wire [31:0] g_wdata;
    wire [ 3:0] g_wstrb;
    wire        g_wlast;
    wire        g_wvalid;
    wire        g_bready;
    wire        g_sel     = !ln_sel_r && !sm_sel_r;
    wire        g_arready = M_AXI_ARREADY && g_sel;
    wire        g_rvalid  = M_AXI_RVALID  && g_sel;
    wire        g_awready = M_AXI_AWREADY && g_sel;
    wire        g_wready  = M_AXI_WREADY  && g_sel;
    wire        g_bvalid  = M_AXI_BVALID  && g_sel;

    // v3 Opt J：NPU top 與三個子引擎各放一級本地同步 reset FF，將 cpu_psr 的跨晶片 fanout 從 785 降至 4，消除 async recovery 瓶頸
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_top_n;
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_gemm_n;
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_ln_n;
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_sm_n;
    always @(posedge clk) begin
        rst_top_n  <= rst_n;
        rst_gemm_n <= rst_n;
        rst_ln_n   <= rst_n;
        rst_sm_n   <= rst_n;
    end

    // v3 Opt K：sparse_unit ↔ ln_engine 的 X buffer。讀的 address 低 2 bits 由 sparse_unit 自己選 byte
    wire        x_sel;
    wire        x_we;
    wire [15:0] x_waddr;
    wire [ 7:0] x_wdata;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] x_raddr;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [31:0] x_rdata;

    /* verilator lint_off PINCONNECTEMPTY */
    gemm_engine #(
        .P (NPU_P)
    ) u_gemm_engine (
        .clk           (clk),
        .rst_n         (rst_gemm_n),
        .cmd_valid_i   (cmd_valid_r),
        .cmd_ready_o   (cmd_ready),
        .cmd_a_addr_i  (a_addr_r),
        .cmd_b_addr_i  (b_addr_r),
        .cmd_c_addr_i  (c_addr_r),
        .cmd_m_i       (m_r[8:0]),
        .cmd_k_i       (k_r[11:0]),
        .cmd_n_i       (n_r[12:0]),
        .cmd_ldc_i     (ldc_r[12:0]),
        .cmd_a_off_i   (a_off_r[8:0]),
        .cmd_b_off_i   (b_off_r[8:0]),
        .cmd_q8_i      (cmd_q8_r),
        .cmd_bias_addr_i (bias_addr_r),
        .cmd_bias_en_i (bias_addr_r != 32'd0),
        .cmd_bias_vec_i (bias_mode_r[0]),
        .cmd_pf_en_i   (pf_addr_r != 32'd0),
        .cmd_pf_addr_i (pf_addr_r),
        .cmd_pf_m_i    (pf_m_r[8:0]),
        .cmd_mult_i    (qm_mult_r[30:0]),
        .cmd_rshift_i  (rshift[4:0]),
        .cmd_out_off_i (qo_off_r[7:0]),
        .cmd_act_min_i (qo_act_r[7:0]),
        .cmd_act_max_i (qo_act_r[23:16]),
        .cmd_sp_i      (cmd_sp_r),
        .cmd_cap_i     (cap_r != 32'd0),
        .cmd_cap_ok_i  (cap_tile[31:3] == 29'd0),
        .cmd_cap_tile_i(cap_tile[2:0]),
        .sp_inval_i    (sp_inval_r),
        .sp_ok_o       (sp_ok),
        .sp_tiles_o    (sp_tiles),
        .sp_n_o        (sp_n),
        .x_sel_o       (x_sel),
        .x_we_o        (x_we),
        .x_waddr_o     (x_waddr),
        .x_wdata_o     (x_wdata),
        .x_raddr_o     (x_raddr),
        .x_rdata_i     (x_rdata),
        .busy_o        (),
        .phase_o       (phase),
        .rsp_valid_o   (rsp_valid),
        .rsp_err_o     (rsp_err),
        .M_AXI_ARADDR  (g_araddr),
        .M_AXI_ARLEN   (g_arlen),
        .M_AXI_ARVALID (g_arvalid),
        .M_AXI_ARREADY (g_arready),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (g_rvalid),
        .M_AXI_RREADY  (g_rready),
        .M_AXI_AWADDR  (g_awaddr),
        .M_AXI_AWLEN   (g_awlen),
        .M_AXI_AWVALID (g_awvalid),
        .M_AXI_AWREADY (g_awready),
        .M_AXI_WDATA   (g_wdata),
        .M_AXI_WSTRB   (g_wstrb),
        .M_AXI_WLAST   (g_wlast),
        .M_AXI_WVALID  (g_wvalid),
        .M_AXI_WREADY  (g_wready),
        .M_AXI_BRESP   (M_AXI_BRESP),
        .M_AXI_BVALID  (g_bvalid),
        .M_AXI_BREADY  (g_bready)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------------- ln_engine（Opt 5） ----------------
    wire [31:0] l_araddr;
    wire [ 7:0] l_arlen;
    wire        l_arvalid;
    wire        l_rready;
    wire [31:0] l_awaddr;
    wire [ 7:0] l_awlen;
    wire        l_awvalid;
    wire [31:0] l_wdata;
    wire        l_wlast;
    wire        l_wvalid;
    wire        l_bready;
    wire        l_arready = M_AXI_ARREADY && ln_sel_r;
    wire        l_rvalid  = M_AXI_RVALID  && ln_sel_r;
    wire        l_awready = M_AXI_AWREADY && ln_sel_r;
    wire        l_wready  = M_AXI_WREADY  && ln_sel_r;
    wire        l_bvalid  = M_AXI_BVALID  && ln_sel_r;

    wire        ln_idle_cmd  = (state_r == STATE_IDLE) && NPU_start && f7_ln && !f7_sm && !f7_pf;
    wire        ln_row_ok    = (rs1_i[31:7] == 25'd0);
    wire        ln_set       = ln_idle_cmd && (funct3_i[2:0] == FUNCT3_LN_SET);
    wire        ln_mean_we   = ln_idle_cmd && (funct3_i[2:0] == FUNCT3_LN_SET_MEAN) && ln_row_ok;
    wire        ln_rs_we     = ln_idle_cmd && (funct3_i[2:0] == FUNCT3_LN_SET_RS) && ln_row_ok;
    wire [31:0] ln_sum;
    wire [ 8:0] ln_q;
    wire        ln_params_ok;
    wire        ln_rsp_valid;
    wire [ 1:0] ln_rsp_err;
    wire        ln_pass_ok   = (rs1_i == 32'd1) || (rs1_i == 32'd2) || (rs1_i == 32'd3);

    /* verilator lint_off PINCONNECTEMPTY */
    ln_engine u_ln_engine (
        .clk           (clk),
        .rst_n         (rst_ln_n),
        .set_valid_i   (ln_set),
        .set_idx_i     (rs1_i),
        .set_val_i     (rs2_i),
        .mean_we_i     (ln_mean_we),
        .rs_we_i       (ln_rs_we),
        .row_i         (rs1_i[6:0]),
        .row_val_i     (rs2_i[7:0]),
        .sum_o         (ln_sum),
        .q_o           (ln_q),
        .params_ok_o   (ln_params_ok),
        .ext_we_i      (x_we),
        .ext_waddr_i   (x_waddr),
        .ext_wdata_i   (x_wdata),
        .ext_sel_i     (x_sel),
        .ext_raddr_i   (x_raddr[15:2]),
        .ext_rdata_o   (x_rdata),
        .cmd_valid_i   (ln_valid_r),
        .cmd_pass_i    (ln_pass_r),
        .cmd_ready_o   (),
        .rsp_valid_o   (ln_rsp_valid),
        .rsp_err_o     (ln_rsp_err),
        .M_AXI_ARADDR  (l_araddr),
        .M_AXI_ARLEN   (l_arlen),
        .M_AXI_ARVALID (l_arvalid),
        .M_AXI_ARREADY (l_arready),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (l_rvalid),
        .M_AXI_RREADY  (l_rready),
        .M_AXI_AWADDR  (l_awaddr),
        .M_AXI_AWLEN   (l_awlen),
        .M_AXI_AWVALID (l_awvalid),
        .M_AXI_AWREADY (l_awready),
        .M_AXI_WDATA   (l_wdata),
        .M_AXI_WLAST   (l_wlast),
        .M_AXI_WVALID  (l_wvalid),
        .M_AXI_WREADY  (l_wready),
        .M_AXI_BRESP   (M_AXI_BRESP),
        .M_AXI_BVALID  (l_bvalid),
        .M_AXI_BREADY  (l_bready)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------------- softmax_engine（v3 Opt E） ----------------
    wire [31:0] s_araddr;
    wire [ 7:0] s_arlen;
    wire        s_arvalid;
    wire        s_rready;
    wire [31:0] s_awaddr;
    wire [ 7:0] s_awlen;
    wire        s_awvalid;
    wire [31:0] s_wdata;
    wire [ 3:0] s_wstrb;
    wire        s_wlast;
    wire        s_wvalid;
    wire        s_bready;
    wire        s_arready = M_AXI_ARREADY && sm_sel_r;
    wire        s_rvalid  = M_AXI_RVALID  && sm_sel_r;
    wire        s_awready = M_AXI_AWREADY && sm_sel_r;
    wire        s_wready  = M_AXI_WREADY  && sm_sel_r;
    wire        s_bvalid  = M_AXI_BVALID  && sm_sel_r;

    wire        sm_idle_cmd  = (state_r == STATE_IDLE) && NPU_start && f7_sm && !f7_pf && (funct3_i[2:0] != FUNCT3_READ_CNT);
    wire        sm_set       = sm_idle_cmd && (funct3_i[2:0] == FUNCT3_SM_SET);
    wire        sm_params_ok;
    wire        sm_rsp_valid;
    wire [ 1:0] sm_rsp_err;

    softmax_engine u_softmax_engine (
        .clk           (clk),
        .rst_n         (rst_sm_n),
        .set_valid_i   (sm_set),
        .set_idx_i     (rs1_i),
        .set_val_i     (rs2_i),
        .params_ok_o   (sm_params_ok),
        .cmd_valid_i   (sm_valid_r),
        .cmd_load_i    (sm_load_r),
        .cmd_tab_i     (sm_tab_r),
        .rsp_valid_o   (sm_rsp_valid),
        .rsp_err_o     (sm_rsp_err),
        .M_AXI_ARADDR  (s_araddr),
        .M_AXI_ARLEN   (s_arlen),
        .M_AXI_ARVALID (s_arvalid),
        .M_AXI_ARREADY (s_arready),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (s_rvalid),
        .M_AXI_RREADY  (s_rready),
        .M_AXI_AWADDR  (s_awaddr),
        .M_AXI_AWLEN   (s_awlen),
        .M_AXI_AWVALID (s_awvalid),
        .M_AXI_AWREADY (s_awready),
        .M_AXI_WDATA   (s_wdata),
        .M_AXI_WSTRB   (s_wstrb),
        .M_AXI_WLAST   (s_wlast),
        .M_AXI_WVALID  (s_wvalid),
        .M_AXI_WREADY  (s_wready),
        .M_AXI_BRESP   (M_AXI_BRESP),
        .M_AXI_BVALID  (s_bvalid),
        .M_AXI_BREADY  (s_bready)
    );

    // AXI master：ln_sel_r、sm_sel_r 只在三個 engine 都 idle 時（接收 RUN 的那個 cycle）改變，最多一個是 1
    assign M_AXI_ARADDR  = sm_sel_r ? s_araddr  : ln_sel_r ? l_araddr  : g_araddr;
    assign M_AXI_ARLEN   = sm_sel_r ? s_arlen   : ln_sel_r ? l_arlen   : g_arlen;
    assign M_AXI_ARVALID = sm_sel_r ? s_arvalid : ln_sel_r ? l_arvalid : g_arvalid;
    assign M_AXI_RREADY  = sm_sel_r ? s_rready  : ln_sel_r ? l_rready  : g_rready;
    assign M_AXI_AWADDR  = sm_sel_r ? s_awaddr  : ln_sel_r ? l_awaddr  : g_awaddr;
    assign M_AXI_AWLEN   = sm_sel_r ? s_awlen   : ln_sel_r ? l_awlen   : g_awlen;
    assign M_AXI_AWVALID = sm_sel_r ? s_awvalid : ln_sel_r ? l_awvalid : g_awvalid;
    assign M_AXI_WDATA   = sm_sel_r ? s_wdata   : ln_sel_r ? l_wdata   : g_wdata;
    assign M_AXI_WSTRB   = sm_sel_r ? s_wstrb   : ln_sel_r ? 4'b1111   : g_wstrb;
    assign M_AXI_WLAST   = sm_sel_r ? s_wlast   : ln_sel_r ? l_wlast   : g_wlast;
    assign M_AXI_WVALID  = sm_sel_r ? s_wvalid  : ln_sel_r ? l_wvalid  : g_wvalid;
    assign M_AXI_BREADY  = sm_sel_r ? s_bready  : ln_sel_r ? l_bready  : g_bready;

    // ---------------- phase cycle counters ----------------
    reg [31:0] cnt_load_a_r;
    reg [31:0] cnt_load_b_r;
    reg [31:0] cnt_compute_r;
    reg [31:0] cnt_write_c_r;

    always @(posedge clk) begin
        if (!rst_top_n) begin
            cnt_load_a_r  <= 32'd0;
            cnt_load_b_r  <= 32'd0;
            cnt_compute_r <= 32'd0;
            cnt_write_c_r <= 32'd0;
        end else begin
            if (phase[0]) cnt_load_a_r  <= cnt_load_a_r  + 32'd1;
            if (phase[1]) cnt_load_b_r  <= cnt_load_b_r  + 32'd1;
            if (phase[2]) cnt_compute_r <= cnt_compute_r + 32'd1;
            if (phase[3]) cnt_write_c_r <= cnt_write_c_r + 32'd1;
        end
    end

    // READ_CNT：rs1 用完整 32 bits 判斷，4 以上回 0
    reg [31:0] cnt_rd;

    always @(*) begin
        case (rs1_i[1:0])
            2'd0:    cnt_rd = cnt_load_a_r;
            2'd1:    cnt_rd = cnt_load_b_r;
            2'd2:    cnt_rd = cnt_compute_r;
            default: cnt_rd = cnt_write_c_r;
        endcase
        if (rs1_i[31:2] != 30'd0)
            cnt_rd = 32'd0;
    end

    always @(posedge clk) begin
        if (!rst_top_n) begin
            state_r     <= STATE_IDLE;
            NPU_out     <= 32'd0;
            NPU_done    <= 1'b0;
            a_addr_r    <= 32'd0;
            b_addr_r    <= 32'd0;
            c_addr_r    <= 32'd0;
            m_r         <= 32'd0;
            k_r         <= 32'd0;
            n_r         <= 32'd0;
            ldc_r       <= 32'd0;
            a_off_r     <= 32'd0;
            b_off_r     <= 32'd0;
            bias_addr_r <= 32'd0;
            bias_mode_r <= 32'd0;
            pf_addr_r   <= 32'd0;
            pf_m_r      <= 32'd0;
            cap_r       <= 32'd0;
            chk_sp_r    <= 1'b0;
            cmd_sp_r    <= 1'b0;
            sp_inval_r  <= 1'b0;
            qm_mult_r   <= 32'd0;
            qm_shift_r  <= 32'd0;
            qo_off_r    <= 32'd0;
            qo_act_r    <= 32'd0;
            cmd_valid_r     <= 1'b0;
            cmd_q8_r        <= 1'b0;
            chk_a_chunks_r  <= 14'd0;
            chk_pf_chunks_r <= 14'd0;
            chk_pf_en_r     <= 1'b0;
            chk_other_ok_r  <= 1'b0;
            chk_q8_r        <= 1'b0;
            ln_valid_r      <= 1'b0;
            ln_pass_r   <= 2'd0;
            ln_sel_r    <= 1'b0;
            sm_valid_r  <= 1'b0;
            sm_load_r   <= 1'b0;
            sm_tab_r    <= 32'd0;
            sm_sel_r    <= 1'b0;
        end else begin
            NPU_done <= 1'b0;

            // gemm_engine 在 cmd_valid_r 的下一個 edge 才收下 SET_PF 的值，收下之後才清（v3 Opt G）
            if (cmd_valid_r && cmd_ready) begin
                cmd_valid_r <= 1'b0;
                pf_addr_r   <= 32'd0;
                cap_r       <= 32'd0;
            end

            // ln_engine、softmax_engine 在 IDLE 時一定接收，所以只拉一個 cycle
            ln_valid_r <= 1'b0;
            sm_valid_r <= 1'b0;
            sp_inval_r <= 1'b0;

            case (state_r)
                STATE_IDLE: begin
                    if (NPU_start) begin
                        // 除了 RUN 通過檢查之外，其他情況都在下一個 cycle 回 NPU_done。
                        NPU_out  <= STATUS_OK;
                        NPU_done <= 1'b1;

                        if (funct3_i[2:0] == FUNCT3_READ_CNT) begin
                            NPU_out <= cnt_rd;
                        end else if (f7_pf) begin
                            if (funct3_i[2:0] == FUNCT3_PF_SET) begin
                                pf_addr_r <= rs1_i;
                                pf_m_r    <= rs2_i;
                            end else if (funct3_i[2:0] == FUNCT3_SP_CAP) begin
                                cap_r <= rs1_i;
                            end else if (funct3_i[2:0] == FUNCT3_RUN_SP) begin
                                NPU_done       <= 1'b0;
                                chk_a_chunks_r <= 14'd0;
                                chk_pf_en_r    <= 1'b0;
                                chk_other_ok_r <= params_ok_sp;
                                chk_q8_r       <= 1'b1;
                                chk_sp_r       <= 1'b1;
                                state_r        <= STATE_CHECK;
                            end
                        end else if (f7_sm) begin
                            // SM_SET 由 softmax_engine 在同一個 edge 寫入
                            case (funct3_i[2:0])
                                FUNCT3_SM_LOAD: begin
                                    if (rs1_i[1:0] == 2'b00) begin
                                        NPU_done   <= 1'b0;
                                        sm_valid_r <= 1'b1;
                                        sm_load_r  <= 1'b1;
                                        sm_tab_r   <= rs1_i;
                                        ln_sel_r   <= 1'b0;
                                        sm_sel_r   <= 1'b1;
                                        state_r    <= STATE_SM_RUN;
                                    end else begin
                                        NPU_out <= STATUS_PARAM_ERR;
                                    end
                                end
                                FUNCT3_SM_RUN: begin
                                    if (sm_params_ok) begin
                                        NPU_done   <= 1'b0;
                                        sm_valid_r <= 1'b1;
                                        sm_load_r  <= 1'b0;
                                        ln_sel_r   <= 1'b0;
                                        sm_sel_r   <= 1'b1;
                                        state_r    <= STATE_SM_RUN;
                                    end else begin
                                        NPU_out <= STATUS_PARAM_ERR;
                                    end
                                end
                                default: ;
                            endcase
                        end else if (f7_ln) begin
                            // LN_SET、LN_SET_MEAN、LN_SET_RS 由 ln_engine 在同一個 edge 寫入
                            case (funct3_i[2:0])
                                FUNCT3_LN_RUN: begin
                                    if (ln_pass_ok && ln_params_ok) begin
                                        NPU_done   <= 1'b0;
                                        ln_valid_r <= 1'b1;
                                        ln_pass_r  <= rs1_i[1:0];
                                        ln_sel_r   <= 1'b1;
                                        sp_inval_r <= 1'b1;     // X buffer 會被蓋掉
                                        sm_sel_r   <= 1'b0;
                                        state_r    <= STATE_LN_RUN;
                                    end else begin
                                        NPU_out <= STATUS_PARAM_ERR;
                                    end
                                end
                                FUNCT3_LN_RD_SUM: NPU_out <= ln_row_ok ? ln_sum : 32'd0;
                                FUNCT3_LN_RD_Q:   NPU_out <= ln_row_ok ? {23'd0, ln_q} : 32'd0;
                                default: ;
                            endcase
                        end else begin
                        case (funct3_i[2:0])
                            FUNCT3_SET_A: begin
                                if (f7_q8) begin                        // SET_BIAS
                                    bias_addr_r <= rs1_i;
                                    bias_mode_r <= rs2_i;
                                end else begin
                                    a_addr_r <= rs1_i;
                                end
                            end
                            FUNCT3_SET_B: begin
                                if (f7_q8) begin                        // SET_QM
                                    qm_mult_r  <= rs1_i;
                                    qm_shift_r <= rs2_i;
                                end else begin
                                    b_addr_r <= rs1_i;
                                end
                            end
                            FUNCT3_SET_C: begin
                                if (f7_q8) begin                        // SET_QO
                                    qo_off_r <= rs1_i;
                                    qo_act_r <= rs2_i;
                                end else begin
                                    c_addr_r <= rs1_i;
                                end
                            end
                            FUNCT3_SET_MK: begin
                                m_r <= rs1_i;
                                k_r <= rs2_i;
                            end
                            FUNCT3_SET_NL: begin
                                n_r   <= rs1_i;
                                ldc_r <= rs2_i;
                            end
                            FUNCT3_SET_OFS: begin
                                a_off_r <= rs1_i;
                                b_off_r <= rs2_i;
                            end
                            FUNCT3_RUN: begin
                                // v3 Opt J：延遲 1 cycle 到 STATE_CHECK 完成乘法範圍比對，切斷 k_r→NPU_done 長路徑
                                NPU_done        <= 1'b0;
                                chk_a_chunks_r  <= a_chunks;
                                chk_pf_chunks_r <= pf_chunks;
                                chk_pf_en_r     <= (pf_addr_r != 32'd0);
                                chk_other_ok_r  <= f7_q8 ? params_ok_q8 : params_ok;
                                chk_q8_r        <= f7_q8;
                                chk_sp_r        <= 1'b0;
                                state_r         <= STATE_CHECK;
                            end
                            default: ;
                        endcase
                        end
                    end
                end

                STATE_CHECK: begin
                    // SET_PF 只給這一筆用：參數不合法時這裡清，合法時 gemm_engine 收下之後清
                    if (chk_other_ok_r && (chk_a_chunks_r <= 14'd1024) &&
                        (!chk_pf_en_r || (chk_pf_chunks_r <= 14'd1024))) begin
                        cmd_valid_r <= 1'b1;
                        cmd_q8_r    <= chk_q8_r;
                        cmd_sp_r    <= chk_sp_r;
                        ln_sel_r    <= 1'b0;
                        sm_sel_r    <= 1'b0;
                        state_r     <= STATE_RUN;
                    end else begin
                        NPU_out   <= STATUS_PARAM_ERR;
                        NPU_done  <= 1'b1;
                        pf_addr_r <= 32'd0;
                        cap_r     <= 32'd0;
                        if (cap_r != 32'd0)
                            sp_inval_r <= 1'b1;
                        state_r   <= STATE_IDLE;
                    end
                end

                STATE_RUN: begin
                    if (rsp_valid) begin
                        NPU_out  <= (rsp_err == 2'b00) ? STATUS_OK : STATUS_AXI_ERR;
                        NPU_done <= 1'b1;
                        state_r  <= STATE_IDLE;
                    end
                end

                // ln_engine 回 response 的同一個 edge 回到 IDLE
                STATE_LN_RUN: begin
                    if (ln_rsp_valid) begin
                        NPU_out  <= (ln_rsp_err == 2'b00) ? STATUS_OK : STATUS_AXI_ERR;
                        NPU_done <= 1'b1;
                        state_r  <= STATE_IDLE;
                    end
                end

                // softmax_engine 回 response 的下一個 cycle 就回到它的 IDLE
                default: begin                              // STATE_SM_RUN
                    if (sm_rsp_valid) begin
                        NPU_out  <= (sm_rsp_err == 2'b00) ? STATUS_OK : STATUS_AXI_ERR;
                        NPU_done <= 1'b1;
                        state_r  <= STATE_IDLE;
                    end
                end
            endcase
        end
    end

endmodule
