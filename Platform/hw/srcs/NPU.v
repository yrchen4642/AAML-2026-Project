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
//   funct3 = 1  SET_QM   rs1 = output_multiplier，rs2 = output_shift（signed）     rd = 0
//   funct3 = 2  SET_QO   rs1 = output_offset，rs2 = act_min[15:0]、act_max[31:16]  rd = 0
//   funct3 = 4  RUN_Q8   acc 加 bias、requantize 成 int8，寫到 C + n·ldc + m（ldc 單位 byte）
//                                                                          rd = status
// funct3 = 3、5、6、7 不管 funct7 都一樣，所以 SET_A/B/C/MK/NL/OFS 兩種 RUN 共用。
//
// 4 個 32-bit phase cycle counter：0 LOAD_A、1 LOAD_B、2 COMPUTE、3 WRITE_C。
// gemm_engine 在哪個 phase 就加哪一個，跨 RUN 一直累加，只有 rst_n 會清 0，software 取前後的差。
//
// RUN 先用完整 32 bits 檢查參數，規則和 npu_emu.cc 的 params_ok 一樣：
//   1 ≤ M ≤ 256、1 ≤ K ≤ 2048、M·K4 ≤ 65536、1 ≤ N ≤ 4096、M ≤ ldc ≤ 4096、
//   -128 ≤ a_off、b_off ≤ 128、A/B/C 都 word aligned。
// RUN_Q8 的 ldc 單位是 byte、C 不用對齊，另外要 bias word aligned、0 ≤ multiplier < 2^31、
//   -31 ≤ shift ≤ 0、-128 ≤ output_offset ≤ 127、-128 ≤ act_min ≤ act_max ≤ 127（都用完整的值檢查）。
// 不符合就回 status 2，不發任何 AXI request，C 不會被改到。
// 通過的話交給 gemm_engine，等最後一個 token 的 BRESP 收到才回 NPU_done；AXI 出錯回 status 1。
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
    // AXI 的固定欄位；ADDR/LEN/VALID/READY、WDATA/WLAST 由 gemm_engine 驅動。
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

    // 沒用到的 inputs：funct3 只看低 3 bits（CPU 也只送 inst[14:12]），funct7 只看 bit 0，RID 不使用。
    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_inputs = &{1'b0, funct3_i[3], funct7_i[31:1], M_AXI_RID};
    /* verilator lint_on UNUSEDSIGNAL */

    wire f7_q8 = funct7_i[0];

    localparam FUNCT3_SET_A   = 3'd0;
    localparam FUNCT3_SET_B   = 3'd1;
    localparam FUNCT3_SET_C   = 3'd2;
    localparam FUNCT3_SET_MK  = 3'd3;
    localparam FUNCT3_RUN     = 3'd4;
    localparam FUNCT3_SET_NL  = 3'd5;
    localparam FUNCT3_SET_OFS = 3'd6;
    localparam FUNCT3_READ_CNT = 3'd7;

    localparam STATUS_OK        = 32'd0;
    localparam STATUS_AXI_ERR   = 32'd1;
    localparam STATUS_PARAM_ERR = 32'd2;

    localparam STATE_IDLE = 1'b0;
    localparam STATE_RUN  = 1'b1;   // 等 gemm_engine 的 response

    reg state_r;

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
    reg [31:0] qm_mult_r;
    reg [31:0] qm_shift_r;
    reg [31:0] qo_off_r;
    reg [31:0] qo_act_r;

    reg        cmd_valid_r;
    reg        cmd_q8_r;        // 這次 RUN 是 RUN_Q8

    // ---------------- 參數檢查（和 C model 一樣） ----------------
    wire        m_ok       = (m_r != 32'd0) && (m_r <= 32'd256);
    wire        k_ok       = (k_r != 32'd0) && (k_r <= 32'd2048);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [12:0] k_plus3    = {1'b0, k_r[11:0]} + 13'd3;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [20:0] a_bytes    = m_r[8:0] * {k_plus3[11:2], 2'b00};    // M、K 在範圍內時才有意義
    wire        a_bytes_ok = (a_bytes <= 21'd65536);
    wire        n_ok       = (n_r != 32'd0) && (n_r <= 32'd4096);
    wire        ldc_ok     = (ldc_r >= m_r) && (ldc_r <= 32'd4096);
    wire        a_off_ok   = ($signed(a_off_r) >= -32'sd128) && ($signed(a_off_r) <= 32'sd128);
    wire        b_off_ok   = ($signed(b_off_r) >= -32'sd128) && ($signed(b_off_r) <= 32'sd128);
    wire        ab_aligned = (a_addr_r[1:0] == 2'b00) && (b_addr_r[1:0] == 2'b00);
    wire        common_ok  = m_ok && k_ok && a_bytes_ok && n_ok && ldc_ok && a_off_ok && b_off_ok && ab_aligned;
    wire        params_ok  = common_ok && (c_addr_r[1:0] == 2'b00);

    // RUN_Q8 多出來的檢查
    wire signed [15:0] act_min = qo_act_r[15:0];
    wire signed [15:0] act_max = qo_act_r[31:16];
    wire        bias_ok    = (bias_addr_r[1:0] == 2'b00);
    wire        mult_ok    = !qm_mult_r[31];
    wire        shift_ok   = ($signed(qm_shift_r) >= -32'sd31) && ($signed(qm_shift_r) <= 32'sd0);
    wire        out_off_ok = ($signed(qo_off_r) >= -32'sd128) && ($signed(qo_off_r) <= 32'sd127);
    wire        act_ok     = (act_min >= -16'sd128) && (act_max <= 16'sd127) && (act_min <= act_max);
    wire        params_ok_q8 = common_ok && bias_ok && mult_ok && shift_ok && out_off_ok && act_ok;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] rshift     = 32'd0 - qm_shift_r;                        // -shift，檢查過時是 0–31
    /* verilator lint_on UNUSEDSIGNAL */

    // ---------------- gemm_engine ----------------
    // dot_array 的 lanes。Opt 1 用 4（一個 cycle 4 個 MAC，和 v1 一樣），Opt 2 改成 32，Opt 4 改成 64。
    localparam NPU_P = 64;

    wire       cmd_ready;
    wire       rsp_valid;
    wire [1:0] rsp_err;
    wire [3:0] phase;           // {WRITE_C, COMPUTE, LOAD_B, LOAD_A}

    /* verilator lint_off PINCONNECTEMPTY */
    gemm_engine #(
        .P (NPU_P)
    ) u_gemm_engine (
        .clk           (clk),
        .rst_n         (rst_n),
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
        .cmd_mult_i    (qm_mult_r[30:0]),
        .cmd_rshift_i  (rshift[4:0]),
        .cmd_out_off_i (qo_off_r[7:0]),
        .cmd_act_min_i (qo_act_r[7:0]),
        .cmd_act_max_i (qo_act_r[23:16]),
        .busy_o        (),
        .phase_o       (phase),
        .rsp_valid_o   (rsp_valid),
        .rsp_err_o     (rsp_err),
        .M_AXI_ARADDR  (M_AXI_ARADDR),
        .M_AXI_ARLEN   (M_AXI_ARLEN),
        .M_AXI_ARVALID (M_AXI_ARVALID),
        .M_AXI_ARREADY (M_AXI_ARREADY),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (M_AXI_RVALID),
        .M_AXI_RREADY  (M_AXI_RREADY),
        .M_AXI_AWADDR  (M_AXI_AWADDR),
        .M_AXI_AWLEN   (M_AXI_AWLEN),
        .M_AXI_AWVALID (M_AXI_AWVALID),
        .M_AXI_AWREADY (M_AXI_AWREADY),
        .M_AXI_WDATA   (M_AXI_WDATA),
        .M_AXI_WSTRB   (M_AXI_WSTRB),
        .M_AXI_WLAST   (M_AXI_WLAST),
        .M_AXI_WVALID  (M_AXI_WVALID),
        .M_AXI_WREADY  (M_AXI_WREADY),
        .M_AXI_BRESP   (M_AXI_BRESP),
        .M_AXI_BVALID  (M_AXI_BVALID),
        .M_AXI_BREADY  (M_AXI_BREADY)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------------- phase cycle counters ----------------
    reg [31:0] cnt_load_a_r;
    reg [31:0] cnt_load_b_r;
    reg [31:0] cnt_compute_r;
    reg [31:0] cnt_write_c_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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
            qm_mult_r   <= 32'd0;
            qm_shift_r  <= 32'd0;
            qo_off_r    <= 32'd0;
            qo_act_r    <= 32'd0;
            cmd_valid_r <= 1'b0;
            cmd_q8_r    <= 1'b0;
        end else begin
            NPU_done <= 1'b0;

            if (cmd_valid_r && cmd_ready)
                cmd_valid_r <= 1'b0;

            case (state_r)
                STATE_IDLE: begin
                    if (NPU_start) begin
                        // 除了 RUN 通過檢查之外，其他情況都在下一個 cycle 回 NPU_done。
                        NPU_out  <= STATUS_OK;
                        NPU_done <= 1'b1;

                        case (funct3_i[2:0])
                            FUNCT3_SET_A: begin
                                if (f7_q8)
                                    bias_addr_r <= rs1_i;               // SET_BIAS
                                else
                                    a_addr_r <= rs1_i;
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
                                if (f7_q8 ? params_ok_q8 : params_ok) begin
                                    // NPU 只有在 gemm_engine 回到 IDLE 的同一個 edge 才回 IDLE，所以這裡 cmd_ready 一定是 1。
                                    NPU_done    <= 1'b0;
                                    cmd_valid_r <= 1'b1;
                                    cmd_q8_r    <= f7_q8;
                                    state_r     <= STATE_RUN;
                                end else begin
                                    NPU_out <= STATUS_PARAM_ERR;
                                end
                            end
                            FUNCT3_READ_CNT: NPU_out <= cnt_rd;
                        endcase
                    end
                end

                STATE_RUN: begin
                    if (rsp_valid) begin
                        NPU_out  <= (rsp_err == 2'b00) ? STATUS_OK : STATUS_AXI_ERR;
                        NPU_done <= 1'b1;
                        state_r  <= STATE_IDLE;
                    end
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

endmodule
