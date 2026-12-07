`timescale 1ns / 1ps

// NPU top-level：software interface v1（見 Platform/sw/project/NPU_README.md、npu_cmd.h）。
//
//   funct3 = 0  SET_A   rs1 = packed A 的 byte address              rd = 0
//   funct3 = 1  SET_B   rs1 = packed B 的 byte address              rd = 0
//   funct3 = 2  SET_C   rs1 = C（int32[M]）的 byte address          rd = 0
//   funct3 = 3  SET_MK  rs1 = M，rs2 = K                            rd = 0
//   funct3 = 4  RUN     C[m] = Σ_k A[m][k] × B[k]，blocking          rd = status（0 OK、1 error）
//   funct3 5–7  保留                                                rd = 0，不做任何事
// funct7 不看（v1 一律送 0）。SET_* 的值在 RUN 之後仍然保留。
//
// RUN 先檢查參數，規則和 npu_api.cc 的 C model 一樣：
//   1 ≤ M ≤ 252、1 ≤ K ≤ 254、ceil(M/4)·K ≤ 1024、A/B/C 都 word aligned。
// 不符合就直接回 status 1，不發任何 AXI request，C 不會被改到。
// 通過的話交給 gemv_engine，等它讀完 B、算完 A、把 C 寫回並收到最後一個 BRESP 才回 NPU_done。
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
    // AXI 的固定欄位；ADDR/LEN/VALID/READY、WDATA/WLAST 由 gemv_engine 驅動。
    assign M_AXI_AWSIZE  = 3'b010;     // 4 bytes per beat
    assign M_AXI_AWBURST = 2'b01;      // INCR
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_WSTRB   = 4'b1111;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // 沒用到的 inputs：funct3 只看低 3 bits（CPU 也只送 inst[14:12]），funct7 v1 不看，RID 不使用。
    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_inputs = &{1'b0, funct3_i[3], funct7_i, M_AXI_RID};
    /* verilator lint_on UNUSEDSIGNAL */

    localparam FUNCT3_SET_A  = 3'd0;
    localparam FUNCT3_SET_B  = 3'd1;
    localparam FUNCT3_SET_C  = 3'd2;
    localparam FUNCT3_SET_MK = 3'd3;
    localparam FUNCT3_RUN    = 3'd4;

    localparam STATE_IDLE = 1'b0;
    localparam STATE_RUN  = 1'b1;   // 等 gemv_engine 的 response

    reg state_r;

    // SET_* 存下來的值，RUN 之後仍然保留。M、K 存完整 32 bits，RUN 時才檢查範圍。
    reg [31:0] a_addr_r;
    reg [31:0] b_addr_r;
    reg [31:0] c_addr_r;
    reg [31:0] m_r;
    reg [31:0] k_r;

    reg        cmd_valid_r;

    // ---------------- 參數檢查（和 C model 一樣） ----------------
    wire       m_ok       = (m_r != 32'd0) && (m_r <= 32'd252);
    wire       k_ok       = (k_r != 32'd0) && (k_r <= 32'd254);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [8:0] m_plus3    = {1'b0, m_r[7:0]} + 9'd3;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [13:0] a_words   = m_plus3[7:2] * k_r[7:0];     // M、K 在範圍內時才有意義
    wire       a_words_ok = (a_words <= 14'd1024);
    wire       aligned    = (a_addr_r[1:0] == 2'b00) && (b_addr_r[1:0] == 2'b00) && (c_addr_r[1:0] == 2'b00);
    wire       params_ok  = m_ok && k_ok && a_words_ok && aligned;

    // ---------------- gemv_engine ----------------
    wire       cmd_ready;
    wire       rsp_valid;
    wire [1:0] rsp_err;

    /* verilator lint_off PINCONNECTEMPTY */
    gemv_engine u_gemv_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .cmd_valid_i   (cmd_valid_r),
        .cmd_ready_o   (cmd_ready),
        .cmd_a_addr_i  (a_addr_r),
        .cmd_b_addr_i  (b_addr_r),
        .cmd_c_addr_i  (c_addr_r),
        .cmd_m_i       (m_r[7:0]),
        .cmd_k_i       (k_r[7:0]),
        .busy_o        (),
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
            state_r     <= STATE_IDLE;
            NPU_out     <= 32'd0;
            NPU_done    <= 1'b0;
            a_addr_r    <= 32'd0;
            b_addr_r    <= 32'd0;
            c_addr_r    <= 32'd0;
            m_r         <= 32'd0;
            k_r         <= 32'd0;
            cmd_valid_r <= 1'b0;
        end else begin
            NPU_done <= 1'b0;

            if (cmd_valid_r && cmd_ready)
                cmd_valid_r <= 1'b0;

            case (state_r)
                STATE_IDLE: begin
                    if (NPU_start) begin
                        // 除了 RUN 通過檢查之外，其他情況都在下一個 cycle 回 NPU_done。
                        NPU_out  <= 32'd0;
                        NPU_done <= 1'b1;

                        case (funct3_i[2:0])
                            FUNCT3_SET_A:  a_addr_r <= rs1_i;
                            FUNCT3_SET_B:  b_addr_r <= rs1_i;
                            FUNCT3_SET_C:  c_addr_r <= rs1_i;
                            FUNCT3_SET_MK: begin
                                m_r <= rs1_i;
                                k_r <= rs2_i;
                            end
                            FUNCT3_RUN: begin
                                if (params_ok) begin
                                    // NPU 只有在 gemv_engine 回到 IDLE 的同一個 edge 才回 IDLE，所以這裡 cmd_ready 一定是 1。
                                    NPU_done    <= 1'b0;
                                    cmd_valid_r <= 1'b1;
                                    state_r     <= STATE_RUN;
                                end else begin
                                    NPU_out <= 32'd1;
                                end
                            end
                            default: ;   // funct3 5–7：保留，rd = 0
                        endcase
                    end
                end

                STATE_RUN: begin
                    if (rsp_valid) begin
                        NPU_out  <= (rsp_err == 2'b00) ? 32'd0 : 32'd1;
                        NPU_done <= 1'b1;
                        state_r  <= STATE_IDLE;
                    end
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

endmodule
