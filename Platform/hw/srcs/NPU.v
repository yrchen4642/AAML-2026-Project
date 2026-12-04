`timescale 1ns / 1ps

// NPU top-level：把 CUSTOM-0 instruction 轉成 dot_product_engine 的 internal command interface。
//
// 暫定 CUSTOM-0 encoding（等 software teammate 確認後可能會改）：
//   funct3 = 0  SCALAR     NPU_out = rs1 + rs2 + funct7（保留給平台的 NPU stub test）
//   funct3 = 3  DP_CONFIG  rs1 = K，rs2 = {rhs_offset[8:0] @ [24:16], lhs_offset[8:0] @ [8:0]}，NPU_out = 0
//   funct3 = 4  DP_RUN     rs1 = lhs_addr，rs2 = rhs_addr，NPU_out = INT32 dot product（出錯時為 0）
//   funct3 = 5  DP_STATUS  NPU_out = {30'd0, 上一次 DP_RUN 的 error code}
//   其他 funct3            NPU_out = 0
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
    // Baseline 只讀不寫：write channels 全部保持 inactive。
    assign M_AXI_AWADDR  = 32'd0;
    assign M_AXI_AWLEN   = 8'h00;
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_AWVALID = 1'b0;
    assign M_AXI_WDATA   = 32'd0;
    assign M_AXI_WSTRB   = 4'b1111;
    assign M_AXI_WLAST   = 1'b0;
    assign M_AXI_WVALID  = 1'b0;
    assign M_AXI_BREADY  = 1'b1;

    // Read：ARADDR/ARLEN/ARVALID/RREADY 由 axi_read_engine 驅動，其餘是固定值。
    assign M_AXI_ARSIZE  = 3'b010;     // 4 bytes per beat
    assign M_AXI_ARBURST = 2'b01;      // INCR
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // 沒用到的 inputs：funct3 只看低 3 bits（CPU 也只送 inst[14:12]），write/B channel 與 RID 不使用。
    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_inputs = &{1'b0, funct3_i[3], M_AXI_AWREADY, M_AXI_WREADY, M_AXI_BRESP,
                           M_AXI_BVALID, M_AXI_RID};
    /* verilator lint_on UNUSEDSIGNAL */

    localparam FUNCT3_SCALAR    = 3'd0;
    localparam FUNCT3_DP_CONFIG = 3'd3;
    localparam FUNCT3_DP_RUN    = 3'd4;
    localparam FUNCT3_DP_STATUS = 3'd5;

    localparam STATE_IDLE = 1'b0;
    localparam STATE_RUN  = 1'b1;   // 等 dot_product_engine 的 response

    reg state_r;

    // DP_CONFIG 存下來的值，一直保留到下一次 DP_CONFIG（同一層 FC/BMM 只要設定一次）。
    // Reset 後 K = 0，沒設定就直接 DP_RUN 會回 err = 01，不會讀到任何 memory。
    reg [11:0]       cfg_k_r;
    reg signed [8:0] cfg_lhs_offset_r;
    reg signed [8:0] cfg_rhs_offset_r;
    reg [ 1:0]       last_err_r;

    reg        cmd_valid_r;
    reg [31:0] cmd_lhs_addr_r;
    reg [31:0] cmd_rhs_addr_r;

    wire               cmd_ready;
    wire               rsp_valid;
    wire signed [31:0] rsp_result;
    wire [ 1:0]        rsp_err;

    /* verilator lint_off PINCONNECTEMPTY */
    dot_product_engine u_dot_product_engine (
        .clk              (clk),
        .rst_n            (rst_n),
        .cmd_valid_i      (cmd_valid_r),
        .cmd_ready_o      (cmd_ready),
        .cmd_lhs_addr_i   (cmd_lhs_addr_r),
        .cmd_rhs_addr_i   (cmd_rhs_addr_r),
        .cmd_k_i          (cfg_k_r),
        .cmd_lhs_offset_i (cfg_lhs_offset_r),
        .cmd_rhs_offset_i (cfg_rhs_offset_r),
        .busy_o           (),
        .rsp_valid_o      (rsp_valid),
        .rsp_result_o     (rsp_result),
        .rsp_err_o        (rsp_err),
        .M_AXI_ARADDR     (M_AXI_ARADDR),
        .M_AXI_ARLEN      (M_AXI_ARLEN),
        .M_AXI_ARVALID    (M_AXI_ARVALID),
        .M_AXI_ARREADY    (M_AXI_ARREADY),
        .M_AXI_RDATA      (M_AXI_RDATA),
        .M_AXI_RRESP      (M_AXI_RRESP),
        .M_AXI_RLAST      (M_AXI_RLAST),
        .M_AXI_RVALID     (M_AXI_RVALID),
        .M_AXI_RREADY     (M_AXI_RREADY)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r          <= STATE_IDLE;
            NPU_out          <= 32'd0;
            NPU_done         <= 1'b0;
            cfg_k_r          <= 12'd0;
            cfg_lhs_offset_r <= 9'sd0;
            cfg_rhs_offset_r <= 9'sd0;
            last_err_r       <= 2'b00;
            cmd_valid_r      <= 1'b0;
            cmd_lhs_addr_r   <= 32'd0;
            cmd_rhs_addr_r   <= 32'd0;
        end else begin
            NPU_done <= 1'b0;

            if (cmd_valid_r && cmd_ready)
                cmd_valid_r <= 1'b0;

            case (state_r)
                STATE_IDLE: begin
                    if (NPU_start) begin
                        case (funct3_i[2:0])
                            FUNCT3_SCALAR: begin
                                NPU_out  <= rs1_i + rs2_i + funct7_i;
                                NPU_done <= 1'b1;
                            end

                            FUNCT3_DP_CONFIG: begin
                                // K 超過 12 bits 時存成 0，讓 DP_RUN 回 err = 01，而不是被截斷成錯的長度。
                                cfg_k_r          <= (|rs1_i[31:12]) ? 12'd0 : rs1_i[11:0];
                                cfg_lhs_offset_r <= rs2_i[ 8: 0];
                                cfg_rhs_offset_r <= rs2_i[24:16];
                                NPU_out          <= 32'd0;
                                NPU_done         <= 1'b1;
                            end

                            FUNCT3_DP_RUN: begin
                                // NPU 只有在 dot_product_engine 回到 IDLE 後才會回 IDLE，所以這裡 cmd_ready 一定是 1。
                                cmd_lhs_addr_r <= rs1_i;
                                cmd_rhs_addr_r <= rs2_i;
                                cmd_valid_r    <= 1'b1;
                                state_r        <= STATE_RUN;
                            end

                            FUNCT3_DP_STATUS: begin
                                NPU_out  <= {30'd0, last_err_r};
                                NPU_done <= 1'b1;
                            end

                            default: begin
                                NPU_out  <= 32'd0;
                                NPU_done <= 1'b1;
                            end
                        endcase
                    end
                end

                STATE_RUN: begin
                    if (rsp_valid) begin
                        NPU_out    <= (rsp_err == 2'b00) ? rsp_result : 32'd0;
                        last_err_r <= rsp_err;
                        NPU_done   <= 1'b1;
                        state_r    <= STATE_IDLE;
                    end
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

endmodule
