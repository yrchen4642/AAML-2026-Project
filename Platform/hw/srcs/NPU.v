`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// NPU：Lab 2 的 AXI4 burst SIMD MAC 加速器
//
// CUSTOM-0 命令（funct3 / funct7，要和 sw/project/lab2_api.cc 對齊）：
//   0 CFG     rs1 = N（元素數，<= 1024）  rs2 = input_offset（9-bit signed）
//             funct7 = 1：下一次 MAC 接著累加，不清 0
//             同時清掉 sticky error                                   -> 0
//   0 QCFG    funct7 = 2：rs1 = {act_max[15:0], act_min[15:0]}
//             rs2 = {bias_en, output_offset[15:0]}                    -> 0
//   1 LOAD_A  rs1 = ptr1  rs2[1:0] = slot     把 A burst 讀進 slot    -> status
//   2 MAC     rs1 = ptr2  rs2[1:0] = slot     讀 B，算 dot(A slot, B)
//   3 RUN_AB  rs1 = ptr1  rs2 = ptr2          LOAD_A(slot 0) 再 MAC
//   4 STATUS                                  -> {27'b0, sticky error}
//   5 LOAD_W  rs1 = word 對齊位址  rs2 = word 數                       -> status
//             funct7 = 0：filter 快取（W buffer，<= 32768 words）
//             funct7 = 1/2/3：requant 的 bias / multiplier / shift 表（<= 512）
//   6 MAC_W   rs1 = B 在 W 裡的 byte offset  rs2[1:0] = slot
//             dot(A slot, W)，完全不走 AXI
//   7 REQ     rs1 = acc  rs2 = channel    -> clamp(MBQM(acc + bias) + offset)
//
// 指標可以不對齊：從 ptr & ~3 開始讀 ceil((ptr[1:0] + N) / 4) 個 word，
// 再由硬體（npu_mac16）對齊。
// AXI 出錯時命令一樣會結束、送一個 NPU_done，NPU_out 不用管；
// 錯誤原因記在 sticky error：
//   [0] RLAST 太早  [1] 少了 RLAST  [2] RRESP 錯誤  [3] 位址不合法
//   [4] 長度超過 buffer
//////////////////////////////////////////////////////////////////////////////////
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
    output reg [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output reg M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output reg [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output reg M_AXI_WLAST,
    output reg M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output reg [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output reg M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // ------------------------------------------------------------------
    // Lab 2 只讀不寫，AXI write channel 全部不用。
    // ------------------------------------------------------------------
    assign M_AXI_AWLEN   = 8'h00;
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_WSTRB   = 4'b1111;
    assign M_AXI_BREADY  = 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            M_AXI_AWADDR  <= 32'd0;
            M_AXI_AWVALID <= 1'b0;
            M_AXI_WDATA   <= 32'd0;
            M_AXI_WLAST   <= 1'b0;
            M_AXI_WVALID  <= 1'b0;
        end
    end

    // AR channel：INCR burst、每 beat 4 bytes，長度由 burst 引擎決定。
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // ------------------------------------------------------------------
    // 命令
    // ------------------------------------------------------------------
    localparam F3_CFG    = 3'd0;   // funct7：0 CFG，1 CFG + 保留 acc，2 QCFG
    localparam F3_LOAD_A = 3'd1;
    localparam F3_MAC    = 3'd2;
    localparam F3_RUN_AB = 3'd3;
    localparam F3_STATUS = 3'd4;
    localparam F3_LOAD_W = 3'd5;   // funct7：0 filter，1 bias，2 mult，3 shift
    localparam F3_MAC_W  = 3'd6;
    localparam F3_REQ    = 3'd7;

    localparam MAX_N     = 11'd1024;
    localparam MAX_W     = 16'd32768;  // W buffer：32768 words = 128 KiB
    localparam MAX_Q     = 16'd512;    // requant 表：512 個 channel

    // burst 引擎要寫到哪裡
    localparam D_A  = 3'd0;
    localparam D_B  = 3'd1;
    localparam D_W  = 3'd2;
    localparam D_QB = 3'd3;   // bias 表
    localparam D_QM = 3'd4;   // multiplier 表
    localparam D_QS = 3'd5;   // shift 表

    localparam S_IDLE = 3'd0;
    localparam S_LOAD = 3'd1;   // 只有載入的命令，或 RUN_AB 的前半
    localparam S_LDB  = 3'd2;   // 載入 B，接著計算
    localparam S_MAC  = 3'd3;   // 計算 dot product
    localparam S_REQ  = 3'd4;   // 做 requant

    reg [2:0]        state;
    reg              run_after_a;   // RUN_AB：A 載完接著載 B
    reg [10:0]       n_r;           // 元素數（CFG）
    reg signed [9:0] off_r;         // input offset（CFG）
    reg              acc_keep;      // CFG funct7[0]
    reg [4:0]        err_sticky;
    reg [1:0]        slot_r;        // 這個命令用的 A slot
    reg [1:0]        a_off [0:3];   // 每個 A slot 的 byte offset（ptr1[1:0]）
    reg [31:0]       ptr2_r;
    reg              src_w;         // MAC 的 B 從 W buffer 讀
    reg [12:0]       w_row_r;       // MAC_W：W 的起始 row
    reg [3:0]        w_off_r;       // MAC_W：該 row 內的 byte offset
    reg              q_bias_en;     // QCFG
    reg signed [15:0] q_out_off, q_act_min, q_act_max;

    // ---- burst 引擎 ----
    reg         ld_start;
    reg [2:0]   ld_dest;
    reg [31:0]  ld_addr;
    reg [15:0]  ld_nwords;
    wire        ld_done;
    wire [3:0]  ld_err;
    wire        ld_wr_en;
    wire [15:0] ld_wr_idx;
    wire [31:0] ld_wr_data;
    wire [31:0] ld_araddr;
    wire        ld_arvalid;

    npu_axi_rd #(.IDX_W(16)) u_axi_rd (
        .clk     (clk),
        .rst_n   (rst_n),
        .start   (ld_start),
        .addr    (ld_addr),
        .nwords  (ld_nwords),
        .done    (ld_done),
        .err     (ld_err),
        .wr_en   (ld_wr_en),
        .wr_idx  (ld_wr_idx),
        .wr_data (ld_wr_data),
        .araddr  (ld_araddr),
        .arlen   (M_AXI_ARLEN),
        .arvalid (ld_arvalid),
        .arready (M_AXI_ARREADY),
        .rdata   (M_AXI_RDATA),
        .rresp   (M_AXI_RRESP),
        .rlast   (M_AXI_RLAST),
        .rvalid  (M_AXI_RVALID),
        .rready  (M_AXI_RREADY)
    );

    always @(*) begin
        M_AXI_ARADDR  = ld_araddr;
        M_AXI_ARVALID = ld_arvalid;
    end

    // operand 從 byte offset off 開始、共 n 個元素時，要讀幾個 word
    function [15:0] op_words;
        input [1:0]  off;
        input [10:0] n;
        begin
            op_words = (n == 11'd0) ? 16'd0 :
                       (({14'd0, off} + {5'd0, n} + 16'd3) >> 2);
        end
    endfunction

    // ---- 內部 buffer ----
    //   A：4 個 slot x 128 rows，B：128 rows，W：8192 rows（128 KiB filter 快取）
    wire [7:0]   mac_row;
    wire [127:0] a_rdata, b_rdata, w_rdata;

    npu_buf #(.ROW_W(9)) u_buf_a (
        .clk   (clk),
        .we    (ld_wr_en && ld_dest == D_A),
        .waddr ({slot_r, ld_wr_idx[8:0]}),
        .wdata (ld_wr_data),
        .raddr ({slot_r, mac_row[6:0]}),
        .rdata (a_rdata)
    );

    npu_buf #(.ROW_W(7)) u_buf_b (
        .clk   (clk),
        .we    (ld_wr_en && ld_dest == D_B),
        .waddr (ld_wr_idx[8:0]),
        .wdata (ld_wr_data),
        .raddr (mac_row[6:0]),
        .rdata (b_rdata)
    );

    npu_buf #(.ROW_W(13)) u_buf_w (
        .clk   (clk),
        .we    (ld_wr_en && ld_dest == D_W),
        .waddr (ld_wr_idx[14:0]),
        .wdata (ld_wr_data),
        .raddr (w_row_r + {5'd0, mac_row}),
        .rdata (w_rdata)
    );

    // ---- dot product 引擎 ----
    reg                mac_start;
    wire               mac_done;
    wire signed [31:0] mac_acc;

    npu_mac16 u_mac (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (mac_start),
        .n         (n_r),
        .a_off     ({2'b00, a_off[slot_r]}),
        .b_off     (src_w ? w_off_r : {2'b00, ptr2_r[1:0]}),
        .in_off    (off_r),
        .acc_clear (!acc_keep),
        .rd_row    (mac_row),
        .a_row     (a_rdata),
        .b_row     (src_w ? w_rdata : b_rdata),
        .done      (mac_done),
        .acc       (mac_acc)
    );

    // ---- requant ----
    reg                rq_start;
    reg signed [31:0]  rq_acc;
    reg [8:0]          rq_ch;
    wire               rq_done;
    wire signed [31:0] rq_result;

    npu_requant u_requant (
        .clk       (clk),
        .rst_n     (rst_n),
        .tbl_we    (ld_wr_en && (ld_dest == D_QB || ld_dest == D_QM || ld_dest == D_QS)),
        .tbl_sel   ((ld_dest == D_QB) ? 2'd0 : (ld_dest == D_QM) ? 2'd1 : 2'd2),
        .tbl_waddr (ld_wr_idx[8:0]),
        .tbl_wdata (ld_wr_data),
        .bias_en   (q_bias_en),
        .out_off   (q_out_off),
        .act_min   (q_act_min),
        .act_max   (q_act_max),
        .start     (rq_start),
        .acc       (rq_acc),
        .ch        (rq_ch),
        .done      (rq_done),
        .result    (rq_result)
    );

    // ------------------------------------------------------------------
    // 命令 FSM。NPU_done 只拉一拍，而且同一拍就回到 S_IDLE，
    // 所以下一個 NPU_start 馬上就能接（back-to-back）。
    // ------------------------------------------------------------------
    wire [2:0] f3      = funct3_i[2:0];
    wire [1:0] f7      = funct7_i[1:0];
    wire       uses_n  = (f3 == F3_LOAD_A) || (f3 == F3_MAC) ||
                         (f3 == F3_RUN_AB) || (f3 == F3_MAC_W);
    wire [15:0] cap_w  = (f7 == 2'd0) ? MAX_W : MAX_Q;   // LOAD_W / LOAD_Q 的上限

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            NPU_out     <= 32'd0;
            NPU_done    <= 1'b0;
            run_after_a <= 1'b0;
            n_r         <= 11'd0;
            off_r       <= 10'sd0;
            acc_keep    <= 1'b0;
            err_sticky  <= 5'd0;
            slot_r      <= 2'd0;
            ptr2_r      <= 32'd0;
            src_w       <= 1'b0;
            w_row_r     <= 13'd0;
            w_off_r     <= 4'd0;
            q_bias_en   <= 1'b0;
            q_out_off   <= 16'sd0;
            q_act_min   <= -16'sd128;
            q_act_max   <= 16'sd127;
            ld_dest     <= D_A;
            ld_start    <= 1'b0;
            ld_addr     <= 32'd0;
            ld_nwords   <= 16'd0;
            mac_start   <= 1'b0;
            rq_start    <= 1'b0;
            rq_acc      <= 32'sd0;
            rq_ch       <= 9'd0;
            for (i = 0; i < 4; i = i + 1) a_off[i] <= 2'd0;
        end else begin
            NPU_done  <= 1'b0;
            ld_start  <= 1'b0;
            mac_start <= 1'b0;
            rq_start  <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (NPU_start && uses_n && n_r > MAX_N) begin
                        // N 太大：直接拒絕，不碰 bus
                        err_sticky <= err_sticky | 5'b10000;
                        NPU_out    <= 32'd0;
                        NPU_done   <= 1'b1;
                    end else if (NPU_start) begin
                        case (f3)
                            F3_CFG: begin
                                if (f7 == 2'd2) begin               // QCFG
                                    q_act_min <= rs1_i[15:0];
                                    q_act_max <= rs1_i[31:16];
                                    q_out_off <= rs2_i[15:0];
                                    q_bias_en <= rs2_i[16];
                                end else begin                      // CFG
                                    n_r        <= rs1_i[10:0];
                                    off_r      <= {rs2_i[8], rs2_i[8:0]};
                                    acc_keep   <= f7[0];
                                    err_sticky <= (rs1_i > {21'd0, MAX_N}) ? 5'b10000 : 5'd0;
                                end
                                NPU_out  <= 32'd0;
                                NPU_done <= 1'b1;
                            end
                            F3_LOAD_A, F3_RUN_AB: begin
                                slot_r      <= (f3 == F3_RUN_AB) ? 2'd0 : rs2_i[1:0];
                                a_off[(f3 == F3_RUN_AB) ? 2'd0 : rs2_i[1:0]] <= rs1_i[1:0];
                                ptr2_r      <= rs2_i;
                                run_after_a <= (f3 == F3_RUN_AB);
                                ld_dest     <= D_A;
                                ld_addr     <= rs1_i;
                                ld_nwords   <= op_words(rs1_i[1:0], n_r);
                                ld_start    <= 1'b1;
                                state       <= S_LOAD;
                            end
                            F3_MAC: begin
                                slot_r    <= rs2_i[1:0];
                                ptr2_r    <= rs1_i;
                                src_w     <= 1'b0;
                                ld_dest   <= D_B;
                                ld_addr   <= rs1_i;
                                ld_nwords <= op_words(rs1_i[1:0], n_r);
                                ld_start  <= 1'b1;
                                state     <= S_LDB;
                            end
                            F3_LOAD_W: begin
                                // rs1 = word 對齊的來源位址，rs2 = word 數
                                if (rs2_i > {16'd0, cap_w}) begin
                                    err_sticky <= err_sticky | 5'b10000;
                                    NPU_out    <= 32'd16;
                                    NPU_done   <= 1'b1;
                                end else begin
                                    run_after_a <= 1'b0;
                                    ld_dest     <= (f7 == 2'd0) ? D_W :
                                                   (f7 == 2'd1) ? D_QB :
                                                   (f7 == 2'd2) ? D_QM : D_QS;
                                    ld_addr     <= rs1_i;
                                    ld_nwords   <= rs2_i[15:0];
                                    ld_start    <= 1'b1;
                                    state       <= S_LOAD;
                                end
                            end
                            F3_MAC_W: begin
                                // rs1 = B 在 W buffer 裡的 byte offset
                                slot_r    <= rs2_i[1:0];
                                src_w     <= 1'b1;
                                w_row_r   <= rs1_i[16:4];
                                w_off_r   <= rs1_i[3:0];
                                mac_start <= 1'b1;
                                state     <= S_MAC;
                            end
                            F3_REQ: begin
                                rq_acc   <= rs1_i;
                                rq_ch    <= rs2_i[8:0];
                                rq_start <= 1'b1;
                                state    <= S_REQ;
                            end
                            F3_STATUS: begin
                                NPU_out  <= {27'd0, err_sticky};
                                NPU_done <= 1'b1;
                            end
                            default: begin
                                NPU_out  <= 32'd0;
                                NPU_done <= 1'b1;
                            end
                        endcase
                    end
                end

                S_LOAD: begin
                    if (ld_done) begin
                        err_sticky <= err_sticky | {1'b0, ld_err};
                        if (ld_err != 4'd0 || !run_after_a) begin
                            NPU_out  <= {28'd0, ld_err};       // 回傳載入狀態
                            NPU_done <= 1'b1;
                            state    <= S_IDLE;
                        end else begin
                            src_w     <= 1'b0;                 // RUN_AB：換載 B
                            ld_dest   <= D_B;
                            ld_addr   <= ptr2_r;
                            ld_nwords <= op_words(ptr2_r[1:0], n_r);
                            ld_start  <= 1'b1;
                            state     <= S_LDB;
                        end
                    end
                end

                S_LDB: begin
                    if (ld_done) begin
                        err_sticky <= err_sticky | {1'b0, ld_err};
                        if (ld_err != 4'd0) begin
                            NPU_out  <= 32'd0;                 // 不用管
                            NPU_done <= 1'b1;
                            state    <= S_IDLE;
                        end else begin
                            mac_start <= 1'b1;
                            state     <= S_MAC;
                        end
                    end
                end

                S_MAC: begin
                    if (mac_done) begin
                        NPU_out  <= mac_acc;
                        NPU_done <= 1'b1;
                        state    <= S_IDLE;
                    end
                end

                S_REQ: begin
                    if (rq_done) begin
                        NPU_out  <= rq_result;
                        NPU_done <= 1'b1;
                        state    <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // 故意不用的輸入 / bits
    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_ok = &{1'b0, funct3_i[3], funct7_i[31:2], rs2_i[31:17],
                       M_AXI_AWREADY, M_AXI_WREADY, M_AXI_BRESP, M_AXI_BVALID,
                       M_AXI_RID, ld_wr_idx[15], rs1_i[31:17]};
    /* verilator lint_on UNUSEDSIGNAL */
endmodule
