`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// npu_requant：int8 conv 每個 channel 的輸出轉換，和 TFLM 結果 bit-exact
// （double-rounding 版的 MultiplyByQuantizedMultiplier，見 common.h）：
//
//   x   = acc + bias[ch]                                （bias_en 時才加）
//   y   = SaturatingRoundingDoublingHighMul(x << left_shift, mult[ch])
//   y   = RoundingDivideByPOT(y, right_shift)
//   out = clamp(y + out_off, act_min, act_max)
//   left_shift = max(shift[ch], 0)，right_shift = max(-shift[ch], 0)
//
// 三張 per-channel 表（最多 512 個 channel）由 burst 引擎透過
// tbl_we / tbl_sel / tbl_waddr / tbl_wdata 寫入。
// Pipeline：查表 -> 加 bias / 左移 -> 32x32 乘法 -> rounding high mul
//           -> rounding 右移 -> 加 offset / clamp      （7 拍後 done）
//////////////////////////////////////////////////////////////////////////////////
module npu_requant (
    input                     clk,
    input                     rst_n,

    // 寫表（來自 burst 引擎）
    input                     tbl_we,
    input      [1:0]          tbl_sel,     // 0 bias，1 multiplier，2 shift
    input      [8:0]          tbl_waddr,
    input      [31:0]         tbl_wdata,

    // 這一層的設定
    input                     bias_en,
    input      signed [15:0]  out_off,
    input      signed [15:0]  act_min,
    input      signed [15:0]  act_max,

    // 一次 requant
    input                     start,
    input      signed [31:0]  acc,
    input      [8:0]          ch,
    output reg                done,
    output reg signed [31:0]  result
);
    // ---- per-channel 表（BRAM / distributed RAM，讀取慢一拍）----
    reg [31:0] bias_mem  [0:511];
    reg [31:0] mult_mem  [0:511];
    reg [7:0]  shift_mem [0:511];
    reg [31:0] bias_q, mult_q;
    reg [7:0]  shift_q;
    reg [8:0]  rd_addr;

    always @(posedge clk) begin
        if (tbl_we && tbl_sel == 2'd0) bias_mem[tbl_waddr]  <= tbl_wdata;
        if (tbl_we && tbl_sel == 2'd1) mult_mem[tbl_waddr]  <= tbl_wdata;
        if (tbl_we && tbl_sel == 2'd2) shift_mem[tbl_waddr] <= tbl_wdata[7:0];
        bias_q  <= bias_mem[rd_addr];
        mult_q  <= mult_mem[rd_addr];
        shift_q <= shift_mem[rd_addr];
    end

    // ---- pipeline 暫存器 ----
    reg [5:0]         v;            // 每個 stage 的 valid
    reg signed [31:0] acc0;         // stage 0/1：acc 等查表結果
    reg signed [31:0] a_r, m_r;     // stage 2：乘法的兩個 operand
    reg               ovf_r;        //          SRDHM 飽和的特例
    reg [4:0]         rs_r, rs_r3, rs_r4;
    reg signed [63:0] prod_r;       // stage 3：64-bit 乘積
    reg signed [31:0] hi_r;         // stage 4：SaturatingRoundingDoublingHighMul
    reg signed [31:0] y_r;          // stage 5：RoundingDivideByPOT

    // stage 2：加 bias、拆 shift、左移
    wire signed [31:0] x_w     = acc0 + (bias_en ? $signed(bias_q) : 32'sd0);
    wire signed [7:0]  shift_s = $signed(shift_q);
    wire               shl     = (shift_s > 8'sd0);
    wire [4:0]         ls_w    = shl ? shift_q[4:0] : 5'd0;
    wire [4:0]         rs_w    = shl ? 5'd0 : (5'd0 - shift_q[4:0]);   // -shift
    wire signed [31:0] a_w     = x_w <<< ls_w;
    wire signed [31:0] m_w     = $signed(mult_q);

    // stage 4：(ab + nudge) / 2^31，和 C++ 一樣往 0 截斷
    wire signed [63:0] nudge   = prod_r[63] ? -64'sd1073741823 : 64'sd1073741824;
    wire signed [63:0] s_w     = prod_r + nudge;
    wire signed [63:0] s_adj   = s_w[63] ? s_w + 64'sd2147483647 : s_w;
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [63:0] q_w     = s_adj >>> 31;   // 結果放得進 32 bits
    /* verilator lint_on UNUSEDSIGNAL */

    // stage 5：四捨五入的算術右移
    wire [31:0]        mask_w  = (32'd1 << rs_r4) - 32'd1;
    wire [31:0]        rem_w   = hi_r & mask_w;
    wire [31:0]        thr_w   = (mask_w >> 1) + {31'd0, hi_r[31]};
    wire signed [31:0] rdbp_w  = (hi_r >>> rs_r4) + ((rem_w > thr_w) ? 32'sd1 : 32'sd0);

    // stage 6：加 output offset，再 clamp
    wire signed [31:0] off_w   = y_r + {{16{out_off[15]}}, out_off};
    wire signed [31:0] lo_w    = {{16{act_min[15]}}, act_min};
    wire signed [31:0] hiw_w   = {{16{act_max[15]}}, act_max};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v       <= 6'd0;
            rd_addr <= 9'd0;
            acc0    <= 32'sd0;
            a_r     <= 32'sd0;
            m_r     <= 32'sd0;
            ovf_r   <= 1'b0;
            rs_r    <= 5'd0;
            rs_r3   <= 5'd0;
            rs_r4   <= 5'd0;
            prod_r  <= 64'sd0;
            hi_r    <= 32'sd0;
            y_r     <= 32'sd0;
            done    <= 1'b0;
            result  <= 32'sd0;
        end else begin
            v    <= {v[4:0], start};
            done <= 1'b0;

            // stage 0：送查表位址（資料兩拍後才有效）
            if (start) begin
                rd_addr <= ch;
                acc0    <= acc;
            end
            // stage 2（v[1]）：查表結果有效
            if (v[1]) begin
                a_r   <= a_w;
                m_r   <= m_w;
                ovf_r <= (a_w == 32'sh80000000) && (m_w == 32'sh80000000);
                rs_r  <= rs_w;
            end
            // stage 3：32x32 -> 64 乘法
            if (v[2]) begin
                prod_r <= a_r * m_r;
                rs_r3  <= rs_r;
            end
            // stage 4：rounding doubling high mul（含飽和）
            if (v[3]) begin
                hi_r  <= ovf_r ? 32'sh7fffffff : q_w[31:0];
                rs_r4 <= rs_r3;
            end
            // stage 5：rounding divide by 2^n
            if (v[4]) y_r <= rdbp_w;
            // stage 6：offset + clamp
            if (v[5]) begin
                result <= (off_w < lo_w) ? lo_w : ((off_w > hiw_w) ? hiw_w : off_w);
                done   <= 1'b1;
            end
        end
    end
endmodule
