`timescale 1ns / 1ps

// Opt 5：int8 MUL，和 TFLM reference_integer_ops::Mul 的一個元素 bit-exact：
//   q = clamp(MBQM((a + in1_off) · (b + in2_off), out_mult, out_shift) + out_off, -128, 127)
// MBQM 見 ln_mbqm.v。activation 固定是 [-128, 127]（BERT 的 LayerNorm 都沒有 activation）。
//
// p_i 是一個 op 的量化參數，ln_engine 組出來，ln_mul、ln_addsub、ln_sqd 用一樣的切法：
//   [8:0] in1_off、[17:9] in2_off、[25:18] out_off、
//   [56:26] in1_mult、[61:57] in1_rshift、[92:62] in1_mask、
//   [123:93] in2_mult、[128:124] in2_rshift、[159:129] in2_mask、
//   [190:160] out_mult、[195:191] out_rshift、[226:196] out_mask
// MUL 只用 in1_off、in2_off、out_off 和 out_*。
//
// Pipeline：一個 cycle 收一個，a_i、b_i 之後第 8 個 cycle q_o 有效。
//   R1：a + in1_off、b + in2_off（[-256, 255]）
//   R2：兩個相乘，|乘積| ≤ 2^16
//   R3–R7：ln_mbqm
//   R8：加 out_off、clamp
module ln_mul (
    input                   clk,

    input      signed [7:0] a_i,
    input      signed [7:0] b_i,
    /* verilator lint_off UNUSEDSIGNAL */
    input      [226:0]      p_i,               // in1_*、in2_* 的 mult/shift 不用
    /* verilator lint_on UNUSEDSIGNAL */

    output reg signed [7:0] q_o
);

    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [ 8:0] in1_off    = p_i[8:0];
    wire signed [ 8:0] in2_off    = p_i[17:9];
    wire signed [ 7:0] out_off    = p_i[25:18];
    wire        [30:0] out_mult   = p_i[190:160];
    wire        [ 4:0] out_rshift = p_i[195:191];
    wire        [30:0] out_mask   = p_i[226:196];
    /* verilator lint_on UNUSEDSIGNAL */

    reg  signed [ 9:0] pa_r;
    reg  signed [ 9:0] pb_r;
    reg  signed [17:0] prod_r;

    always @(posedge clk) begin
        pa_r   <= {{2{a_i[7]}}, a_i} + {in1_off[8], in1_off};
        pb_r   <= {{2{b_i[7]}}, b_i} + {in2_off[8], in2_off};
        prod_r <= pa_r * pb_r;
    end

    wire signed [31:0] y;

    ln_mbqm #(
        .W   (18),
        .LSH (0)
    ) u_mbqm (
        .clk      (clk),
        .x_i      (prod_r),
        .mult_i   (out_mult),
        .rshift_i (out_rshift),
        .mask_i   (out_mask),
        .y_o      (y)
    );

    // int32 的加法（溢位時 wrap，和 TFLM 一樣），再 clamp 到 int8
    wire signed [31:0] yo = y + {{24{out_off[7]}}, out_off};

    always @(posedge clk) begin
        if (yo < -32'sd128)
            q_o <= -8'sd128;
        else if (yo > 32'sd127)
            q_o <= 8'sd127;
        else
            q_o <= yo[7:0];
    end

endmodule
