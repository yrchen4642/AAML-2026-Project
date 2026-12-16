`timescale 1ns / 1ps

// Opt 5：int8 ADD / SUB，和 TFLM reference_integer_ops::AddFunc、reference_ops::Sub 的一個元素 bit-exact：
//   s1  = MBQM((a + in1_off) · 2^20, in1_mult, in1_shift)
//   s2  = MBQM((b + in2_off) · 2^20, in2_mult, in2_shift)
//   raw = s1 + s2（ADD）或 s1 - s2（SUB）
//   q   = clamp(MBQM(raw, out_mult, out_shift) + out_off, -128, 127)
// left_shift 固定 20（TFLM 的 int8 ADD、SUB 都是 20）。p_i 的切法見 ln_mul.v。
//
// Pipeline：一個 cycle 收一個，a_i、b_i 之後第 13 個 cycle q_o 有效。
//   R1：a + in1_off、b + in2_off
//   R2–R6：兩個 ln_mbqm（並排），|s1|、|s2| ≤ 2^28
//   R7：raw = s1 ± s2
//   R8–R12：ln_mbqm
//   R13：加 out_off、clamp
module ln_addsub #(
    parameter SUB = 0                           // 1：raw = s1 - s2
) (
    input                   clk,

    input      signed [7:0] a_i,
    input      signed [7:0] b_i,
    input      [226:0]      p_i,

    output reg signed [7:0] q_o
);

    wire signed [ 8:0] in1_off    = p_i[8:0];
    wire signed [ 8:0] in2_off    = p_i[17:9];
    wire signed [ 7:0] out_off    = p_i[25:18];
    wire        [30:0] in1_mult   = p_i[56:26];
    wire        [ 4:0] in1_rshift = p_i[61:57];
    wire        [30:0] in1_mask   = p_i[92:62];
    wire        [30:0] in2_mult   = p_i[123:93];
    wire        [ 4:0] in2_rshift = p_i[128:124];
    wire        [30:0] in2_mask   = p_i[159:129];
    wire        [30:0] out_mult   = p_i[190:160];
    wire        [ 4:0] out_rshift = p_i[195:191];
    wire        [30:0] out_mask   = p_i[226:196];

    reg  signed [ 9:0] pa_r;
    reg  signed [ 9:0] pb_r;

    always @(posedge clk) begin
        pa_r <= {{2{a_i[7]}}, a_i} + {in1_off[8], in1_off};
        pb_r <= {{2{b_i[7]}}, b_i} + {in2_off[8], in2_off};
    end

    wire signed [31:0] s1;
    wire signed [31:0] s2;

    ln_mbqm #(
        .W   (10),
        .LSH (20)
    ) u_mbqm_in1 (
        .clk      (clk),
        .x_i      (pa_r),
        .mult_i   (in1_mult),
        .rshift_i (in1_rshift),
        .mask_i   (in1_mask),
        .y_o      (s1)
    );

    ln_mbqm #(
        .W   (10),
        .LSH (20)
    ) u_mbqm_in2 (
        .clk      (clk),
        .x_i      (pb_r),
        .mult_i   (in2_mult),
        .rshift_i (in2_rshift),
        .mask_i   (in2_mask),
        .y_o      (s2)
    );

    // |s1|、|s2| ≤ 2^28，|raw| ≤ 2^29，留 31 bits
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [31:0] raw = (SUB != 0) ? s1 - s2 : s1 + s2;
    /* verilator lint_on UNUSEDSIGNAL */
    reg  signed [30:0] raw_r;

    always @(posedge clk) begin
        raw_r <= raw[30:0];
    end

    wire signed [31:0] y;

    ln_mbqm #(
        .W   (31),
        .LSH (0)
    ) u_mbqm_out (
        .clk      (clk),
        .x_i      (raw_r),
        .mult_i   (out_mult),
        .rshift_i (out_rshift),
        .mask_i   (out_mask),
        .y_o      (y)
    );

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
