`timescale 1ns / 1ps

// Opt 5（LayerNorm）用的 MultiplyByQuantizedMultiplier，TFLM 沒開 TFLITE_SINGLE_ROUNDING 的版本：
//   p = floor((x · 2^LSH · mult + 2^30) / 2^31)            SaturatingRoundingDoublingHighMul（mult ≥ 0 時不會飽和）
//   y = (p >>> e) + ((p & mask) > (mask >> 1) + (p < 0))   RoundingDivideByPOT，e = -shift，mask = 2^e - 1
// 和 requant_unit 的 R2–R5 一樣，但沒有 bias、offset 和 clamp，結果是 int32。
// LSH 是 TFLM 先乘上的 1 << left_shift（ADD、SUB 是 20，SQUARED_DIFFERENCE 是 7，其他 0）。
// 先乘再左移，乘法器只要 W × 32 bits；結果一樣，因為 TFLM 的 x · 2^LSH 本來就在 int32 範圍內。
// Pipeline：一個 cycle 收一個，x_i 之後第 5 個 cycle y_o 有效，沒有 valid（由 ln_engine 對齊）。
module ln_mbqm #(
    parameter W   = 32,                         // x 的 bits，W + 32 ≤ 64
    parameter LSH = 0
) (
    input                       clk,

    input      signed [W-1:0]   x_i,
    input             [30:0]    mult_i,         // 0 ~ 2^31 - 1
    input             [ 4:0]    rshift_i,       // e = -shift，0 ~ 31
    input             [30:0]    mask_i,         // 2^e - 1

    output reg signed [31:0]    y_o
);

    // 不接 reset，Vivado 才能把乘法前後的 register 放進 DSP
    reg  signed [W+31:0] prod1_r;
    reg  signed [W+31:0] prod2_r;
    reg  signed [31:0]   p_r;
    reg  signed [31:0]   sh_r;
    reg                  rnd_r;

    // |x · 2^LSH · mult| < 2^62，加 2^30 之後 bits [62:31] 就是 floor(/2^31)
    wire signed [63:0] prod_ext;                        // sign extension

    generate
        if (W < 32) begin : g_ext
            assign prod_ext = {{(32-W){prod2_r[W+31]}}, prod2_r};
        end else begin : g_noext
            assign prod_ext = prod2_r;
        end
    endgenerate
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [63:0] prod_rnd = (prod_ext <<< LSH) + 64'sd1073741824;
    /* verilator lint_on UNUSEDSIGNAL */

    // RoundingDivideByPOT：remainder = p & mask，threshold = mask/2，p < 0 時再加 1
    wire        [30:0] rem = p_r[30:0] & mask_i;
    wire        [30:0] th  = {1'b0, mask_i[30:1]} + {30'd0, p_r[31]};

    always @(posedge clk) begin
        prod1_r <= x_i * $signed({1'b0, mult_i});
        prod2_r <= prod1_r;
        p_r     <= prod_rnd[62:31];
        sh_r    <= p_r >>> rshift_i;
        rnd_r   <= (rem > th);
        y_o     <= sh_r + {31'd0, rnd_r};
    end

endmodule
