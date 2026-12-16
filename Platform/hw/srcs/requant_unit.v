`timescale 1ns / 1ps

// Opt 3：把 dot_array 的 INT32 結果換成 int8，和 TFLM（沒開 TFLITE_SINGLE_ROUNDING）bit-exact：
//   x = acc + bias                                         int32，溢位時 wrap
//   p = floor((x · mult + 2^30) / 2^31)                    SaturatingRoundingDoublingHighMul（mult ≥ 0 時不會飽和）
//   q = (p >>> e) + ((p & mask) > (mask >> 1) + (p < 0))   RoundingDivideByPOT，e = -shift，mask = 2^e - 1
//   y = clamp(q + out_off, act_min, act_max)
// mult、e、mask、out_off、act_min、act_max 在一次 RUN 裡不變，由 gemm_engine 在收到 command 時存好。
//
// Pipeline：一個 cycle 收一個，valid_i 之後第 6 個 cycle valid_o = 1，q_o 是組合邏輯的 clamp，
// 由 gemm_engine 在同一個 edge 寫進 C buffer。
//   R1：x = acc + bias
//   R2、R3：32 × 32 乘法，乘積存兩次，Vivado 可以放進 DSP 的 M/P register
//   R4：加 2^30，取 bits [62:31]
//   R5：右移 e 位，算 rounding 的那一個 bit
//   R6：加 rounding bit 和 out_off
module requant_unit (
    input                    clk,
    input                    rst_n,

    input                    valid_i,
    input      signed [31:0] acc_i,
    input      signed [31:0] bias_i,       // 沒有 bias 時給 0

    input             [30:0] mult_i,       // 0 ~ 2^31 - 1
    input             [ 4:0] rshift_i,     // e = -shift，0 ~ 31
    input             [30:0] mask_i,       // 2^e - 1
    input      signed [ 7:0] out_off_i,
    input      signed [ 7:0] act_min_i,    // act_min ≤ act_max
    input      signed [ 7:0] act_max_i,

    output                   valid_o,
    output reg        [ 7:0] q_o
);

    // ---------------- data path：不接 reset，Vivado 才能把乘法前後的 register 放進 DSP ----------------
    reg  signed [31:0] x_r;
    reg  signed [63:0] prod1_r;
    reg  signed [63:0] prod2_r;
    reg  signed [31:0] p_r;
    reg  signed [31:0] sh_r;
    reg                rnd_r;
    reg  signed [31:0] y_r;

    // |x · mult| < 2^62，加 2^30 之後 bits [62:31] 就是 floor(/2^31)，結果一定在 int32 範圍內
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [63:0] prod_rnd = prod2_r + 64'sd1073741824;
    /* verilator lint_on UNUSEDSIGNAL */

    // RoundingDivideByPOT：remainder = p & mask，threshold = mask/2，p < 0 時再加 1
    wire        [30:0] rem = p_r[30:0] & mask_i;
    wire        [30:0] th  = {1'b0, mask_i[30:1]} + {30'd0, p_r[31]};

    always @(posedge clk) begin
        x_r     <= acc_i + bias_i;
        prod1_r <= x_r * $signed({1'b0, mult_i});
        prod2_r <= prod1_r;
        p_r     <= prod_rnd[62:31];
        sh_r    <= p_r >>> rshift_i;
        rnd_r   <= (rem > th);
        y_r     <= sh_r + {31'd0, rnd_r} + {{24{out_off_i[7]}}, out_off_i};
    end

    // clamp：act_min ≤ act_max，所以先比哪一邊都一樣
    wire signed [31:0] lo = {{24{act_min_i[7]}}, act_min_i};
    wire signed [31:0] hi = {{24{act_max_i[7]}}, act_max_i};

    always @(*) begin
        if (y_r < lo)
            q_o = act_min_i;
        else if (y_r > hi)
            q_o = act_max_i;
        else
            q_o = y_r[7:0];
    end

    // ---------------- valid ----------------
    reg [5:0] v_sr;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            v_sr <= 6'd0;
        else
            v_sr <= {v_sr[4:0], valid_i};
    end

    assign valid_o = v_sr[5];

endmodule
