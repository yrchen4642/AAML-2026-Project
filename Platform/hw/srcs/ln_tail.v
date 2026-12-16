`timescale 1ns / 1ps

// Opt 5：LayerNorm 的最後 5 個 op（BERT 的 #41–#45），一個元素 (r, c)：
//   m12 = MUL_A(rs[r], gamma[c])
//   m13 = MUL_B(x, m12)
//   m14 = MUL_C(mean[r], m12)
//   s15 = SUB(beta[c], m14)
//   out = ADD_E(m13, s15)
// 每個 op 都是 TFLM 的 int8 kernel，量化參數各自一組（p_*_i，切法見 ln_mul.v）。
//
// Pipeline：一個 cycle 收一個，輸入之後第 42 個 cycle q_o 有效。
//   0 → 8   MUL_A
//   8 → 16  MUL_B、MUL_C（x、mean 先延遲 8 個 cycle）
//   16 → 29 SUB（beta 延遲 16 個 cycle）
//   29 → 42 ADD_E（m13 延遲 13 個 cycle）
module ln_tail (
    input                   clk,

    input      signed [7:0] x_i,
    input      signed [7:0] gamma_i,
    input      signed [7:0] beta_i,
    input      signed [7:0] rs_i,
    input      signed [7:0] mean_i,

    input      [226:0]      p_a_i,
    input      [226:0]      p_b_i,
    input      [226:0]      p_c_i,
    input      [226:0]      p_d_i,
    input      [226:0]      p_e_i,

    output     signed [7:0] q_o
);

    // ---------------- 延遲線（Vivado 會用 SRL） ----------------
    reg  [7:0] x_dl    [0:7];
    reg  [7:0] mean_dl [0:7];
    reg  [7:0] beta_dl [0:15];
    reg  [7:0] m13_dl  [0:12];

    wire signed [7:0] m12;
    wire signed [7:0] m13;
    wire signed [7:0] m14;
    wire signed [7:0] s15;

    integer i;

    always @(posedge clk) begin
        x_dl[0]    <= x_i;
        mean_dl[0] <= mean_i;
        beta_dl[0] <= beta_i;
        m13_dl[0]  <= m13;
        for (i = 1; i < 8; i = i + 1) begin
            x_dl[i]    <= x_dl[i-1];
            mean_dl[i] <= mean_dl[i-1];
        end
        for (i = 1; i < 16; i = i + 1)
            beta_dl[i] <= beta_dl[i-1];
        for (i = 1; i < 13; i = i + 1)
            m13_dl[i] <= m13_dl[i-1];
    end

    // ---------------- 5 個 op ----------------
    ln_mul u_mul_a (
        .clk (clk),
        .a_i (rs_i),
        .b_i (gamma_i),
        .p_i (p_a_i),
        .q_o (m12)
    );

    ln_mul u_mul_b (
        .clk (clk),
        .a_i (x_dl[7]),
        .b_i (m12),
        .p_i (p_b_i),
        .q_o (m13)
    );

    ln_mul u_mul_c (
        .clk (clk),
        .a_i (mean_dl[7]),
        .b_i (m12),
        .p_i (p_c_i),
        .q_o (m14)
    );

    ln_addsub #(
        .SUB (1)
    ) u_sub_d (
        .clk (clk),
        .a_i (beta_dl[15]),
        .b_i (m14),
        .p_i (p_d_i),
        .q_o (s15)
    );

    ln_addsub #(
        .SUB (0)
    ) u_add_e (
        .clk (clk),
        .a_i (m13_dl[12]),
        .b_i (s15),
        .p_i (p_e_i),
        .q_o (q_o)
    );

endmodule
