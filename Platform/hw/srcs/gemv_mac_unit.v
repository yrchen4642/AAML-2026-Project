`timescale 1ns / 1ps

// v1 GEMV 的 MAC：一個 A word 帶 4 列（4g..4g+3）同一個 k 的元素，和同一個 B[k] 相乘，
// 4 個 lanes 各自累加成 4 個 INT32，不做 adder tree。Offset 由 software 用 row sum 補，這裡是純 int8 乘加。
//
// Lane 順序照 NPU_README §4：lane l = A[4g+l][k] = a_word_i[31-8l -: 8]，lane 0 在 MSB。
//
// 兩級 pipeline（和 dot_product_unit 一樣的切法）：
//   stage 1：int8 × int8，結果存在 DSP 內部的 register
//   stage 2：INT32 accumulator
// result_valid_o 在 last_i 那一拍之後第 2 個 cycle 出現；每個 cycle 都可以送新的一拍。
module gemv_mac_unit (
    input                       clk,
    input                       rst_n,

    input                       valid_i,    // 這個 cycle 有一個 A word
    input                       first_i,    // k == 0：accumulator 從 0 開始
    input                       last_i,     // k == K-1：這一組 4 列算完
    input      [31:0]           a_word_i,
    input      [ 7:0]           b_i,        // B[k]

    output reg signed [31:0]    result0_o,  // C[4g+0]
    output reg signed [31:0]    result1_o,  // C[4g+1]
    output reg signed [31:0]    result2_o,  // C[4g+2]
    output reg signed [31:0]    result3_o,  // C[4g+3]
    output reg                  result_valid_o
);

    wire signed [7:0] a0 = a_word_i[31:24];
    wire signed [7:0] a1 = a_word_i[23:16];
    wire signed [7:0] a2 = a_word_i[15: 8];
    wire signed [7:0] a3 = a_word_i[ 7: 0];
    wire signed [7:0] b  = b_i;

    // Stage 1：products 不接 async reset，Vivado 才能把 register 放進 DSP；
    // reset 後的內容不重要，stage 2 只在 valid_s1 時使用。
    (* use_dsp = "yes" *) reg signed [15:0] product0;
    (* use_dsp = "yes" *) reg signed [15:0] product1;
    (* use_dsp = "yes" *) reg signed [15:0] product2;
    (* use_dsp = "yes" *) reg signed [15:0] product3;

    always @(posedge clk) begin
        product0 <= a0 * b;
        product1 <= a1 * b;
        product2 <= a2 * b;
        product3 <= a3 * b;
    end

    reg valid_s1;
    reg first_s1;
    reg last_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s1 <= 1'b0;
            first_s1 <= 1'b0;
            last_s1  <= 1'b0;
        end else begin
            valid_s1 <= valid_i;
            first_s1 <= first_i;
            last_s1  <= last_i;
        end
    end

    // Stage 2：|C| 最大 254 × 128 × 128 = 4,161,536，INT32 不會 overflow。
    reg signed [31:0] acc0_r;
    reg signed [31:0] acc1_r;
    reg signed [31:0] acc2_r;
    reg signed [31:0] acc3_r;

    wire signed [31:0] acc0_next = (first_s1 ? 32'sd0 : acc0_r) + {{16{product0[15]}}, product0};
    wire signed [31:0] acc1_next = (first_s1 ? 32'sd0 : acc1_r) + {{16{product1[15]}}, product1};
    wire signed [31:0] acc2_next = (first_s1 ? 32'sd0 : acc2_r) + {{16{product2[15]}}, product2};
    wire signed [31:0] acc3_next = (first_s1 ? 32'sd0 : acc3_r) + {{16{product3[15]}}, product3};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc0_r         <= 32'sd0;
            acc1_r         <= 32'sd0;
            acc2_r         <= 32'sd0;
            acc3_r         <= 32'sd0;
            result0_o      <= 32'sd0;
            result1_o      <= 32'sd0;
            result2_o      <= 32'sd0;
            result3_o      <= 32'sd0;
            result_valid_o <= 1'b0;
        end else begin
            result_valid_o <= 1'b0;

            if (valid_s1) begin
                acc0_r <= acc0_next;
                acc1_r <= acc1_next;
                acc2_r <= acc2_next;
                acc3_r <= acc3_next;

                // 最後一拍要輸出 acc_next，不能用更新前的 acc，否則會少算 k = K-1。
                if (last_s1) begin
                    result0_o      <= acc0_next;
                    result1_o      <= acc1_next;
                    result2_o      <= acc2_next;
                    result3_o      <= acc3_next;
                    result_valid_o <= 1'b1;
                end
            end
        end
    end

endmodule
