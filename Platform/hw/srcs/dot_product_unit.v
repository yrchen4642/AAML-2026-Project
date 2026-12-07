`timescale 1ns / 1ps

// 4-lane signed INT8 SIMD MAC，兩級 pipeline：
//   stage 1：offset 加法 + multiplier，結果存在 DSP 內部的 register
//   stage 2：adder tree + INT32 accumulator
// result_valid_o 在 last group 進來之後第 2 個 cycle 出現（原本是第 1 個）。
// 輸入每個 cycle 都可以送新的一組，throughput 不變。
module dot_product_unit (
    input                       clk,
    input                       rst_n,

    input                       acc_clear_i,
    input                       group_valid_i,
    input                       last_group_i,
    input      [ 3:0]           lane_valid_i,
    input      [31:0]           lhs_data_i,
    input      [31:0]           rhs_data_i,
    input signed [8:0]          lhs_offset_i,
    input signed [8:0]          rhs_offset_i,

    output reg signed [31:0]    result_o,
    output reg                  result_valid_o
);

    // 每個 32-bit word 放四個 signed INT8，lane 0 在最低 8 bits。
    wire signed [7:0] lhs_lane0 = lhs_data_i[ 7: 0];
    wire signed [7:0] lhs_lane1 = lhs_data_i[15: 8];
    wire signed [7:0] lhs_lane2 = lhs_data_i[23:16];
    wire signed [7:0] lhs_lane3 = lhs_data_i[31:24];

    wire signed [7:0] rhs_lane0 = rhs_data_i[ 7: 0];
    wire signed [7:0] rhs_lane1 = rhs_data_i[15: 8];
    wire signed [7:0] rhs_lane2 = rhs_data_i[23:16];
    wire signed [7:0] rhs_lane3 = rhs_data_i[31:24];

    // offset 加完可能到 +/-255，所以先 extend 成 signed 9-bit。
    wire signed [8:0] lhs_adjusted0 = {lhs_lane0[7], lhs_lane0} + lhs_offset_i;
    wire signed [8:0] lhs_adjusted1 = {lhs_lane1[7], lhs_lane1} + lhs_offset_i;
    wire signed [8:0] lhs_adjusted2 = {lhs_lane2[7], lhs_lane2} + lhs_offset_i;
    wire signed [8:0] lhs_adjusted3 = {lhs_lane3[7], lhs_lane3} + lhs_offset_i;

    wire signed [8:0] rhs_adjusted0 = {rhs_lane0[7], rhs_lane0} + rhs_offset_i;
    wire signed [8:0] rhs_adjusted1 = {rhs_lane1[7], rhs_lane1} + rhs_offset_i;
    wire signed [8:0] rhs_adjusted2 = {rhs_lane2[7], rhs_lane2} + rhs_offset_i;
    wire signed [8:0] rhs_adjusted3 = {rhs_lane3[7], rhs_lane3} + rhs_offset_i;

    // Stage 1：multiplier 的結果直接存進 DSP48E1 內部的 register，
    // 把「BRAM → offset → multiplier」和「adder tree → accumulator」切成兩個 cycles。
    // Vivado 2024.1 的 post-route 結果是放在 PREG（不是 MREG），DSP 數量不變、沒有多用 fabric FFs。
    // tail mask 寫成 synchronous reset 的形式，無效 lane 的 product 存成 0。
    // 這組 register 不能接 async reset，否則 Vivado 沒辦法把它放進 DSP；
    // reset 後的內容不重要，因為 stage 2 只在 group_valid_s1 時使用。
    (* use_dsp = "yes" *) reg signed [17:0] product0;
    (* use_dsp = "yes" *) reg signed [17:0] product1;
    (* use_dsp = "yes" *) reg signed [17:0] product2;
    (* use_dsp = "yes" *) reg signed [17:0] product3;

    always @(posedge clk) begin
        product0 <= lane_valid_i[0] ? lhs_adjusted0 * rhs_adjusted0 : 18'sd0;
        product1 <= lane_valid_i[1] ? lhs_adjusted1 * rhs_adjusted1 : 18'sd0;
        product2 <= lane_valid_i[2] ? lhs_adjusted2 * rhs_adjusted2 : 18'sd0;
        product3 <= lane_valid_i[3] ? lhs_adjusted3 * rhs_adjusted3 : 18'sd0;
    end

    // control 跟著 products 一起晚一個 cycle，整個 unit 等於原本的行為往後平移一拍。
    reg group_valid_s1;
    reg last_group_s1;
    reg acc_clear_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            group_valid_s1 <= 1'b0;
            last_group_s1  <= 1'b0;
            acc_clear_s1   <= 1'b0;
        end else begin
            group_valid_s1 <= group_valid_i;
            last_group_s1  <= last_group_i;
            acc_clear_s1   <= acc_clear_i;
        end
    end

    // Stage 2：兩級 adder tree 合併四個 products，再 sign-extend 到 INT32 accumulator。
    wire signed [18:0] sum01 = {{1{product0[17]}}, product0}
                              + {{1{product1[17]}}, product1};
    wire signed [18:0] sum23 = {{1{product2[17]}}, product2}
                              + {{1{product3[17]}}, product3};
    wire signed [18:0] group_sum = sum01 + sum23;
    wire signed [31:0] group_sum_ext = {{13{group_sum[18]}}, group_sum};

    reg signed [31:0] accumulator_r;
    wire signed [31:0] accumulator_base = acc_clear_s1 ? 32'sd0 : accumulator_r;
    wire signed [31:0] accumulator_next = accumulator_base + group_sum_ext;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            accumulator_r <= 32'sd0;
            result_o       <= 32'sd0;
            result_valid_o <= 1'b0;
        end else begin
            result_valid_o <= 1'b0;

            if (group_valid_s1) begin
                accumulator_r <= accumulator_next;

                // last_group 要輸出 accumulator_next，避免少算最後一組。
                if (last_group_s1) begin
                    result_o       <= accumulator_next;
                    result_valid_o <= 1'b1;
                end
            end else if (acc_clear_s1) begin
                accumulator_r <= 32'sd0;
            end
        end
    end

endmodule
