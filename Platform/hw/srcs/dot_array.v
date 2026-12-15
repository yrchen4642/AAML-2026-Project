`timescale 1ns / 1ps

// v2 的計算核心：一個 entry 帶同一列的 P 個連續 k，P 個 lanes 各算 (a + a_off)(b + b_off)，
// 經過 adder tree 加成一個值，再累加到這一列的 INT32 結果。
//
// Lane 順序照 row-major 的 byte 位址：lane l = entry[8l +: 8] = 第 e 個 entry 的 k = e·P + l。
// lanes_i 是這個 entry 有效的 lane 數（1..P），lane l ≥ lanes_i 的 a + a_off、b + b_off 都設成 0，乘積就是 0。
// 只有一列的最後一個 entry 會小於 P，用來遮掉 k ≥ K 的 bytes。
// 兩邊都清掉是因為 buffer 裡沒寫過的 slot 在 simulation 是 X，0 × X 還是 X。
//
// Pipeline（P = 32）：
//   S1：存下 entry、lanes、first/last
//   S2：a + a_off、b + b_off，9-bit signed
//   S3：9 × 9 乘法，結果存在 DSP 內部的 register
//   S4、S5：adder tree 每 2 層存一次（32 → 8 → 2）
//   S6：剩下的 1 層加上 accumulator，last 時輸出
// result_valid_o 在 valid_i 之後第 6 個 cycle（P = 64、128 時第 7 個），每個 cycle 都可以送新的 entry。
module dot_array #(
    parameter P = 32                        // lanes，2 的次方，4–128
) (
    input                       clk,
    input                       rst_n,

    input                       valid_i,
    input                       first_i,    // 一列的第一個 entry：accumulator 從 0 開始
    input                       last_i,     // 一列的最後一個 entry：這列的 C 算完
    input      [$clog2(P+1)-1:0] lanes_i,   // 有效的 lane 數，1..P
    input      [8*P-1:0]        a_entry_i,
    input      [8*P-1:0]        b_entry_i,
    input      signed [8:0]     a_off_i,    // [-128, 128]，RUN 期間不變
    input      signed [8:0]     b_off_i,

    output reg signed [31:0]    result_o,
    output reg                  result_valid_o
);

    localparam LANE_W = $clog2(P + 1);
    localparam LOG_P  = $clog2(P);
    localparam TREE_W = 18 + LOG_P;         // P 個 18-bit 乘積相加最多多 log2(P) bits
    localparam TREE_R = LOG_P / 2;          // adder tree 裡 register 的層數

    genvar l;
    genvar n;

    // ---------------- S1 ----------------
    reg [8*P-1:0]    a_s1;
    reg [8*P-1:0]    b_s1;
    reg [LANE_W-1:0] lanes_s1;

    always @(posedge clk) begin
        a_s1     <= a_entry_i;
        b_s1     <= b_entry_i;
        lanes_s1 <= lanes_i;
    end

    // ---------------- S2、S3：每個 lane 一組 ----------------
    // 資料 register 不接 reset，Vivado 才能把 S2 放進 DSP 的 A/B register、S3 放進 M/P register；
    // reset 後的內容不會被用到，accumulator 只在對應的 valid 時更新。
    wire signed [TREE_W-1:0] node [0:2*P-2];

    generate
        for (l = 0; l < P; l = l + 1) begin : g_lane
            wire signed [7:0] a = a_s1[8*l +: 8];
            wire signed [7:0] b = b_s1[8*l +: 8];

            reg signed [8:0] ax_s2;
            reg signed [8:0] bx_s2;
            (* use_dsp = "yes" *) reg signed [17:0] prod_s3;

            always @(posedge clk) begin
                ax_s2   <= (l < lanes_s1) ? (a + a_off_i) : 9'sd0;
                bx_s2   <= (l < lanes_s1) ? (b + b_off_i) : 9'sd0;
                prod_s3 <= ax_s2 * bx_s2;
            end

            // leaf：heap 的 index P-1 .. 2P-2
            assign node[P - 1 + l] = {{(TREE_W - 18){prod_s3[17]}}, prod_s3};
        end
    endgenerate

    // ---------------- adder tree ----------------
    // node n 的兩個 child 是 2n+1、2n+2，depth = floor(log2(n+1))，離 leaf 的層數 = LOG_P - depth。
    // 離 leaf 偶數層的 node 存 register（P = 32：第 2、4 層），其他是組合邏輯。
    generate
        for (n = 0; n < P - 1; n = n + 1) begin : g_node
            localparam LEVEL = LOG_P - ($clog2(n + 2) - 1);
            wire signed [TREE_W-1:0] sum = node[2*n + 1] + node[2*n + 2];

            if (LEVEL % 2 == 0) begin : g_reg
                reg signed [TREE_W-1:0] sum_r;
                always @(posedge clk)
                    sum_r <= sum;
                assign node[n] = sum_r;
            end else begin : g_comb
                assign node[n] = sum;
            end
        end
    endgenerate

    // ---------------- control 跟著 data 走 ----------------
    // S1、S2、S3 加上 adder tree 的 TREE_R 層，root 和 ctl_*[CTL_D-1] 對齊。
    localparam CTL_D = 3 + TREE_R;

    reg [CTL_D-1:0] valid_sr;
    reg [CTL_D-1:0] first_sr;
    reg [CTL_D-1:0] last_sr;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_sr <= {CTL_D{1'b0}};
            first_sr <= {CTL_D{1'b0}};
            last_sr  <= {CTL_D{1'b0}};
        end else begin
            valid_sr <= {valid_sr[CTL_D-2:0], valid_i};
            first_sr <= {first_sr[CTL_D-2:0], first_i};
            last_sr  <= {last_sr[CTL_D-2:0],  last_i};
        end
    end

    wire valid_t = valid_sr[CTL_D-1];
    wire first_t = first_sr[CTL_D-1];
    wire last_t  = last_sr[CTL_D-1];

    // ---------------- accumulator ----------------
    // |C| 最大 2048 × 256 × 256 = 2^27，INT32 不會 overflow。
    reg  signed [31:0] acc_r;
    wire signed [31:0] acc_next = (first_t ? 32'sd0 : acc_r) + {{(32 - TREE_W){node[0][TREE_W-1]}}, node[0]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_r          <= 32'sd0;
            result_o       <= 32'sd0;
            result_valid_o <= 1'b0;
        end else begin
            result_valid_o <= 1'b0;

            if (valid_t) begin
                acc_r <= acc_next;

                // 最後一個 entry 要輸出 acc_next，不能用更新前的 acc_r。
                if (last_t) begin
                    result_o       <= acc_next;
                    result_valid_o <= 1'b1;
                end
            end
        end
    end

endmodule
