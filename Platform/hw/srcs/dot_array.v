`timescale 1ns / 1ps

// v2 的計算核心：一個 entry 帶同一列的 P 個連續 k，P 個 lanes 各算 (a + a_off)(b + b_off)，
// 經過 adder tree 加成一個值，再累加到這一列的 INT32 結果。
//
// Lane 順序照 row-major 的 byte 位址：lane l = entry[8l +: 8] = 第 e 個 entry 的 k = e·P + l。
// lanes_i 是這個 entry 有效的 lane 數（1..P），lane l ≥ lanes_i 的 a + a_off、b + b_off 都設成 0，乘積就是 0。
// 只有一列的最後一個 entry 會小於 P，用來遮掉 k ≥ K 的 bytes。
// 兩邊都清掉是因為 buffer 裡沒寫過的 slot 在 simulation 是 X，0 × X 還是 X。
//
// v3 Opt C：一個 DSP 同時算兩列（pack_i = 1）。
//   兩列 A 共用同一個 b，A port 放 a1·2^16 + a0（25 bits），乘積 = a1·bx·2^16 + a0·bx。
//   pack_i = 1 時 gemm_engine 保證 a_off = 0、b_off ≠ -128，所以 |a0·bx| ≤ 128·255 = 32640，放得進 16 bits。
//   pair_i = 0（M 是奇數的最後一列）時 a1 當 0，result2_o 不用。
// 每個 lane 的 DSP 算 q = ax·bx + 2^15，拆成兩個 field：
//   lo = q[15:0] - 2^15（16-bit signed）、hi = q[32:16]，ax·bx = hi·2^16 + lo 對任何乘積都成立。
//   pack_i = 1：lo 就是 a0·bx，hi 就是 a1·bx，兩棵 adder tree 各加各的，就是兩列的結果。
//   pack_i = 0：ax = a + a_off（a1 = 0），結果 = Σlo + Σhi·2^16，和原本一樣。
//   兩棵 tree 一樣的形狀，register 也在一樣的層，root 會對齊。
//
// Pipeline（P = 32）：
//   S1：存下 entry、lanes、first/last、pair
//   S2：ax = a1·2^16 + (a + a_off)（25-bit signed）、bx = b + b_off（9-bit signed）
//   S3：25 × 9 乘法加 2^15，結果存在 DSP 內部的 register
//   S4、S5：兩棵 adder tree 每 2 層存一次（32 → 8 → 2）
//   S6：剩下的 1 層加上兩個 accumulator，last 時存下來
//   S7：pack_i = 0 時兩個 field 合起來，輸出
// result_valid_o 在 valid_i 之後第 7 個 cycle（P = 64、128 時第 8 個），每個 cycle 都可以送新的 entry。
//
// v3 Opt K：RUN_SP（sp_i = 1，只有 P = 128 有）改成每個 lane 各自累加，不用 adder tree：
//   a_entry_i 是權重轉置之後的一列（第 l 個 byte 是第 l 個輸出的權重），b_off_i 放這個 cycle 的 x（0–255），
//   所有 lanes 乘同一個 x；b 的 S1 register 清成 0，所以 b + b_off 就是 x，不用另外的 mux。
//   sp_first_i = 1：這個 cycle 開始重新累加。sp_snap_i = 1：同時把到上一個 cycle 為止的 128 個和存進 snapshot。
//   x = 0 的 cycle 不影響和，所以沒有 valid。|和| ≤ 2048·128·255 < 2^26，存 27 bits。
//   sp_snap_valid_o 之後 sp_idx_i 選一個和，3 個 cycle 後在 sp_res_o。
module dot_array #(
    parameter P = 32                        // lanes，2 的次方，4–128
) (
    input                       clk,
    input                       rst_n,

    input                       valid_i,
    input                       first_i,    // 一列的第一個 entry：accumulator 從 0 開始
    input                       last_i,     // 一列的最後一個 entry：這列的 C 算完
    input                       pair_i,     // pack_i = 1 時：a2_entry_i 是下一列（有兩列）
    input      [$clog2(P+1)-1:0] lanes_i,   // 有效的 lane 數，1..P
    input      [8*P-1:0]        a_entry_i,
    input      [8*P-1:0]        a2_entry_i, // pack_i = 1 時的第二列
    input      [8*P-1:0]        b_entry_i,
    input      signed [8:0]     a_off_i,    // [-128, 128]，RUN 期間不變
    input      signed [8:0]     b_off_i,
    input                       pack_i,     // RUN 期間不變

    input                       sp_i,       // v3 Opt K，RUN 期間不變
    input                       sp_first_i,
    input                       sp_snap_i,
    output                      sp_snap_valid_o,
    input      [ 6:0]           sp_idx_i,
    output     signed [31:0]    sp_res_o,

    output reg signed [31:0]    result_o,
    output reg signed [31:0]    result2_o,  // pack_i = 1 時第二列的結果
    output reg                  result_pair_o,
    output reg                  result_valid_o
);

    localparam LANE_W  = $clog2(P + 1);
    localparam LOG_P   = $clog2(P);
    localparam TREE_LO = 16 + LOG_P;        // P 個 16-bit lo 相加最多多 log2(P) bits
    localparam TREE_HI = 17 + LOG_P;        // P 個 17-bit hi
    localparam TREE_R  = LOG_P / 2;         // adder tree 裡 register 的層數
    localparam GRP_SZ  = (P >= 16) ? 16 : P;
    localparam N_GRP   = P / GRP_SZ;        // v3 Opt J：每 16 lanes 複製一組 S1 控制/offset register 降 fanout

    genvar g;
    genvar l;
    genvar n;

    // ---------------- S1 ----------------
    reg [8*P-1:0] a_s1;
    reg [8*P-1:0] a2_s1;
    reg [8*P-1:0] b_s1;

    always @(posedge clk) begin
        a_s1  <= a_entry_i;
        a2_s1 <= a2_entry_i;
        b_s1  <= sp_i ? {(8*P){1'b0}} : b_entry_i;
    end

    wire signed [8:0] a_off_s1 [0:N_GRP-1];
    wire signed [8:0] b_off_s1 [0:N_GRP-1];
    wire [LANE_W-1:0] lanes_s1 [0:N_GRP-1];
    wire              hi_s1    [0:N_GRP-1];
    wire              acc_s1   [0:N_GRP-1];
    wire              snap_s2  [0:N_GRP-1];

    generate
        for (g = 0; g < N_GRP; g = g + 1) begin : g_grp
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg signed [8:0] a_off_g_r;
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg signed [8:0] b_off_g_r;
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg [LANE_W-1:0] lanes_g_r;
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg              hi_g_r;
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg              acc_g_r;
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg              snap1_g_r;
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg              snap2_g_r;

            always @(posedge clk) begin
                a_off_g_r <= a_off_i;
                b_off_g_r <= b_off_i;
                lanes_g_r <= lanes_i;
                hi_g_r    <= pack_i && pair_i;
                acc_g_r   <= sp_i && !sp_first_i;
                snap1_g_r <= sp_i && sp_snap_i;
                snap2_g_r <= snap1_g_r;
            end

            assign a_off_s1[g] = a_off_g_r;
            assign b_off_s1[g] = b_off_g_r;
            assign lanes_s1[g] = lanes_g_r;
            assign hi_s1[g]    = hi_g_r;
            assign acc_s1[g]   = acc_g_r;
            assign snap_s2[g]  = snap2_g_r;
        end
    endgenerate

    // ---------------- S2、S3：每個 lane 一組 ----------------
    // 資料 register 不接 reset，Vivado 才能把 S2 放進 DSP 的 A/B register、S3 放進 P register；
    // reset 後的內容不會被用到，accumulator 只在對應的 valid 時更新。
    wire signed [TREE_LO-1:0] node_lo [0:2*P-2];
    wire signed [TREE_HI-1:0] node_hi [0:2*P-2];

    /* verilator lint_off UNUSEDSIGNAL */
    wire [27*P-1:0] sp_q;               // snapshot，P = 128 才有用
    /* verilator lint_on UNUSEDSIGNAL */

    generate
        for (l = 0; l < P; l = l + 1) begin : g_lane
            localparam G = l / GRP_SZ;
            wire signed [7:0] a  = a_s1[8*l +: 8];
            wire signed [7:0] a1 = hi_s1[G] ? a2_s1[8*l +: 8] : 8'sd0;
            wire signed [7:0] b  = b_s1[8*l +: 8];

            wire signed [8:0] ax0 = a + a_off_s1[G];

            wire signed [24:0] ax = {a1[7], a1, 16'h0000} + {{16{ax0[8]}}, ax0};
            wire signed [8:0]  bx = b + b_off_s1[G];
            // |ax·bx + 2^15| < 2^32，bit 33 和 bit 32 一樣，只用到 [32:0]
            /* verilator lint_off UNUSEDSIGNAL */
            wire signed [33:0] q_s3;
            /* verilator lint_on UNUSEDSIGNAL */

            // S2（DSP 的 A、B register）、S3（P register）
            dsp_lane u_dsp_lane (
                .clk   (clk),
                .clr_i (l >= lanes_s1[G]),
                .acc_i (acc_s1[G]),
                .a_i   (ax),
                .b_i   (bx),
                .q_o   (q_s3)
            );

            if (P == 128) begin : g_snap        // v3 Opt K，l / 16 是讀的時候的組
                reg [26:0] snap_r;

                always @(posedge clk) begin
                    if (snap_s2[l / 16])
                        snap_r <= q_s3[26:0];
                end

                assign sp_q[27*l +: 27] = snap_r;
            end else begin : g_no_snap
                assign sp_q[27*l +: 27] = 27'd0;
            end

            // leaf：heap 的 index P-1 .. 2P-2。lo = q[15:0] - 2^15，就是把 bit 15 反過來當 sign。
            wire signed [15:0] lo = {~q_s3[15], q_s3[14:0]};
            wire signed [16:0] hi = q_s3[32:16];

            assign node_lo[P - 1 + l] = {{(TREE_LO - 16){lo[15]}}, lo};
            assign node_hi[P - 1 + l] = {{(TREE_HI - 17){hi[16]}}, hi};
        end
    endgenerate

    // ---------------- 兩棵 adder tree ----------------
    // node n 的兩個 child 是 2n+1、2n+2，depth = floor(log2(n+1))，離 leaf 的層數 = LOG_P - depth。
    // 離 leaf 偶數層的 node 存 register（P = 32：第 2、4 層），其他是組合邏輯。
    generate
        for (n = 0; n < P - 1; n = n + 1) begin : g_node
            localparam LEVEL = LOG_P - ($clog2(n + 2) - 1);
            wire signed [TREE_LO-1:0] sum_lo = node_lo[2*n + 1] + node_lo[2*n + 2];
            wire signed [TREE_HI-1:0] sum_hi = node_hi[2*n + 1] + node_hi[2*n + 2];

            if (LEVEL % 2 == 0) begin : g_reg
                reg signed [TREE_LO-1:0] sum_lo_r;
                reg signed [TREE_HI-1:0] sum_hi_r;
                always @(posedge clk) begin
                    sum_lo_r <= sum_lo;
                    sum_hi_r <= sum_hi;
                end
                assign node_lo[n] = sum_lo_r;
                assign node_hi[n] = sum_hi_r;
            end else begin : g_comb
                assign node_lo[n] = sum_lo;
                assign node_hi[n] = sum_hi;
            end
        end
    endgenerate

    // ---------------- v3 Opt K：snapshot ----------------
    // boundary 到 S2 的 cycle，DSP 的 P 是前一個 token 的和，同一個 edge P 重新開始、snapshot 存下來。
    // 讀：第一級把 sp_idx_i 複製 8 份，第二級 8 組各自 16 選 1，第三級 8 選 1 再減掉 2^15。
    generate
        if (P == 128) begin : g_sp
            reg        snap_v_r;
            reg [2:0]  grp1_r;
            reg [2:0]  grp2_r;
            reg signed [31:0] res_r;
            wire [26:0] mid [0:7];

            for (g = 0; g < 8; g = g + 1) begin : g_mid
                (* equivalent_register_removal = "no" *) (* keep = "true" *) reg [3:0] idx_r;
                reg [26:0]      mid_r;

                always @(posedge clk) begin
                    idx_r <= sp_idx_i[3:0];
                    mid_r <= sp_q[27*(16*g + idx_r) +: 27];
                end

                assign mid[g] = mid_r;
            end

            always @(posedge clk) begin
                snap_v_r <= snap_s2[0];
                grp1_r   <= sp_idx_i[6:4];
                grp2_r   <= grp1_r;
                res_r    <= {{5{mid[grp2_r][26]}}, mid[grp2_r]} - 32'sd32768;
            end

            assign sp_snap_valid_o = snap_v_r;
            assign sp_res_o        = res_r;
        end else begin : g_no_sp
            /* verilator lint_off UNUSEDSIGNAL */
            wire unused_sp = &{1'b0, sp_idx_i, sp_q};
            /* verilator lint_on UNUSEDSIGNAL */
            assign sp_snap_valid_o = 1'b0;
            assign sp_res_o        = 32'sd0;
        end
    endgenerate

    // ---------------- control 跟著 data 走 ----------------
    // S1、S2、S3 加上 adder tree 的 TREE_R 層，root 和 ctl_*[CTL_D-1] 對齊。
    localparam CTL_D = 3 + TREE_R;

    reg [CTL_D-1:0] valid_sr;
    reg [CTL_D-1:0] first_sr;
    reg [CTL_D-1:0] last_sr;
    reg [CTL_D-1:0] pair_sr;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_sr <= {CTL_D{1'b0}};
            first_sr <= {CTL_D{1'b0}};
            last_sr  <= {CTL_D{1'b0}};
            pair_sr  <= {CTL_D{1'b0}};
        end else begin
            valid_sr <= {valid_sr[CTL_D-2:0], valid_i};
            first_sr <= {first_sr[CTL_D-2:0], first_i};
            last_sr  <= {last_sr[CTL_D-2:0],  last_i};
            pair_sr  <= {pair_sr[CTL_D-2:0],  pack_i && pair_i};
        end
    end

    wire valid_t = valid_sr[CTL_D-1];
    wire first_t = first_sr[CTL_D-1];
    wire last_t  = last_sr[CTL_D-1];
    wire pair_t  = pair_sr[CTL_D-1];

    // ---------------- accumulator ----------------
    // |C| 最大 2048 × 256 × 256 = 2^27，INT32 不會 overflow。
    // 兩個 field 分開也不會：每個 entry 的 Σlo 最多 P·2^15 = 2^22（K ≤ 2048 時累加最多 2^26），
    // pack_i = 0 時每個 lane 的 hi 只有 -1、0、1。
    reg  signed [31:0] acc_lo_r;
    reg  signed [31:0] acc_hi_r;
    wire signed [31:0] acc_lo_next = (first_t ? 32'sd0 : acc_lo_r) +
                                     {{(32 - TREE_LO){node_lo[0][TREE_LO-1]}}, node_lo[0]};
    wire signed [31:0] acc_hi_next = (first_t ? 32'sd0 : acc_hi_r) +
                                     {{(32 - TREE_HI){node_hi[0][TREE_HI-1]}}, node_hi[0]};

    // S6 存下最後一個 entry 累加完的兩個 field，S7 再合起來，兩個加法不放在同一個 cycle。
    reg  signed [31:0] fin_lo_r;
    reg  signed [31:0] fin_hi_r;
    reg                fin_v_r;
    reg                fin_pair_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_lo_r       <= 32'sd0;
            acc_hi_r       <= 32'sd0;
            fin_lo_r       <= 32'sd0;
            fin_hi_r       <= 32'sd0;
            fin_v_r        <= 1'b0;
            fin_pair_r     <= 1'b0;
            result_o       <= 32'sd0;
            result2_o      <= 32'sd0;
            result_pair_o  <= 1'b0;
            result_valid_o <= 1'b0;
        end else begin
            fin_v_r <= 1'b0;

            if (valid_t) begin
                acc_lo_r <= acc_lo_next;
                acc_hi_r <= acc_hi_next;

                // 最後一個 entry 要存 acc_*_next，不能用更新前的 acc_*_r。
                if (last_t) begin
                    fin_lo_r   <= acc_lo_next;
                    fin_hi_r   <= acc_hi_next;
                    fin_v_r    <= 1'b1;
                    fin_pair_r <= pair_t;
                end
            end

            result_valid_o <= fin_v_r;
            if (fin_v_r) begin
                result_o      <= pack_i ? fin_lo_r : (fin_lo_r + {fin_hi_r[15:0], 16'h0000});
                result2_o     <= fin_hi_r;
                result_pair_o <= fin_pair_r;
            end
        end
    end

endmodule
