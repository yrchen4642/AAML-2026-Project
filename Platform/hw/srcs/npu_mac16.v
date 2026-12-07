`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// npu_mac16：16 lane 的 dot product，從兩個 buffer 串流讀資料
//
//   acc (+)= sum_{i<n} (a[i] + in_off) * b[i]
//
// A、B 都是存在 128-bit row 裡的 byte 串，從 row 0 的第 x_off（0..15）個 byte 開始。
// 依序讀 row 0..G（G = ceil(n/16)），
// 第 g 組 = bytes [x_off+16g .. x_off+16g+15]，從相鄰兩個 row 用 funnel shift 切出來：
// ({row g+1, row g} >> 8*x_off)。
// 最後一組不滿 16 個時，index >= n 的 lane 遮成 0。
//
// Pipeline（每拍處理一組）：
//   讀 row -> funnel shift + mask -> 16 個乘積 -> adder tree -> 累加
// 最後一組累加完 done 拉一拍，這時 acc 就是最終結果。
//////////////////////////////////////////////////////////////////////////////////
module npu_mac16 (
    input                     clk,
    input                     rst_n,

    input                     start,       // 一拍 pulse
    input      [10:0]         n,           // 元素個數（0..1024）
    input      [3:0]          a_off,       // A 在 row 0 的 byte offset
    input      [3:0]          b_off,       // B 在 row 0 的 byte offset
    input      signed [9:0]   in_off,      // input offset（-256..255）
    input                     acc_clear,   // 1 = 從 0 開始算，0 = 接著上次的 acc

    output reg [7:0]          rd_row,      // 要讀的 row（相對位置）
    input      [127:0]        a_row,       // row 資料，rd_row 之後一拍到
    input      [127:0]        b_row,

    output reg                done,
    output reg signed [31:0]  acc
);
    // ---- 控制 ----
    reg        busy;
    reg        issuing;      // 還在送 row 位址
    reg [7:0]  issue_left;   // 這個 row 之後還要送幾個
    reg        rv;           // 這拍 a_row / b_row 是有效的 row
    reg        rv_first;     // ……而且是 row 0
    reg [10:0] elem_left;    // 還沒分到組的元素數
    reg [3:0]  a_off_r, b_off_r;
    reg signed [9:0] off_r;

    // ---- datapath 暫存器 ----
    reg [127:0] a_hold, b_hold;   // 上一個 row
    reg         g_v;              // 切組 stage 有效
    reg [127:0] a_g, b_g;
    reg [15:0]  g_mask;
    reg         p_v;              // 乘法 stage 有效
    reg [16*19-1:0] prod_r;
    reg         s_v;              // 加總 stage 有效
    reg signed [22:0] sum_r;

    wire [6:0]   groups = n[10:4] + {6'd0, (n[3:0] != 4'd0)};   // ceil(n/16)
    wire [255:0] a_cat  = {a_row, a_hold};
    wire [255:0] b_cat  = {b_row, b_hold};
    wire [127:0] a_sh   = a_cat[{1'b0, a_off_r, 3'b000} +: 128];   // byte funnel shift
    wire [127:0] b_sh   = b_cat[{1'b0, b_off_r, 3'b000} +: 128];
    wire [15:0]  mask_w = (elem_left >= 11'd16) ? 16'hffff :
                          ((16'd1 << elem_left[3:0]) - 16'd1);

    // ---- 16 個 lane：(a + in_off) * b ----
    wire [16*19-1:0] prod_w;
    genvar l;
    generate
        for (l = 0; l < 16; l = l + 1) begin : g_lane
            wire signed [7:0]  a_s = a_g[8*l +: 8];
            wire signed [7:0]  b_s = g_mask[l] ? b_g[8*l +: 8] : 8'd0;
            wire signed [10:0] a_x = {{3{a_s[7]}}, a_s} + {off_r[9], off_r};
            wire signed [18:0] p   = a_x * b_s;
            assign prod_w[19*l +: 19] = p;
        end
    endgenerate

    // ---- adder tree ----
    reg signed [22:0] sum_w;
    integer k;
    always @(*) begin
        sum_w = 23'sd0;
        for (k = 0; k < 16; k = k + 1)
            sum_w = sum_w + {{4{prod_r[19*k+18]}}, prod_r[19*k +: 19]};
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy       <= 1'b0;
            issuing    <= 1'b0;
            issue_left <= 8'd0;
            rd_row     <= 8'd0;
            rv         <= 1'b0;
            rv_first   <= 1'b0;
            elem_left  <= 11'd0;
            a_off_r    <= 4'd0;
            b_off_r    <= 4'd0;
            off_r      <= 10'sd0;
            a_hold     <= 128'd0;
            b_hold     <= 128'd0;
            g_v        <= 1'b0;
            a_g        <= 128'd0;
            b_g        <= 128'd0;
            g_mask     <= 16'd0;
            p_v        <= 1'b0;
            prod_r     <= {16*19{1'b0}};
            s_v        <= 1'b0;
            sum_r      <= 23'sd0;
            done       <= 1'b0;
            acc        <= 32'sd0;
        end else begin
            done <= 1'b0;

            if (start && !busy) begin
                if (acc_clear) acc <= 32'sd0;
                a_off_r   <= a_off;
                b_off_r   <= b_off;
                off_r     <= in_off;
                elem_left <= n;
                rd_row    <= 8'd0;
                if (n == 11'd0) begin
                    done <= 1'b1;                       // n = 0，直接結束
                end else begin
                    busy       <= 1'b1;
                    issuing    <= 1'b1;
                    issue_left <= {1'b0, groups};       // row 0..G
                end
            end

            // stage 0：送出 row 位址 0..G
            if (issuing) begin
                if (issue_left == 8'd0) begin
                    issuing <= 1'b0;
                end else begin
                    rd_row     <= rd_row + 8'd1;
                    issue_left <= issue_left - 8'd1;
                end
            end
            rv       <= issuing;
            rv_first <= issuing && (rd_row == 8'd0);

            // stage 1：把相鄰兩個 row funnel shift 成一組
            g_v <= 1'b0;
            if (rv) begin
                a_hold <= a_row;
                b_hold <= b_row;
                if (!rv_first) begin
                    g_v       <= 1'b1;
                    a_g       <= a_sh;
                    b_g       <= b_sh;
                    g_mask    <= mask_w;
                    elem_left <= (elem_left >= 11'd16) ? elem_left - 11'd16 : 11'd0;
                end
            end

            // stage 2：乘法
            p_v <= g_v;
            if (g_v) prod_r <= prod_w;

            // stage 3：adder tree
            s_v <= p_v;
            if (p_v) sum_r <= sum_w;

            // stage 4：累加
            if (s_v) acc <= acc + {{9{sum_r[22]}}, sum_r};

            if (busy && !issuing && !rv && !g_v && !p_v && !s_v) begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
endmodule
