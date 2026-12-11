`timescale 1ns / 1ps

// requant_unit 單獨測：每組參數送一串 acc、bias（valid 隨機有空檔，也有連續每個 cycle 都送），
// 輸出對照 tb 照 gemmlowp 寫的 reference（64-bit 算、除法向 0 截斷），同時檢查：
//   - valid_i 之後剛好第 RQ_LAT 個 cycle valid_o = 1，順序不變、不多不少
//   - shift 0 ~ -31 每一個、mult = 0 / 2^30 / 2^31 - 1、acc + bias wrap、INT32 的極端值、
//     RoundingDivideByPOT 剛好一半（正負兩邊）的情況、out_off 和 act 的極端值
module requant_unit_tb;

    localparam RQ_LAT = 6;

    reg         clk;
    reg         rst_n;
    reg         valid_i;
    reg  [31:0] acc_i;
    reg  [31:0] bias_i;
    reg  [30:0] mult_i;
    reg  [ 4:0] rshift_i;
    reg  [30:0] mask_i;
    reg  [ 7:0] out_off_i;
    reg  [ 7:0] act_min_i;
    reg  [ 7:0] act_max_i;
    wire        valid_o;
    wire [ 7:0] q_o;

    requant_unit dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_i   (valid_i),
        .acc_i     (acc_i),
        .bias_i    (bias_i),
        .mult_i    (mult_i),
        .rshift_i  (rshift_i),
        .mask_i    (mask_i),
        .out_off_i (out_off_i),
        .act_min_i (act_min_i),
        .act_max_i (act_max_i),
        .valid_o   (valid_o),
        .q_o       (q_o)
    );

    always #5 clk = ~clk;

    integer seed;
    integer failures;
    integer checked;
    integer ties;

    function [7:0] ref_q8;
        input [31:0] acc;
        input [31:0] bias;
        input [30:0] mult;
        input integer e;
        input [7:0] ofs;
        input [7:0] lo;
        input [7:0] hi;
        reg [31:0] x;
        reg signed [63:0] ab;
        reg signed [63:0] nudge;
        reg signed [63:0] h;
        reg signed [63:0] mask;
        reg signed [63:0] q;
        reg signed [63:0] y;
        reg [31:0] y32;
        begin
            x     = acc + bias;
            ab    = $signed(x);
            ab    = ab * $signed({33'd0, mult});
            nudge = (ab >= 0) ? 64'sd1073741824 : 64'sd1 - 64'sd1073741824;
            h     = (ab + nudge) / 64'sd2147483648;
            mask  = (64'sd1 <<< e) - 64'sd1;
            if (e > 0 && (h & mask) == (64'sd1 <<< (e - 1)))
                ties = ties + 1;
            q     = (h >>> e) + (((h & mask) > ((mask >>> 1) + ((h < 0) ? 64'sd1 : 64'sd0))) ? 64'sd1 : 64'sd0);
            y     = q + $signed(ofs);
            y32   = y[31:0];
            if ($signed(y32) < $signed(lo))
                ref_q8 = lo;
            else if ($signed(y32) > $signed(hi))
                ref_q8 = hi;
            else
                ref_q8 = y32[7:0];
        end
    endfunction

    // 送出去的 reference 排隊，valid_i 時記下送出的 cycle
    reg  [ 7:0] exp_q   [0:1023];
    integer     exp_t   [0:1023];
    integer     wr_p;
    integer     rd_p;
    integer     cyc;

    always @(posedge clk) begin
        if (rst_n) begin
            if (valid_o) begin
                if (rd_p == wr_p) begin
                    $display("FAIL t=%0t: valid_o without an input", $time);
                    failures = failures + 1;
                end else begin
                    if (cyc - exp_t[rd_p % 1024] != RQ_LAT) begin
                        $display("FAIL t=%0t: latency %0d", $time, cyc - exp_t[rd_p % 1024]);
                        failures = failures + 1;
                    end
                    if (q_o !== exp_q[rd_p % 1024]) begin
                        if (failures < 10)
                            $display("FAIL: e=%0d mult=%h ofs=%0d act=[%0d,%0d] item %0d: got %0d expected %0d",
                                     rshift_i, mult_i, $signed(out_off_i), $signed(act_min_i), $signed(act_max_i),
                                     rd_p, $signed(q_o), $signed(exp_q[rd_p % 1024]));
                        failures = failures + 1;
                    end
                    rd_p    = rd_p + 1;
                    checked = checked + 1;
                end
            end
            if (valid_i) begin
                exp_q[wr_p % 1024] = ref_q8(acc_i, bias_i, mult_i, rshift_i, out_off_i, act_min_i, act_max_i);
                exp_t[wr_p % 1024] = cyc;
                wr_p = wr_p + 1;
            end
            cyc = cyc + 1;
        end
    end

    // acc 的分布：多半是讓結果分散在 int8 的大小，也有 INT32 的極端值
    task pick_acc;
        input integer e;
        output [31:0] a;
        output [31:0] b;
        reg [31:0] r;
        begin
            r = $random(seed);
            case ($unsigned($random(seed)) % 10)
                0: a = 32'h8000_0000;
                1: a = 32'h7FFF_FFFF;
                2: a = r;
                3: a = $signed(r) >>> ($unsigned($random(seed)) % 32);
                default: a = $signed(r) >>> ((31 - e > 8) ? 31 - (e + 8) : 0);
            endcase
            case ($unsigned($random(seed)) % 6)
                0: b = 32'd0;
                1: b = $random(seed);
                2: b = (a[31] ? 32'h8000_0000 : 32'h7FFF_FFFF);
                default: b = $signed($random(seed)) >>> (12 + $unsigned($random(seed)) % 20);
            endcase
        end
    endtask

    // 一組參數送 n 個值；mode 0：每個 cycle 都送，1：隨機空檔
    task run_set;
        input [30:0] mult;
        input integer e;
        input [7:0] ofs;
        input [7:0] lo;
        input [7:0] hi;
        input integer n;
        input integer mode;
        integer i;
        reg [31:0] a;
        reg [31:0] b;
        begin
            @(negedge clk);
            mult_i    = mult;
            rshift_i  = e;
            mask_i    = ~(31'h7FFF_FFFF << e);
            out_off_i = ofs;
            act_min_i = lo;
            act_max_i = hi;
            i = 0;
            while (i < n) begin
                if (mode == 0 || ($random(seed) & 3) != 0) begin
                    pick_acc(e, a, b);
                    valid_i = 1'b1;
                    acc_i   = a;
                    bias_i  = b;
                    i = i + 1;
                end else begin
                    valid_i = 1'b0;
                    acc_i   = $random(seed);
                    bias_i  = $random(seed);
                end
                @(negedge clk);
            end
            valid_i = 1'b0;
            acc_i   = $random(seed);
            bias_i  = $random(seed);
            // 參數在一次 RUN 裡不變：等 pipeline 清空才換
            repeat (RQ_LAT + 2) @(negedge clk);
        end
    endtask

    integer e;
    integer k;
    reg [31:0] r;
    reg [ 7:0] lo;
    reg [ 7:0] hi;

    initial begin
        clk       = 1'b0;
        rst_n     = 1'b0;
        valid_i   = 1'b0;
        acc_i     = 32'd0;
        bias_i    = 32'd0;
        mult_i    = 31'd0;
        rshift_i  = 5'd0;
        mask_i    = 31'd0;
        out_off_i = 8'd0;
        act_min_i = 8'h80;
        act_max_i = 8'h7F;
        seed      = 32'h2026_1211;
        failures  = 0;
        checked   = 0;
        ties      = 0;
        wr_p      = 0;
        rd_p      = 0;
        cyc       = 0;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;

        // 每一種 shift × multiplier 的極端值與亂數
        for (e = 0; e < 32; e = e + 1) begin
            run_set(31'd0,          e, $random(seed), 8'h80, 8'h7F, 200, 0);
            run_set(31'h4000_0000,  e, $random(seed), 8'h80, 8'h7F, 2000, e % 2);
            run_set(31'h7FFF_FFFF,  e, $random(seed), 8'h80, 8'h7F, 2000, 1 - e % 2);
            for (k = 0; k < 4; k = k + 1) begin
                r = $random(seed);
                run_set({1'b1, r[29:0]}, e, $random(seed), 8'h80, 8'h7F, 2000, k % 2);
            end
        end

        // clamp 範圍和 out_off 隨機（act_min ≤ act_max），也有 act_min = act_max
        for (k = 0; k < 200; k = k + 1) begin
            r  = $random(seed);
            lo = $random(seed);
            hi = $random(seed);
            if ($signed(hi) < $signed(lo)) begin
                r[7:0] = lo;
                lo     = hi;
                hi     = r[7:0];
            end
            if (k % 10 == 0)
                hi = lo;
            run_set({1'b1, r[29:0]}, 4 + $unsigned($random(seed)) % 12, $random(seed), lo, hi, 1000, k % 2);
        end

        repeat (20) @(negedge clk);
        if (rd_p != wr_p) begin
            $display("FAIL: %0d inputs, %0d outputs", wr_p, rd_p);
            failures = failures + 1;
        end

        if (failures == 0 && checked > 400000 && ties > 1000)
            $display("PASS (%0d outputs, %0d exact half-way cases)", checked, ties);
        else
            $display("FAIL: %0d errors, %0d outputs checked, %0d half-way cases", failures, checked, ties);
        $finish;
    end

endmodule
