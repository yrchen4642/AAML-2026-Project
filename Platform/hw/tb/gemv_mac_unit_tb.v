`timescale 1ns / 1ps

// gemv_mac_unit：4 個 lanes 各自累加 A lane × B[k]，last 之後第 2 個 cycle 出結果。
// 隨機送很多組（K 1–20），一半背靠背（兩組同時在 pipeline 裡），一半隨機插 idle，idle 時餵亂數。
module gemv_mac_unit_tb;

    reg         clk;
    reg         rst_n;
    reg         valid_i;
    reg         first_i;
    reg         last_i;
    reg  [31:0] a_word_i;
    reg  [ 7:0] b_i;
    wire signed [31:0] result0_o;
    wire signed [31:0] result1_o;
    wire signed [31:0] result2_o;
    wire signed [31:0] result3_o;
    wire        result_valid_o;

    gemv_mac_unit dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .valid_i        (valid_i),
        .first_i        (first_i),
        .last_i         (last_i),
        .a_word_i       (a_word_i),
        .b_i            (b_i),
        .result0_o      (result0_o),
        .result1_o      (result1_o),
        .result2_o      (result2_o),
        .result3_o      (result3_o),
        .result_valid_o (result_valid_o)
    );

    always #5 clk = ~clk;

    integer seed;
    integer failures;
    integer exp_wr;
    integer exp_rd;
    reg signed [31:0] exp_q [0:4095];      // 每組 4 個，依 lane 0..3
    reg [1:0] last_hist;

    always @(posedge clk)
        last_hist <= {last_hist[0], valid_i && last_i};

    always @(negedge clk) begin
        if (rst_n) begin
            if (result_valid_o !== last_hist[1]) begin
                $display("FAIL t=%0t: result_valid_o=%b, expected %b (latency must be 2)",
                         $time, result_valid_o, last_hist[1]);
                failures = failures + 1;
            end
            if (result_valid_o) begin
                if (result0_o !== exp_q[exp_rd] || result1_o !== exp_q[exp_rd + 1] ||
                    result2_o !== exp_q[exp_rd + 2] || result3_o !== exp_q[exp_rd + 3]) begin
                    $display("FAIL group %0d: got %0d %0d %0d %0d expected %0d %0d %0d %0d", exp_rd / 4,
                             result0_o, result1_o, result2_o, result3_o,
                             exp_q[exp_rd], exp_q[exp_rd + 1], exp_q[exp_rd + 2], exp_q[exp_rd + 3]);
                    failures = failures + 1;
                end
                exp_rd = exp_rd + 4;
            end
        end
    end

    task one_group;
        input integer k_len;
        input integer gap_mode;
        integer k;
        integer lane;
        reg [31:0] a;
        reg [ 7:0] b;
        reg signed [31:0] acc [0:3];
        begin
            for (lane = 0; lane < 4; lane = lane + 1)
                acc[lane] = 0;
            for (k = 0; k < k_len; k = k + 1) begin
                a = $random(seed);
                b = $random(seed);
                if (k == 0 && ($random(seed) & 3) == 0) begin
                    a = 32'h8080_7F7F;                // 極值：-128、127
                    b = 8'h80;
                end
                for (lane = 0; lane < 4; lane = lane + 1)
                    acc[lane] = acc[lane] + $signed(a[31 - 8 * lane -: 8]) * $signed(b);
                @(negedge clk);
                valid_i  = 1'b1;
                first_i  = (k == 0);
                last_i   = (k == k_len - 1);
                a_word_i = a;
                b_i      = b;
                if (gap_mode && ($random(seed) & 1)) begin
                    @(negedge clk);
                    valid_i  = 1'b0;
                    first_i  = $random(seed);       // valid = 0 時 first/last 不能有作用
                    last_i   = $random(seed);
                    a_word_i = $random(seed);
                    b_i      = $random(seed);
                end
            end
            for (lane = 0; lane < 4; lane = lane + 1)
                exp_q[exp_wr + lane] = acc[lane];
            exp_wr = exp_wr + 4;
        end
    endtask

    integer g;

    initial begin
        clk       = 1'b0;
        rst_n     = 1'b0;
        valid_i   = 1'b0;
        first_i   = 1'b0;
        last_i    = 1'b0;
        a_word_i  = 32'd0;
        b_i       = 8'd0;
        seed      = 32'h0BAD_F00D;
        failures  = 0;
        exp_wr    = 0;
        exp_rd    = 0;
        last_hist = 2'b00;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // K = 1 背靠背：每個 cycle 都是 first 也是 last
        for (g = 0; g < 20; g = g + 1)
            one_group(1, 0);
        for (g = 0; g < 600; g = g + 1)
            one_group(($unsigned($random(seed)) % 20) + 1, g % 2);

        @(negedge clk);
        valid_i = 1'b0;
        first_i = 1'b0;
        last_i  = 1'b0;
        repeat (4) @(negedge clk);
        if (exp_rd != exp_wr) begin
            $display("FAIL: %0d groups expected, %0d seen", exp_wr / 4, exp_rd / 4);
            failures = failures + 1;
        end

        if (failures == 0)
            $display("PASS (%0d groups)", exp_wr / 4);
        else
            $display("FAIL: %0d errors", failures);
        $finish;
    end

endmodule
