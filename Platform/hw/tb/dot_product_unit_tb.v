`timescale 1ns / 1ps

module dot_product_unit_tb;

    reg                     clk;
    reg                     rst_n;
    reg                     acc_clear_i;
    reg                     group_valid_i;
    reg                     last_group_i;
    reg [ 3:0]              lane_valid_i;
    reg [31:0]              lhs_data_i;
    reg [31:0]              rhs_data_i;
    reg signed [8:0]        lhs_offset_i;
    reg signed [8:0]        rhs_offset_i;
    wire signed [31:0]      result_o;
    wire                    result_valid_o;

    integer failures;

    dot_product_unit dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .acc_clear_i    (acc_clear_i),
        .group_valid_i  (group_valid_i),
        .last_group_i   (last_group_i),
        .lane_valid_i   (lane_valid_i),
        .lhs_data_i     (lhs_data_i),
        .rhs_data_i     (rhs_data_i),
        .lhs_offset_i   (lhs_offset_i),
        .rhs_offset_i   (rhs_offset_i),
        .result_o       (result_o),
        .result_valid_o (result_valid_o)
    );

    always #5 clk = ~clk;

    task drive_group;
        input [31:0] lhs_data;
        input [31:0] rhs_data;
        input [ 3:0] lane_valid;
        input signed [8:0] lhs_offset;
        input signed [8:0] rhs_offset;
        input clear_accumulator;
        input last_group;
        begin
            @(negedge clk);
            lhs_data_i    = lhs_data;
            rhs_data_i    = rhs_data;
            lane_valid_i  = lane_valid;
            lhs_offset_i  = lhs_offset;
            rhs_offset_i  = rhs_offset;
            acc_clear_i   = clear_accumulator;
            last_group_i  = last_group;
            group_valid_i = 1'b1;

            @(negedge clk);
            acc_clear_i   = 1'b0;
            last_group_i  = 1'b0;
            group_valid_i = 1'b0;
        end
    endtask

    // drive_group 回來時剛好過了一個 posedge（stage 1）。result 要再等一個 posedge（stage 2）才出現，
    // 所以先確認還沒出現（latency 不能是 1），再等一個 cycle 檢查。
    task check_result;
        input [31:0] expected;
        begin
            if (result_valid_o) begin
                $display("FAIL: result_valid_o came one cycle early");
                failures = failures + 1;
            end
            @(negedge clk);
            if (!result_valid_o) begin
                $display("FAIL: result_valid_o is low");
                failures = failures + 1;
            end else if (result_o !== expected) begin
                $display("FAIL: expected=%h actual=%h", expected, result_o);
                failures = failures + 1;
            end

            @(posedge clk);
            #1;
            if (result_valid_o) begin
                $display("FAIL: result_valid_o is not a pulse");
                failures = failures + 1;
            end
        end
    endtask

    // ---------------- random：連續送 groups，檢查 latency 與數值 ----------------
    integer           seed;
    integer           exp_wr;
    integer           exp_rd;
    integer           vec;
    reg signed [31:0] expected_q [0:1023];
    reg        [ 1:0] last_hist;      // group_valid && last_group 往後傳兩拍
    reg               mon_en;

    always @(posedge clk)
        last_hist <= {last_hist[0], group_valid_i && last_group_i};

    always @(negedge clk) begin
        if (mon_en) begin
            if (result_valid_o !== last_hist[1]) begin
                $display("FAIL t=%0t: result_valid_o=%b, expected %b (latency must be 2)",
                         $time, result_valid_o, last_hist[1]);
                failures = failures + 1;
            end
            if (result_valid_o) begin
                if (result_o !== expected_q[exp_rd]) begin
                    $display("FAIL vector %0d: expected=%0d actual=%0d",
                             exp_rd, expected_q[exp_rd], result_o);
                    failures = failures + 1;
                end
                exp_rd = exp_rd + 1;
            end
        end
    end

    // 一條向量 = groups 組，第一組拉 acc_clear，最後一組拉 last_group 並帶 tail mask。
    // gap_mode = 0 時每個 cycle 送一組，下一條向量緊接在 last group 之後（pipeline 裡同時有兩條向量）；
    // gap_mode = 1 時隨機插入 idle cycles，idle 時 data/lane_valid 給亂數。
    task random_vector;
        input integer groups;
        input integer gap_mode;
        integer g;
        integer lane;
        reg signed [ 8:0] lo;
        reg signed [ 8:0] ro;
        reg        [31:0] l;
        reg        [31:0] r;
        reg        [ 3:0] lv;
        reg signed [31:0] acc;
        begin
            lo  = ($unsigned($random(seed)) % 256) - 127;   // 合法範圍 -127..128
            ro  = ($unsigned($random(seed)) % 256) - 127;
            acc = 0;
            for (g = 0; g < groups; g = g + 1) begin
                l = $random(seed);
                r = $random(seed);
                if (g == groups - 1) begin
                    case ($unsigned($random(seed)) % 4)
                        0: lv = 4'b0001;
                        1: lv = 4'b0011;
                        2: lv = 4'b0111;
                        default: lv = 4'b1111;
                    endcase
                end else begin
                    lv = 4'b1111;
                end
                for (lane = 0; lane < 4; lane = lane + 1)
                    if (lv[lane])
                        acc = acc + ($signed(l[8*lane +: 8]) + lo) * ($signed(r[8*lane +: 8]) + ro);

                @(negedge clk);
                lhs_data_i    = l;
                rhs_data_i    = r;
                lane_valid_i  = lv;
                lhs_offset_i  = lo;
                rhs_offset_i  = ro;
                acc_clear_i   = (g == 0);
                last_group_i  = (g == groups - 1);
                group_valid_i = 1'b1;
                if (gap_mode && ($random(seed) & 1)) begin
                    @(negedge clk);
                    group_valid_i = 1'b0;
                    acc_clear_i   = 1'b0;
                    last_group_i  = 1'b0;
                    lhs_data_i    = $random(seed);
                    rhs_data_i    = $random(seed);
                    lane_valid_i  = $random(seed);
                end
            end
            expected_q[exp_wr] = acc;
            exp_wr = exp_wr + 1;
        end
    endtask

    initial begin
        clk            = 1'b0;
        rst_n          = 1'b0;
        acc_clear_i    = 1'b0;
        group_valid_i  = 1'b0;
        last_group_i   = 1'b0;
        lane_valid_i   = 4'b0000;
        lhs_data_i     = 32'd0;
        rhs_data_i     = 32'd0;
        lhs_offset_i   = 9'sd0;
        rhs_offset_i   = 9'sd0;
        failures       = 0;
        seed           = 32'h5EED_0D07;
        exp_wr         = 0;
        exp_rd         = 0;
        last_hist      = 2'b00;
        mon_en         = 1'b0;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // 1*5 + 2*6 + 3*7 + 4*8 = 70
        drive_group(32'h04030201, 32'h08070605, 4'b1111,
                    9'sd0, 9'sd0, 1'b1, 1'b1);
        check_result(32'd70);

        // K=5：第二組只使用 lane 0，70 + 9*(-2) = 52。
        drive_group(32'h04030201, 32'h08070605, 4'b1111,
                    9'sd0, 9'sd0, 1'b1, 1'b0);
        drive_group(32'h7f7f7f09, 32'h7f7f7ffe, 4'b0001,
                    9'sd0, 9'sd0, 1'b0, 1'b1);
        check_result(32'd52);

        // lhs_offset=-1、rhs_offset=2，四個 lanes 的總和是 -10。
        drive_group(32'h04fd0201, 32'h0807fa05, 4'b1111,
                    -9'sd1, 9'sd2, 1'b1, 1'b1);
        check_result(32'hfffffff6);

        // 驗證 signed 9-bit 的最大調整範圍與 adder tree bit width。
        drive_group(32'h7f7f7f7f, 32'h80808080, 4'b1111,
                    9'sd128, -9'sd127, 1'b1, 1'b1);
        check_result(32'hfffc07fc);

        // acc_clear_i 沒有 group_valid_i 時也要清除先前的 partial sum。
        drive_group(32'h04030201, 32'h08070605, 4'b1111,
                    9'sd0, 9'sd0, 1'b1, 1'b0);
        @(negedge clk);
        acc_clear_i = 1'b1;
        @(negedge clk);
        acc_clear_i = 1'b0;
        drive_group(32'h00000003, 32'h00000004, 4'b0001,
                    9'sd0, 9'sd0, 1'b0, 1'b1);
        check_result(32'd12);

        // standalone acc_clear 緊接在一組 group 後面：那組這時還在 stage 2，clear 也要跟著晚一拍，
        // 不然 clear 會被 stage 2 的累加蓋掉，partial sum 70 會留下來。
        @(negedge clk);
        lhs_data_i    = 32'h04030201;
        rhs_data_i    = 32'h08070605;
        lane_valid_i  = 4'b1111;
        lhs_offset_i  = 9'sd0;
        rhs_offset_i  = 9'sd0;
        acc_clear_i   = 1'b1;
        last_group_i  = 1'b0;
        group_valid_i = 1'b1;
        @(negedge clk);
        group_valid_i = 1'b0;
        acc_clear_i   = 1'b1;
        @(negedge clk);
        acc_clear_i   = 1'b0;
        drive_group(32'h00000003, 32'h00000004, 4'b0001,
                    9'sd0, 9'sd0, 1'b0, 1'b1);
        check_result(32'd12);

        // 400 條隨機向量：1–12 組，一半背靠背、一半隨機插 idle。
        repeat (3) @(negedge clk);
        mon_en = 1'b1;
        for (vec = 0; vec < 400; vec = vec + 1)
            random_vector(($unsigned($random(seed)) % 12) + 1, vec % 2);
        @(negedge clk);
        group_valid_i = 1'b0;
        acc_clear_i   = 1'b0;
        last_group_i  = 1'b0;
        repeat (4) @(negedge clk);
        if (exp_rd != exp_wr) begin
            $display("FAIL: %0d results expected, %0d seen", exp_wr, exp_rd);
            failures = failures + 1;
        end

        if (failures == 0)
            $display("PASS (6 directed cases + %0d random vectors)", exp_wr);
        else
            $display("FAIL: %0d cases", failures);

        $finish;
    end

endmodule
