`timescale 1ns / 1ps

module vector_aligner_tb;

    reg         clk;
    reg         rst_n;
    reg         start_i;
    reg  [ 1:0] byte_offset_i;
    reg  [11:0] k_i;
    reg         in_valid_i;
    wire        in_ready_o;
    reg  [31:0] in_data_i;
    wire        out_valid_o;
    reg         out_ready_i;
    wire [31:0] out_data_o;
    wire [ 3:0] out_lane_valid_o;
    wire        out_last_o;

    vector_aligner dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .start_i          (start_i),
        .byte_offset_i    (byte_offset_i),
        .k_i              (k_i),
        .in_valid_i       (in_valid_i),
        .in_ready_o       (in_ready_o),
        .in_data_i        (in_data_i),
        .out_valid_o      (out_valid_o),
        .out_ready_i      (out_ready_i),
        .out_data_o       (out_data_o),
        .out_lane_valid_o (out_lane_valid_o),
        .out_last_o       (out_last_o)
    );

    always #5 clk = ~clk;

    // mem[0] 對應 aligned base address，向量從 mem[offset] 開始。
    reg [7:0] mem [0:8199];

    integer seed;
    integer failures;
    integer runs;

    // monitor 用的目前向量資訊
    reg         mon_en;
    reg         check_no_bubble;
    integer     cur_off;
    integer     cur_k;
    integer     cur_B;
    integer     cur_G;
    integer     beats_accepted;
    integer     groups_seen;
    integer     cycles_since_start;
    integer     last_group_cycle;
    integer     offered_idx;

    reg         stall_prev;
    reg  [31:0] stall_data;
    reg  [ 3:0] stall_lane;
    reg         stall_last;

    integer lane;
    integer elem;

    function [31:0] raw_word;
        input integer b;
        begin
            raw_word = {mem[4*b+3], mem[4*b+2], mem[4*b+1], mem[4*b]};
        end
    endfunction

    task fail;
        input [8*64-1:0] msg;
        begin
            $display("FAIL [off=%0d K=%0d beat=%0d group=%0d t=%0t]: %0s",
                     cur_off, cur_k, beats_accepted, groups_seen, $time, msg);
            failures = failures + 1;
        end
    endtask

    // Monitor：在 posedge 取樣 handshake。TB 只在 negedge 改 input，
    // DUT 的 register 在 NBA 才更新，所以這裡看到的是這個 edge 之前的值。
    always @(posedge clk) begin
        if (rst_n && start_i && in_ready_o)
            fail("in_ready_o high during start_i");

        if (mon_en && !start_i) begin
            cycles_since_start = cycles_since_start + 1;

            // ---------- input side ----------
            if (check_no_bubble && in_valid_i && !in_ready_o && beats_accepted < cur_B)
                fail("bubble: in_ready_o low while beats remain");

            if (in_valid_i && in_ready_o) begin
                if (beats_accepted >= cur_B)
                    fail("accepted more than B beats");
                beats_accepted = beats_accepted + 1;
            end

            // ---------- output side ----------
            if (stall_prev) begin
                if (!out_valid_o)
                    fail("out_valid_o dropped before handshake");
                else if (out_data_o !== stall_data || out_lane_valid_o !== stall_lane
                         || out_last_o !== stall_last)
                    fail("output changed while stalled");
            end

            if (out_valid_o && out_ready_i) begin
                if (groups_seen >= cur_G) begin
                    fail("sent more than G groups");
                end else begin
                    for (lane = 0; lane < 4; lane = lane + 1) begin
                        elem = 4 * groups_seen + lane;
                        if (out_lane_valid_o[lane] !== (elem < cur_k))
                            fail("lane_valid mismatch");
                        else if (elem < cur_k && out_data_o[8*lane +: 8] !== mem[cur_off + elem])
                            fail("data mismatch");
                    end

                    if (out_last_o !== (groups_seen == cur_G - 1))
                        fail("last mismatch");
                    if (groups_seen == cur_G - 1)
                        last_group_cycle = cycles_since_start;

                    groups_seen = groups_seen + 1;
                end
            end

            stall_prev = out_valid_o && !out_ready_i;
            stall_data = out_data_o;
            stall_lane = out_lane_valid_o;
            stall_last = out_last_o;
        end else begin
            stall_prev = 1'b0;
        end
    end

    // vmode/rmode：0 = 每個 cycle 都 valid/ready，1 = 隨機。
    // abort_after >= 0 時，收到那麼多 beats 後直接放棄這條向量（模擬 AXI error）。
    task run_vector;
        input integer off;
        input integer k;
        input integer vmode;
        input integer rmode;
        input integer abort_after;
        integer i;
        integer timeout;
        integer expected_latency;
        begin
            // 上一條向量結束後的這個 posedge 仍用舊的 cur_* 檢查（不能多收 beat、多送 group），
            // 所以等到 monitor 關掉後才換成新向量的參數。
            @(negedge clk);
            mon_en  = 1'b0;
            cur_off = off;
            cur_k   = k;
            cur_B   = (off + k + 3) / 4;
            cur_G   = (k + 3) / 4;
            for (i = 0; i < 4 * cur_B + 4; i = i + 1)
                mem[i] = $random(seed);

            // start 當下故意送 garbage valid，確認 aligner 不會收。
            start_i       = 1'b1;
            byte_offset_i = off;
            k_i           = k;
            in_valid_i    = 1'b1;
            in_data_i     = 32'hBAD0BAD0;
            out_ready_i   = (rmode == 0) ? 1'b1 : $random(seed);

            @(negedge clk);
            start_i            = 1'b0;
            beats_accepted     = 0;
            groups_seen        = 0;
            cycles_since_start = 0;
            last_group_cycle   = -1;
            offered_idx        = -1;
            stall_prev         = 1'b0;
            check_no_bubble    = (vmode == 0 && rmode == 0);
            in_valid_i         = 1'b0;
            mon_en             = 1'b1;

            timeout = 0;
            while (((abort_after < 0) ? (groups_seen < cur_G) : (beats_accepted < abort_after))
                   && timeout < 50000) begin
                if (beats_accepted < cur_B) begin
                    // AXI 規則：valid 拉高後要保持到被收下。
                    if (!(in_valid_i && offered_idx == beats_accepted)) begin
                        in_valid_i = (vmode == 0) ? 1'b1 : (($random(seed) & 3) != 0);
                        offered_idx = in_valid_i ? beats_accepted : -1;
                    end
                    in_data_i = raw_word(beats_accepted);
                end else begin
                    // 收完 B 個 beats 後持續送 garbage，確認不會多收。
                    in_valid_i  = 1'b1;
                    in_data_i   = 32'hDEADBEEF;
                    offered_idx = -1;
                end
                out_ready_i = (rmode == 0) ? 1'b1 : $random(seed);
                @(negedge clk);
                timeout = timeout + 1;
            end

            if (timeout >= 50000)
                fail("timeout");

            if (abort_after >= 0) begin
                mon_en = 1'b0;
            end else begin
                if (beats_accepted != cur_B)
                    fail("did not consume exactly B beats");
                if (groups_seen != cur_G)
                    fail("did not send exactly G groups");

                // 全速時：group 在需要的最後一個 beat 收下後下一個 cycle 出現；
                // B == G 時要多一個 flush cycle。
                if (vmode == 0 && rmode == 0) begin
                    expected_latency = cur_B + 1 + ((cur_B == cur_G) ? 1 : 0);
                    if (last_group_cycle != expected_latency)
                        $display("FAIL [off=%0d K=%0d]: last group at cycle %0d, expected %0d",
                                 off, k, last_group_cycle, expected_latency);
                    if (last_group_cycle != expected_latency)
                        failures = failures + 1;
                end
            end

            runs = runs + 1;
        end
    endtask

    function integer k_list;
        input integer idx;
        begin
            case (idx)
                0:  k_list = 1;
                1:  k_list = 2;
                2:  k_list = 3;
                3:  k_list = 4;
                4:  k_list = 5;
                5:  k_list = 6;
                6:  k_list = 7;
                7:  k_list = 8;
                8:  k_list = 9;
                9:  k_list = 63;
                10: k_list = 64;
                11: k_list = 65;
                12: k_list = 125;
                13: k_list = 512;
                default: k_list = 2048;
            endcase
        end
    endfunction

    integer off_idx;
    integer k_idx;
    integer mode;

    initial begin
        clk           = 1'b0;
        rst_n         = 1'b0;
        start_i       = 1'b0;
        byte_offset_i = 2'd0;
        k_i           = 12'd0;
        in_valid_i    = 1'b0;
        in_data_i     = 32'd0;
        out_ready_i   = 1'b1;
        mon_en        = 1'b0;
        stall_prev    = 1'b0;
        seed          = 32'h1234_5678;
        failures      = 0;
        runs          = 0;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // reset 後還沒 start，不能收任何 beat。
        @(negedge clk);
        in_valid_i = 1'b1;
        @(posedge clk);
        #1;
        if (in_ready_o) begin
            $display("FAIL: in_ready_o high before first start_i");
            failures = failures + 1;
        end

        // 所有 offset × K × (valid, ready) 模式，向量之間背靠背，模擬 LHS 接 RHS。
        for (mode = 0; mode < 4; mode = mode + 1)
            for (k_idx = 0; k_idx < 15; k_idx = k_idx + 1)
                for (off_idx = 0; off_idx < 4; off_idx = off_idx + 1)
                    run_vector(off_idx, k_list(k_idx), mode[0], mode[1], -1);

        // 中途放棄一條向量後，下一條要完全不受影響。
        run_vector(1,   64, 0, 0,  5);
        run_vector(2,    7, 1, 1, -1);
        run_vector(3,  125, 1, 0, 10);
        run_vector(0,    4, 0, 0, -1);
        run_vector(3, 2048, 0, 1,  0);
        run_vector(3,    1, 0, 0, -1);

        if (failures == 0)
            $display("PASS (%0d vectors)", runs);
        else
            $display("FAIL: %0d errors in %0d vectors", failures, runs);

        $finish;
    end

endmodule
