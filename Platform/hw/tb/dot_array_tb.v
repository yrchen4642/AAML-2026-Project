`timescale 1ns / 1ps

// dot_array：一列 E 個 entries，每個 entry P 個 lanes 做 (a + a_off)(b + b_off)，累加成一個 INT32。
// 每列的 E、最後一個 entry 的有效 lane 數、entry 內容都隨機；一半一列接一列背靠背送，
// 一半隨機插 idle（包含同一列的 entries 中間），idle 時 entry 餵亂數，被遮掉的 lanes 餵 X。
// Offset 只在 pipeline 清空後才換，和 gemm_engine 一樣 RUN 期間不變。
// 另外跑兩個極端：全部 -128 且 offset -128（每個乘積 65536，2048 個 k 加起來 2^27），以及最大正值。
// v3 Opt C 的 pack（a_off = 0、b_off 在 [-127, 128]）：一次送兩列，第二列的 a2 隨機；
// 沒有第二列（pair = 0）或沒有 pack 時 a2 全部餵 X，檢查 a2 真的沒被用到。
// pack 的極端值：a0·bx、a1·bx 是 ±32640（16-bit field 的邊界附近），兩個 field 的符號各種組合都跑。
// 用 -Pdot_array_tb.P=<n> 換 lane 數。
module dot_array_tb;

    parameter P = 32;
    localparam LANE_W = $clog2(P + 1);

    reg                   clk;
    reg                   rst_n;
    reg                   valid_i;
    reg                   first_i;
    reg                   last_i;
    reg                   pair_i;
    reg  [LANE_W-1:0]     lanes_i;
    reg  [8*P-1:0]        a_entry_i;
    reg  [8*P-1:0]        a2_entry_i;
    reg  [8*P-1:0]        b_entry_i;
    reg  signed [8:0]     a_off_i;
    reg  signed [8:0]     b_off_i;
    reg                   pack_i;
    wire signed [31:0]    result_o;
    wire signed [31:0]    result2_o;
    wire                  result_pair_o;
    wire                  result_valid_o;

    dot_array #(.P(P)) dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .valid_i        (valid_i),
        .first_i        (first_i),
        .last_i         (last_i),
        .pair_i         (pair_i),
        .lanes_i        (lanes_i),
        .a_entry_i      (a_entry_i),
        .a2_entry_i     (a2_entry_i),
        .b_entry_i      (b_entry_i),
        .a_off_i        (a_off_i),
        .b_off_i        (b_off_i),
        .pack_i         (pack_i),
        .sp_i           (1'b0),         // v3 Opt K 由 sp_tb 測
        .sp_first_i     (1'b0),
        .sp_snap_i      (1'b0),
        .sp_snap_valid_o(),
        .sp_idx_i       (7'd0),
        .sp_res_o       (),
        .result_o       (result_o),
        .result2_o      (result2_o),
        .result_pair_o  (result_pair_o),
        .result_valid_o (result_valid_o)
    );

    always #5 clk = ~clk;

    localparam QMAX = 4096;

    integer seed;
    integer failures;
    integer exp_wr;
    integer exp_rd;
    integer latency;
    integer n_pairs;
    reg signed [31:0] exp_q  [0:QMAX-1];
    reg signed [31:0] exp2_q [0:QMAX-1];
    reg               expp_q [0:QMAX-1];    // 這組有第二列
    time              exp_t  [0:QMAX-1];    // last entry 被 S1 存下的時間

    always @(posedge clk) begin
        if (rst_n && result_valid_o) begin
            if (exp_rd == exp_wr) begin
                $display("FAIL t=%0t: unexpected result %0d", $time, result_o);
                failures = failures + 1;
            end else begin
                if (result_o !== exp_q[exp_rd % QMAX]) begin
                    $display("FAIL row %0d: got %0d expected %0d", exp_rd, result_o, exp_q[exp_rd % QMAX]);
                    failures = failures + 1;
                end
                if (result_pair_o !== expp_q[exp_rd % QMAX]) begin
                    $display("FAIL row %0d: pair %b expected %b", exp_rd, result_pair_o, expp_q[exp_rd % QMAX]);
                    failures = failures + 1;
                end
                if (expp_q[exp_rd % QMAX] && result2_o !== exp2_q[exp_rd % QMAX]) begin
                    $display("FAIL row %0d (second): got %0d expected %0d", exp_rd, result2_o,
                             exp2_q[exp_rd % QMAX]);
                    failures = failures + 1;
                end
                if (latency < 0)
                    latency = ($time - exp_t[exp_rd % QMAX]) / 10;
                else if (($time - exp_t[exp_rd % QMAX]) / 10 != latency) begin
                    $display("FAIL row %0d: latency %0d, earlier rows %0d", exp_rd,
                             ($time - exp_t[exp_rd % QMAX]) / 10, latency);
                    failures = failures + 1;
                end
                exp_rd = exp_rd + 1;
            end
        end
    end

    function [7:0] rand_byte;
        input integer dummy;
        begin
            rand_byte = $random(seed);
        end
    endfunction

    // 送一個 entry（呼叫時在 negedge 之後），同時把這個 entry 的部分和加進 row_sum（第二列加進 row2_sum）。
    reg signed [31:0] row_sum;
    reg signed [31:0] row2_sum;

    task send_entry;
        input first;
        input last;
        input integer lanes;
        input integer mode;         // 0 隨機、1 全部 0x80、2 全部 0x7f、3–6 pack 的極端值（見下面）
        input pair;                 // 有第二列（pack_i = 0 時也照送，dot_array 要忽略）
        integer i;
        reg signed [7:0] a;
        reg signed [7:0] a2;
        reg signed [7:0] b;
        reg              use2;
        begin
            use2 = pack_i && pair;
            for (i = 0; i < P; i = i + 1) begin
                case (mode)
                    1: begin a = 8'h80; a2 = 8'h80; b = 8'h80; end
                    2: begin a = 8'h7f; a2 = 8'h7f; b = 8'h7f; end
                    3: begin a = 8'h80; a2 = 8'h80; b = 8'h7f; end     // b_off = 128：兩個都是 -32640
                    4: begin a = 8'h80; a2 = 8'h7f; b = 8'h80; end     // b_off = -127：+32640、-32385
                    5: begin a = 8'h7f; a2 = 8'h80; b = 8'h7f; end     // b_off = 128：+32385、-32640
                    6: begin a = 8'h80; a2 = 8'h80; b = 8'h80; end     // b_off = -127：兩個都是 +32640
                    default: begin a = rand_byte(0); a2 = rand_byte(0); b = rand_byte(0); end
                endcase
                // 被遮掉的 lane 送 X，和 buffer 裡沒寫過的 slot 一樣，有一邊沒遮好結果就會變 X。
                // 用不到第二列時 a2 整個送 X。
                a_entry_i[8*i +: 8]  = (i < lanes) ? a : 8'bx;
                a2_entry_i[8*i +: 8] = (i < lanes && use2) ? a2 : 8'bx;
                b_entry_i[8*i +: 8]  = (i < lanes) ? b : 8'bx;
                if (i < lanes) begin
                    row_sum = row_sum + (a + a_off_i) * (b + b_off_i);
                    if (use2)
                        row2_sum = row2_sum + a2 * (b + b_off_i);
                end
            end
            valid_i = 1'b1;
            first_i = first;
            last_i  = last;
            pair_i  = pair;
            lanes_i = lanes;
            @(negedge clk);
            valid_i = 1'b0;
            first_i = $random(seed);
            last_i  = $random(seed);
            pair_i  = $random(seed);
            lanes_i = $random(seed);
            for (i = 0; i < P; i = i + 1) begin
                a_entry_i[8*i +: 8]  = rand_byte(0);
                a2_entry_i[8*i +: 8] = rand_byte(0);
                b_entry_i[8*i +: 8]  = rand_byte(0);
            end
            if (last) begin
                exp_q[exp_wr % QMAX]  = row_sum;
                exp2_q[exp_wr % QMAX] = row2_sum;
                expp_q[exp_wr % QMAX] = use2;
                exp_t[exp_wr % QMAX]  = $time - 5;
                exp_wr = exp_wr + 1;
                if (use2)
                    n_pairs = n_pairs + 1;
            end
        end
    endtask

    task send_row;
        input integer entries;
        input integer last_lanes;
        input integer gaps;         // 1 = entries 之間隨機插 idle
        input integer mode;
        input pair;
        integer e;
        begin
            row_sum  = 0;
            row2_sum = 0;
            for (e = 0; e < entries; e = e + 1) begin
                send_entry(e == 0, e == entries - 1, (e == entries - 1) ? last_lanes : P, mode, pair);
                if (gaps && ($random(seed) & 1))
                    repeat ($unsigned($random(seed)) % 3 + 1) @(negedge clk);
            end
        end
    endtask

    task drain;
        begin
            repeat (14) @(negedge clk);
            if (exp_rd != exp_wr) begin
                $display("FAIL: %0d rows sent, %0d results", exp_wr, exp_rd);
                failures = failures + 1;
                exp_rd = exp_wr;
            end
        end
    endtask

    integer seg;
    integer r;
    integer entries;

    initial begin
        clk        = 1'b0;
        rst_n      = 1'b0;
        valid_i    = 1'b0;
        first_i    = 1'b0;
        last_i     = 1'b0;
        pair_i     = 1'b0;
        lanes_i    = 0;
        a_entry_i  = 0;
        a2_entry_i = 0;
        b_entry_i  = 0;
        a_off_i    = 9'sd0;
        b_off_i    = 9'sd0;
        pack_i     = 1'b0;
        seed       = 2026;
        failures   = 0;
        exp_wr     = 0;
        exp_rd     = 0;
        latency    = -1;
        n_pairs    = 0;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // 隨機：每段換一次 offset，段內一列接一列。pair 隨機送，沒有 pack 時要被忽略。
        for (seg = 0; seg < 40; seg = seg + 1) begin
            case (seg % 4)
                0: begin a_off_i = -9'sd128; b_off_i = 9'sd128; end
                1: begin a_off_i = 9'sd0;    b_off_i = 9'sd0;   end
                default: begin
                    a_off_i = $signed($unsigned($random(seed)) % 257) - 128;
                    b_off_i = $signed($unsigned($random(seed)) % 257) - 128;
                end
            endcase
            for (r = 0; r < 25; r = r + 1) begin
                entries = ($random(seed) & 7) == 0 ? 64 : ($unsigned($random(seed)) % 8 + 1);
                send_row(entries, $unsigned($random(seed)) % P + 1, seg % 2, 0, $random(seed));
            end
            drain;
        end

        // pack：a_off = 0，b_off 在 [-127, 128]，大多是兩列，偶爾只有一列（M 是奇數的最後一列）
        pack_i = 1'b1;
        for (seg = 0; seg < 40; seg = seg + 1) begin
            a_off_i = 9'sd0;
            case (seg % 4)
                0: b_off_i = 9'sd128;
                1: b_off_i = -9'sd127;
                2: b_off_i = 9'sd0;
                default: b_off_i = $signed($unsigned($random(seed)) % 256) - 127;
            endcase
            for (r = 0; r < 25; r = r + 1) begin
                entries = ($random(seed) & 7) == 0 ? 64 : ($unsigned($random(seed)) % 8 + 1);
                send_row(entries, $unsigned($random(seed)) % P + 1, seg % 2, 0, ($random(seed) & 7) != 0);
            end
            drain;
        end
        pack_i = 1'b0;

        // 每一種有效 lane 數都跑一次（沒有 pack、有 pack 各一次）
        a_off_i = 9'sd37;
        b_off_i = -9'sd99;
        for (r = 1; r <= P; r = r + 1)
            send_row(1 + r % 3, r, 0, 0, 1);
        drain;
        pack_i  = 1'b1;
        a_off_i = 9'sd0;
        for (r = 1; r <= P; r = r + 1)
            send_row(1 + r % 3, r, 0, 0, r % 5 != 0);
        drain;
        pack_i = 1'b0;

        // 極端值：K = 2048（64 × 32 lanes 時剛好 2048 個 k）
        a_off_i = -9'sd128;
        b_off_i = -9'sd128;
        send_row(2048 / P, P, 0, 1, 1);
        drain;
        a_off_i = 9'sd128;
        b_off_i = 9'sd128;
        send_row(2048 / P, P, 0, 2, 1);
        send_row(1, 1, 0, 1, 1);
        drain;

        // pack 的極端值：每個乘積都在 ±32640，K = 2048
        pack_i  = 1'b1;
        a_off_i = 9'sd0;
        b_off_i = 9'sd128;
        send_row(2048 / P, P, 0, 3, 1);
        send_row(2048 / P, P, 0, 5, 1);
        send_row(1, P, 0, 3, 1);
        send_row(2048 / P, P, 0, 3, 0);
        drain;
        b_off_i = -9'sd127;
        send_row(2048 / P, P, 0, 4, 1);
        send_row(2048 / P, P, 0, 6, 1);
        send_row(2, 1, 0, 4, 1);
        drain;
        pack_i = 1'b0;

        if (failures == 0)
            $display("PASS (P=%0d, %0d rows, %0d of them pairs, latency %0d)", P, exp_wr, n_pairs, latency);
        else
            $display("FAIL: %0d errors", failures);
        $finish;
    end

endmodule
