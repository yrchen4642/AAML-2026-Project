`timescale 1ns / 1ps

// dsp_lane：合成用的 DSP48E1（Xilinx 的 unisims model）和 simulation 用的行為描述要一樣。
// run_v2_sim.sh 把 dsp_lane.v 編成兩份：dsp_lane 是 DSP48E1，dsp_lane_ref 是行為描述。
module dsp_lane_tb;

    reg                clk = 1'b0;
    reg                clr = 1'b1;
    reg                acc = 1'b0;
    reg  signed [24:0] a = 0;
    reg  signed [ 8:0] b = 0;
    wire signed [33:0] q, q_ref;
    integer            i, failures = 0, seed = 7, left = 0;

    dsp_lane     dut (.clk(clk), .clr_i(clr), .acc_i(acc), .a_i(a), .b_i(b), .q_o(q));
    dsp_lane_ref ref_lane (.clk(clk), .clr_i(clr), .acc_i(acc), .a_i(a), .b_i(b), .q_o(q_ref));

    always #5 clk = ~clk;

    initial begin
        repeat (30) @(negedge clk);                 // glbl 的 GSR 100 ns
        for (i = 0; i < 50000; i = i + 1) begin
            // 一半是 packing 的 25-bit × 9-bit、每次重新開始；一半是 RUN_SP 的累加（|a| ≤ 128，0 ≤ b ≤ 255）
            if (i < 25000) begin
                acc = 1'b0;
                a   = (i % 16 == 0) ? 25'sh1000000 : (i % 16 == 1) ? 25'sh0FFFFFF : $random(seed);
                b   = (i % 8 == 0) ? -9'sd256 : $random(seed);
            end else begin
                acc  = (left != 0);
                left = (left != 0) ? left - 1 : ($random(seed) & 2047);
                a    = (i % 4096 < 2048) ? -25'sd128 : (($random(seed) & 255) - 128);
                b    = (i % 4096 < 2048) ? 9'sd255 : ($random(seed) & 255);
            end
            clr = (($random(seed) & 15) == 0);
            @(negedge clk);
            if ((i > 4) && (q !== q_ref)) begin
                if (failures < 10)
                    $display("FAIL i=%0d: DSP48E1 %0d, behavioural %0d", i, q, q_ref);
                failures = failures + 1;
            end
        end
        if (failures == 0)
            $display("PASS: 50000 cycles, DSP48E1 matches the behavioural model");
        else
            $display("FAILED: %0d", failures);
        $finish;
    end

endmodule
