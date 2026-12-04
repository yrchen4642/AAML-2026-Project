`timescale 1ns / 1ps

// End-to-end：command → AXI 讀兩條向量 → aligner → LHS buffer / MAC → response。
// DDR 由 behavioral AXI4 slave model 模擬，reference dot product 由 testbench 自己算。
module dot_product_engine_tb;

    reg                 clk;
    reg                 rst_n;
    reg                 cmd_valid_i;
    wire                cmd_ready_o;
    reg  [31:0]         cmd_lhs_addr_i;
    reg  [31:0]         cmd_rhs_addr_i;
    reg  [11:0]         cmd_k_i;
    reg  signed [8:0]   cmd_lhs_offset_i;
    reg  signed [8:0]   cmd_rhs_offset_i;
    wire                busy_o;
    wire                rsp_valid_o;
    wire signed [31:0]  rsp_result_o;
    wire [1:0]          rsp_err_o;

    wire [31:0] ARADDR;
    wire [ 7:0] ARLEN;
    wire        ARVALID;
    reg         ARREADY;
    reg  [31:0] RDATA;
    reg  [ 1:0] RRESP;
    reg         RLAST;
    reg         RVALID;
    wire        RREADY;

    dot_product_engine dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .cmd_valid_i      (cmd_valid_i),
        .cmd_ready_o      (cmd_ready_o),
        .cmd_lhs_addr_i   (cmd_lhs_addr_i),
        .cmd_rhs_addr_i   (cmd_rhs_addr_i),
        .cmd_k_i          (cmd_k_i),
        .cmd_lhs_offset_i (cmd_lhs_offset_i),
        .cmd_rhs_offset_i (cmd_rhs_offset_i),
        .busy_o           (busy_o),
        .rsp_valid_o      (rsp_valid_o),
        .rsp_result_o     (rsp_result_o),
        .rsp_err_o        (rsp_err_o),
        .M_AXI_ARADDR     (ARADDR),
        .M_AXI_ARLEN      (ARLEN),
        .M_AXI_ARVALID    (ARVALID),
        .M_AXI_ARREADY    (ARREADY),
        .M_AXI_RDATA      (RDATA),
        .M_AXI_RRESP      (RRESP),
        .M_AXI_RLAST      (RLAST),
        .M_AXI_RVALID     (RVALID),
        .M_AXI_RREADY     (RREADY)
    );

    always #5 clk = ~clk;

    integer seed;
    integer failures;

    // ---------------- 模擬 DDR ----------------
    // LHS 放在 0x8xxx_xxxx、RHS 放在 0x9xxx_xxxx，用 address bit 28 區分。
    // pattern 0：由 address hash 出隨機 bytes
    // pattern 1：LHS 全 0x80、RHS 全 0x7F（配合 offset 做出最負的結果）
    // pattern 2：LHS、RHS 全 0x7F（配合 offset 做出最正的結果）
    integer     pattern;
    reg  [31:0] salt;

    function [31:0] word_at;
        input [31:0] a;
        begin
            case (pattern)
                1:       word_at = a[28] ? 32'h7F7F_7F7F : 32'h8080_8080;
                2:       word_at = 32'h7F7F_7F7F;
                default: word_at = ({a[31:2], 2'b00} * 32'h9E37_79B1) ^ salt;
            endcase
        end
    endfunction

    function signed [7:0] byte_at;
        input [31:0] a;
        reg   [31:0] w;
        begin
            w = word_at({a[31:2], 2'b00});
            byte_at = w[8*a[1:0] +: 8];
        end
    endfunction

    function signed [31:0] ref_dot;
        input [31:0]        lhs;
        input [31:0]        rhs;
        input integer       k;
        input signed [8:0]  lo;
        input signed [8:0]  ro;
        integer i;
        reg signed [31:0] acc;
        begin
            acc = 0;
            for (i = 0; i < k; i = i + 1)
                acc = acc + (byte_at(lhs + i) + lo) * (byte_at(rhs + i) + ro);
            ref_dot = acc;
        end
    endfunction

    // ---------------- AXI slave model ----------------
    integer     stall_mode;     // 0：全速，1：ARREADY / RVALID 隨機
    integer     fault_region;   // -1：不注入；0：LHS 區域；1：RHS 區域
    integer     fault_pos;      // 該區域第幾個 beat 回 SLVERR

    reg         s_active;
    reg  [31:0] s_addr;
    integer     s_len;
    integer     s_idx;
    integer     s_latency;
    integer     region_beats [0:1];
    integer     ar_count;
    reg         RREADY_sampled;

    always @(posedge clk) RREADY_sampled <= RREADY;

    always @(posedge clk) begin
        if (rst_n) begin
            if (ARVALID && s_active) begin
                $display("FAIL t=%0t: ARVALID while a burst is outstanding", $time);
                failures = failures + 1;
            end
            if (ARVALID && ARREADY) begin
                if ({20'd0, ARADDR[11:0]} + 4 * (ARLEN + 1) > 4096) begin
                    $display("FAIL t=%0t: burst crosses 4 KiB", $time);
                    failures = failures + 1;
                end
                ar_count  = ar_count + 1;
                s_active  = 1'b1;
                s_addr    = ARADDR;
                s_len     = ARLEN + 1;
                s_idx     = 0;
                s_latency = stall_mode ? ($random(seed) & 15) : 2;
            end
            if (RVALID && RREADY) begin
                region_beats[s_addr[28]] = region_beats[s_addr[28]] + 1;
                s_idx = s_idx + 1;
                if (RLAST)
                    s_active = 1'b0;
            end
        end
    end

    always @(negedge clk) begin
        if (rst_n) begin
            ARREADY = !s_active && (stall_mode ? ($random(seed) & 1) : 1'b1);

            // RVALID 拉高後保持到 handshake
            if (!(RVALID && !RREADY_sampled)) begin
                if (s_active && s_idx < s_len) begin
                    if (s_latency > 0) begin
                        s_latency = s_latency - 1;
                        RVALID    = 1'b0;
                    end else begin
                        RVALID = stall_mode ? (($random(seed) & 3) != 0) : 1'b1;
                    end
                end else begin
                    RVALID = 1'b0;
                end
                RDATA = word_at(s_addr + 4 * s_idx);
                RLAST = (s_idx == s_len - 1);
                RRESP = (fault_region == s_addr[28] && region_beats[s_addr[28]] == fault_pos)
                        ? 2'b10 : 2'b00;
            end
        end
    end

    // ---------------- command / response monitor ----------------
    integer             sent;
    integer             accepted;
    integer             responded;
    reg signed [31:0]   exp_result [0:7];
    reg [1:0]           exp_err    [0:7];
    integer             exp_ar_max [0:7];   // -1：不檢查；0：這筆不能有任何 AR
    integer             ar_at_accept [0:7];

    always @(posedge clk) begin
        if (rst_n) begin
            if (cmd_valid_i && cmd_ready_o) begin
                if (busy_o) begin
                    $display("FAIL t=%0t: command accepted while busy", $time);
                    failures = failures + 1;
                end
                ar_at_accept[accepted % 8] = ar_count;
                accepted = accepted + 1;
            end

            if (rsp_valid_o) begin
                if (responded >= accepted) begin
                    $display("FAIL t=%0t: response without command", $time);
                    failures = failures + 1;
                end else begin
                    if (rsp_err_o !== exp_err[responded % 8]) begin
                        $display("FAIL cmd %0d: err=%b expected %b", responded, rsp_err_o,
                                 exp_err[responded % 8]);
                        failures = failures + 1;
                    end else if (rsp_err_o == 2'b00 && rsp_result_o !== exp_result[responded % 8]) begin
                        $display("FAIL cmd %0d: result=%0d expected %0d", responded, rsp_result_o,
                                 exp_result[responded % 8]);
                        failures = failures + 1;
                    end
                    if (exp_ar_max[responded % 8] == 0 && ar_count != ar_at_accept[responded % 8]) begin
                        $display("FAIL cmd %0d: AXI request issued for illegal K", responded);
                        failures = failures + 1;
                    end
                end
                responded = responded + 1;
            end
        end
    end

    // 送出一筆 command，等它被接收（不等 response）。
    task send_cmd;
        input [31:0]        lhs;
        input [31:0]        rhs;
        input integer       k;
        input signed [8:0]  lo;
        input signed [8:0]  ro;
        input [1:0]         err;
        integer target;
        integer timeout;
        begin
            exp_err[sent % 8]    = err;
            exp_result[sent % 8] = (err == 2'b00) ? ref_dot(lhs, rhs, k, lo, ro) : 32'sd0;
            exp_ar_max[sent % 8] = (err == 2'b01) ? 0 : -1;
            sent   = sent + 1;
            target = accepted + 1;

            @(negedge clk);
            cmd_valid_i      = 1'b1;
            cmd_lhs_addr_i   = lhs;
            cmd_rhs_addr_i   = rhs;
            cmd_k_i          = k;
            cmd_lhs_offset_i = lo;
            cmd_rhs_offset_i = ro;

            timeout = 0;
            while (accepted < target && timeout < 20000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            cmd_valid_i = 1'b0;
            if (timeout >= 20000) begin
                $display("FAIL: command %0d never accepted", target - 1);
                failures = failures + 1;
            end
        end
    endtask

    task wait_all;
        integer timeout;
        begin
            timeout = 0;
            while (responded < sent && timeout < 20000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (timeout >= 20000) begin
                $display("FAIL: timeout waiting for response %0d", responded);
                failures = failures + 1;
                responded = sent;
            end
        end
    endtask

    task run_cmd;
        input [31:0]        lhs;
        input [31:0]        rhs;
        input integer       k;
        input signed [8:0]  lo;
        input signed [8:0]  ro;
        input [1:0]         err;
        begin
            region_beats[0] = 0;
            region_beats[1] = 0;
            send_cmd(lhs, rhs, k, lo, ro, err);
            wait_all;
        end
    endtask

    function integer k_list;
        input integer idx;
        begin
            case (idx)
                0: k_list = 1;
                1: k_list = 3;
                2: k_list = 4;
                3: k_list = 5;
                4: k_list = 64;
                5: k_list = 125;
                6: k_list = 512;
                default: k_list = 2048;
            endcase
        end
    endfunction

    integer k_idx;
    integer lo_idx;
    integer ro_idx;
    integer m;
    reg signed [8:0] lo;
    reg signed [8:0] ro;

    initial begin
        clk              = 1'b0;
        rst_n            = 1'b0;
        cmd_valid_i      = 1'b0;
        cmd_lhs_addr_i   = 32'd0;
        cmd_rhs_addr_i   = 32'd0;
        cmd_k_i          = 12'd0;
        cmd_lhs_offset_i = 9'sd0;
        cmd_rhs_offset_i = 9'sd0;
        ARREADY          = 1'b0;
        RVALID           = 1'b0;
        RDATA            = 32'd0;
        RRESP            = 2'b00;
        RLAST            = 1'b0;
        s_active         = 1'b0;
        s_idx            = 0;
        s_len            = 0;
        s_latency        = 0;
        s_addr           = 32'd0;
        region_beats[0]  = 0;
        region_beats[1]  = 0;
        ar_count         = 0;
        seed             = 32'h5EED_1234;
        failures         = 0;
        sent             = 0;
        accepted         = 0;
        responded        = 0;
        pattern          = 0;
        salt             = 32'h1357_9BDF;
        stall_mode       = 0;
        fault_region     = -1;
        fault_pos        = 0;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // 1. K × lhs_addr[1:0] × rhs_addr[1:0]，offset 隨機（偶數次用 FC 的 rhs_offset = 0），全速與隨機 stall 各一輪
        for (m = 0; m < 2; m = m + 1) begin
            stall_mode = m;
            for (k_idx = 0; k_idx < 8; k_idx = k_idx + 1)
                for (lo_idx = 0; lo_idx < 4; lo_idx = lo_idx + 1)
                    for (ro_idx = 0; ro_idx < 4; ro_idx = ro_idx + 1) begin
                        salt = $random(seed);
                        lo   = ($random(seed) % 128) + 1;              // -126..128
                        ro   = ((lo_idx + ro_idx) % 2 == 0) ? 9'sd0 : (($random(seed) % 128) + 1);
                        run_cmd(32'h8000_1000 + 32 * k_idx + lo_idx,
                                32'h9000_2000 + 32 * k_idx + ro_idx,
                                k_list(k_idx), lo, ro, 2'b00);
                    end
        end

        // 2. 跨 4 KiB、需要拆 3 個 bursts 的位址
        stall_mode = 1;
        salt = $random(seed);
        run_cmd(32'h8000_0FF3, 32'h9000_0FFD, 2048, 9'sd5, -9'sd3, 2'b00);
        run_cmd(32'h8000_2C01, 32'h9000_3FFF, 2048, -9'sd127, 9'sd128, 2'b00);
        run_cmd(32'h8000_0FFF, 32'h9000_0FFE, 2, 9'sd1, 9'sd1, 2'b00);

        // 3. 數值極端：INT32 accumulator 的最大與最小值（不能 overflow）
        stall_mode = 0;
        pattern = 1;   // (0x80 - 127) * (0x7F + 128) = -255 * 255
        run_cmd(32'h8000_1003, 32'h9000_1001, 2048, -9'sd127, 9'sd128, 2'b00);
        pattern = 2;   // (0x7F + 128) * (0x7F + 128) = 255 * 255
        run_cmd(32'h8000_1000, 32'h9000_1002, 2048, 9'sd128, 9'sd128, 2'b00);
        pattern = 0;

        // 4. 不合法的 K：回 err=01，而且完全沒有 AR
        run_cmd(32'h8000_1000, 32'h9000_1000, 0,    9'sd0, 9'sd0, 2'b01);
        run_cmd(32'h8000_1000, 32'h9000_1000, 2049, 9'sd0, 9'sd0, 2'b01);
        run_cmd(32'h8000_1000, 32'h9000_1000, 4095, 9'sd0, 9'sd0, 2'b01);

        // 5. AXI error：LHS phase 與 RHS phase 各在開頭、中間、最後一個 beat 回 SLVERR，
        //    每次之後馬上跑一筆正常 command，確認沒有殘留狀態。
        for (m = 0; m < 2; m = m + 1) begin
            stall_mode = m;
            for (lo_idx = 0; lo_idx < 2; lo_idx = lo_idx + 1)
                for (ro_idx = 0; ro_idx < 3; ro_idx = ro_idx + 1) begin
                    fault_region = lo_idx;
                    fault_pos    = (ro_idx == 0) ? 0 : (ro_idx == 1) ? 200 : 512;
                    run_cmd(32'h8000_0FF3, 32'h9000_0FF3, 2048, 9'sd3, 9'sd7, 2'b10);
                    fault_region = -1;
                    salt = $random(seed);
                    run_cmd(32'h8000_1102, 32'h9000_1201, 125, -9'sd20, 9'sd0, 2'b00);
                end
        end

        // 6. 背靠背：前一筆還在算時就把下一筆的 cmd_valid 拉高，要等回 IDLE 才被接收。
        stall_mode = 1;
        salt = $random(seed);
        region_beats[0] = 0;
        region_beats[1] = 0;
        send_cmd(32'h8000_1001, 32'h9000_1003, 512, 9'sd10, -9'sd10, 2'b00);
        send_cmd(32'h8000_1203, 32'h9000_1302, 64,  -9'sd5,  9'sd0,  2'b00);
        send_cmd(32'h8000_1400, 32'h9000_1500, 0,   9'sd0,   9'sd0,  2'b01);
        send_cmd(32'h8000_1602, 32'h9000_1701, 125, 9'sd128, 9'sd1,  2'b00);
        wait_all;

        if (failures == 0)
            $display("PASS (%0d commands)", responded);
        else
            $display("FAIL: %0d errors in %0d commands", failures, responded);

        $finish;
    end

endmodule
