`timescale 1ns / 1ps

// axi_write_engine：長度 1–1024 words、起點靠近 4 KiB boundary，檢查 burst 拆法
// （≤ 256 beats、不跨 4 KiB）、WLAST、寫進 memory 的內容、done/err，以及 BRESP 錯誤後不再發 AW。
// 資料來源用 valid/ready，valid 隨機拉高，拉高後保持到 ready（和 AXI 一樣）。
module axi_write_engine_tb;

    reg         clk;
    reg         rst_n;
    reg         start_i;
    reg  [31:0] addr_i;
    reg  [10:0] len_i;
    wire        busy_o;
    wire        done_o;
    wire        err_o;
    reg         wdata_valid_i;
    reg  [31:0] wdata_i;
    wire        wdata_ready_o;

    wire [31:0] AWADDR;
    wire [ 7:0] AWLEN;
    wire        AWVALID;
    reg         AWREADY;
    wire [31:0] WDATA;
    wire        WLAST;
    wire        WVALID;
    reg         WREADY;
    reg  [ 1:0] BRESP;
    reg         BVALID;
    wire        BREADY;

    axi_write_engine dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (start_i),
        .addr_i        (addr_i),
        .len_i         (len_i),
        .busy_o        (busy_o),
        .done_o        (done_o),
        .err_o         (err_o),
        .wdata_valid_i (wdata_valid_i),
        .wdata_i       (wdata_i),
        .wdata_ready_o (wdata_ready_o),
        .M_AXI_AWADDR  (AWADDR),
        .M_AXI_AWLEN   (AWLEN),
        .M_AXI_AWVALID (AWVALID),
        .M_AXI_AWREADY (AWREADY),
        .M_AXI_WDATA   (WDATA),
        .M_AXI_WLAST   (WLAST),
        .M_AXI_WVALID  (WVALID),
        .M_AXI_WREADY  (WREADY),
        .M_AXI_BRESP   (BRESP),
        .M_AXI_BVALID  (BVALID),
        .M_AXI_BREADY  (BREADY)
    );

    always #5 clk = ~clk;

    localparam MEM_WORDS = 4096;            // 16 KiB，從 address 0 開始

    integer seed;
    integer failures;
    integer stall_mode;
    integer slave_depth;                    // 1 或 4（同時可等待 B response 的 burst 數）
    integer fault_burst;                    // 第幾個 B response 回 SLVERR，-1 = 不注入
    reg [31:0] mem [0:MEM_WORDS-1];

    function [31:0] pattern;
        input integer n;
        begin
            pattern = (n * 32'h9E37_79B1) ^ 32'h5A5A_0F0F;
        end
    endfunction

    // ---------------- source：第 n 次 handshake 給 pattern(n) ----------------
    integer src_n;
    always @(posedge clk)
        if (wdata_valid_i && wdata_ready_o)
            src_n = src_n + 1;

    // 資料只由 src_n 決定，src_n 只在 handshake 時改變，所以 valid 拉著的時候資料一定不變。
    always @(negedge clk) begin
        if (!(wdata_valid_i && !wdata_ready_o))         // 沒有被卡住才可以改 valid
            wdata_valid_i = stall_mode ? (($random(seed) & 3) != 0) : 1'b1;
        wdata_i = pattern(src_n);
    end

    // ---------------- slave（支援 1–4 outstanding B responses） ----------------
    reg         w_active;
    reg  [31:0] w_addr;
    integer     w_len;
    integer     w_idx;
    integer     b_q_lat [0:7];
    integer     b_q_wr;
    integer     b_q_rd;
    integer     b_q_cnt;
    integer     b_cnt;
    integer     aw_cnt;
    integer     beats_total;
    integer     max_b_out;
    reg         fault_seen;
    reg         aw_stall_prev;
    reg  [31:0] aw_stall_addr;
    reg  [ 7:0] aw_stall_len;
    reg         BREADY_sampled;
    integer     burst_len [0:15];

    always @(posedge clk) BREADY_sampled <= BREADY;

    always @(posedge clk) begin
        if (rst_n) begin
            if (aw_stall_prev && (!AWVALID || AWADDR !== aw_stall_addr || AWLEN !== aw_stall_len)) begin
                $display("FAIL: AW changed while waiting for AWREADY"); failures = failures + 1;
            end
            if (AWVALID && !aw_stall_prev && fault_seen) begin
                $display("FAIL: new AWVALID launched after BRESP error"); failures = failures + 1;
            end
            if (AWVALID && AWREADY) begin
                if (w_active || b_q_cnt >= slave_depth) begin
                    $display("FAIL: AW while previous W open or B queue full"); failures = failures + 1;
                end
                if ({20'd0, AWADDR[11:0]} + 4 * (AWLEN + 1) > 4096) begin
                    $display("FAIL: burst at %h len %0d crosses 4 KiB", AWADDR, AWLEN + 1); failures = failures + 1;
                end
                if (aw_cnt < 16)
                    burst_len[aw_cnt] = AWLEN + 1;
                aw_cnt   = aw_cnt + 1;
                w_active = 1'b1;
                w_addr   = AWADDR;
                w_len    = AWLEN + 1;
                w_idx    = 0;
            end
            aw_stall_prev = AWVALID && !AWREADY;
            aw_stall_addr = AWADDR;
            aw_stall_len  = AWLEN;

            if (WVALID && WREADY) begin
                if (!w_active) begin
                    $display("FAIL: W without open burst"); failures = failures + 1;
                end
                if (WLAST != (w_idx == w_len - 1)) begin
                    $display("FAIL: WLAST at beat %0d of %0d", w_idx, w_len); failures = failures + 1;
                end
                mem[(w_addr >> 2) + w_idx] = WDATA;
                beats_total = beats_total + 1;
                w_idx = w_idx + 1;
                if (WLAST) begin
                    w_active = 1'b0;
                    b_q_lat[b_q_wr & 7] = (slave_depth > 1) ?
                        (stall_mode ? (8 + ($unsigned($random(seed)) % 24)) : 32) :
                        (stall_mode ? ($unsigned($random(seed)) % 6) : 1);
                    b_q_wr  = b_q_wr + 1;
                    b_q_cnt = b_q_cnt + 1;
                    if (b_q_cnt > 4) begin
                        $display("FAIL: exceeded MAX_OUT=4 pending B"); failures = failures + 1;
                    end
                    if (b_q_cnt > max_b_out)
                        max_b_out = b_q_cnt;
                end
            end
            if (BVALID && BREADY) begin
                if (BRESP != 2'b00)
                    fault_seen = 1'b1;
                b_q_rd  = b_q_rd + 1;
                b_q_cnt = b_q_cnt - 1;
                b_cnt   = b_cnt + 1;
            end
        end
    end

    integer bi;
    always @(negedge clk) begin
        if (rst_n) begin
            AWREADY = !w_active && (b_q_cnt < slave_depth) && (stall_mode ? ($random(seed) & 1) : 1'b1);
            // stall mode 下 WREADY 不管有沒有 open burst 都隨機拉高（AXI 允許 slave 先收 W）；
            // engine 承諾 AW 之後才送 W，所以沒有 open burst 時發生 W handshake 就算錯。
            WREADY  = stall_mode ? (($random(seed) & 3) != 0) : w_active;
            for (bi = 0; bi < b_q_cnt; bi = bi + 1) begin
                if (b_q_lat[(b_q_rd + bi) & 7] > 0)
                    b_q_lat[(b_q_rd + bi) & 7] = b_q_lat[(b_q_rd + bi) & 7] - 1;
            end
            if (!(BVALID && !BREADY_sampled)) begin
                if (b_q_cnt > 0 && b_q_lat[b_q_rd & 7] == 0) begin
                    BVALID = 1'b1;
                end else begin
                    BVALID = 1'b0;
                end
                BRESP = (fault_burst >= 0 && b_cnt == fault_burst) ? 2'b10 : 2'b00;
            end
        end
    end

    integer done_cnt;
    always @(posedge clk)
        if (rst_n && done_o) begin
            done_cnt = done_cnt + 1;
            if (w_active || b_q_cnt != 0 || AWVALID) begin
                $display("FAIL: done_o while write or B response still pending");
                failures = failures + 1;
            end
        end

    // ---------------- 一次寫入 ----------------
    task run_case;
        input [31:0] addr;
        input integer len;
        input integer mode;
        input integer depth;
        input integer fault;
        integer i;
        integer timeout;
        integer exp_bursts;
        integer remaining;
        integer a;
        integer bl;
        integer to4k;
        begin
            stall_mode    = mode;
            slave_depth   = depth;
            fault_burst   = fault;
            for (i = 0; i < MEM_WORDS; i = i + 1)
                mem[i] = 32'hCCCC_CCCC;
            aw_cnt        = 0;
            b_cnt         = 0;
            b_q_wr        = 0;
            b_q_rd        = 0;
            b_q_cnt       = 0;
            beats_total   = 0;
            done_cnt      = 0;
            src_n         = 0;
            fault_seen    = 1'b0;
            aw_stall_prev = 1'b0;

            @(negedge clk);
            start_i = 1'b1;
            addr_i  = addr;
            len_i   = len;
            @(negedge clk);
            start_i = 1'b0;
            addr_i  = $random(seed);
            len_i   = $random(seed);

            timeout = 0;
            while (done_cnt == 0 && timeout < 20000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            repeat (3) @(negedge clk);
            if (done_cnt != 1 || busy_o) begin
                $display("FAIL addr=%h len=%0d depth=%0d: done pulses=%0d busy=%b", addr, len, depth, done_cnt, busy_o);
                failures = failures + 1;
            end

            // 預期的 burst 拆法
            exp_bursts = 0;
            remaining  = len;
            a          = addr;
            while (remaining > 0) begin
                bl   = remaining;
                if (bl > 256) bl = 256;
                to4k = (4096 - (a % 4096)) / 4;
                if (bl > to4k) bl = to4k;
                if (exp_bursts < 16 && (fault < 0 || exp_bursts < aw_cnt) && burst_len[exp_bursts] != bl) begin
                    $display("FAIL addr=%h len=%0d: burst %0d len %0d expected %0d", addr, len, exp_bursts, burst_len[exp_bursts], bl);
                    failures = failures + 1;
                end
                exp_bursts = exp_bursts + 1;
                remaining  = remaining - bl;
                a          = a + 4 * bl;
            end

            if (fault < 0) begin
                if (err_o || aw_cnt != exp_bursts || b_cnt != exp_bursts || beats_total != len) begin
                    $display("FAIL addr=%h len=%0d depth=%0d: err=%b aw=%0d b=%0d/%0d beats=%0d",
                             addr, len, depth, err_o, aw_cnt, b_cnt, exp_bursts, beats_total);
                    failures = failures + 1;
                end
                for (i = 0; i < len; i = i + 1)
                    if (mem[(addr >> 2) + i] !== pattern(i)) begin
                        $display("FAIL addr=%h len=%0d: word %0d = %h expected %h", addr, len, i, mem[(addr >> 2) + i], pattern(i));
                        failures = failures + 1;
                        i = len;
                    end
                if (mem[(addr >> 2) + len] !== 32'hCCCC_CCCC || ((addr >> 2) > 0 && mem[(addr >> 2) - 1] !== 32'hCCCC_CCCC)) begin
                    $display("FAIL addr=%h len=%0d: wrote outside the range", addr, len);
                    failures = failures + 1;
                end
            end else begin
                if (!err_o || aw_cnt != b_cnt || aw_cnt < fault + 1) begin
                    $display("FAIL addr=%h len=%0d depth=%0d fault@%0d: err=%b aw=%0d b=%0d",
                             addr, len, depth, fault, err_o, aw_cnt, b_cnt);
                    failures = failures + 1;
                end
            end
        end
    endtask

    integer m;
    integer d;
    integer t;
    integer runs;

    initial begin
        clk           = 1'b0;
        rst_n         = 1'b0;
        start_i       = 1'b0;
        addr_i        = 32'd0;
        len_i         = 11'd0;
        wdata_valid_i = 1'b0;
        wdata_i       = 32'd0;
        AWREADY       = 1'b0;
        WREADY        = 1'b0;
        BVALID        = 1'b0;
        BRESP         = 2'b00;
        w_active      = 1'b0;
        b_q_wr        = 0;
        b_q_rd        = 0;
        b_q_cnt       = 0;
        seed          = 32'h7777_1111;
        failures      = 0;
        stall_mode    = 0;
        slave_depth   = 1;
        fault_burst   = -1;
        src_n         = 0;
        runs          = 0;
        max_b_out     = 0;
        fault_seen    = 1'b0;
        aw_stall_prev = 1'b0;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        for (d = 0; d < 2; d = d + 1) begin
            for (m = 0; m < 2; m = m + 1) begin
                run_case(32'h0000_1000, 1,    m, (d == 0) ? 1 : 4, -1);
                run_case(32'h0000_1000, 256,  m, (d == 0) ? 1 : 4, -1);
                run_case(32'h0000_1000, 257,  m, (d == 0) ? 1 : 4, -1);
                run_case(32'h0000_1000, 1024, m, (d == 0) ? 1 : 4, -1);     // 4 × 256
                run_case(32'h0000_0FFC, 2,    m, (d == 0) ? 1 : 4, -1);     // 1 + 1
                run_case(32'h0000_0F00, 252,  m, (d == 0) ? 1 : 4, -1);     // 64 + 188
                run_case(32'h0000_0C04, 1024, m, (d == 0) ? 1 : 4, -1);     // 255 + 256 + 256 + 256 + 1
                run_case(32'h0000_1FE0, 1000, m, (d == 0) ? 1 : 4, -1);
                runs = runs + 8;
                for (t = 0; t < 40; t = t + 1) begin
                    run_case(32'h0000_0800 + 4 * ($unsigned($random(seed)) % 1024),
                             ($unsigned($random(seed)) % 1024) + 1, m, (d == 0) ? 1 : 4, -1);
                    runs = runs + 1;
                end
                // BRESP 錯誤：第 0、1、2 個 burst
                run_case(32'h0000_0C04, 1024, m, (d == 0) ? 1 : 4, 0);
                run_case(32'h0000_0C04, 1024, m, (d == 0) ? 1 : 4, 1);
                run_case(32'h0000_0C04, 1024, m, (d == 0) ? 1 : 4, 2);
                runs = runs + 3;
            end
        end

        if (max_b_out < 2) begin
            $display("FAIL: expected outstanding B responses >= 2, got %0d", max_b_out);
            failures = failures + 1;
        end

        if (failures == 0)
            $display("PASS (%0d runs, max_b_out=%0d)", runs, max_b_out);
        else
            $display("FAIL: %0d errors", failures);
        $finish;
    end

endmodule
