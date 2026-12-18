`timescale 1ns / 1ps

module axi_read_engine_tb;

    reg         clk;
    reg         rst_n;
    reg         start_i;
    reg  [31:0] addr_i;
    reg  [17:0] k_i;
    wire        busy_o;
    wire        done_o;
    wire        err_o;
    wire        beat_valid_o;
    reg         beat_ready_i;
    wire [31:0] beat_data_o;

    wire [31:0] ARADDR;
    wire [ 7:0] ARLEN;
    wire        ARVALID;
    reg         ARREADY;
    reg  [31:0] RDATA;
    reg  [ 1:0] RRESP;
    reg         RLAST;
    reg         RVALID;
    wire        RREADY;

    axi_read_engine dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (start_i),
        .addr_i        (addr_i),
        .k_i           (k_i),
        .busy_o        (busy_o),
        .done_o        (done_o),
        .err_o         (err_o),
        .beat_valid_o  (beat_valid_o),
        .beat_ready_i  (beat_ready_i),
        .beat_data_o   (beat_data_o),
        .M_AXI_ARADDR  (ARADDR),
        .M_AXI_ARLEN   (ARLEN),
        .M_AXI_ARVALID (ARVALID),
        .M_AXI_ARREADY (ARREADY),
        .M_AXI_RDATA   (RDATA),
        .M_AXI_RRESP   (RRESP),
        .M_AXI_RLAST   (RLAST),
        .M_AXI_RVALID  (RVALID),
        .M_AXI_RREADY  (RREADY)
    );

    always #5 clk = ~clk;

    localparam FAULT_NONE    = 0;
    localparam FAULT_SLVERR  = 1;   // 第 fault_pos 個 beat 回 SLVERR，RLAST 照常
    localparam FAULT_EARLY   = 2;   // 第 fault_pos 個 beat 提早給 RLAST，burst 就此結束
    localparam FAULT_MISSING = 3;   // 第 fault_pos 個 burst 的最後一個 beat 沒有 RLAST，之後多送 2 個 beats

    integer seed;
    integer failures;
    integer runs;

    // 這次 run 的設定
    integer     mode;           // bit0: ARREADY 隨機, bit1: RVALID 隨機, bit2: beat_ready 隨機
    integer     slave_depth;    // 1 或 4（同時可接受的 outstanding AR 數）
    integer     fault_type;
    integer     fault_pos;
    reg  [31:0] salt;
    reg  [31:0] base_aligned;
    integer     exp_B;

    // 模擬 DDR：每個 aligned word 的內容由 address 算出來，不需要大 array。
    function [31:0] word_at;
        input [31:0] a;
        begin
            word_at = (a * 32'h9E37_79B1) ^ salt;
        end
    endfunction

    // ---------------- AXI slave model 狀態（支援 1–4 outstanding bursts） ----------------
    reg  [31:0] q_addr     [0:7];
    integer     q_len      [0:7];
    integer     q_phys_len [0:7];
    integer     q_burst_no [0:7];
    integer     q_latency  [0:7];
    integer     q_wr;
    integer     q_rd;
    integer     q_cnt;
    integer     s_idx;          // 隊頭 burst 已送出的 beats
    integer     s_ar_no;        // 已接受的 AR 編號
    integer     s_gidx;         // 已送出的總 beats
    integer     max_out_seen;   // 本次測試看到的最大同時在途 burst 數
    integer     zero_bubble_cnt;// 相鄰兩個 burst 之間 0-bubble 銜接次數
    reg         prev_r_last;

    // ---------------- monitor 狀態 ----------------
    reg         run_active;
    reg         started;
    reg  [31:0] exp_next_addr;
    integer     beats_req;
    integer     beats_out;
    integer     done_cnt;
    reg         done_err;
    reg         fault_seen;     // 已經收下一個錯誤 beat
    integer     first_fault_gidx;
    integer     burst_cnt;
    integer     burst_len_log [0:7];
    reg         ar_stall_prev;
    reg  [31:0] ar_stall_addr;
    reg  [ 7:0] ar_stall_len;
    reg         r_stall_prev;
    reg  [31:0] r_stall_data;
    reg         r_stall_last;
    reg  [ 1:0] r_stall_resp;

    reg         cur_faulty;

    // negedge 判斷「上一個 posedge 有沒有 R handshake」用
    reg         RREADY_sampled;
    always @(posedge clk) RREADY_sampled <= RREADY;

    task fail;
        input [8*64-1:0] msg;
        begin
            $display("FAIL [base=%h K=%0d mode=%0d depth=%0d fault=%0d@%0d t=%0t]: %0s",
                     base_aligned, k_i, mode, slave_depth, fault_type, fault_pos, $time, msg);
            failures = failures + 1;
        end
    endtask

    // 目前 slave 準備送的 beat 是否為注入錯誤的 beat
    function beat_is_faulty;
        input integer dummy;
        integer head;
        begin
            head = q_rd & 7;
            beat_is_faulty = 1'b0;
            if (q_cnt > 0) begin
                if (fault_type == FAULT_SLVERR && s_gidx == fault_pos)
                    beat_is_faulty = 1'b1;
                if (fault_type == FAULT_EARLY && s_gidx == fault_pos)
                    beat_is_faulty = 1'b1;
                if (fault_type == FAULT_MISSING && q_burst_no[head] == fault_pos && s_idx == q_len[head] - 1)
                    beat_is_faulty = 1'b1;
            end
        end
    endfunction

    // ---------------- posedge：取樣 handshake、更新 slave 狀態、檢查 ----------------
    integer tail;
    integer head;
    always @(posedge clk) begin
        if (rst_n && run_active) begin
            if (start_i && !busy_o)
                started = 1'b1;
            else if (started && done_cnt == 0 && !busy_o)
                fail("busy_o dropped before done_o");

            // ----- AR channel -----
            if (ar_stall_prev && (!ARVALID || ARADDR !== ar_stall_addr || ARLEN !== ar_stall_len))
                fail("AR changed while waiting for ARREADY");

            if (ARVALID && !ar_stall_prev && fault_seen)
                fail("new ARVALID launched after an error");

            if (ARVALID && ARREADY) begin
                if (ARADDR[1:0] != 2'b00)
                    fail("ARADDR not aligned");
                if ({20'd0, ARADDR[11:0]} + 4 * (ARLEN + 1) > 4096)
                    fail("burst crosses 4 KiB boundary");
                if (ARADDR !== exp_next_addr)
                    fail("ARADDR not contiguous");
                beats_req = beats_req + ARLEN + 1;
                if (beats_req > exp_B)
                    fail("requested more than B beats");
                if (burst_cnt < 8)
                    burst_len_log[burst_cnt] = ARLEN + 1;
                burst_cnt     = burst_cnt + 1;
                exp_next_addr = ARADDR + 4 * (ARLEN + 1);

                tail = q_wr & 7;
                q_addr[tail]     = ARADDR;
                q_len[tail]      = ARLEN + 1;
                q_phys_len[tail] = (fault_type == FAULT_MISSING && s_ar_no == fault_pos)
                                   ? (ARLEN + 3) : (ARLEN + 1);
                q_burst_no[tail] = s_ar_no;
                q_latency[tail]  = (mode & 2) ? ($unsigned($random(seed)) & 7) :
                                   ((slave_depth > 1) ? 4 : 0);
                q_wr    = q_wr + 1;
                q_cnt   = q_cnt + 1;
                s_ar_no = s_ar_no + 1;
                if (q_cnt > 4)
                    fail("exceeded MAX_OUT=4 outstanding bursts");
                if (q_cnt > max_out_seen)
                    max_out_seen = q_cnt;
            end
            ar_stall_prev = ARVALID && !ARREADY;
            ar_stall_addr = ARADDR;
            ar_stall_len  = ARLEN;

            // ----- R channel -----
            if (r_stall_prev && (!RVALID || RDATA !== r_stall_data || RLAST !== r_stall_last
                                 || RRESP !== r_stall_resp))
                fail("slave model bug: R changed while stalled");

            if (fault_seen && RVALID && !RREADY)
                fail("RREADY low while draining after fault");

            if (beat_valid_o && !RVALID)
                fail("beat_valid_o without RVALID");
            if (beat_valid_o && (cur_faulty || fault_seen))
                fail("faulty beat forwarded downstream");

            if (beat_valid_o && beat_ready_i) begin
                if (!RREADY)
                    fail("beat handshake without R handshake");
                if (beat_data_o !== word_at(base_aligned + 4 * beats_out))
                    fail("beat data mismatch");
                beats_out = beats_out + 1;
            end

            if (RVALID && RREADY) begin
                if (prev_r_last && s_idx == 0)
                    zero_bubble_cnt = zero_bubble_cnt + 1;
                prev_r_last = RLAST;

                if (!fault_seen && !cur_faulty && !(beat_valid_o && beat_ready_i))
                    fail("good beat consumed but not forwarded");
                if (cur_faulty && !fault_seen) begin
                    fault_seen       = 1'b1;
                    first_fault_gidx = s_gidx;
                end

                s_idx  = s_idx + 1;
                s_gidx = s_gidx + 1;
                if (RLAST) begin
                    q_rd  = q_rd + 1;
                    q_cnt = q_cnt - 1;
                    s_idx = 0;
                end
            end else begin
                prev_r_last = 1'b0;
            end
            r_stall_prev = RVALID && !RREADY;
            r_stall_data = RDATA;
            r_stall_last = RLAST;
            r_stall_resp = RRESP;

            // ----- done -----
            if (done_o) begin
                done_cnt = done_cnt + 1;
                done_err = err_o;
                if (done_cnt > 1)
                    fail("done_o pulsed more than once");
                if (q_cnt != 0 || ARVALID)
                    fail("done_o while a burst or AR is still outstanding");
            end
        end
    end

    // ---------------- negedge：slave 與下游 ready 的 drive ----------------
    integer k_i_loop;
    always @(negedge clk) begin
        if (rst_n && run_active) begin
            ARREADY = (q_cnt < slave_depth) && ((mode & 1) ? ($random(seed) & 1) : 1'b1);

            // 每個在途 burst 各自的 latency 獨立倒數（模擬 pipelined DDR）
            for (k_i_loop = 0; k_i_loop < q_cnt; k_i_loop = k_i_loop + 1) begin
                if (q_latency[(q_rd + k_i_loop) & 7] > 0)
                    q_latency[(q_rd + k_i_loop) & 7] = q_latency[(q_rd + k_i_loop) & 7] - 1;
            end

            // R：RVALID 拉高後要保持到 handshake（AXI 規則）。
            if (!(RVALID && !RREADY_sampled)) begin
                head = q_rd & 7;
                if (q_cnt > 0 && s_idx < q_phys_len[head]) begin
                    if (q_latency[head] > 0) begin
                        RVALID = 1'b0;
                    end else begin
                        RVALID = (mode & 2) ? (($random(seed) & 3) != 0) : 1'b1;
                    end
                end else begin
                    RVALID = 1'b0;
                end

                cur_faulty = beat_is_faulty(0);
                if (q_cnt > 0) begin
                    RDATA = word_at(q_addr[head] + 4 * s_idx);
                    RRESP = (fault_type == FAULT_SLVERR && cur_faulty) ? 2'b10 : 2'b00;
                    if (fault_type == FAULT_EARLY && cur_faulty)
                        RLAST = 1'b1;
                    else
                        RLAST = (s_idx == q_phys_len[head] - 1);
                end else begin
                    RDATA = 32'd0;
                    RRESP = 2'b00;
                    RLAST = 1'b0;
                end
            end

            beat_ready_i = (mode & 4) ? ($random(seed) & 1) : 1'b1;
        end
    end

    task run_case;
        input [31:0] addr;
        input integer k;
        input integer run_mode;
        input integer depth;
        input integer ftype;
        input integer fpos;
        integer timeout;
        integer exp_beats_out;
        begin
            @(negedge clk);
            run_active   = 1'b0;
            mode         = run_mode;
            slave_depth  = depth;
            fault_type   = ftype;
            fault_pos    = fpos;
            salt         = $random(seed);
            base_aligned = {addr[31:2], 2'b00};
            exp_B        = (addr[1:0] + k + 3) / 4;

            q_wr       = 0;
            q_rd       = 0;
            q_cnt      = 0;
            s_idx      = 0;
            s_ar_no    = 0;
            s_gidx     = 0;
            prev_r_last = 1'b0;
            started          = 1'b0;
            exp_next_addr    = base_aligned;
            beats_req        = 0;
            beats_out        = 0;
            done_cnt         = 0;
            done_err         = 1'b0;
            fault_seen       = 1'b0;
            first_fault_gidx = -1;
            burst_cnt        = 0;
            ar_stall_prev    = 1'b0;
            r_stall_prev     = 1'b0;
            cur_faulty       = 1'b0;
            RVALID           = 1'b0;
            ARREADY          = 1'b0;

            start_i    = 1'b1;
            addr_i     = addr;
            k_i        = k;
            run_active = 1'b1;
            @(negedge clk);
            start_i = 1'b0;

            timeout = 0;
            while (done_cnt == 0 && timeout < 400000) begin
                // 讀取中途再送一次 start，busy 時必須被忽略。
                if (timeout == 3 && busy_o) begin
                    start_i = 1'b1;
                    addr_i  = 32'hBAD0_0000;
                    k_i     = 18'd17;
                end else begin
                    start_i = 1'b0;
                end
                @(negedge clk);
                timeout = timeout + 1;
            end
            start_i = 1'b0;

            // done 之後再看幾個 cycle，不能有新的 AR 或第二次 done。
            repeat (6) @(negedge clk);

            if (timeout >= 400000)
                fail("timeout waiting for done_o");

            if (ftype == FAULT_NONE) begin
                if (done_err)
                    fail("err_o set on a clean run");
                if (beats_out != exp_B)
                    fail("did not forward exactly B beats");
                if (beats_req != exp_B)
                    fail("did not request exactly B beats");
            end else begin
                if (!done_err)
                    fail("err_o not set after fault");
                exp_beats_out = first_fault_gidx;
                if (!fault_seen)
                    fail("fault was never delivered");
                else if (beats_out != exp_beats_out)
                    fail("wrong number of beats forwarded before fault");
            end

            run_active = 1'b0;
            runs = runs + 1;
        end
    endtask

    function integer k_list;
        input integer idx;
        begin
            case (idx)
                0:  k_list = 1;
                1:  k_list = 2;
                2:  k_list = 4;
                3:  k_list = 5;
                4:  k_list = 63;
                5:  k_list = 64;
                6:  k_list = 125;
                7:  k_list = 512;
                8:  k_list = 1021;
                9:  k_list = 1024;
                10: k_list = 2048;
                11: k_list = 4096;        // v1 GEMV 的 A 最多 1024 words
                12: k_list = 16384;
                13: k_list = 65532;
                14: k_list = 65536;       // v2 的 A tile 最多 64 KB
                15: k_list = 131068;
                default: k_list = 131072; // v3 Opt D 的 A tile 最多 128 KB
            endcase
        end
    endfunction

    // 不同 4 KiB 位置：遠離 boundary、剩 1 beat、剩 4 beats、剛好 256 beats
    function [31:0] base_list;
        input integer idx;
        begin
            case (idx)
                0:  base_list = 32'h8000_2100;
                1:  base_list = 32'h8000_2FFC;
                2:  base_list = 32'h8000_2FF0;
                default: base_list = 32'h8000_2C00;
            endcase
        end
    endfunction

    integer b_idx;
    integer k_idx;
    integer off;
    integer m;
    integer d;

    initial begin
        clk             = 1'b0;
        rst_n           = 1'b0;
        start_i         = 1'b0;
        addr_i          = 32'd0;
        k_i             = 18'd0;
        beat_ready_i    = 1'b1;
        ARREADY         = 1'b0;
        RVALID          = 1'b0;
        RDATA           = 32'd0;
        RRESP           = 2'b00;
        RLAST           = 1'b0;
        run_active      = 1'b0;
        seed            = 32'h0BAD_F00D;
        failures        = 0;
        runs            = 0;
        max_out_seen    = 0;
        zero_bubble_cnt = 0;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // 同時測 slave_depth = 1（相容舊 slave）與 slave_depth = 4（4-outstanding pipelined DDR）
        for (d = 0; d < 2; d = d + 1) begin
            // 1. 正常讀取：4 種 4 KiB 位置 × 4 種 offset × 17 種 K × 全速 / 全隨機
            for (m = 0; m < 2; m = m + 1)
                for (b_idx = 0; b_idx < 4; b_idx = b_idx + 1)
                    for (k_idx = 0; k_idx < 17; k_idx = k_idx + 1)
                        for (off = 0; off < 4; off = off + 1)
                            run_case(base_list(b_idx) + off, k_list(k_idx), (m == 0) ? 0 : 7,
                                     (d == 0) ? 1 : 4, FAULT_NONE, 0);

            // 其餘 mode 組合各跑一輪最長的情況
            for (m = 1; m < 7; m = m + 1)
                run_case(32'h8000_2FF3, 2048, m, (d == 0) ? 1 : 4, FAULT_NONE, 0);

            // 2. 筆記裡的例子：0x0FF3、K=2048 → 4 + 256 + 253 beats
            run_case(32'h0000_0FF3, 2048, 0, (d == 0) ? 1 : 4, FAULT_NONE, 0);
            if (burst_cnt != 3 || burst_len_log[0] != 4 || burst_len_log[1] != 256
                || burst_len_log[2] != 253) begin
                $display("FAIL: 0x0FF3/K=2048 split = %0d bursts (%0d, %0d, %0d), expected 4/256/253",
                         burst_cnt, burst_len_log[0], burst_len_log[1], burst_len_log[2]);
                failures = failures + 1;
            end

            // 3. 錯誤注入：K=2048、offset=3，會拆成 4 + 256 + 253 三個 bursts
            for (m = 0; m < 2; m = m + 1) begin
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_SLVERR,  0);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_SLVERR,  3);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_SLVERR, 100);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_SLVERR, 512);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_EARLY,   1);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_EARLY, 300);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_MISSING, 0);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_MISSING, 1);
                run_case(32'h8000_2FF3, 2048, m * 7, (d == 0) ? 1 : 4, FAULT_MISSING, 2);
                // 錯誤之後馬上一筆正常讀取，確認沒有殘留狀態
                run_case(32'h8000_2101, 125, m * 7, (d == 0) ? 1 : 4, FAULT_NONE, 0);
            end

            // 4. 128 KB 的長 stream：中間的 burst 出錯，以及最後一個 burst 缺 RLAST
            for (m = 0; m < 2; m = m + 1) begin
                run_case(32'h8000_0000, 131072, m * 7, (d == 0) ? 1 : 4, FAULT_SLVERR, 30000);
                run_case(32'h8000_0000, 131072, m * 7, (d == 0) ? 1 : 4, FAULT_MISSING, 127);
                run_case(32'h8000_0000, 131072, m * 7, (d == 0) ? 1 : 4, FAULT_NONE, 0);
            end
        end

        if (max_out_seen != 4 || zero_bubble_cnt == 0) begin
            $display("FAIL: expected 4 outstanding & zero-bubble transitions (max_out=%0d, zb=%0d)",
                     max_out_seen, zero_bubble_cnt);
            failures = failures + 1;
        end

        if (failures == 0)
            $display("PASS (%0d runs, max_out=%0d, zero_bubble=%0d)", runs, max_out_seen, zero_bubble_cnt);
        else
            $display("FAIL: %0d errors in %0d runs", failures, runs);

        $finish;
    end

endmodule
