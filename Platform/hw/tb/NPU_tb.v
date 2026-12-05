`timescale 1ns / 1ps

// NPU top-level（software interface v1）：模擬 CPU 送 SET_A/B/C/MK、RUN，
// 用可讀可寫的 AXI4 memory model 跑完整的 GEMV，結果對照 npu_api.cc 的 C model 寫法。
// 同時檢查 CPU handshake（每個 NPU_start 剛好一次 NPU_done）與 AXI protocol。
module NPU_tb;

    reg         clk;
    reg         rst_n;
    reg  [31:0] rs1_i;
    reg  [31:0] rs2_i;
    wire [31:0] NPU_out;
    reg         NPU_start;
    wire        NPU_done;
    reg  [ 3:0] funct3_i;
    reg  [31:0] funct7_i;

    wire [31:0] AWADDR;
    wire [ 7:0] AWLEN;
    wire [ 2:0] AWSIZE;
    wire [ 1:0] AWBURST;
    wire        AWLOCK;
    wire [ 3:0] AWCACHE;
    wire [ 2:0] AWPROT;
    wire [ 3:0] AWQOS;
    wire [15:0] AWUSER;
    wire        AWVALID;
    reg         AWREADY;
    wire [31:0] WDATA;
    wire [ 3:0] WSTRB;
    wire        WLAST;
    wire        WVALID;
    reg         WREADY;
    reg  [ 1:0] BRESP;
    reg         BVALID;
    wire        BREADY;
    wire [31:0] ARADDR;
    wire [ 7:0] ARLEN;
    wire [ 2:0] ARSIZE;
    wire [ 1:0] ARBURST;
    wire        ARLOCK;
    wire [ 3:0] ARCACHE;
    wire [ 2:0] ARPROT;
    wire [ 3:0] ARQOS;
    wire [15:0] ARUSER;
    wire        ARVALID;
    reg         ARREADY;
    reg  [31:0] RDATA;
    reg  [ 1:0] RRESP;
    reg         RLAST;
    reg         RVALID;
    wire        RREADY;

    NPU dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .rs1_i         (rs1_i),
        .rs2_i         (rs2_i),
        .NPU_out       (NPU_out),
        .NPU_start     (NPU_start),
        .NPU_done      (NPU_done),
        .funct3_i      (funct3_i),
        .funct7_i      (funct7_i),
        .M_AXI_AWADDR  (AWADDR),
        .M_AXI_AWLEN   (AWLEN),
        .M_AXI_AWSIZE  (AWSIZE),
        .M_AXI_AWBURST (AWBURST),
        .M_AXI_AWLOCK  (AWLOCK),
        .M_AXI_AWCACHE (AWCACHE),
        .M_AXI_AWPROT  (AWPROT),
        .M_AXI_AWQOS   (AWQOS),
        .M_AXI_AWUSER  (AWUSER),
        .M_AXI_AWVALID (AWVALID),
        .M_AXI_AWREADY (AWREADY),
        .M_AXI_WDATA   (WDATA),
        .M_AXI_WSTRB   (WSTRB),
        .M_AXI_WLAST   (WLAST),
        .M_AXI_WVALID  (WVALID),
        .M_AXI_WREADY  (WREADY),
        .M_AXI_BRESP   (BRESP),
        .M_AXI_BVALID  (BVALID),
        .M_AXI_BREADY  (BREADY),
        .M_AXI_ARADDR  (ARADDR),
        .M_AXI_ARLEN   (ARLEN),
        .M_AXI_ARSIZE  (ARSIZE),
        .M_AXI_ARBURST (ARBURST),
        .M_AXI_ARLOCK  (ARLOCK),
        .M_AXI_ARCACHE (ARCACHE),
        .M_AXI_ARPROT  (ARPROT),
        .M_AXI_ARQOS   (ARQOS),
        .M_AXI_ARUSER  (ARUSER),
        .M_AXI_ARVALID (ARVALID),
        .M_AXI_ARREADY (ARREADY),
        .M_AXI_RID     (4'd0),
        .M_AXI_RDATA   (RDATA),
        .M_AXI_RRESP   (RRESP),
        .M_AXI_RLAST   (RLAST),
        .M_AXI_RVALID  (RVALID),
        .M_AXI_RREADY  (RREADY)
    );

    always #5 clk = ~clk;

    localparam F3_SET_A  = 4'd0;
    localparam F3_SET_B  = 4'd1;
    localparam F3_SET_C  = 4'd2;
    localparam F3_SET_MK = 4'd3;
    localparam F3_RUN    = 4'd4;

    localparam [31:0] BASE      = 32'h8000_0000;
    localparam        MEM_WORDS = 16384;          // 64 KiB

    integer seed;
    integer failures;
    integer ops;
    integer runs;

    // ---------------- memory ----------------
    reg [31:0] mem [0:MEM_WORDS-1];

    function in_range;
        input [31:0] a;
        begin
            in_range = (a >= BASE) && (a < BASE + 4 * MEM_WORDS);
        end
    endfunction

    function integer widx;
        input [31:0] a;
        begin
            widx = (a - BASE) >> 2;
        end
    endfunction

    // ---------------- AXI slave model ----------------
    integer stall_mode;
    integer fault_rd_pos;       // 這次 RUN 的第幾個 R beat 回 SLVERR，-1 = 不注入
    integer fault_wr_burst;     // 這次 RUN 的第幾個 B response 回 SLVERR，-1 = 不注入
    integer rd_beat_cnt;
    integer b_resp_cnt;
    integer ar_count;
    integer aw_count;
    integer w_count;
    reg     run_active;         // tb 正在等一個 RUN；這段期間以外不能有 AXI request

    // read side
    reg         r_active;
    reg  [31:0] r_addr;
    integer     r_len;
    integer     r_idx;
    integer     r_latency;
    reg         RREADY_sampled;

    // write side
    reg         w_active;
    reg  [31:0] w_addr;
    integer     w_len;
    integer     w_idx;
    reg         b_pending;
    reg         b_in_range;
    integer     b_latency;
    reg         BREADY_sampled;

    // VALID 拉高後到 READY 之前，訊號不能變
    reg         ar_wait;
    reg  [31:0] ar_addr_hold;
    reg  [ 7:0] ar_len_hold;
    reg         aw_wait;
    reg  [31:0] aw_addr_hold;
    reg  [ 7:0] aw_len_hold;
    reg         w_wait;
    reg  [31:0] w_data_hold;
    reg         w_last_hold;

    task proto_fail;
        input [8*64-1:0] msg;
        begin
            $display("FAIL t=%0t: AXI %0s", $time, msg);
            failures = failures + 1;
        end
    endtask

    always @(posedge clk) begin
        RREADY_sampled <= RREADY;
        BREADY_sampled <= BREADY;
    end

    always @(posedge clk) begin
        if (rst_n) begin
            // ---- stability ----
            if (ar_wait && !(ARVALID && ARADDR == ar_addr_hold && ARLEN == ar_len_hold))
                proto_fail("AR changed before ARREADY");
            if (aw_wait && !(AWVALID && AWADDR == aw_addr_hold && AWLEN == aw_len_hold))
                proto_fail("AW changed before AWREADY");
            if (w_wait && !(WVALID && WDATA == w_data_hold && WLAST == w_last_hold))
                proto_fail("W changed before WREADY");
            ar_wait      = ARVALID && !ARREADY;
            ar_addr_hold = ARADDR;
            ar_len_hold  = ARLEN;
            aw_wait      = AWVALID && !AWREADY;
            aw_addr_hold = AWADDR;
            aw_len_hold  = AWLEN;
            w_wait       = WVALID && !WREADY;
            w_data_hold  = WDATA;
            w_last_hold  = WLAST;

            if ((ARVALID || AWVALID || WVALID) && !run_active)
                proto_fail("request outside a RUN");

            // ---- AR ----
            if (ARVALID && ARREADY) begin
                ar_count = ar_count + 1;
                if (ARSIZE != 3'b010 || ARBURST != 2'b01)
                    proto_fail("ARSIZE/ARBURST");
                if ({20'd0, ARADDR[11:0]} + 4 * (ARLEN + 1) > 4096)
                    proto_fail("read burst crosses 4 KiB");
                if (ARADDR[1:0] != 2'b00)
                    proto_fail("unaligned ARADDR");
                r_active  = 1'b1;
                r_addr    = ARADDR;
                r_len     = ARLEN + 1;
                r_idx     = 0;
                r_latency = stall_mode ? ($unsigned($random(seed)) % 12) : 3;
            end
            if (RVALID && RREADY) begin
                rd_beat_cnt = rd_beat_cnt + 1;
                r_idx       = r_idx + 1;
                if (RLAST)
                    r_active = 1'b0;
            end

            // ---- AW / W / B ----
            if (AWVALID && AWREADY) begin
                aw_count = aw_count + 1;
                if (w_active || b_pending)
                    proto_fail("AW while previous write burst open");
                if (AWSIZE != 3'b010 || AWBURST != 2'b01)
                    proto_fail("AWSIZE/AWBURST");
                if ({20'd0, AWADDR[11:0]} + 4 * (AWLEN + 1) > 4096)
                    proto_fail("write burst crosses 4 KiB");
                if (AWADDR[1:0] != 2'b00)
                    proto_fail("unaligned AWADDR");
                w_active   = 1'b1;
                w_addr     = AWADDR;
                w_len      = AWLEN + 1;
                w_idx      = 0;
                b_in_range = 1'b1;
            end
            if (WVALID && WREADY) begin
                w_count = w_count + 1;
                if (!w_active)
                    proto_fail("W beat without an open burst");
                if (WSTRB != 4'b1111)
                    proto_fail("WSTRB");
                if (WLAST != (w_idx == w_len - 1))
                    proto_fail("WLAST position");
                if (in_range(w_addr + 4 * w_idx))
                    mem[widx(w_addr + 4 * w_idx)] = WDATA;
                else
                    b_in_range = 1'b0;
                w_idx = w_idx + 1;
                if (WLAST) begin
                    w_active  = 1'b0;
                    b_pending = 1'b1;
                    b_latency = stall_mode ? ($unsigned($random(seed)) % 8) : 2;
                end
            end
            if (BVALID && BREADY) begin
                b_pending  = 1'b0;
                b_resp_cnt = b_resp_cnt + 1;
            end
        end
    end

    always @(negedge clk) begin
        if (rst_n) begin
            ARREADY = !r_active && (stall_mode ? ($random(seed) & 1) : 1'b1);
            AWREADY = !w_active && !b_pending && (stall_mode ? ($random(seed) & 1) : 1'b1);
            // stall mode 下 WREADY 不管有沒有 open burst 都隨機拉高（AXI 允許 slave 先收 W）；
            // NPU 承諾 AW 之後才送 W，所以沒有 open burst 時發生 W handshake 就算錯。
            WREADY  = stall_mode ? (($random(seed) & 3) != 0) : w_active;

            if (!(RVALID && !RREADY_sampled)) begin
                if (r_active && r_idx < r_len) begin
                    if (r_latency > 0) begin
                        r_latency = r_latency - 1;
                        RVALID    = 1'b0;
                    end else begin
                        RVALID = stall_mode ? (($random(seed) & 3) != 0) : 1'b1;
                    end
                end else begin
                    RVALID = 1'b0;
                end
                RDATA = in_range(r_addr + 4 * r_idx) ? mem[widx(r_addr + 4 * r_idx)] : 32'hDEAD_BEEF;
                RLAST = (r_idx == r_len - 1);
                if (fault_rd_pos >= 0 && rd_beat_cnt == fault_rd_pos)
                    RRESP = 2'b10;                                  // SLVERR
                else
                    RRESP = in_range(r_addr + 4 * r_idx) ? 2'b00 : 2'b11;   // DECERR
            end

            if (!(BVALID && !BREADY_sampled)) begin
                if (b_pending) begin
                    if (b_latency > 0) begin
                        b_latency = b_latency - 1;
                        BVALID    = 1'b0;
                    end else begin
                        BVALID = 1'b1;
                    end
                end else begin
                    BVALID = 1'b0;
                end
                if (fault_wr_burst >= 0 && b_resp_cnt == fault_wr_burst)
                    BRESP = 2'b10;
                else
                    BRESP = b_in_range ? 2'b00 : 2'b11;
            end
        end
    end

    // ---------------- CPU 端 ----------------
    reg         op_pending;
    integer     done_cnt;
    reg  [31:0] done_value;

    always @(posedge clk) begin
        if (rst_n && NPU_done) begin
            if (!op_pending) begin
                $display("FAIL t=%0t: NPU_done without an outstanding instruction", $time);
                failures = failures + 1;
            end
            done_cnt   = done_cnt + 1;
            done_value = NPU_out;
            op_pending = 1'b0;
        end
    end

    // 一條 CUSTOM-0。呼叫時必須剛好在 negedge 之後；回來時也在 negedge 之後。
    // start 只拉一個 cycle，之後把 rs1/rs2/funct 改成亂數，確認 NPU 自己存下需要的值。
    // gap = done 之後多等幾個 cycle 再回來；gap >= 2 時順便確認沒有第二個 NPU_done。
    task cpu_op;
        input  [ 3:0] f3;
        input  [31:0] a;
        input  [31:0] b;
        output [31:0] result;
        integer timeout;
        integer before;
        integer gap;
        begin
            funct3_i   = f3;
            funct7_i   = $random(seed);      // v1：硬體不看 funct7
            rs1_i      = a;
            rs2_i      = b;
            NPU_start  = 1'b1;
            op_pending = 1'b1;
            before     = done_cnt;
            @(negedge clk);
            NPU_start = 1'b0;
            rs1_i     = $random(seed);
            rs2_i     = $random(seed);
            funct3_i  = $random(seed);
            funct7_i  = $random(seed);

            timeout = 0;
            while (done_cnt == before && timeout < 100000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (timeout >= 100000) begin
                $display("FAIL: funct3=%0d never returned NPU_done", f3);
                failures = failures + 1;
            end
            result = done_value;

            gap = $unsigned($random(seed)) % 4;
            repeat (gap) @(negedge clk);
            if (gap >= 2 && done_cnt != before + 1) begin
                $display("FAIL: funct3=%0d returned %0d NPU_done pulses", f3, done_cnt - before);
                failures = failures + 1;
            end
            ops = ops + 1;
        end
    endtask

    task expect_eq;
        input [8*48-1:0] what;
        input [31:0]     actual;
        input [31:0]     expected;
        begin
            if (actual !== expected) begin
                $display("FAIL %0s: got %0d (0x%h), expected %0d (0x%h)",
                         what, $signed(actual), actual, $signed(expected), expected);
                failures = failures + 1;
            end
        end
    endtask

    // ---------------- GEMV 測試 ----------------
    // 每次 RUN 的設定（也是 reference 用的值）
    reg  [31:0] cur_a;
    reg  [31:0] cur_b;
    reg  [31:0] cur_c;
    integer     cur_m;
    integer     cur_k;

    // C model：C[m] = Σ_k (int8)A[4g+lane][k] × (int8)B[k]
    function signed [31:0] ref_c;
        input integer m;
        integer k;
        integer g;
        integer lane;
        reg [31:0] wa;
        reg [31:0] wb;
        reg signed [7:0] av;
        reg signed [7:0] bv;
        reg signed [31:0] acc;
        begin
            g    = m / 4;
            lane = m % 4;
            acc  = 0;
            for (k = 0; k < cur_k; k = k + 1) begin
                wa  = mem[widx(cur_a) + g * cur_k + k];
                wb  = mem[widx(cur_b) + k];
                av  = wa[31 - 8 * lane -: 8];
                bv  = wb[31:24];
                acc = acc + av * bv;
            end
            ref_c = acc;
        end
    endfunction

    // 填亂數：A 連 padding lanes 都是亂數、B 的 [23:0] 也是亂數（硬體都不能用到），
    // C 和前後各 4 個 guard words 填 sentinel。
    reg [31:0] guard [0:263];

    task fill_operands;
        integer i;
        integer a_words;
        begin
            a_words = ((cur_m + 3) / 4) * cur_k;
            for (i = 0; i < a_words; i = i + 1)
                mem[widx(cur_a) + i] = $random(seed);
            for (i = 0; i < cur_k; i = i + 1)
                mem[widx(cur_b) + i] = $random(seed);
            for (i = 0; i < cur_m + 8; i = i + 1) begin
                guard[i] = $random(seed);
                mem[widx(cur_c) - 4 + i] = guard[i];
            end
        end
    endtask

    // 送 SET_*（順序隨機）再 RUN。
    task issue_run;
        input [31:0] a_addr;
        input [31:0] b_addr;
        input [31:0] c_addr;
        input [31:0] m;
        input [31:0] k;
        output [31:0] status;
        integer order;
        integer i;
        reg [31:0] r;
        begin
            order = $unsigned($random(seed)) % 4;
            for (i = 0; i < 4; i = i + 1) begin
                case ((order + i) % 4)
                    0: begin cpu_op(F3_SET_A,  a_addr, $random(seed), r); expect_eq("SET_A rd", r, 0); end
                    1: begin cpu_op(F3_SET_B,  b_addr, $random(seed), r); expect_eq("SET_B rd", r, 0); end
                    2: begin cpu_op(F3_SET_C,  c_addr, $random(seed), r); expect_eq("SET_C rd", r, 0); end
                    default: begin cpu_op(F3_SET_MK, m, k, r);            expect_eq("SET_MK rd", r, 0); end
                endcase
            end
            rd_beat_cnt = 0;
            b_resp_cnt  = 0;
            run_active  = 1'b1;
            cpu_op(F3_RUN, $random(seed), $random(seed), status);
            run_active  = 1'b0;
            runs = runs + 1;
        end
    endtask

    // C[0..M-1] 對照 reference，前後 guard words 不能被動到。
    task check_c;
        input check_values;     // 0：只確認 C 和 guard 完全沒被寫
        integer i;
        reg [31:0] got;
        begin
            for (i = 0; i < cur_m + 8; i = i + 1) begin
                got = mem[widx(cur_c) - 4 + i];
                if (i >= 4 && i < cur_m + 4 && check_values) begin
                    if (got !== ref_c(i - 4)) begin
                        $display("FAIL M=%0d K=%0d C[%0d]: got %0d expected %0d",
                                 cur_m, cur_k, i - 4, $signed(got), ref_c(i - 4));
                        failures = failures + 1;
                    end
                end else if (got !== guard[i]) begin
                    $display("FAIL M=%0d K=%0d: word C%0s%0d was overwritten",
                             cur_m, cur_k, (i < 4) ? "-" : "+", (i < 4) ? (4 - i) : (i - 4));
                    failures = failures + 1;
                end
            end
        end
    endtask

    // 一次正常的 RUN：status 0、C bit-exact、guard 沒被動。
    task good_run;
        input [31:0] a_addr;
        input [31:0] b_addr;
        input [31:0] c_addr;
        input integer m;
        input integer k;
        reg [31:0] st;
        begin
            cur_a = a_addr;
            cur_b = b_addr;
            cur_c = c_addr;
            cur_m = m;
            cur_k = k;
            fill_operands;
            issue_run(a_addr, b_addr, c_addr, m, k, st);
            expect_eq("RUN status", st, 0);
            check_c(1'b1);
        end
    endtask

    // 參數不合法：status 1、沒有 AR/AW、C 和 guard 沒被動。
    task bad_param_run;
        input [31:0] a_addr;
        input [31:0] b_addr;
        input [31:0] c_addr;
        input [31:0] m;
        input [31:0] k;
        input [8*32-1:0] what;
        reg [31:0] st;
        integer ar0;
        integer aw0;
        begin
            cur_a = {a_addr[31:2], 2'b00};
            cur_b = {b_addr[31:2], 2'b00};
            cur_c = {c_addr[31:2], 2'b00};
            cur_m = 8;
            cur_k = 1;
            fill_operands;
            ar0 = ar_count;
            aw0 = aw_count;
            issue_run(a_addr, b_addr, c_addr, m, k, st);
            if (st !== 32'd1) begin
                $display("FAIL bad param (%0s): status %0d", what, st);
                failures = failures + 1;
            end
            if (ar_count != ar0 || aw_count != aw0) begin
                $display("FAIL bad param (%0s): issued %0d AR / %0d AW", what, ar_count - ar0, aw_count - aw0);
                failures = failures + 1;
            end
            check_c(1'b0);
        end
    endtask

    // 隨機的合法 (M, K)：ceil(M/4)·K ≤ 1024
    integer rm;
    integer rk;
    task random_shape;
        integer kmax;
        begin
            rm   = ($unsigned($random(seed)) % 252) + 1;
            kmax = 1024 / ((rm + 3) / 4);
            if (kmax > 254)
                kmax = 254;
            rk   = ($unsigned($random(seed)) % kmax) + 1;
        end
    endtask

    // A 放在 0x8000_0000–0x8000_5000，B 在 0x8000_6000 附近，C 在 0x8000_9000 附近；
    // 起點隨機 word aligned，常常會跨 4 KiB。
    function [31:0] rand_a;
        input integer dummy;
        begin
            rand_a = BASE + 32'h0F00 + 4 * ($unsigned($random(seed)) % 1024);
        end
    endfunction
    function [31:0] rand_b;
        input integer dummy;
        begin
            rand_b = BASE + 32'h5C00 + 4 * ($unsigned($random(seed)) % 256);
        end
    endfunction
    function [31:0] rand_c;
        input integer dummy;
        begin
            rand_c = BASE + 32'h8C00 + 4 * ($unsigned($random(seed)) % 256);
        end
    endfunction

    integer i;
    integer ar0;
    integer aw0;
    reg [31:0] st;
    reg [31:0] r;

    initial begin
        clk            = 1'b0;
        rst_n          = 1'b0;
        rs1_i          = 32'd0;
        rs2_i          = 32'd0;
        NPU_start      = 1'b0;
        funct3_i       = 4'd0;
        funct7_i       = 32'd0;
        ARREADY        = 1'b0;
        AWREADY        = 1'b0;
        WREADY         = 1'b0;
        RVALID         = 1'b0;
        RDATA          = 32'd0;
        RRESP          = 2'b00;
        RLAST          = 1'b0;
        BVALID         = 1'b0;
        BRESP          = 2'b00;
        r_active       = 1'b0;
        r_addr         = 32'd0;
        r_len          = 0;
        r_idx          = 0;
        r_latency      = 0;
        w_active       = 1'b0;
        w_addr         = 32'd0;
        w_len          = 0;
        w_idx          = 0;
        b_pending      = 1'b0;
        b_in_range     = 1'b1;
        b_latency      = 0;
        ar_wait        = 1'b0;
        aw_wait        = 1'b0;
        w_wait         = 1'b0;
        stall_mode     = 0;
        fault_rd_pos   = -1;
        fault_wr_burst = -1;
        rd_beat_cnt    = 0;
        b_resp_cnt     = 0;
        ar_count       = 0;
        aw_count       = 0;
        w_count        = 0;
        run_active     = 1'b0;
        op_pending     = 1'b0;
        done_cnt       = 0;
        done_value     = 32'd0;
        seed           = 32'h1234_ABCD;
        failures       = 0;
        ops            = 0;
        runs           = 0;
        for (i = 0; i < MEM_WORDS; i = i + 1)
            mem[i] = 32'd0;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // 1. 小尺寸與 tail：M 不是 4 的倍數時只寫 M words
        good_run(BASE + 32'h0100, BASE + 32'h6000, BASE + 32'h9000, 1, 1);
        good_run(BASE + 32'h0100, BASE + 32'h6000, BASE + 32'h9000, 4, 1);
        good_run(BASE + 32'h0100, BASE + 32'h6000, BASE + 32'h9000, 5, 3);
        good_run(BASE + 32'h0100, BASE + 32'h6000, BASE + 32'h9000, 7, 2);

        // 2. 邊界尺寸：M、K 最大值，ceil(M/4)·K 剛好 1024，以及 README 的 BERT tiles
        good_run(BASE + 32'h0FF0, BASE + 32'h5FF0, BASE + 32'h8FF0, 252, 16);    // 1008 words
        good_run(BASE + 32'h0FF0, BASE + 32'h5FF0, BASE + 32'h8FF0, 4, 254);
        good_run(BASE + 32'h0FF0, BASE + 32'h5FF0, BASE + 32'h8FF0, 32, 128);    // 剛好 1024 words
        good_run(BASE + 32'h0FFC, BASE + 32'h5FFC, BASE + 32'h8FFC, 20, 171);    // FC Q/K/V/O
        good_run(BASE + 32'h0FFC, BASE + 32'h5FFC, BASE + 32'h8FFC, 16, 228);    // FC FFN down
        good_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 64, 64);     // BMM scores
        good_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 32, 125);    // BMM context

        // 3. 隨機尺寸、隨機位址，全速與隨機 stall
        for (i = 0; i < 160; i = i + 1) begin
            stall_mode = i % 2;
            random_shape;
            good_run(rand_a(0), rand_b(0), rand_c(0), rm, rk);
        end

        // 4. 參數不合法：直接回 1，不發 AXI request，C 不動
        stall_mode = 0;
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 0, 8, "M=0");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 253, 1, "M=253");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 8, 0, "K=0");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 8, 255, "K=255");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 33, 128, "a_words=1152");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 32'h0000_0104, 4, "M=260 (low byte 4)");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 4, 32'h0001_0005, "K=65541 (low byte 5)");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9000, 32'hFFFF_FFFF, 4, "M=-1");
        bad_param_run(BASE + 32'h1001, BASE + 32'h6000, BASE + 32'h9000, 8, 4, "A unaligned");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6002, BASE + 32'h9000, 8, 4, "B unaligned");
        bad_param_run(BASE + 32'h1000, BASE + 32'h6000, BASE + 32'h9003, 8, 4, "C unaligned");

        // 5. AXI 錯誤：B phase、A phase 的 SLVERR 不寫 C；BRESP 錯誤回 1；之後下一次 RUN 正常
        for (i = 0; i < 6; i = i + 1) begin
            stall_mode = i % 2;
            cur_a = BASE + 32'h0FF0;
            cur_b = BASE + 32'h5FF0;
            cur_c = BASE + 32'h8FF0;
            cur_m = 40;
            cur_k = 60;                                   // B 60 beats，A 600 beats
            fill_operands;
            case (i / 2)
                0: fault_rd_pos = (i % 2) ? 59 : 0;        // B phase 第一拍 / 最後一拍
                1: fault_rd_pos = (i % 2) ? 659 : 60;      // A phase 第一拍 / 最後一拍
                default: fault_wr_burst = (i % 2);         // C 跨 4 KiB → 兩個 write bursts
            endcase
            ar0 = ar_count;
            aw0 = aw_count;
            issue_run(cur_a, cur_b, cur_c, cur_m, cur_k, st);
            expect_eq("RUN status with AXI error", st, 1);
            if (i >= 4 && aw_count - aw0 != fault_wr_burst + 1) begin
                $display("FAIL: write error at burst %0d, but %0d AW were issued", fault_wr_burst, aw_count - aw0);
                failures = failures + 1;
            end
            if (i < 4) begin
                if (aw_count != aw0) begin
                    $display("FAIL: read error case %0d still wrote C", i);
                    failures = failures + 1;
                end
                check_c(1'b0);
            end
            fault_rd_pos   = -1;
            fault_wr_burst = -1;
            good_run(cur_a, cur_b, cur_c, cur_m, cur_k);
        end

        // 6. 不存在的 address（例如 SET 漏送、位址是 0）：DECERR → status 1
        cur_m = 8;
        cur_k = 4;
        issue_run(32'h0000_0000, BASE + 32'h6000, BASE + 32'h9000, 8, 4, st);
        expect_eq("RUN with A at address 0", st, 1);
        issue_run(BASE + 32'h1000, BASE + 32'h6000, 32'h0000_0100, 8, 4, st);
        expect_eq("RUN with C at address 0x100", st, 1);

        // 7. 保留的 funct3：rd = 0，不影響 SET 的值；SET 的值在 RUN 之後保留
        good_run(BASE + 32'h2000, BASE + 32'h6100, BASE + 32'h9100, 13, 37);
        cpu_op(4'd5, 32'h1234, 32'h5678, r);
        expect_eq("funct3=5", r, 0);
        cpu_op(4'd6, BASE + 32'h3000, 32'h5678, r);
        expect_eq("funct3=6", r, 0);
        cpu_op(4'd7, 32'hFFFF_FFFF, 32'hFFFF_FFFF, r);
        expect_eq("funct3=7", r, 0);
        for (i = 0; i < cur_k; i = i + 1)                 // 只換 B 的內容，不重送任何 SET
            mem[widx(cur_b) + i] = $random(seed);
        rd_beat_cnt = 0;
        b_resp_cnt  = 0;
        run_active  = 1'b1;
        cpu_op(F3_RUN, 0, 0, st);
        run_active  = 1'b0;
        expect_eq("RUN reusing previous SETs", st, 0);
        check_c(1'b1);

        if (failures == 0)
            $display("PASS (%0d RUNs, %0d CUSTOM-0 instructions, %0d AR / %0d AW bursts)",
                     runs + 1, ops, ar_count, aw_count);
        else
            $display("FAIL: %0d errors in %0d RUNs", failures, runs + 1);

        $finish;
    end

endmodule
