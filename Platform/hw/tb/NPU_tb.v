`timescale 1ns / 1ps

// NPU top-level（software interface v2）：模擬 CPU 送 SET_A/B/C/MK/NL/OFS、RUN，
// 用可讀可寫的 AXI4 memory model 跑完整的 GEMM，結果對照 tb 裡照 NPU_README 寫的 reference。
// 另外讀 gen_v2_vectors.cc 用 software 的 C model（sw/project/npu_emu.cc）產生的測資，確認 RTL 和 C model 一樣。
// 同時檢查：
//   - CPU handshake：每個 NPU_start 剛好一次 NPU_done
//   - AXI protocol：VALID 之後訊號不變、不跨 4 KiB、WLAST 位置、RUN 以外沒有 request
//   - 每次 RUN 讀的 beats 剛好 M·K4/4 + N·K4/4、寫的 beats 剛好 N·M，位址都在 A/B/C 的範圍內
//   - C 的每一列之間（ldc > M）和前後的 words 不能被動到
//   - READ_CNT：每次 RUN 前後讀 4 個 phase counter，要等於 tb 從 gemm_engine 的 state 自己數的值；
//     4 個 phase 加起來 + 固定的 overhead = RUN 的 latency；COMPUTE 每個 token 剛好 M·E + dot_array latency + 2；
//     PARAM_ERR 的 RUN 不能動到 counter
// 用法：vvp NPU_tb.vvp +vectors=<gen_v2_vectors 的輸出>，沒給就跳過 C model 那段。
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

    localparam F3_SET_A   = 4'd0;
    localparam F3_SET_B   = 4'd1;
    localparam F3_SET_C   = 4'd2;
    localparam F3_SET_MK  = 4'd3;
    localparam F3_RUN     = 4'd4;
    localparam F3_SET_NL  = 4'd5;
    localparam F3_SET_OFS = 4'd6;
    localparam F3_READ_CNT = 4'd7;

    // RUN 的 latency（NPU 收到 NPU_start 的 edge 到 tb 看到 NPU_done 的 edge）減掉 4 個 phase 的 cycles：
    // NPU 收 RUN、送 cmd 給 gemm_engine、RESP、NPU_done 各 1 個 cycle
    localparam RUN_OVH = 4;

    // memory 配置：A 在 +0x0_0000 附近（最多 64 KB），B 在 +0x2_0000（最多 256 KB），
    // C 在 +0x6_0000 之後（BERT 的 FFN up：125 × 2048 words = 1 MB）。
    localparam [31:0] BASE      = 32'h8000_0000;
    localparam        MEM_WORDS = 524288;         // 2 MiB
    localparam [31:0] A_AREA    = BASE + 32'h0000_1000;
    localparam [31:0] B_AREA    = BASE + 32'h0002_0000;
    localparam [31:0] C_AREA    = BASE + 32'h0006_0000;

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

    function [7:0] mem_byte;
        input [31:0] a;
        reg [31:0] w;
        begin
            w        = mem[widx(a)];
            mem_byte = w[8 * a[1:0] +: 8];
        end
    endfunction

    // ---------------- 這次 RUN 的設定（也是 reference 用的值） ----------------
    reg  [31:0] cur_a;
    reg  [31:0] cur_b;
    reg  [31:0] cur_c;
    integer     cur_m;
    integer     cur_k;
    integer     cur_k4;
    integer     cur_n;
    integer     cur_ldc;
    integer     cur_ao;
    integer     cur_bo;
    reg  [31:0] c_salt;
    reg         addr_check;     // 1：AR/W 的位址要落在 A、B、C 的範圍內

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

    reg  [31:0] ar_lo;
    reg  [31:0] ar_hi;
    reg  [31:0] wa;
    integer     w_off;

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
                if (addr_check) begin
                    ar_lo = ARADDR;
                    ar_hi = ARADDR + 4 * (ARLEN + 1);
                    if (!((ar_lo >= cur_a && ar_hi <= cur_a + cur_m * cur_k4) ||
                          (ar_lo >= cur_b && ar_hi <= cur_b + cur_n * cur_k4)))
                        proto_fail("read burst outside A and B");
                end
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
                wa = w_addr + 4 * w_idx;
                if (addr_check) begin
                    w_off = (wa - cur_c) >> 2;
                    if (wa < cur_c || w_off >= (cur_n - 1) * cur_ldc + cur_m || w_off % cur_ldc >= cur_m)
                        proto_fail("W beat outside the C rows");
                end
                if (in_range(wa))
                    mem[widx(wa)] = WDATA;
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

    integer     done_t;

    always @(posedge clk) begin
        if (rst_n && NPU_done) begin
            if (!op_pending) begin
                $display("FAIL t=%0t: NPU_done without an outstanding instruction", $time);
                failures = failures + 1;
            end
            done_cnt   = done_cnt + 1;
            done_value = NPU_out;
            done_t     = $time;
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
            funct7_i   = $random(seed);      // 硬體不看 funct7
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
            while (done_cnt == before && timeout < 3000000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (timeout >= 3000000) begin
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

    // ---------------- phase cycle counters ----------------
    // ref_cnt 是 tb 從 gemm_engine 的 state 自己數的：A_START/A_RUN、B_START/B_RUN、COMPUTE、C_START/C_RUN。
    reg [31:0] ref_cnt  [0:3];
    reg [31:0] cnt_pre  [0:3];
    reg [31:0] cnt_post [0:3];
    integer    tb_p;            // gemm_engine 的 P
    integer    dot_lat;         // dot_array 從 valid_i 到 result_valid_o：4 + log2(P)/2
    integer    cnt_reads;

    always @(posedge clk) begin
        if (rst_n) begin
            case (dut.u_gemm_engine.state_r)
                4'd1, 4'd2: ref_cnt[0] <= ref_cnt[0] + 32'd1;
                4'd3, 4'd4: ref_cnt[1] <= ref_cnt[1] + 32'd1;
                4'd5:       ref_cnt[2] <= ref_cnt[2] + 32'd1;
                4'd6, 4'd7: ref_cnt[3] <= ref_cnt[3] + 32'd1;
                default: ;
            endcase
        end
    end

    // READ_CNT，funct3 隨機用 7 或 15（funct3_i[3] 不看），rs2 亂數。編號 0–3 要等於 ref_cnt，其他要是 0。
    task read_cnt;
        input  [31:0] idx;
        output [31:0] v;
        begin
            cpu_op((($random(seed) & 1) != 0) ? 4'd15 : F3_READ_CNT, idx, $random(seed), v);
            expect_eq("READ_CNT", v, (idx < 4) ? ref_cnt[idx] : 32'd0);
            cnt_reads = cnt_reads + 1;
        end
    endtask

    task read_cnts;
        input post;
        integer j;
        reg [31:0] v;
        begin
            for (j = 0; j < 4; j = j + 1) begin
                read_cnt(j, v);
                if (post)
                    cnt_post[j] = v;
                else
                    cnt_pre[j] = v;
            end
        end
    endtask

    // RUN 前後的差。PARAM_ERR：4 個都不變。其他：加起來 + RUN_OVH = latency。
    // status 0：COMPUTE 剛好 N·(M·E + dot_lat + 2)，其他 3 個不能少於理想的 beats 數。
    reg [31:0] d_la;
    reg [31:0] d_lb;
    reg [31:0] d_cp;
    reg [31:0] d_wc;

    task check_cnts;
        input [31:0] m;
        input [31:0] k;
        input [31:0] n;
        input [31:0] status;
        input integer lat;
        integer k4;
        integer e;
        begin
            d_la = cnt_post[0] - cnt_pre[0];
            d_lb = cnt_post[1] - cnt_pre[1];
            d_cp = cnt_post[2] - cnt_pre[2];
            d_wc = cnt_post[3] - cnt_pre[3];
            if (status == 32'd2) begin
                if (d_la != 0 || d_lb != 0 || d_cp != 0 || d_wc != 0) begin
                    $display("FAIL: PARAM_ERR RUN changed counters by %0d %0d %0d %0d", d_la, d_lb, d_cp, d_wc);
                    failures = failures + 1;
                end
            end else begin
                if (d_la + d_lb + d_cp + d_wc + RUN_OVH != lat) begin
                    $display("FAIL M=%0d K=%0d N=%0d: counters %0d + %0d + %0d + %0d + %0d != RUN latency %0d",
                             m, k, n, d_la, d_lb, d_cp, d_wc, RUN_OVH, lat);
                    failures = failures + 1;
                end
                if (status == 32'd0) begin
                    k4 = (k + 3) / 4 * 4;
                    e  = (k + tb_p - 1) / tb_p;
                    if (d_cp != n * (m * e + dot_lat + 2)) begin
                        $display("FAIL M=%0d K=%0d N=%0d: COMPUTE %0d cycles, expected %0d",
                                 m, k, n, d_cp, n * (m * e + dot_lat + 2));
                        failures = failures + 1;
                    end
                    if (d_la < m * k4 / 4 || d_lb < n * k4 / 4 || d_wc < n * m) begin
                        $display("FAIL M=%0d K=%0d N=%0d: LOAD_A %0d LOAD_B %0d WRITE_C %0d below the beat counts",
                                 m, k, n, d_la, d_lb, d_wc);
                        failures = failures + 1;
                    end
                end
            end
        end
    endtask

    // ---------------- 測資與 reference ----------------
    // A、B 的 bytes 由 xorshift32 依序產生（先 A 再 B），和 gen_v2_vectors.cc 一樣，padding bytes 也是亂數。
    reg [31:0] xs;

    task xs_byte;
        output [7:0] v;
        begin
            xs = xs ^ (xs << 13);
            xs = xs ^ (xs >> 17);
            xs = xs ^ (xs << 5);
            v  = xs[7:0];
        end
    endtask

    function [31:0] sentinel;
        input [31:0] a;
        begin
            sentinel = (a * 32'h9E37_79B1) ^ c_salt;
        end
    endfunction

    // C 的檢查範圍：第一個 word 前 4 個、最後一個 word 後 4 個
    function integer c_span;
        input integer dummy;
        begin
            c_span = (cur_n - 1) * cur_ldc + cur_m;
        end
    endfunction

    task fill_operands;
        input [31:0] data_seed;
        integer i;
        reg [7:0] b0;
        reg [7:0] b1;
        reg [7:0] b2;
        reg [7:0] b3;
        begin
            xs = data_seed;
            for (i = 0; i < cur_m * cur_k4 / 4; i = i + 1) begin
                xs_byte(b0);
                xs_byte(b1);
                xs_byte(b2);
                xs_byte(b3);
                mem[widx(cur_a) + i] = {b3, b2, b1, b0};
            end
            for (i = 0; i < cur_n * cur_k4 / 4; i = i + 1) begin
                xs_byte(b0);
                xs_byte(b1);
                xs_byte(b2);
                xs_byte(b3);
                mem[widx(cur_b) + i] = {b3, b2, b1, b0};
            end
            c_salt = $random(seed);
            for (i = -4; i < c_span(0) + 4; i = i + 1)
                mem[widx(cur_c) + i] = sentinel(cur_c + 4 * i);
        end
    endtask

    // C[n·ldc + m] = Σ_{k<K} (A[m·K4 + k] + ao)(B[n·K4 + k] + bo)
    function signed [31:0] ref_c;
        input integer n;
        input integer m;
        integer k;
        reg signed [7:0] av;
        reg signed [7:0] bv;
        reg signed [31:0] acc;
        begin
            acc = 0;
            for (k = 0; k < cur_k; k = k + 1) begin
                av  = mem_byte(cur_a + m * cur_k4 + k);
                bv  = mem_byte(cur_b + n * cur_k4 + k);
                acc = acc + (av + cur_ao) * (bv + cur_bo);
            end
            ref_c = acc;
        end
    endfunction

    // C model 給的答案：exp_c[n·M + m]
    reg [31:0] exp_c [0:65535];

    // 前 rows_written 個 token 的 C 要等於 expected，其他位置（列之間、前後、還沒寫的 token）都要是 sentinel。
    task check_c;
        input integer rows_written;
        input         from_file;
        integer w;
        integer n;
        integer m;
        integer errs;
        reg [31:0] got;
        reg [31:0] exp;
        begin
            errs = 0;
            for (w = -4; w < c_span(0) + 4; w = w + 1) begin
                got = mem[widx(cur_c) + w];
                n   = (w >= 0) ? w / cur_ldc : -1;
                m   = (w >= 0) ? w % cur_ldc : 0;
                if (w >= 0 && w < c_span(0) && m < cur_m && n < rows_written) begin
                    exp = from_file ? exp_c[n * cur_m + m] : ref_c(n, m);
                    if (got !== exp) begin
                        if (errs < 5)
                            $display("FAIL M=%0d K=%0d N=%0d ldc=%0d ofs=%0d,%0d C[%0d][%0d]: got %0d expected %0d",
                                     cur_m, cur_k, cur_n, cur_ldc, cur_ao, cur_bo, n, m, $signed(got), $signed(exp));
                        errs = errs + 1;
                    end
                end else if (got !== sentinel(cur_c + 4 * w)) begin
                    if (errs < 5)
                        $display("FAIL M=%0d K=%0d N=%0d ldc=%0d: word C%0s%0d should not be written",
                                 cur_m, cur_k, cur_n, cur_ldc, (w < 0) ? "-" : "+", (w < 0) ? -w : w);
                    errs = errs + 1;
                end
            end
            if (errs > 0)
                failures = failures + 1;
        end
    endtask

    // 送 6 個 SET（順序隨機）再 RUN。run_cycles 是 RUN 從 NPU_start 到回來的 cycles（含 0–3 個 gap）。
    integer run_t0;
    integer run_cycles;
    integer run_lat;            // NPU 收到 RUN 的 edge 到 tb 看到 NPU_done 的 edge，不含 gap

    task issue_run;
        input  [31:0] a_addr;
        input  [31:0] b_addr;
        input  [31:0] c_addr;
        input  [31:0] m;
        input  [31:0] k;
        input  [31:0] n;
        input  [31:0] ldc;
        input  [31:0] ao;
        input  [31:0] bo;
        output [31:0] status;
        integer order;
        integer i;
        reg [31:0] r;
        begin
            order = $unsigned($random(seed)) % 6;
            for (i = 0; i < 6; i = i + 1) begin
                case ((order + i) % 6)
                    0: begin cpu_op(F3_SET_A,   a_addr, $random(seed), r); expect_eq("SET_A rd",   r, 0); end
                    1: begin cpu_op(F3_SET_B,   b_addr, $random(seed), r); expect_eq("SET_B rd",   r, 0); end
                    2: begin cpu_op(F3_SET_C,   c_addr, $random(seed), r); expect_eq("SET_C rd",   r, 0); end
                    3: begin cpu_op(F3_SET_MK,  m, k,                  r); expect_eq("SET_MK rd",  r, 0); end
                    4: begin cpu_op(F3_SET_NL,  n, ldc,                r); expect_eq("SET_NL rd",  r, 0); end
                    default: begin cpu_op(F3_SET_OFS, ao, bo,          r); expect_eq("SET_OFS rd", r, 0); end
                endcase
            end
            read_cnts(1'b0);
            rd_beat_cnt = 0;
            b_resp_cnt  = 0;
            run_active  = 1'b1;
            run_t0      = $time;
            cpu_op(F3_RUN, $random(seed), $random(seed), status);
            run_cycles  = ($time - run_t0) / 10;
            run_lat     = (done_t - run_t0 + 5) / 10;
            run_active  = 1'b0;
            runs = runs + 1;
            read_cnts(1'b1);
            check_cnts(m, k, n, status, run_lat);
        end
    endtask

    task set_shape;
        input [31:0]  a_addr;
        input [31:0]  b_addr;
        input [31:0]  c_addr;
        input integer m;
        input integer k;
        input integer n;
        input integer ldc;
        input integer ao;
        input integer bo;
        begin
            cur_a   = a_addr;
            cur_b   = b_addr;
            cur_c   = c_addr;
            cur_m   = m;
            cur_k   = k;
            cur_k4  = (k + 3) / 4 * 4;
            cur_n   = n;
            cur_ldc = ldc;
            cur_ao  = ao;
            cur_bo  = bo;
        end
    endtask

    // 一次正常的 RUN（cur_* 已設定、資料已填好）：status 0、beats 數、C bit-exact、其他 words 沒被動。
    task run_and_check;
        input from_file;
        reg [31:0] st;
        integer w0;
        begin
            w0         = w_count;
            addr_check = 1'b1;
            issue_run(cur_a, cur_b, cur_c, cur_m, cur_k, cur_n, cur_ldc, cur_ao, cur_bo, st);
            addr_check = 1'b0;
            expect_eq("RUN status", st, 0);
            if (rd_beat_cnt != (cur_m + cur_n) * cur_k4 / 4) begin
                $display("FAIL M=%0d K=%0d N=%0d: read %0d beats, expected %0d",
                         cur_m, cur_k, cur_n, rd_beat_cnt, (cur_m + cur_n) * cur_k4 / 4);
                failures = failures + 1;
            end
            if (w_count - w0 != cur_n * cur_m) begin
                $display("FAIL M=%0d K=%0d N=%0d: wrote %0d beats, expected %0d",
                         cur_m, cur_k, cur_n, w_count - w0, cur_n * cur_m);
                failures = failures + 1;
            end
            check_c(cur_n, from_file);
        end
    endtask

    task good_run;
        input [31:0]  a_addr;
        input [31:0]  b_addr;
        input [31:0]  c_addr;
        input integer m;
        input integer k;
        input integer n;
        input integer ldc;
        input integer ao;
        input integer bo;
        begin
            set_shape(a_addr, b_addr, c_addr, m, k, n, ldc, ao, bo);
            fill_operands($random(seed));
            run_and_check(1'b0);
        end
    endtask

    // 參數不合法：status 2、沒有 AR/AW、C 和前後的 words 沒被動。
    task bad_param_run;
        input [31:0] a_addr;
        input [31:0] b_addr;
        input [31:0] c_addr;
        input [31:0] m;
        input [31:0] k;
        input [31:0] n;
        input [31:0] ldc;
        input [31:0] ao;
        input [31:0] bo;
        input [31:0] exp_status;
        reg [31:0] st;
        integer ar0;
        integer aw0;
        begin
            set_shape({a_addr[31:2], 2'b00}, {b_addr[31:2], 2'b00}, {c_addr[31:2], 2'b00}, 8, 4, 1, 8, 0, 0);
            fill_operands($random(seed));
            ar0 = ar_count;
            aw0 = aw_count;
            issue_run(a_addr, b_addr, c_addr, m, k, n, ldc, ao, bo, st);
            if (st !== exp_status) begin
                $display("FAIL bad param M=%0d K=%0d N=%0d ldc=%0d ofs=%0d,%0d addr low=%0d%0d%0d: status %0d",
                         m, k, n, ldc, $signed(ao), $signed(bo), a_addr[1:0], b_addr[1:0], c_addr[1:0], st);
                failures = failures + 1;
            end
            if (ar_count != ar0 || aw_count != aw0) begin
                $display("FAIL bad param M=%0d K=%0d: issued %0d AR / %0d AW", m, k, ar_count - ar0, aw_count - aw0);
                failures = failures + 1;
            end
            check_c(0, 1'b0);
        end
    endtask

    // 隨機的合法 shape：M·K4 ≤ 65536，N ≤ 4，ldc 多半接近 M，偶爾 4096
    integer rm;
    integer rk;
    integer rn;
    integer rldc;
    integer rao;
    integer rbo;
    task random_shape;
        integer kmax;
        begin
            rm   = ($unsigned($random(seed)) % 256) + 1;
            kmax = 65536 / rm / 4 * 4;
            if (kmax > 2048)
                kmax = 2048;
            rk   = ($unsigned($random(seed)) % kmax) + 1;
            rn   = ($unsigned($random(seed)) % 4) + 1;
            rldc = (($random(seed) & 7) == 0) ? 4096 : rm + ($unsigned($random(seed)) % 9);
            case ($unsigned($random(seed)) % 4)
                0: begin rao = -128; rbo = 128; end
                1: begin rao = 128;  rbo = -128; end
                default: begin
                    rao = ($unsigned($random(seed)) % 257) - 128;
                    rbo = ($unsigned($random(seed)) % 257) - 128;
                end
            endcase
        end
    endtask

    // 起點隨機 word aligned，常常會跨 4 KiB
    function [31:0] rand_addr;
        input [31:0] area;
        begin
            rand_addr = area + 32'h0F00 + 4 * ($unsigned($random(seed)) % 1024);
        end
    endfunction

    // ---------------- C model 測資 ----------------
    reg [8*512-1:0] vec_path;
    integer     fd;
    integer     code;
    integer     vec_ok;
    integer     vec_bad;
    reg  [31:0] v_m;
    reg  [31:0] v_k;
    reg  [31:0] v_n;
    reg  [31:0] v_ldc;
    reg  [31:0] v_ao;
    reg  [31:0] v_bo;
    reg  [31:0] v_alo;
    reg  [31:0] v_blo;
    reg  [31:0] v_clo;
    reg  [31:0] v_seed;
    reg  [31:0] v_status;

    task run_vectors;
        integer i;
        begin
            vec_ok  = 0;
            vec_bad = 0;
            fd = $fopen(vec_path, "r");
            if (fd == 0) begin
                $display("FAIL: cannot open %0s", vec_path);
                failures = failures + 1;
            end else begin
                code = $fscanf(fd, "CASE %h %h %h %h %h %h %h %h %h %h %h\n",
                               v_m, v_k, v_n, v_ldc, v_ao, v_bo, v_alo, v_blo, v_clo, v_seed, v_status);
                while (code == 11) begin
                    // BERT 大小的 tile（N ≥ 100）用固定 latency 的 memory 跑，順便印出 cycles
                    stall_mode = (v_n >= 100) ? 0 : (vec_ok + vec_bad) % 2;
                    if (v_status == 32'd0) begin
                        for (i = 0; i < v_n * v_m; i = i + 1)
                            code = $fscanf(fd, "%h\n", exp_c[i]);
                        set_shape(A_AREA, B_AREA, C_AREA, v_m, v_k, v_n, v_ldc, $signed(v_ao), $signed(v_bo));
                        fill_operands(v_seed);
                        run_and_check(1'b1);
                        if (v_n >= 100)
                            $display("NOTE: M=%0d K=%0d N=%0d ldc=%0d: RUN %0d cycles = LOAD_A %0d + LOAD_B %0d + COMPUTE %0d + WRITE_C %0d + %0d",
                                     v_m, v_k, v_n, v_ldc, run_lat, d_la, d_lb, d_cp, d_wc, RUN_OVH);
                        vec_ok = vec_ok + 1;
                    end else begin
                        bad_param_run(A_AREA + v_alo, B_AREA + v_blo, C_AREA + v_clo,
                                      v_m, v_k, v_n, v_ldc, v_ao, v_bo, v_status);
                        vec_bad = vec_bad + 1;
                    end
                    code = $fscanf(fd, "CASE %h %h %h %h %h %h %h %h %h %h %h\n",
                                   v_m, v_k, v_n, v_ldc, v_ao, v_bo, v_alo, v_blo, v_clo, v_seed, v_status);
                end
                $fclose(fd);
                if (vec_ok + vec_bad == 0) begin
                    $display("FAIL: no cases in %0s", vec_path);
                    failures = failures + 1;
                end
            end
        end
    endtask

    integer i;
    integer t;
    integer ar0;
    integer aw0;
    integer rows;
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
        addr_check     = 1'b0;
        op_pending     = 1'b0;
        done_cnt       = 0;
        done_value     = 32'd0;
        seed           = 32'h1234_ABCD;
        failures       = 0;
        ops            = 0;
        runs           = 0;
        vec_ok         = 0;
        vec_bad        = 0;
        done_t         = 0;
        cnt_reads      = 0;
        for (i = 0; i < 4; i = i + 1)
            ref_cnt[i] = 32'd0;
        for (i = 0; i < MEM_WORDS; i = i + 1)
            mem[i] = 32'd0;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        tb_p    = dut.u_gemm_engine.P;
        dot_lat = 4 + $clog2(tb_p) / 2;
        $display("NOTE: gemm_engine P = %0d, dot_array latency %0d", tb_p, dot_lat);

        // 0. reset 之後 4 個 counter 都是 0
        for (i = 0; i < 4; i = i + 1) begin
            read_cnt(i, r);
            expect_eq("counter after reset", r, 0);
        end

        // 1. 小尺寸：K % 4 的四種情況、K 跨 entry、ldc > M、offset 極端值
        good_run(A_AREA, B_AREA, C_AREA, 1, 1, 1, 1, 0, 0);
        good_run(A_AREA, B_AREA, C_AREA, 1, 2, 3, 2, -128, 128);
        good_run(A_AREA, B_AREA, C_AREA, 3, 3, 2, 3, 128, -128);
        good_run(A_AREA, B_AREA, C_AREA, 5, 32, 2, 7, -1, 1);
        good_run(A_AREA, B_AREA, C_AREA, 6, 33, 3, 6, 128, 128);
        good_run(A_AREA, B_AREA, C_AREA, 2, 95, 2, 9, -128, -128);

        // 2. 邊界：M·K4 剛好 65536、A buffer 最壞的排法、M = 256、K = 2048、ldc = 4096、跨 4 KiB
        good_run(A_AREA - 32'h10, B_AREA - 32'h10, C_AREA - 32'h10, 256, 256, 2, 256, -128, 128);
        good_run(A_AREA, B_AREA, C_AREA, 32, 2048, 2, 32, 128, -128);
        good_run(A_AREA, B_AREA, C_AREA, 252, 257, 2, 252, 7, -3);
        good_run(A_AREA - 32'h4, B_AREA - 32'h4, C_AREA - 32'h4, 1, 2048, 3, 1, -128, -128);
        good_run(A_AREA, B_AREA, C_AREA, 256, 1, 3, 4096, 128, 128);
        good_run(A_AREA, B_AREA, C_AREA, 255, 253, 1, 4096, 0, 0);

        // 3. 隨機尺寸、隨機位址，全速與隨機 stall
        for (i = 0; i < 60; i = i + 1) begin
            stall_mode = i % 2;
            random_shape;
            good_run(rand_addr(A_AREA), rand_addr(B_AREA), rand_addr(C_AREA), rm, rk, rn, rldc, rao, rbo);
        end

        // 4. C model 的測資：bit-exact 的 C 和 status 2 的判斷
        if ($value$plusargs("vectors=%s", vec_path))
            run_vectors;
        else
            $display("NOTE: no +vectors=..., C model cases skipped");

        // 5. 參數不合法（tb 自己再測幾個 C model 測資沒有的組合）
        stall_mode = 0;
        bad_param_run(A_AREA, B_AREA, C_AREA, 64, 1025, 1, 64, 0, 0, 2);       // M·K4 = 65792
        bad_param_run(A_AREA, B_AREA, C_AREA, 8, 4, 1, 32'h8000_0000, 0, 0, 2);
        bad_param_run(A_AREA, B_AREA, C_AREA, 8, 4, 32'hFFFF_FFFF, 8, 0, 0, 2);
        bad_param_run(A_AREA, B_AREA, C_AREA, 8, 4, 1, 8, 32'hFFFF_FF7F, 0, 2); // -129
        bad_param_run(A_AREA, B_AREA, C_AREA, 8, 4, 1, 8, 0, 32'h0000_0180, 2); // 384，低 9 bits 是 -128

        // 6. AXI 錯誤：M = 40、K = 60（每列 15 words）、N = 3、ldc = 48，每個 token 一個 write burst
        //    LOAD_A 是 R beat 0..599，token t 的 B 是 600 + 15t ..
        for (i = 0; i < 12; i = i + 1) begin
            stall_mode = i % 2;
            set_shape(A_AREA, B_AREA, C_AREA + 32'h1000, 40, 60, 3, 48, -128, 5);
            fill_operands($random(seed));
            t = i / 2;
            case (t)
                0: begin fault_rd_pos = 0;   rows = 0; end      // LOAD_A 第一個 beat
                1: begin fault_rd_pos = 599; rows = 0; end      // LOAD_A 最後一個 beat
                2: begin fault_rd_pos = 600; rows = 0; end      // token 0 的 B 第一個 beat
                3: begin fault_rd_pos = 644; rows = 2; end      // token 2 的 B 最後一個 beat
                4: begin fault_wr_burst = 0; rows = 1; end      // token 0 的 BRESP
                default: begin fault_wr_burst = 2; rows = 3; end // 最後一個 token 的 BRESP
            endcase
            ar0 = ar_count;
            aw0 = aw_count;
            issue_run(cur_a, cur_b, cur_c, cur_m, cur_k, cur_n, cur_ldc, cur_ao, cur_bo, st);
            expect_eq("RUN status with AXI error", st, 1);
            if (aw_count - aw0 != rows) begin
                $display("FAIL: AXI error case %0d issued %0d AW, expected %0d", t, aw_count - aw0, rows);
                failures = failures + 1;
            end
            check_c(rows, 1'b0);
            fault_rd_pos   = -1;
            fault_wr_burst = -1;
            run_and_check(1'b0);                                // 錯誤之後下一次 RUN 要正常
        end

        // 7. 不存在的 address（例如 SET 漏送、位址是 0）：DECERR → status 1
        stall_mode = 0;
        issue_run(32'h0000_0000, B_AREA, C_AREA, 8, 4, 1, 8, 0, 0, st);
        expect_eq("RUN with A at address 0", st, 1);
        issue_run(A_AREA, B_AREA, 32'h0000_0100, 8, 4, 2, 8, 0, 0, st);
        expect_eq("RUN with C at address 0x100", st, 1);

        // 8. READ_CNT 編號 4 以上回 0（用完整 32 bits 判斷），不影響 SET 的值；SET 的值在 RUN 之後保留
        good_run(A_AREA, B_AREA, C_AREA, 13, 37, 3, 20, -9, 11);
        read_cnt(32'd4, r);
        read_cnt(32'd7, r);
        read_cnt(32'h0000_0100, r);
        read_cnt(32'h8000_0002, r);
        read_cnt(32'hFFFF_FFFF, r);
        read_cnt(A_AREA + 32'h40, r);
        fill_operands($random(seed));                           // 換 A、B 的內容，不重送任何 SET
        rd_beat_cnt = 0;
        run_active  = 1'b1;
        addr_check  = 1'b1;
        cpu_op(F3_RUN, 0, 0, st);
        addr_check  = 1'b0;
        run_active  = 1'b0;
        runs = runs + 1;
        expect_eq("RUN reusing previous SETs", st, 0);
        check_c(cur_n, 1'b0);

        // 9. counter 繞過 2^32：先把 counter 設到接近 0xFFFFFFFF，RUN 前後的差還是要對
        @(negedge clk);
        dut.cnt_load_a_r  = 32'hFFFF_FFF0;
        dut.cnt_load_b_r  = 32'hFFFF_FFFF;
        dut.cnt_compute_r = 32'hFFFF_FF00;
        dut.cnt_write_c_r = 32'hFFFF_FFFE;
        ref_cnt[0] = 32'hFFFF_FFF0;
        ref_cnt[1] = 32'hFFFF_FFFF;
        ref_cnt[2] = 32'hFFFF_FF00;
        ref_cnt[3] = 32'hFFFF_FFFE;
        stall_mode = 1;
        good_run(A_AREA, B_AREA, C_AREA, 20, 300, 4, 20, 3, -3);
        if (!(cnt_post[0] < cnt_pre[0] && cnt_post[1] < cnt_pre[1] && cnt_post[2] < cnt_pre[2] && cnt_post[3] < cnt_pre[3])) begin
            $display("FAIL: counters did not wrap around");
            failures = failures + 1;
        end

        if (failures == 0)
            $display("PASS (%0d RUNs incl. %0d + %0d C model cases, %0d CUSTOM-0 instructions incl. %0d READ_CNT, %0d AR / %0d AW bursts)",
                     runs, vec_ok, vec_bad, ops, cnt_reads, ar_count, aw_count);
        else
            $display("FAIL: %0d errors in %0d RUNs", failures, runs);

        $finish;
    end

endmodule
