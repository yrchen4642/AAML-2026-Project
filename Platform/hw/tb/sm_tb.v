`timescale 1ns / 1ps

// v3 Opt E 的 softmax（funct7[2] = 1 的 SM_SET、SM_LOAD、SM_RUN）：
// 模擬 CPU 送指令給 NPU top，用可讀可寫、支援 WSTRB 的 AXI4 memory model 跑，
// 結果對照 gen_sm_vectors.cc 用 C model（sw/project/npu_emu.cc）產生的測資，C model 本身已經和 TFLM 的 softmax 比過。
// 同時檢查：
//   - 每一列的前 C 個 bytes 和 C model bit-exact；dst 前後、列和列之間（stride 多出來的 bytes）、
//     最後一個 word 超過 C 的 bytes 都不能被動到（WSTRB）
//   - beats：SM_LOAD 讀 320，SM_RUN 讀 ceil(rows_in·C / 4)、寫 rows·ceil(C / 4)
//   - AXI protocol：VALID 之後訊號不變、不跨 4 KiB、WLAST 位置、WSTRB 只有每列最後一個 word 不是 1111、
//     SM_LOAD 和 SM_RUN（以及插進來的 gemm RUN）以外沒有 request、位址都在 table、src、dst 各列的範圍內
//   - 參數不合法時回 status 2、不發 AXI request；SM_LOAD 的 address 沒對齊也是
//   - SM_SET 不認得的 idx 忽略（包含 idx + 256 這種只差高位的值）；funct3 = 3–6 回 0、不做事
//   - AXI 出錯（R 或 B 回 SLVERR）回 status 1，之後重跑要正常
//   - SM_LOAD 和 SM_RUN 之間插入 gemm 的 RUN：AXI master 切換正確、C 正確、table 不受影響；
//     SM_LOAD、SM_RUN 不動 READ_CNT 的 counters
// 用法：vvp sm_tb.vvp +vectors=<gen_sm_vectors 的輸出>
module sm_tb;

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

    // funct7[2] = 1
    localparam F3_SM_SET  = 4'd0;
    localparam F3_SM_LOAD = 4'd1;
    localparam F3_SM_RUN  = 4'd2;
    // funct7 = 0
    localparam F3_SET_A    = 4'd0;
    localparam F3_SET_B    = 4'd1;
    localparam F3_SET_C    = 4'd2;
    localparam F3_SET_MK   = 4'd3;
    localparam F3_RUN      = 4'd4;
    localparam F3_SET_NL   = 4'd5;
    localparam F3_SET_OFS  = 4'd6;
    localparam F3_READ_CNT = 4'd7;

    // memory 配置
    localparam [31:0] BASE      = 32'h8000_0000;
    localparam        MEM_WORDS = 131072;         // 512 KiB
    localparam [31:0] TAB_AREA  = BASE + 32'h0000_1000;
    localparam [31:0] SRC_AREA  = BASE + 32'h0001_0000;   // 最多 128 KB
    localparam [31:0] DST_AREA  = BASE + 32'h0003_1000;   // 最多 128 KB（前面留 4 KB 給 guard）
    localparam [31:0] GA_AREA   = BASE + 32'h0007_0000;   // gemm 的 A、B、C
    localparam [31:0] GB_AREA   = BASE + 32'h0007_2000;
    localparam [31:0] GC_AREA   = BASE + 32'h0007_4000;

    integer seed;
    integer failures;
    integer ops;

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

    task mem_wbyte;
        input [31:0] a;
        input [ 7:0] v;
        reg [31:0] w;
        begin
            w                  = mem[widx(a)];
            w[8 * a[1:0] +: 8] = v;
            mem[widx(a)]       = w;
        end
    endtask

    // ---------------- 這次指令的設定 ----------------
    integer     cur_kind;       // 0：SM_LOAD，1：SM_RUN，2：gemm 的 RUN
    reg  [31:0] cur_tab;
    reg  [31:0] cur_src;
    reg  [31:0] cur_dst;
    integer     cur_rows;
    integer     cur_cols;
    integer     cur_stride;
    integer     cur_mode;
    integer     cur_cw;
    integer     cur_in_words;
    reg  [ 3:0] cur_last;
    reg  [31:0] cur_ga;         // gemm
    reg  [31:0] cur_gb;
    reg  [31:0] cur_gc;
    integer     cur_m;
    integer     cur_k;
    integer     cur_k4;
    integer     cur_gn;
    integer     cur_ldc;
    integer     cur_ao;
    integer     cur_bo;

    // ---------------- AXI slave model（和 ln_tb.v 一樣，加上 WSTRB） ----------------
    integer stall_mode;
    integer fault_rd_pos;       // 這次指令的第幾個 R beat 回 SLVERR，-1 = 不注入
    integer fault_wr_burst;     // 這次指令的第幾個 B response 回 SLVERR，-1 = 不注入
    integer rd_beat_cnt;
    integer b_resp_cnt;
    integer w_count;
    reg     run_active;

    reg         r_active;
    reg  [31:0] r_addr;
    integer     r_len;
    integer     r_idx;
    integer     r_latency;
    reg         RREADY_sampled;

    reg         w_active;
    reg  [31:0] w_addr;
    integer     w_len;
    integer     w_idx;
    reg         b_pending;
    reg         b_in_range;
    integer     b_latency;
    reg         BREADY_sampled;

    reg         ar_wait;
    reg  [31:0] ar_addr_hold;
    reg  [ 7:0] ar_len_hold;
    reg         aw_wait;
    reg  [31:0] aw_addr_hold;
    reg  [ 7:0] aw_len_hold;
    reg         w_wait;
    reg  [31:0] w_data_hold;
    reg  [ 3:0] w_strb_hold;
    reg         w_last_hold;

    reg  [31:0] ar_lo;
    reg  [31:0] ar_hi;
    reg  [31:0] wa;
    reg  [ 3:0] exp_strb;
    integer     bi;

    task proto_fail;
        input [8*64-1:0] msg;
        begin
            $display("FAIL t=%0t: AXI %0s", $time, msg);
            failures = failures + 1;
        end
    endtask

    // [lo, hi) 在 [base, base + len) 裡面
    function inside;
        input [31:0] lo;
        input [31:0] hi;
        input [31:0] base;
        input integer len;
        begin
            inside = (lo >= base) && (hi <= base + len);
        end
    endfunction

    function rd_allowed;
        input [31:0] lo;
        input [31:0] hi;
        begin
            case (cur_kind)
                0:       rd_allowed = inside(lo, hi, cur_tab, 1280);
                1:       rd_allowed = inside(lo, hi, cur_src, 4 * cur_in_words);
                default: rd_allowed = inside(lo, hi, cur_ga, cur_m * cur_k4) || inside(lo, hi, cur_gb, cur_gn * cur_k4);
            endcase
        end
    endfunction

    // SM_RUN 的寫入：第 r 列的前 cw 個 words
    function wr_allowed;
        input [31:0] a;
        integer off;
        begin
            if (cur_kind == 2) begin
                off        = (a - cur_gc) >> 2;
                wr_allowed = (a >= cur_gc) && (off < (cur_gn - 1) * cur_ldc + cur_m) && (off % cur_ldc < cur_m);
            end else if (cur_kind == 1) begin
                off        = a - cur_dst;
                wr_allowed = (a >= cur_dst) && (off / cur_stride < cur_rows) && (off % cur_stride < 4 * cur_cw);
            end else begin
                wr_allowed = 1'b0;
            end
        end
    endfunction

    function [3:0] strb_expected;
        input [31:0] a;
        integer off;
        begin
            if (cur_kind == 2) begin
                strb_expected = 4'b1111;
            end else begin
                off           = a - cur_dst;
                strb_expected = ((off % cur_stride) / 4 == cur_cw - 1) ? cur_last : 4'b1111;
            end
        end
    endfunction

    always @(posedge clk) begin
        RREADY_sampled <= RREADY;
        BREADY_sampled <= BREADY;
    end

    always @(posedge clk) begin
        if (rst_n) begin
            if (ar_wait && !(ARVALID && ARADDR == ar_addr_hold && ARLEN == ar_len_hold))
                proto_fail("AR changed before ARREADY");
            if (aw_wait && !(AWVALID && AWADDR == aw_addr_hold && AWLEN == aw_len_hold))
                proto_fail("AW changed before AWREADY");
            if (w_wait && !(WVALID && WDATA == w_data_hold && WSTRB == w_strb_hold && WLAST == w_last_hold))
                proto_fail("W changed before WREADY");
            ar_wait      = ARVALID && !ARREADY;
            ar_addr_hold = ARADDR;
            ar_len_hold  = ARLEN;
            aw_wait      = AWVALID && !AWREADY;
            aw_addr_hold = AWADDR;
            aw_len_hold  = AWLEN;
            w_wait       = WVALID && !WREADY;
            w_data_hold  = WDATA;
            w_strb_hold  = WSTRB;
            w_last_hold  = WLAST;

            if ((ARVALID || AWVALID || WVALID) && !run_active)
                proto_fail("request outside SM_LOAD / SM_RUN / RUN");

            if (ARVALID && ARREADY) begin
                if (ARSIZE != 3'b010 || ARBURST != 2'b01)
                    proto_fail("ARSIZE/ARBURST");
                if ({20'd0, ARADDR[11:0]} + 4 * (ARLEN + 1) > 4096)
                    proto_fail("read burst crosses 4 KiB");
                if (ARADDR[1:0] != 2'b00)
                    proto_fail("unaligned ARADDR");
                ar_lo = ARADDR;
                ar_hi = ARADDR + 4 * (ARLEN + 1);
                if (!rd_allowed(ar_lo, ar_hi))
                    proto_fail("read burst outside the inputs of this instruction");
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

            if (AWVALID && AWREADY) begin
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
                if (WLAST != (w_idx == w_len - 1))
                    proto_fail("WLAST position");
                wa = w_addr + 4 * w_idx;
                if (!wr_allowed(wa)) begin
                    proto_fail("W beat outside the output of this instruction");
                end else begin
                    exp_strb = strb_expected(wa);
                    if (WSTRB != exp_strb)
                        proto_fail("WSTRB");
                end
                if (in_range(wa)) begin
                    for (bi = 0; bi < 4; bi = bi + 1)
                        if (WSTRB[bi])
                            mem_wbyte(wa + bi, WDATA[8 * bi +: 8]);
                end else begin
                    b_in_range = 1'b0;
                end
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
                    RRESP = 2'b10;
                else
                    RRESP = in_range(r_addr + 4 * r_idx) ? 2'b00 : 2'b11;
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

    // 一條 CUSTOM-0。sm = 1 時 funct7[2] = 1（bit 0、1 和其他 bits 亂數，SM 不看）；
    // sm = 0 時 funct7 = 0（只用 int32 的 RUN）。funct3 = 7 的 funct7 全部亂數。
    // start 只拉一個 cycle，之後 rs1/rs2/funct 改成亂數。呼叫和回來時都在 negedge 之後。
    task cpu_raw;
        input         sm;
        input  [ 3:0] f3;
        input  [31:0] a;
        input  [31:0] b;
        output [31:0] result;
        integer timeout;
        integer before;
        integer gap;
        begin
            funct3_i = f3;
            funct7_i = $random(seed);
            if (f3[2:0] != 3'd7) begin
                if (sm) begin
                    funct7_i[2] = 1'b1;
                    funct7_i[3] = 1'b0;        // v3 Opt G：bit 3 = 1 是 SET_PF
                end else
                    funct7_i = 32'd0;
            end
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

            // 最長的 SM_RUN（1024 列、AXI stall）約 50 萬 cycles；卡住之後 NPU 不會再回應，直接結束
            timeout = 0;
            while (done_cnt == before && timeout < 3000000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (timeout >= 3000000) begin
                $display("FAIL: sm=%0d funct3=%0d never returned NPU_done", sm, f3);
                $display("FAILED: NPU hung");
                $finish;
            end
            result = done_value;

            gap = $unsigned($random(seed)) % 4;
            repeat (gap) @(negedge clk);
            if (gap >= 2 && done_cnt != before + 1) begin
                $display("FAIL: sm=%0d funct3=%0d returned %0d NPU_done pulses", sm, f3, done_cnt - before);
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

    task sm_set;
        input [31:0] idx;
        input [31:0] v;
        reg   [31:0] r;
        begin
            cpu_raw(1'b1, F3_SM_SET, idx, v, r);
            expect_eq("SM_SET rd", r, 32'd0);
        end
    endtask

    // ---------------- READ_CNT 不受 SM 影響 ----------------
    reg [31:0] cnt_pre [0:3];

    task read_cnts;
        input check;
        integer i;
        reg [31:0] v;
        begin
            for (i = 0; i < 4; i = i + 1) begin
                cpu_raw($random(seed) & 1, F3_READ_CNT, i, $random(seed), v);
                if (check)
                    expect_eq("READ_CNT after SM", v, cnt_pre[i]);
                cnt_pre[i] = v;
            end
        end
    endtask

    // ---------------- SM_LOAD、SM_RUN ----------------
    integer run_t0;
    integer run_lat;            // NPU 收到指令的 edge 到 tb 看到 NPU_done 的 edge
    integer w0;

    // exp_rd、exp_w < 0 時不檢查 beats（注入錯誤時）
    task sm_load;
        input  [31:0] tab;
        input  [31:0] exp_status;
        input integer exp_rd;
        reg    [31:0] st;
        begin
            read_cnts(1'b0);
            cur_kind    = 0;
            cur_tab     = tab;
            rd_beat_cnt = 0;
            b_resp_cnt  = 0;
            w0          = w_count;
            run_active  = (exp_status != 32'd2);
            cpu_raw(1'b1, F3_SM_LOAD, tab, $random(seed), st);
            run_active  = 1'b0;
            expect_eq("SM_LOAD status", st, exp_status);
            if (exp_rd >= 0)
                expect_eq("SM_LOAD read beats", rd_beat_cnt, exp_rd);
            expect_eq("SM_LOAD write beats", w_count - w0, 0);
            read_cnts(1'b1);
            fault_rd_pos   = -1;
            fault_wr_burst = -1;
        end
    endtask

    task sm_run;
        input  [31:0] exp_status;
        input integer exp_rd;
        input integer exp_w;
        reg    [31:0] st;
        begin
            read_cnts(1'b0);
            cur_kind    = 1;
            rd_beat_cnt = 0;
            b_resp_cnt  = 0;
            w0          = w_count;
            run_active  = (exp_status != 32'd2);
            run_t0      = $time;
            cpu_raw(1'b1, F3_SM_RUN, $random(seed), $random(seed), st);
            run_lat     = (done_t - run_t0 + 5) / 10;
            run_active  = 1'b0;
            expect_eq("SM_RUN status", st, exp_status);
            if (exp_rd >= 0)
                expect_eq("SM_RUN read beats", rd_beat_cnt, exp_rd);
            if (exp_w >= 0)
                expect_eq("SM_RUN write beats", w_count - w0, exp_w);
            if (st !== exp_status)
                $display("      rows=%0d cols=%0d stride=%0d mode=%0d", cur_rows, cur_cols, cur_stride, cur_mode);
            read_cnts(1'b1);
            fault_rd_pos   = -1;
            fault_wr_burst = -1;
        end
    endtask

    // ---------------- 插在 SM_LOAD、SM_RUN 之間的 gemm RUN（int32） ----------------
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
                av  = mem_byte(cur_ga + m * cur_k4 + k);
                bv  = mem_byte(cur_gb + n * cur_k4 + k);
                acc = acc + (av + cur_ao) * (bv + cur_bo);
            end
            ref_c = acc;
        end
    endfunction

    integer gemm_runs;

    task gemm_run;
        integer i;
        integer n;
        integer m;
        integer bad;
        reg [31:0] r;
        reg [31:0] st;
        begin
            cur_ga  = GA_AREA;
            cur_gb  = GB_AREA;
            cur_gc  = GC_AREA;
            cur_m   = 1 + ($unsigned($random(seed)) % 8);
            cur_k   = 1 + ($unsigned($random(seed)) % 20);
            cur_k4  = (cur_k + 3) / 4 * 4;
            cur_gn  = 1 + ($unsigned($random(seed)) % 4);
            cur_ldc = cur_m + ($unsigned($random(seed)) % 3);
            cur_ao  = $signed($unsigned($random(seed)) % 257) - 128;
            cur_bo  = $signed($unsigned($random(seed)) % 257) - 128;
            for (i = 0; i < cur_m * cur_k4 / 4; i = i + 1)
                mem[widx(cur_ga) + i] = $random(seed);
            for (i = 0; i < cur_gn * cur_k4 / 4; i = i + 1)
                mem[widx(cur_gb) + i] = $random(seed);
            for (i = 0; i < cur_gn * cur_ldc + 4; i = i + 1)
                mem[widx(cur_gc) + i] = 32'h5A5A_5A5A;
            cpu_raw(1'b0, F3_SET_A, cur_ga, $random(seed), r);
            cpu_raw(1'b0, F3_SET_B, cur_gb, $random(seed), r);
            cpu_raw(1'b0, F3_SET_C, cur_gc, $random(seed), r);
            cpu_raw(1'b0, F3_SET_MK, cur_m, cur_k, r);
            cpu_raw(1'b0, F3_SET_NL, cur_gn, cur_ldc, r);
            cpu_raw(1'b0, F3_SET_OFS, cur_ao, cur_bo, r);
            cur_kind    = 2;
            run_active  = 1'b1;
            cpu_raw(1'b0, F3_RUN, $random(seed), $random(seed), st);
            run_active  = 1'b0;
            expect_eq("gemm RUN status", st, 32'd0);
            bad = 0;
            for (n = 0; n < cur_gn; n = n + 1)
                for (m = 0; m < cur_ldc; m = m + 1)
                    if (mem[widx(cur_gc) + n * cur_ldc + m] !== ((m < cur_m) ? ref_c(n, m) : 32'h5A5A_5A5A))
                        bad = bad + 1;
            if (mem[widx(cur_gc) + cur_gn * cur_ldc] !== 32'h5A5A_5A5A)
                bad = bad + 1;
            if (bad != 0) begin
                $display("FAIL gemm RUN between SM_LOAD and SM_RUN: %0d words differ", bad);
                failures = failures + 1;
            end
            gemm_runs = gemm_runs + 1;
        end
    endtask

    // ---------------- 測資 ----------------
    integer     fd;
    integer     code;
    reg  [8*8-1:0] v_tag;
    reg  [31:0] v_rows;
    reg  [31:0] v_cols;
    reg  [31:0] v_stride;
    reg  [31:0] v_mode;
    reg  [31:0] v_src_lo;
    reg  [31:0] v_dst_lo;
    reg  [31:0] v_status;
    reg  [31:0] e_out [0:32767];
    reg  [31:0] o_salt;
    integer     guard_lo;
    integer     guard_hi;
    integer     case_no;
    integer     n_ok;
    integer     n_bad;
    integer     n_fault;
    integer     n_rep;
    integer     bert_cycles;
    integer     bert_rep_cycles;

    function [7:0] sentinel;
        input [31:0] a;
        reg   [31:0] h;
        begin
            h        = (a * 32'h9E37_79B1) ^ o_salt;
            sentinel = h[23:16];
        end
    endfunction

    // dst 前 16 bytes 到最後一列之後 16 bytes 先填 sentinel
    task fill_guard;
        integer a;
        begin
            o_salt   = $random(seed);
            guard_lo = cur_dst - 16;
            guard_hi = cur_dst + (cur_rows - 1) * cur_stride + 4 * cur_cw + 16;
            for (a = guard_lo; a < guard_hi; a = a + 1)
                mem_wbyte(a, sentinel(a));
        end
    endtask

    // 每一列的前 C 個 bytes 是答案，其他都要是 sentinel
    task check_out;
        integer a;
        integer off;
        integer r;
        integer c;
        integer bad;
        integer bad_guard;
        reg [31:0] w;
        reg [ 7:0] e;
        begin
            bad       = 0;
            bad_guard = 0;
            for (a = guard_lo; a < guard_hi; a = a + 1) begin
                off = a - cur_dst;
                if (off >= 0 && (off / cur_stride) < cur_rows && (off % cur_stride) < cur_cols) begin
                    r = off / cur_stride;
                    c = off % cur_stride;
                    w = e_out[r * cur_cw + c / 4];
                    e = w[8 * (c % 4) +: 8];
                    if (mem_byte(a) !== e) begin
                        if (bad < 5)
                            $display("FAIL case %0d: row %0d col %0d got %0d expected %0d", case_no, r, c,
                                     $signed(mem_byte(a)), $signed(e));
                        bad = bad + 1;
                    end
                end else if (mem_byte(a) !== sentinel(a)) begin
                    if (bad_guard < 5)
                        $display("FAIL case %0d: byte at dst%+0d (outside the rows' first C bytes) changed", case_no, off);
                    bad_guard = bad_guard + 1;
                end
            end
            if (bad != 0 || bad_guard != 0) begin
                $display("FAIL case %0d: %0d output bytes wrong, %0d guard bytes changed (rows=%0d cols=%0d stride=%0d mode=%0d)",
                         case_no, bad, bad_guard, cur_rows, cur_cols, cur_stride, cur_mode);
                failures = failures + 1;
            end
        end
    endtask

    // SM_SET：idx 0–5 打亂後送，中間夾一些不認得的 idx（要被忽略）
    task send_sets;
        integer i;
        integer k;
        integer t;
        integer order [0:5];
        reg [31:0] val [0:5];
        begin
            val[0] = cur_src;
            val[1] = cur_dst;
            val[2] = v_stride;
            val[3] = v_cols;
            val[4] = v_rows;
            val[5] = v_mode;
            for (i = 0; i < 6; i = i + 1)
                order[i] = i;
            for (i = 5; i > 0; i = i - 1) begin
                k        = $unsigned($random(seed)) % (i + 1);
                t        = order[i];
                order[i] = order[k];
                order[k] = t;
            end
            for (i = 0; i < 6; i = i + 1) begin
                if (($random(seed) & 3) == 0)
                    sm_set(6 + ($unsigned($random(seed)) % 200), $random(seed));
                if (($random(seed) & 7) == 0)
                    sm_set(order[i] + 256 * (1 + ($unsigned($random(seed)) % 1000)), $random(seed));
                sm_set(order[i], val[order[i]]);
            end
        end
    endtask

    task sm_case;
        integer i;
        integer rows_in;
        reg [31:0] w;
        reg [31:0] tab;
        reg [31:0] st;
        begin
            case_no    = case_no + 1;
            code       = $fscanf(fd, "%h %h %h %h %h %h %h\n", v_rows, v_cols, v_stride, v_mode, v_src_lo, v_dst_lo, v_status);
            cur_rows   = v_rows;
            cur_cols   = v_cols;
            cur_stride = v_stride;
            cur_mode   = v_mode;
            cur_cw     = (v_cols + 3) / 4;
            case (v_cols[1:0])
                2'd1:    cur_last = 4'b0001;
                2'd2:    cur_last = 4'b0011;
                2'd3:    cur_last = 4'b0111;
                default: cur_last = 4'b1111;
            endcase
            rows_in      = v_mode[0] ? 1 : v_rows;
            cur_in_words = (rows_in * v_cols + 3) / 4;
            cur_src      = SRC_AREA + v_src_lo;
            cur_dst      = DST_AREA + v_dst_lo;
            stall_mode   = (case_no <= 2) ? 0 : ($random(seed) & 1);   // 前兩個（BERT 的大小）量 cycles

            tab = TAB_AREA + 4 * ($unsigned($random(seed)) % 256);
            for (i = 0; i < 320; i = i + 1) begin
                code = $fscanf(fd, "%h\n", w);
                mem[widx(tab) + i] = w;
            end
            for (i = 0; i < cur_in_words; i = i + 1) begin
                code = $fscanf(fd, "%h\n", w);
                mem_wbyte(cur_src + 4 * i,     w[ 7: 0]);
                mem_wbyte(cur_src + 4 * i + 1, w[15: 8]);
                mem_wbyte(cur_src + 4 * i + 2, w[23:16]);
                mem_wbyte(cur_src + 4 * i + 3, w[31:24]);
            end
            if (v_status == 32'd0)
                for (i = 0; i < v_rows * cur_cw; i = i + 1)
                    code = $fscanf(fd, "%h\n", e_out[i]);

            sm_load(tab, 32'd0, 320);
            if (($random(seed) & 3) == 0)
                gemm_run;
            send_sets;

            if (v_status != 32'd0) begin
                sm_run(v_status, 0, 0);
                n_bad = n_bad + 1;
            end else begin
                fill_guard;
                sm_run(32'd0, cur_in_words, v_rows * cur_cw);
                check_out;
                n_ok = n_ok + 1;
                if (v_mode[0])
                    n_rep = n_rep + 1;
                if (v_rows == 1000 && v_cols == 125 && !stall_mode) begin
                    if (v_mode[0])
                        bert_rep_cycles = run_lat;
                    else
                        bert_cycles = run_lat;
                end

                // 每 7 個 case 注入一次 AXI 錯誤，再重跑一次要正確（table 和參數都還在）
                if (case_no % 7 == 0) begin
                    if (case_no % 14 == 0)
                        fault_rd_pos = $unsigned($random(seed)) % cur_in_words;
                    else
                        fault_wr_burst = $unsigned($random(seed)) % v_rows;
                    sm_run(32'd1, -1, -1);
                    fill_guard;
                    sm_run(32'd0, cur_in_words, v_rows * cur_cw);
                    check_out;
                    n_fault = n_fault + 1;
                end
            end
        end
    endtask

    // SM_LOAD 的 address 沒對齊、table 讀錯、funct3 = 3–6
    task misc_checks;
        reg [31:0] r;
        integer f;
        begin
            sm_load(TAB_AREA + 1, 32'd2, 0);
            sm_load(TAB_AREA + 2, 32'd2, 0);
            sm_load(TAB_AREA + 32'h8000_0003, 32'd2, 0);
            for (f = 3; f <= 6; f = f + 1) begin
                cpu_raw(1'b1, f, $random(seed), $random(seed), r);
                expect_eq("SM funct3 3-6 rd", r, 32'd0);
            end
            fault_rd_pos = 100;
            sm_load(TAB_AREA, 32'd1, -1);
        end
    endtask

    reg [1023:0] vec_path;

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
        w_count        = 0;
        run_active     = 1'b0;
        cur_kind       = 0;
        op_pending     = 1'b0;
        done_cnt       = 0;
        done_value     = 32'd0;
        seed           = 32'h5EED_50F7;
        failures       = 0;
        ops            = 0;
        gemm_runs      = 0;
        n_ok           = 0;
        n_bad          = 0;
        n_fault        = 0;
        n_rep          = 0;
        case_no        = 0;
        bert_cycles    = 0;
        bert_rep_cycles = 0;

        if (!$value$plusargs("vectors=%s", vec_path)) begin
            $display("FAIL: +vectors=<file> is required");
            $finish;
        end

        repeat (4) @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(negedge clk);

        misc_checks;

        fd = $fopen(vec_path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %0s", vec_path);
            failures = failures + 1;
        end else begin
            code = $fscanf(fd, "%s", v_tag);
            while (code == 1) begin
                if (v_tag == "SM") begin
                    sm_case;
                end else begin
                    $display("FAIL: unknown tag %0s", v_tag);
                    failures = failures + 1;
                    code = 0;
                end
                if (code != 0)
                    code = $fscanf(fd, "%s", v_tag);
            end
            $fclose(fd);
        end

        if (n_ok == 0 || n_bad == 0 || n_fault == 0 || n_rep == 0 || gemm_runs == 0) begin
            $display("FAIL: ok %0d, rejected %0d, faults %0d, repeat %0d, gemm %0d", n_ok, n_bad, n_fault, n_rep, gemm_runs);
            failures = failures + 1;
        end
        if (bert_cycles > 0)
            $display("NOTE: 1000 rows x 125 (no AXI stall): SM_RUN %0d cycles (%0d per row); repeat mode %0d cycles",
                     bert_cycles, bert_cycles / 1000, bert_rep_cycles);
        if (failures == 0)
            $display("PASS: %0d SM cases (%0d rejected, %0d repeat), %0d AXI faults, %0d gemm RUNs between, %0d instructions",
                     n_ok + n_bad, n_bad, n_rep, n_fault, gemm_runs, ops);
        else
            $display("FAILED: %0d failures", failures);
        $finish;
    end

endmodule
