`timescale 1ns / 1ps

// Opt 5 的 LayerNorm（funct7[1] = 1 的 LN_SET、LN_RUN、LN_RD_SUM、LN_SET_MEAN、LN_SET_RS）：
// 模擬 CPU 送指令給 NPU top，用可讀可寫的 AXI4 memory model 跑三個 pass，
// 結果對照 gen_ln_vectors.cc 用 C model（sw/project/npu_emu.cc）產生的測資，C model 本身已經和 TFLM 的 kernel 比過。
// 同時檢查：
//   - 每個 pass 之後的 S[r]、pass 3 寫出的 out 和 C model bit-exact，out 前後的 words 不能被動到
//   - 每個 pass 讀寫的 beats：pass 1 讀 R·C/4（ADD 開著再加 R·C/4），pass 2 沒有 AXI，pass 3 讀 C/2、寫 R·C/4
//   - AXI protocol：VALID 之後訊號不變、不跨 4 KiB、WLAST 位置、WSTRB = 1111、LN_RUN 和 RUN 以外沒有 request、
//     位址都在 in1、in2、gamma、beta、out 的範圍內
//   - 參數不合法時三個 pass 都回 status 2、不發 AXI request；pass 不是 1–3 也回 status 2
//   - LN_SET 不認得的 idx 忽略（包含 idx + 128·k 這種只差高位的值），同一個 field 最後一次 SET 為準
//   - v3 Opt I：FLAGS bit 1 / bit 2 開著時 pass 1 / pass 2 之後每一列的 LN_RD_Q 和 C model 一樣；
//     pass 1 OK 的列 MEAN 由 NPU 寫（tb 只對 OK = 0 的列送 LN_SET_MEAN，pass 2 的 S 會用到）；LN_RD_Q row ≥ 128 讀回 0
//   - LN_RD_SUM、LN_SET_MEAN、LN_SET_RS 的 row ≥ 128：讀回 0、寫入忽略（不會 wrap 到 row & 127）
//   - AXI 出錯（R 或 B 回 SLVERR）回 status 1，之後重跑要正常；pass 3 寫出錯時 X 已經改了，要從 pass 1 重來
//   - pass 之間插入 gemm 的 RUN：AXI master 切換正確、C 正確，LN 的 X、S、MEAN、RS 不受影響；
//     LN_RUN 不動 READ_CNT 的 counters
// LND 的 case 是陳彥儒從 host model 匯出的真實資料：in1、in2、gamma、beta 從檔案讀進 memory，
// S1、S2、out 的答案直接是 TFLM 的結果（不經過 C model），一半的 case 開 AXI stall。
// 用法：vvp ln_tb.vvp +vectors=<gen_ln_vectors 的輸出>
module ln_tb;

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

    // funct7[1] = 1
    localparam F3_LN_SET      = 4'd0;
    localparam F3_LN_RUN      = 4'd1;
    localparam F3_LN_RD_SUM   = 4'd2;
    localparam F3_LN_SET_MEAN = 4'd3;
    localparam F3_LN_SET_RS   = 4'd4;
    localparam F3_LN_RD_Q     = 4'd5;     // v3 Opt I
    // funct7 = 0
    localparam F3_SET_A    = 4'd0;
    localparam F3_SET_B    = 4'd1;
    localparam F3_SET_C    = 4'd2;
    localparam F3_SET_MK   = 4'd3;
    localparam F3_RUN      = 4'd4;
    localparam F3_SET_NL   = 4'd5;
    localparam F3_SET_OFS  = 4'd6;
    localparam F3_READ_CNT = 4'd7;

    // memory 配置：每一區前面留 4 KB 給隨機的起點
    localparam [31:0] BASE      = 32'h8000_0000;
    localparam        MEM_WORDS = 81920;          // 320 KiB
    localparam [31:0] IN1_AREA  = BASE + 32'h0000_1000;
    localparam [31:0] IN2_AREA  = BASE + 32'h0001_4000;
    localparam [31:0] OUT_AREA  = BASE + 32'h0002_8000;
    localparam [31:0] G_AREA    = BASE + 32'h0003_C000;
    localparam [31:0] B_AREA    = BASE + 32'h0003_E000;
    localparam [31:0] GA_AREA   = BASE + 32'h0004_0000;   // gemm 的 A、B、C
    localparam [31:0] GB_AREA   = BASE + 32'h0004_2000;
    localparam [31:0] GC_AREA   = BASE + 32'h0004_4000;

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
            w                 = mem[widx(a)];
            w[8 * a[1:0] +: 8] = v;
            mem[widx(a)]      = w;
        end
    endtask

    // ---------------- 這次 RUN 的設定 ----------------
    reg         cur_gemm;       // 0：LN_RUN，1：gemm 的 RUN
    integer     cur_pass;
    reg  [31:0] cur_in1;
    reg  [31:0] cur_in2;
    reg  [31:0] cur_out;
    reg  [31:0] cur_g;
    reg  [31:0] cur_b;
    integer     cur_rows;
    integer     cur_cols;
    integer     cur_n;          // R·C
    reg         cur_add;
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

    // ---------------- AXI slave model（和 NPU_tb.v 一樣，位址範圍改成 LN 的） ----------------
    integer stall_mode;
    integer fault_rd_pos;       // 這次 RUN 的第幾個 R beat 回 SLVERR，-1 = 不注入
    integer fault_wr_burst;     // 這次 RUN 的第幾個 B response 回 SLVERR，-1 = 不注入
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
            if (cur_gemm)
                rd_allowed = inside(lo, hi, cur_ga, cur_m * cur_k4) || inside(lo, hi, cur_gb, cur_gn * cur_k4);
            else if (cur_pass == 1)
                rd_allowed = inside(lo, hi, cur_in1, cur_n) || (cur_add && inside(lo, hi, cur_in2, cur_n));
            else if (cur_pass == 3)
                rd_allowed = inside(lo, hi, cur_g, cur_cols) || inside(lo, hi, cur_b, cur_cols);
            else
                rd_allowed = 1'b0;
        end
    endfunction

    function wr_allowed;
        input [31:0] a;
        integer off;
        begin
            if (cur_gemm) begin
                off        = (a - cur_gc) >> 2;
                wr_allowed = (a >= cur_gc) && (off < (cur_gn - 1) * cur_ldc + cur_m) && (off % cur_ldc < cur_m);
            end else begin
                wr_allowed = (cur_pass == 3) && inside(a, a + 4, cur_out, cur_n);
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
                proto_fail("request outside a RUN");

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
                    proto_fail("read burst outside the inputs of this RUN");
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
                if (WSTRB != 4'b1111)
                    proto_fail("WSTRB != 1111");
                if (WLAST != (w_idx == w_len - 1))
                    proto_fail("WLAST position");
                wa = w_addr + 4 * w_idx;
                if (!wr_allowed(wa))
                    proto_fail("W beat outside the output of this RUN");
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

    // 一條 CUSTOM-0。ln = 1 時 funct7[1] = 1、funct7[2] = 0（其他 bits 亂數，LN 不看 bit 0；bit 2 = 1 是 softmax）；
    // ln = 0 時 funct7[1] = 0，funct3 = 0、1、2、4 再給 funct7[0] = 0（只用 int32 的 RUN）。funct3 = 7 的 funct7 全部亂數。
    // start 只拉一個 cycle，之後 rs1/rs2/funct 改成亂數。呼叫和回來時都在 negedge 之後。
    task cpu_raw;
        input         ln;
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
                funct7_i[1] = ln;
                funct7_i[2] = 1'b0;            // v3 Opt E：bit 2 = 1 是 softmax 的指令
                funct7_i[3] = 1'b0;            // v3 Opt G：bit 3 = 1 是 SET_PF
                if (!ln && (f3[2:0] == 3'd0 || f3[2:0] == 3'd1 || f3[2:0] == 3'd2 || f3[2:0] == 3'd4))
                    funct7_i[0] = 1'b0;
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

            // 最長的 pass 約 8.3 萬 cycles；卡住之後 NPU 不會再回應，直接結束
            timeout = 0;
            while (done_cnt == before && timeout < 1000000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (timeout >= 1000000) begin
                $display("FAIL: ln=%0d funct3=%0d never returned NPU_done", ln, f3);
                $display("FAILED: NPU hung");
                $finish;
            end
            result = done_value;

            gap = $unsigned($random(seed)) % 4;
            repeat (gap) @(negedge clk);
            if (gap >= 2 && done_cnt != before + 1) begin
                $display("FAIL: ln=%0d funct3=%0d returned %0d NPU_done pulses", ln, f3, done_cnt - before);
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

    task ln_set;
        input [31:0] idx;
        input [31:0] v;
        reg   [31:0] r;
        begin
            cpu_raw(1'b1, F3_LN_SET, idx, v, r);
            expect_eq("LN_SET rd", r, 32'd0);
        end
    endtask

    // ---------------- READ_CNT 不受 LN_RUN 影響 ----------------
    reg [31:0] cnt_pre [0:3];

    task read_cnts;
        input check;
        integer i;
        reg [31:0] v;
        begin
            for (i = 0; i < 4; i = i + 1) begin
                cpu_raw($random(seed) & 1, F3_READ_CNT, i, $random(seed), v);
                if (check)
                    expect_eq("READ_CNT after LN_RUN", v, cnt_pre[i]);
                cnt_pre[i] = v;
            end
        end
    endtask

    // ---------------- LN_RUN ----------------
    integer run_t0;
    integer run_lat;            // NPU 收到 LN_RUN 的 edge 到 tb 看到 NPU_done 的 edge
    integer rd0;
    integer w0;

    // 一個 pass。exp_rd、exp_w < 0 時不檢查 beats（注入錯誤時）
    task ln_run;
        input  [31:0] pass;
        input  [31:0] exp_status;
        input integer exp_rd;
        input integer exp_w;
        reg    [31:0] st;
        begin
            read_cnts(1'b0);
            cur_gemm    = 1'b0;
            cur_pass    = pass;
            rd_beat_cnt = 0;
            b_resp_cnt  = 0;
            w0          = w_count;
            run_active  = (exp_status != 32'd2);
            run_t0      = $time;
            cpu_raw(1'b1, F3_LN_RUN, pass, $random(seed), st);
            run_lat     = (done_t - run_t0 + 5) / 10;
            run_active  = 1'b0;
            expect_eq("LN_RUN status", st, exp_status);
            if (exp_rd >= 0)
                expect_eq("LN_RUN read beats", rd_beat_cnt, exp_rd);
            if (exp_w >= 0)
                expect_eq("LN_RUN write beats", w_count - w0, exp_w);
            if (st !== exp_status)
                $display("      pass %0d R=%0d C=%0d add=%0d", pass, cur_rows, cur_cols, cur_add);
            read_cnts(1'b1);
            fault_rd_pos   = -1;
            fault_wr_burst = -1;
        end
    endtask

    // ---------------- 測資 ----------------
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

    reg  [31:0] qv      [0:62];
    reg  [ 7:0] e_mean  [0:127];
    reg  [ 7:0] e_rs    [0:127];
    reg  [ 8:0] e_q1    [0:127];    // v3 Opt I：pass 1、2 之後 LN_RD_Q 的值
    reg  [ 8:0] e_q2    [0:127];
    reg  [31:0] mqv     [0:7];      // LN_SET idx 8–15
    reg  [31:0] e_s1    [0:127];
    reg  [31:0] e_s2    [0:127];
    reg  [31:0] e_out   [0:16383];
    reg  [31:0] o_salt;

    function [31:0] sentinel;
        input [31:0] a;
        begin
            sentinel = (a * 32'h9E37_79B1) ^ o_salt;
        end
    endfunction

    task fill_ln;
        input [31:0] data_seed;
        integer i;
        reg [7:0] v;
        begin
            xs = data_seed;
            for (i = 0; i < cur_n; i = i + 1) begin
                xs_byte(v);
                mem_wbyte(cur_in1 + i, v);
            end
            for (i = 0; i < cur_n; i = i + 1) begin
                xs_byte(v);
                mem_wbyte(cur_in2 + i, v);
            end
            for (i = 0; i < cur_cols; i = i + 1) begin
                xs_byte(v);
                mem_wbyte(cur_g + i, v);
            end
            for (i = 0; i < cur_cols; i = i + 1) begin
                xs_byte(v);
                mem_wbyte(cur_b + i, v);
            end
            fill_guard;
        end
    endtask

    // out 和前後各 4 個 words 先填 sentinel，沒寫到或寫到範圍外都看得出來
    task fill_guard;
        integer i;
        begin
            o_salt = $random(seed);
            for (i = widx(cur_out) - 4; i < widx(cur_out) + cur_n / 4 + 4; i = i + 1)
                mem[i] = sentinel(BASE + 4 * i);
        end
    endtask

    // LND：資料的 words 接在 out 後面（in1、ADD 開著才有 in2、gamma、beta），address 都 word aligned
    task load_gold;
        integer i;
        reg [31:0] w;
        begin
            for (i = 0; i < cur_n / 4; i = i + 1) begin
                code = $fscanf(fd, "%h\n", w);
                mem[widx(cur_in1) + i] = w;
            end
            if (cur_add)
                for (i = 0; i < cur_n / 4; i = i + 1) begin
                    code = $fscanf(fd, "%h\n", w);
                    mem[widx(cur_in2) + i] = w;
                end
            for (i = 0; i < cur_cols / 4; i = i + 1) begin
                code = $fscanf(fd, "%h\n", w);
                mem[widx(cur_g) + i] = w;
            end
            for (i = 0; i < cur_cols / 4; i = i + 1) begin
                code = $fscanf(fd, "%h\n", w);
                mem[widx(cur_b) + i] = w;
            end
            fill_guard;
        end
    endtask

    // LN_SET 的順序：0–15 再 63 個量化參數，打亂後送
    reg [31:0] set_idx [0:78];

    function [31:0] q_idx;
        input integer j;        // 0–62
        begin
            q_idx = 16 + 16 * (j / 9) + (j % 9);
        end
    endfunction

    function [31:0] set_value;
        input [31:0] idx;
        begin
            case (idx)
                32'd0:   set_value = cur_in1;
                32'd1:   set_value = cur_in2;
                32'd2:   set_value = cur_out;
                32'd3:   set_value = cur_g;
                32'd4:   set_value = cur_b;
                32'd5:   set_value = v_rows;
                32'd6:   set_value = v_cols;
                32'd7:   set_value = v_flags;
                32'd8, 32'd9, 32'd10, 32'd11, 32'd12, 32'd13, 32'd14, 32'd15:
                         set_value = mqv[idx - 8];
                default: set_value = qv[((idx - 16) / 16) * 9 + (idx % 16)];
            endcase
        end
    endfunction

    // 合法的 field 先 SET 一個不合法的值，之後才 SET 真正的值
    function [31:0] bad_value;
        input integer field;
        begin
            case (field)
                0, 1:    bad_value = ($random(seed) & 1) ? 32'd129 : -32'sd129;
                2:       bad_value = ($random(seed) & 1) ? 32'd128 : -32'sd129;
                3, 5, 7: bad_value = 32'h8000_0000 | $random(seed);
                default: bad_value = ($random(seed) & 1) ? 32'd1 : -32'sd32;
            endcase
        end
    endfunction

    task send_sets;
        integer i;
        integer j;
        integer f;
        reg [31:0] t;
        begin
            // 1/3 的機率：幾個 field 先給不合法的值
            if (($unsigned($random(seed)) % 3) == 0) begin
                for (i = 0; i < 3; i = i + 1) begin
                    j = $unsigned($random(seed)) % 63;
                    f = j % 9;
                    ln_set(q_idx(j), bad_value(f));
                end
            end
            for (i = 0; i < 16; i = i + 1)
                set_idx[i] = i;
            for (i = 0; i < 63; i = i + 1)
                set_idx[16 + i] = q_idx(i);
            for (i = 78; i > 0; i = i - 1) begin
                j          = $unsigned($random(seed)) % (i + 1);
                t          = set_idx[i];
                set_idx[i] = set_idx[j];
                set_idx[j] = t;
            end
            for (i = 0; i < 79; i = i + 1)
                ln_set(set_idx[i], set_value(set_idx[i]));
            // 不認得的 idx：只差高位、field 9–15、≥ 128，都不能改到任何參數（idx 8–15 是 v3 Opt I 的 k、b）
            for (i = 0; i < 6; i = i + 1) begin
                j = $unsigned($random(seed)) % 79;
                case ($unsigned($random(seed)) % 4)
                    0: ln_set(set_idx[j] + 32'd128 * (1 + ($unsigned($random(seed)) % 8)), $random(seed));
                    1: ln_set(set_idx[j] | 32'h8000_0000, $random(seed));
                    2: ln_set(16 + 16 * ($unsigned($random(seed)) % 7) + 9 + ($unsigned($random(seed)) % 7), $random(seed));
                    default: ln_set(128 + ($unsigned($random(seed)) % 1000), $random(seed));
                endcase
            end
            // LN_RD_Q 的 row ≥ 128 讀回 0；funct3 = 6 不做事
            cpu_raw(1'b1, F3_LN_RD_Q, 128 + ($unsigned($random(seed)) % 128), $random(seed), t);
            expect_eq("LN_RD_Q row >= 128", t, 32'd0);
            cpu_raw(1'b1, F3_LN_RD_Q, 32'hFFFF_FF80 | ($random(seed) & 127), $random(seed), t);
            expect_eq("LN_RD_Q row 2^32 - k", t, 32'd0);
            cpu_raw(1'b1, 4'd6, $random(seed), $random(seed), t);
            expect_eq("LN funct3 = 6 rd", t, 32'd0);
        end
    endtask

    task check_sums;
        input integer which;    // 1 或 2
        integer r;
        reg [31:0] v;
        begin
            for (r = 0; r < cur_rows; r = r + 1) begin
                cpu_raw(1'b1, F3_LN_RD_SUM, r, $random(seed), v);
                if (v !== (which == 1 ? e_s1[r] : e_s2[r])) begin
                    $display("FAIL pass %0d S[%0d]: got %0d, expected %0d (R=%0d C=%0d)", which, r, $signed(v),
                             $signed(which == 1 ? e_s1[r] : e_s2[r]), cur_rows, cur_cols);
                    failures = failures + 1;
                end
            end
            cpu_raw(1'b1, F3_LN_RD_SUM, 128 + ($unsigned($random(seed)) % 128), $random(seed), v);
            expect_eq("LN_RD_SUM row >= 128", v, 32'd0);
            cpu_raw(1'b1, F3_LN_RD_SUM, 32'hFFFF_FF80 | ($random(seed) & 127), $random(seed), v);
            expect_eq("LN_RD_SUM row 2^32 - k", v, 32'd0);
        end
    endtask

    // MEAN 或 RS 的值，順序隨機；row ≥ 128 的寫入（低 7 bits 是真的 row）不能蓋掉
    task set_rows;
        input is_rs;
        integer i;
        integer r0;
        reg [31:0] t;
        begin
            r0 = $unsigned($random(seed)) % cur_rows;
            for (i = 0; i < cur_rows; i = i + 1) begin
                cpu_raw(1'b1, is_rs ? F3_LN_SET_RS : F3_LN_SET_MEAN, (r0 + i) % cur_rows,
                        {$random(seed), is_rs ? e_rs[(r0 + i) % cur_rows] : e_mean[(r0 + i) % cur_rows]}, t);
                expect_eq("LN_SET_MEAN/RS rd", t, 32'd0);
            end
            for (i = 0; i < 2; i = i + 1) begin
                cpu_raw(1'b1, is_rs ? F3_LN_SET_RS : F3_LN_SET_MEAN,
                        (128 << ($unsigned($random(seed)) % 24)) | ($unsigned($random(seed)) % cur_rows), $random(seed), t);
                expect_eq("LN_SET_MEAN/RS row >= 128 rd", t, 32'd0);
            end
        end
    endtask

    // v3 Opt I：每一列的 LN_RD_Q
    task check_q;
        input integer which;    // 1 或 2
        integer r;
        reg [31:0] v;
        begin
            for (r = 0; r < cur_rows; r = r + 1) begin
                cpu_raw(1'b1, F3_LN_RD_Q, r, $random(seed), v);
                if (v !== {23'd0, (which == 1 ? e_q1[r] : e_q2[r])}) begin
                    $display("FAIL pass %0d LN_RD_Q[%0d]: got %h, expected %h (R=%0d C=%0d)", which, r, v,
                             which == 1 ? e_q1[r] : e_q2[r], cur_rows, cur_cols);
                    failures = failures + 1;
                end
            end
            n_q_rows = n_q_rows + cur_rows;
        end
    endtask

    // v3 Opt I：pass 1 的 OK = 0 的列才送 LN_SET_MEAN（其他列 NPU 寫好了）
    task set_means_not_ok;
        integer r;
        reg [31:0] t;
        begin
            for (r = 0; r < cur_rows; r = r + 1) begin
                if (!e_q1[r][8]) begin
                    cpu_raw(1'b1, F3_LN_SET_MEAN, r, {$random(seed), e_mean[r]}, t);
                    n_q_cpu = n_q_cpu + 1;
                end
            end
        end
    endtask

    task check_out;
        integer i;
        integer bad;
        begin
            bad = 0;
            for (i = 0; i < cur_n / 4; i = i + 1) begin
                if (mem[widx(cur_out) + i] !== e_out[i]) begin
                    if (bad < 4)
                        $display("FAIL out word %0d: got %h, expected %h (R=%0d C=%0d)", i,
                                 mem[widx(cur_out) + i], e_out[i], cur_rows, cur_cols);
                    bad = bad + 1;
                end
            end
            for (i = 1; i <= 4; i = i + 1) begin
                if (mem[widx(cur_out) - i] !== sentinel(cur_out - 4 * i) ||
                    mem[widx(cur_out) + cur_n / 4 - 1 + i] !== sentinel(cur_out + cur_n - 4 + 4 * i))
                    bad = bad + 1;
            end
            if (bad != 0) begin
                $display("FAIL out: %0d words differ", bad);
                failures = failures + 1;
            end
        end
    endtask

    // ---------------- 插在 pass 之間的 gemm RUN（int32） ----------------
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
            cur_gemm    = 1'b1;
            run_active  = 1'b1;
            cpu_raw(1'b0, F3_RUN, $random(seed), $random(seed), st);
            run_active  = 1'b0;
            cur_gemm    = 1'b0;
            expect_eq("gemm RUN status", st, 32'd0);
            bad = 0;
            for (n = 0; n < cur_gn; n = n + 1)
                for (m = 0; m < cur_ldc; m = m + 1)
                    if (mem[widx(cur_gc) + n * cur_ldc + m] !== ((m < cur_m) ? ref_c(n, m) : 32'h5A5A_5A5A))
                        bad = bad + 1;
            if (mem[widx(cur_gc) + cur_gn * cur_ldc] !== 32'h5A5A_5A5A)
                bad = bad + 1;
            if (bad != 0) begin
                $display("FAIL gemm RUN between LN passes: %0d words differ", bad);
                failures = failures + 1;
            end
            gemm_runs = gemm_runs + 1;
        end
    endtask

    // ---------------- 一個 case ----------------
    reg  [8*8-1:0] v_tag;
    reg  [31:0] v_rows;
    reg  [31:0] v_cols;
    reg  [31:0] v_flags;
    reg  [31:0] v_lo [0:4];
    reg  [31:0] v_seed;
    reg  [31:0] v_status;
    reg  [31:0] v_m;
    reg  [31:0] v_r;
    reg  [31:0] v_q1;
    reg  [31:0] v_q2;
    integer     n_q_rows;       // v3 Opt I：比過 LN_RD_Q 的列
    integer     n_q_cpu;        //            OK = 0、tb 送 LN_SET_MEAN 的列
    integer     fd;
    integer     code;
    integer     n_ok;
    integer     n_bad;
    integer     n_fault;
    integer     n_gold;
    reg         v_gold;         // 1：LND，資料和答案來自 host model
    integer     case_no;

    function [31:0] word_ofs;
        input integer dummy;
        begin
            word_ofs = 4 * ($unsigned($random(seed)) % 1024);
        end
    endfunction

    task ln_case;
        integer i;
        integer rd1;
        integer rd3;
        integer wr3;
        integer fault;
        integer lat1;
        integer lat2;
        integer lat3;
        reg [31:0] st;
        begin
            code = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h\n", v_rows, v_cols, v_flags,
                           v_lo[0], v_lo[1], v_lo[2], v_lo[3], v_lo[4], v_seed, v_status);
            code = $fscanf(fd, "%s", v_tag);
            for (i = 0; i < 63; i = i + 1)
                code = $fscanf(fd, "%h", qv[i]);
            code = $fscanf(fd, "%s", v_tag);            // MQ
            for (i = 0; i < 8; i = i + 1)
                code = $fscanf(fd, "%h", mqv[i]);

            cur_rows = v_rows;
            cur_cols = v_cols;
            cur_add  = v_flags[0];
            cur_n    = (v_status == 32'd0) ? cur_rows * cur_cols : 0;
            cur_in1  = IN1_AREA + v_lo[0] + ((v_status == 32'd0) ? word_ofs(0) : 32'd0);
            cur_in2  = IN2_AREA + v_lo[1] + ((v_status == 32'd0) ? word_ofs(0) : 32'd0);
            cur_out  = OUT_AREA + v_lo[2] + ((v_status == 32'd0) ? word_ofs(0) : 32'd0);
            cur_g    = G_AREA   + v_lo[3] + ((v_status == 32'd0) ? word_ofs(0) : 32'd0);
            cur_b    = B_AREA   + v_lo[4] + ((v_status == 32'd0) ? word_ofs(0) : 32'd0);
            // BERT 大小用固定 latency 的 memory，印出 cycles
            stall_mode = v_gold ? (n_gold % 2) : ((cur_n >= 32768) ? 0 : (case_no % 2));
            case_no    = case_no + 1;

            if (v_status != 32'd0) begin
                send_sets;
                ln_run(1, v_status, 0, 0);
                ln_run(2, v_status, 0, 0);
                ln_run(3, v_status, 0, 0);
                n_bad = n_bad + 1;
            end else begin
                for (i = 0; i < cur_rows; i = i + 1) begin
                    code     = $fscanf(fd, "%h %h %h %h\n", v_m, v_r, v_q1, v_q2);
                    e_mean[i] = v_m[7:0];
                    e_rs[i]   = v_r[7:0];
                    e_q1[i]   = v_q1[8:0];
                    e_q2[i]   = v_q2[8:0];
                end
                for (i = 0; i < cur_rows; i = i + 1)
                    code = $fscanf(fd, "%h\n", e_s1[i]);
                for (i = 0; i < cur_rows; i = i + 1)
                    code = $fscanf(fd, "%h\n", e_s2[i]);
                for (i = 0; i < cur_n / 4; i = i + 1)
                    code = $fscanf(fd, "%h\n", e_out[i]);
                if (v_gold)
                    load_gold;
                else
                    fill_ln(v_seed);
                send_sets;

                rd1   = (cur_add ? 2 : 1) * cur_n / 4;
                rd3   = cur_cols / 2;
                wr3   = cur_n / 4;
                // 小的 case 有 1/3 注入一個 AXI 錯誤：0 pass 1 讀、1 pass 3 讀 gamma/beta、2 pass 3 寫
                fault = (cur_n <= 4096 && ($unsigned($random(seed)) % 3) == 0) ? ($unsigned($random(seed)) % 3) : -1;

                if (fault == 0) begin
                    fault_rd_pos = $unsigned($random(seed)) % rd1;
                    ln_run(1, 32'd1, -1, -1);
                    n_fault = n_fault + 1;
                end
                ln_run(1, 32'd0, rd1, 0);
                lat1 = run_lat;
                check_sums(1);
                if (v_flags[1]) begin
                    check_q(1);
                    set_means_not_ok;
                end else begin
                    set_rows(1'b0);
                end
                if (($unsigned($random(seed)) % 4) == 0)
                    gemm_run;

                ln_run(2, 32'd0, 0, 0);
                lat2 = run_lat;
                check_sums(2);
                if (v_flags[2])
                    check_q(2);
                set_rows(1'b1);
                if (($unsigned($random(seed)) % 4) == 0)
                    gemm_run;

                if (fault == 1) begin
                    fault_rd_pos = $unsigned($random(seed)) % rd3;
                    ln_run(3, 32'd1, -1, -1);
                    n_fault = n_fault + 1;
                end
                if (fault == 2) begin
                    // 寫出錯時 X 已經被 pass 3 改掉，從 pass 1 重來（MEAN、RS 還在）
                    fault_wr_burst = $unsigned($random(seed)) % ((wr3 + 255) / 256);
                    ln_run(3, 32'd1, -1, -1);
                    n_fault = n_fault + 1;
                    ln_run(1, 32'd0, rd1, 0);
                    check_sums(1);
                    ln_run(2, 32'd0, 0, 0);
                    check_sums(2);
                end
                ln_run(3, 32'd0, rd3, wr3);
                lat3 = run_lat;
                check_out;
                if (cur_n >= 32768 && !v_gold)
                    $display("NOTE: R=%0d C=%0d add=%0d: pass 1 %0d + pass 2 %0d + pass 3 %0d = %0d cycles",
                             cur_rows, cur_cols, cur_add, lat1, lat2, lat3, lat1 + lat2 + lat3);
                n_ok = n_ok + 1;
            end
            code = $fscanf(fd, "%s", v_tag);
        end
    endtask

    // LN_RUN 的 pass 不是 1–3：status 2，S 不變
    task bad_pass;
        input [31:0] pass;
        reg [31:0] s0;
        reg [31:0] s1;
        begin
            cpu_raw(1'b1, F3_LN_RD_SUM, 0, 0, s0);
            ln_run(pass, 32'd2, 0, 0);
            cpu_raw(1'b1, F3_LN_RD_SUM, 0, 0, s1);
            expect_eq("S[0] after a rejected pass", s1, s0);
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
        cur_gemm       = 1'b0;
        cur_pass       = 0;
        op_pending     = 1'b0;
        done_cnt       = 0;
        done_value     = 32'd0;
        seed           = 32'h5EED_1A7E;
        failures       = 0;
        ops            = 0;
        gemm_runs      = 0;
        n_ok           = 0;
        n_bad          = 0;
        n_fault        = 0;
        n_gold         = 0;
        n_q_rows       = 0;
        n_q_cpu        = 0;
        v_gold         = 1'b0;
        case_no        = 0;

        if (!$value$plusargs("vectors=%s", vec_path)) begin
            $display("FAIL: +vectors=<file> is required");
            $finish;
        end

        repeat (4) @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(negedge clk);

        fd = $fopen(vec_path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %0s", vec_path);
            failures = failures + 1;
        end else begin
            code = $fscanf(fd, "%s", v_tag);
            while (code == 1) begin
                if (v_tag == "LN") begin
                    ln_case;
                    // 第一個 case 之後（S 已經有值）測 pass 不是 1–3
                    if (n_ok == 1 && n_bad == 0) begin
                        bad_pass(0);
                        bad_pass(4);
                        bad_pass(32'h0000_0101);
                        bad_pass(32'h8000_0001);
                        bad_pass(32'hFFFF_FFFF);
                    end
                end else if (v_tag == "LND") begin
                    v_gold = 1'b1;
                    ln_case;
                    v_gold = 1'b0;
                    n_gold = n_gold + 1;
                end else begin
                    $display("FAIL: unknown tag %0s", v_tag);
                    failures = failures + 1;
                    code = 0;
                end
            end
            $fclose(fd);
        end

        if (n_ok == 0 || n_bad == 0 || n_fault == 0 || gemm_runs == 0 || n_q_rows == 0 || n_q_cpu == 0) begin
            $display("FAIL: ok %0d, rejected %0d, faults %0d, gemm %0d, LN_RD_Q rows %0d, CPU MEAN rows %0d",
                     n_ok, n_bad, n_fault, gemm_runs, n_q_rows, n_q_cpu);
            failures = failures + 1;
        end
        if (failures == 0)
            $display("PASS: %0d LN cases (%0d rejected, %0d host model), %0d AXI faults, %0d gemm RUNs between passes, %0d instructions, %0d LN_RD_Q rows (%0d MEAN rows left to the CPU)",
                     n_ok + n_bad, n_bad, n_gold, n_fault, gemm_runs, ops, n_q_rows, n_q_cpu);
        else
            $display("FAILED: %0d failures", failures);
        $finish;
    end

endmodule
