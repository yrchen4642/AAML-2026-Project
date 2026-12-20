`timescale 1ns / 1ps

// NPU top-level（software interface v2）：模擬 CPU 送 SET_A/B/C/MK/NL/OFS、RUN，
// 用可讀可寫的 AXI4 memory model 跑完整的 GEMM，結果對照 tb 裡照 NPU_README 寫的 reference。
// 另外讀 gen_v2_vectors.cc 用 software 的 C model（sw/project/npu_emu.cc）產生的測資，確認 RTL 和 C model 一樣。
// 同時檢查：
//   - CPU handshake：每個 NPU_start 剛好一次 NPU_done
//   - AXI protocol：VALID 之後訊號不變、不跨 4 KiB、WLAST 位置、RUN 以外沒有 request
//   - 每次 RUN 讀的 beats 剛好 M·K4/4 + N·K4/4、寫的 beats 剛好 N·M，位址都在 A/B/C 的範圍內
//   - C 的每一列之間（ldc > M）和前後的 words 不能被動到
//   - READ_CNT：每次 RUN 前後讀 4 個 phase counter，要等於 tb 從 gemm_engine 的 phase_o 自己數的值；
//     4 個 phase 加起來 + 固定的 overhead = RUN 的 latency；COMPUTE 每個 token 剛好 M·E + dot_array latency + 2；
//     PARAM_ERR 的 RUN 不能動到 counter
// v3 Opt A（讀 B、算、寫 C 重疊）另外檢查：
//   - gemm_engine 裡讀、算、寫的順序：token t 讀完才算、算完才寫；token t 的 B 要等 t-2 算完才讀，
//     t 要等 t-2 寫回完才算（B、C 都是兩個 bank）；phase_o 每個 cycle 最多一個
//   - AXI 出錯時寫了幾個 token 會看時間，C 只檢查實際寫了的那幾列，其他位置不能被動到
// Opt 3（funct7 = 1 的 SET_BIAS/SET_QM/SET_QO/RUN_Q8）另外檢查：
//   - int8 的 C 和 tb 自己照 gemmlowp 寫的 requantize（64-bit 算、除法向 0 截斷）bit-exact，也和 C model 測資一樣
//   - WSTRB 寫 byte：C 前後、列和列之間同一個 word 裡的其他 bytes 不能被動到，RUN 的 WSTRB 一定是 1111
//   - bias 讀 M words（算在 LOAD_A），COMPUTE 每個 token 多 6 個 cycle（requant_unit 的 latency）
//   - funct3 = 3、5、6、7 不管 funct7[0] 都一樣；funct7 = 1 的 SET 不能改到 A、B、C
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
    // funct7[0] = 1
    localparam F3_SET_BIAS = 4'd0;
    localparam F3_SET_QM   = 4'd1;
    localparam F3_SET_QO   = 4'd2;

    // requant_unit：dot_array 的結果進去到 int8 寫進 C buffer 多 6 個 cycle
    localparam RQ_LAT = 6;

    // RUN 的 latency（NPU 收到 NPU_start 的 edge 到 tb 看到 NPU_done 的 edge）減掉 4 個 phase 的 cycles：
    // NPU 收 RUN、STATE_CHECK、送 cmd 給 gemm_engine、RESP、NPU_done 各 1 個 cycle
    localparam RUN_OVH = 5;

    // memory 配置：A 在 +0x0_1000 之後（v3 Opt D 最多 128 KB），bias 在 +0x2_4000，B 在 +0x2_8000（最多 256 KB），
    // C 在 +0x7_0000 之後（BERT 的 FFN up：125 × 2048 words = 1 MB）。rand_addr 最多再加 0x1EFC。
    localparam [31:0] BASE      = 32'h8000_0000;
    localparam        MEM_WORDS = 524288;         // 2 MiB
    localparam [31:0] A_AREA    = BASE + 32'h0000_1000;
    localparam [31:0] B_AREA    = BASE + 32'h0002_8000;
    localparam [31:0] C_AREA    = BASE + 32'h0007_0000;
    localparam [31:0] BIAS_AREA = BASE + 32'h0002_4000;   // RUN_Q8 的 bias，最多 2 KB（v3 Opt F 的 bias[n] 到 N = 512）
    localparam [31:0] PF_AREA   = BASE + 32'h0018_0000;   // v3 Opt G：4 個 A tile，每個最多 128 KB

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
    reg         addr_check;     // 1：AR/W 的位址要落在 A、B、C（RUN_Q8 還有 bias）的範圍內
    // RUN_Q8：cur_q8 = 1 時 issue_run 送 9 個 SET 和 RUN_Q8，C 是 int8、ldc 單位 byte
    reg         cur_q8;
    reg  [31:0] cur_bias;       // bias 的 address，0 = 沒有 bias
    integer     cur_bias_sh;    // bias[m] = xorshift >>> cur_bias_sh
    reg  [31:0] cur_bias_rs2;   // SET_BIAS 的 rs2（v3 Opt F）：0 = bias[m]，1 = bias[n]
    // v3 Opt G：cur_pf_on = 1 時 issue_run 另外送 SET_PF(cur_pf_addr, cur_pf_m)，RUN 之後清成 0
    reg         cur_pf_on;
    reg  [31:0] cur_pf_addr;
    reg  [31:0] cur_pf_m;
    // tb 自己記的另一個 A bank：參數合法的 RUN 收到時清掉，RUN 成功而且有 prefetch 時記下那個 tile
    reg         tb_have_v;
    reg  [31:0] tb_have_a;
    reg  [31:0] tb_have_m;
    reg  [31:0] tb_have_k;
    reg         run_hit;        // 這次 RUN 的 A 已經在另一個 bank（不讀 A）
    integer     run_pf_beats;   // 這次 RUN prefetch 讀的 beats
    reg         keep_a;         // 1：fill_operands 不動 A（A 已經放好，可能已經被 prefetch）
    reg  [31:0] cur_mult;
    reg  [31:0] cur_shift;
    reg  [31:0] cur_qofs;
    reg  [31:0] cur_act;        // act_min[15:0]、act_max[31:16]

    // C 的 bytes（int32 模式是 4·words）
    function integer c_bytes;
        input integer dummy;
        begin
            c_bytes = cur_q8 ? (cur_n - 1) * cur_ldc + cur_m : 4 * ((cur_n - 1) * cur_ldc + cur_m);
        end
    endfunction

    // ---------------- AXI slave model ----------------
    integer stall_mode;
    integer fault_rd_pos;       // 這次 RUN 的第幾個 R beat 回 SLVERR，-1 = 不注入
    integer fault_wr_burst;     // 這次 RUN 的第幾個 B response 回 SLVERR，-1 = 不注入
    reg     fault_addr_on;      // v3 Opt G：讀 fault_rd_addr 的 beat 回 SLVERR
    reg [31:0] fault_rd_addr;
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
    reg  [ 3:0] w_strb_hold;
    reg         w_last_hold;
    reg  [31:0] w_word;
    integer     w_l;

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
                          (ar_lo >= cur_b && ar_hi <= cur_b + cur_n * cur_k4) ||
                          (cur_q8 && cur_bias != 32'd0 && ar_lo >= cur_bias && ar_hi <= cur_bias + 4 * bias_words(0)) ||
                          (cur_pf_on && cur_pf_addr != 32'd0 && ar_lo >= cur_pf_addr && ar_hi <= cur_pf_addr + cur_pf_m * cur_k4)))
                        proto_fail("read burst outside A, B, bias and the prefetch tile");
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
                if (!cur_q8 && WSTRB != 4'b1111)
                    proto_fail("WSTRB != 1111 in a RUN");
                if (WSTRB == 4'b0000)
                    proto_fail("WSTRB = 0000");
                if (WLAST != (w_idx == w_len - 1))
                    proto_fail("WLAST position");
                wa = w_addr + 4 * w_idx;
                if (addr_check) begin
                    if (cur_q8) begin
                        for (w_l = 0; w_l < 4; w_l = w_l + 1)
                            if (WSTRB[w_l]) begin
                                w_off = wa + w_l - cur_c;
                                if (w_off < 0 || w_off >= c_bytes(0) || w_off % cur_ldc >= cur_m)
                                    proto_fail("W byte outside the C rows");
                            end
                    end else begin
                        w_off = (wa - cur_c) >> 2;
                        if (wa < cur_c || w_off >= (cur_n - 1) * cur_ldc + cur_m || w_off % cur_ldc >= cur_m)
                            proto_fail("W beat outside the C rows");
                    end
                end
                if (in_range(wa)) begin
                    w_word = mem[widx(wa)];
                    for (w_l = 0; w_l < 4; w_l = w_l + 1)
                        if (WSTRB[w_l])
                            w_word[8 * w_l +: 8] = WDATA[8 * w_l +: 8];
                    mem[widx(wa)] = w_word;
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
                if ((fault_rd_pos >= 0 && rd_beat_cnt == fault_rd_pos) ||
                    (fault_addr_on && r_addr + 4 * r_idx == fault_rd_addr))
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
    // funct7 只有 bit 0 有意義：funct3 = 0、1、2、4 用 f7，funct3 = 3、5、6、7 兩種都一樣，所以 bit 0 也給亂數。
    // funct7[1] = 1 是 Opt 5 的 LN 指令（tb/ln_tb.v 測），funct7[2] = 1 是 v3 Opt E 的 softmax 指令（tb/sm_tb.v 測），
    // 這裡 funct3 = 0–6 兩個 bit 都給 0；funct3 = 7 不管 funct7 都是 READ_CNT。
    // funct7[3] = 1 是 v3 Opt G 的 SET_PF（cpu_pf 送），這裡也給 0。
    task cpu_op7;
        input         f7;
        input  [ 3:0] f3;
        input  [31:0] a;
        input  [31:0] b;
        output [31:0] result;
        reg    [31:0] f7v;
        begin
            f7v = $random(seed);
            if (f3[2:0] == 3'd0 || f3[2:0] == 3'd1 || f3[2:0] == 3'd2 || f3[2:0] == 3'd4)
                f7v[0] = f7;
            if (f3[2:0] != 3'd7) begin
                f7v[1] = 1'b0;
                f7v[2] = 1'b0;                 // v3 Opt E：bit 2 = 1 是 softmax 的指令
                f7v[3] = 1'b0;
            end
            cpu_opx(f7v, f3, a, b, result);
        end
    endtask

    // v3 Opt G：funct7[3] = 1 的指令，其他 bits 都給亂數（NPU 只看 bit 3）
    task cpu_pf;
        input  [ 3:0] f3;
        input  [31:0] a;
        input  [31:0] b;
        output [31:0] result;
        reg    [31:0] f7v;
        begin
            f7v    = $random(seed);
            f7v[3] = 1'b1;
            cpu_opx(f7v, f3, a, b, result);
        end
    endtask

    task cpu_opx;
        input  [31:0] f7v;
        input  [ 3:0] f3;
        input  [31:0] a;
        input  [31:0] b;
        output [31:0] result;
        integer timeout;
        integer before;
        integer gap;
        begin
            funct3_i   = f3;
            funct7_i   = f7v;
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
                $display("FAIL: funct7=%h funct3=%0d never returned NPU_done", f7v, f3);
                failures = failures + 1;
            end
            result = done_value;

            gap = $unsigned($random(seed)) % 4;
            repeat (gap) @(negedge clk);
            if (gap >= 2 && done_cnt != before + 1) begin
                $display("FAIL: funct7=%h funct3=%0d returned %0d NPU_done pulses", f7v, f3, done_cnt - before);
                failures = failures + 1;
            end
            ops = ops + 1;
        end
    endtask

    task cpu_op;
        input  [ 3:0] f3;
        input  [31:0] a;
        input  [31:0] b;
        output [31:0] result;
        begin
            cpu_op7(1'b0, f3, a, b, result);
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
    // ref_cnt 是 tb 從 gemm_engine 的 phase_o 自己數的（v3 之後 phase 由讀、算、寫的進度決定，定義見 gemm_engine.v），
    // 確認 NPU.v 的 counter 和 READ_CNT 接對；phase 的定義由 check_cnts 的總和和 COMPUTE 檢查。
    reg [31:0] ref_cnt  [0:3];
    reg [31:0] cnt_pre  [0:3];
    reg [31:0] cnt_post [0:3];
    integer    tb_p;            // gemm_engine 的 P
    integer    dot_lat;         // dot_array 從 valid_i 到 result_valid_o：5 + log2(P)/2（v3 Opt C 多 1 個 cycle）
    integer    cnt_reads;
    integer    n_pack_runs;     // v3 Opt C：一次算兩列的 RUN 數

    always @(posedge clk) begin
        if (rst_n) begin
            if (dut.u_gemm_engine.phase_o[0]) ref_cnt[0] <= ref_cnt[0] + 32'd1;
            if (dut.u_gemm_engine.phase_o[1]) ref_cnt[1] <= ref_cnt[1] + 32'd1;
            if (dut.u_gemm_engine.phase_o[2]) ref_cnt[2] <= ref_cnt[2] + 32'd1;
            if (dut.u_gemm_engine.phase_o[3]) ref_cnt[3] <= ref_cnt[3] + 32'd1;
            if (dut.u_gemm_engine.phase_o[0] + dut.u_gemm_engine.phase_o[1] +
                dut.u_gemm_engine.phase_o[2] + dut.u_gemm_engine.phase_o[3] > 1) begin
                $display("FAIL t=%0t: gemm_engine phase_o = %b", $time, dut.u_gemm_engine.phase_o);
                failures = failures + 1;
            end
        end
    end

    // v3：讀、算、寫的順序（ld_n_r、cp_n_r、wr_n_r 是各自完成的 token 數，也是正在做的 token）
    always @(posedge clk) begin
        if (rst_n) begin
            if (dut.u_gemm_engine.b_wr_en && dut.u_gemm_engine.cp_busy_r &&
                dut.u_gemm_engine.ld_n_r == dut.u_gemm_engine.cp_n_r + 13'd2) begin
                $display("FAIL t=%0t: B bank of token %0d overwritten while it is computed", $time, dut.u_gemm_engine.cp_n_r);
                failures = failures + 1;
            end
            if ((|dut.u_gemm_engine.c_lane_we) && dut.u_gemm_engine.wr_busy_r &&
                dut.u_gemm_engine.cp_n_r == dut.u_gemm_engine.wr_n_r + 13'd2) begin
                $display("FAIL t=%0t: C bank of token %0d overwritten while it is written back", $time, dut.u_gemm_engine.wr_n_r);
                failures = failures + 1;
            end
            if (dut.u_gemm_engine.issue && dut.u_gemm_engine.ld_n_r <= dut.u_gemm_engine.cp_n_r) begin
                $display("FAIL t=%0t: token %0d computed before its B is loaded", $time, dut.u_gemm_engine.cp_n_r);
                failures = failures + 1;
            end
            if (dut.u_gemm_engine.wr_busy_r && dut.u_gemm_engine.cp_n_r <= dut.u_gemm_engine.wr_n_r) begin
                $display("FAIL t=%0t: token %0d written back before it is computed", $time, dut.u_gemm_engine.wr_n_r);
                failures = failures + 1;
            end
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
    // status 0：COMPUTE 剛好 N·(M·E + dot_lat + 2)（RUN_Q8 再加 RQ_LAT）；LOAD_A 不能少於 beats 數；
    // v3 Opt C 的 pack（a_off = 0、b_off ≠ -128、K > P）：M 換成 ceil(M/2)，最後一組是兩列時第二個結果晚 1 個 cycle。
    // LOAD_B、WRITE_C 在 v3 會和 COMPUTE 重疊，只檢查藏不掉的部分：第一個 token 的 B、最後一個 token 的寫回。
    // bias 的 words：bias[m] 是 M 個，bias[n] 是 N 個
    function integer bias_words;
        input integer dummy;
        begin
            bias_words = (cur_bias_rs2 == 32'd1) ? cur_n : cur_m;
        end
    endfunction

    function integer bias_beats;
        input integer dummy;
        begin
            bias_beats = (cur_q8 && cur_bias != 32'd0) ? bias_words(0) : 0;
        end
    endfunction

    // WRITE_C 的 W beats：RUN 是 N·M；RUN_Q8 每個 token 寫 ceil(((C + n·ldc) mod 4 + M) / 4) 個 words
    function integer row_beats;
        input integer n;
        reg [31:0] row;
        begin
            row       = cur_c + n * cur_ldc;
            row_beats = cur_q8 ? (row[1:0] + cur_m + 3) / 4 : cur_m;
        end
    endfunction

    function integer wr_beats;
        input integer dummy;
        integer n;
        begin
            wr_beats = 0;
            for (n = 0; n < cur_n; n = n + 1)
                wr_beats = wr_beats + row_beats(n);
        end
    endfunction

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
        integer pk;
        integer rows;
        integer cp_exp;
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
                    e      = (k + tb_p - 1) / tb_p;
                    pk     = (cur_ao == 0) && (cur_bo != -128) && (k > tb_p);
                    rows   = pk ? (m + 1) / 2 : m;
                    cp_exp = n * (rows * e + dot_lat + 2 + (cur_q8 ? RQ_LAT : 0) + ((pk && m % 2 == 0) ? 1 : 0));
                    if (pk)
                        n_pack_runs = n_pack_runs + 1;
                    if (d_cp != cp_exp) begin
                        $display("FAIL M=%0d K=%0d N=%0d q8=%0d pack=%0d: COMPUTE %0d cycles, expected %0d",
                                 m, k, n, cur_q8, pk, d_cp, cp_exp);
                        failures = failures + 1;
                    end
                    if (d_la < (run_hit ? 0 : m * k4 / 4) + bias_beats(0) || d_lb < k4 / 4 || d_wc < row_beats(n - 1)) begin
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

    task xs_word;
        output [31:0] v;
        begin
            xs = xs ^ (xs << 13);
            xs = xs ^ (xs >> 17);
            xs = xs ^ (xs << 5);
            v  = xs;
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

    // C 的檢查範圍（memory 的 word index）：C 第一個 byte 所在的 word 前 4 個到最後一個 byte 所在的 word 後 4 個
    function integer c_w0;
        input integer dummy;
        begin
            c_w0 = widx(cur_c) - 4;
        end
    endfunction

    function integer c_w1;
        input integer dummy;
        begin
            c_w1 = widx(cur_c + c_bytes(0) - 1) + 4;
        end
    endfunction

    // A、B（RUN_Q8 有 bias 時再接 M 或 N 個 bias words），C 的範圍填 sentinel
    task fill_operands;
        input [31:0] data_seed;
        integer i;
        reg [7:0] b0;
        reg [7:0] b1;
        reg [7:0] b2;
        reg [7:0] b3;
        reg [31:0] wv;
        begin
            xs = data_seed;
            for (i = 0; i < (keep_a ? 0 : cur_m * cur_k4 / 4); i = i + 1) begin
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
            if (cur_q8 && cur_bias != 32'd0) begin
                for (i = 0; i < bias_words(0); i = i + 1) begin
                    xs_word(wv);
                    mem[widx(cur_bias) + i] = $signed(wv) >>> cur_bias_sh;
                end
            end
            c_salt = $random(seed);
            for (i = c_w0(0); i <= c_w1(0); i = i + 1)
                mem[i] = sentinel(BASE + 4 * i);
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

    // RUN_Q8 的 reference，照 gemmlowp 的寫法另外寫一次（不是照 RTL 的 pipeline）：
    //   x  = acc + bias（int32 wrap）
    //   hi = (x·mult + nudge) / 2^31，nudge = x·mult ≥ 0 ? 2^30 : 1 - 2^30，除法向 0 截斷
    //   q  = (hi >> e) + (hi mod 2^e > 2^e/2 - 1 + (hi < 0))，e = -shift
    //   y  = clamp(q + out_off, act_min, act_max)
    function [7:0] ref_q8;
        input [31:0] acc;
        input [31:0] bias;
        reg [31:0] x;
        reg signed [63:0] ab;
        reg signed [63:0] nudge;
        reg signed [63:0] hi;
        reg signed [63:0] mask;
        reg signed [63:0] q;
        reg signed [63:0] y;
        reg [31:0] y32;
        reg signed [15:0] lo;
        reg signed [15:0] up;
        integer e;
        begin
            x     = acc + bias;
            ab    = $signed(x);
            ab    = ab * $signed({33'd0, cur_mult[30:0]});
            nudge = (ab >= 0) ? 64'sd1073741824 : 64'sd1 - 64'sd1073741824;
            hi    = (ab + nudge) / 64'sd2147483648;
            e     = -$signed(cur_shift);
            mask  = (64'sd1 <<< e) - 64'sd1;
            q     = (hi >>> e) + (((hi & mask) > ((mask >>> 1) + ((hi < 0) ? 64'sd1 : 64'sd0))) ? 64'sd1 : 64'sd0);
            y     = q + $signed(cur_qofs);
            y32   = y[31:0];                                    // int32 wrap
            lo    = cur_act[15:0];
            up    = cur_act[31:16];
            if ($signed(y32) < lo)
                ref_q8 = lo[7:0];
            else if ($signed(y32) > up)
                ref_q8 = up[7:0];
            else
                ref_q8 = y32[7:0];
        end
    endfunction

    function [31:0] bias_of;
        input integer n;
        input integer m;
        begin
            bias_of = (cur_bias != 32'd0) ? mem[widx(cur_bias) + ((cur_bias_rs2 == 32'd1) ? n : m)] : 32'd0;
        end
    endfunction

    // C model 給的答案：exp_c[n·M + m]（RUN_Q8 是 byte）
    reg [31:0] exp_c [0:65535];

    task check_c;
        input integer rows_written;
        input         from_file;
        begin
            if (cur_q8)
                check_c8(rows_written, from_file);
            else
                check_c32(rows_written, from_file);
        end
    endtask

    // RUN_Q8：一個 byte 一個 byte 比。前 rows_written 個 token 的 C 要等於 expected，
    // 同一個 word 裡的其他 bytes、列之間、前後的 words 都要是 sentinel。
    task check_c8;
        input integer rows_written;
        input         from_file;
        integer w;
        integer l;
        integer o;
        integer n;
        integer m;
        integer errs;
        reg [31:0] got;
        reg [31:0] snt;
        reg [ 7:0] exp;
        begin
            errs = 0;
            for (w = c_w0(0); w <= c_w1(0); w = w + 1) begin
                got = mem[w];
                snt = sentinel(BASE + 4 * w);
                for (l = 0; l < 4; l = l + 1) begin
                    o = BASE + 4 * w + l - cur_c;
                    n = (o >= 0) ? o / cur_ldc : -1;
                    m = (o >= 0) ? o % cur_ldc : 0;
                    if (o >= 0 && o < c_bytes(0) && m < cur_m && n < rows_written) begin
                        exp = from_file ? exp_c[n * cur_m + m][7:0] : ref_q8(ref_c(n, m), bias_of(n, m));
                        if (got[8 * l +: 8] !== exp) begin
                            if (errs < 5)
                                $display("FAIL q8 M=%0d K=%0d N=%0d ldc=%0d C=+%0d C[%0d][%0d]: got %0d expected %0d",
                                         cur_m, cur_k, cur_n, cur_ldc, cur_c[1:0], n, m,
                                         $signed(got[8 * l +: 8]), $signed(exp));
                            errs = errs + 1;
                        end
                    end else if (got[8 * l +: 8] !== snt[8 * l +: 8]) begin
                        if (errs < 5)
                            $display("FAIL q8 M=%0d K=%0d N=%0d ldc=%0d C=+%0d: byte C%0s%0d should not be written",
                                     cur_m, cur_k, cur_n, cur_ldc, cur_c[1:0], (o < 0) ? "-" : "+", (o < 0) ? -o : o);
                        errs = errs + 1;
                    end
                end
            end
            if (errs > 0)
                failures = failures + 1;
        end
    endtask

    // 前 rows_written 個 token 的 C 要等於 expected，其他位置（列之間、前後、還沒寫的 token）都要是 sentinel。
    task check_c32;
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
    // cur_q8 = 1：再加 SET_BIAS、SET_QM、SET_QO（cur_* 的值），最後送 RUN_Q8。
    // cur_q8 = 0：1/4 的機率也送 funct7 = 1 的 3 個 SET（亂數），確認它們不會改到 A、B、C，也不影響 RUN。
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
        integer nsets;
        integer pf_pos;
        integer i;
        reg [31:0] r;
        begin
            nsets  = (cur_q8 || ($random(seed) & 3) == 0) ? 9 : 6;
            order  = $unsigned($random(seed)) % nsets;
            pf_pos = $unsigned($random(seed)) % (nsets + 1);   // v3 Opt G：SET_PF 插在第幾個 SET 前面
            for (i = 0; i < nsets; i = i + 1) begin
                if (i == pf_pos)
                    pf_ops;
                case ((order + i) % nsets)
                    0: begin cpu_op(F3_SET_A,   a_addr, $random(seed), r); expect_eq("SET_A rd",   r, 0); end
                    1: begin cpu_op(F3_SET_B,   b_addr, $random(seed), r); expect_eq("SET_B rd",   r, 0); end
                    2: begin cpu_op(F3_SET_C,   c_addr, $random(seed), r); expect_eq("SET_C rd",   r, 0); end
                    3: begin cpu_op(F3_SET_MK,  m, k,                  r); expect_eq("SET_MK rd",  r, 0); end
                    4: begin cpu_op(F3_SET_NL,  n, ldc,                r); expect_eq("SET_NL rd",  r, 0); end
                    5: begin cpu_op(F3_SET_OFS, ao, bo,                r); expect_eq("SET_OFS rd", r, 0); end
                    6: begin
                        cpu_op7(1'b1, F3_SET_BIAS, cur_q8 ? cur_bias : $random(seed), cur_q8 ? cur_bias_rs2 : $random(seed), r);
                        expect_eq("SET_BIAS rd", r, 0);
                    end
                    7: begin
                        cpu_op7(1'b1, F3_SET_QM, cur_q8 ? cur_mult : $random(seed), cur_q8 ? cur_shift : $random(seed), r);
                        expect_eq("SET_QM rd", r, 0);
                    end
                    default: begin
                        cpu_op7(1'b1, F3_SET_QO, cur_q8 ? cur_qofs : $random(seed), cur_q8 ? cur_act : $random(seed), r);
                        expect_eq("SET_QO rd", r, 0);
                    end
                endcase
            end
            if (pf_pos == nsets)
                pf_ops;
            run_hit      = tb_have_v && (a_addr == tb_have_a) && (m == tb_have_m) && (k == tb_have_k);
            run_pf_beats = (cur_pf_on && cur_pf_addr != 32'd0) ? cur_pf_m * ((k + 3) / 4) : 0;
            read_cnts(1'b0);
            rd_beat_cnt = 0;
            b_resp_cnt  = 0;
            run_active  = 1'b1;
            run_t0      = $time;
            cpu_op7(cur_q8, F3_RUN, $random(seed), $random(seed), status);
            run_cycles  = ($time - run_t0) / 10;
            run_lat     = (done_t - run_t0 + 5) / 10;
            run_active  = 1'b0;
            runs = runs + 1;
            read_cnts(1'b1);
            check_cnts(m, k, n, status, run_lat);
            if (status != 32'd2) begin
                tb_have_v = (status == 32'd0) && cur_pf_on && (cur_pf_addr != 32'd0);
                tb_have_a = cur_pf_addr;
                tb_have_m = cur_pf_m;
                tb_have_k = k;
            end
            cur_pf_on = 1'b0;                                   // SET_PF 只給這一筆 RUN
        end
    endtask

    // v3 Opt G：cur_pf_on = 1 時送 SET_PF；1/4 的機率另外送一個 funct7[3] = 1、funct3 = 3–6 的指令（不做事、rd = 0），
    // 或亂數的 SP_CAP（v3 Opt K，funct3 = 1：下一筆 RUN 的結果、beats、cycles 都不能變）。RUN_SP 由 sp_tb 測
    task pf_ops;
        reg [31:0] r;
        reg [ 3:0] f3;
        begin
            if (cur_pf_on) begin
                cpu_pf(4'd0, cur_pf_addr, cur_pf_m, r);
                expect_eq("SET_PF rd", r, 0);
            end
            if (($random(seed) & 3) == 0) begin
                f3 = 4'd2 + $unsigned($random(seed)) % 5;
                if (f3 == 4'd2)
                    cpu_pf(4'd1, ($random(seed) & 1) ? 1 + ($unsigned($random(seed)) % 8) : $random(seed), $random(seed), r);
                else
                    cpu_pf(f3, $random(seed), $random(seed), r);
                expect_eq("funct7[3] funct3 1, 3-6 rd", r, 0);
            end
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
    // v3 Opt G：A 在另一個 bank 時不讀 A；有 prefetch 時多讀 prefetch 的 tile
    task run_and_check;
        input from_file;
        reg [31:0] st;
        integer w0;
        integer exp_rd;
        begin
            w0         = w_count;
            addr_check = 1'b1;
            issue_run(cur_a, cur_b, cur_c, cur_m, cur_k, cur_n, cur_ldc, cur_ao, cur_bo, st);
            addr_check = 1'b0;
            expect_eq(cur_q8 ? "RUN_Q8 status" : "RUN status", st, 0);
            exp_rd = ((run_hit ? 0 : cur_m) + cur_n) * cur_k4 / 4 + bias_beats(0) + run_pf_beats;
            if (rd_beat_cnt != exp_rd) begin
                $display("FAIL M=%0d K=%0d N=%0d q8=%0d hit=%0d prefetch=%0d: read %0d beats, expected %0d",
                         cur_m, cur_k, cur_n, cur_q8, run_hit, run_pf_beats, rd_beat_cnt, exp_rd);
                failures = failures + 1;
            end
            if (w_count - w0 != wr_beats(0)) begin
                $display("FAIL M=%0d K=%0d N=%0d q8=%0d: wrote %0d beats, expected %0d",
                         cur_m, cur_k, cur_n, cur_q8, w_count - w0, wr_beats(0));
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
            cur_q8 = 1'b0;
            set_shape(a_addr, b_addr, c_addr, m, k, n, ldc, ao, bo);
            fill_operands($random(seed));
            run_and_check(1'b0);
        end
    endtask

    // RUN_Q8 的參數（cur_q8 = 1）。bias_on = 1 時 bias 在 BIAS_AREA，bias 的大小隨機。
    task q8_params;
        input        bias_on;
        input [31:0] mult;
        input [31:0] shift;
        input [31:0] ofs;
        input [15:0] lo;
        input [15:0] hi;
        begin
            cur_q8       = 1'b1;
            cur_bias     = bias_on ? BIAS_AREA : 32'd0;
            cur_bias_sh  = $unsigned($random(seed)) % 32;
            cur_bias_rs2 = 32'd0;
            cur_mult    = mult;
            cur_shift   = shift;
            cur_qofs    = ofs;
            cur_act     = {hi, lo};
        end
    endtask

    // 讓輸出分散在 int8 的參數（offset 小時 |acc| 約 sqrt(K) · 2^12），偶爾是極端值
    task random_q8;
        input integer k;
        reg   [31:0] mult;
        reg   [31:0] r_mult;
        integer      sh;
        integer      lo;
        integer      hi;
        begin
            mult = $random(seed);
            mult = {2'b01, mult[29:0]};                         // [2^30, 2^31)
            case ($unsigned($random(seed)) % 8)
                0: sh = -($unsigned($random(seed)) % 32);
                1: sh = 0;
                2: sh = -31;
                default: sh = -($clog2(k) / 2 + 7 + $unsigned($random(seed)) % 3);
            endcase
            if (sh < -31)
                sh = -31;
            case ($unsigned($random(seed)) % 16)
                0: mult = 32'd0;
                1: mult = 32'h7FFF_FFFF;
                2: begin
                    r_mult = $random(seed);
                    mult   = {1'b0, mult[30:0] ^ r_mult[30:0]};  // [0, 2^31)
                end
                default: ;
            endcase
            lo = -128;
            hi = 127;
            if (($random(seed) & 3) == 0) begin
                lo = ($unsigned($random(seed)) % 256) - 128;
                hi = lo + $unsigned($random(seed)) % (128 - lo);
            end
            q8_params($random(seed) & 1, mult, sh, ($unsigned($random(seed)) % 256) - 128, lo, hi);
        end
    endtask

    // 一次正常的 RUN_Q8（參數已經用 q8_params 設好）。c_addr 可以是任何 byte，ldc 單位 byte。
    task good_q8;
        input [31:0]  c_addr;
        input integer m;
        input integer k;
        input integer n;
        input integer ldc;
        input integer ao;
        input integer bo;
        begin
            set_shape(A_AREA, B_AREA, c_addr, m, k, n, ldc, ao, bo);
            fill_operands($random(seed));
            run_and_check(1'b0);
        end
    endtask

    // 參數不合法：status 2、沒有 AR/AW、C 和前後的 words 沒被動。cur_q8 = 1 時送 RUN_Q8（參數用 cur_*）。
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
                $display("FAIL bad param q8=%0d M=%0d K=%0d N=%0d ldc=%0d ofs=%0d,%0d addr low=%0d%0d%0d bias=%h qm=%h,%h qo=%h,%h: status %0d",
                         cur_q8, m, k, n, ldc, $signed(ao), $signed(bo), a_addr[1:0], b_addr[1:0], c_addr[1:0],
                         cur_bias, cur_mult, cur_shift, cur_qofs, cur_act, st);
                failures = failures + 1;
            end
            if (ar_count != ar0 || aw_count != aw0) begin
                $display("FAIL bad param M=%0d K=%0d: issued %0d AR / %0d AW", m, k, ar_count - ar0, aw_count - aw0);
                failures = failures + 1;
            end
            check_c(0, 1'b0);
        end
    endtask

    // 隨機的合法 shape：M·ceil(K/128) ≤ 1024，N ≤ 4，ldc 多半接近 M，偶爾 4096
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
            kmax = 1024 / rm * 128;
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
    reg  [31:0] v_bon;
    reg  [31:0] v_bilo;
    reg  [31:0] v_bsh;
    reg  [31:0] v_mult;
    reg  [31:0] v_shift;
    reg  [31:0] v_qofs;
    reg  [31:0] v_act;
    reg  [8*8-1:0] v_tag;
    integer     vec8_ok;
    integer     vec8_bad;

    task run_vectors;
        integer i;
        begin
            vec_ok   = 0;
            vec_bad  = 0;
            vec8_ok  = 0;
            vec8_bad = 0;
            fd = $fopen(vec_path, "r");
            if (fd == 0) begin
                $display("FAIL: cannot open %0s", vec_path);
                failures = failures + 1;
            end else begin
                code = $fscanf(fd, "%s", v_tag);
                while (code == 1) begin
                    if (v_tag == "CASE8") begin
                        code = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                                       v_m, v_k, v_n, v_ldc, v_ao, v_bo, v_alo, v_blo, v_clo, v_seed, v_status,
                                       v_bon, v_bilo, v_bsh, v_mult, v_shift, v_qofs, v_act);
                        cur_q8       = 1'b1;
                        cur_bias_sh  = v_bsh;
                        cur_bias_rs2 = 32'd0;
                        cur_mult    = v_mult;
                        cur_shift   = v_shift;
                        cur_qofs    = v_qofs;
                        cur_act     = v_act;
                    end else begin
                        code = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h\n",
                                       v_m, v_k, v_n, v_ldc, v_ao, v_bo, v_alo, v_blo, v_clo, v_seed, v_status);
                        cur_q8 = 1'b0;
                    end
                    // BERT 大小的 tile（N ≥ 100）用固定 latency 的 memory 跑，順便印出 cycles
                    stall_mode = (v_n >= 100) ? 0 : (vec_ok + vec_bad + vec8_ok + vec8_bad) % 2;
                    if (v_status == 32'd0) begin
                        for (i = 0; i < v_n * v_m; i = i + 1)
                            code = $fscanf(fd, "%h\n", exp_c[i]);
                        cur_bias = (cur_q8 && v_bon != 0) ? BIAS_AREA : 32'd0;
                        set_shape(A_AREA, B_AREA, C_AREA + (cur_q8 ? v_clo : 32'd0), v_m, v_k, v_n, v_ldc,
                                  $signed(v_ao), $signed(v_bo));
                        fill_operands(v_seed);
                        run_and_check(1'b1);
                        if (v_n >= 100)
                            $display("NOTE: %0s M=%0d K=%0d N=%0d ldc=%0d: RUN %0d cycles = LOAD_A %0d + LOAD_B %0d + COMPUTE %0d + WRITE_C %0d + %0d",
                                     cur_q8 ? "RUN_Q8" : "RUN", v_m, v_k, v_n, v_ldc, run_lat, d_la, d_lb, d_cp, d_wc, RUN_OVH);
                        if (cur_q8)
                            vec8_ok = vec8_ok + 1;
                        else
                            vec_ok = vec_ok + 1;
                    end else begin
                        cur_bias = (cur_q8 && v_bon != 0) ? BIAS_AREA + v_bilo : 32'd0;
                        bad_param_run(A_AREA + v_alo, B_AREA + v_blo, C_AREA + v_clo,
                                      v_m, v_k, v_n, v_ldc, v_ao, v_bo, v_status);
                        if (cur_q8)
                            vec8_bad = vec8_bad + 1;
                        else
                            vec_bad = vec_bad + 1;
                    end
                    code = $fscanf(fd, "%s", v_tag);
                end
                $fclose(fd);
                cur_q8 = 1'b0;
                if (vec_ok + vec_bad == 0 || vec8_ok + vec8_bad == 0) begin
                    $display("FAIL: no RUN or RUN_Q8 cases in %0s", vec_path);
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

    // v3 Opt G：PF_AREA 裡 4 個 tile 的 M（K 一樣），tile j 在 PF_AREA + j·128 KB
    integer    pf_k;
    integer    pf_k4;
    integer    pf_e;
    integer    pf_ms [0:3];
    integer    pf_steps;
    integer    pf_cur;
    integer    pf_next;
    integer    pf_hits;
    integer    j;

    function [31:0] tile_addr;
        input integer idx;
        begin
            tile_addr = PF_AREA + idx * 32'h0002_0000;
        end
    endfunction

    // 一個 tile 的 A：rows 列、每列 k4 bytes，xorshift 亂數
    task fill_tile;
        input [31:0]  addr;
        input integer rows_n;
        input integer k4;
        input [31:0]  data_seed;
        integer w;
        reg [31:0] wv;
        begin
            xs = data_seed;
            for (w = 0; w < rows_n * k4 / 4; w = w + 1) begin
                xs_word(wv);
                mem[widx(addr) + w] = wv;
            end
        end
    endtask

    // tile idx 當這次的 A（資料已經在 memory），換 B、bias、C 的 sentinel 再 RUN；
    // pf_idx ≥ 0 時同時 prefetch tile pf_idx。cur_q8 和 requantize 參數由呼叫的人設。
    task tile_run;
        input integer idx;
        input integer pf_idx;
        input integer n;
        input integer ldc_extra;
        input integer ao;
        input integer bo;
        begin
            set_shape(tile_addr(idx), B_AREA, C_AREA, pf_ms[idx], pf_k, n, pf_ms[idx] + ldc_extra, ao, bo);
            keep_a = 1'b1;
            fill_operands($random(seed));
            keep_a = 1'b0;
            cur_pf_on   = (pf_idx >= 0);
            cur_pf_addr = (pf_idx >= 0) ? tile_addr(pf_idx) : 32'd0;
            cur_pf_m    = (pf_idx >= 0) ? pf_ms[pf_idx] : 0;
            run_and_check(1'b0);
        end
    endtask

    task expect_hit;
        input [8*40-1:0] what;
        input            exp;
        begin
            if (run_hit !== exp) begin
                $display("FAIL %0s: tb expects hit = %0d", what, exp);
                failures = failures + 1;
            end
        end
    endtask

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
        fault_addr_on  = 1'b0;
        fault_rd_addr  = 32'd0;
        cur_pf_on      = 1'b0;
        cur_pf_addr    = 32'd0;
        cur_pf_m       = 32'd0;
        tb_have_v      = 1'b0;
        tb_have_a      = 32'd0;
        tb_have_m      = 32'd0;
        tb_have_k      = 32'd0;
        run_hit        = 1'b0;
        run_pf_beats   = 0;
        keep_a         = 1'b0;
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
        vec8_ok        = 0;
        vec8_bad       = 0;
        cur_q8         = 1'b0;
        cur_bias       = 32'd0;
        cur_bias_sh    = 0;
        cur_bias_rs2   = 32'd0;
        cur_mult       = 32'd0;
        cur_shift      = 32'd0;
        cur_qofs       = 32'd0;
        cur_act        = 32'd0;
        w_strb_hold    = 4'd0;
        done_t         = 0;
        cnt_reads      = 0;
        n_pack_runs    = 0;
        for (i = 0; i < 4; i = i + 1)
            ref_cnt[i] = 32'd0;
        for (i = 0; i < MEM_WORDS; i = i + 1)
            mem[i] = 32'd0;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        tb_p    = dut.u_gemm_engine.P;
        dot_lat = 5 + $clog2(tb_p) / 2;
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

        // 2. 邊界：M·ceil(K/128) 剛好 1024（v3 Opt D）、A buffer 最壞的排法、M = 256、K = 2048、ldc = 4096、跨 4 KiB
        good_run(A_AREA - 32'h10, B_AREA - 32'h10, C_AREA - 32'h10, 256, 256, 2, 256, -128, 128);
        good_run(A_AREA, B_AREA, C_AREA, 32, 2048, 2, 32, 128, -128);
        good_run(A_AREA, B_AREA, C_AREA, 64, 2048, 2, 64, 128, -128);
        good_run(A_AREA, B_AREA, C_AREA, 64, 2048, 3, 64, 0, 7);           // pack，1024 個 entries 全用到
        good_run(A_AREA - 32'h4, B_AREA, C_AREA, 256, 512, 2, 256, 0, -127);
        good_run(A_AREA, B_AREA, C_AREA, 204, 513, 2, 204, 0, 3);          // 每列 5 個 entries，1020 個
        good_run(A_AREA, B_AREA, C_AREA, 255, 384, 2, 255, 0, 128);        // M 是奇數，765 個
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

        // 3b. v3 的重疊：算比讀 B 短很多（等 B）、寫回比算長（stall 時等 C bank）、和 BERT FC 一樣的比例；
        //     N = 5、6 讓兩個 bank 各輪到好幾次。RUN 和 RUN_Q8 都跑，全速與隨機 stall。
        for (i = 0; i < 4; i = i + 1) begin
            stall_mode = i % 2;
            good_run(A_AREA, B_AREA, C_AREA, 1, 2048, 5, 1, 3, -7);
            good_run(A_AREA, B_AREA, C_AREA, 256, 4, 5, 256, -5, 9);
            good_run(A_AREA, B_AREA, C_AREA, 64, 512, 6, 64, -128, 128);
            q8_params(1'b1, 32'h4000_0000, -7, 5, -128, 127);
            good_q8(C_AREA + 1, 1, 2048, 5, 3, 3, -7);
            good_q8(C_AREA + 3, 255, 3, 5, 257, -5, 9);
            good_q8(C_AREA + 2, 64, 512, 6, 64, -128, 128);
            cur_q8 = 1'b0;
        end

        // 4. C model 的測資：bit-exact 的 C 和 status 2 的判斷
        if ($value$plusargs("vectors=%s", vec_path))
            run_vectors;
        else
            $display("NOTE: no +vectors=..., C model cases skipped");

        // 5. 參數不合法（tb 自己再測幾個 C model 測資沒有的組合）
        stall_mode = 0;
        bad_param_run(A_AREA, B_AREA, C_AREA, 129, 1024, 1, 129, 0, 0, 2);     // M·ceil(K/128) = 1032
        bad_param_run(A_AREA, B_AREA, C_AREA, 205, 513, 1, 205, 0, 0, 2);      // 1025，M·K4 = 105780 沒超過 128 KB
        bad_param_run(A_AREA, B_AREA, C_AREA, 65, 2048, 1, 65, 0, 0, 2);       // 1040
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
                3: begin fault_rd_pos = 644; rows = 1; end      // token 2 的 B 最後一個 beat（token 0 算完才讀，這時 token 0 在寫）
                4: begin fault_wr_burst = 0; rows = 1; end      // token 0 的 BRESP（這時 token 1 在算、token 2 在讀）
                default: begin fault_wr_burst = 2; rows = 3; end // 最後一個 token 的 BRESP
            endcase
            ar0 = ar_count;
            aw0 = aw_count;
            issue_run(cur_a, cur_b, cur_c, cur_m, cur_k, cur_n, cur_ldc, cur_ao, cur_bo, st);
            expect_eq("RUN status with AXI error", st, 1);
            // case 3：出錯前 token 1 也可能已經算完開始寫（看讀 B 的 latency），所以允許多一個 token
            if (aw_count - aw0 < rows || aw_count - aw0 > rows + (t == 3 ? 1 : 0)) begin
                $display("FAIL: AXI error case %0d issued %0d AW, expected %0d", t, aw_count - aw0, rows);
                failures = failures + 1;
            end
            check_c(aw_count - aw0, 1'b0);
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

        // 10. RUN_Q8 小尺寸：C 從 word 裡的 4 種 byte 位置開始、K % 4 的四種情況、ldc = M（列和列共用 word）、
        //     有沒有 bias，全速與隨機 stall
        q8_params(1'b1, 32'h5A5A_5A5A, -7, 0, -128, 127);
        good_q8(C_AREA, 1, 1, 1, 1, 0, 0);
        for (i = 0; i < 24; i = i + 1) begin
            stall_mode = i % 2;
            rk = i % 6 + 1;
            rm = ($unsigned($random(seed)) % 9) + 1;
            random_q8(rk);
            good_q8(C_AREA + (i % 4), rm, rk, ($unsigned($random(seed)) % 5) + 1,
                    rm + ((i % 3 == 0) ? 0 : $unsigned($random(seed)) % 4),
                    ($unsigned($random(seed)) % 7) - 3, ($unsigned($random(seed)) % 7) - 3);
        end

        // 邊界：從 byte 3 開始的 M = 256（65 words、C buffer 的 byte 位置到 258）、M·ceil(K/128) = 1024、
        //       A buffer 最壞的排法、K = 2048、ldc = 4096、一列跨 4 KiB、ldc = 1
        stall_mode = 0;
        q8_params(1'b1, 32'h7FFF_FFFF, -9, -7, -128, 127);
        good_q8(C_AREA + 3, 4, 31, 3, 4, 1, 1);
        q8_params(1'b1, 32'h6D3A_06D4, -11, 5, -128, 127);
        good_q8(C_AREA + 3, 256, 256, 2, 256, -1, 2);
        q8_params(1'b0, 32'h4CCC_CCCD, -11, 0, -128, 127);
        good_q8(C_AREA + 1, 252, 257, 2, 252, 1, 1);
        q8_params(1'b1, 32'h5555_5555, -13, 3, -128, 127);
        good_q8(C_AREA + 2, 32, 2048, 2, 32, 1, -1);
        good_q8(C_AREA + 1, 64, 2048, 2, 64, 0, -3);
        good_q8(C_AREA + 3, 256, 512, 2, 256, 0, 5);
        q8_params(1'b1, 32'h7FFF_FFFF, -7, 0, -128, 127);
        good_q8(C_AREA + 2, 256, 1, 3, 4096, 3, 3);
        stall_mode = 1;
        q8_params(1'b1, 32'h5000_0000, -10, 0, -128, 127);
        good_q8(C_AREA + 32'h0FC1, 100, 40, 3, 100, 2, -2);
        q8_params(1'b0, 32'h5000_0000, -8, 1, -128, 127);
        good_q8(C_AREA + 32'h0FFF, 1, 4, 5, 1, 0, 0);

        // 每一種 shift，和參數的極端值：mult = 0、act_min = act_max、ReLU、bias 用到 int32 全範圍（acc + bias 會 wrap）
        for (i = 0; i < 32; i = i + 1) begin
            stall_mode = i % 2;
            r = $random(seed);
            q8_params(i & 1, {2'b01, r[29:0]}, -i, ($unsigned($random(seed)) % 256) - 128, -128, 127);
            good_q8(C_AREA + (i % 4), 5, 12, 2, 7, 1, -2);
        end
        stall_mode = 0;
        q8_params(1'b1, 32'd0, -5, 17, -128, 127);
        good_q8(C_AREA + 3, 9, 40, 2, 11, 2, 3);
        q8_params(1'b1, 32'h4000_0000, -10, -3, 5, 5);
        good_q8(C_AREA, 9, 40, 2, 11, 2, 3);
        q8_params(1'b1, 32'h4000_0000, -10, -128, -128, -128);
        good_q8(C_AREA + 1, 9, 40, 2, 11, 2, 3);
        q8_params(1'b1, 32'h4000_0000, -10, 30, 30, 127);
        good_q8(C_AREA + 2, 9, 40, 2, 11, 2, 3);
        for (i = 0; i < 4; i = i + 1) begin
            q8_params(1'b1, 32'h7FFF_FFFF, -i * 10, ($unsigned($random(seed)) % 256) - 128, -128, 127);
            cur_bias_sh = 0;
            good_q8(C_AREA + i, 17, 64, 2, 19, 128, 128);
        end

        // 10b. v3 Opt F：bias[n]（SET_BIAS rs2 = 1）。BERT 的 V FC 換成 A = token、B = 權重列（輸出 V^T，
        //      列和列差 128 bytes，pack），小尺寸、N = 512、bias 跨 4 KiB，全速與隨機 stall
        stall_mode = 0;
        q8_params(1'b1, 32'h5555_5555, -13, 3, -128, 127);
        cur_bias_rs2 = 32'd1;
        good_q8(C_AREA, 125, 512, 512, 128, 0, 0);
        for (i = 0; i < 16; i = i + 1) begin
            stall_mode = i % 2;
            rk = ($unsigned($random(seed)) % 300) + 1;
            rm = ($unsigned($random(seed)) % 20) + 1;
            random_q8(rk);
            q8_params(i % 4 != 3, cur_mult, cur_shift, cur_qofs, cur_act[15:0], cur_act[31:16]);
            cur_bias_rs2 = 32'd1;
            if (i % 2 == 1)
                cur_bias = BIAS_AREA + 32'h0F00 + 4 * ($unsigned($random(seed)) % 64);
            good_q8(C_AREA + (i % 4), rm, rk, (i % 5 == 0) ? 512 - i : ($unsigned($random(seed)) % 9) + 1,
                    rm + ($unsigned($random(seed)) % 4), (i % 3 == 0) ? 0 : ($unsigned($random(seed)) % 7) - 3,
                    ($unsigned($random(seed)) % 7) - 3);
        end
        stall_mode = 1;
        q8_params(1'b1, 32'h7FFF_FFFF, -7, 0, -128, 127);
        cur_bias_rs2 = 32'd1;
        good_q8(C_AREA + 1, 1, 4, 512, 1, 0, 0);
        stall_mode = 0;
        // rs2 不是 0、1，或 bias[n] 時 N > 512：status 2（有沒有 bias 都檢查）
        q8_params(1'b1, 32'h4000_0000, -8, 0, -128, 127);
        cur_bias_rs2 = 32'd1;
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 513, 9, 0, 0, 2);
        q8_params(1'b0, 32'h4000_0000, -8, 0, -128, 127);
        cur_bias_rs2 = 32'd1;
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 513, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 0, -128, 127);
        cur_bias_rs2 = 32'd2;
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        cur_bias_rs2 = 32'h8000_0001;
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b0, 32'h4000_0000, -8, 0, -128, 127);
        cur_bias_rs2 = 32'd3;
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 0, -128, 127);
        cur_bias_rs2 = 32'd0;
        good_q8(C_AREA + 2, 8, 4, 600, 9, 0, 0);                      // bias[m] 時 N 可以 > 512
        q8_params(1'b0, 32'h4000_0000, -8, 0, -128, 127);

        // 11. 隨機尺寸、隨機位址（C 任何 byte、bias 常常跨 4 KiB），RUN_Q8 和 RUN 交錯
        for (i = 0; i < 60; i = i + 1) begin
            stall_mode = i % 2;
            random_shape;
            if (i % 3 == 2) begin
                good_run(rand_addr(A_AREA), rand_addr(B_AREA), rand_addr(C_AREA), rm, rk, rn, rldc, rao, rbo);
            end else begin
                if (($random(seed) & 1) == 0) begin
                    rao = ($unsigned($random(seed)) % 7) - 3;
                    rbo = ($unsigned($random(seed)) % 7) - 3;
                end
                random_q8(rk);
                if (cur_bias != 32'd0)
                    cur_bias = BIAS_AREA + 32'h0E00 + 4 * ($unsigned($random(seed)) % 128);
                set_shape(rand_addr(A_AREA), rand_addr(B_AREA), rand_addr(C_AREA) + ($unsigned($random(seed)) % 4),
                          rm, rk, rn, rldc, rao, rbo);
                fill_operands($random(seed));
                run_and_check(1'b0);
            end
        end

        // 12. RUN_Q8 參數不合法（tb 自己再測幾個 C model 測資沒有的組合），和 RUN 的 C 不對齊
        stall_mode = 0;
        q8_params(1'b1, 32'h8000_0000, -8, 0, -128, 127);
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, 32'hFFFF_FFE0, 0, -128, 127);           // shift = -32
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, 32'd1, 0, -128, 127);
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 32'd128, -128, 127);
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 32'hFFFF_FF7F, -128, 127);          // out_off = -129
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 0, 16'h0001, 16'h0000);             // act_min > act_max
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 0, 16'hFF7F, 16'h007F);             // act_min = -129
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 0, 16'hFF80, 16'h0080);             // act_max = 128
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b1, 32'h4000_0000, -8, 0, -128, 127);
        cur_bias = BIAS_AREA + 2;
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        q8_params(1'b0, 32'h4000_0000, -8, 0, -128, 127);
        bad_param_run(A_AREA, B_AREA, C_AREA + 1, 8, 4, 2, 7, 0, 0, 2);       // ldc < M
        bad_param_run(A_AREA + 1, B_AREA, C_AREA + 1, 8, 4, 2, 9, 0, 0, 2);
        cur_q8 = 1'b0;
        bad_param_run(A_AREA, B_AREA, C_AREA + 2, 8, 4, 1, 8, 0, 0, 2);       // RUN 的 C 還是要 word aligned

        // 13. RUN_Q8 的 AXI 錯誤：M = 40、K = 60（每列 15 words）、N = 3、ldc = 47 bytes、有 bias，每個 token 一個 write burst
        //     bias 是 R beat 0..39，LOAD_A 是 40..639，token t 的 B 是 640 + 15t ..
        for (i = 0; i < 12; i = i + 1) begin
            stall_mode = i % 2;
            q8_params(1'b1, 32'h5000_0000, -9, 3, -128, 127);
            set_shape(A_AREA, B_AREA, C_AREA + 32'h1001, 40, 60, 3, 47, -3, 2);
            fill_operands($random(seed));
            t = i / 2;
            case (t)
                0: begin fault_rd_pos = 0;   rows = 0; end      // bias 第一個 beat
                1: begin fault_rd_pos = 39;  rows = 0; end      // bias 最後一個 beat
                2: begin fault_rd_pos = 40;  rows = 0; end      // LOAD_A 第一個 beat
                3: begin fault_rd_pos = 684; rows = 1; end      // token 2 的 B 最後一個 beat
                4: begin fault_wr_burst = 0; rows = 1; end      // token 0 的 BRESP
                default: begin fault_wr_burst = 2; rows = 3; end // 最後一個 token 的 BRESP
            endcase
            aw0 = aw_count;
            issue_run(cur_a, cur_b, cur_c, cur_m, cur_k, cur_n, cur_ldc, cur_ao, cur_bo, st);
            expect_eq("RUN_Q8 status with AXI error", st, 1);
            if (aw_count - aw0 < rows || aw_count - aw0 > rows + (t == 3 ? 1 : 0)) begin
                $display("FAIL: RUN_Q8 AXI error case %0d issued %0d AW, expected %0d", t, aw_count - aw0, rows);
                failures = failures + 1;
            end
            check_c(aw_count - aw0, 1'b0);
            fault_rd_pos   = -1;
            fault_wr_burst = -1;
            run_and_check(1'b0);                                // 錯誤之後下一次 RUN_Q8 要正常
        end

        // 14. RUN_Q8 的 SET 在 RUN 之後保留：只換資料直接 RUN_Q8；只換 SET_QO 再 RUN_Q8；
        //     之後只送 6 個 SET 的 RUN 不能讀 bias，也不受 requantize 參數影響
        stall_mode = 0;
        q8_params(1'b1, 32'h6000_0000, -10, -5, -128, 127);
        good_q8(C_AREA + 2, 13, 37, 3, 20, -2, 3);
        fill_operands($random(seed));                           // 換 A、B、bias 的內容，不重送任何 SET
        rd_beat_cnt = 0;
        run_active  = 1'b1;
        addr_check  = 1'b1;
        cpu_op7(1'b1, F3_RUN, 0, 0, st);
        addr_check  = 1'b0;
        run_active  = 1'b0;
        runs = runs + 1;
        expect_eq("RUN_Q8 reusing previous SETs", st, 0);
        expect_eq("RUN_Q8 reusing previous SETs: read beats", rd_beat_cnt, (cur_m + cur_n) * cur_k4 / 4 + cur_m);
        check_c(cur_n, 1'b0);
        cur_qofs = 32'd9;
        cur_act  = {16'd60, 16'hFFF0};                          // act_min = -16，act_max = 60
        cpu_op7(1'b1, F3_SET_QO, cur_qofs, cur_act, r);
        expect_eq("SET_QO rd", r, 0);
        fill_operands($random(seed));
        rd_beat_cnt = 0;
        run_active  = 1'b1;
        addr_check  = 1'b1;
        cpu_op7(1'b1, F3_RUN, 0, 0, st);
        addr_check  = 1'b0;
        run_active  = 1'b0;
        runs = runs + 1;
        expect_eq("RUN_Q8 after SET_QO only", st, 0);
        check_c(cur_n, 1'b0);
        for (i = 0; i < 4; i = i + 1)
            good_run(A_AREA, B_AREA, C_AREA, 13, 37, 3, 20, -9, 11);

        // 15. v3 Opt G：SET_PF 和 A prefetch。讀的 beats 數由 tb 自己記的另一個 bank 決定（run_and_check 檢查），
        //     hit 時 C 只能從 prefetch 進來的 A 算出來。
        //   a) 4 個 tile（K 一樣、M 隨機），隨機挑一串 RUN，每次 prefetch 下一個（可以是同一個 tile）：
        //      第二個以後都 hit；K = 2048 時有一個 tile 是 M·ceil(K/128) = 1024；RUN、RUN_Q8（有時有 bias）交錯，
        //      pack 和不 pack 都有，N = 1 的 RUN 幾乎沒有時間 prefetch，一半有 AXI stall
        pf_hits = 0;
        for (t = 0; t < 12; t = t + 1) begin
            stall_mode = t % 2;
            pf_k  = (t == 0) ? 2048 : (t == 1) ? 128 : (t == 2) ? 129 : ($unsigned($random(seed)) % 2048) + 1;
            pf_k4 = (pf_k + 3) / 4 * 4;
            pf_e  = (pf_k + 127) / 128;
            for (j = 0; j < 4; j = j + 1) begin
                rows      = (1024 / pf_e > 256) ? 256 : 1024 / pf_e;
                pf_ms[j]  = (j == 1) ? rows : ($unsigned($random(seed)) % rows) + 1;
                fill_tile(tile_addr(j), pf_ms[j], pf_k4, $random(seed));
            end
            pf_steps = 3 + $unsigned($random(seed)) % 4;
            pf_cur   = $unsigned($random(seed)) % 4;
            for (i = 0; i < pf_steps; i = i + 1) begin
                pf_next = (i + 1 < pf_steps) ? $unsigned($random(seed)) % 4 : -1;
                if (($random(seed) & 1) == 0) begin
                    cur_q8 = 1'b0;
                end else begin
                    random_q8(pf_k);
                end
                if (($random(seed) & 1) == 0)
                    tile_run(pf_cur, pf_next, (t == 3) ? 1 : 1 + $unsigned($random(seed)) % 6,
                             $unsigned($random(seed)) % 4, 0, ($unsigned($random(seed)) % 256) - 127);
                else
                    tile_run(pf_cur, pf_next, (t == 3) ? 1 : 1 + $unsigned($random(seed)) % 6,
                             $unsigned($random(seed)) % 4, ($unsigned($random(seed)) % 257) - 128,
                             ($unsigned($random(seed)) % 257) - 128);
                expect_hit("prefetch chain", i > 0);
                if (run_hit)
                    pf_hits = pf_hits + 1;
                pf_cur = pf_next;
            end
        end
        cur_q8 = 1'b0;

        //   b) prefetch 的 tile 和下一筆 RUN 的 A 不一樣（M、K、address 其中一個不同）：照原本讀 A；
        //      這筆 RUN 也把記錄清掉，所以之後改了那個 tile 的內容再用它，C 要是新的值
        stall_mode = 0;
        pf_k  = 200;
        pf_k4 = 200;
        for (t = 0; t < 4; t = t + 1) begin
            pf_ms[0] = 30;
            pf_ms[1] = 30;
            fill_tile(tile_addr(0), 30, pf_k4, $random(seed));
            fill_tile(tile_addr(1), 30, pf_k4, $random(seed));
            tile_run(0, 1, 3, 2, -3, 7);
            case (t)
                0: begin                                        // M 不同
                    pf_ms[1] = 29;
                    tile_run(1, -1, 3, 2, -3, 7);
                    pf_ms[1] = 30;
                end
                1: begin                                        // K 不同（address、M 一樣）
                    pf_k  = 196;
                    pf_k4 = 196;
                    tile_run(1, -1, 3, 2, -3, 7);
                    pf_k  = 200;
                    pf_k4 = 200;
                end
                2: begin                                        // address 不同
                    set_shape(tile_addr(1) + 200, B_AREA, C_AREA, 30, 200, 3, 32, -3, 7);
                    keep_a = 1'b1;
                    fill_operands($random(seed));
                    keep_a = 1'b0;
                    run_and_check(1'b0);
                end
                default: begin                                  // 對照：一樣就 hit
                    tile_run(1, -1, 3, 2, -3, 7);
                    expect_hit("prefetch same tile", 1'b1);
                end
            endcase
            if (t < 3) begin
                expect_hit("prefetch mismatch", 1'b0);
                fill_tile(tile_addr(1), 30, pf_k4, $random(seed));
                tile_run(1, -1, 3, 2, -3, 7);
                expect_hit("prefetch record cleared", 1'b0);
            end
        end

        //   c) 參數不合法的 RUN（status 2）不動記錄，但 SET_PF 被它用掉：
        //      之後的 RUN 還是 hit，而且沒有再 prefetch（run_and_check 檢查讀的 beats 和 address）
        tile_run(0, 1, 2, 0, 0, 5);
        cur_pf_on   = 1'b1;
        cur_pf_addr = tile_addr(2);
        cur_pf_m    = 30;
        bad_param_run(A_AREA, B_AREA, C_AREA, 8, 0, 1, 8, 0, 0, 2);        // K = 0
        tile_run(1, -1, 2, 0, 0, 5);
        expect_hit("prefetch kept across PARAM_ERR", 1'b1);

        //      prefetch 的參數不合法：status 2、沒有 AXI；rs1 = 0 時不看 rs2
        for (t = 0; t < 7; t = t + 1) begin
            cur_pf_on = 1'b1;
            case (t)
                0: begin cur_pf_addr = tile_addr(2);     cur_pf_m = 0;            end
                1: begin cur_pf_addr = tile_addr(2);     cur_pf_m = 257;          end
                2: begin cur_pf_addr = tile_addr(2) + 1; cur_pf_m = 8;            end
                3: begin cur_pf_addr = tile_addr(2) + 2; cur_pf_m = 8;            end
                4: begin cur_pf_addr = tile_addr(2);     cur_pf_m = 65;           end   // 65·16 > 1024
                5: begin cur_pf_addr = tile_addr(2);     cur_pf_m = 32'h8000_0001; end
                default: begin cur_pf_addr = 32'hFFFF_FFFF; cur_pf_m = 1;          end
            endcase
            bad_param_run(A_AREA, B_AREA, C_AREA, 8, (t == 4) ? 2048 : 4, 1, 8, 0, 0, 2);
        end
        cur_pf_on   = 1'b1;                                     // rs1 = 0：不 prefetch，rs2 不管
        cur_pf_addr = 32'd0;
        cur_pf_m    = 32'hFFFF_FFFF;
        good_run(A_AREA, B_AREA, C_AREA, 13, 37, 3, 20, -9, 11);
        expect_eq("tb prefetch record after rs1 = 0", tb_have_v, 0);
        cur_pf_on   = 1'b1;                                     // 剛好 M·ceil(K/128) = 1024 的 prefetch（K = 2048、M = 64）
        cur_pf_addr = tile_addr(2);
        cur_pf_m    = 64;
        good_run(A_AREA, B_AREA, C_AREA, 3, 2048, 2, 3, 0, 9);
        expect_eq("tb prefetch record after M·E = 1024", tb_have_v, 1);

        //   d) AXI 錯誤：prefetch 讀到 SLVERR（tile 的第一個、中間、最後一個 beat），或最後一個 token 的 BRESP 錯：
        //      status 1、寫出去的 token 是對的；之後同一個 tile 不能 hit
        for (t = 0; t < 8; t = t + 1) begin
            stall_mode = t % 2;
            pf_k     = 60;
            pf_k4    = 60;
            pf_ms[1] = 40;
            fill_tile(tile_addr(1), 40, 60, $random(seed));
            set_shape(A_AREA, B_AREA, C_AREA + 32'h1000, 40, 60, 3, 48, -128, 5);
            fill_operands($random(seed));
            cur_pf_on   = 1'b1;
            cur_pf_addr = tile_addr(1);
            cur_pf_m    = 40;
            case (t / 2)
                0: begin fault_addr_on = 1'b1; fault_rd_addr = tile_addr(1);              end
                1: begin fault_addr_on = 1'b1; fault_rd_addr = tile_addr(1) + 4 * 300;    end
                2: begin fault_addr_on = 1'b1; fault_rd_addr = tile_addr(1) + 4 * 599;    end
                default: fault_wr_burst = 2;
            endcase
            ar0 = ar_count;
            aw0 = aw_count;
            issue_run(cur_a, cur_b, cur_c, cur_m, cur_k, cur_n, cur_ldc, cur_ao, cur_bo, st);
            expect_eq("RUN status with a prefetch AXI error", st, 1);
            check_c(aw_count - aw0, 1'b0);
            fault_addr_on  = 1'b0;
            fault_wr_burst = -1;
            tile_run(1, -1, 3, 8, -128, 5);
            expect_hit("after a prefetch AXI error", 1'b0);
        end

        if (failures == 0)
            $display("PASS (%0d RUNs incl. %0d + %0d RUN and %0d + %0d RUN_Q8 C model cases, %0d of them packed, %0d prefetch hits, %0d CUSTOM-0 instructions incl. %0d READ_CNT, %0d AR / %0d AW bursts)",
                     runs, vec_ok, vec_bad, vec8_ok, vec8_bad, n_pack_runs, pf_hits, ops, cnt_reads, ar_count, aw_count);
        else
            $display("FAIL: %0d errors in %0d RUNs", failures, runs);

        $finish;
    end

endmodule
