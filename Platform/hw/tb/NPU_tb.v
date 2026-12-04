`timescale 1ns / 1ps

// NPU top-level：模擬 CPU 送 CUSTOM-0（NPU_start pulse + rs1/rs2/funct3/funct7），
// 檢查暫定 encoding、NPU_done 的 handshake，以及 dot product 結果。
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
    wire [31:0] WDATA;
    wire [ 3:0] WSTRB;
    wire        WLAST;
    wire        WVALID;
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
        .M_AXI_AWREADY (1'b1),
        .M_AXI_WDATA   (WDATA),
        .M_AXI_WSTRB   (WSTRB),
        .M_AXI_WLAST   (WLAST),
        .M_AXI_WVALID  (WVALID),
        .M_AXI_WREADY  (1'b1),
        .M_AXI_BRESP   (2'b00),
        .M_AXI_BVALID  (1'b0),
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

    localparam F3_SCALAR = 4'd0;
    localparam F3_CONFIG = 4'd3;
    localparam F3_RUN    = 4'd4;
    localparam F3_STATUS = 4'd5;

    integer seed;
    integer failures;
    integer ops;

    // ---------------- 模擬 DDR（LHS 在 0x8xxx_xxxx，RHS 在 0x9xxx_xxxx） ----------------
    reg [31:0] salt;

    function [31:0] word_at;
        input [31:0] a;
        begin
            word_at = ({a[31:2], 2'b00} * 32'h9E37_79B1) ^ salt;
        end
    endfunction

    function signed [7:0] byte_at;
        input [31:0] a;
        reg   [31:0] w;
        begin
            w = word_at(a);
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

    function [31:0] pack_offsets;
        input signed [8:0] lo;
        input signed [8:0] ro;
        begin
            pack_offsets = {7'd0, ro, 7'd0, lo};
        end
    endfunction

    // ---------------- AXI slave model ----------------
    integer     stall_mode;
    integer     fault_pos;      // -1：不注入；否則 RHS 區域第 fault_pos 個 beat 回 SLVERR
    reg         s_active;
    reg  [31:0] s_addr;
    integer     s_len;
    integer     s_idx;
    integer     s_latency;
    integer     rhs_beats;
    integer     ar_count;
    reg         RREADY_sampled;

    always @(posedge clk) RREADY_sampled <= RREADY;

    always @(posedge clk) begin
        if (rst_n) begin
            if (ARVALID && ARREADY) begin
                ar_count  = ar_count + 1;
                s_active  = 1'b1;
                s_addr    = ARADDR;
                s_len     = ARLEN + 1;
                s_idx     = 0;
                s_latency = stall_mode ? ($random(seed) & 15) : 4;
            end
            if (RVALID && RREADY) begin
                if (s_addr[28])
                    rhs_beats = rhs_beats + 1;
                s_idx = s_idx + 1;
                if (RLAST)
                    s_active = 1'b0;
            end
        end
    end

    always @(negedge clk) begin
        if (rst_n) begin
            ARREADY = !s_active && (stall_mode ? ($random(seed) & 1) : 1'b1);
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
                RRESP = (fault_pos >= 0 && s_addr[28] && rhs_beats == fault_pos) ? 2'b10 : 2'b00;
            end
        end
    end

    // ---------------- CPU 端 handshake 檢查 ----------------
    reg         op_pending;
    integer     done_cnt;
    reg  [31:0] done_value;

    always @(posedge clk) begin
        if (rst_n) begin
            if (AWVALID || WVALID) begin
                $display("FAIL t=%0t: write channel became valid", $time);
                failures = failures + 1;
            end
            if (NPU_done) begin
                if (!op_pending) begin
                    $display("FAIL t=%0t: NPU_done without an outstanding instruction", $time);
                    failures = failures + 1;
                end
                done_cnt   = done_cnt + 1;
                done_value = NPU_out;
                op_pending = 1'b0;
            end
        end
    end

    // 模擬一條 CUSTOM-0：start pulse 一個 cycle，等 NPU_done，回傳 NPU_out。
    // start 之後故意把 rs1/rs2/funct 改成亂數，確認 NPU 自己 latch 住了需要的值。
    task cpu_op;
        input  [ 3:0] f3;
        input  [31:0] f7;
        input  [31:0] a;
        input  [31:0] b;
        output [31:0] result;
        integer timeout;
        integer before;
        begin
            @(negedge clk);
            funct3_i   = f3;
            funct7_i   = f7;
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
            while (done_cnt == before && timeout < 20000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (timeout >= 20000) begin
                $display("FAIL: funct3=%0d never returned NPU_done", f3);
                failures = failures + 1;
            end
            result = done_value;

            // 再看兩個 cycle，不能有第二個 NPU_done。
            repeat (2) @(negedge clk);
            if (done_cnt != before + 1) begin
                $display("FAIL: funct3=%0d returned %0d NPU_done pulses", f3, done_cnt - before);
                failures = failures + 1;
            end
            ops = ops + 1;
        end
    endtask

    task expect_eq;
        input [8*40-1:0] what;
        input [31:0] actual;
        input [31:0] expected;
        begin
            if (actual !== expected) begin
                $display("FAIL %0s: got %0d (0x%h), expected %0d (0x%h)",
                         what, $signed(actual), actual, $signed(expected), expected);
                failures = failures + 1;
            end
        end
    endtask

    // 一層 FC/BMM 的用法：DP_CONFIG 一次，接著多筆 DP_RUN，每筆後面檢查 DP_STATUS。
    task dot_check;
        input [31:0]        lhs;
        input [31:0]        rhs;
        input integer       k;
        input signed [8:0]  lo;
        input signed [8:0]  ro;
        reg   [31:0] r;
        begin
            cpu_op(F3_RUN, 0, lhs, rhs, r);
            expect_eq("DP_RUN result", r, ref_dot(lhs, rhs, k, lo, ro));
            cpu_op(F3_STATUS, 0, 0, 0, r);
            expect_eq("DP_STATUS after good run", r, 0);
        end
    endtask

    function integer k_list;
        input integer idx;
        begin
            case (idx)
                0: k_list = 1;
                1: k_list = 5;
                2: k_list = 64;
                3: k_list = 125;
                4: k_list = 512;
                default: k_list = 2048;
            endcase
        end
    endfunction

    integer k_idx;
    integer row;
    integer m;
    integer ar_before;
    reg signed [8:0] lo;
    reg signed [8:0] ro;
    reg [31:0] r;

    initial begin
        clk        = 1'b0;
        rst_n      = 1'b0;
        rs1_i      = 32'd0;
        rs2_i      = 32'd0;
        NPU_start  = 1'b0;
        funct3_i   = 4'd0;
        funct7_i   = 32'd0;
        ARREADY    = 1'b0;
        RVALID     = 1'b0;
        RDATA      = 32'd0;
        RRESP      = 2'b00;
        RLAST      = 1'b0;
        s_active   = 1'b0;
        s_addr     = 32'd0;
        s_len      = 0;
        s_idx      = 0;
        s_latency  = 0;
        rhs_beats  = 0;
        ar_count   = 0;
        stall_mode = 0;
        fault_pos  = -1;
        op_pending = 1'b0;
        done_cnt   = 0;
        done_value = 32'd0;
        seed       = 32'h00C0_FFEE;
        salt       = 32'h2468_ACE0;
        failures   = 0;
        ops        = 0;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // 1. 平台 NPU stub test 用的 SCALAR：100 + 200 + 5 = 305
        cpu_op(F3_SCALAR, 5, 100, 200, r);
        expect_eq("SCALAR", r, 305);

        // 2. 沒有 DP_CONFIG 就 DP_RUN：reset 後 K = 0 → 回 0、status = 01、沒有任何 AR
        ar_before = ar_count;
        cpu_op(F3_RUN, 0, 32'h8000_1000, 32'h9000_1000, r);
        expect_eq("DP_RUN without config", r, 0);
        cpu_op(F3_STATUS, 0, 0, 0, r);
        expect_eq("DP_STATUS bad K", r, 1);
        expect_eq("AR count for bad K", ar_count - ar_before, 0);

        // 3. 每種 K 設定一次，接著 4 個 rows（不同 alignment）的 DP_RUN，全速與隨機 stall 各一輪
        for (m = 0; m < 2; m = m + 1) begin
            stall_mode = m;
            for (k_idx = 0; k_idx < 6; k_idx = k_idx + 1) begin
                lo = ($random(seed) % 128) + 1;
                ro = (k_idx % 2 == 0) ? 9'sd0 : (($random(seed) % 128) + 1);   // FC：rhs_offset = 0
                salt = $random(seed);
                cpu_op(F3_CONFIG, 0, k_list(k_idx), pack_offsets(lo, ro), r);
                expect_eq("DP_CONFIG return", r, 0);
                for (row = 0; row < 4; row = row + 1)
                    dot_check(32'h8000_0FF0 + 3 * row + k_idx,
                              32'h9000_2000 + 2052 * row + 7 * k_idx,
                              k_list(k_idx), lo, ro);
            end
        end

        // 4. offset 邊界：-127 與 128 都要正確 sign-extend
        stall_mode = 0;
        cpu_op(F3_CONFIG, 0, 300, pack_offsets(-9'sd127, 9'sd128), r);
        dot_check(32'h8000_3001, 32'h9000_3003, 300, -9'sd127, 9'sd128);
        cpu_op(F3_CONFIG, 0, 300, pack_offsets(9'sd128, -9'sd127), r);
        dot_check(32'h8000_3001, 32'h9000_3003, 300, 9'sd128, -9'sd127);

        // 5. 不合法的 K：0、2049、4096（不能被截斷成 0 以外的值）、超過 12 bits
        cpu_op(F3_CONFIG, 0, 2049, 0, r);
        cpu_op(F3_RUN, 0, 32'h8000_1000, 32'h9000_1000, r);
        expect_eq("DP_RUN K=2049", r, 0);
        cpu_op(F3_STATUS, 0, 0, 0, r);
        expect_eq("DP_STATUS K=2049", r, 1);
        cpu_op(F3_CONFIG, 0, 32'h0000_1001, 0, r);   // 4097：截斷後會變成 1，必須被擋下
        ar_before = ar_count;
        cpu_op(F3_RUN, 0, 32'h8000_1000, 32'h9000_1000, r);
        cpu_op(F3_STATUS, 0, 0, 0, r);
        expect_eq("DP_STATUS K=4097", r, 1);
        expect_eq("AR count for K=4097", ar_count - ar_before, 0);

        // 6. RHS 讀取時 SLVERR：回 0、status = 10，下一筆正常
        cpu_op(F3_CONFIG, 0, 512, pack_offsets(9'sd3, -9'sd9), r);
        fault_pos = 77;
        rhs_beats = 0;
        cpu_op(F3_RUN, 0, 32'h8000_1002, 32'h9000_1001, r);
        expect_eq("DP_RUN with SLVERR", r, 0);
        cpu_op(F3_STATUS, 0, 0, 0, r);
        expect_eq("DP_STATUS SLVERR", r, 2);
        fault_pos = -1;
        dot_check(32'h8000_1002, 32'h9000_1001, 512, 9'sd3, -9'sd9);

        // 7. 沒定義的 funct3：也要回 NPU_done，NPU_out = 0
        cpu_op(4'd1, 0, 32'h1234, 32'h5678, r);
        expect_eq("funct3=1", r, 0);
        cpu_op(4'd2, 0, 32'h1234, 32'h5678, r);
        expect_eq("funct3=2", r, 0);
        cpu_op(4'd6, 0, 32'h1234, 32'h5678, r);
        expect_eq("funct3=6", r, 0);
        cpu_op(4'd7, 0, 32'h1234, 32'h5678, r);
        expect_eq("funct3=7", r, 0);

        // 8. 設定在 DP_RUN 之間保持：SCALAR / STATUS 不會改到 DP_CONFIG 的值
        cpu_op(F3_CONFIG, 0, 125, pack_offsets(-9'sd20, 9'sd0), r);
        cpu_op(F3_SCALAR, 1, 2, 3, r);
        expect_eq("SCALAR between runs", r, 6);
        dot_check(32'h8000_4003, 32'h9000_4001, 125, -9'sd20, 9'sd0);

        if (failures == 0)
            $display("PASS (%0d CUSTOM-0 instructions)", ops);
        else
            $display("FAIL: %0d errors in %0d CUSTOM-0 instructions", failures, ops);

        $finish;
    end

endmodule
