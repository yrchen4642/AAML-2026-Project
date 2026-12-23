`timescale 1ns / 1ps

// v3 Opt K（SP_CAP、RUN_SP，NPU_README.md 第 27 節）：照 gen_sp_vectors.cc 產生的檔案送指令給 NPU top，
// memory 的內容和指令回傳值都要和 C model（sw/project/npu_emu.cc）一樣。檔案格式寫在 gen_sp_vectors.cc。
// 同時檢查：
//   - 每個 RUN_SP 讀、寫的 beats 剛好等於 C model 的數字（LOAD_A：只讀用得到的權重；WRITE_C）
//   - AXI：VALID 之後訊號不變、不跨 4 KiB、RLAST 和 WLAST 的位置、WSTRB 沒開的 bytes 不寫、
//     最多 8 筆 outstanding、指令結束之後沒有留下沒收完的 burst
// stall 0：AR 之後固定 12 個 cycles 開始一個 cycle 一個 beat；stall 1：每個 channel 隨機停。
// 用法：vvp sp_tb.vvp +vectors=<檔案>；加 +verbose 印出每個 RUN_SP 的 cycles。
module sp_tb;

    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg  [31:0] rs1_i = 0;
    reg  [31:0] rs2_i = 0;
    wire [31:0] NPU_out;
    reg         NPU_start = 1'b0;
    wire        NPU_done;
    reg  [ 3:0] funct3_i = 0;
    reg  [31:0] funct7_i = 0;

    wire [31:0] AWADDR, WDATA, ARADDR;
    wire [ 7:0] AWLEN, ARLEN;
    wire [ 3:0] WSTRB;
    wire        AWVALID, WLAST, WVALID, BREADY, ARVALID, RREADY;
    reg         AWREADY = 0, WREADY = 0, BVALID = 0, ARREADY = 0, RLAST = 0, RVALID = 0;
    reg  [ 1:0] BRESP = 0, RRESP = 0;
    reg  [31:0] RDATA = 0;

    NPU dut (
        .clk (clk), .rst_n (rst_n), .rs1_i (rs1_i), .rs2_i (rs2_i), .NPU_out (NPU_out),
        .NPU_start (NPU_start), .NPU_done (NPU_done), .funct3_i (funct3_i), .funct7_i (funct7_i),
        .M_AXI_AWADDR (AWADDR), .M_AXI_AWLEN (AWLEN), .M_AXI_AWSIZE (), .M_AXI_AWBURST (), .M_AXI_AWLOCK (),
        .M_AXI_AWCACHE (), .M_AXI_AWPROT (), .M_AXI_AWQOS (), .M_AXI_AWUSER (), .M_AXI_AWVALID (AWVALID),
        .M_AXI_AWREADY (AWREADY), .M_AXI_WDATA (WDATA), .M_AXI_WSTRB (WSTRB), .M_AXI_WLAST (WLAST),
        .M_AXI_WVALID (WVALID), .M_AXI_WREADY (WREADY), .M_AXI_BRESP (BRESP), .M_AXI_BVALID (BVALID),
        .M_AXI_BREADY (BREADY), .M_AXI_ARADDR (ARADDR), .M_AXI_ARLEN (ARLEN), .M_AXI_ARSIZE (), .M_AXI_ARBURST (),
        .M_AXI_ARLOCK (), .M_AXI_ARCACHE (), .M_AXI_ARPROT (), .M_AXI_ARQOS (), .M_AXI_ARUSER (),
        .M_AXI_ARVALID (ARVALID), .M_AXI_ARREADY (ARREADY), .M_AXI_RID (4'd0), .M_AXI_RDATA (RDATA),
        .M_AXI_RRESP (RRESP), .M_AXI_RLAST (RLAST), .M_AXI_RVALID (RVALID), .M_AXI_RREADY (RREADY)
    );

    always #5 clk = ~clk;

    localparam MEM_WORDS = 524288;                  // 2 MB，和 gen_sp_vectors.cc 一樣
    localparam LAT       = 12;
    reg [31:0] mem [0:MEM_WORDS-1];

    integer failures = 0;
    integer stall = 0;
    integer seed = 1;
    integer err_kind = 0;
    integer err_pos = 0;
    integer rd_beats = 0, wr_beats = 0, b_cnt = 0;
    reg     clr_cnt = 0;

    task fail;
        input [8*48-1:0] msg;
        begin
            if (failures < 20)
                $display("FAIL t=%0t: %0s", $time, msg);
            failures = failures + 1;
        end
    endtask

    function go;                                    // 這個 cycle 不停
        input integer unused;
        go = (stall == 0) || (($random(seed) & 3) != 0);
    endfunction

    // ---------------- AXI read ----------------
    reg [31:0] rq_addr [0:15];
    reg [ 7:0] rq_len  [0:15];
    integer    rq_t    [0:15];
    integer    rq_wr = 0, rq_rd = 0, r_idx = 0, now = 0;
    reg        ar_hold = 0;
    reg [39:0] ar_prev = 0;
    integer    ai;

    always @(posedge clk) begin
        now <= now + 1;
        if (clr_cnt)
            rd_beats <= 0;
        if (ar_hold && !(ARVALID && ({ARADDR, ARLEN} == ar_prev)))
            fail("AR changed before ARREADY");
        ar_hold <= ARVALID && !ARREADY;
        ar_prev <= {ARADDR, ARLEN};
        ARREADY <= go(0);
        if (ARVALID && ARREADY) begin
            if ({1'b0, ARADDR[11:0]} + {3'd0, ARLEN, 2'b00} + 13'd4 > 13'd4096)
                fail("AR crosses 4 KiB");
            if ((ARADDR[31:21] != 11'h400) || (ARADDR[1:0] != 2'b00))
                fail("AR address");
            if (rq_wr - rq_rd >= 8)
                fail("too many outstanding reads");
            rq_addr[rq_wr % 16] <= ARADDR;
            rq_len [rq_wr % 16] <= ARLEN;
            rq_t   [rq_wr % 16] <= now + LAT + ((stall == 0) ? 0 : ($random(seed) & 15));
            rq_wr <= rq_wr + 1;
        end

        if (RVALID && RREADY && !clr_cnt)
            rd_beats <= rd_beats + 1;
        if (!RVALID || RREADY) begin
            RVALID <= 1'b0;
            if ((rq_rd != rq_wr) && (now >= rq_t[rq_rd % 16]) && go(0)) begin
                ai      = ((rq_addr[rq_rd % 16] - 32'h8000_0000) >> 2) + r_idx;
                RVALID <= 1'b1;
                RDATA  <= mem[ai];
                RLAST  <= (r_idx == rq_len[rq_rd % 16]);
                RRESP  <= (err_kind == 1 && (rd_beats + ((RVALID && RREADY) ? 1 : 0)) == err_pos) ? 2'b10 : 2'b00;
                if (r_idx == rq_len[rq_rd % 16]) begin
                    r_idx <= 0;
                    rq_rd <= rq_rd + 1;
                end else begin
                    r_idx <= r_idx + 1;
                end
            end
        end
    end

    // ---------------- AXI write ----------------
    reg [31:0] wq_addr [0:15];
    reg [ 7:0] wq_len  [0:15];
    integer    wq_wr = 0, wq_rd = 0, w_idx = 0, b_owe = 0, wi;
    reg        aw_hold = 0, w_hold = 0;
    reg [39:0] aw_prev = 0;
    reg [36:0] w_prev = 0;

    always @(posedge clk) begin
        if (clr_cnt) begin
            wr_beats <= 0;
            b_cnt    <= 0;
        end
        if (aw_hold && !(AWVALID && ({AWADDR, AWLEN} == aw_prev)))
            fail("AW changed before AWREADY");
        if (w_hold && !(WVALID && ({WDATA, WSTRB, WLAST} == w_prev)))
            fail("W changed before WREADY");
        aw_hold <= AWVALID && !AWREADY;
        aw_prev <= {AWADDR, AWLEN};
        w_hold  <= WVALID && !WREADY;
        w_prev  <= {WDATA, WSTRB, WLAST};
        AWREADY <= go(0);
        if (AWVALID && AWREADY) begin
            if ({1'b0, AWADDR[11:0]} + {3'd0, AWLEN, 2'b00} + 13'd4 > 13'd4096)
                fail("AW crosses 4 KiB");
            if ((AWADDR[31:21] != 11'h400) || (AWADDR[1:0] != 2'b00))
                fail("AW address");
            wq_addr[wq_wr % 16] = AWADDR;
            wq_len [wq_wr % 16] = AWLEN;
            wq_wr = wq_wr + 1;
        end
        if (WVALID && WREADY) begin
            if (wq_rd == wq_wr) begin
                fail("W before AW");
            end else begin
                wi = ((wq_addr[wq_rd % 16] - 32'h8000_0000) >> 2) + w_idx;
                if (WSTRB[0]) mem[wi][ 7: 0] = WDATA[ 7: 0];
                if (WSTRB[1]) mem[wi][15: 8] = WDATA[15: 8];
                if (WSTRB[2]) mem[wi][23:16] = WDATA[23:16];
                if (WSTRB[3]) mem[wi][31:24] = WDATA[31:24];
                if (WLAST != (w_idx == wq_len[wq_rd % 16]))
                    fail("WLAST");
                if (w_idx == wq_len[wq_rd % 16]) begin
                    w_idx = 0;
                    wq_rd = wq_rd + 1;
                    b_owe = b_owe + 1;
                end else begin
                    w_idx = w_idx + 1;
                end
            end
            if (!clr_cnt)
                wr_beats <= wr_beats + 1;
        end
        WREADY <= go(0) && (wq_rd != wq_wr);        // 先收 AW 再收 W

        if (BVALID && BREADY) begin
            BVALID <= 1'b0;
            if (!clr_cnt)
                b_cnt <= b_cnt + 1;
        end else if (!BVALID && (b_owe != 0) && go(0)) begin
            BVALID <= 1'b1;
            BRESP  <= (err_kind == 2 && b_cnt == err_pos) ? 2'b10 : 2'b00;
            b_owe  = b_owe - 1;
        end
    end

    // ---------------- 照檔案跑 ----------------
    reg [8*256-1:0] fname;
    reg [8*8-1:0]   op;
    integer    fd, code, i, n, line, cmds, runs, words, t0, cyc, wait_n;
    reg [31:0] v0, v1, v2, v3, v4, got;
    reg        verbose, quit;

    initial begin
        if (!$value$plusargs("vectors=%s", fname)) begin
            $display("FAIL: +vectors missing");
            $finish;
        end
        verbose = $test$plusargs("verbose");
        fd = $fopen(fname, "r");
        for (i = 0; i < MEM_WORDS; i = i + 1)
            mem[i] = 32'd0;
        line = 0; cmds = 0; runs = 0; words = 0; quit = 0; cyc = 0;
        repeat (5) @(negedge clk);
        rst_n = 1'b1;
        repeat (3) @(negedge clk);
        while (!quit) begin
            code = $fscanf(fd, " %s", op);
            line = line + 1;
            if (code != 1) begin
                fail("vector file ends early");
                quit = 1;
            end else case (op[7:0])
                "W", "K": begin
                    code = $fscanf(fd, "%h %h", v0, v1);
                    for (i = 0; i < v1; i = i + 1) begin
                        code = $fscanf(fd, "%h", v2);
                        if (op[7:0] == "W") begin
                            mem[v0 + i] = v2;
                        end else begin
                            words = words + 1;
                            if (mem[v0 + i] !== v2) begin
                                if (failures < 20)
                                    $display("line %0d: mem[%h] = %h, expected %h", line, v0 + i, mem[v0 + i], v2);
                                fail("memory differs from the C model");
                            end
                        end
                    end
                end
                "C": begin
                    code = $fscanf(fd, "%h %h %h %h %h", v0, v1, v2, v3, v4);
                    clr_cnt = 1'b1;
                    @(negedge clk);
                    clr_cnt   = 1'b0;
                    funct3_i  = v0[3:0];
                    funct7_i  = v1;
                    rs1_i     = v2;
                    rs2_i     = v3;
                    NPU_start = 1'b1;
                    t0        = now;
                    @(negedge clk);
                    NPU_start = 1'b0;
                    wait_n    = 0;
                    while (!NPU_done && (wait_n < 4000000)) begin
                        @(negedge clk);
                        wait_n = wait_n + 1;
                    end
                    cyc  = now - t0;
                    got  = NPU_out;
                    cmds = cmds + 1;
                    if (!NPU_done) begin
                        fail("command timeout");
                        quit = 1;
                    end
                    if (got !== v4) begin
                        $display("line %0d: f3=%0d f7=%0d rd=%h, expected %h", line, v0, v1, got, v4);
                        fail("wrong rd");
                    end
                    if ((rq_rd != rq_wr) || RVALID || (wq_rd != wq_wr) || (b_owe != 0) || BVALID)
                        fail("bursts left after the command");
                    err_kind = 0;
                end
                "B": begin
                    code = $fscanf(fd, "%h %h", v0, v1);
                    runs = runs + 1;
                    if ((rd_beats != v0) || (wr_beats != v1)) begin
                        $display("line %0d: beats %0d %0d, expected %0d %0d", line, rd_beats, wr_beats, v0, v1);
                        fail("AXI beats");
                    end
                    if (verbose)
                        $display("RUN_SP %0d: %0d cycles, %0d read beats, %0d write beats", runs, cyc, rd_beats, wr_beats);
                end
                "S": code = $fscanf(fd, "%h", stall);
                "E": code = $fscanf(fd, "%h %h", err_kind, err_pos);
                "Q": quit = 1;
                default: begin
                    fail("unknown line in the vector file");
                    quit = 1;
                end
            endcase
        end
        if (failures == 0)
            $display("PASS: %0d commands, %0d RUN_SP, %0d words compared", cmds, runs, words);
        else
            $display("FAILED: %0d failures", failures);
        $finish;
    end

endmodule
