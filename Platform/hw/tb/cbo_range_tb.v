`timescale 1ns / 1ps
// v3 Opt H（cbo range）的差分測試，用 tb/run_cbo_eq.sh 一起跑（要 Backend_top_old 等）。
// 同一串隨機操作做成兩個程式：
//   dut_ref（改之前的 CPU）：每個 line 一條 cbo.clean / cbo.flush / cbo.inval
//   dut_new（現在的 CPU）：一條 cbo range（custom-1，rs1 = 開頭，rs2 = 結尾，不含）
// 兩邊各有一塊 memory（line 為單位，延遲隨機）。操作有 sw / sb、lw（累加到 x19）、cbo、
// fence.i、NPU 指令（tb 在 NPU_start 時直接改 memory，模擬 NPU 寫入）。
// 跑完兩邊 memory 和 register file 要完全一樣。每個 range 之後接 lw x0, 0(x6)，NPU 指令前也有，
// 這樣 NPU 指令一定在前面的 cbo 都做完之後才開始。
module cbo_range_tb;

reg clk = 0, rst_n = 0;
always #5 clk = ~clk;

localparam [31:0] BASE  = 32'h6000_0000;
localparam        LINES = 4096;             // 128 KB
localparam        PMAX  = 400000;

integer seed, nops, rs;
integer rs_ref, rs_new;

// ---------------- 兩份程式 ----------------
reg [31:0] prog_ref [0:PMAX-1];
reg [31:0] prog_new [0:PMAX-1];
integer nref = 0, nnew = 0;

task emit_ref; input [31:0] w; begin prog_ref[nref] = w; nref = nref + 1; end endtask
task emit_new; input [31:0] w; begin prog_new[nnew] = w; nnew = nnew + 1; end endtask
task emit_both; input [31:0] w; begin emit_ref(w); emit_new(w); end endtask

function [31:0] i_lui;  input [4:0] rd; input [19:0] imm; i_lui = {imm, rd, 7'b0110111}; endfunction
function [31:0] i_addi; input [4:0] rd; input [4:0] r1; input [11:0] imm; i_addi = {imm, r1, 3'b000, rd, 7'b0010011}; endfunction
function [31:0] i_add;  input [4:0] rd; input [4:0] r1; input [4:0] r2; i_add = {7'd0, r2, r1, 3'b000, rd, 7'b0110011}; endfunction
function [31:0] i_sw;   input [4:0] r2; input [4:0] r1; input [11:0] imm; i_sw = {imm[11:5], r2, r1, 3'b010, imm[4:0], 7'b0100011}; endfunction
function [31:0] i_sb;   input [4:0] r2; input [4:0] r1; input [11:0] imm; i_sb = {imm[11:5], r2, r1, 3'b000, imm[4:0], 7'b0100011}; endfunction
function [31:0] i_lw;   input [4:0] rd; input [4:0] r1; input [11:0] imm; i_lw = {imm, r1, 3'b010, rd, 7'b0000011}; endfunction
function [31:0] i_cbo;  input [1:0] mode; input [4:0] r1;   // 0 clean, 1 flush, 2 inval
    i_cbo = {(mode == 2'd0) ? 12'h001 : (mode == 2'd1) ? 12'h002 : 12'h000, r1, 3'b010, 5'd0, 7'b0001111};
endfunction
function [31:0] i_range; input [2:0] f3; input [4:0] r1; input [4:0] r2; i_range = {7'd0, r2, r1, f3, 5'd0, 7'b0101011}; endfunction
localparam [31:0] I_FENCEI = 32'h0000_100f;
localparam [31:0] I_NPU    = 32'h0000_000b;   // custom-0，rd = x0

task li_both; input [4:0] rd; input [31:0] v;
    begin emit_both(i_lui(rd, v[31:12] + v[11])); emit_both(i_addi(rd, rd, v[11:0])); end
endtask
task li_ref; input [4:0] rd; input [31:0] v;
    begin emit_ref(i_lui(rd, v[31:12] + v[11])); emit_ref(i_addi(rd, rd, v[11:0])); end
endtask
task li_new; input [4:0] rd; input [31:0] v;
    begin emit_new(i_lui(rd, v[31:12] + v[11])); emit_new(i_addi(rd, rd, v[11:0])); end
endtask

// NPU 指令時改 memory 的內容（兩邊照同樣的順序用）
integer nbd = 0;
reg [11:0] bd_line [0:PMAX-1];
reg [2:0]  bd_word [0:PMAX-1];
reg [31:0] bd_val  [0:PMAX-1];

integer n_range = 0, n_range_lines = 0, n_big = 0, n_empty = 0, n_wrap = 0, n_part = 0, n_bigclean = 0;
integer win;   // 目前 store / load 集中的 window（line index）

function integer urand; input integer n; begin urand = $unsigned($random(rs)) % n; end endfunction

task gen_range;
    integer s, e, lines, l0, k, mode, f3, kind;
    begin
        kind = urand(20);
        mode = urand(3);
        f3   = (mode == 1 && urand(2)) ? 3 : mode;     // flush：funct3 1 或 3
        l0   = win + urand(1600) - 200;
        s    = BASE + l0 * 32 + ((urand(3) == 0) ? urand(32) : 0);
        if (kind == 0)      e = s - urand(64);                        // 空的或反過來
        else if (kind == 1) e = s + 1 + urand(40);                    // 一兩個 line
        else if (kind == 2) e = s + 512 * 32;                         // 剛好 512 個 line
        else if (kind == 3) e = s + 513 * 32 + urand(32);
        else if (kind == 4) begin                                     // set index 繞回 0
            s = BASE + ((win / 512) * 512 + 500 + urand(12)) * 32 + urand(32);
            e = s + (20 + urand(100)) * 32 + urand(32);
        end
        else                e = s + 1 + urand(urand(2) ? 64 * 32 : 1400 * 32);
        // ref 的每個 line 的 cbo 在 BASE 以下會走 AXI-Lite（tb 沒接），所以不讓 range 低於 BASE
        if (s < BASE) begin e = e + (BASE - s); s = BASE; end
        if (mode == 2 && urand(2) == 0) begin                         // inval 多半是對齊的
            s = s & ~31; e = (e + 31) & ~31;
        end
        // 只做 inval 時，部分的 line 一樣整條丟掉（和每個 line 的 cbo.inval 一樣）
        lines = (e > s) ? ((e + 31) / 32 - s / 32) : 0;
        n_range = n_range + 1;
        n_range_lines = n_range_lines + lines;
        if (lines == 0) n_empty = n_empty + 1;
        if (lines > 512) n_big = n_big + 1;
        if (kind == 4) n_wrap = n_wrap + 1;
        if ((s % 32) != 0 || (e % 32) != 0) n_part = n_part + 1;
        // new：一條指令
        li_new(5'd7, s);
        li_new(5'd8, e);
        emit_new(i_range(f3[2:0], 5'd7, 5'd8));
        // ref：每個 line 一條 cbo
        if (lines > 0) begin
            li_ref(5'd9, s & ~31);
            for (k = 0; k < lines; k = k + 1) begin
                emit_ref(i_cbo(mode[1:0], 5'd9));
                emit_ref(i_addi(5'd9, 5'd9, 12'd32));
            end
        end
        emit_both(i_lw(5'd0, 5'd6, 12'd0));
    end
endtask

task gen_program;
    integer op, i, a, k, n_tmp;
    begin
        nref = 0; nnew = 0; nbd = 0;
        li_both(5'd6, BASE);
        li_both(5'd19, 32'd0);
        emit_both(i_lw(5'd0, 5'd6, 12'd0));
        win = 64;
        for (i = 0; i < nops; i = i + 1) begin
            if (urand(200) == 0) win = urand(LINES - 1600) + 200;
            op = urand(100);
            if (op < 8) begin                        // 連續寫 8–40 個 line（隔 512 個 line 的兩段，兩個 way 都 dirty）
                a = BASE + (win + urand(800)) * 32;
                k = 8 + urand(33);
                li_both(5'd9, a);
                li_both(5'd10, $random(rs));
                for (n_tmp = 0; n_tmp < k; n_tmp = n_tmp + 1) begin
                    emit_both(i_sw(5'd10, 5'd9, (n_tmp % 2) ? 12'd4 : 12'd28));
                    emit_both(i_sw(5'd10, 5'd9, 12'h7f0));   // 往後 63 個 line 再寫一次
                    emit_both(i_addi(5'd9, 5'd9, 12'd32));
                end
                li_both(5'd9, a + 512 * 32);
                for (n_tmp = 0; n_tmp < k; n_tmp = n_tmp + 1) begin
                    emit_both(i_sb(5'd10, 5'd9, n_tmp % 32));
                    emit_both(i_addi(5'd9, 5'd9, 12'd32));
                end
            end else if (op < 40) begin              // store
                a = BASE + (win + urand(1400)) * 32 + urand(8) * 4;
                if (urand(8) == 0) a = BASE + urand(LINES) * 32 + urand(8) * 4;
                li_both(5'd9, a);
                li_both(5'd10, $random(rs));
                if (urand(4) == 0) emit_both(i_sb(5'd10, 5'd9, urand(4)));
                else               emit_both(i_sw(5'd10, 5'd9, 12'd0));
            end else if (op < 65) begin              // load，累加到 x19
                a = BASE + (win + urand(1400)) * 32 + urand(8) * 4;
                li_both(5'd9, a);
                k = 11 + urand(8);
                emit_both(i_lw(k[4:0], 5'd9, 12'd0));
                emit_both(i_add(5'd19, 5'd19, k[4:0]));
            end else if (op < 88) begin
                gen_range;
            end else if (op < 97) begin              // NPU 寫 memory
                bd_line[nbd] = (urand(2) ? win + urand(1400) : urand(LINES));
                bd_word[nbd] = urand(8);
                bd_val[nbd]  = $random(rs);
                nbd = nbd + 1;
                emit_both(i_lw(5'd0, 5'd6, 12'd0));
                emit_both(I_NPU);
            end else if (op < 98) begin
                emit_both(I_FENCEI);
            end else begin                           // 大範圍的 clean：ref 用 fence.i
                li_new(5'd7, BASE - 32'h1_0000);
                li_new(5'd8, BASE + 32'h4_0000);
                emit_new(i_range(3'd0, 5'd7, 5'd8));
                emit_ref(I_FENCEI);
                emit_both(i_lw(5'd0, 5'd6, 12'd0));
                n_bigclean = n_bigclean + 1;
            end
            if (nref > PMAX - 6000 || nnew > PMAX - 6000) i = nops;
        end
        // 最後全部寫回，兩邊的 memory 才能比
        emit_both(I_FENCEI);
        emit_both(i_lw(5'd0, 5'd6, 12'd0));
        emit_both(I_NPU);
        $display("program: ref %0d, new %0d instructions, %0d ranges (%0d lines, %0d empty, %0d > 512 lines, %0d wrap, %0d partial) + %0d whole-cache cleans, %0d NPU writes",
                 nref, nnew, n_range, n_range_lines, n_empty, n_big, n_wrap, n_part, n_bigclean, nbd);
    end
endtask

// ---------------- 兩個 CPU ----------------
`define OUTS(p) \
wire        p``req_inst_o, p``redirect_valid_o, p``invalidate_o, p``ifetch_hold_o; \
wire [31:0] p``redirect_pc_o; \
wire        p``resolve_valid_o, p``resolve_is_branch_o, p``resolve_is_jump_o, p``resolve_taken_o; \
wire [31:0] p``resolve_pc_o, p``resolve_target_o, p``dbus_rm_addr; \
wire        p``dbus_rm_vld, p``dbus_wm_vld; \
wire [255:0] p``dbus_wm_data; \
wire        p``awvalid, p``wvalid, p``bready, p``arvalid, p``rready; \
wire [31:0] p``awaddr, p``wdata, p``araddr; \
wire [3:0]  p``wstrb; \
wire [31:0] p``rs1_o, p``rs2_o, p``funct7_o; \
wire        p``NPU_start; \
wire [3:0]  p``funct3_o; \
reg         p``inst_rdy_i; \
reg  [31:0] p``inst_pc_i, p``inst_i; \
reg         p``invalid_complete_i; \
reg         p``dbus_rm_rdy, p``dbus_rm_complete, p``dbus_wm_rdy, p``dbus_wm_complete; \
reg [255:0] p``dbus_rm_data; \
reg         p``NPU_done; \
reg  [31:0] p``pc;

`OUTS(o_)
`OUTS(n_)

`define CONN(p) \
    .clk(clk), .rst_n(rst_n), \
    .inst_rdy_i(p``inst_rdy_i), .inst_pc_i(p``inst_pc_i), .inst_i(p``inst_i), .inst_pred_taken_i(1'b0), \
    .req_inst_o(p``req_inst_o), .redirect_valid_o(p``redirect_valid_o), .redirect_pc_o(p``redirect_pc_o), \
    .invalidate_o(p``invalidate_o), .invalid_complete_i(p``invalid_complete_i), .ifetch_hold_o(p``ifetch_hold_o), \
    .resolve_valid_o(p``resolve_valid_o), .resolve_is_branch_o(p``resolve_is_branch_o), \
    .resolve_is_jump_o(p``resolve_is_jump_o), .resolve_taken_o(p``resolve_taken_o), \
    .resolve_pc_o(p``resolve_pc_o), .resolve_target_o(p``resolve_target_o), \
    .dbus_rm_addr(p``dbus_rm_addr), .dbus_rm_rdy(p``dbus_rm_rdy), .dbus_rm_data(p``dbus_rm_data), \
    .dbus_rm_success(1'b1), .dbus_rm_complete(p``dbus_rm_complete), .dbus_rm_vld(p``dbus_rm_vld), \
    .dbus_wm_rdy(p``dbus_wm_rdy), .dbus_wm_data(p``dbus_wm_data), .dbus_wm_vld(p``dbus_wm_vld), \
    .dbus_wm_success(1'b1), .dbus_wm_complete(p``dbus_wm_complete), \
    .m_axi_lite_awvalid(p``awvalid), .m_axi_lite_awready(1'b0), .m_axi_lite_awaddr(p``awaddr), \
    .m_axi_lite_wvalid(p``wvalid), .m_axi_lite_wready(1'b0), .m_axi_lite_wdata(p``wdata), \
    .m_axi_lite_wstrb(p``wstrb), .m_axi_lite_bvalid(1'b0), .m_axi_lite_bready(p``bready), \
    .m_axi_lite_bresp(2'b00), .m_axi_lite_arvalid(p``arvalid), .m_axi_lite_arready(1'b0), \
    .m_axi_lite_araddr(p``araddr), .m_axi_lite_rvalid(1'b0), .m_axi_lite_rready(p``rready), \
    .m_axi_lite_rdata(32'd0), .m_axi_lite_rresp(2'b00), \
    .rs1_o(p``rs1_o), .rs2_o(p``rs2_o), .NPU_out(32'd0), .NPU_start(p``NPU_start), \
    .NPU_done(p``NPU_done), .funct3_o(p``funct3_o), .funct7_o(p``funct7_o)

Backend_top_old dut_ref (`CONN(o_));
Backend_top     dut_new (`CONN(n_));

// ---------------- memory、NPU、instruction 的模型（兩邊各一份，延遲各自隨機） ----------------
reg [255:0] mem_ref [0:LINES-1];
reg [255:0] mem_new [0:LINES-1];
integer errors = 0;

function integer lidx; input [31:0] a; begin lidx = (a - BASE) >> 5; end endfunction

`define MODEL(p, MEM, PROG, NPROG, RS) \
reg        p``rd_busy, p``wr_busy, p``npu_busy; \
reg [31:0] p``rd_addr; \
integer    p``rd_wait, p``wr_wait, p``npu_wait, p``nbd_used, p``n_wb, p``n_inv_wait, p``npu_seen; \
initial begin p``rd_busy = 0; p``wr_busy = 0; p``npu_busy = 0; p``nbd_used = 0; p``n_wb = 0; p``npu_seen = 0; end \
always @(posedge clk) if (!rst_n) begin \
    p``rd_busy <= 0; p``wr_busy <= 0; p``npu_busy <= 0; \
end else begin \
    if (p``dbus_rm_vld && p``dbus_rm_rdy && !p``rd_busy) begin \
        if (p``dbus_rm_addr < BASE || p``dbus_rm_addr >= BASE + LINES * 32) begin \
            errors = errors + 1; $display("ERROR %s: read outside the region %h", `"p`", p``dbus_rm_addr); end \
        p``rd_busy <= 1; p``rd_addr <= p``dbus_rm_addr; p``rd_wait <= $unsigned($random(RS)) % 6; \
    end \
    if (p``rd_busy && p``dbus_rm_complete) p``rd_busy <= 0; \
    else if (p``rd_busy && p``rd_wait > 0) p``rd_wait <= p``rd_wait - 1; \
    if (p``dbus_wm_vld && p``dbus_wm_rdy && !p``wr_busy) begin \
        if (p``dbus_rm_addr < BASE || p``dbus_rm_addr >= BASE + LINES * 32) begin \
            errors = errors + 1; $display("ERROR %s: write outside the region %h", `"p`", p``dbus_rm_addr); end \
        else MEM[lidx(p``dbus_rm_addr)] = p``dbus_wm_data; \
        p``n_wb = p``n_wb + 1; \
        p``wr_busy <= 1; p``wr_wait <= $unsigned($random(RS)) % 6; \
    end \
    if (p``wr_busy && p``dbus_wm_complete) p``wr_busy <= 0; \
    else if (p``wr_busy && p``wr_wait > 0) p``wr_wait <= p``wr_wait - 1; \
    if (p``NPU_start && !p``npu_busy) begin \
        p``npu_seen = p``npu_seen + 1; \
        if (p``nbd_used < nbd) begin \
            MEM[bd_line[p``nbd_used]][bd_word[p``nbd_used] * 32 +: 32] = bd_val[p``nbd_used]; \
            p``nbd_used = p``nbd_used + 1; \
        end \
        p``npu_busy <= 1; p``npu_wait <= $unsigned($random(RS)) % 4; \
    end \
    if (p``npu_busy && p``NPU_done) p``npu_busy <= 0; \
    else if (p``npu_busy && p``npu_wait > 0) p``npu_wait <= p``npu_wait - 1; \
end \
always @(negedge clk) begin \
    p``dbus_rm_rdy = !p``rd_busy && ($unsigned($random(RS)) % 3 != 0); \
    p``dbus_wm_rdy = !p``wr_busy && ($unsigned($random(RS)) % 3 != 0); \
    p``invalid_complete_i = ($unsigned($random(RS)) % 3) == 0; \
    p``dbus_rm_complete = p``rd_busy && p``rd_wait == 0; \
    p``dbus_rm_data     = MEM[lidx(p``rd_addr)]; \
    p``dbus_wm_complete = p``wr_busy && p``wr_wait == 0; \
    p``NPU_done         = p``npu_busy && p``npu_wait == 0; \
    p``inst_pc_i        = p``pc; \
    p``inst_rdy_i       = (p``pc >> 2) < NPROG; \
    p``inst_i           = ((p``pc >> 2) < NPROG) ? PROG[p``pc >> 2] : 32'h0000_0013; \
end \
always @(posedge clk) if (!rst_n) p``pc <= 0; \
    else if (p``redirect_valid_o) p``pc <= p``redirect_pc_o; \
    else if (p``req_inst_o && p``inst_rdy_i) p``pc <= p``pc + 4;

`MODEL(o_, mem_ref, prog_ref, nref, rs_ref)
`MODEL(n_, mem_new, prog_new, nnew, rs_new)

// range 指令的 cycles：dispatch 到 clean_done
integer r_t0, r_max_cyc = 0, r_cyc = 0, r_cnt = 0;
always @(posedge clk) if (rst_n) begin
    if (dut_new.m_MEM.dispatch_is_range) r_t0 = $time;
    if (dut_new.m_dcache.clean_done_o && dut_new.m_MEM.range_active) begin
        r_cnt = r_cnt + 1;
        r_cyc = r_cyc + ($time - r_t0) / 10;
        if (($time - r_t0) / 10 > r_max_cyc) r_max_cyc = ($time - r_t0) / 10;
    end
end

// NPU 指令開始時，前面的 range 一定做完了
always @(posedge clk) if (rst_n && n_NPU_start && dut_new.m_MEM.range_active) begin
    errors = errors + 1;
    $display("ERROR: NPU_start while a cbo range is running");
end

integer i, cyc, idle, ncyc_max;
initial begin
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    if (!$value$plusargs("nops=%d", nops)) nops = 3000;
    rs = seed; rs_ref = seed * 7 + 1; rs_new = seed * 13 + 5;
    $display("cbo_range_tb seed %0d, %0d ops", seed, nops);
    for (i = 0; i < LINES; i = i + 1) begin
        mem_ref[i] = {$random(rs), $random(rs), $random(rs), $random(rs), $random(rs), $random(rs), $random(rs), $random(rs)};
        mem_new[i] = mem_ref[i];
    end
    gen_program;
    repeat (4) @(posedge clk);
    #1 rst_n = 1;
    cyc = 0; idle = 0;
    ncyc_max = (nref + nnew) * 40 + 100000;
    // 兩邊都吃完程式、最後的 NPU 指令也做完，再等 200 cycles
    while (!((o_pc >> 2) >= nref && (n_pc >> 2) >= nnew && o_npu_seen == nbd + 1 && n_npu_seen == nbd + 1
             && idle > 200) && cyc < ncyc_max) begin
        @(posedge clk);
        cyc = cyc + 1;
        if ((o_pc >> 2) >= nref && (n_pc >> 2) >= nnew) idle = idle + 1;
        if (cyc % 100000 == 0)
            $display("  cycle %0d: ref pc %0d / %0d, new pc %0d / %0d, NPU %0d %0d / %0d",
                     cyc, o_pc >> 2, nref, n_pc >> 2, nnew, o_npu_seen, n_npu_seen, nbd + 1);
    end
    if (cyc >= ncyc_max) begin
        errors = errors + 1;
        $display("ERROR: timeout, ref pc %0d / %0d, new pc %0d / %0d", o_pc >> 2, nref, n_pc >> 2, nnew);
    end
    for (i = 0; i < LINES; i = i + 1)
        if (mem_ref[i] !== mem_new[i]) begin
            errors = errors + 1;
            if (errors <= 5) $display("MISMATCH line %0d: ref %h\n                 new %h", i, mem_ref[i], mem_new[i]);
        end
    // x7、x8（new 的 range）和 x9（ref 的 line 位址）兩邊本來就不一樣
    for (i = 1; i < 32; i = i + 1)
        if (i != 7 && i != 8 && i != 9 && dut_ref.m_Register.regs[i] !== dut_new.m_Register.regs[i]) begin
            errors = errors + 1;
            $display("MISMATCH x%0d: ref %h new %h", i, dut_ref.m_Register.regs[i], dut_new.m_Register.regs[i]);
        end
    $display("cycles %0d; write-backs ref %0d new %0d; cbo range %0d done, %0d cycles in total, longest %0d; x19 = %h",
             cyc, o_n_wb, n_n_wb, r_cnt, r_cyc, r_max_cyc, dut_new.m_Register.regs[19]);
    if (errors == 0 && r_cnt == n_range + n_bigclean) $display("PASS");
    else if (errors == 0) $display("FAIL: %0d cbo range done, %0d expected", r_cnt, n_range + n_bigclean);
    else $display("FAIL: %0d errors", errors);
    $finish;
end

endmodule
