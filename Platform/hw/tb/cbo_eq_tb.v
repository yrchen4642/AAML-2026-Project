`timescale 1ns / 1ps
// v3 Opt H（cbo range，custom-1）的 CPU 等價檢查，從 tb/ras_eq_tb.v 改來。
// 改之前（Backend_top_old 等，由 tb/run_cbo_eq.sh 從 git 取出）和現在的 Backend_top 吃同樣的
// 隨機指令和 bus 回應，每個 cycle 比對所有輸出和 RAS 的 sp，每 1000 cycles 比對 register file。
// 隨機指令不產生 cbo range 的 encoding（它的行為本來就不一樣，另外用 tb/cbo_range_tb.v 測），
// 其他指令（包括 fence.i、cbo.*、隨機的 32-bit word）兩邊只要有一個 cycle 不同就 FAIL。
module cbo_eq_tb;

reg clk = 0, rst_n = 0;
integer rs;
always #5 clk = ~clk;

reg         inst_rdy_i, inst_pred_taken_i, invalid_complete_i;
reg  [31:0] inst_pc_i, inst_i;
reg         dbus_rm_rdy, dbus_rm_success, dbus_rm_complete;
reg [255:0] dbus_rm_data;
reg         dbus_wm_rdy, dbus_wm_success, dbus_wm_complete;
reg         awready, wready, bvalid, arready, rvalid;
reg  [1:0]  bresp, rresp;
reg  [31:0] rdata, NPU_out;
reg         NPU_done;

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
wire [3:0]  p``funct3_o;

`OUTS(o_)
`OUTS(n_)

`define CONN(p) \
    .clk(clk), .rst_n(rst_n), \
    .inst_rdy_i(inst_rdy_i), .inst_pc_i(inst_pc_i), .inst_i(inst_i), .inst_pred_taken_i(inst_pred_taken_i), \
    .req_inst_o(p``req_inst_o), .redirect_valid_o(p``redirect_valid_o), .redirect_pc_o(p``redirect_pc_o), \
    .invalidate_o(p``invalidate_o), .invalid_complete_i(invalid_complete_i), .ifetch_hold_o(p``ifetch_hold_o), \
    .resolve_valid_o(p``resolve_valid_o), .resolve_is_branch_o(p``resolve_is_branch_o), \
    .resolve_is_jump_o(p``resolve_is_jump_o), .resolve_taken_o(p``resolve_taken_o), \
    .resolve_pc_o(p``resolve_pc_o), .resolve_target_o(p``resolve_target_o), \
    .dbus_rm_addr(p``dbus_rm_addr), .dbus_rm_rdy(dbus_rm_rdy), .dbus_rm_data(dbus_rm_data), \
    .dbus_rm_success(dbus_rm_success), .dbus_rm_complete(dbus_rm_complete), .dbus_rm_vld(p``dbus_rm_vld), \
    .dbus_wm_rdy(dbus_wm_rdy), .dbus_wm_data(p``dbus_wm_data), .dbus_wm_vld(p``dbus_wm_vld), \
    .dbus_wm_success(dbus_wm_success), .dbus_wm_complete(dbus_wm_complete), \
    .m_axi_lite_awvalid(p``awvalid), .m_axi_lite_awready(awready), .m_axi_lite_awaddr(p``awaddr), \
    .m_axi_lite_wvalid(p``wvalid), .m_axi_lite_wready(wready), .m_axi_lite_wdata(p``wdata), \
    .m_axi_lite_wstrb(p``wstrb), .m_axi_lite_bvalid(bvalid), .m_axi_lite_bready(p``bready), \
    .m_axi_lite_bresp(bresp), .m_axi_lite_arvalid(p``arvalid), .m_axi_lite_arready(arready), \
    .m_axi_lite_araddr(p``araddr), .m_axi_lite_rvalid(rvalid), .m_axi_lite_rready(p``rready), \
    .m_axi_lite_rdata(rdata), .m_axi_lite_rresp(rresp), \
    .rs1_o(p``rs1_o), .rs2_o(p``rs2_o), .NPU_out(NPU_out), .NPU_start(p``NPU_start), \
    .NPU_done(NPU_done), .funct3_o(p``funct3_o), .funct7_o(p``funct7_o)

Backend_top_old dut_old (`CONN(o_));
Backend_top     dut_new (`CONN(n_));

wire [1023:0] o_all = {o_req_inst_o, o_redirect_valid_o, o_redirect_pc_o, o_invalidate_o, o_ifetch_hold_o,
    o_resolve_valid_o, o_resolve_is_branch_o, o_resolve_is_jump_o, o_resolve_taken_o, o_resolve_pc_o,
    o_resolve_target_o, o_dbus_rm_addr, o_dbus_rm_vld, o_dbus_wm_vld, o_dbus_wm_data, o_awvalid, o_wvalid,
    o_bready, o_arvalid, o_rready, o_awaddr, o_wdata, o_araddr, o_wstrb, o_rs1_o, o_rs2_o, o_funct7_o,
    o_NPU_start, o_funct3_o};
wire [1023:0] n_all = {n_req_inst_o, n_redirect_valid_o, n_redirect_pc_o, n_invalidate_o, n_ifetch_hold_o,
    n_resolve_valid_o, n_resolve_is_branch_o, n_resolve_is_jump_o, n_resolve_taken_o, n_resolve_pc_o,
    n_resolve_target_o, n_dbus_rm_addr, n_dbus_rm_vld, n_dbus_wm_vld, n_dbus_wm_data, n_awvalid, n_wvalid,
    n_bready, n_arvalid, n_rready, n_awaddr, n_wdata, n_araddr, n_wstrb, n_rs1_o, n_rs2_o, n_funct7_o,
    n_NPU_start, n_funct3_o};

// ---------------- 隨機指令 ----------------
function [4:0] rreg;
    input dummy;
    reg [3:0] r;
    begin
        r = $unsigned($random(rs)) % 16;
        if (r < 4)       rreg = 5'd1;           // x1、x5 是 link register，RAS 會看
        else if (r < 6)  rreg = 5'd5;
        else if (r < 7)  rreg = 5'd0;
        else             rreg = 5'd2 + ($unsigned($random(rs)) % 4);
    end
endfunction

// load/store/cbo 的 base：大多用 x6、x7（DDR，可以 cache），cbo 一定用
function [4:0] rbase;
    input must;
    begin
        if (must || ($unsigned($random(rs)) % 10) < 7) rbase = ($unsigned($random(rs)) % 2) ? 5'd6 : 5'd7;
        else rbase = rreg(0);
    end
endfunction

function [31:0] gen_inst;
    input dummy;
    reg [6:0] r;
    reg [2:0] f3;
    reg [11:0] imm;
    reg [12:0] boff;
    reg [20:0] joff;
    reg [3:0] t4; reg [5:0] t6; reg [19:0] t20; reg [1:0] t2; reg [2:0] t3; reg t1;
    begin
        r    = $unsigned($random(rs)) % 100;
        imm  = ($unsigned($random(rs)) % 2) ? ($unsigned($random(rs)) % 64) : $unsigned($random(rs));
        t4 = $unsigned($random(rs)); t6 = $unsigned($random(rs)); t20 = $unsigned($random(rs)); t2 = $unsigned($random(rs)) % 3; t3 = $unsigned($random(rs)); t1 = $unsigned($random(rs));
        boff = {($unsigned($random(rs)) % 2) ? 7'h7f : 7'h00, t4, 2'b00};
        joff = {($unsigned($random(rs)) % 2) ? 13'h1fff : 13'h0000, t6, 2'b00};
        if (r < 20) begin                       // OP-IMM
            f3 = $unsigned($random(rs)) % 8;
            if (f3 == 3'd1)      imm = {7'h00, imm[4:0]};
            else if (f3 == 3'd5) imm = {($unsigned($random(rs)) % 2) ? 7'h20 : 7'h00, imm[4:0]};
            gen_inst = {imm, rreg(0), f3, rreg(0), 7'b0010011};
        end else if (r < 30) begin              // OP，含 M extension
            f3 = $unsigned($random(rs)) % 8;
            case ($unsigned($random(rs)) % 4)
                0: gen_inst = {7'h01, rreg(0), rreg(0), f3, rreg(0), 7'b0110011};
                1: gen_inst = {(f3 == 3'd0 || f3 == 3'd5) ? 7'h20 : 7'h00, rreg(0), rreg(0), f3, rreg(0), 7'b0110011};
                default: gen_inst = {7'h00, rreg(0), rreg(0), f3, rreg(0), 7'b0110011};
            endcase
        end else if (r < 45) begin              // branch
            case ($unsigned($random(rs)) % 6) 0: f3 = 0; 1: f3 = 1; 2: f3 = 4; 3: f3 = 5; 4: f3 = 6; default: f3 = 7; endcase
            gen_inst = {boff[12], boff[10:5], rreg(0), rreg(0), f3, boff[4:1], boff[11], 7'b1100011};
        end else if (r < 53) begin              // jal
            gen_inst = {joff[20], joff[10:1], joff[11], joff[19:12], rreg(0), 7'b1101111};
        end else if (r < 63) begin              // jalr：ret、call、其他
            case ($unsigned($random(rs)) % 4)
                0, 1: gen_inst = {12'h000, ($unsigned($random(rs)) % 2) ? 5'd1 : 5'd5, 3'b000, 5'd0, 7'b1100111};
                2:    gen_inst = {imm, rreg(0), 3'b000, 5'd1, 7'b1100111};
                default: gen_inst = {imm, rreg(0), 3'b000, rreg(0), 7'b1100111};
            endcase
        end else if (r < 75) begin              // load
            case ($unsigned($random(rs)) % 5) 0: f3 = 0; 1: f3 = 1; 2: f3 = 2; 3: f3 = 4; default: f3 = 5; endcase
            gen_inst = {imm, rbase(0), f3, rreg(0), 7'b0000011};
        end else if (r < 85) begin              // store
            f3 = $unsigned($random(rs)) % 3;
            gen_inst = {imm[11:5], rreg(0), rbase(0), f3, imm[4:0], 7'b0100011};
        end else if (r < 89) begin              // lui、auipc
            gen_inst = {t20, rreg(0), ($unsigned($random(rs)) % 2) ? 7'b0110111 : 7'b0010111};
            gen_inst[31:30] = 2'b00;
        end else if (r < 90) begin              // fence.i
            gen_inst = 32'h0000100f;
        end else if (r < 93) begin              // cbo.inval / clean / flush
            gen_inst = {10'h000, t2, rbase(1), 3'b010, 5'd0, 7'b0001111};
        end else if (r < 96) begin              // CUSTOM-0（NPU）
            gen_inst = {6'h00, t1, rreg(0), rreg(0), t3, rreg(0), 7'b0001011};
        end else if (r < 98) begin              // csrrs rd, mcycle / minstret
            gen_inst = {($unsigned($random(rs)) % 2) ? 12'hb00 : 12'hb02, 5'd0, 3'b010, rreg(0), 7'b1110011};
        end else begin
            gen_inst = $unsigned($random(rs));
        end
        // cbo range（custom-1、funct7 = 0、funct3[2] = 0、rd = 0）換成 OP
        if ((gen_inst & 32'hfe00_4fff) == 32'h0000_002b) gen_inst[6:0] = 7'b0110011;
    end
endfunction

// ---------------- 環境 ----------------
reg        pop_s, redir_s;
reg [31:0] redir_pc_s;
integer cyc = 0, errors = 0;
integer n_pred = 0, n_pred_flush = 0, n_flush = 0, n_ret = 0, n_rm = 0, n_axi = 0, n_npu = 0, n_pop = 0;
integer n_reset = 0, last_pop = 0, n_walk = 0, n_cbo = 0;
integer seed, ncyc;

task randomize_bus;
    begin
        dbus_rm_rdy      = ($unsigned($random(rs)) % 3) == 0;
        dbus_rm_complete = ($unsigned($random(rs)) % 4) == 0;
        dbus_rm_success  = 1'b1;   // 失敗時 dcache 回 IDLE 不回應，CPU 會一直等
        dbus_rm_data     = {$unsigned($random(rs)), $unsigned($random(rs)), $unsigned($random(rs)), $unsigned($random(rs)), $unsigned($random(rs)), $unsigned($random(rs)), $unsigned($random(rs)), $unsigned($random(rs))};
        dbus_wm_rdy      = ($unsigned($random(rs)) % 3) == 0;
        dbus_wm_complete = ($unsigned($random(rs)) % 4) == 0;
        dbus_wm_success  = 1'b1;
        awready = $unsigned($random(rs)) % 2; wready = $unsigned($random(rs)) % 2; arready = $unsigned($random(rs)) % 2;
        bvalid  = ($unsigned($random(rs)) % 3) == 0; rvalid = ($unsigned($random(rs)) % 3) == 0;
        bresp   = 2'b00;
        rresp   = 2'b00;
        rdata   = $unsigned($random(rs));
        NPU_done = ($unsigned($random(rs)) % 3) == 0;
        NPU_out  = $unsigned($random(rs));
        invalid_complete_i = ($unsigned($random(rs)) % 4) == 0;
    end
endtask

integer n_new = 0;
task new_inst;
    begin
        if (n_new == 0)      inst_i = 32'h60000337;
        else if (n_new == 1) inst_i = 32'h600103b7;
        else                 inst_i = gen_inst(0);
        n_new = n_new + 1;
        inst_pred_taken_i = (($unsigned($random(rs)) % 5) < 2);
    end
endtask

initial begin
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    if (!$value$plusargs("ncyc=%d", ncyc)) ncyc = 200000;
    $display("seed %0d, %0d cycles", seed, ncyc);
    rs = seed;
    inst_rdy_i = 0; inst_pc_i = 32'h0000_1000; new_inst; randomize_bus;
    repeat (4) @(posedge clk);
    #1 rst_n = 1;
    while (cyc < ncyc) begin
        @(posedge clk); #1;
        cyc = cyc + 1;
        if (pop_s) last_pop = cyc;
        // 隨機指令可能讓 CPU 一直等（例如打到沒有 slave 的位址），3000 cycles 沒吃新指令就兩邊一起 reset
        if (cyc - last_pop > 3000) begin
            rst_n = 0; pop_s = 0; redir_s = 0;
            n_reset = n_reset + 1;
            n_new = 0; inst_pc_i = 32'h0000_1000; new_inst;
            repeat (3) @(posedge clk);
            #1 rst_n = 1;
            last_pop = cyc;
        end else if (redir_s) begin
            inst_pc_i = (^redir_pc_s === 1'bx) ? ($unsigned($random(rs)) & 32'h0000_fffc) : redir_pc_s;
            new_inst;
        end else if (pop_s) begin
            inst_pc_i = inst_pc_i + 4;
            new_inst;
        end
        inst_rdy_i = ($unsigned($random(rs)) % 4) != 0;
        randomize_bus;
    end
    $display("cycles %0d: popped %0d, resets %0d, RAS predict %0d (with redirect_flush %0d), redirect_flush %0d, ret popped %0d, rm_vld %0d, axi-lite %0d, NPU_start %0d",
             cyc, n_pop, n_reset, n_pred, n_pred_flush, n_flush, n_ret, n_rm, n_axi, n_npu);
    $display("fence.i walks %0d, cbo %0d", n_walk, n_cbo);
    if (errors == 0 && n_walk > 0 && n_cbo > 0) $display("PASS");
    else if (errors == 0) $display("FAIL: no fence.i walk or no cbo");
    else $display("FAIL: %0d mismatching cycles", errors);
    $finish;
end

// 每個 cycle 在 negedge 比對；輸入在 posedge 之後 #1 才換，這時已經穩定
integer i;
always @(negedge clk) if (rst_n) begin
    pop_s      = o_req_inst_o & inst_rdy_i;
    redir_s    = o_redirect_valid_o;
    redir_pc_s = o_redirect_pc_o;
    if (o_all !== n_all || dut_old.m_RAS.sp !== dut_new.m_RAS.sp) begin
        errors = errors + 1;
        if (errors <= 5)
            $display("MISMATCH cycle %0d: redirect %b/%b pc %h/%h req %b/%b sp %0d/%0d",
                     cyc, o_redirect_valid_o, n_redirect_valid_o, o_redirect_pc_o, n_redirect_pc_o,
                     o_req_inst_o, n_req_inst_o, dut_old.m_RAS.sp, dut_new.m_RAS.sp);
    end
    if (cyc % 1000 == 0)
        for (i = 0; i < 32; i = i + 1)
            if (dut_old.m_Register.regs[i] !== dut_new.m_Register.regs[i]) begin
                errors = errors + 1;
                $display("MISMATCH cycle %0d: x%0d %h/%h", cyc, i,
                         dut_old.m_Register.regs[i], dut_new.m_Register.regs[i]);
            end
    if (dut_old.m_RAS.predict_valid_o) n_pred = n_pred + 1;
    if (dut_new.m_RAS.predict_valid_o && dut_new.redirect_flush) n_pred_flush = n_pred_flush + 1;
    if (dut_old.redirect_flush) n_flush = n_flush + 1;
    if (pop_s) n_pop = n_pop + 1;
    if (pop_s && inst_i == 32'h00008067) n_ret = n_ret + 1;
    if (o_dbus_rm_vld) n_rm = n_rm + 1;
    if (o_awvalid || o_arvalid) n_axi = n_axi + 1;
    if (o_NPU_start) n_npu = n_npu + 1;
    if (dut_old.m_dcache.cs == 4'd10) n_walk = n_walk + 1;
    if (dut_old.m_dcache.cs == 4'd0 && (dut_old.m_dcache.invalidate_i || dut_old.m_dcache.flush_i || dut_old.m_dcache.writeback_i))
        n_cbo = n_cbo + 1;
end

endmodule
