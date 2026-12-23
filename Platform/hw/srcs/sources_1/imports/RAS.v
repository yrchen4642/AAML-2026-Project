`include "riscv_defs.v"
// Return Address Stack -- predicts jalr-return targets at ID so front-end
// fetch can redirect a cycle earlier than waiting for EX to resolve the real
// target, instead of unconditionally flushing on every jal/jalr like today.
//
// Call/return classification follows the RISC-V hint table (unprivileged
// ISA manual): push on any jal/jalr whose rd is a link register (x1/x5) --
// covers direct calls (jal) and indirect/far calls (jalr rd=link, e.g. the
// `call` pseudo-op's rd=x1,rs1=x1 far-call jalr); predict-pop on jalr whose
// rs1 is a link register AND rd is NOT a link register -- covers `ret`
// (jalr x0,x1,0). is_call and is_return are mutually exclusive by
// construction (is_call requires rd_is_link, is_return requires
// ~rd_is_link), so the "rd=link AND rs1=link" far-call case falls cleanly
// into is_call only, never mistaken for a return.
//
// en/clear are the SAME EX_en/EX_clear Exec.v's own PipelineRegisters use --
// reusing them (rather than re-deriving a departure condition) guarantees
// the stack only mutates on the exact cycle ID's content is genuinely
// captured into EX: never repeated across a stall cycle (en=0 holds), and
// never fired for a wrong-path instruction about to be squashed
// (redirect_flush forces clear=1, which also blocks mem-busy-blocked
// admission via the same EX_clear expression -- see PipelineCtrl.v).
//
// predict_valid_o 用 hold（clear 去掉 redirect_flush），所以可能和 redirect_flush
// 同時是 1。這時 Backend_top 的 redirect_valid_o、ID_clear 本來就是 1，EX 也會把
// ras_predicted 清掉，結果和以前一樣；好處是 redirect_flush 不用繞進 RAS 才到
// icache（timing）。
module RAS #(
    parameter DEPTH = 8
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire        clear,
    input  wire        hold,      // clear 去掉 redirect_flush，只給 predict_valid_o 用

    input  wire        id_valid,
    input  wire [31:0] id_inst,
    input  wire [4:0]  id_rd,
    input  wire [4:0]  id_rs1,
    input  wire [31:0] id_pc_p4,

    output wire        predict_valid_o,
    output wire [31:0] predict_pc_o
);

localparam PTR_W = $clog2(DEPTH + 1);

reg [31:0] stack [0:DEPTH-1];
reg [PTR_W-1:0] sp; // number of entries currently on the stack

wire is_jal      = (id_inst & `INST_JAL_MASK)  == `INST_JAL;
wire is_jalr     = (id_inst & `INST_JALR_MASK) == `INST_JALR;
wire rd_is_link  = (id_rd  == 5'd1) | (id_rd  == 5'd5);
wire rs1_is_link = (id_rs1 == 5'd1) | (id_rs1 == 5'd5);

wire is_call   = id_valid & (is_jal | is_jalr) & rd_is_link;
wire is_return = id_valid & is_jalr & rs1_is_link & ~rd_is_link;

wire fire = en & ~clear;
// v3 Opt J: stack[sp] is an unused free slot above top-of-stack (stack[sp-1]);
// writing it without gating on ~redirect_flush is cycle-for-cycle identical
// because sp still gates on fire (en & ~clear), and removes redirect_flush
// from all 256 stack_reg CE pins (-0.343ns @ 90 MHz, 229 endpoints).
wire stack_wr = en & ~hold & is_call & (sp != DEPTH[PTR_W-1:0]);

assign predict_valid_o = en & ~hold & is_return & (sp != {PTR_W{1'b0}});
assign predict_pc_o    = stack[sp - 1'b1];

always @(posedge clk) begin
    if (stack_wr) begin
        stack[sp] <= id_pc_p4;
    end
end

always @(posedge clk or negedge rst_n) begin
    if (~rst_n) begin
        sp <= {PTR_W{1'b0}};
    end else if (fire) begin
        if (is_call) begin
            // Silently saturate on overflow (deeper call nesting than
            // DEPTH): the newest call's return address is simply not
            // tracked, so its eventual return falls back to the normal
            // EX-verified flush -- a missed prediction opportunity, not a
            // correctness risk.
            if (sp != DEPTH[PTR_W-1:0]) begin
                sp <= sp + 1'b1;
            end
        end else if (is_return & (sp != {PTR_W{1'b0}})) begin
            sp <= sp - 1'b1;
        end
    end
end

endmodule
