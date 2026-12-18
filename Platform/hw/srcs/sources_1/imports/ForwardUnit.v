// Forwarding for the 5-stage pipeline.
//
// The register file writes on negedge (Register.v), which gives WB->ID
// write-through for free, so only the two stages that sit between a producer
// and a consumer in EX need explicit forwarding paths:
//
//   MEM -> EX : producer one instruction ahead. Its result is already in the
//               EX/MEM register (or, for a multiply, in the DSP's output
//               register) -- except for a load, whose data does not exist yet.
//               Backend_top turns that case into a one-cycle load-use stall.
//   WB  -> EX : producer two instructions ahead, result in the MEM/WB register.
//
// MEM wins over WB when both match: it holds the newer value.
module ForwardUnit (
    input wire [4:0] EX_rs1,
    input wire [4:0] EX_rs2,
    input wire [4:0] EX_rs3,

    input wire [4:0] MEM_rd,
    input wire       MEM_reg_wr_en,

    input wire [4:0] WB_rd,
    input wire       WB_reg_wr_en,

    output wire      EX_fwd1_mem,
    output wire      EX_fwd1_wb,
    output wire      EX_fwd2_mem,
    output wire      EX_fwd2_wb
);

// v3 Opt J: emit independent 1-bit MEM/WB hit flags (priority handled directly
// inside each 32-bit LUT5 mux in Exec.v) so MEM and WB compares never chain.
assign EX_fwd1_mem = MEM_reg_wr_en && (MEM_rd != 5'd0) && (MEM_rd == EX_rs1);
assign EX_fwd1_wb  = WB_reg_wr_en  && (WB_rd  != 5'd0) && (WB_rd  == EX_rs1);
assign EX_fwd2_mem = MEM_reg_wr_en && (MEM_rd != 5'd0) && (MEM_rd == EX_rs2);
assign EX_fwd2_wb  = WB_reg_wr_en  && (WB_rd  != 5'd0) && (WB_rd  == EX_rs2);

endmodule
