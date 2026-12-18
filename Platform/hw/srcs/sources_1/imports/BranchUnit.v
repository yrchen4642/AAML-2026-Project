module BranchUnit (
    input is_br,
    input is_j,
    
    input [2:0] cmp_op,
    input signed [31:0] reg_rd_data1,
    input signed [31:0] reg_rd_data2,

    output br_taken // inst br taken
);
// 0 beq
// 1 bne
// 2 blt
// 3 bge
// 4 bltu
// 5 bgeu

wire        eq_w       = (reg_rd_data1 == reg_rd_data2);
wire        cmp_signed = ~cmp_op[2];
wire [32:0] cmp_diff   = {cmp_signed ? reg_rd_data1[31] : 1'b0, reg_rd_data1} -
                         {cmp_signed ? reg_rd_data2[31] : 1'b0, reg_rd_data2};
wire        lt_w       = cmp_diff[32];

// v3 Opt J: collapse the 7-input case into a single 5-input expression
// (cmp_op[2:1] != 0 selects lt_w vs eq_w, cmp_op[0] inverts) to save 1 LUT
// level + routing on the cmp_diff -> br_taken -> redirect_flush path.
wire        use_lt     = cmp_op[2] | cmp_op[1];
wire        br_cond    = (use_lt ? lt_w : eq_w) ^ cmp_op[0];

assign br_taken = is_j | (is_br & br_cond);


endmodule
