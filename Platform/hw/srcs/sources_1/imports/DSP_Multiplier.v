module DSP_Multiplier (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [31:0] multiplicand,
    input  wire [31:0] multiplier,
    input  wire [ 2:0] MUL_DIV_ctrl,

    output      [31:0] MUL_out,
    output reg         MUL_done
);

    localparam MUL    = 3'b000;
    localparam MULH   = 3'b001;
    localparam MULHSU = 3'b010;
    localparam MULHU  = 3'b011;

    // One 33x33 signed multiply covers all four variants: the operand that is
    // unsigned for this opcode gets a zero top bit, the rest get their sign
    // bit. MULHSU is signed(rs1) x unsigned(rs2), so only the multiplier side
    // is zero-extended there.
    //
    // The previous version sign-extended both operands to 64 bits inside a
    // four-way case, i.e. four independent 64x64 multiplies for the synthesiser
    // to build and mux -- 10 DSP48 slices for what needs at most four.
    wire unsigned_a = (MUL_DIV_ctrl == MULHU);
    wire unsigned_b = (MUL_DIV_ctrl == MULHU) || (MUL_DIV_ctrl == MULHSU);

    wire signed [32:0] a = {unsigned_a ? 1'b0 : multiplicand[31], multiplicand};
    wire signed [32:0] b = {unsigned_b ? 1'b0 : multiplier[31],   multiplier};

    // v3 Opt J: 3-stage pipelined 33x33 signed multiply using 4 parallel
    // single-DSP48E1 partial products (no PCIN cascade, no async reset on
    // datapath flops) to cut the 9.74ns Forward -> DSP48E1 path (-0.071ns @ 90 MHz)
    // down to ~3.5ns while keeping exact 4-DSP usage and bit-exact results.
    reg signed [32:0] a_r, b_r;
    reg               s1_valid, s1_high;
    reg               s2_valid, s2_high;
    reg               high;

    wire [16:0]       a_lo = a_r[16:0];
    wire signed [15:0] a_hi = a_r[32:17];
    wire [16:0]       b_lo = b_r[16:0];
    wire signed [15:0] b_hi = b_r[32:17];

    (* use_dsp = "yes" *) reg signed [35:0] p_ll_r;
    (* use_dsp = "yes" *) reg signed [33:0] p_hl_r;
    (* use_dsp = "yes" *) reg signed [33:0] p_lh_r;
    (* use_dsp = "yes" *) reg signed [31:0] p_hh_r;
    reg signed [65:0] dsp_p;

    // Control pipeline (async reset)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_high  <= 1'b0;
            s2_valid <= 1'b0;
            s2_high  <= 1'b0;
            high     <= 1'b0;
            MUL_done <= 1'b0;
        end else begin
            s1_valid <= start;
            if (start)
                s1_high <= (MUL_DIV_ctrl != MUL);
            s2_valid <= s1_valid;
            s2_high  <= s1_high;
            MUL_done <= s2_valid;
            if (s2_valid)
                high <= s2_high;
        end
    end

    // Datapath pipeline (no async reset so Vivado absorbs AREG/BREG/PREG in DSP48E1)
    always @(posedge clk) begin
        if (start) begin
            a_r <= a;
            b_r <= b;
        end
        p_ll_r <= $signed({1'b0, a_lo}) * $signed({1'b0, b_lo});
        p_hl_r <= a_hi * $signed({1'b0, b_lo});
        p_lh_r <= $signed({1'b0, a_lo}) * b_hi;
        p_hh_r <= a_hi * b_hi;
        if (s2_valid) begin
            dsp_p <= {{30{p_ll_r[35]}}, p_ll_r}
                   + ({{32{p_hl_r[33]}}, p_hl_r} <<< 17)
                   + ({{32{p_lh_r[33]}}, p_lh_r} <<< 17)
                   + ({{34{p_hh_r[31]}}, p_hh_r} <<< 34);
        end
    end

    // Stays readable until the next start, which Backend_top.v's admission
    // check cannot let happen while this result is still in the MEM slot.
    assign MUL_out = high ? dsp_p[63:32] : dsp_p[31:0];

endmodule
