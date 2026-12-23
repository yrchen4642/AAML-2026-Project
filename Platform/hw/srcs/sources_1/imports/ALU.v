//-----------------------------------------------------------------
// ALU
//-----------------------------------------------------------------
module ALU(
    input  [31:0] InA,
    input  [31:0] InB,
    input         Cin,
    input  [2:0]  Oper,
    input         invA,
    input         invB,
    input         Sign,
    output [31:0] Out,
    output        Ofl,
    output        Zero
);

wire [31:0] shift_out;
wire [31:0] A, B_add, B_logic;
wire [31:0] add_res;
wire signA, signB, sign_result;
wire sign_ofl, unsign_ofl;

reg [31:0] result;
reg Ofl_result, Zero_result;

// v3 Opt J: single add/sub carry chain (A + (invB ? ~InB : InB) + invB + Cin)
// instead of computing (~InB + 1) in a separate 32-bit adder before A + B.
assign A       = invA ? (~InA + 32'd1) : InA;
assign B_add   = invB ? ~InB : InB;
assign B_logic = invB ? (~InB + 32'd1) : InB;
assign add_res = A + B_add + {31'h0, invB} + {31'h0, Cin};

ALU_barrel_shifter shifter(
    .In(A),
    .ShAmt(InB[4:0]),
    .Oper(Oper[1:0]),
    .Out(shift_out)
);

// First Bit of A, B, result
assign signA = A[31];
assign signB = B_logic[31];
assign sign_result = result[31];

// Overflow Detection
assign sign_ofl = (~signA & ~signB & sign_result) | (signA & signB & ~sign_result);
assign unsign_ofl = (signA & signB) | (signA & ~sign_result) | (signB & ~sign_result);

// Result Assign
assign Out = result;
assign Ofl = Ofl_result;
assign Zero = Zero_result;

always @(*)begin
    case(Oper)
        3'b100: result = add_res;
        3'b101: result = A & B_logic;
        3'b110: result = A | B_logic;
        3'b111: result = A ^ B_logic;
        default: result = shift_out;
    endcase

    case (Oper)
        3'b100:  Ofl_result = (Sign)?sign_ofl:unsign_ofl;
        default: Ofl_result = 1'b0;
    endcase

    Zero_result = (Out == 32'b0);
end

endmodule
