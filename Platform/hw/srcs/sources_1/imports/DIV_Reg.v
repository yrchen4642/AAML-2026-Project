module DIV_Reg (
    input wire clk,
    input wire rst_n,
    input wire start_i,
    input wire [31:0] r_i,
    input wire [33:0] d_i,
    input wire [33:0] neg_d_i,
    input wire [65:0] r_1_i,
    input wire [65:0] r_2_i,
    input wire [31:0] pos_q_i,
    input wire [31:0] neg_q_i,
    input wire [4:0] shift_i,
    input wire r_sign_i, 
    input wire d_sign_i,
    input wire unsign_i,
    input wire rem_i,

    output wire start_o,
    output wire [31:0] r_o,
    output wire [33:0] d_o,
    output wire [33:0] neg_d_o,
    output wire [65:0] r_1_o,
    output wire [65:0] r_2_o,
    output wire [31:0] pos_q_o,
    output wire [31:0] neg_q_o,
    output wire [4:0] shift_o,
    output wire r_sign_o, 
    output wire d_sign_o,
    output wire unsign_o,
    output wire rem_o
);

    // v3 Opt J: only start_o needs async reset; removing async reset from the
    // 305 datapath FFs per stage eliminates ~6,405 async-reset loads on rst_n.
    PipelineRegister #(.WIDTH(1)) reg_start (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(1'b1), .data_i(start_i), .data_o(start_o));

    reg [31:0] r_q;
    reg [33:0] d_q;
    reg [33:0] neg_d_q;
    reg [65:0] r_1_q;
    reg [65:0] r_2_q;
    reg [31:0] pos_q_q;
    reg [31:0] neg_q_q;
    reg [ 4:0] shift_q;
    reg        r_sign_q;
    reg        d_sign_q;
    reg        unsign_q;
    reg        rem_q;

    always @(posedge clk) begin
        r_q      <= r_i;
        d_q      <= d_i;
        neg_d_q  <= neg_d_i;
        r_1_q    <= r_1_i;
        r_2_q    <= r_2_i;
        pos_q_q  <= pos_q_i;
        neg_q_q  <= neg_q_i;
        shift_q  <= shift_i;
        r_sign_q <= r_sign_i;
        d_sign_q <= d_sign_i;
        unsign_q <= unsign_i;
        rem_q    <= rem_i;
    end

    assign r_o      = r_q;
    assign d_o      = d_q;
    assign neg_d_o  = neg_d_q;
    assign r_1_o    = r_1_q;
    assign r_2_o    = r_2_q;
    assign pos_q_o  = pos_q_q;
    assign neg_q_o  = neg_q_q;
    assign shift_o  = shift_q;
    assign r_sign_o = r_sign_q;
    assign d_sign_o = d_sign_q;
    assign unsign_o = unsign_q;
    assign rem_o    = rem_q;
    

endmodule
