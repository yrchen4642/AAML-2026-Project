module Register #(parameter sp_init = 65536) (
    input clk,
    input rst_n,

    input [4:0] rs1,
    input [4:0] rs2,
    
    input wr_en,
    input [4:0] rd,
    input [31:0] data_i,
    
    output [31:0] rd_data1_o,
    output [31:0] rd_data2_o
);
    reg [31:0] regs [0:31];
    
    // v3 Opt J: posedge write with WB->ID bypass replaces negedge write,
    // doubling both setup and reset-recovery timing budgets while staying
    // cycle-for-cycle identical at every posedge clk.
    assign rd_data1_o = (wr_en && (rd != 5'd0) && (rd == rs1)) ? data_i : regs[rs1];
    assign rd_data2_o = (wr_en && (rd != 5'd0) && (rd == rs2)) ? data_i : regs[rs2];

    always @(posedge clk or negedge rst_n) begin
        if(~rst_n) begin
            regs[0] <= 0; regs[1] <= 0; regs[2] <= sp_init; regs[3] <= 0;
            regs[4] <= 0; regs[5] <= 0; regs[6] <= 0; regs[7] <= 0;
            regs[8] <= 0; regs[9] <= 0; regs[10] <= 0; regs[11] <= 0;
            regs[12] <= 0; regs[13] <= 0; regs[14] <= 0; regs[15] <= 0;
            regs[16] <= 0; regs[17] <= 0; regs[18] <= 0; regs[19] <= 0;
            regs[20] <= 0; regs[21] <= 0; regs[22] <= 0; regs[23] <= 0;
            regs[24] <= 0; regs[25] <= 0; regs[26] <= 0; regs[27] <= 0;
            regs[28] <= 0; regs[29] <= 0; regs[30] <= 0; regs[31] <= 0;
        end
        else if(wr_en && (rd != 5'd0))
            regs[rd] <= data_i;
    end

endmodule
