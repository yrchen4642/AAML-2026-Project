`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:42:07 PM
// Design Name: 
// Module Name: tag_block19bx256
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module tag_block19bx256(
    input clk,
    input write,
    input [7:0]index,
    input [18:0]tag_i,
    output [18:0]tag_o
);

    wire [18:0] tag_spo;

    DistributedRAM #(
        .DATA_WIDTH(19),
        .ADDR_WIDTH(8)
    ) tag_arr (
        .a(index),
        .d(tag_i),
        .clk(clk),
        .we(write),
        .spo(tag_spo)
    );

    // v3 Opt J: register tag output to align with SDPBRAM data_block32Bx256
    // (icache_plus already enforces 1-cycle sram_ready whenever index changes),
    // removing the 256:1 LUTRAM read mux from the pc_reg -> cpu_inst_o path.
    reg [18:0] tag_r;
    always @(posedge clk) begin
        tag_r <= tag_spo;
    end
    assign tag_o = tag_r;

endmodule