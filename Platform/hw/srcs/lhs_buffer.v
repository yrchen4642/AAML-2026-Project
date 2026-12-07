`timescale 1ns / 1ps

// 存一整條對齊後的 LHS，第 g 個 word 就是 group g。最大 K=2048 → 512 x 32 bits，一個 RAMB18。
// Simple dual-port：LHS phase 只寫、RHS phase 只讀。讀取是 synchronous，latency 1 cycle。
// memory array 不做 reset，讀取放在 clocked block，Vivado 才會 infer 成 BRAM。
module lhs_buffer (
    input               clk,

    input               wr_en_i,
    input      [ 8:0]   wr_addr_i,
    input      [31:0]   wr_data_i,

    input      [ 8:0]   rd_addr_i,
    output reg [31:0]   rd_data_o
);

    (* ram_style = "block" *) reg [31:0] mem [0:511];

    always @(posedge clk) begin
        if (wr_en_i)
            mem[wr_addr_i] <= wr_data_i;
    end

    always @(posedge clk) begin
        rd_data_o <= mem[rd_addr_i];
    end

endmodule
