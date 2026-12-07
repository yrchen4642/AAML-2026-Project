`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// npu_buf：NPU 內部的 operand buffer
// 每個 AXI beat 寫入一個 32-bit word；每拍讀出一整個 128-bit row（4 個 word = 16 bytes）。
//
// 第 w 個 word 放在 bank w[1:0]、row w >> 2，
// 所以讀一個 row 會拿到 word 4r..4r+3，little-endian：rdata[7:0] 是最低的 byte。
// 每個 bank 是 simple dual-port RAM，讀取要等一拍；
// 寫在沒有 reset 的 always block 裡，Vivado 才會推論成 BRAM。
//////////////////////////////////////////////////////////////////////////////////
module npu_buf #(
    parameter ROW_W = 7                 // 共 2^ROW_W 個 row，每個 16 bytes
) (
    input                clk,
    // 寫入：word 位址 = {row, bank}
    input                we,
    input  [ROW_W+1:0]   waddr,
    input  [31:0]        wdata,
    // 讀取：給 row 位址，下一拍資料才出來
    input  [ROW_W-1:0]   raddr,
    output [127:0]       rdata
);
    genvar b;
    generate
        for (b = 0; b < 4; b = b + 1) begin : g_bank
            localparam [1:0] BANK = b;
            reg [31:0] mem [0:(1<<ROW_W)-1];
            reg [31:0] q;
            always @(posedge clk) begin
                if (we && (waddr[1:0] == BANK))
                    mem[waddr[ROW_W+1:2]] <= wdata;
                q <= mem[raddr];
            end
            assign rdata[32*b +: 32] = q;
        end
    endgenerate
endmodule
