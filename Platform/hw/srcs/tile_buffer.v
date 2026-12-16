`timescale 1ns / 1ps

// v2 的 A buffer 和 B buffer：一個 entry 是同一列連續的 P bytes，
// 由 P/4 個 32-bit 寬的 RAM 並排組成，slot s 放 entry 的 [32s +: 32]（little-endian，lane 4s..4s+3）。
// 寫入：AXI 每個 beat 是一個 32-bit word，只寫 wr_slot_i 那一塊。P = 4 時只有一塊，wr_slot_i 不看。
// 讀取：一次讀整個 entry，registered read，rd_addr_i 的下一個 cycle 拿到 rd_data_o。
// A buffer 寫完才開始讀。B buffer 分兩個 bank（v3），同時讀寫時一定是不同的 bank，
// 所以同一個 entry 不會同時讀寫。
module tile_buffer #(
    parameter P     = 32,                       // entry 的 bytes 數，4–128
    parameter DEPTH = 2304
) (
    input                           clk,

    input                           wr_en_i,
    input      [$clog2(DEPTH)-1:0]  wr_addr_i,
    input      [((P > 4) ? $clog2(P/4) : 1)-1:0] wr_slot_i,
    input      [31:0]               wr_data_i,

    input      [$clog2(DEPTH)-1:0]  rd_addr_i,
    output     [8*P-1:0]            rd_data_o
);

    genvar s;

    generate
        for (s = 0; s < P / 4; s = s + 1) begin : g_slot
            reg [31:0] mem [0:DEPTH-1];
            reg [31:0] rd_r;

            always @(posedge clk) begin
                if (wr_en_i && (P == 4 || wr_slot_i == s))
                    mem[wr_addr_i] <= wr_data_i;
                rd_r <= mem[rd_addr_i];
            end

            assign rd_data_o[32*s +: 32] = rd_r;
        end
    endgenerate

endmodule
