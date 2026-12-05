`timescale 1ns / 1ps

// v1 GEMV 的結果 buffer：64 entries × 128 bits，entry g 放 C[4g+0..4g+3]（lane l 在 [32l +: 32]）。
// 寫入：gemv_mac_unit 每算完一組就一次寫 4 個結果（K = 1 時每個 cycle 都會寫）。
// 讀取：axi_write_engine 依序要 C[m]，asynchronous read，同一個 cycle 就拿到資料，
//       所以 W channel 的 WDATA 可以跟著 index 直接變，不需要預讀。
// M 最多 252 → 63 組。容量很小，用 distributed RAM（LUTRAM）。
module c_buffer (
    input               clk,

    input               wr_en_i,
    input      [ 5:0]   wr_group_i,
    input      [31:0]   wr_data0_i,
    input      [31:0]   wr_data1_i,
    input      [31:0]   wr_data2_i,
    input      [31:0]   wr_data3_i,

    input      [ 7:0]   rd_index_i,     // m
    output     [31:0]   rd_data_o       // C[m]
);

    (* ram_style = "distributed" *) reg [127:0] mem [0:63];

    always @(posedge clk) begin
        if (wr_en_i)
            mem[wr_group_i] <= {wr_data3_i, wr_data2_i, wr_data1_i, wr_data0_i};
    end

    wire [127:0] entry = mem[rd_index_i[7:2]];
    assign rd_data_o = entry[32 * rd_index_i[1:0] +: 32];

endmodule
