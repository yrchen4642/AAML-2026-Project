`timescale 1ns / 1ps

// 把 AXI 讀回的 raw beats（從 addr & ~3 開始）重新切成 4-lane groups：
// group g 的 lane i = v[4g+i]，lane 0 在最低 8 bits，並標出 lane_valid 與 last。
module vector_aligner (
    input               clk,
    input               rst_n,

    // 每條向量開始前拉高一個 cycle，優先權最高，任何狀態下都會重新初始化。
    input               start_i,
    input      [ 1:0]   byte_offset_i,
    input      [11:0]   k_i,

    input               in_valid_i,
    output              in_ready_o,
    input      [31:0]   in_data_i,

    output reg          out_valid_o,
    input               out_ready_i,
    output reg [31:0]   out_data_o,
    output reg [ 3:0]   out_lane_valid_o,
    output reg          out_last_o
);

    // B = ceil((offset + K) / 4)，G = ceil(K / 4)。
    // k_i 是 12 bits，offset + K + 3 最多 13 bits，B/G 最多 1025，用 11 bits。
    // 除以 4 只取 [12:2]，低兩個 bits 刻意不用。
    /* verilator lint_off UNUSEDSIGNAL */
    wire [12:0] beats_sum   = {11'd0, byte_offset_i} + {1'b0, k_i} + 13'd3;
    wire [12:0] groups_sum  = {1'b0, k_i} + 13'd3;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [10:0] beats_calc  = beats_sum[12:2];
    wire [10:0] groups_calc = groups_sum[12:2];

    // 最後一組的有效 lanes 只由 K mod 4 決定。
    reg [3:0] tail_mask_calc;
    always @(*) begin
        case (k_i[1:0])
            2'd0: tail_mask_calc = 4'b1111;
            2'd1: tail_mask_calc = 4'b0001;
            2'd2: tail_mask_calc = 4'b0011;
            2'd3: tail_mask_calc = 4'b0111;
        endcase
    end

    reg [ 1:0] offset_r;
    reg [10:0] beats_total_r;
    reg [10:0] beat_cnt_r;
    reg        flush_needed_r;   // B == G：最後一組整個落在最後一個 beat，要多送一次
    reg        flush_pending_r;
    reg [ 3:0] tail_mask_r;
    reg [31:0] prev_beat_r;

    wire out_slot_free  = !out_valid_o || out_ready_i;
    wire expecting_beat = (beat_cnt_r != beats_total_r);
    wire is_first_beat  = (beat_cnt_r == 11'd0);
    wire is_last_beat   = (beat_cnt_r == beats_total_r - 11'd1);

    // 只收剛好 B 個 beats；flush 那個 cycle 和 start_i 當下都不收。
    assign in_ready_o = !start_i && expecting_beat && !flush_pending_r && out_slot_free;

    wire in_fire     = in_valid_i && in_ready_o;
    wire emit_stream = in_fire && !is_first_beat;          // 收到 beat i，送出 group i-1
    wire emit_flush  = flush_pending_r && out_slot_free;   // 用最後一個 beat 送出最後一組
    wire stream_last = is_last_beat && !flush_needed_r;    // B == G+1 時最後一組由 stream 送出

    // window = {beat_{g+1}, beat_g}，右移 8*offset 後取低 32 bits。
    // offset 最多 3，所以 beat_{g+1} 只會用到低 24 bits，window 只需要 56 bits。
    // flush 時沒有下一個 beat，上半部的 bytes 一定落在無效 lanes。
    wire [55:0] window = emit_flush ? {24'd0, prev_beat_r} : {in_data_i[23:0], prev_beat_r};

    reg [31:0] aligned_group;
    always @(*) begin
        case (offset_r)
            2'd0: aligned_group = window[31: 0];
            2'd1: aligned_group = window[39: 8];
            2'd2: aligned_group = window[47:16];
            2'd3: aligned_group = window[55:24];
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            offset_r         <= 2'd0;
            beats_total_r    <= 11'd0;
            beat_cnt_r       <= 11'd0;
            flush_needed_r   <= 1'b0;
            flush_pending_r  <= 1'b0;
            tail_mask_r      <= 4'b0000;
            prev_beat_r      <= 32'd0;
            out_valid_o      <= 1'b0;
            out_data_o       <= 32'd0;
            out_lane_valid_o <= 4'b0000;
            out_last_o       <= 1'b0;
        end else if (start_i) begin
            offset_r        <= byte_offset_i;
            beats_total_r   <= beats_calc;
            beat_cnt_r      <= 11'd0;
            flush_needed_r  <= (beats_calc == groups_calc);
            flush_pending_r <= 1'b0;
            tail_mask_r     <= tail_mask_calc;
            out_valid_o     <= 1'b0;
            out_last_o      <= 1'b0;
        end else begin
            if (out_valid_o && out_ready_i)
                out_valid_o <= 1'b0;

            if (in_fire) begin
                prev_beat_r <= in_data_i;
                beat_cnt_r  <= beat_cnt_r + 11'd1;
                if (is_last_beat && flush_needed_r)
                    flush_pending_r <= 1'b1;
            end

            // in_ready_o 在 flush_pending_r 時為 0，所以兩種 emit 不會同時發生。
            if (emit_stream) begin
                out_valid_o      <= 1'b1;
                out_data_o       <= aligned_group;
                out_lane_valid_o <= stream_last ? tail_mask_r : 4'b1111;
                out_last_o       <= stream_last;
            end else if (emit_flush) begin
                out_valid_o      <= 1'b1;
                out_data_o       <= aligned_group;
                out_lane_valid_o <= tail_mask_r;
                out_last_o       <= 1'b1;
                flush_pending_r  <= 1'b0;
            end
        end
    end

endmodule
