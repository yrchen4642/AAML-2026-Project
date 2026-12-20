`timescale 1ns / 1ps

// v3 Opt K：跳過 0 的 FC（NPU_README.md 第 27 節）。gemm_engine 用它做三件事：
//
// 1. 記錄（SP_CAP 之後的 RUN_Q8）：requant_unit 每個 cycle 出一個 int8，x = 輸出 + 128，不是 0 的才記。
//      values ：x 依序寫進 ln_engine 的 X buffer（64 KB，一個 byte 一個，FC 的時候沒人用）
//      map    ：一個 bit 一個輸出，{token, k[10:5]} 放 32 個 k
//      seg    ：{token, tile} 的第一個 value 在 X buffer 的位置（tile = 256 個 k，輸出是一個 tile 一個 tile 算的）
//      live   ：這個 k 有沒有任何一個 token 不是 0
// 2. 讀權重（RUN_SP 的 LOAD_A）：從 k = 0 掃到 K-1，live 的 k 才讀它那一列（A + k·128，一個 32 beats 的 burst，
//    最多 8 筆 outstanding），依序放進 A buffer 的 entry 0、1、2…，rank[k] 記 k 放在第幾個 entry。
// 3. 算（RUN_SP 的 token）：每個 cycle 找下一個不是 0 的 k，送出 rank[k] 和 x，dot_array 的 128 個 DSP
//    同時算 128 個輸出。一個 token 的 x 都送完時送一個 boundary：dot_array 把 128 個和存進 snapshot，重新從 0 累加。
//
// list（上面四個 memory 的內容）在 RUN_SP 之後還在，下一個 RUN_SP 可以再用。inval_i 或下一次記錄會丟掉它。
//
// 送出的時間：ent_o 給 A buffer 的 address register；val_o、first_o、snap_o 和那個 entry 從 A buffer 讀出來的
// 同一個 cycle 有效，bank_o 早一個 cycle（gemm_engine 再存一級）。
module sparse_unit (
    input               clk,
    input               rst_n,

    // list 的狀態，NPU.v 檢查 RUN_SP 的參數用
    output              list_ok_o,
    output     [ 3:0]   list_tiles_o,       // 已經記了幾個 tile（0–8）
    output     [ 7:0]   list_n_o,           // token 數（1–128）
    input               inval_i,

    // 記錄
    input               cap_start_i,        // 接收到 SP_CAP 之後的 RUN
    input               cap_args_ok_i,      // 是 RUN_Q8、tile 0–7、M = 256、N ≤ 128
    input      [ 2:0]   cap_tile_i,
    input      [ 7:0]   cap_n_i,
    input               cap_end_i,          // 那次 RUN 結束
    input               cap_err_i,          // 結束時有 AXI error
    input               cap_v_i,
    input      [ 7:0]   cap_m_i,
    input      [ 6:0]   cap_tok_i,
    input      [ 7:0]   cap_q_i,

    // ln_engine 的 X buffer（讀：address 的下一個 cycle 拿到 4 個 lanes）
    output reg          x_we_o,
    output reg [15:0]   x_waddr_o,
    output reg [ 7:0]   x_wdata_o,
    output reg [15:0]   x_raddr_o,
    input      [31:0]   x_rdata_i,

    // 讀權重
    input               load_start_i,       // pulse
    input      [24:0]   a_row_i,            // A 的 address / 128
    output              load_act_o,
    output              load_done_o,        // pulse；load_err_o 同時有效
    output              load_err_o,
    output              beat_o,             // 這個 cycle 的 RDATA 要寫進 A buffer
    output reg [31:0]   M_AXI_ARADDR,
    output reg          M_AXI_ARVALID,
    input               M_AXI_ARREADY,
    input      [ 1:0]   M_AXI_RRESP,
    input               M_AXI_RLAST,
    input               M_AXI_RVALID,       // load_act_o = 1 時 RREADY 固定是 1

    // 算
    input               tok_en_i,           // RUN_SP 的 token 期間
    input               drain_done_i,       // snapshot 的 128 個和都讀走了
    output     [ 9:0]   ent_o,
    output reg          bank_o,
    output reg [ 7:0]   val_o,
    output reg          first_o,
    output reg          snap_o
);

    localparam MAX_OUT = 4'd8;

    // ---------------- list 的狀態 ----------------
    reg        ok_r;
    reg [ 3:0] tiles_r;
    reg [ 7:0] n_r;
    reg        cap_on_r;
    reg [ 2:0] cap_tile_r;
    reg [16:0] ptr_r;               // 下一個 value 的位置，65536 = 滿了
    reg        ovf_r;

    wire cap_seq_ok = (cap_tile_i == 3'd0) ||
                      (ok_r && (tiles_r == {1'b0, cap_tile_i}) && (n_r == cap_n_i));
    wire cap_go     = cap_start_i && cap_args_ok_i && cap_seq_ok;

    assign list_ok_o    = ok_r;
    assign list_tiles_o = tiles_r;
    assign list_n_o     = n_r;

    // 第一級：x = q + 128，就是把 bit 7 反過來
    reg        c1_v_r;
    reg [ 7:0] c1_m_r;
    reg [ 6:0] c1_tok_r;
    reg [ 7:0] c1_x_r;
    wire       c1_nz = (c1_x_r != 8'd0);

    always @(posedge clk) begin
        c1_m_r   <= cap_m_i;
        c1_tok_r <= cap_tok_i;
        c1_x_r   <= {~cap_q_i[7], cap_q_i[6:0]};
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ok_r       <= 1'b0;
            tiles_r    <= 4'd0;
            n_r        <= 8'd0;
            cap_on_r   <= 1'b0;
            cap_tile_r <= 3'd0;
            ptr_r      <= 17'd0;
            ovf_r      <= 1'b0;
            c1_v_r     <= 1'b0;
            x_we_o     <= 1'b0;
        end else begin
            c1_v_r <= cap_v_i && cap_on_r;
            x_we_o <= c1_v_r && c1_nz && !ptr_r[16];

            if (c1_v_r && c1_nz) begin
                if (ptr_r[16])
                    ovf_r <= 1'b1;
                else
                    ptr_r <= ptr_r + 17'd1;
            end

            if (inval_i || (cap_start_i && !cap_go)) begin
                ok_r     <= 1'b0;
                cap_on_r <= 1'b0;
            end else if (cap_go) begin
                cap_on_r   <= 1'b1;
                cap_tile_r <= cap_tile_i;
                if (cap_tile_i == 3'd0) begin
                    ok_r    <= 1'b1;
                    tiles_r <= 4'd0;
                    n_r     <= cap_n_i;
                    ptr_r   <= 17'd0;
                    ovf_r   <= 1'b0;
                end
            end else if (cap_end_i && cap_on_r) begin
                cap_on_r <= 1'b0;
                if (cap_err_i || ovf_r)
                    ok_r <= 1'b0;
                else
                    tiles_r <= tiles_r + 4'd1;
            end
        end
    end

    always @(posedge clk) begin
        x_waddr_o <= ptr_r[15:0];
        x_wdata_o <= c1_x_r;
    end

    // ---------------- map、seg、live 的寫入 ----------------
    // cap_end_i 在最後一列寫回之後才來，這裡的 pipeline 早就空了
    (* ram_style = "block" *)       reg [31:0] map_mem  [0:8191];
    (* ram_style = "block" *)       reg [15:0] seg_mem  [0:1023];
    (* ram_style = "distributed" *) reg        live_mem [0:2047];

    reg [30:0] map_sh_r;

    always @(posedge clk) begin
        if (c1_v_r) begin
            map_sh_r <= {c1_nz, map_sh_r[30:1]};
            if (c1_m_r[4:0] == 5'd31)
                map_mem[{c1_tok_r, cap_tile_r, c1_m_r[7:5]}] <= {c1_nz, map_sh_r};
            if (c1_m_r == 8'd0)
                seg_mem[{c1_tok_r, cap_tile_r}] <= ptr_r[15:0];
            // token 0 直接蓋掉上一個 list 的值，不用先清
            if (c1_nz || (c1_tok_r == 7'd0))
                live_mem[{cap_tile_r, c1_m_r}] <= c1_nz;
        end
    end

    // ---------------- 讀權重 ----------------
    localparam LD_IDLE  = 2'd0;
    localparam LD_SWEEP = 2'd1;
    localparam LD_WAIT  = 2'd2;

    reg [ 1:0] ld_state_r;
    reg [11:0] k_r;                 // 下一個要看的 k
    reg [24:0] row_addr_r;          // A / 128 + k
    reg [10:0] rank_r;              // 已經讀的列數（最多 2048，放進 rank_mem 的最多 2047）
    reg [ 3:0] out_r;               // 還沒收完的 bursts
    reg [ 4:0] beat_r;
    reg        ld_err_r;

    (* ram_style = "block" *) reg [10:0] rank_mem [0:2047];

    wire       in_sweep  = (ld_state_r == LD_SWEEP);
    wire       k_end     = (k_r == {tiles_r, 8'd0});
    wire       k_live    = live_mem[k_r[10:0]];
    wire       ar_free   = !M_AXI_ARVALID || M_AXI_ARREADY;
    wire       sweep_go  = in_sweep && !k_end && !ld_err_r &&
                           (!k_live || (ar_free && (out_r != MAX_OUT)));
    wire       ar_launch = sweep_go && k_live;
    wire       r_fire    = load_act_o && M_AXI_RVALID;
    wire       r_ok      = (M_AXI_RRESP == 2'b00) && (M_AXI_RLAST == (beat_r == 5'd31));
    wire       r_last    = r_fire && M_AXI_RLAST;

    assign load_act_o  = (ld_state_r != LD_IDLE);
    assign load_done_o = (ld_state_r == LD_WAIT) && !M_AXI_ARVALID && (out_r == 4'd0);
    assign load_err_o  = ld_err_r;
    assign beat_o      = r_fire && r_ok && !ld_err_r;

    always @(posedge clk) begin
        if (sweep_go)
            rank_mem[k_r[10:0]] <= rank_r;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ld_state_r    <= LD_IDLE;
            k_r           <= 12'd0;
            row_addr_r    <= 25'd0;
            rank_r        <= 11'd0;
            out_r         <= 4'd0;
            beat_r        <= 5'd0;
            ld_err_r      <= 1'b0;
            M_AXI_ARADDR  <= 32'd0;
            M_AXI_ARVALID <= 1'b0;
        end else begin
            if (ar_launch) begin
                M_AXI_ARVALID <= 1'b1;
                M_AXI_ARADDR  <= {row_addr_r, 7'd0};
            end else if (M_AXI_ARREADY) begin
                M_AXI_ARVALID <= 1'b0;
            end

            out_r <= out_r + {3'd0, ar_launch} - {3'd0, r_last};

            if (r_fire) begin
                beat_r <= M_AXI_RLAST ? 5'd0 : beat_r + 5'd1;
                if (!r_ok)
                    ld_err_r <= 1'b1;
            end

            case (ld_state_r)
                LD_IDLE: begin
                    if (load_start_i) begin
                        ld_state_r <= LD_SWEEP;
                        k_r        <= 12'd0;
                        row_addr_r <= a_row_i;
                        rank_r     <= 11'd0;
                        beat_r     <= 5'd0;
                        ld_err_r   <= 1'b0;
                    end
                end

                LD_SWEEP: begin
                    if (sweep_go) begin
                        k_r        <= k_r + 12'd1;
                        row_addr_r <= row_addr_r + 25'd1;
                        if (k_live)
                            rank_r <= rank_r + 11'd1;
                    end
                    if (k_end || ld_err_r)
                        ld_state_r <= LD_WAIT;
                end

                default: begin                      // LD_WAIT
                    if (load_done_o)
                        ld_state_r <= LD_IDLE;
                end
            endcase
        end
    end

    // ---------------- 讀 map、seg，空的 word 跳過 ----------------
    // FIFO 的一格：{w, 這個 token 的最後一個 word, 新的 tile, 這個 tile 的第一個 value, map word}
    reg        started_r;
    reg        f_act_r;
    reg [ 6:0] f_tok_r;
    reg [ 5:0] f_w_r;
    reg        d_v_r;               // map_rd_r、seg_rd_r 這個 cycle 有效
    reg        d_last_r;
    reg [ 5:0] d_w_r;
    reg [31:0] map_rd_r;
    reg [15:0] seg_rd_r;
    reg        pend_r;              // 換 tile 之後還沒 push 過，下一個 push 的要帶 seg（同一個 tile 的 seg_rd_r 不變）

    (* ram_style = "distributed" *) reg [55:0] fifo_mem [0:7];
    reg [ 2:0] fifo_wr_r;
    reg [ 2:0] fifo_rd_r;
    reg [ 3:0] fifo_cnt_r;

    wire [ 5:0] w_last   = {tiles_r[2:0] - 3'd1, 3'd7};
    wire [ 6:0] tok_last = n_r[6:0] - 7'd1;
    wire        fetch    = f_act_r && (fifo_cnt_r <= 4'd5);     // 加上正在讀的那一筆也放得下
    wire        d_first  = (d_w_r[2:0] == 3'd0);
    wire        e_first  = d_first || pend_r;
    wire        push     = d_v_r && ((map_rd_r != 32'd0) || d_last_r);
    wire        pop;

    always @(posedge clk) begin
        if (fetch) begin
            map_rd_r <= map_mem[{f_tok_r, f_w_r}];
            seg_rd_r <= seg_mem[{f_tok_r, f_w_r[5:3]}];
        end
        d_w_r    <= f_w_r;
        d_last_r <= (f_w_r == w_last);
        if (push)
            fifo_mem[fifo_wr_r] <= {d_w_r, d_last_r, e_first, seg_rd_r, map_rd_r};
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            started_r  <= 1'b0;
            f_act_r    <= 1'b0;
            f_tok_r    <= 7'd0;
            f_w_r      <= 6'd0;
            d_v_r      <= 1'b0;
            pend_r     <= 1'b0;
            fifo_wr_r  <= 3'd0;
            fifo_rd_r  <= 3'd0;
            fifo_cnt_r <= 4'd0;
        end else if (!tok_en_i) begin
            started_r  <= 1'b0;
            f_act_r    <= 1'b0;
            f_tok_r    <= 7'd0;
            f_w_r      <= 6'd0;
            d_v_r      <= 1'b0;
            pend_r     <= 1'b0;
            fifo_wr_r  <= 3'd0;
            fifo_rd_r  <= 3'd0;
            fifo_cnt_r <= 4'd0;
        end else begin
            started_r <= 1'b1;
            if (!started_r)
                f_act_r <= 1'b1;

            d_v_r <= fetch;
            if (fetch) begin
                if (f_w_r == w_last) begin
                    f_w_r   <= 6'd0;
                    f_tok_r <= f_tok_r + 7'd1;
                    if (f_tok_r == tok_last)
                        f_act_r <= 1'b0;
                end else begin
                    f_w_r <= f_w_r + 6'd1;
                end
            end

            if (d_v_r)
                pend_r <= e_first && !push;
            if (push)
                fifo_wr_r <= fifo_wr_r + 3'd1;
            if (pop)
                fifo_rd_r <= fifo_rd_r + 3'd1;
            fifo_cnt_r <= fifo_cnt_r + {3'd0, push} - {3'd0, pop};
        end
    end

    wire [55:0] fifo_q = fifo_mem[fifo_rd_r];

    // ---------------- 每個 cycle 送一個不是 0 的 k ----------------
    reg         cur_v_r;
    reg [31:0]  cur_word_r;         // 還沒送的 k
    reg [ 5:0]  cur_w_r;
    reg         cur_last_r;
    reg [15:0]  vptr_r;             // 下一個 value 的位置
    reg         bnd_r;              // 要送 boundary
    reg         bnd_init_r;         // 第一個 boundary 只是把累加清成 0，沒有東西要存
    reg         snap_busy_r;        // snapshot 還沒讀完，不能再存

    wire [31:0] cur_nxt  = cur_word_r & (cur_word_r - 32'd1);   // 拿掉最低的 1
    wire [31:0] cur_low  = cur_word_r & ~cur_nxt;               // 只留最低的 1
    wire        iss      = cur_v_r && (cur_word_r != 32'd0);
    wire        cur_done = cur_v_r && (cur_nxt == 32'd0);       // 送完（或本來就是空的）
    wire        bnd_fire = bnd_r && (bnd_init_r || !snap_busy_r);

    assign pop = (fifo_cnt_r != 4'd0) && ((cur_done && !cur_last_r) || (!cur_v_r && (!bnd_r || bnd_fire)));

    // one-hot → binary
    wire [4:0] cur_idx;
    assign cur_idx[0] = |(cur_low & 32'hAAAA_AAAA);
    assign cur_idx[1] = |(cur_low & 32'hCCCC_CCCC);
    assign cur_idx[2] = |(cur_low & 32'hF0F0_F0F0);
    assign cur_idx[3] = |(cur_low & 32'hFF00_FF00);
    assign cur_idx[4] = |(cur_low & 32'hFFFF_0000);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cur_v_r     <= 1'b0;
            bnd_r       <= 1'b0;
            bnd_init_r  <= 1'b0;
            snap_busy_r <= 1'b0;
        end else if (!tok_en_i) begin
            cur_v_r     <= 1'b0;
            bnd_r       <= 1'b0;
            bnd_init_r  <= 1'b0;
            snap_busy_r <= 1'b0;
        end else begin
            if (!started_r) begin
                bnd_r      <= 1'b1;
                bnd_init_r <= 1'b1;
            end else if (cur_done && cur_last_r) begin
                bnd_r <= 1'b1;
            end else if (bnd_fire) begin
                bnd_r      <= 1'b0;
                bnd_init_r <= 1'b0;
            end

            if (pop)
                cur_v_r <= 1'b1;
            else if (cur_done)
                cur_v_r <= 1'b0;

            if (bnd_fire && !bnd_init_r)
                snap_busy_r <= 1'b1;
            else if (drain_done_i)
                snap_busy_r <= 1'b0;
        end
    end

    always @(posedge clk) begin
        if (pop) begin
            cur_word_r <= fifo_q[31:0];
            cur_last_r <= fifo_q[49];
            cur_w_r    <= fifo_q[55:50];
        end else begin
            cur_word_r <= cur_nxt;
        end

        if (pop && fifo_q[48])
            vptr_r <= fifo_q[47:32];
        else if (iss)
            vptr_r <= vptr_r + 16'd1;
    end

    // ---------------- pipeline ----------------
    // P0：k 和 value 的 address；P1：rank 和 x 讀出來；P2：ent_o；P3：A buffer 的 address；P4：A buffer 的資料
    reg         p0_v_r,  p1_v_r;
    reg         p0_f_r,  p1_f_r,  p2_f_r,  p3_f_r;
    reg         p0_s_r,  p1_s_r,  p2_s_r,  p3_s_r;
    reg [10:0]  p0_k_r;
    reg [ 1:0]  p1_lane_r;
    reg [10:0]  p1_rank_r;
    reg [10:0]  p2_rank_r;
    reg [ 7:0]  p2_val_r, p3_val_r;

    assign ent_o = p2_rank_r[9:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p0_v_r <= 1'b0;
            p1_v_r <= 1'b0;
            {p0_f_r, p1_f_r, p2_f_r, p3_f_r, first_o} <= 5'd0;
            {p0_s_r, p1_s_r, p2_s_r, p3_s_r, snap_o}  <= 5'd0;
        end else if (!tok_en_i) begin
            p0_v_r <= 1'b0;
            p1_v_r <= 1'b0;
            {p0_f_r, p1_f_r, p2_f_r, p3_f_r, first_o} <= 5'd0;
            {p0_s_r, p1_s_r, p2_s_r, p3_s_r, snap_o}  <= 5'd0;
        end else begin
            p0_v_r  <= iss;
            p0_f_r  <= bnd_fire;
            p0_s_r  <= bnd_fire && !bnd_init_r;
            p1_v_r  <= p0_v_r;
            {p1_f_r, p2_f_r, p3_f_r, first_o} <= {p0_f_r, p1_f_r, p2_f_r, p3_f_r};
            {p1_s_r, p2_s_r, p3_s_r, snap_o}  <= {p0_s_r, p1_s_r, p2_s_r, p3_s_r};
        end
    end

    always @(posedge clk) begin
        p0_k_r    <= {cur_w_r, cur_idx};
        x_raddr_o <= vptr_r;
        p1_rank_r <= rank_mem[p0_k_r];
        p1_lane_r <= x_raddr_o[1:0];
        p2_rank_r <= p1_rank_r;
        // 沒有東西要送的 cycle x = 0，累加不變，所以 A buffer 讀到什麼都沒關係
        p2_val_r  <= p1_v_r ? x_rdata_i[8*p1_lane_r +: 8] : 8'd0;
        bank_o    <= p2_rank_r[10];
        p3_val_r  <= p2_val_r;
        val_o     <= p3_val_r;
    end

endmodule
