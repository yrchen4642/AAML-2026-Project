`timescale 1ns / 1ps

// v2 GEMM：一筆 command = 一次 RUN，對 n = 0..N-1、m = 0..M-1：
//   C[n·ldc + m] = Σ_{k<K} (A[m][k] + a_off)(B[n][k] + b_off)
// A、B 都是 row-major，每列 K4 = roundup(K, 4) bytes；C 是 INT32，第 n 個 token 寫到 C + n·ldc·4。
// 格式照 software 的 NPU_README.md。
//
// 共用一個 AXI master。bias（int8 模式）、LOAD_A 先做完，之後讀、算、寫三件事同時進行（v3 Opt A）：
//   LOAD_A ：axi_read_engine 一次讀 M·K4 bytes → A buffer
//   讀     ：token t 的 B（B + t·K4 的 K4 bytes）→ B buffer 的 bank t%2，token t-2 算完才能讀
//   算     ：token t 用 B bank t%2，A entry 0..M·E-1 依序送進 dot_array（E = ceil(K/P)），
//            每列的結果寫進 C buffer 的 bank t%2；要等 token t 的 B 讀完、token t-2 寫回完
//   寫     ：token t 算完，axi_write_engine 把 C bank t%2 的 M words 寫到 C + t·ldc·4，一次一個 token
//   AR/R 和 AW/W/B 是分開的 channel，所以讀 token t+1 的 B、寫 token t-1 的 C 可以和算 token t 重疊。
//   最後一個 token 的 BRESP 收到才回 response。
//
// Opt 3 的 int8 模式（cmd_q8_i = 1，NPU 的 RUN_Q8）：
//   LOAD_A 之前先讀 M 個 int32 bias 進 bias buffer（有 bias 時；phase 算 LOAD_A）。
//   算的時候 dot_array 的結果加上 bias[m] 送進 requant_unit，6 個 cycle 後的 int8 寫進 C buffer
//   的第 (C + n·ldc) mod 4 + m 個 byte，M 個都寫完才算這個 token 算完。
//   寫回 ceil(((C + n·ldc) mod 4 + M) / 4) 個 words，第一個和最後一個 beat 用 WSTRB 遮掉這列以外的 bytes。
//   ldc 的單位是 byte，C 可以是任何 byte address。
//   v3 Opt F：cmd_bias_vec_i = 1 時 bias 照 vector 索引：讀 N 個 int32（N ≤ 512），token n 的每個結果都加 bias[n]。
//   給 A = activation、B = 權重的 FC 用（輸出是轉置的排列），bias buffer 從 256 加深到 512 個 words。
//
// AXI 出錯（R 或 B 不是 OKAY）之後不再開始新的讀、算、寫，等還在進行的都結束才回 response，
// rsp_err_o 是第一個錯誤（同一個 cycle 都出錯時算 read）。
//
// phase_o 告訴 NPU.v 現在在哪個 phase，給 4 個 cycle counter 用，每個 cycle 剛好一個：
//   bias、LOAD_A → LOAD_A。之後看「算」這邊：在算 → COMPUTE；在等下一個 token 的 B → LOAD_B；
//   B 讀完了在等 C bank 寫回空出來、或全部算完在等最後的寫回 → WRITE_C。
//   一個 token 算完的同一個 cycle 決定下一個，可以接著算；沒接上時決定的那個 cycle 算 LOAD_B。
//
// Buffer 排法：一個 entry 是同一列的 P 個連續 bytes，每列從新的 entry 開始，
// 第 m 列的 word j 寫到 entry m·E + j/(P/4) 的 slot j%(P/4)，用 counter 算，不用除法。
//
// v3 Opt C：a_off = 0、b_off ≠ -128、K > P 時（FC 的權重 zero point 是 0）一次送兩列（pack）：
//   第 m、m+1 列的 entry e 從 A buffer 的兩個 port 一起讀（m·E + e 和 (m+1)·E + e），
//   dot_array 一個 DSP 算兩列，同一個 cycle 出兩個結果；第二個結果晚一個 cycle 再交給後面，
//   後面（bias、requant_unit、C buffer）還是一個 cycle 一個結果、照 m 的順序。
//   K > P 表示每列至少 2 個 entries，兩組結果至少差 2 個 cycle，晚一個 cycle 不會撞到下一組。
//   M 是奇數時最後一列單獨送。其他情況（BMM 等）和原本一樣一次一列。
//
// v3 Opt D：A buffer 的上限從 M·K4 ≤ 65536 改成 M·ceil(K/128) ≤ 1024（最多 128 KB）。
//   P = 128 時 A buffer 剛好 1024 個 entries，RAMB36 的深度本來就是 1K，BRAM 數量不變。
//   K = 2048 的 FC 一個 tile 可以有 64 列（原本 32），每個 token 的 B 只讀一半的次數。
//
// v3 Opt G：A buffer 分兩個 bank（各 128 KB），算的時候用 bank_r。cmd_pf_en_i = 1 時，這次 RUN 讀 B、算、寫的同時，
//   把下一個 tile 的 A（cmd_pf_addr_i 開始、cmd_pf_m_i 列，K 和這次一樣）讀進另一個 bank：
//   每次讀 512 bytes，axi_read_engine 空著、而且現在不用讀 B 時才讀（B 優先）。token 都寫回完、prefetch 也讀完才回 response。
//   讀完之後記下 (address, M, K)。下一筆 command 的 A 和它一樣時不讀 A，直接換 bank（hit）；不一樣就照原本讀進 bank_r。
//   不管 hit 與否，下一筆 command 收到時記錄就清掉。software 要保證 prefetch 的 A 在用到之前沒被改過。
//   prefetch 還在讀、token 都已經寫回的 cycle 算 LOAD_A。
//
// v3 Opt K（cmd_sp_i = 1，NPU 的 RUN_SP；NPU_README.md 第 27 節）：B 不從 DDR 讀，用 sparse_unit 之前記下來的
//   非 0 的值。A 是轉置的權重（一列一個 k，128 bytes），LOAD_A 只讀用得到的 k，兩個 A bank 連在一起放（最多 2048 列）。
//   token 期間 sparse_unit 每個 cycle 送一個 k 給 dot_array，一個 token 的 M 個和進 snapshot 之後，
//   從「算」的這一段開始和 RUN_Q8 一樣：一個 cycle 一個結果進 requant_unit、C buffer、寫回。
//   cmd_cap_i = 1 時這次 RUN_Q8 的輸出另外給 sparse_unit 記錄，RUN 本身的時間和結果都不變。
//
// 前提：參數已經由 NPU.v 檢查過（M 1–256、K 1–2048、M·ceil(K/128) ≤ 1024、N 1–4096、
// M ≤ ldc ≤ 4096、offset 在 [-128, 128]、A、B word aligned，int32 模式 C 也 word aligned；
// int8 模式 bias word aligned、shift 在 [-31, 0]、act_min ≤ act_max）。
// 另外 software 保證 B 和 C 的範圍不重疊（寫回 token t 的 C 時可能還在讀後面 token 的 B）。
module gemm_engine #(
    parameter P = 32                            // dot_array 的 lanes，4–128
) (
    input                       clk,
    input                       rst_n,

    // internal command interface
    input                       cmd_valid_i,
    output                      cmd_ready_o,
    input      [31:0]           cmd_a_addr_i,
    input      [31:0]           cmd_b_addr_i,
    input      [31:0]           cmd_c_addr_i,
    input      [ 8:0]           cmd_m_i,        // 1–256
    input      [11:0]           cmd_k_i,        // 1–2048
    input      [12:0]           cmd_n_i,        // 1–4096
    input      [12:0]           cmd_ldc_i,      // M–4096（RUN 單位 word，RUN_Q8 單位 byte）
    input      signed [8:0]     cmd_a_off_i,
    input      signed [8:0]     cmd_b_off_i,
    input                       cmd_q8_i,       // 1：int8 模式（RUN_Q8）
    input      [31:0]           cmd_bias_addr_i,
    input                       cmd_bias_en_i,  // int8 模式才有意義
    input                       cmd_bias_vec_i, // v3 Opt F：1 = bias[n]（N ≤ 512），0 = bias[m]
    input                       cmd_pf_en_i,    // v3 Opt G：這次 RUN 要 prefetch 下一個 A
    input      [31:0]           cmd_pf_addr_i,
    input      [ 8:0]           cmd_pf_m_i,     // 1–256，pf_m·ceil(K/128) ≤ 1024
    input      [30:0]           cmd_mult_i,
    input      [ 4:0]           cmd_rshift_i,   // -shift，0–31
    input      signed [7:0]     cmd_out_off_i,
    input      signed [7:0]     cmd_act_min_i,
    input      signed [7:0]     cmd_act_max_i,
    input                       cmd_sp_i,       // v3 Opt K：RUN_SP（cmd_q8_i 也是 1）
    input                       cmd_cap_i,      // 這次 RUN 前面有 SP_CAP
    input                       cmd_cap_ok_i,   // tile 在 0–7
    input      [ 2:0]           cmd_cap_tile_i,

    // v3 Opt K：記錄的 list 和 ln_engine 的 X buffer
    input                       sp_inval_i,
    output                      sp_ok_o,
    output     [ 3:0]           sp_tiles_o,
    output     [ 7:0]           sp_n_o,
    output                      x_sel_o,        // X buffer 的讀 address 給 sparse_unit 用
    output                      x_we_o,
    output     [15:0]           x_waddr_o,
    output     [ 7:0]           x_wdata_o,
    output     [15:0]           x_raddr_o,
    input      [31:0]           x_rdata_i,

    output                      busy_o,
    output     [ 3:0]           phase_o,        // {WRITE_C, COMPUTE, LOAD_B, LOAD_A}，最多一個是 1
    output                      rsp_valid_o,    // pulse 一個 cycle
    output reg [ 1:0]           rsp_err_o,      // 00 OK、10 AXI read error、11 AXI write error

    // AXI4 AR / R
    output     [31:0]           M_AXI_ARADDR,
    output     [ 7:0]           M_AXI_ARLEN,
    output                      M_AXI_ARVALID,
    input                       M_AXI_ARREADY,
    input      [31:0]           M_AXI_RDATA,
    input      [ 1:0]           M_AXI_RRESP,
    input                       M_AXI_RLAST,
    input                       M_AXI_RVALID,
    output                      M_AXI_RREADY,

    // AXI4 AW / W / B
    output     [31:0]           M_AXI_AWADDR,
    output     [ 7:0]           M_AXI_AWLEN,
    output                      M_AXI_AWVALID,
    input                       M_AXI_AWREADY,
    output     [31:0]           M_AXI_WDATA,
    output     [ 3:0]           M_AXI_WSTRB,
    output                      M_AXI_WLAST,
    output                      M_AXI_WVALID,
    input                       M_AXI_WREADY,
    input      [ 1:0]           M_AXI_BRESP,
    input                       M_AXI_BVALID,
    output                      M_AXI_BREADY
);

    localparam WORDS   = P / 4;                 // 一個 entry 的 32-bit words
    localparam SLOT_W  = (WORDS > 1) ? $clog2(WORDS) : 1;   // P = 4 時 slot 固定是 0
    localparam LOG_P   = $clog2(P);
    localparam LANE_W  = $clog2(P + 1);
    localparam E_W     = 12 - LOG_P;            // E 最多 2048/P
    localparam A_DEPTH = 131072 / P;            // 每列 ceil(K/P) ≤ (128/P)·ceil(K/128) 個 entries
    localparam A_AW    = $clog2(A_DEPTH);
    localparam B_DEPTH = 2048 / P;              // 一個 bank
    localparam B_AW    = $clog2(B_DEPTH);

    localparam [LANE_W-1:0] P_LANES = {1'b1, {LOG_P{1'b0}}};   // = P，P 是 2 的次方

    localparam STATE_IDLE       = 3'd0;
    localparam STATE_BIAS_START = 3'd1;
    localparam STATE_BIAS_RUN   = 3'd2;
    localparam STATE_A_START    = 3'd3;
    localparam STATE_A_RUN      = 3'd4;
    localparam STATE_TOKENS     = 3'd5;     // 讀、算、寫同時進行
    localparam STATE_RESP       = 3'd6;

    localparam ERR_OK    = 2'b00;
    localparam ERR_READ  = 2'b10;
    localparam ERR_WRITE = 2'b11;

    reg [2:0] state_r;

    // command 被接收時 latch。
    reg [31:0]          a_addr_r;
    reg [31:0]          b_addr_r;           // 下一個要讀的 token 的 B address
    reg [31:0]          wr_addr_r;          // 下一個要寫回的 token 的 C address
    reg [ 1:0]          cp_coff_r;          // 下一個要算的 token 的 C address mod 4（int8 模式的 byte 位置）
    reg [ 8:0]          m_r;
    reg [11:0]          k4_r;               // 每列的 bytes
    reg [ 9:0]          w_last_r;           // 每列最後一個 word 的 index，K4/4 - 1
    reg [E_W-1:0]       e_last_r;           // 每列最後一個 entry 的 index，E - 1
    reg [A_AW-1:0]      e_num_r;            // E，下一列同一個 entry 差幾個 entry
    reg                 pack_r;             // v3 Opt C：一次送兩列
    reg [LANE_W-1:0]    lanes_last_r;       // 最後一個 entry 的有效 lanes，K - (E-1)·P
    reg [17:0]          a_bytes_r;          // M·K4，最多 131072
    reg [12:0]          n_r;                // N
    reg [14:0]          c_stride_r;         // 下一個 token 的 C 差幾個 bytes：RUN 是 ldc·4，RUN_Q8 是 ldc
    reg signed [8:0]    a_off_r;
    reg signed [8:0]    b_off_r;
    reg                 q8_r;
    reg [31:0]          bias_addr_r;
    reg                 bias_en_r;
    reg                 bias_vec_r;         // v3 Opt F：bias 照 token 索引
    reg [30:0]          rq_mult_r;
    reg [ 4:0]          rq_rshift_r;
    reg [30:0]          rq_mask_r;          // 2^e - 1
    reg signed [7:0]    rq_out_off_r;
    reg signed [7:0]    rq_act_min_r;
    reg signed [7:0]    rq_act_max_r;

    reg                 eng_done_seen_r;    // 這次讀的 axi_read_engine 已經成功結束

    // v3 Opt G：A buffer 的 bank 和 prefetch
    reg [11:0]          k_r;                // 這次的 K（hit 的比較用）
    reg                 bank_r;             // 算的時候讀的 bank
    reg                 hit_r;              // 這次 RUN 的 A 已經在另一個 bank（不讀 A）
    reg                 pf_en_r;            // 這次 RUN 要 prefetch
    reg [31:0]          pf_addr_r;          // 下一次 prefetch 讀的 address
    reg [17:0]          pf_left_r;          // 還沒發出去的 bytes
    reg                 pf_busy_r;          // 一次 prefetch 正在讀（token 期間最多 1024B，B 讀完後一次讀完剩下的）
    reg [15:0]          pf_beats_r;         // 這次讀的 beats（最多 32768）
    reg [15:0]          pf_cnt_r;           // 這次已寫進 buffer 的 beats
    reg [31:0]          pf_req_addr_r;      // 這次 RUN prefetch 的 tile
    reg [ 8:0]          pf_req_m_r;
    reg                 pf_valid_r;         // 另一個 bank 放著 (pf_have_addr_r, pf_have_m_r, pf_have_k_r) 的 A
    reg [31:0]          pf_have_addr_r;
    reg [ 8:0]          pf_have_m_r;
    reg [11:0]          pf_have_k_r;

    // 讀、算、寫各自的進度：已經完成幾個 token，也是正在做（或下一個要做）的 token
    reg [12:0]          ld_n_r;
    reg [12:0]          cp_n_r;
    reg [12:0]          wr_n_r;
    reg                 ld_busy_r;
    reg                 cp_busy_r;
    reg                 wr_busy_r;
    reg                 abort_r;            // 出過 AXI error

    // v3 Opt K
    reg                 sp_r;               // 這次是 RUN_SP
    reg                 sp_hi_r;            // RUN_SP 的 LOAD_A 寫到第二個 bank 了
    reg                 snap_full_r;        // snapshot 有一個 token 的和，還沒開始讀
    reg                 dr_act_r;           // 正在讀 snapshot
    reg [ 6:0]          dr_idx_r;
    reg [ 2:0]          dr_v_sr;            // dot_array 的 sp_idx_i → sp_res_o 是 3 個 cycle
    wire [31:0]         sp_araddr;
    wire                sp_arvalid;
    wire                sp_ld_act;
    wire                sp_ld_done;
    wire                sp_ld_err;
    wire                sp_beat;
    wire [ 9:0]         sp_ent;
    wire                sp_bank;
    wire [ 7:0]         sp_val;
    wire                sp_first;
    wire                sp_snap;
    wire                snap_valid;
    wire signed [31:0]  sp_res;

    /* verilator lint_off UNUSEDSIGNAL */
    wire [12:0] k_plus3      = {1'b0, cmd_k_i} + 13'd3;
    wire [20:0] a_bytes_calc = cmd_m_i * {k_plus3[11:2], 2'b00};
    /* verilator lint_on UNUSEDSIGNAL */
    // E = ceil(K/P)，最後一個 entry 的有效 lanes = K - (E-1)·P
    wire [LOG_P-1:0]  k_mod      = cmd_k_i[LOG_P-1:0];
    wire              k_partial  = (k_mod != {LOG_P{1'b0}});
    wire [E_W-1:0]    e_calc     = cmd_k_i[11:LOG_P] + {{(E_W-1){1'b0}}, k_partial};
    wire [LANE_W-1:0] lanes_calc = k_partial ? {1'b0, k_mod} : P_LANES;

    /* verilator lint_off UNUSEDSIGNAL */
    wire [20:0] pf_bytes_calc = cmd_pf_m_i * {k_plus3[11:2], 2'b00};   // ≤ 131072（NPU.v 檢查過）
    /* verilator lint_on UNUSEDSIGNAL */
    wire        hit_calc      = pf_valid_r && (cmd_a_addr_i == pf_have_addr_r) &&
                                (cmd_m_i == pf_have_m_r) && (cmd_k_i == pf_have_k_r);

    wire in_idle       = (state_r == STATE_IDLE);
    wire in_bias_start = (state_r == STATE_BIAS_START);
    wire in_bias_run   = (state_r == STATE_BIAS_RUN);
    wire in_a_start    = (state_r == STATE_A_START);
    wire in_a_run      = (state_r == STATE_A_RUN);
    wire in_tok        = (state_r == STATE_TOKENS);

    assign cmd_ready_o = in_idle;
    assign busy_o      = !in_idle;
    assign rsp_valid_o = (state_r == STATE_RESP);

    wire cmd_fire = cmd_valid_i && cmd_ready_o;

    // ---------------- AXI read（bias、LOAD_A 與每個 token 的 B 共用） ----------------
    wire        eng_done;
    wire        eng_err;
    wire        beat_valid;
    wire [31:0] beat_data;

    wire        eng_ok_seen = eng_done_seen_r || (eng_done && !eng_err);
    wire        eng_failed  = eng_done && eng_err;

    // 讀 B：token ld_n_r 的 bank 是 ld_n_r % 2，要等 token ld_n_r - 2 算完（cp_n_r ≥ ld_n_r - 1）
    wire        ld_fail = ld_busy_r && eng_failed;
    wire        pf_fail = pf_busy_r && eng_failed;
    wire        wr_done;
    wire        wr_err;
    wire        wr_fail = wr_busy_r && wr_done && wr_err;
    wire        abort   = abort_r || ld_fail || wr_fail || pf_fail;

    // B 優先：要讀 B 的時候不開始 prefetch；B 全部讀完（ld_n_r == n_r）後一次把剩下全部 prefetch 交給 4-outstanding AXI
    wire        ld_want  = (ld_n_r != n_r) && (ld_n_r <= cp_n_r + 13'd1);
    wire        ld_go    = in_tok && !abort && !ld_busy_r && !pf_busy_r && ld_want;
    wire        pf_go    = in_tok && !abort && pf_en_r && (pf_left_r != 18'd0) && !pf_busy_r && !ld_busy_r && !ld_want;
    wire [17:0] pf_chunk = (ld_n_r == n_r) ? pf_left_r :
                           ((pf_left_r > 18'd1024) ? 18'd1024 : pf_left_r);

    wire        rd_start = (in_a_start && !sp_r) || in_bias_start || ld_go || pf_go;
    wire [31:0] rd_addr  = in_bias_start ? bias_addr_r : (in_a_start ? a_addr_r : (pf_go ? pf_addr_r : b_addr_r));
    wire [ 9:0] bias_n   = bias_vec_r ? n_r[9:0] : {1'b0, m_r};          // bias 的 words：N 或 M
    wire [17:0] rd_bytes = in_bias_start ? {6'd0, bias_n, 2'b00} :
                           (in_a_start ? a_bytes_r : (pf_go ? pf_chunk : {6'd0, k4_r}));

    // 下游每個 cycle 都能收（寫進 buffer），所以 beat_ready 接 1。
    // RUN_SP 的 LOAD_A 由 sparse_unit 發 AR，這時 axi_read_engine 是 idle（ARVALID、RREADY 都是 0）
    wire [31:0] eng_araddr;
    wire [ 7:0] eng_arlen;
    wire        eng_arvalid;
    wire        eng_rready;

    assign M_AXI_ARADDR  = sp_ld_act ? sp_araddr : eng_araddr;
    assign M_AXI_ARLEN   = sp_ld_act ? 8'd31 : eng_arlen;
    assign M_AXI_ARVALID = sp_arvalid || eng_arvalid;
    assign M_AXI_RREADY  = sp_ld_act || eng_rready;

    /* verilator lint_off PINCONNECTEMPTY */
    axi_read_engine u_axi_read_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (rd_start),
        .addr_i        (rd_addr),
        .k_i           (rd_bytes),
        .busy_o        (),
        .done_o        (eng_done),
        .err_o         (eng_err),
        .beat_valid_o  (beat_valid),
        .beat_ready_i  (1'b1),
        .beat_data_o   (beat_data),
        .M_AXI_ARADDR  (eng_araddr),
        .M_AXI_ARLEN   (eng_arlen),
        .M_AXI_ARVALID (eng_arvalid),
        .M_AXI_ARREADY (M_AXI_ARREADY),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (M_AXI_RVALID),
        .M_AXI_RREADY  (eng_rready)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // R channel 的資料先進一級 register，RDATA 直接進 flip-flop，再寫進 buffer。
    // v3 Opt J：為 A0 / A1 / B / bias 各自複製一組 beat_d register，避免單組 FF 跨晶片驅動 96 顆 BRAM。
    reg        beat_v_r;
    (* equivalent_register_removal = "no" *) (* max_fanout = 8 *) reg [31:0] beat_d_a0_r;
    (* equivalent_register_removal = "no" *) (* max_fanout = 8 *) reg [31:0] beat_d_a1_r;
    (* equivalent_register_removal = "no" *) (* max_fanout = 8 *) reg [31:0] beat_d_b_r;
    (* equivalent_register_removal = "no" *)                      reg [31:0] beat_d_bias_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            beat_v_r <= 1'b0;
        else
            beat_v_r <= beat_valid || sp_beat;
    end

    // beat_v_r = 1 時才會用到，所以每個 cycle 都存，不用 enable
    always @(posedge clk) begin
        beat_d_a0_r   <= beat_data;
        beat_d_a1_r   <= beat_data;
        beat_d_b_r    <= beat_data;
        beat_d_bias_r <= beat_data;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            eng_done_seen_r <= 1'b0;
        else if (rd_start)
            eng_done_seen_r <= 1'b0;
        else if (eng_done && !eng_err)
            eng_done_seen_r <= 1'b1;
    end

    // ---------------- buffer 寫入：LOAD_A、讀 B 共用 counters，開始讀時清 0 ----------------
    reg [ 9:0]          w_word_r;           // 這列的第幾個 word
    reg [SLOT_W-1:0]    w_slot_r;
    reg [A_AW-1:0]      w_entry_r;
    reg [ 8:0]          w_row_r;            // 已寫完的列數

    wire a_wr_en   = in_a_run && beat_v_r;
    wire pf_wr_en  = pf_busy_r && beat_v_r;
    wire b_wr_en   = ld_busy_r && beat_v_r;
    wire w_row_end = (w_word_r == w_last_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_word_r  <= 10'd0;
            w_slot_r  <= {SLOT_W{1'b0}};
            w_entry_r <= {A_AW{1'b0}};
            w_row_r   <= 9'd0;
        end else if (in_a_start || ld_go) begin
            w_word_r  <= 10'd0;
            w_slot_r  <= {SLOT_W{1'b0}};
            w_entry_r <= {A_AW{1'b0}};
            w_row_r   <= 9'd0;
        end else if (a_wr_en || b_wr_en) begin
            if (w_row_end) begin
                // 下一列從新的 entry 開始
                w_word_r  <= 10'd0;
                w_slot_r  <= {SLOT_W{1'b0}};
                w_entry_r <= w_entry_r + 1'b1;
                w_row_r   <= w_row_r + 9'd1;
            end else begin
                w_word_r <= w_word_r + 10'd1;
                if (WORDS == 1) begin
                    w_entry_r <= w_entry_r + 1'b1;  // 一個 entry 只有一個 word
                end else begin
                    w_slot_r <= w_slot_r + 1'b1;   // P/4 是 2 的次方，最後一塊之後自然回到 0
                    if (&w_slot_r)
                        w_entry_r <= w_entry_r + 1'b1;
                end
            end
        end
    end

    // v3 Opt K：RUN_SP 的 A 一列剛好一個 entry，寫滿 bank 0 的 1024 個就換 bank 1（RUN_SP 的 bank_r 固定是 0）
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            sp_hi_r <= 1'b0;
        else if (in_a_start || in_idle)
            sp_hi_r <= 1'b0;
        else if (sp_r && a_wr_en && w_row_end && (&w_entry_r))
            sp_hi_r <= 1'b1;
    end

    wire a_wr_en0 = bank_r ? pf_wr_en : (a_wr_en && !sp_hi_r);
    wire a_wr_en1 = bank_r ? a_wr_en  : (pf_wr_en || (a_wr_en && sp_hi_r));
    wire a_w_sel1 = bank_r || sp_hi_r;          // bank 1 的寫入 address 用 LOAD_A 的 counters

    // v3 Opt G：prefetch 寫進另一個 bank，排法和 LOAD_A 一樣，counters 跨過每次 512 bytes 的讀一直往下算
    reg [ 9:0]          pw_word_r;
    reg [SLOT_W-1:0]    pw_slot_r;
    reg [A_AW-1:0]      pw_entry_r;

    wire pw_row_end = (pw_word_r == w_last_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pw_word_r  <= 10'd0;
            pw_slot_r  <= {SLOT_W{1'b0}};
            pw_entry_r <= {A_AW{1'b0}};
        end else if (cmd_fire) begin
            pw_word_r  <= 10'd0;
            pw_slot_r  <= {SLOT_W{1'b0}};
            pw_entry_r <= {A_AW{1'b0}};
        end else if (pf_wr_en) begin
            if (pw_row_end) begin
                pw_word_r  <= 10'd0;
                pw_slot_r  <= {SLOT_W{1'b0}};
                pw_entry_r <= pw_entry_r + 1'b1;
            end else begin
                pw_word_r <= pw_word_r + 10'd1;
                if (WORDS == 1) begin
                    pw_entry_r <= pw_entry_r + 1'b1;
                end else begin
                    pw_slot_r <= pw_slot_r + 1'b1;
                    if (&pw_slot_r)
                        pw_entry_r <= pw_entry_r + 1'b1;
                end
            end
        end
    end

    // 每次讀要等兩件事：axi_read_engine 成功結束，以及最後一筆資料真的寫進 buffer。
    wire bias_complete;
    wire a_complete = sp_r ? (sp_ld_done && !sp_ld_err) : (eng_ok_seen && (w_row_r == m_r));
    wire ld_ok      = ld_busy_r && eng_ok_seen && (w_row_r == 9'd1);
    wire pf_ok      = pf_busy_r && eng_ok_seen && (pf_cnt_r == pf_beats_r);
    wire pf_pending = pf_en_r && ((pf_left_r != 18'd0) || pf_busy_r);

    // ---------------- 算：依序讀 A entry 0..M·E-1，B entry 0..E-1 循環 ----------------
    reg [A_AW-1:0]      r_entry_r;
    reg [E_W-1:0]       r_e_r;              // 這列的第幾個 entry
    reg [ 8:0]          r_row_r;            // 已送出的列數

    reg  [ 8:0] res_cnt_r;      // 這個 token 收到的 dot_array 結果，也是下一個結果的 m
    reg  [ 8:0] q_cnt_r;        // int8 模式：這個 token 已寫進 C buffer 的結果

    // 這個 token 的 M 個結果都進 C buffer 了（int8 模式要等 requant_unit 的 M 個輸出）
    wire        cp_fin  = cp_busy_r && (q8_r ? (q_cnt_r == m_r) : (res_cnt_r == m_r));
    // 算完的那個 cycle 就決定下一個 token：B 已經讀完，而且 token - 2 已經寫回（wr_n_r ≥ token - 1）。
    // cp_go 只進 cp_busy_r，下一個 cycle 才開始送（issue 接到 A buffer 的 address，不接這串比較）。
    wire [12:0] cp_next = cp_n_r + {12'd0, cp_fin};
    // RUN_SP 的 ld_n_r 一開始就是 N，改成等 snapshot（token 照順序一個一個存進去）
    wire        cp_go   = in_tok && !abort && (!cp_busy_r || cp_fin) && (cp_next != n_r) &&
                          (ld_n_r > cp_next) && (cp_next <= wr_n_r + 13'd1) && (!sp_r || snap_full_r);

    // pack 時一次送第 r_row_r、r_row_r + 1 列，一列送完跳過下一列（再多加 E）；M 是奇數時最後一列單獨送。
    wire        issue  = cp_busy_r && (r_row_r < m_r) && !sp_r;
    wire        r_last = (r_e_r == e_last_r);
    wire [ 9:0] r_row1 = {1'b0, r_row_r} + 10'd1;
    wire        r_pair = pack_r && (r_row1 < {1'b0, m_r});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_entry_r <= {A_AW{1'b0}};
            r_e_r     <= {E_W{1'b0}};
            r_row_r   <= 9'd0;
        end else if (sp_r && !in_idle) begin
            r_entry_r <= sp_ent[A_AW-1:0];
        end else if (cmd_fire || cp_fin) begin
            r_entry_r <= {A_AW{1'b0}};
            r_e_r     <= {E_W{1'b0}};
            r_row_r   <= 9'd0;
        end else if (issue) begin
            if (r_last) begin
                r_entry_r <= r_entry_r + 1'b1 + (pack_r ? e_num_r : {A_AW{1'b0}});
                r_e_r     <= {E_W{1'b0}};
                r_row_r   <= r_row_r + (pack_r ? 9'd2 : 9'd1);
            end else begin
                r_entry_r <= r_entry_r + 1'b1;
                r_e_r     <= r_e_r + 1'b1;
            end
        end
    end

    // buffer 是 registered read，資料晚一個 cycle 出來，control 也晚一個 cycle 再送進 dot_array。
    reg                 iss_v_r;
    reg                 iss_first_r;
    reg                 iss_last_r;
    reg                 iss_pair_r;
    reg [LANE_W-1:0]    iss_lanes_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            iss_v_r     <= 1'b0;
            iss_first_r <= 1'b0;
            iss_last_r  <= 1'b0;
            iss_pair_r  <= 1'b0;
            iss_lanes_r <= {LANE_W{1'b0}};
        end else begin
            iss_v_r     <= issue;
            iss_first_r <= (r_e_r == {E_W{1'b0}});
            iss_last_r  <= r_last;
            iss_pair_r  <= r_pair;
            iss_lanes_r <= r_last ? lanes_last_r : P_LANES;
        end
    end

    wire [8*P-1:0] a_entry;
    wire [8*P-1:0] a2_entry;
    wire [8*P-1:0] b_entry;

    // 第二個讀 port 讀下一列的同一個 entry。沒有下一列時（M 是奇數）地址可能超出寫過的範圍，
    // dot_array 收到 pair = 0 會把它當 0。
    // v3 Opt G：兩個 bank 各自一組 RAM。算的 bank（bank_r）兩個 port 都拿來讀（Opt C），
    // 另一個 bank 的寫入 port 給 prefetch 寫；LOAD_A 寫 bank_r。兩個 bank 的輸出用 bank_r 選。
    wire [8*P-1:0] a_entry0;
    wire [8*P-1:0] a2_entry0;
    wire [8*P-1:0] a_entry1;
    wire [8*P-1:0] a2_entry1;
    wire [A_AW-1:0] a_rd2_addr = r_entry_r + e_num_r;

    tile_buffer #(
        .P     (P),
        .DEPTH (A_DEPTH),
        .RD2   (1)
    ) u_a_buffer0 (
        .clk        (clk),
        .wr_en_i    (a_wr_en0),
        .wr_addr_i  (bank_r ? pw_entry_r : w_entry_r),
        .wr_slot_i  (bank_r ? pw_slot_r : w_slot_r),
        .wr_data_i  (beat_d_a0_r),
        .rd_addr_i  (r_entry_r),
        .rd_data_o  (a_entry0),
        .rd2_addr_i (a_rd2_addr),
        .rd2_data_o (a2_entry0)
    );

    tile_buffer #(
        .P     (P),
        .DEPTH (A_DEPTH),
        .RD2   (1)
    ) u_a_buffer1 (
        .clk        (clk),
        .wr_en_i    (a_wr_en1),
        .wr_addr_i  (a_w_sel1 ? w_entry_r : pw_entry_r),
        .wr_slot_i  (a_w_sel1 ? w_slot_r : pw_slot_r),
        .wr_data_i  (beat_d_a1_r),
        .rd_addr_i  (r_entry_r),
        .rd_data_o  (a_entry1),
        .rd2_addr_i (a_rd2_addr),
        .rd2_data_o (a2_entry1)
    );

    // v3 Opt K：RUN_SP 每個 cycle 讀的 bank 可能不同，選 bank 的 register 和讀出來的資料同一個 cycle 有效，
    // 每 4 個 bytes 一個。其他 RUN 的 bank_r 在收到 command 時就換好，離第一次讀還有好幾個 cycles。
    genvar ga;
    generate
        for (ga = 0; ga < WORDS; ga = ga + 1) begin : g_a_sel
            (* equivalent_register_removal = "no" *) (* keep = "true" *) reg sel_r;

            always @(posedge clk)
                sel_r <= sp_r ? sp_bank : bank_r;

            assign a_entry [32*ga +: 32] = sel_r ? a_entry1 [32*ga +: 32] : a_entry0 [32*ga +: 32];
            assign a2_entry[32*ga +: 32] = sel_r ? a2_entry1[32*ga +: 32] : a2_entry0[32*ga +: 32];
        end
    endgenerate

    // B buffer 兩個 bank：讀 B 寫 bank ld_n_r % 2，算的時候讀 bank cp_n_r % 2
    /* verilator lint_off PINCONNECTEMPTY */
    tile_buffer #(
        .P     (P),
        .DEPTH (2 * B_DEPTH)
    ) u_b_buffer (
        .clk       (clk),
        .wr_en_i   (b_wr_en),
        .wr_addr_i ({ld_n_r[0], w_entry_r[B_AW-1:0]}),
        .wr_slot_i (w_slot_r),
        .wr_data_i (beat_d_b_r),
        .rd_addr_i ({cp_n_r[0], r_e_r[B_AW-1:0]}),
        .rd_data_o (b_entry),
        .rd2_addr_i ({(B_AW + 1){1'b0}}),
        .rd2_data_o ()
    );
    /* verilator lint_on PINCONNECTEMPTY */

    wire signed [31:0] dot_res;
    wire signed [31:0] dot_res2;
    wire               dot_pair;
    wire               dot_valid;

    dot_array #(
        .P (P)
    ) u_dot_array (
        .clk            (clk),
        .rst_n          (rst_n),
        .valid_i        (iss_v_r),
        .first_i        (iss_first_r),
        .last_i         (iss_last_r),
        .pair_i         (iss_pair_r),
        .lanes_i        (sp_r ? P_LANES : iss_lanes_r),
        .a_entry_i      (a_entry),
        .a2_entry_i     (a2_entry),
        .b_entry_i      (b_entry),
        .a_off_i        (a_off_r),
        .b_off_i        (sp_r ? {1'b0, sp_val} : b_off_r),
        .pack_i         (pack_r),
        .sp_i           (sp_r),
        .sp_first_i     (sp_first),
        .sp_snap_i      (sp_snap),
        .sp_snap_valid_o(snap_valid),
        .sp_idx_i       (dr_idx_r),
        .sp_res_o       (sp_res),
        .result_o       (dot_res),
        .result2_o      (dot_res2),
        .result_pair_o  (dot_pair),
        .result_valid_o (dot_valid)
    );

    // 兩列一起算完時，第二列的結果晚一個 cycle 再交出去，後面一次只收一個（照 m 的順序）。
    reg               res2_v_r;
    reg signed [31:0] res2_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            res2_v_r <= 1'b0;
        else
            res2_v_r <= dot_valid && dot_pair;
    end

    always @(posedge clk) begin
        if (dot_valid)
            res2_r <= dot_res2;
    end

    // ---------------- v3 Opt K：sparse_unit 和 snapshot ----------------
    // AXI 寫回出錯之後不再開始新的 token（cp_go），已經在讀的 snapshot 要讀完，算的那一段才會結束
    wire sp_tok     = sp_r && in_tok;
    wire drain_last = dr_act_r && ({2'd0, dr_idx_r} == m_r - 9'd1);

    assign x_sel_o = sp_r && in_tok;

    sparse_unit u_sparse_unit (
        .clk           (clk),
        .rst_n         (rst_n),
        .list_ok_o     (sp_ok_o),
        .list_tiles_o  (sp_tiles_o),
        .list_n_o      (sp_n_o),
        .inval_i       (sp_inval_i),
        .cap_start_i   (cmd_fire && cmd_cap_i && !cmd_sp_i),
        .cap_args_ok_i (cmd_cap_ok_i && cmd_q8_i && (cmd_m_i == 9'd256) && (cmd_n_i <= 13'd128)),
        .cap_tile_i    (cmd_cap_tile_i),
        .cap_n_i       (cmd_n_i[7:0]),
        .cap_end_i     (rsp_valid_o),
        .cap_err_i     (rsp_err_o != ERR_OK),
        .cap_v_i       (rq_valid),
        .cap_m_i       (q_cnt_r[7:0]),
        .cap_tok_i     (cp_n_r[6:0]),
        .cap_q_i       (rq_q),
        .x_we_o        (x_we_o),
        .x_waddr_o     (x_waddr_o),
        .x_wdata_o     (x_wdata_o),
        .x_raddr_o     (x_raddr_o),
        .x_rdata_i     (x_rdata_i),
        .load_start_i  (in_a_start && sp_r),
        .a_row_i       (a_addr_r[31:7]),
        .load_act_o    (sp_ld_act),
        .load_done_o   (sp_ld_done),
        .load_err_o    (sp_ld_err),
        .beat_o        (sp_beat),
        .M_AXI_ARADDR  (sp_araddr),
        .M_AXI_ARVALID (sp_arvalid),
        .M_AXI_ARREADY (M_AXI_ARREADY),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (M_AXI_RVALID),
        .tok_en_i      (sp_tok),
        .drain_done_i  (drain_last),
        .ent_o         (sp_ent),
        .bank_o        (sp_bank),
        .val_o         (sp_val),
        .first_o       (sp_first),
        .snap_o        (sp_snap)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            snap_full_r <= 1'b0;
            dr_act_r    <= 1'b0;
            dr_idx_r    <= 7'd0;
            dr_v_sr     <= 3'd0;
        end else if (!sp_tok) begin
            snap_full_r <= 1'b0;
            dr_act_r    <= 1'b0;
            dr_idx_r    <= 7'd0;
            dr_v_sr     <= 3'd0;
        end else begin
            if (snap_valid)
                snap_full_r <= 1'b1;
            else if (cp_go)
                snap_full_r <= 1'b0;

            if (cp_go) begin
                dr_act_r <= 1'b1;
                dr_idx_r <= 7'd0;
            end else if (dr_act_r) begin
                dr_idx_r <= dr_idx_r + 7'd1;
                if (drain_last)
                    dr_act_r <= 1'b0;
            end

            dr_v_sr <= {dr_v_sr[1:0], dr_act_r};
        end
    end

    wire signed [31:0] res       = sp_r ? sp_res : (res2_v_r ? res2_r : dot_res);
    wire               res_valid = sp_r ? dr_v_sr[2] : (dot_valid || res2_v_r);

    // ---------------- bias buffer（int8 模式）：M（或 N）個 int32，LOAD_A 之前讀進來 ----------------
    reg [ 9:0] bias_w_r;        // 已寫進 bias buffer 的 words

    (* ram_style = "distributed" *) reg [31:0] bias_mem [0:511];

    wire bias_wr_en = in_bias_run && beat_v_r;

    always @(posedge clk) begin
        if (bias_wr_en)
            bias_mem[bias_w_r[8:0]] <= beat_d_bias_r;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            bias_w_r <= 10'd0;
        else if (in_bias_start)
            bias_w_r <= 10'd0;
        else if (bias_wr_en)
            bias_w_r <= bias_w_r + 10'd1;
    end

    assign bias_complete = eng_ok_seen && (bias_w_r == bias_n);

    // ---------------- requant_unit（int8 模式） ----------------
    // 一個 token 的結果都在 cp_fin 之前進 requant_unit，cp_n_r 在這段時間不變
    wire        res_take = cp_busy_r && res_valid;
    wire [ 8:0] bias_idx = bias_vec_r ? cp_n_r[8:0] : res_cnt_r;
    wire [31:0] bias_rd  = bias_en_r ? bias_mem[bias_idx] : 32'd0;
    wire        rq_valid;
    wire [ 7:0] rq_q;

    requant_unit u_requant_unit (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_i   (res_take && q8_r),
        .acc_i     (res),
        .bias_i    (bias_rd),
        .mult_i    (rq_mult_r),
        .rshift_i  (rq_rshift_r),
        .mask_i    (rq_mask_r),
        .out_off_i (rq_out_off_r),
        .act_min_i (rq_act_min_r),
        .act_max_i (rq_act_max_r),
        .valid_o   (rq_valid),
        .q_o       (rq_q)
    );

    // ---------------- C buffer：兩個 bank，各放一個 token 的 M 個結果 ----------------
    // 4 個 byte lane 各一塊 LUTRAM，asynchronous read，WDATA 跟著 index 直接變。
    // 算的時候寫 bank cp_n_r % 2，寫回時讀 bank wr_n_r % 2。
    // int32 模式：結果 m 寫進 word m 的 4 個 lanes。
    // int8 模式：結果 m 寫進 byte c_pos = (C + n·ldc) mod 4 + m，也就是 word c_pos/4 的 lane c_pos%4，
    //            這樣 word 0 就是這列第一個 AXI beat。
    reg  [ 8:0] c_pos_r;        // int8 模式：下一個結果的 byte 位置，0–258
    reg  [ 7:0] c_idx_r;        // 寫回：下一個要寫的 word

    wire        c_wr32  = res_take && !q8_r;
    wire [ 7:0] c_wr_idx = q8_r ? {1'b0, c_pos_r[8:2]} : res_cnt_r[7:0];
    wire [31:0] c_wr_data = q8_r ? {4{rq_q}} : res;
    wire [ 3:0] c_lane_we = c_wr32 ? 4'b1111 :
                            (rq_valid ? (4'b0001 << c_pos_r[1:0]) : 4'b0000);
    wire [31:0] c_rd_data;

    genvar gl;
    generate
        for (gl = 0; gl < 4; gl = gl + 1) begin : g_c_lane
            (* ram_style = "distributed" *) reg [7:0] lane_mem [0:511];

            always @(posedge clk) begin
                if (c_lane_we[gl])
                    lane_mem[{cp_n_r[0], c_wr_idx}] <= c_wr_data[8*gl +: 8];
            end

            assign c_rd_data[8*gl +: 8] = lane_mem[{wr_n_r[0], c_idx_r}];
        end
    endgenerate

    // 寫回的 words 和 WSTRB。int8 模式：這列從 byte c_off 開始、到 c_off + M - 1 結束。
    wire [ 1:0] c_off      = wr_addr_r[1:0];
    wire [ 9:0] c_end      = {8'd0, c_off} + {1'b0, m_r} - 10'd1;     // 這列最後一個 byte 的位置
    wire [ 7:0] c_last_idx = c_end[9:2];                               // 最後一個 word
    wire [10:0] wr_len     = q8_r ? {3'd0, c_last_idx} + 11'd1 : {2'd0, m_r};
    wire [ 3:0] strb_first = 4'b1111 << c_off;
    wire [ 3:0] strb_last  = 4'b1111 >> (2'd3 - c_end[1:0]);

    assign M_AXI_WSTRB = !q8_r ? 4'b1111 :
                         ((c_idx_r == 8'd0) ? strb_first : 4'b1111) &
                         ((c_idx_r == c_last_idx) ? strb_last : 4'b1111);

    // ---------------- AXI write（寫回） ----------------
    // token wr_n_r 算完（cp_n_r > wr_n_r）就開始寫
    wire wr_go = in_tok && !abort && !wr_busy_r && (wr_n_r != cp_n_r);
    wire wdata_ready;

    /* verilator lint_off PINCONNECTEMPTY */
    axi_write_engine u_axi_write_engine (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (wr_go),
        .addr_i        (wr_addr_r),
        .len_i         (wr_len),
        .busy_o        (),
        .done_o        (wr_done),
        .err_o         (wr_err),
        .wdata_valid_i (wr_busy_r),
        .wdata_i       (c_rd_data),
        .wdata_ready_o (wdata_ready),
        .M_AXI_AWADDR  (M_AXI_AWADDR),
        .M_AXI_AWLEN   (M_AXI_AWLEN),
        .M_AXI_AWVALID (M_AXI_AWVALID),
        .M_AXI_AWREADY (M_AXI_AWREADY),
        .M_AXI_WDATA   (M_AXI_WDATA),
        .M_AXI_WLAST   (M_AXI_WLAST),
        .M_AXI_WVALID  (M_AXI_WVALID),
        .M_AXI_WREADY  (M_AXI_WREADY),
        .M_AXI_BRESP   (M_AXI_BRESP),
        .M_AXI_BVALID  (M_AXI_BVALID),
        .M_AXI_BREADY  (M_AXI_BREADY)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    wire wr_ok = wr_busy_r && wr_done && !wr_err;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            res_cnt_r <= 9'd0;
            c_pos_r   <= 9'd0;
            q_cnt_r   <= 9'd0;
            c_idx_r   <= 8'd0;
        end else begin
            if (cmd_fire || cp_fin)
                res_cnt_r <= 9'd0;
            else if (res_take)
                res_cnt_r <= res_cnt_r + 9'd1;

            // 每個 token 從 (C + n·ldc) mod 4 開始放
            if (cmd_fire) begin
                c_pos_r <= {7'd0, cmd_c_addr_i[1:0]};
                q_cnt_r <= 9'd0;
            end else if (cp_fin) begin
                c_pos_r <= {7'd0, cp_coff_r + c_stride_r[1:0]};
                q_cnt_r <= 9'd0;
            end else if (rq_valid) begin
                c_pos_r <= c_pos_r + 9'd1;
                q_cnt_r <= q_cnt_r + 9'd1;
            end

            if (cmd_fire || wr_done)
                c_idx_r <= 8'd0;
            else if (wr_busy_r && wdata_ready)
                c_idx_r <= c_idx_r + 8'd1;
        end
    end

    // ---------------- 讀、算、寫的進度 ----------------
    // 出錯之後不再開始新的，全部停下來才回 response；正常時最後一個 token 寫回完就結束
    // v3 Opt G：prefetch 也要讀完（出錯時等正在讀的那次結束）
    wire tok_done = in_tok && (abort_r ? (!ld_busy_r && !cp_busy_r && !wr_busy_r && !pf_busy_r) :
                                         ((wr_n_r == n_r) && !pf_pending));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ld_n_r    <= 13'd0;
            cp_n_r    <= 13'd0;
            wr_n_r    <= 13'd0;
            ld_busy_r <= 1'b0;
            cp_busy_r <= 1'b0;
            wr_busy_r <= 1'b0;
            abort_r   <= 1'b0;
            b_addr_r  <= 32'd0;
            wr_addr_r <= 32'd0;
            cp_coff_r <= 2'd0;
            pf_en_r   <= 1'b0;
            pf_addr_r <= 32'd0;
            pf_left_r <= 18'd0;
            pf_busy_r <= 1'b0;
            pf_beats_r <= 16'd0;
            pf_cnt_r  <= 16'd0;
        end else if (cmd_fire) begin
            ld_n_r    <= cmd_sp_i ? cmd_n_i : 13'd0;    // RUN_SP 不讀 B
            cp_n_r    <= 13'd0;
            wr_n_r    <= 13'd0;
            ld_busy_r <= 1'b0;
            cp_busy_r <= 1'b0;
            wr_busy_r <= 1'b0;
            abort_r   <= 1'b0;
            b_addr_r  <= cmd_b_addr_i;
            wr_addr_r <= cmd_c_addr_i;
            cp_coff_r <= cmd_c_addr_i[1:0];
            pf_en_r   <= cmd_pf_en_i && !cmd_sp_i;
            pf_addr_r <= cmd_pf_addr_i;
            pf_left_r <= (cmd_pf_en_i && !cmd_sp_i) ? pf_bytes_calc[17:0] : 18'd0;
            pf_busy_r <= 1'b0;
            pf_cnt_r  <= 16'd0;
        end else begin
            if (ld_fail || wr_fail || pf_fail)
                abort_r <= 1'b1;

            if (pf_go) begin
                pf_busy_r  <= 1'b1;
                pf_beats_r <= pf_chunk[17:2];
                pf_cnt_r   <= 16'd0;
                pf_left_r  <= pf_left_r - pf_chunk;
                pf_addr_r  <= pf_addr_r + {14'd0, pf_chunk};
            end else begin
                if (pf_wr_en)
                    pf_cnt_r <= pf_cnt_r + 16'd1;
                if (pf_fail || pf_ok)
                    pf_busy_r <= 1'b0;
            end

            if (ld_go) begin
                ld_busy_r <= 1'b1;
            end else if (ld_fail) begin
                ld_busy_r <= 1'b0;
            end else if (ld_ok) begin
                ld_busy_r <= 1'b0;
                ld_n_r    <= ld_n_r + 13'd1;
                b_addr_r  <= b_addr_r + {20'd0, k4_r};
            end

            if (cp_fin) begin
                cp_n_r    <= cp_n_r + 13'd1;
                cp_coff_r <= cp_coff_r + c_stride_r[1:0];
            end
            if (cp_go)
                cp_busy_r <= 1'b1;
            else if (cp_fin)
                cp_busy_r <= 1'b0;

            if (wr_go) begin
                wr_busy_r <= 1'b1;
            end else if (wr_fail) begin
                wr_busy_r <= 1'b0;
            end else if (wr_ok) begin
                wr_busy_r <= 1'b0;
                wr_n_r    <= wr_n_r + 13'd1;
                wr_addr_r <= wr_addr_r + {17'd0, c_stride_r};
            end
        end
    end

    // ---------------- phase ----------------
    // 沒在算時：全部算完、或 B 讀完了但 C bank 還沒空 → WRITE_C；其他（等 B、決定開始的那個 cycle）→ LOAD_B
    wire b_wait     = (ld_n_r <= cp_n_r);
    wire c_wait     = (cp_n_r > wr_n_r + 13'd1);
    // v3 Opt G：token 都寫回了、prefetch 還在讀 → LOAD_A
    wire pf_tail    = in_tok && (wr_n_r == n_r) && pf_pending;
    wire ph_load_a  = in_bias_start || in_bias_run || in_a_start || in_a_run || pf_tail;
    // RUN_SP：全部 token 算完之前都算 COMPUTE
    wire ph_compute = in_tok && (cp_busy_r || (sp_r && (cp_n_r != n_r)));
    wire ph_write_c = in_tok && !ph_compute && !pf_tail && ((cp_n_r == n_r) || (!b_wait && c_wait));
    wire ph_load_b  = in_tok && !ph_compute && !pf_tail && !ph_write_c;

    assign phase_o = {ph_write_c, ph_compute, ph_load_b, ph_load_a};

    // ---------------- controller ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r         <= STATE_IDLE;
            a_addr_r        <= 32'd0;
            m_r             <= 9'd0;
            k4_r            <= 12'd0;
            w_last_r        <= 10'd0;
            e_last_r        <= {E_W{1'b0}};
            e_num_r         <= {A_AW{1'b0}};
            pack_r          <= 1'b0;
            lanes_last_r    <= {LANE_W{1'b0}};
            a_bytes_r       <= 18'd0;
            n_r             <= 13'd0;
            c_stride_r      <= 15'd0;
            a_off_r         <= 9'sd0;
            b_off_r         <= 9'sd0;
            q8_r            <= 1'b0;
            bias_addr_r     <= 32'd0;
            bias_en_r       <= 1'b0;
            bias_vec_r      <= 1'b0;
            rq_mult_r       <= 31'd0;
            rq_rshift_r     <= 5'd0;
            rq_mask_r       <= 31'd0;
            rq_out_off_r    <= 8'sd0;
            rq_act_min_r    <= 8'sd0;
            rq_act_max_r    <= 8'sd0;
            rsp_err_o       <= ERR_OK;
            k_r             <= 12'd0;
            bank_r          <= 1'b0;
            hit_r           <= 1'b0;
            pf_req_addr_r   <= 32'd0;
            pf_req_m_r      <= 9'd0;
            pf_valid_r      <= 1'b0;
            pf_have_addr_r  <= 32'd0;
            pf_have_m_r     <= 9'd0;
            pf_have_k_r     <= 12'd0;
            sp_r            <= 1'b0;
        end else begin
            case (state_r)
                STATE_IDLE: begin
                    if (cmd_fire) begin
                        a_addr_r     <= cmd_a_addr_i;
                        m_r          <= cmd_m_i;
                        k4_r         <= {k_plus3[11:2], 2'b00};
                        sp_r         <= cmd_sp_i;
                        w_last_r     <= cmd_sp_i ? 10'd31 : k_plus3[11:2] - 10'd1;
                        e_last_r     <= e_calc - 1'b1;
                        e_num_r      <= {{(A_AW - E_W){1'b0}}, e_calc};
                        // pack 的條件：|a·(b + b_off)| ≤ 128·255 放得進 16 bits，而且每列至少 2 個 entries
                        // （K > P 就是 E ≥ 2）
                        pack_r       <= !cmd_sp_i && (cmd_a_off_i == 9'sd0) && (cmd_b_off_i != -9'sd128) &&
                                        (e_calc[E_W-1:1] != {(E_W - 1){1'b0}});
                        lanes_last_r <= lanes_calc;
                        a_bytes_r    <= a_bytes_calc[17:0];
                        n_r          <= cmd_n_i;
                        c_stride_r   <= cmd_q8_i ? {2'd0, cmd_ldc_i} : {cmd_ldc_i, 2'b00};
                        a_off_r      <= cmd_a_off_i;
                        b_off_r      <= cmd_b_off_i;
                        q8_r         <= cmd_q8_i;
                        bias_addr_r  <= cmd_bias_addr_i;
                        bias_en_r    <= cmd_q8_i && cmd_bias_en_i;
                        bias_vec_r   <= cmd_bias_vec_i;
                        rq_mult_r    <= cmd_mult_i;
                        rq_rshift_r  <= cmd_rshift_i;
                        rq_mask_r    <= ~(31'h7FFF_FFFF << cmd_rshift_i);
                        rq_out_off_r <= cmd_out_off_i;
                        rq_act_min_r <= cmd_act_min_i;
                        rq_act_max_r <= cmd_act_max_i;
                        rsp_err_o    <= ERR_OK;
                        // v3 Opt G：A 已經在另一個 bank 就換 bank、不讀 A；記錄用掉或作廢
                        k_r           <= cmd_k_i;
                        hit_r         <= hit_calc && !cmd_sp_i;
                        bank_r        <= !cmd_sp_i && (bank_r ^ hit_calc);
                        pf_valid_r    <= 1'b0;
                        pf_req_addr_r <= cmd_pf_addr_i;
                        pf_req_m_r    <= cmd_pf_m_i;
                        state_r       <= (cmd_q8_i && cmd_bias_en_i) ? STATE_BIAS_START :
                                         ((hit_calc && !cmd_sp_i) ? STATE_TOKENS : STATE_A_START);
                    end
                end

                STATE_BIAS_START: begin
                    state_r <= STATE_BIAS_RUN;
                end

                STATE_BIAS_RUN: begin
                    if (eng_failed) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (bias_complete) begin
                        state_r <= hit_r ? STATE_TOKENS : STATE_A_START;
                    end
                end

                STATE_A_START: begin
                    state_r <= STATE_A_RUN;
                end

                STATE_A_RUN: begin
                    if (eng_failed || (sp_r && sp_ld_done && sp_ld_err)) begin
                        rsp_err_o <= ERR_READ;
                        state_r   <= STATE_RESP;
                    end else if (a_complete) begin
                        state_r <= STATE_TOKENS;
                    end
                end

                STATE_TOKENS: begin
                    if (!abort_r && (ld_fail || pf_fail))
                        rsp_err_o <= ERR_READ;
                    else if (!abort_r && wr_fail)
                        rsp_err_o <= ERR_WRITE;

                    if (tok_done) begin
                        state_r <= STATE_RESP;
                        // 沒出錯、prefetch 讀完：記下另一個 bank 放的是哪個 tile
                        if (!abort && pf_en_r) begin
                            pf_valid_r     <= 1'b1;
                            pf_have_addr_r <= pf_req_addr_r;
                            pf_have_m_r    <= pf_req_m_r;
                            pf_have_k_r    <= k_r;
                        end
                    end
                end

                STATE_RESP: begin
                    state_r <= STATE_IDLE;
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

endmodule
