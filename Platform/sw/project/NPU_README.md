# NPU 說明

這份文件照開發順序寫，每一項優化一節：為什麼做、怎麼做、怎麼驗證、上板結果。**最後的版本是 v3 Opt K**（128 個 lane、90 MHz，第 27 節）。同一件事前後寫法不同時，以後面的章節和 `npu_cmd.h` 為準。

架構圖和各版本的結果在根目錄的 [README.md](../../../README.md)，完整的量測紀錄在 [OPTIMIZATION_LOG.md](../../../OPTIMIZATION_LOG.md)。

## 導讀

### 最後版本的指令

NPU 的指令都是 CUSTOM-0，用 funct7 分成五組。`RUN` 開頭的指令、`LN_RUN`、`SM_LOAD`、`SM_RUN` 會讓 CPU 等到 NPU 做完，並回傳 status。

| funct7 | 用途 | 指令 | 章節 |
|---|---|---|---|
| 0 | FC、BMM：設定 address、大小、offset，輸出 int32 | `SET_A`、`SET_B`、`SET_C`、`SET_MK`、`SET_NL`、`SET_OFS`、`RUN`、`READ_CNT` | 2 |
| 1 | FC、BMM：加 bias、requantize，輸出 int8 | `SET_BIAS`、`SET_QM`、`SET_QO`、`RUN_Q8` | 12、22 |
| 2 | residual ADD + LayerNorm | `LN_SET`、`LN_RUN`、`LN_RD_SUM`、`LN_SET_MEAN`、`LN_SET_RS`、`LN_RD_Q` | 14、25 |
| 4 | attention 的 softmax | `SM_SET`、`SM_LOAD`、`SM_RUN` | 21 |
| 8 | prefetch 下一個 A tile、FC 跳過 0 | `SET_PF`、`SP_CAP`、`RUN_SP` | 23、27 |

另外 CPU 多一條 CUSTOM-1 指令，一次 clean 或 inval 一整段 D-cache（第 24 節）。

### 想看什麼，去哪一節

| 想看 | 章節 |
|---|---|
| 單次 RUN 的限制、資料格式 | 3、4 |
| FC、BMM 的 hardware（`gemm_engine`） | 17–20、22、23 |
| Requantize 的 hardware | 12 |
| LayerNorm 的 hardware（`ln_engine`） | 14、25 |
| Softmax 的 hardware（`softmax_engine`） | 21 |
| 跳過 0、custom memory layout | 27 |
| AXI burst、90 MHz 的 timing | 26 |
| Driver、cache coherence | 6、7、24 |
| Software 的優化 | 10、13、16 |
| 自訂模型 | 15 |
| TFLM 改了哪些檔案、`Prepare` 多做的事 | 9、11 |
| 測試方式 | 8，各節的「驗證」 |

---

## 1. 概覽：v1 到 v2 改了什麼

v1 一次 RUN 只算一個 token 的一小塊 GEMV tile，一筆 inference 要 941,081 次 RUN。上板 profiling 顯示 FC 平均每次 RUN 約 2,970 cycles（含 software），其中一半以上是 CPU 在打包 A/B、送 CUSTOM-0、`cbo`、加總 K 段。v2 把一次 RUN 擴大成「一塊 A × N 個 token」：

| | v1 | v2 |
|---|---|---|
| 一次 RUN | M ≤ 252 列 × K ≤ 254 × 1 個向量 | M ≤ 256 列 × K ≤ 2048 × N 個向量 |
| A、B 的格式 | software 打包：A 一個 word 放 4 列，B 一個 word 放 1 個元素 | TFLM 原本的 row-major，不用打包 |
| K > 254 | 切段，software 加總 | K 一次做完 |
| Zero-point offset | software 用 row sum 摺疊 | hardware 在乘之前加上去 |
| C | `int32[M]` | `int32[N][ldc]`，和 TFLM 輸出的排列一樣 |
| 每筆 inference 的 RUN 數 | 941,081 | 517 |

v2 一開始的 bias 和 requantize 由 software 做，Opt 3 起改由 NPU 做（第 12 節）。

### 檔案

| 檔案 | 內容 |
|---|---|
| `project/npu_cmd.h` | 指令編碼、status、限制、呼叫 NPU 的 wrapper |
| `project/npu_api.h` / `npu_api.cc` | `npu_fc_int8`、`npu_bmm_int8`：tiling、padded 複製、cbo、requantize、統計 |
| `project/fast_math.h` | bit-exact、不用分支的 `MultiplyByQuantizedMultiplier` |
| `project/fast_ops.h` / `fast_ops.cc` | NPU 以外的 int8 CPU op 快速版：ADD、SUB、MUL、SQUARED_DIFFERENCE、SOFTMAX、MEAN |
| `project/fusion.h` / `fusion.cc` | 把 LayerNorm 和 attention 裡連續的 int8 op 合成一次掃描、讓 Q/K/V 的 FC 直接寫出 TRANSPOSE 後的排列，結果 bit-exact（第 13 節） |
| `project/npu_emu.cc` | bit-exact C model，`-DNPU_SW_EMU` 時取代 hardware |
| `project/platform_test.cc` | 板子選單 `a`：CPU load/store 和 NPU v2 自我測試 |
| `project_tests/npu_model_test.cc` | host 端測 C model 本身，包含 RUN_Q8（第 12 節）和 LayerNorm（第 14 節） |
| `project_tests/host_test.cc` | host 端測 patch 後的 TFLM kernel → `npu_api.cc` → C model，對照原本的 reference 迴圈 |
| `project_tests/fast_ops_test.cc` | host 端測 `fast_ops.cc`，對照沒改過的 TFLM reference kernel |
| `project_tests/q8_example_test.cc` | FC/BMM 用 RUN_Q8 的範例流程，對照 TFLM reference 迴圈 |
| `project_tests/run_host_test.sh` | 編譯並執行上面四個測試，另外跑 ASan/UBSan 和 20 個故意放錯的 mutant |

---

## 2. CFU 指令

呼叫方式不變：`rd = cfu_raw_op(funct3, funct7, rs1, rs2)`。這一節的指令 funct7 送 0；funct7 = 1 是 Opt 3 的指令，見第 12 節；funct7 = 2 是 Opt 5 的 LayerNorm 指令，見第 14 節；funct7 = 4 是 v3 Opt E 的 softmax 指令，見第 21 節；funct7 = 8 是 v3 Opt G 的 `SET_PF`（第 23 節）和 v3 Opt K 的 `SP_CAP`、`RUN_SP`（第 27 節）。

| funct3 | 名稱 | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `SET_A` | A tile 第 0 列的 byte address | – | 0 |
| 1 | `SET_B` | 第 0 個向量的 byte address | – | 0 |
| 2 | `SET_C` | `C[0][0]` 的 byte address | – | 0 |
| 3 | `SET_MK` | M（列數） | K（深度） | 0 |
| 4 | `RUN` | – | – | status |
| 5 | `SET_NL` | N（向量數） | ldc（C 的 row stride，單位 word） | 0 |
| 6 | `SET_OFS` | a_off（signed） | b_off（signed） | 0 |
| 7 | `READ_CNT` | counter 編號 | – | counter 的值 |

- **SET_\***：和 v1 一樣只存進 register，順序不限，RUN 之後值保留。所以同一個 FC 切成好幾塊 tile 時，`SET_NL`、`SET_OFS` 其實只要送一次。
- **RUN 是 blocking**：N 個向量的 C 都寫回、收到最後一個 write response 才返回。
- `NPU_IF_VERSION` = 2。v1 的 packed 格式不保留。

| status | 意義 |
|---|---|
| 0 `NPU_STATUS_OK` | 成功 |
| 1 `NPU_STATUS_AXI_ERR` | AXI 回應錯誤，或 burst 長度不符 |
| 2 `NPU_STATUS_PARAM_ERR` | 違反第 3 節的限制。不會發任何 AXI request，C 不會被改到 |

v1 的參數錯誤也回 1。v2 分開成 2，debug 時比較好查；software 只要看是不是 0。

### 2.1 Phase cycle counter（`READ_CNT`）

NPU 裡有 4 個 32-bit counter，分別記 NPU 花在每個 phase 的 cycle 數，用來看一次 RUN 的時間花在哪裡，也用來分開每一項 optimization 的效果（例如加 lane 應該只有 COMPUTE 會變少）。

| rs1 | 名稱 | 記的是 |
|---|---|---|
| 0 | `NPU_CNT_LOAD_A` | 把 A tile 讀進 NPU，每次 RUN 一次 |
| 1 | `NPU_CNT_LOAD_B` | 讀一個 B 向量，每次 RUN N 次 |
| 2 | `NPU_CNT_COMPUTE` | 一個 B 向量和 M 列 A 做內積 |
| 3 | `NPU_CNT_WRITE_C` | 把一個向量的 M 個結果寫回 C |
| 其他 | – | 讀到 0，rs1 用完整 32 bits 判斷 |

- **一直累加**：每個 counter 只在 NPU 處於那個 phase 時加 1，所有 RUN 一直加上去。只有 board reset 會清成 0，`SET_*`、`RUN`、`READ_CNT` 都不會清。
- **不算在內的 cycle**：每次 RUN 開頭的參數檢查和結尾回傳 status 的幾個 cycle。回傳 `PARAM_ERR` 的 RUN 不會進任何 phase，counter 不變。AXI error 的 RUN 記到回傳 status 為止（v3 出錯後要等還在進行的讀寫結束，見第 17 節）。
- **v3 之後**：讀 B、算、寫 C 會重疊，LOAD_B 和 WRITE_C 改成記「沒在算、在等 B」和「沒在算、在等寫回」的 cycle，見 17.5。表格裡的說明是 v2 的意思。
- **讀的時機**：RUN 是 blocking，CPU 只會在兩次 RUN 之間讀到 counter，讀的時候值不會變。`READ_CNT` 不影響 `SET_*` 存的值。
- **會繞回去**：65 MHz 下 2³² cycles 大約 66 秒。要在每個 op（例如一次 `npu_fc_int8`）前後各讀一次，用 `uint32_t` 相減，再加進 `uint64_t` 的總數。不要整筆 inference 只讀頭尾。

```c
static uint64_t g_fc_cnt[NPU_NUM_CNT];

npu_cnt_t t0, t1;
npu_read_cnts(&t0);
// ... 一次 FC 呼叫的所有 RUN ...
npu_read_cnts(&t1);
for (int i = 0; i < NPU_NUM_CNT; ++i) g_fc_cnt[i] += (uint32_t)(t1.c[i] - t0.c[i]);
```

C model 沒有 clock，每次成功的 RUN 加上 RTL 的理想 cycle 數，讓 host 上也能測累加的程式：

| counter | 每次 RUN 加 |
|---|---|
| LOAD_A | M × K4 / 4（一個 cycle 一個 32-bit AXI beat） |
| LOAD_B | N × K4 / 4 |
| COMPUTE | N × M × ceil(K / P)（P 個 lane 一個 cycle 做一步） |
| WRITE_C | N × M |

P 是 hardware 的 lane 數，C model 用 `-DNPU_EMU_P=` 指定，預設 32。實際 hardware 還會多 AXI latency 和每個向量幾個 cycle 的 pipeline 延遲。RTL simulation 裡 BERT 的 tile（N = 125）比理想值多 1~6%。實際的數字以上板量到的為準。v3 Opt C 起 FC 的 tile 一次算兩列（第 19 節），hardware 的 COMPUTE 約是這個理想值的一半，C model 的理想值沒有跟著改。

---

## 3. 單次 RUN 的限制

K4 = K 往上取到 4 的倍數。每個值都用完整 32 bits 比較，例如 M = 0x80000001 不會被當成 1。

| 限制 | 值 | 原因 |
|---|---|---|
| M | 1 ~ 256 | 每個向量的 M 個 C 先暫存在 NPU 裡再 burst 寫回 |
| K | 1 ~ 2048 | B buffer 2 KB，BERT 最大的 K 是 2048 |
| M × ceil(K / 128) | ≤ 1024 | A buffer 128 KB，P = 128 時一列佔 ceil(K / 128) 個 entry，一共 1024 個。v3 Opt D 之前是 M × K4 ≤ 65536（第 20 節） |
| N | 1 ~ 4096 | counter 寬度，BERT 最多用到 125 |
| ldc | M ~ 4096 | C 一列至少要放得下 M 個結果 |
| a_off、b_off | -128 ~ 128 | TFLM 的 offset 是 `-zero_point`，範圍 [-127, 128]，加上 int8 之後還是 9-bit signed |
| 對齊 | A、B、C 的 address 都是 word 對齊 | |
| B 和 C | N 個 B 向量的範圍和 C 寫到的範圍不能重疊 | v3 寫回 token t 時可能還在讀 t + 1、t + 2 的 B（第 17 節），hardware 不檢查 |

AXI burst 的切法由 hardware 決定，software 不用管。

---

## 4. 資料格式

### A：M × K，signed int8，row-major，row stride = K4 bytes

```
A[m][k] 在 address  A_base + m*K4 + k
```

### B：N 個向量，每個 K 個 signed int8，row stride = K4 bytes

```
B[n][k] 在 address  B_base + n*K4 + k
```

- K 是 4 的倍數時（BERT 的 FC：K = 512、2048），K4 = K，**直接把 TFLM 的 filter / input 指標交給 NPU**，不用複製。
- K 不是 4 的倍數時（BERT 的 BMM context：K = 125），software 要先把 A 和 B 複製成 stride = K4 的版本。每列最後 K4 − K 個 bytes 的內容**不影響結果**，hardware 會把 k ≥ K 的部分遮掉。不能只靠補 0，因為加上 offset 之後 (0 + a_off)(0 + b_off) 不是 0。
- hardware 會讀到每列完整的 K4 bytes，所以 buffer 要涵蓋到最後一列的第 K4 個 byte。

### C：int32，row stride = ldc words

```
C[n][m] 在 address  C_base + (n*ldc + m)*4,   0 ≤ m < M,  0 ≤ n < N
```

- 只會寫 m < M 的位置，同一列 m ≥ M 的 words 不會被改到。
- 一個 FC 的 M 比 tile 大時，每次 RUN 把 `C_base` 往後移 m0 個 words，`ldc` 填整個 FC 的 M，結果就會拼成完整的 `[N][M]` 矩陣。
- 這個排列和 TFLM 的輸出一樣：FC 是 `output[b*M + m]`，BMM 是 `out[j*lhs_rows + i]`。

### BMM 的轉置

和 v1 一樣，micro kernel 已經把需要轉置的運算元放進 scratch buffer，reference `BatchMatMul` 裡兩個運算元的 K 維都是連續的：lhs `[rows][K]` 當 A，rhs `[cols][K]` 當 B。

---

## 5. RUN 的語意與量化分工

### Hardware 做的事

```
for n in 0..N-1:
  for m in 0..M-1:
    C[n][m] = Σ_{k=0}^{K-1} (A[m][k] + a_off) × (B[n][k] + b_off)      // int32
```

不會溢位：|(A + a_off)(B + b_off)| ≤ 256 × 256，K ≤ 2048，所以 |C| ≤ 2²⁷。

### Software 做的事

這是 `RUN` 的分工，`RUN_Q8` 連這一步也在 NPU 做（第 12 節）。C 就是 TFLM reference 內層迴圈的 `acc`，software 只剩：

```
out = clamp( MultiplyByQuantizedMultiplier(C[n][m] + bias[m], multiplier, shift) + output_offset,
             act_min, act_max )
```

| | FC | BMM |
|---|---|---|
| A | filter `[M][K]` | lhs `[rows][K]` |
| B | input `[batches][K]` | rhs `[cols][K]` |
| N | batches | rhs_cols |
| ldc | M | lhs_rows |
| a_off | `weights_offset` | `weights_offset` |
| b_off | `input_offset` | `input_offset` |
| bias | 有（可能是 nullptr） | 無 |

v1 的 `g_term`（A 的列和）、`pack_B_sum`（B 的和）、`K × a_off × b_off` 都不用算了。

---

## 6. Cache coherence

和 v1 一樣由 software 用 Zicbom 負責，cache line 32 bytes。

| 時機 | 動作 | 範圍 |
|---|---|---|
| 每次呼叫一開始 | `cbo.clean` | A 的 M × K4 bytes（FC 是 filter tensor 本身） |
| 每次呼叫一開始 | `cbo.clean` | B 的 N × K4 bytes（FC 是 input tensor 本身） |
| 所有 RUN 結束後 | `cbo.inval` | 整個 C 矩陣 |

- `cbo.clean` 只把 dirty line 寫回，不會丟資料，所以 A、B 的範圍不用對齊 cache line。
- `cbo.inval` 會丟掉整條 line，所以 C 一定要是 software 自己的 static buffer，對齊 32 bytes、大小是 32 bytes 的倍數。
- 複製出來的 padded A/B 寫完之後也要 `cbo.clean`。

---

## 7. 軟體流程（`npu_api.cc`）

### 7.1 Tiling

只切 M，K 不切；N 通常一次做完：

```
K4 = round_up(K, 4)
Mc = min(M, 256, floor(1024 / ceil(K / 128)))       每次 RUN 的列數（NPU_A_MAX_ROWS(K)）
Nc = min(N, 4096, floor(g_C 的 words / M))           一個 N chunk 的向量數
     B 要複製時再 min(Nc, floor(g_Bpad 的 bytes / K4))
```

| 層 | M × K | Mc | 一次呼叫幾次 RUN | 每筆 inference |
|---|---|---|---|---|
| FC Q/K/V/O | 512 × 512 | 256 | 2 | 4 × 2 × 8 = 64 |
| FC FFN up | 2048 × 512 | 256 | 8 | 64 |
| FC FFN down | 512 × 2048 | 64 | 8 | 64 |
| Pooler / classifier | 512 × 512、2 × 512 | 256、2 | 2、1 | 3 |
| BMM scores | 125 × 64 | 125 | 1 | 64 |
| BMM context | 64 × 125 | 64 | 1 | 64 |
| 合計 | | | | 323 |

BERT 的形狀都是一個 N chunk。`host_test.cc` 會檢查每種形狀的 RUN 數和這張表一樣。v3 Opt D 之前 A 的上限是 64 KB，Mc 是 128、128、32，每筆 inference 517 次 RUN。

### 7.2 一次呼叫的流程

```
npu_fc_int8 / npu_bmm_int8:
  1. 檢查：1 ≤ K ≤ 2048、1 ≤ M ≤ 4096、N ≥ 1、offset 在 [-128, 128]，不符合就 return false
  2. copy_a = K % 4 != 0 或 A 沒有 word 對齊；copy_b 同理看 B
     不用複製的直接用 TFLM 的指標，先 cbo.clean 整個 A（M × K4）/ B（N × K4）
     （在 .rodata 裡的常數 filter 只有第一次用到時 clean，見第 7.5 節）
  3. SET_OFS(a_off, b_off)
  4. 每個 N chunk（n0, nc）：
       copy_b → 把 nc 個向量複製到 g_Bpad（stride K4），cbo.clean
       SET_B、SET_NL(nc, M)
       每個 M tile（m0, mc）：
         copy_a → 把 mc 列複製到 g_Apad（stride K4），cbo.clean
         SET_A、SET_C(g_C + m0)、SET_MK(mc, K)、RUN；非 0 → return false
       cbo.inval g_C 的 nc × M words
       out[(n0 + n)*M + m] = requant(g_C[n*M + m] + bias[m])
```

- 回傳 false 時，patch 後的 kernel 跑原本的 reference 迴圈（第 9 節）。`npu_fc_int8` / `npu_bmm_int8` 的 signature 和 v1 一樣，`tflm_patches/` 沒改。
- A 是一個 tile 一個 tile 複製，所以 g_Apad 只要一個 tile 的大小（128 KB），M 再大都可以。N 分好幾個 chunk 又要複製 A 時，A 會被重複複製，BERT 不會遇到。
- pad bytes（每列 K..K4-1）不會清 0，hardware 會遮掉。

### 7.3 靜態 buffer（`.bss`，在 DDR）

| buffer | 大小 | 用途 |
|---|---|---|
| `g_C` | 2¹⁸ int32 = 1 MB | 一個 N chunk 的 int32 結果 `[nc][M]`，夠放 FFN up 的 125 × 2048 |
| `g_Apad` | 128 KB | 一個 A tile 的 stride-K4 複本（v3 Opt D 之前是 64 KB） |
| `g_Bpad` | 256 KB | 一個 N chunk 的 stride-K4 複本，夠放 125 × 2048 |

都對齊 32 bytes、大小是 32 bytes 的倍數。v1 的 `g_A`（約 1 MB）、`g_B`、`g_acc`、`g_term` 都拿掉了。

### 7.4 統計（`npu_stats`）

`npu_stats.fc`、`npu_stats.bmm` 各一份，`npu_print_stats()` 印出：

```
[NPU] fc  calls=.. fallbacks=.. runs=.. errors=.. copies_a=.. copies_b=..
[NPU] fc  cycles=.. run=.. requant=.. clean_lines=.. inval_lines=..
[NPU] fc  phase load_a=.. load_b=.. compute=.. write_c=..
```

| 欄位 | 意義 |
|---|---|
| `calls` / `fallbacks` | 呼叫次數、回傳 false（走 reference）的次數 |
| `runs` / `errors` | RUN 次數、回傳非 0 的次數 |
| `copies_a` / `copies_b` | 有幾次呼叫需要把 A / B 複製成 stride K4 |
| `cycles` | 整個呼叫的 mcycle |
| `run` | 其中停在 RUN 上的 mcycle |
| `requant` | 其中 bias + requantize 的 mcycle；剩下的是檢查、複製和 cbo |
| `clean_lines` / `inval_lines` | 送出的 `cbo.clean` / `cbo.inval` 個數 |
| `phase` | 每次呼叫前後 `READ_CNT` 的差，加總成 64 bits（第 2.1 節） |

host 上 mcycle 讀到 0，`phase` 是 C model 的理想值。

### 7.5 Software 端的優化

每筆 inference，NPU 以外 software 要做的事大約是：requantize 6.1M 個輸出（FC 4.6M、BMM 1.5M）、`cbo.clean` 約 0.93M 條 line、`cbo.inval` 約 0.77M 條、BMM context 的 padded 複製約 1.5 MB。requantize 是最大的一塊，其次是 cbo。

**Requantize（`npu_requantize`）**：和 TFLM 的 `MultiplyByQuantizedMultiplier`（double rounding 版本，`TFLITE_SINGLE_ROUNDING` 沒開）bit-exact，但不用分支：

- multiplier ≥ 0 時（TFLM 的 DCHECK 保證），gemmlowp 的 `SaturatingRoundingDoublingHighMul` 剛好等於 `floor((x × mult + 2³⁰) / 2³¹)`：乘積 ≥ 0 時它加 2³⁰ 再截斷，乘積 < 0 時加 1 − 2³⁰ 再往 0 截斷，兩種都化成同一個 floor；它唯一會飽和的 x = mult = INT32_MIN 需要 mult < 0。所以不用判斷正負，也不用檢查 overflow。
- `RoundingDivideByPOT` 的 mask、threshold 每次呼叫算一次。
- clamp 用一次 unsigned 比較，只有超出範圍時才分兩邊。
- 迴圈依「有沒有 bias」「shift 是否 > 0」分成 4 個版本，展開 4 次。
- multiplier < 0 或 shift 超出 [-31, 31] 這種 TFLM 不會給的參數，直接呼叫 TFLM 的函式。

rv32im `-O3` 編出來，每個輸出從約 30 道指令（還有一個看正負號、猜不準的分支）降到約 22 道，每筆 inference 少大約 5,000 萬道指令。`host_test` 拿 210 萬組（acc 的各種邊界值、multiplier、shift −31~10、不同 clamp 範圍）和 TFLM 逐一比對。

**常數 filter 不 clean**：FC 的 filter、bias 在 model 的 `.rodata` 裡。firmware 是用 JTAG-to-AXI 直接寫進 DDR（`sw/upload.py`，不經過 CPU cache），`.rodata` 就在載入的位置使用（crt0 不搬），CPU 也不會寫，所以 cache 裡不會有它的 dirty line，`clean_operand` 遇到 `.rodata` 的範圍直接跳過。最早的版本每筆 clean，後來改成只在第一筆 clean（13.11），14.11 起連第一筆也不 clean，約 786k 個 `cbo.clean`。activation（arena 裡的 input、BMM 的兩個運算元）每次都 clean。只在板子上（`__riscv`）生效，host 上沒有 `_srodata`，cbo 本來就是空的。

**沒做的**：

- BMM context 的 padded 複製用 newlib 的 `memcpy`，來源沒對齊時是逐 byte 複製。每筆 inference 約 1.5 MB，估計最多省 5M 道指令，要做快得處理越界讀取，先不做。
- 讀 g_C 前的 `cbo.inval` 和之後的 cache miss（每筆 inference 約 24 MB）是 C 經過 DDR 一定要付的，software 這邊省不掉。

---

## 8. 測試

### 8.1 Host 端（不需要板子）

```bash
cd Platform/sw
bash project_tests/run_host_test.sh          # -v 印出每一個 case
NPU_EMU_P=4 bash project_tests/run_host_test.sh   # 看 P = 4 的理想 cycle
```

- **`npu_model_test`（C model 本身）**：K % 4 的每一種情況，而且 pad bytes 放亂數，確認有遮掉；ldc > M 時 C 列與列之間的 words 不會被改到；最壞情況 (-256)² × 2048 = 2²⁷；每個限制的邊界兩側，不合法時回 status 2 而且 C 完全沒被改到；`READ_CNT` 的理想值、兩次 RUN 會累加、`PARAM_ERR` 不改 counter、未知編號讀到 0。
- **`host_test` 的 requantize 測試**：`npu_requantize` 對照 TFLM 的 `MultiplyByQuantizedMultiplier`，210 萬組，包含 INT32_MIN/MAX、±2^k±1、multiplier 0 / 1 / 2³⁰ / INT32_MAX、shift −31~10、shift > 0、不同 clamp 範圍、multiplier < 0（走 TFLM 函式）。
- **`host_test`（patch 後的 TFLM kernel → `npu_api.cc` → C model）**：輸出每個 byte 都和原本的 reference 迴圈比對，同時從 `npu_stats` 檢查 RUN 數、複製次數、fallback：
  - BERT 的 5 種 FC 和 2 種 BMM（RUN 數和第 7.1 節一樣，合計 517；只有 BMM context 會複製）
  - BMM broadcast
  - K = 1~2048（每種 K % 4、Mc 的邊界）× M = 1~1000 的組合
  - input / filter 沒有 word 對齊（複製後仍然走 NPU）
  - N 分成多個 chunk（g_Bpad 放不下、g_C 放不下兩種）
  - fallback：K > 2048、M > 4096、offset 超出 [-128, 128]
- **`npu_model_test` 的 RUN_Q8**、**`q8_example_test`**：見第 12.7 節。
- **目前結果**（2026-12-11，合進 Opt 3 之後）：model test 469 / 469（其中 RUN_Q8 411 個）、host test 737 / 737、q8 example 371 / 371 通過，ASan/UBSan 沒有錯誤，12 種 C model mutant 都會被抓到（RUN_Q8 的 5 種裡，ldc 當成 words 那個是寫出 buffer 直接 crash）。
- 測試也印出每筆 inference 的理想 NPU cycle 數（只有 RUN 的時間，不含 software 的 `cbo`、複製和 requantize）：

| phase | FC，P = 4 | BMM，P = 4 | FC，P = 32 | BMM，P = 32 |
|---|---|---|---|---|
| LOAD_A | 6,357,248 | 259,072 | 6,357,248 | 259,072 |
| LOAD_B | 12,288,640 | 384,000 | 12,288,640 | 384,000 |
| COMPUTE | 786,497,792 | 32,384,000 | 98,312,224 | 4,048,000 |
| WRITE_C | 4,608,514 | 1,512,000 | 4,608,514 | 1,512,000 |
| 合計 | 809,752,194 | 34,539,072 | 121,566,626 | 6,203,072 |

對照 v1 上板量到的 FC + BMM 是 2.96G cycles（含 software，見 repo 根目錄的 `BASELINE_LAB2.md`）。

整個 BERT 在 host 上跑（`project_tests/host_model`，見那裡的 README）：

```bash
make -C project_tests/host_model -j4 HOST_DEFINES=-DNPU_SW_EMU=1
make -C project_tests/host_model golden
```

每次 invoke 會在 stderr 印出 calls、fallbacks、runs、errors 和 copies。第一次要編整個 TFLM，WSL 記憶體不多時 `-j` 不要開太大。

### 8.2 上板

1. **只驗證軟體**（不用 hardware）：`project.mk` 加 `APP_DEFINES += -DNPU_SW_EMU`，只跑一筆測試輸入，確認 golden PASS。C model 跑在 CPU 上，會很慢。
2. **NPU 自我測試**：拿掉 `-DNPU_SW_EMU`，選單 `a`。除了 CPU load/store，還會跑 4 個 RUN（K % 4 ≠ 0 且 ldc > M、FC 大小、a_off ≠ b_off、2²⁷ 最壞情況）對照 CPU 算的結果，加上 `PARAM_ERR` 不會改 C 和 counter、`READ_CNT` 讀兩次一樣、未知編號讀到 0。每個 RUN 也印出 mcycle 和 4 個 phase counter 的差。
3. **跑模型**：`make prog && make run`，跑完 5 筆 golden test。
4. **確認 NPU 路徑有效、看時間花在哪**：選單 `p` 會在 per-op profile 前印出 `npu_print_stats()`。`fallbacks` 和 `errors` 都要是 0。**交作業前**不要讓評分用的路徑印這些。

---

## 9. TFLM 修改點與編譯選項

`tflm_patches/` 和 v1 一樣，沒有改：

- `reference/batch_matmul.h`：`batch_matmul::NpuSlice<T>` 一般版本回傳 false，`int8_t` 特化版呼叫 `npu_bmm_int8`。成功就跳過原本的 j / i / k 迴圈，broadcast 仍由原本的外層迴圈處理。
- `reference/integer_ops/fully_connected.h`：int8 `FullyConnected` 算完 `batches / output_depth / accum_depth` 之後呼叫 `npu_fc_int8`，成功就 `return`。

`Prepare` 裡多做的事（目前版本）。都在原本的 TFLM `Prepare` 之後做，只看模型，不看輸入：

- `ADD`、`SUB`、`MUL`、`SQUARED_DIFFERENCE`、`RSQRT`、`MEAN`、`SOFTMAX`：把算好的量化參數（offset、multiplier、shift、activation 範圍）登記給 `fusion.cc`（`aaml_fusion_register_*`，第 13.3 節）。
- `TANH`（`tflm_patches/tensorflow/lite/micro/kernels/tanh.cc`）：用原本的 `reference_integer_ops::Tanh` 和同一組參數，把 256 種 int8 輸入各算一次存成表，`Eval` 只查表，所以對任何輸入都和 reference 一樣。
- `FULLY_CONNECTED`：filter 是常數 int8、zero point 是 0，而且輸入 zero point 是 −128 時，用 `npu_sp_pack`（`npu_api.cc`）建一份轉置的 filter（第 27.5 節）。
- 沒有預先排列其他權重，沒有多建 tensor，`BATCH_MATMUL` 的 `Prepare` 沒有改。
- 融合計畫（哪些 op 合在一起，包含第 16 節的常數分數檢查）在第一次 `Eval` 才建，時間算在第一次 inference 裡。

在 `project.mk` 用 `APP_DEFINES += ...` 設定，只會影響 `app/`、`project/` 的程式：

| 選項 | 作用 | 交作業時 |
|---|---|---|
| `-DNPU_SW_EMU` | NPU 指令改跑 `npu_emu.cc` 的 C model，同時檢查每次 RUN 是否違反限制 | **一定要拿掉** |
| `-DNPU_EMU_P=4` | C model 的 lane 數，只影響理想 COMPUTE counter（預設 32） | 無關 |
| `-DNPU_HW_COHERENCE` | 跳過 cbo 指令（hardware 自己做 coherence 時才用） | 看 hardware 設計 |
| `USE_SOFTWARE_CFU=1` | 軟體 CFU 不懂 NPU 指令，所以會自動改用 C model | 不要用 |

---

## 10. NPU 以外的 CPU op 優化（`fast_ops.cc`）

### 10.1 為什麼要做

Lab 2 baseline 上板量到，FC 和 BMM 以外的 op 每筆 inference 就要 3.42G cycles（`BASELINE_LAB2.md`）：LayerNorm 1.58G、Softmax 0.95G、attention score 的 MUL / ADD mask / ADD 0.68G、residual ADD 0.15G。v2 NPU 把 FC + BMM 壓到約 0.3G 之後，這些 op 佔了總時間的九成左右，排名主要看它們。

原因是 TFLM 的 int8 reference kernel 很慢：broadcast 版本每個元素都算兩次 4-D index，每個元素呼叫好幾次有分支的 `MultiplyByQuantizedMultiplier`，Softmax 每個元素算兩次 fixed-point `exp`，MEAN 用通用的 `Reduce` 每個元素算多維 index。

作業規定可以改「和這個 model 有關的 TFLM operation 檔」，所以照 FC / BMM 的做法：`tflm_patches/` 裡的 micro kernel 先呼叫 `fast_ops.cc`，不支援的情況回傳 false，跑原本的 reference。

### 10.2 改了哪些檔

| `tflm_patches/tensorflow/lite/micro/kernels/` | 呼叫 | 取代的 reference |
|---|---|---|
| `add.cc` | `fast_add_int8` | `reference_integer_ops::Add` / `BroadcastAdd4DSlow` |
| `sub.cc` | `fast_sub_int8` | `reference_ops::Sub` / `BroadcastQuantSubSlow` |
| `mul_common.cc` | `fast_mul_int8` | `reference_integer_ops::Mul` / `BroadcastMul4DSlow` |
| `squared_difference.cc` | `fast_squared_difference_int8` | `ElementWise` / `BroadcastBinaryFunction4DSlow` + `SquaredDifference` |
| `softmax.cc` | `fast_softmax_int8` | `reference_ops::Softmax<int8_t, int8_t>` |
| `reduce_common.cc` | `fast_mean_int8` | `QuantizedMeanOrSum`（MEAN，只 reduce 最後一維時） |

每個檔都是從原本的 TFLM 複製過來，只在 int8 的地方多 8～12 行。reference header 一個都沒改。`project.mk` 加 `APP_DEFINES += -DAAML_NO_FAST_OPS` 可以全部關掉，比較用。

### 10.3 為什麼結果一模一樣

全部 bit-exact，不靠 0.01% 的容忍度：

- **ADD / SUB / SQUARED_DIFFERENCE**：reference 每個元素先把兩個輸入各自縮放（`s1` 只跟 x 有關、`s2` 只跟 y 有關），再相加 / 相減 / 相減平方，最後 requantize。`s1`、`s2` 改成查 256 格的表，表用 TFLM 自己的函式建；最後一次 requantize 用 `fast_math.h`。有一邊是純量時（例如 `+ 3.9e-9`），整個 op 只跟另一邊的 int8 有關，直接查一張 256 格的 int8 表，表全部用 TFLM 的函式算。
- **MUL**：`(x + off1)(y + off2)` 之後的 requantize 用 `fast_math.h`；broadcast 改成一次處理最後一維的一整段，不用每個元素算 4-D index。純量那邊一樣查表。
- **SOFTMAX**：每個元素用到的只有 `d = max − x`，只有 0～255 共 256 種。`exp_on_negative_values` 和它的 `Rescale<12>` 用同樣的 gemmlowp 呼叫建表，每列的倒數用 TFLM 的 `GetReciprocal`，最後 `scale × exp` 是兩個非負數的 `SaturatingRoundingDoublingHighMul`，用 `fast_math.h`。
- **MEAN**：int32 加總順序不影響結果；每個輸出的 float 運算照抄 `QuantizedMeanOrSum`。
- `fast_math.h` 的推導見檔頭（和第 7.5 節相同）。

### 10.4 測試

`project_tests/fast_ops_test.cc`（`run_host_test.sh` 會跑）拿**沒改過的** TFLM reference 函式當標準答案，參數照各 kernel 的 Prepare 算：

- BERT 每一種被取代的 op：從 `bert_medium_int8.tflite` 讀出的 shape 和 scale / zero point（例如 `[1,8,125,125] + [1,1,1,125]`、`[1,125,1] × [512]`、Softmax 的 input scale 39.3），各跑 3 次隨機輸入。
- 4,000 個隨機的二元 op：rank 0～4、各種 broadcast、scale 1e-5～50、有無 ReLU。
- 600 個隨機的 Softmax / MEAN。
- rank 5 要回傳 false、輸出不動。

目前 4,664 / 4,664 通過，每個輸出 byte 都一樣，ASan/UBSan 沒有錯誤。

### 10.5 效果

依 rv32im 編出來的內層迴圈估計（每個元素：ADD / SUB / SQUARED_DIFFERENCE 約 30 道指令、MUL 約 25、Softmax 約 35、MEAN 約 4、純量查表約 5）：

| | baseline（上板量測） | 估計 |
|---|---|---|
| LayerNorm（17 組） | 1.58G | 約 0.19G |
| Softmax（8 個） | 0.95G | 約 0.04G |
| attention score 的 MUL / ADD / ADD | 0.68G | 約 0.04G |
| residual ADD | 0.15G | 約 0.03G |

這張表只算指令數，不含 cache miss。上板後，FC 和 BMM 以外的 op 從 3.42G 降到 0.619G（`OPTIMIZATION_LOG.md` 的 Opt 2）。

---

## 11. 實作說明

- **FC 改的檔案**：BERT 的 int8 FC 走 `reference/integer_ops/fully_connected.h`（`reference/fully_connected.h` 只有 float / uint8），所以 NPU 的呼叫加在前者。
- **對齊**：FC 的 filter、input tensor 都是 word 對齊，直接交給 NPU，不用複製。上板時 `npu_stats` 的 `copies_a`、`copies_b` 都是 0。
- **RUN 是 blocking**：CPU 停在 CUSTOM-0，等 NPU 做完才繼續。
- **Requantize**：在 CPU 上做時，每個輸出 FC 約 43、BMM 約 36 cycles，一筆 inference 共 0.253G，所以 Opt 3 把它搬進 NPU（第 12 節）。

---

## 12. Opt 3：Requantize 在 NPU 做（funct7 = 1）

> 2026-12-11 定案，hardware 端提出。上板量到 CPU requantize 每筆 inference 0.253G，是 NPU RUN（0.137G）的 1.84 倍，所以把 bias、requantize 和 int8 寫回都搬進 NPU。funct7 = 0 的指令（第 2–6 節）完全不變，現在的 `npu_api.cc` 和選單 `a` 的自我測試不用改。RTL 在 `hw-v2`，simulation 通過，完整 SoC post-route WNS = +0.142 ns（tag `opt3`）。driver 已改成用 RUN_Q8（第 12.8 節），上板五筆 golden 都 PASS（第 13.8 節）。

### 12.1 指令

NPU 只看 funct7 的 bit 0，software 送 0 或 1。funct7 = 1 時，funct3 = 0、1、2、4 換成下面的意思；funct3 = 3、5、6、7 和 funct7 = 0 一樣，所以 `SET_A/B/C/MK/NL/OFS` 兩種 RUN 共用。

| funct3 | 名稱（funct7 = 1） | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `SET_BIAS` | `bias[0]` 的 byte address（int32 陣列），0 表示沒有 bias | bias 的索引（v3 Opt F，第 22 節）：0 = `bias[m]`，1 = `bias[n]` | 0 |
| 1 | `SET_QM` | `output_multiplier` | `output_shift`（signed） | 0 |
| 2 | `SET_QO` | `output_offset`（signed） | `[15:0]` = `act_min`、`[31:16]` = `act_max`，各是 16-bit signed | 0 |
| 4 | `RUN_Q8` | – | – | status |

- `npu_cmd.h` 的 wrapper：`npu_set_bias(p)`、`npu_set_qm(mult, shift)`、`npu_set_qo(ofs, act_min, act_max)`、`npu_run_q8()`。`SET_QO` 的 rs2 由 `npu_qo_rs2()` 組。
- 和其他 `SET_*` 一樣只存進 register，RUN 之後保留。所以同一個 FC 的好幾塊 tile，`SET_QM`、`SET_QO` 只要送一次；`SET_BIAS` 每塊 tile 要換成 `bias + m0`。
- `NPU_IF_VERSION` = 3。

### 12.2 RUN_Q8 的語意

```
for n in 0..N-1:
  for m in 0..M-1:
    acc = Σ_{k<K} (A[m][k] + a_off) × (B[n][k] + b_off)                  // 和 RUN 一樣
    x   = acc + (bias_addr != 0 ? bias[m] : 0)                            // int32，溢位時 wrap
    y   = MultiplyByQuantizedMultiplier(x, output_multiplier, output_shift)
          + output_offset                                                 // int32，溢位時 wrap
    y   = min(max(y, act_min), act_max)
    *(int8_t*)(C_base + n*ldc + m) = y                                    // ldc 的單位是 byte
```

- `MultiplyByQuantizedMultiplier` 是 TFLM 沒開 `TFLITE_SINGLE_ROUNDING` 的版本：先 `SaturatingRoundingDoublingHighMul`（乘積加 2³⁰ 再取高 32 bits），再 `RoundingDivideByPOT`（右移 −shift 位，round half away from zero）。兩次 rounding 和一次算到底的結果不一定一樣，hardware 照 TFLM 的兩步做。
- 和 FC/BMM 的 TFLM reference 迴圈每個 byte 都一樣，所以 RUN_Q8 的輸出可以直接當 TFLM 的 output tensor。

### 12.3 RUN_Q8 的限制

M、K、M × K4、N、a_off、b_off 和第 3 節一樣，下面是 RUN_Q8 不一樣或多出來的：

| 限制 | 值 | 原因 |
|---|---|---|
| ldc | M ~ 4096，單位是 byte | 一列至少要放得下 M 個 int8 |
| 對齊 | A、B word 對齊；C 可以是任何 byte；bias word 對齊（或是 0） | C 用 `WSTRB` 寫 byte，BMM QKᵀ 一列 125 bytes |
| `output_multiplier` | 0 ~ 2³¹ − 1 | TFLM 給的都是 0 或 [2³⁰, 2³¹) |
| `output_shift` | −31 ~ 0 | 只做右移。BERT 全部是 −14 ~ −4 |
| `output_offset` | −128 ~ 127 | int8 的 zero point |
| `act_min`、`act_max` | −128 ~ 127，而且 `act_min ≤ act_max` | |

違反任何一個就回 status 2，和 RUN 一樣不發 AXI request、C 不會被改到。`output_shift > 0` 這類 RUN_Q8 不收的參數，software 改用 funct7 = 0 的 RUN 加 CPU requantize。

### 12.4 寫回

- 只會寫 `C_base + n·ldc + m`（m < M）這些 bytes。同一個 word 裡的其他 bytes 用 `WSTRB` 遮掉，不會被改到，所以列和列之間、C 的前後都可以放別的資料。
- 每個 token 寫 ⌈((C_base + n·ldc) mod 4 + M) / 4⌉ 個 words，WRITE_C 的 beats 大約是 RUN 的 1/4。
- 有 bias 時，RUN 一開始先讀 M 個 int32（算在 `LOAD_A` 的 counter 裡），之後每個 token 共用。

### 12.5 Cache coherence

RUN_Q8 直接寫 TFLM arena 裡的 output tensor，不再是 software 自己的 static `g_C`，所以規則和第 6 節不一樣：

| 時機 | 動作 | 範圍 |
|---|---|---|
| 一個 op 的第一次 RUN 之前 | `cbo.clean` | output 區域的第一條和最後一條 line（可能和別的 tensor 共用） |
| 一個 op 的第一次 RUN 之前 | `cbo.inval` | output 區域裡完整的 line（arena 重複使用，這些 line 可能還是 dirty） |
| 這個 op 最後一次 RUN 之後 | `cbo.inval` | output 區域的第一條和最後一條 line（14.11 起；中間的 line 在 RUN 之前已經 inval，CPU 沒碰過，dcache 也沒有 prefetch，所以還是 invalid）。出錯，或 RUN 之間 CPU 複製 A、B 的來源和 output 重疊時，照舊 inval 每一條 line |
| 每次呼叫一開始 | `cbo.clean` | A、B，和第 6 節一樣；`.rodata` 裡的 filter、bias 不用 clean（7.5 節） |

- output 區域是 `[C_base, C_base + (N−1)·ldc + M)`，FC 就是整個 output tensor。
- 第一條和最後一條 line 要先 clean 再 inval：inval 會丟掉整條 line，如果裡面有別的 tensor 還沒寫回的資料就會不見。
- 中間完整的 line 在 RUN 之前就要 inval：如果留著 dirty line，之後被換出去時會把 NPU 寫好的結果蓋掉。
- 從第一次 RUN 到最後的 `cbo.inval` 之間，CPU 不能讀寫 output 區域。
- BERT 每筆 inference 的 output 約 6.1 MB，也就是約 19 萬條 line，兩次合計約 38 萬次 `cbo`；現在是 `g_C` 的 76.5 萬次 `cbo.inval`。

### 12.6 `npu_api.cc` 怎麼接

FC 和 BMM 都走 `matrix_times_vectors(A, bias, M, K, B, N, out, q)`，`out[n·M + m]`。改成 RUN_Q8 時：

| | 現在（RUN） | RUN_Q8 |
|---|---|---|
| `npu_set_c` | `g_C + m0` | `out + n0·M + m0` |
| ldc（`npu_set_nl`） | M（words） | M（bytes） |
| bias | `npu_requantize` 加 | `npu_set_bias(bias ? bias + m0 : nullptr)`，BMM 送 0 |
| 量化參數 | `npu_requantize` 用 | 每次呼叫送一次 `npu_set_qm`、`npu_set_qo`，BMM 的 act 是 −128、127 |
| RUN | `npu_run()` | `npu_run_q8()` |
| 每個 chunk 之後 | `cbo.inval` `g_C`，`npu_requantize` | 不用 |
| Nc | 受 `NPU_C_WORDS / M` 限制 | 只剩 `NPU_MAX_N` 和 `g_Bpad` 的限制 |

- 呼叫的頭尾照第 12.5 節處理 output 的 cache line。
- 參數不在第 12.3 節的範圍內時，照舊走 RUN + `npu_requantize`。BERT 的 op 都在範圍內。
- K % 4 ≠ 0 的 padded 複製（BMM context）照舊。
- `project_tests/q8_example_test.cc` 的 `example_matrix_times_vectors` 是同樣的結構，有 RUN_Q8 和 fallback 兩條路，可以照著改。改完之後 `host_test` 會用 C model 檢查真正的 driver。

### 12.7 C model 與測試

- `npu_emu_run_q8()` 照第 12.2 節寫，requantize 是依定義重寫的，沒有呼叫 TFLM。`npu_model_test` 拿它和 TFLM 自己的 `MultiplyByQuantizedMultiplier` 比：K % 4 的每種情況 × C 起點的 4 種 byte 位置、BERT 的 7 種形狀（QKᵀ 一列 125 bytes、classifier 2 bytes、ldc = 1）、300 組隨機形狀和參數、shift = −31 ~ 0 每一個、mult = 0 和 2³¹ − 1、bias 讓 acc wrap、`act_min = act_max`。每個 byte 都比，列和列之間、C 前後的 bytes 不能被改。
- 第 12.3 節每個限制的兩側都測，不合法時 C 完全沒被改到、counter 不變。
- `q8_example_test` 先用 RUN_Q8、再用 RUN 各跑一次 BERT 的形狀，邊界組合隨機選其中一種，`output_shift = 1` 時自動改用 RUN。
- 故意放進 C model 的 RUN_Q8 錯誤有 5 種：只做一次 rounding、忽略 bias、不 clamp 直接轉成 int8、ldc 當成 words、shift = 1 也收。
- RTL（`Platform/hw`，`bash tb/run_v2_sim.sh`）：`NPU_tb` 跑完 111 個 RUN_Q8 的 C model case 每個 byte 都一樣，25 個不合法的回 status 2；另外 tb 自己照 gemmlowp 寫 reference，測 C 的 4 種 byte 位置、跨 4 KiB、M = 256 從 byte 3 開始、每一種 shift、AXI 錯誤，以及 RUN_Q8 和 RUN 交錯。`requant_unit_tb` 單獨測 590,400 筆。
- 理想 cycle 數（P = 32，只算 RUN）：FC 從 121,566,626 降到 118,147,617，BMM 從 6,203,072 降到 5,075,072。主要省的是 WRITE_C（FC 4,608,514 → 1,152,129、BMM 1,512,000 → 384,000）；LOAD_A 多了讀 bias 的 37,376。省最多的 CPU requantize 不在這張表裡。

### 12.8 driver 實作狀態（`npu_api.cc`）

照第 12.3、12.5、12.6 節改好，host 上用 C model 驗證過：

- `matrix_times_vectors` 先用 `q8_ok()` 檢查第 12.3 節的量化參數。合格就走 RUN_Q8，不合格（例如 `output_shift > 0`）就走原本的 RUN + `npu_requantize`。shape、offset 的檢查兩條路共用，不合格時整個 op 交回 TFLM reference。
- RUN_Q8 的 tile：`npu_set_c(out + n0·M + m0)`、`npu_set_bias(bias + m0)`（BMM 送 0）。`SET_QM`、`SET_QO`、`SET_OFS` 每次呼叫送一次。Nc 不再受 `g_C` 限制，BERT 每個 op 都是一個 chunk。
- Cache：`out_prepare()` 在第一次 RUN 前 clean 頭尾不完整的 line、inval 中間完整的 line；最後一次 RUN 之後（出錯時也一樣）inval 整個 output。bias 在 `.rodata`，和 filter 一樣只 clean 第一次。
- bias 沒有 word 對齊時直接交回 TFLM reference。TFLM 的 int32 bias 一定對齊，這只是防呆。
- `npu_stats` 多了 `q8_runs`，`runs` 仍然是 RUN 和 RUN_Q8 的總數。全域變數 `npu_use_q8`（預設 `true`）設成 `false` 會一律走 RUN，方便上板比較。

測試（`bash project_tests/run_host_test.sh`）：

- `host_test` 764 / 764：
  - BERT 的形狀 RUN_Q8 和 RUN 各跑一次，理想 cycle 數分別等於第 12.7 節和第 7.1 節的值。
  - 邊界組合隨機用 RUN_Q8 或 RUN；隨機參數有 `output_shift = +1`（要走 RUN）和 ReLU 類的 act 範圍。
  - output 隨機從 4 種 byte 位置開始，前後放 guard bytes，檢查沒被寫到。
  - 直接呼叫 driver 測第 12.3 節每個限制的兩側，確認走對的路，結果 bit-exact。
- `run_host_test.sh` 修正：以前接 `grep` 的測試失敗、ASan 失敗都不會讓 script 回傳錯誤，現在會。
- 整個 BERT（`make -C project_tests/host_model golden`，`HOST_DEFINES=-DNPU_SW_EMU=1`）：5 / 5 PASS，每次 inference 517 次 RUN 全部是 RUN_Q8，沒有 fallback。logits 和 RUN 版本每個 bit 都一樣。
- rv32im `-O3` 編譯沒有警告。

上板要確認：選單 `p` 的 FC/BMM cycles（`requant=` 應該是 0），以及 `inval_lines` 約 38 萬（第 12.5 節）。

---

## 13. 融合連續的 int8 op（`fusion.cc`）

### 13.1 為什麼要做

Opt 3 上板的 per-op profile（sample 0，787M cycles）裡，NPU 以外的 element-wise op 佔了大半：每組 LayerNorm 約 20M（17 組約 340M），attention 的 MUL → ADD → ADD → SOFTMAX 每層約 20M（8 層約 160M）。每個 op 各掃一次 [125, 512] 或 [8, 125, 125] 的 tensor，每個元素 35–65 cycles，比指令數多很多：中間結果 64–125 KB，D-cache 放不下，每個 op 都要從 DDR 讀一次、寫一次。

### 13.2 融合哪些

| 名稱 | op（BERT 的第一層） | 個數 | 第一個 op 做什麼 |
|---|---|---|---|
| LN_TAIL | `MUL(rs, γ)` #12 → `MUL(x, ·)` #13、`MUL(mean, ·)` #14 → `SUB(β, ·)` #15 → `ADD` #16 | 17 | 逐列分幾個 pass 算到 #16 的輸出（見下面） |
| SQD_MEAN | `SQUARED_DIFFERENCE(x, mean)` #8 → `MEAN` #9 | 17 | 每種 mean 值建一張 256 格的表（列依 mean 分組，同 mean 的列共用），直接加總，不寫 [125, 512] 的中間結果 |
| ATTN | `MUL(s, k1)` #24 → `ADD(·, mask)` #25 → `ADD(·, k2)` #26 → `SOFTMAX` #27 | 8 | 純量和 mask 合成「每種 mask 值一張 int8 表」，查表後直接做 Softmax |
| FC_HEADS | `FULLY_CONNECTED` #20 → `RESHAPE [1,125,8,64]` #21 → `TRANSPOSE [0,2,1,3]` #22 | 24 | NPU 把每個 head 的 64 欄直接寫到 TRANSPOSE 輸出裡該 head 的位置（`npu_fc_int8_heads`，見 13.9） |
| BMM_OUT | `BATCH_MATMUL` #31 → `TRANSPOSE [0,2,1,3]` #32 → `RESHAPE [1,125,512]` #33 | 8 | NPU 把每個 head 的 [125][64] 以列間距 512 直接寫進 RESHAPE 輸出（`npu_bmm_int8_kn_batch`，見 13.10） |

每次 inference 共 74 組，跳過 173 個 op。

LN_TAIL 第一版每個元素做 5 次 requantize（一個大迴圈），上板反而比不融合慢（每組 17.5M）：5 組 OutQ 參數放不進暫存器，迴圈裡一直 spill。現在的寫法（每組約 10.3M）：

- `m12 = MUL(rs, γ[c])` 只和這列的 rs 有關：每種 rs 值算一列存起來，同樣 rs 的列直接用。
- `#14 → SUB 的輸入` 只和 m12 的值與這列的 mean 有關：每列對 m12 實際出現的範圍建一張表。
- `p[c] = ADD 的 scaled s15`：每列算一次（rs、mean 和上一列一樣就沿用）。
- 最後一個 pass 每個元素只剩 `#13` 和 `#16` 兩次 requantize。
- 每個 pass 各自一個小迴圈，只帶自己的參數；shift 方向用 template 參數。

### 13.3 怎麼接進 TFLM

- FC_HEADS 不走登記：`fully_connected.cc` 的 int8 Eval 先呼叫 `aaml_fusion_fc()`，帶著它本來要用的 `FullyConnectedParams`；`reshape.cc`、`transpose.cc` 的 int8 Eval 一開始呼叫 `aaml_fusion_eval()`，FC 寫好了就跳過。BMM_OUT 同樣：`batch_matmul.cc` 問 `aaml_fusion_bmm_target()` 要寫到哪裡，寫完呼叫 `aaml_fusion_bmm_done()`。
- 每個 patched kernel（`add.cc`、`sub.cc`、`mul_common.cc`、`squared_difference.cc`、`softmax.cc`、`reduce_common.cc`）在 Prepare 最後把 Eval 會用的參數登記給 `fusion.cc`（`aaml_fusion_register_*`），所以融合用的就是 TFLM 自己算的 multiplier、shift、offset，不用重算。
- 每個 kernel 的 int8 Eval 一開始呼叫 `aaml_fusion_eval()`：
  - 是某組的第一個 op：算完整組，寫出最後一個 op 的輸出，回傳 true。
  - 是某組後面的 op：第一個 op 這次有融合就直接回傳 true（不做事），否則照常算。
  - 不屬於任何組：回傳 false，照常算。
- 計算圖從 `g_model` 讀（和 interpreter 跑的是同一份 flatbuffer）。第一次 Eval 時找出可以融合的組，op 用 output tensor 的 index 對應。

### 13.4 為什麼安全、為什麼結果一樣

- **順序**：TFLM 照 model 裡的順序跑 op。一組的 op 必須連續，所以從第一個到最後一個 op 之間不會有別的 op 執行。
- **中間結果**：每個中間 tensor 只能被同一組的 op 用到，而且不是 graph output，所以不寫它們不會影響別人。
- **提早寫輸出**：memory planner 只可能讓最後輸出的 buffer 和「生命在這組裡結束」的 tensor 重疊，也就是這組自己的輸入和中間結果。中間結果不寫；每列一個值的輸入（rs、mean、mask）先複製到 stack；整個 tensor 的輸入一次讀一列到 local buffer 再寫輸出那一列，依兩者位址決定往前或往後走（和 memmove 一樣）。
- **數值**：每一步的 int8 rounding 都照 reference kernel：每個輸入的 scaled 值用 TFLM 自己的函式建 256 格的表，`MultiplyByQuantizedMultiplier` 用 `fast_math.h`（bit-exact，見第 7.5 節），只在 `fast_mbqm_init` 接受的參數範圍用；MEAN 的浮點部分照抄 `QuantizedMeanOrSum`（`fast_mean_quantize`）。
- 找組時任何條件不符（op 不連續、shape、型別、參數範圍、mask 超過 16 種值……）就不融合，照原本一個一個算。
- 小的全域變數放在同一個 struct：單獨的 int、bool 會進 `.sbss`，板子開機不會清零（`crt0` 只清 `.bss`、`.bss.*`、COMMON）。2026-12-20 起 `main()` 的第一行會把 `.sbss` 也清成 0。

### 13.5 測試

- `make -C project_tests/host_model golden`（`HOST_DEFINES=-DNPU_SW_EMU=1`）：5 / 5 PASS，logits 和不融合時每個 bit 都一樣；stderr 的 `fusion:` 一行顯示 74 組、173 個 op 被跳過。
- 和不融合的版本（`-DAAML_NO_FUSION`）比 400 筆隨機輸入（`compare_random.sh`）：logits 全部相同。
- 逐個 op 的 dump（`fusion_diff.py`）：358 個 op 裡 185 個輸出每個 byte 都一樣；不一樣的 173 個剛好是被跳過的中間結果（MUL 59、SUB 17、SQD 17、ADD 16、FULLY_CONNECTED 24、RESHAPE 24、BATCH_MATMUL 8、TRANSPOSE 8），每組的輸出（17 個 MEAN、17 個 ADD、8 個 SOFTMAX、24 個 TRANSPOSE、8 個 RESHAPE）都一樣。
- `host_test`：`npu_fc_int8_heads` 和原始 FC 迴圈 + 換排列比對（BERT 的 [125,512]×[512,512] H=64、要複製 A/B 的、H 比 A tile 大的、不能用的情況）；`npu_bmm_int8_kn` / `_kn_batch` 和直接的迴圈比對（BERT #31、K 不是 4 的倍數、列間距、輸出蓋在輸入上的三種位置），782 / 782。
- `run_host_test.sh` 照舊全部通過（`fast_ops` 拆出 `fast_softmax_rows`、`fast_mean_quantize`）。

### 13.6 開關

- `APP_DEFINES += -DAAML_NO_FUSION`（`project.mk`）：整個關掉。`-DAAML_NO_FAST_OPS` 也會關掉融合。
- 全域變數 `aaml_fusion_enabled = false`：執行時關掉，op 照常一個一個算。
- `aaml_fusion_stats`：找到幾組、這次融合幾組、跳過幾個 op。

### 13.7 同一批的其他 CPU 優化

- **Softmax 每列查表**（`fast_softmax_rows`）：輸出只和 `d = max − x` 有關。一列裡要乘的 d 個數（`min(max − min + 1, ncut)`，`ncut` 以後的 d 輸出都是 −128）比列寬少時，每個 d 算一次存成表再查。ATTN 每組從 10.8M 降到約 9.4M。
- **TRANSPOSE 整塊複製**（`tflm_patches/.../transpose.cc` → `fast_transpose_int8`）：最後幾維位置不變（`perm[i] == i`）而且合起來至少 8 byte 時，一次 `memcpy` 一整塊；BERT 的 perm 都是 `[0, 2, 1, 3]`，一塊 64 byte。其他情況、或輸入輸出重疊時照舊用 reference。`fast_ops_test` 有 306 筆和 `reference_ops::Transpose` 的比對（rank 1–5、隨機 perm）。
- 試過但沒有留下：SQD_MEAN 每列只對 x 實際出現的範圍建表。多掃一次找 min/max 的時間比省下的多（43.3M → 48.6M），已還原。

注意：`project_tests/host_model` 的 `make build` 不會重新套 `tflm_patches`（`prepare-src` 要在 `Platform/sw` 下帶 `TFLM_MODEL_ENABLED=1` 跑，或先跑一次板子的 `make sw_build`）。改了 patch 之後 host 驗證前要先套，否則測到的是舊的 kernel。

### 13.8 上板結果

bitstream 是 Opt 3（`out.bit`，WNS +0.142 ns），5 筆 public golden 全部 PASS，每筆 cycles 取 5 筆平均：

| 版本 | cycles / inference | 和 Opt 3 比 |
|---|---|---|
| Opt 3 RUN_Q8（不融合） | 782.55M | — |
| + 融合（LN_TAIL 第一版） | 720.8M | −7.9% |
| + LN_TAIL 改成逐列 pass | 580.3M | −25.8% |
| + Softmax 每列查表 | 567.0M | −27.5% |
| + TRANSPOSE 整塊複製 | 542.5M | −30.7% |
| + FC_HEADS、SQD_MEAN 依 mean 共用表 | 513.7M | −34.4% |
| + BMM #31 不轉置 V、BMM_OUT | 503.9M | −35.6% |
| + FC 權重只 clean 一次、ATTN 機率直接交給 BMM、V 4×4 區塊轉置 | 487.4M | −37.7% |
| + residual ADD 用 2D 表（13.12） | 469.4M | −40.0% |
| + 自訂模型：最後一層只算 token 0（15） | 424.0M | −45.8% |
| Opt 4 + Opt 5 bitstream，residual ADD + LayerNorm 在 NPU（14.9） | 167.5M | −78.6% |
| + 每列 MEAN 改用整數算（14.10） | 158.0M | −79.8% |
| + 刪掉權重 clean、多餘的 inval、LN 重疊備份（14.11） | **153.1M** | **−80.4%** |

BMM_OUT 那一版各型別的 cycles（sample 0 的 profile，507.3M；最新一版見 13.11）：

| op | 個數 | cycles | 說明 |
|---|---|---|---|
| MUL | 60 | 220.1M | 幾乎都是 LN_TAIL（17 × 約 10.3M）和 ATTN（8 × 約 8–9M）的第一個 op |
| FULLY_CONNECTED | 50 | 141.4M | NPU；FC_HEADS 的 24 個每個多約 0.12M（見 13.9） |
| ADD | 67 | 67.2M | 大多是 residual add（16 × 約 4M） |
| SQUARED_DIFFERENCE | 17 | 31.7M | SQD_MEAN（共用表前 43.1M） |
| BATCH_MATMUL | 16 | 30.3M | #23（Q·Kᵀ）8 × 0.55M；#31（機率 × V）8 × 3.2M，大多是複製（見 13.10） |
| MEAN | 34 | 12.9M | LayerNorm 第一個 MEAN（17 × 0.75M），SQD_MEAN 的 MEAN 只剩約 1.4k |
| TRANSPOSE / RESHAPE | 32 / 33 | 44k / 39k | 32 個 TRANSPOSE 和 32 個 RESHAPE 都跳過（原本合計 43.4M） |

5 筆 public golden 總時間（65 MHz）：Opt 3 約 60.2 s → 38.8 s（BMM_OUT）→ 37.5 s（13.11）→ 36.1 s（13.12）→ 32.6 s（15）→ 12.9 s（14.9，Opt 5 bitstream）→ 12.2 s（14.10）→ 11.8 s（14.11）。

### 13.9 FC 直接寫出 TRANSPOSE 後的排列（FC_HEADS）

每層的 Q、K、V 都是 `FC [125,512] → RESHAPE [1,125,8,64] → TRANSPOSE [0,2,1,3] → [1,8,125,64]`。值完全不變，只是位置：FC 輸出第 n 列第 m 欄最後在 `out[(m/64)*125*64 + n*64 + m%64]`。

- `npu_fc_int8_heads()`（`npu_api.cc`）：`matrix_times_vectors` 多一個 `head` 參數。每次 RUN_Q8 的 C 位址設成該 head 區塊裡的位置，ldc = 64 byte。一次 RUN 不能跨兩個 head，所以 A tile 的列數取整除 64 的值（K = 512 時從 128 列變 64 列，每個 FC 的 RUN 從 4 次變 8 次，約多 0.12M）。只用 RUN_Q8；不能用時回 false，不做 CPU fallback。
- cache 規則不變（第 12.5 節）：輸出整段 `[out, out + N*M)` 照樣在第一次 RUN 前 `out_prepare`、最後 inval。
- `fusion.cc`：
  - 找組時檢查 RESHAPE 第一維是 1、perm 常數是 `[0, 2, 1, 3]`、`Hn × H == M`，FC 輸出和 RESHAPE 輸出只被下一個 op 用到。
  - 執行時：TRANSPOSE 輸出的位址在 FC 執行時就固定了。planner 只可能讓它和「生命在這組結束」的 tensor 重疊，也就是 FC 的輸入（這個 FC 是它最後一個使用者時，例如 V）和 FC、RESHAPE 的輸出。後兩者不寫；FC 輸入是 NPU 正在讀的，所以執行時檢查兩段位址，有重疊就不融合。
  - NPU 出錯（可能已寫了一部分）就回 false：FC 照常寫自己的輸出，RESHAPE、TRANSPOSE 照常跑，把 TRANSPOSE 輸出整個重寫。
- 反方向（attention 輸出 BMM #31 → TRANSPOSE #32 → RESHAPE #33）見 13.10。

### 13.10 attention 輸出：BMM #31 不轉置 V，直接寫出 RESHAPE 後的排列（BMM_OUT）

`BMM #31` 是 機率 [8,125,125] × V [8,125,64]（`adj_y = false`）。原本的流程：

1. TFLM 的 `TransposeRowsColumns` 先用通用的 `reference_ops::Transpose` 把整個 V 轉成 [8,64,125]（約 1M）。
2. 每個 head 的 V 轉置和機率的 K = 125 不是 4 的倍數，NPU 路徑再各複製成列寬 128。
3. 輸出 [8,125,64] 再經 `TRANSPOSE #32`、`RESHAPE #33` 搬成 [125,512]（約 0.8M）。

現在（`tflm_patches/.../batch_matmul.cc` → `npu_bmm_int8_kn_batch`）：

- int8、`adj_x = adj_y = false`、batch 維度一樣時，不呼叫 `TransposeRowsColumns`。`build_yt` 直接從 V 轉置寫進 `g_Apad`（列寬 K4），第 1、2 步合成一次複製；機率照舊複製進 `g_Bpad`。
- `matrix_times_vectors` 多了 `padded`（A / B 已經是列寬 K4，不用再複製）和 `ldo`（輸出列間距，只用 RUN_Q8）。
- BMM_OUT（`fusion.cc`）：圖上是 BMM → TRANSPOSE [0,2,1,3] → RESHAPE [..., N, Hn·H] 時，`aaml_fusion_bmm_target()` 給出 RESHAPE 輸出的位址，第 b 個 head 寫到 `out + b·64`、列間距 512。TRANSPOSE 和 RESHAPE 跳過。
- **輸出和輸入重疊**：memory planner 把 RESHAPE 輸出放在機率的同一段記憶體（這個 BMM 是機率的最後一個使用者；實際位址：輸出從機率的第 63488 byte 開始）。所以 `stage_all`：第一次 RUN 前先把 8 個 head 的機率全部複製到 `g_Bpad`（128 KB）、V 轉置全部寫到 `g_Apad`（64 KB），之後 NPU 只讀這兩份。放不下就什麼都不寫、回 false，照原本流程跑。
  - cache：複製時經過 cache 讀，CPU 剛寫的（dirty）機率也讀得到；之後 `out_prepare` 把輸出範圍裡的整行 inval，丟掉的只是已經複製走的舊輸入。
  - NPU 中途出錯時原本的輸入可能已經被蓋掉，不能退回原本流程：改用 CPU 從 `g_Apad` / `g_Bpad` 把剩下的 head 算完（TFLM 的 `MultiplyByQuantizedMultiplier`，結果一樣）。
- 板子：BMM #31 從 3.72M 降到 3.23M，TRANSPOSE #32 + RESHAPE #33 從 0.79M 降到約 2.5k，每層合計省約 1.3M。BMM #31 剩下的大多是 `build_yt`（逐 byte、跳著 64 byte 讀）和機率的複製，NPU 計算只占一小部分。

### 13.11 FC 權重只 clean 一次、ATTN → BMM 直接交接、V 區塊轉置

- **FC 權重只 clean 一次**：`NPU_CLEAN_ONCE_SLOTS` 從 64 改成 160。模型有 50 個 FC，權重 + bias 共 100 段，原本 64 格放不下，後面的 FC 每次 inference 都要重新 clean。第一次 inference（profile）看不出差別，效果在後面的 inference。
- **ATTN 機率直接交給 BMM #31**（`fusion.cc` 的 `g_staged`）：ATTN 組的輸出只給 BATCH_MATMUL 當 input0 時（`to_bmm`），softmax 直接把每列寫進 `g_staged`，列寬 K4 = 128，就是 NPU 要的排列。BMM 用 `aaml_fusion_staged_input()` 拿到後，`npu_bmm_int8_kn_batch(..., x_staged)` 不用再把 125 KB 的機率複製進 `g_Bpad`，只做 clean。BMM 沒有用到（不符合條件、NPU 失敗）時，`aaml_fusion_staged_release(..., false)` 把資料複製回原本的 tensor，再走原本流程。
- **`build_yt` 改成 4×4 區塊轉置**：每次讀 4 列各 4 byte（word），在暫存器裡轉置後寫 4 個 word，剩下的尾巴逐 byte。
- 板子（5 筆全部 PASS）：平均 487.4M（485.1M / 481.7M / 486.6M / 489.9M / 493.5M），5 筆合計 37.49 s。BMM #31 每層 3.23M → 1.39M，BATCH_MATMUL 合計 30.3M → 15.5M；ATTN 第一個 op 每層 8.09M → 8.30M（改寫成列寬 128）。
- profile（sample 0，494.5M）：MUL 221.9M、FC 141.5M、ADD 67.3M、SQD 31.7M、BMM 15.5M、MEAN 12.9M、RSQRT 1.7M。
- 測試：host_test 785/785（新增 staged 的 BMM 測試）、host model golden 5/5、和不融合版本 400 筆隨機輸入結果一樣、`fusion_diff.py 181` PASS；強制走 release(false) 的路徑也 golden PASS。

### 13.12 residual ADD 用 2D 表（`fast_ops.cc` 的 `pair_lut_apply`）

16 個 residual ADD（FC 輸出 + 上一個 LayerNorm 輸出，[125,512]）原本每個約 3.6–4.2M。原本已經用 256 格表處理兩個輸入的縮放，每個元素只剩 1 次 MBQM。

- **觀察**（host dump，sample 1、3）：FC 那一邊只有 3–43 種值，LN 那一邊幾乎是全部 256 種。
- **做法**：輸出只由 (a, b) 兩個 int8 決定，所以整個 op 可以看成一張 256×256 的 int8 表。
  - 種類少的那一邊當列（row），每一列第一次用到時才算 256 格。每一格都用原本逐元素路徑的算式（t1、t2、combine、out8），所以結果完全一樣。
  - 用前 512 個元素各算有幾種值，種類少的那一邊當列。兩邊都超過 64 種就不用表。
  - 最多建 n/1024 列（每個 ADD 最多算 n/4 格）。超過時，已經寫好的元素照用，剩下的改走原本的逐元素路徑。
  - 只在兩個輸入元素數相同（沒有 broadcast）時使用。
- **為什麼只讀一遍**：第一版先掃一遍兩個輸入取值域、再查表，板子上幾乎沒變快（ADD 合計 67.3M → 62.5M，ADD #6 反而 4.2M → 5.2M）。從 profile 回推，一個 cache line miss 約 175 cycles；先掃一遍會讓 128 KB 的輸入從 DDR 讀兩次，多出來的 miss 抵掉了省下的計算。改成只讀一遍、需要時才建列。
- **板子**（5 筆全部 PASS）：平均 469.4M（466.9M / 463.3M / 468.3M / 472.1M / 476.2M），5 筆合計 36.10 s。ADD 合計 67.3M → 48.6M，residual ADD 每個約 2.8M，其中約一半是 cache miss。
- **測試**：
  - `fast_ops_test` 5280/5280。新增 2D 表的測試：BERT 的值域、只能建 4 列的邊界、列數用完中途改走逐元素路徑、窄的一邊在 input 2、SUB / SQD 隨機，並用 `fast_pair_lut_uses()` 確認走的路徑。
  - host model golden 5/5，每次 invoke 用表 16–17 次。
  - 和不融合版本比對 400 筆隨機輸入，結果完全一樣。

## 14. Opt 5：residual ADD 和 LayerNorm 在 NPU 做（funct7 = 2）

> 2026-12-13，hardware 端提出。Opt 4 上板的 per-op profile（sample 0，416.95M）裡，LayerNorm 相關的 op 合計 251.5M，佔 60%：LN_TAIL 155.56M、residual ADD 49.14M、SQD_MEAN 31.78M、第一個 MEAN 12.78M、eps 的 ADD 加 RSQRT 2.28M。每個 LayerNorm 前面都是一個 residual ADD，它的輸出只給這個 LayerNorm 用，所以兩個一起做。MEAN 最後一步用 float（`QuantizedMeanOrSum`），RSQRT 一列只算一次，這兩步留在 CPU。funct7 = 0、1 的指令完全不變。RTL 在 `hw-v2`，simulation 通過，完整 SoC post-route WNS = +0.151 ns（`OPTIMIZATION_LOG.md` 的 Opt 5）；driver 和上板結果見 14.9。

### 14.1 指令

funct7 的 bit 1 = 1 時是 LayerNorm 的指令，bit 0 不看，software 送 2。funct3 = 7 不管 funct7 都是 `READ_CNT`。

| funct3 | 名稱（funct7 = 2） | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `LN_SET` | 參數編號（第 14.2 節） | 值 | 0 |
| 1 | `LN_RUN` | pass：1、2 或 3 | – | status |
| 2 | `LN_RD_SUM` | row（< 128，其他值回 0） | – | `S[row]`（int32） |
| 3 | `LN_SET_MEAN` | row（< 128，其他值忽略） | `[7:0]` = mean（int8） | 0 |
| 4 | `LN_SET_RS` | row（< 128，其他值忽略） | `[7:0]` = rs（int8） | 0 |
| 5 | `LN_RD_Q`（v3 Opt I，第 25 節） | row（< 128，其他值回 0） | – | `OK[row] << 8 \| Q[row]` |
| 6 | – | – | – | 0，不做事 |

- `npu_cmd.h` 的 wrapper：`npu_ln_set(idx, v)`、`npu_ln_set_ptr(idx, p)`、`npu_ln_run(pass)`、`npu_ln_rd_sum(row)`、`npu_ln_set_mean(row, v)`、`npu_ln_set_rs(row, v)`。
- 和其他 `SET_*` 一樣只存進 register，`LN_RUN` 之後保留，順序不限。同一個 LayerNorm 的三個 pass 只要送一次參數。
- `LN_RUN` 是 blocking，status 和第 2 節一樣：0 成功、1 AXI 錯誤、2 參數不合法（不發 AXI request，NPU 裡的 X、S 不變）。
- `NPU_IF_VERSION` = 4。

### 14.2 參數（`LN_SET` 的 rs1）

| idx | 內容 | 限制 |
|---|---|---|
| 0 `NPU_LN_IN1` | in1 的 byte address（R·C 個 int8） | word 對齊 |
| 1 `NPU_LN_IN2` | in2 的 byte address，只有 residual ADD 開著才讀 | ADD 開著時 word 對齊 |
| 2 `NPU_LN_OUT` | out 的 byte address（R·C 個 int8） | word 對齊 |
| 3 `NPU_LN_GAMMA` | γ（C 個 int8） | word 對齊 |
| 4 `NPU_LN_BETA` | β（C 個 int8） | word 對齊 |
| 5 `NPU_LN_ROWS` | R | 1 ~ 128 |
| 6 `NPU_LN_COLS` | C | 4 ~ 512，4 的倍數 |
| 7 `NPU_LN_FLAGS` | bit 0 = 1：pass 1 做 residual ADD（bit 1、2、[23:8] 見第 25 節） | 其他 bits 不看，送 0 |
| 8–15 | v3 Opt I 的 k、b（第 25 節） | – |
| `NPU_LN_Q(op, field)` = 16 + 16·op + field | 量化參數，見下面兩張表 | 見下表 |

其他 idx（field 9–15、≥ 128）忽略。v3 Opt I 之前 idx 8–15 也是忽略的。

| op | 名稱 | in1 | in2 | 對應 BERT 第一層 |
|---|---|---|---|---|
| 0 | `NPU_LN_OP_ADD` | in1 | in2 | residual ADD #35 |
| 1 | `NPU_LN_OP_SQD` | X | MEAN[r] | `SQUARED_DIFFERENCE` #37 |
| 2 | `NPU_LN_OP_MUL_A` | RS[r] | γ[c] | `MUL` #41（m12） |
| 3 | `NPU_LN_OP_MUL_B` | X | m12 | `MUL` #42（m13） |
| 4 | `NPU_LN_OP_MUL_C` | MEAN[r] | m12 | `MUL` #43（m14） |
| 5 | `NPU_LN_OP_SUB` | β[c] | m14 | `SUB` #44（s15） |
| 6 | `NPU_LN_OP_ADD_E` | m13 | s15 | `ADD` #45（LayerNorm 的輸出） |

| field | 內容（TFLM `ArithmeticParams` 的欄位） | 限制 |
|---|---|---|
| 0 `IN1_OFS` | `input1_offset`（= −zero point） | −128 ~ 128 |
| 1 `IN2_OFS` | `input2_offset` | −128 ~ 128 |
| 2 `OUT_OFS` | `output_offset` | −128 ~ 127 |
| 3、4 `IN1_MULT`、`IN1_SHIFT` | `input1_multiplier`、`input1_shift` | 0 ~ 2³¹ − 1、−31 ~ 0 |
| 5、6 `IN2_MULT`、`IN2_SHIFT` | `input2_multiplier`、`input2_shift` | 同上 |
| 7、8 `OUT_MULT`、`OUT_SHIFT` | `output_multiplier`、`output_shift` | 同上 |

- MUL 只用 field 0、1、2、7、8。
- 每個 field 在 `LN_SET` 時檢查，記下「最後一次 SET 的值合不合法」。不合法的值要等同一個 field 再 SET 一個合法的值才會清掉。
- activation 固定是 −128 ~ 127。TFLM 的 activation range 不是這個（例如 fused ReLU）的 op，driver 不能交給 NPU。
- op 的 in1、in2 指的是上表 NPU 這邊的資料來源。TFLM 的 op 如果兩個 input 順序相反，參數也要跟著交換填。ADD、MUL、SQD 交換兩個 input 結果一樣；SUB 不行，in1 一定是 β。BERT 的 17 個 LayerNorm 都是上表的順序（從 model 檔確認過）。

### 14.3 三個 pass 的語意

NPU 裡有一塊 X buffer（R·C 個 int8，最多 64 KB）、每列一個 int32 的 S，以及 CPU 寫的每列一個 int8 的 MEAN、RS。e = r·C + c。

```
pass 1：for e：X[e] = (flags & 1) ? ADD(in1[e], in2[e]) : in1[e]
        for r：S[r] = Σ_c X[r·C + c]
pass 2：for r：S[r] = Σ_c SQD(X[r·C + c], MEAN[r])                     X 不變
pass 3：m12 = MUL_A(RS[r], γ[c])
        m13 = MUL_B(X[e], m12)
        m14 = MUL_C(MEAN[r], m12)
        s15 = SUB(β[c], m14)
        X[e] = out[e] = ADD_E(m13, s15)
```

- 每個 op 都是 TFLM 的 int8 kernel：ADD、SUB 的 `left_shift` = 20，`SQUARED_DIFFERENCE` 的 `left_shift` = 7，MBQM 是兩次 rounding 的版本（和第 12.2 節一樣）。
- S 是 int8 輸出直接加總（沒有減 zero point），TFLM 的 MEAN 只用到這個和：CPU 用 `fast_mean_quantize(S, C, ...)` 就得到和 MEAN op 一樣的 int8 值。
- pass 3 會把 X 改成輸出。pass 3 出錯或要重做時，要從 pass 1 重來（MEAN、RS 還在，不用重送）。
- `LN_RD_SUM` 讀 row ≥ R 的值沒有意義（是之前留下的值）。
- in1、in2 在 pass 1 就讀完，γ、β 在 pass 3 一開始讀完，out 在 pass 3 最後才寫，所以 out 可以和 in1、in2 是同一塊 memory。
- 最後一個 LayerNorm 後面接 `STRIDED_SLICE` 只取 CLS 那一列，R 可以直接設 1。

### 14.4 Cache coherence

| 時機 | 動作 | 範圍 |
|---|---|---|
| pass 1 之前 | `cbo.clean` | in1、in2 的 R·C bytes（CPU 沒寫過的可以省） |
| — | — | γ、β 在 `.rodata`，和 FC 的 filter 一樣不用 clean |
| pass 3 之前 | `cbo.clean` + `cbo.inval` | out：頭尾不完整的 line 先 clean 再 inval，中間完整的 line inval（和第 12.5 節一樣） |
| pass 3 之後 | `cbo.inval` | out 頭尾不完整的 line（14.11 起；中間的 line 在 pass 3 之前已經 inval）。pass 3 出錯時 inval 每一條 line |

- pass 1 到 pass 3 之間 CPU 只讀寫 S、MEAN、RS（NPU 裡的 register），不碰 in1、in2、out。
- 從 pass 3 開始到最後的 `cbo.inval` 之間，CPU 不能讀寫 out。

### 14.5 driver 流程（`fusion.cc`）

一組融合從 residual ADD 開始到 LayerNorm 最後的 ADD（第一層是 #35–#45）。量化參數直接用 TFLM Prepare 登記給 `fusion.cc` 的值（第 13.3 節），不用重算。

```
LN_SET：in1、in2、out、γ、β、R、C、flags = 1、7 個 op × 9 個 field   // 每組送一次
clean in1、in2；第一次用時 clean γ、β
npu_ln_run(1)
for r：mean[r] = fast_mean_quantize(npu_ln_rd_sum(r), C, ...)          // 第一個 MEAN
       npu_ln_set_mean(r, mean[r])
npu_ln_run(2)
for r：var = fast_mean_quantize(npu_ln_rd_sum(r), C, ...)              // 第二個 MEAN
       rs[r] = RSQRT(ADD(var, eps))                                    // 和現在的 CPU 一樣
       npu_ln_set_rs(r, rs[r])
out 的頭尾 clean、中間 inval
npu_ln_run(3)
inval out
```

- 任何一步 status 不是 0，或參數不在第 14.2 節的範圍內，就整組交回原本的 CPU 路徑（`fusion.cc` 現在的 LN_TAIL、SQD_MEAN）。
- BERT 的 17 個 LayerNorm 前面都是 ADD（embedding 的 #6 和 16 個 residual ADD），這個 ADD 的輸出只給 LayerNorm 用，flags 都送 1。沒有 ADD 的 LayerNorm 用 flags = 0、in1 = LayerNorm 的輸入。
- 第 15 節的自訂模型一樣是 17 組 ADD 加 LayerNorm，每個 ADD 的輸出也只給 LayerNorm 用。差別是最後一層的兩組（ADD #330、#343，前面多一個 `STRIDED_SLICE`，所以 op 編號往後移 1）只有 1 列，送 R = 1。

### 14.6 Hardware（`ln_engine.v`）

- 一個 cycle 一個元素。pass 1：讀 in1 進 X（R·C/4 個 beats），ADD 開著時一邊讀 in2 一邊算；pass 2 沒有 AXI；pass 3：讀 γ、β（各 C/4 個 beats），算完再把 X 寫到 out（R·C/4 個 beats，一次最多 1024 words）。
- X buffer 是 4 個 byte lane 的 BRAM（各 16384 × 8）。同一個元素一定先讀後寫，所以可以原地更新。
- 運算：`ln_addsub.v`（ADD、SUB，3 個 MBQM）、`ln_sqd.v`（3 個 MBQM）、`ln_mul.v`（1 個 MBQM）、`ln_tail.v`（pass 3 的 5 個 op 串起來），MBQM 在 `ln_mbqm.v`。latency：pass 1 13、pass 2 14、pass 3 42 cycles。
- AXI master 和 gemm_engine 共用，NPU 接收 `RUN` 或 `LN_RUN` 時切換（兩個 engine 這時都 idle）。`LN_RUN` 不改 `READ_CNT` 的 counter。
- 完整 SoC post-route：`ln_engine` 用 4,134 LUT、3,221 FF、16 RAMB36（X buffer）、40 DSP，WNS = +0.151 ns，最慢的 path 都在 CPU。

### 14.7 Cycle 數

RTL simulation（memory model 每個 burst 3 cycles latency），R = 125、C = 512、ADD 開著：

| pass | cycles | 內容 |
|---|---|---|
| 1 | 80,498 | 讀 in1 16,000 words + 64,000 個元素（同時讀 in2） |
| 2 | 64,048 | 64,000 個元素 |
| 3 | 80,748 | 讀 γ、β 256 words + 64,000 個元素 + 寫 16,000 words |
| 合計 | 225,294 | |

- 目前推測：板子上 AXI 每個 burst 多約 50–60 cycles，每組約 24 萬 cycles，17 組約 4M；加上 CPU 每列的 MEAN、RSQRT、`LN_RD_SUM`、`LN_SET_*` 和 cbo，每筆 inference 從 251.5M 降到 10M 以下，總共約 175M。這是原本模型的估計；第 15 節的自訂模型最後一層的兩組只有 1 列，NPU 的部分變成約 15 組 × 24 萬 ≈ 3.6M。上板結果見 14.9。
- pass 1 讀 in1 和 pass 3 寫 out 都沒有和元素迴圈重疊，各約 16,000 cycles。之後需要再快時可以讓兩者重疊。

### 14.8 C model 與測試

- **C model**：`npu_emu.cc` 照第 14.1–14.3 節寫，運算依定義重寫，沒有呼叫 TFLM。
- **`npu_model_test`**：拿 C model 和 TFLM 自己的 kernel 比（`AddFunc`、`MulElementwise`、`SubElementwise`，`SQUARED_DIFFERENCE` 照抄 `squared_difference.cc`），S 和 out 的每個 byte 都比：BERT 的參數和大小（125 × 512 有無 ADD、R = 1、128 × 512）、120 組隨機參數和形狀；第 14.2 節每個限制的兩側、不認得的 idx、不合法的 field 之後再 SET 合法的值、pass 不是 1–3、row ≥ 128。新增 3 個 mutant（不檢查參數、SUB 反過來、S 寫錯列），都會 FAIL。
- **RTL**（`Platform/hw`，`bash tb/run_v2_sim.sh`）：`gen_ln_vectors.cc` 用 C model 產生 52 個合法和 87 個不合法的 case，`ln_tb.v` 送給 NPU top 跑三個 pass，S、out 每個 byte 都一樣，不合法的三個 pass 都回 status 2、不發 AXI request。另外測：
  - AXI 隨機 stall、out 跨 4 KiB、out 分好幾段寫、out 前後的 words 不被改
  - R 或 B 回 SLVERR 時 status 1，重跑正常（pass 3 寫出錯時從 pass 1 重來）
  - pass 之間插入 gemm 的 `RUN`：C 正確，X、S、MEAN、RS 不受影響
  - `LN_SET` 打亂順序、只差高位的 idx、funct3 = 5、6
- **host model 的真實資料**（2026-12-14，陳彥儒用 host model 匯出，不在 repo 裡）：sample 0、3 和 3 筆隨機輸入（mask 分別是 prefix、隨機、全 0），每筆取 op 6、35、329 開頭的 LayerNorm，一共 15 組 125 × 512。每組有 add_a、add_b、gamma、beta、每列的 mean、rs，和 11 個 op 每一步的輸出，參數是 TFLM Prepare 算出的值。
  - C model：S1、S2 和 out 都和 TFLM 一樣。
  - CPU 的 mean、var：用每列的和呼叫 `fast_mean_quantize`，1,875 列都和 TFLM 的兩個 MEAN 一樣，所以 driver 照第 14.5 節的流程算就對。
  - RTL：`LN_GOLDEN=<目錄> bash tb/run_v2_sim.sh` 會把這 15 組加進 `ln_tb`（`LND` case），答案直接用 TFLM 的結果，S1、S2、out 每個 byte 都一樣，其中一半開 AXI stall。這 15 組約多 30 分鐘。
- **RTL mutant**（手動跑，不在 script 裡）：rounding、S 寫錯列、row ≥ 128 wrap、MUL_C 的 mean 早一個 cycle、SUB 反過來、X 寫錯 lane、不檢查量化參數、idx 只看低位、ADD 關掉時的 bypass 少一個 cycle、讀錯誤回 OK、寫 out 每段從頭讀 X、out 位址算錯、gemm `RUN` 不切回 AXI，都會 FAIL。

### 14.9 driver 實作與上板結果

**程式**
- `npu_api.cc` 的 `npu_layernorm(const NpuLnJob&)`：照 14.5 的流程送 `LN_SET`、三個 `LN_RUN`，cache 照 14.4 處理（`.rodata` 的 γ、β 不 clean）。每列的 CPU 步驟由 caller 給的兩個 callback 算：`mean_of_sum`、`rs_of_sum`。
  - 回傳值：`NPU_LN_OK`；`NPU_LN_NOT_RUN`（參數不合 14.2、pass 1 / 2 出錯，或 RSQRT 的輸入不合法，什麼都還沒寫）；`NPU_LN_OUT_BAD`（pass 3 出錯，out 可能寫了一部分）。
  - 統計在 `npu_stats.ln`：calls、fallbacks、runs（pass 數）、errors、cycles、run_cycles。
- `fusion.cc` 的 LN_NPU group：從 residual ADD 開始的 11 個 op，也就是 ADD、MEAN、SQUARED_DIFFERENCE、MEAN、ADD(eps)、RSQRT，再接 LN_TAIL 的 5 個 op。
  - plan 時檢查以下條件，不符合的 LayerNorm 照舊用 LN_TAIL、SQD_MEAN：
    - 圖的結構；
    - 中間 tensor 只在組內使用；
    - MEAN 只沿最後一維，且走 `QuantizedMeanOrSum`；
    - eps 是 int8 常數；
    - 7 個 op 的量化參數都在 14.2 的範圍內：activation 是 −128~127，ADD、SUB 的 left_shift = 20，SQD 的 left_shift = 7。
  - 參數依 TFLM 的 input 順序放進 NPU 的 in1、in2：ADD、MUL、SQD 兩邊交換結果一樣；SUB 的 in1 一定是 β。
  - CPU 每列的步驟都用 TFLM 自己的算法：
    - 兩個 MEAN 用 `fast_mean_quantize`（`QuantizedMeanOrSum` 的 float 步驟）；
    - eps ADD 用 `MultiplyByQuantizedMultiplierSmallerThanOneExp`；
    - RSQRT 照抄 `RsqrtEvalQuantized`，依 var 的值做 memo。
- `tflm_patches/.../elementwise.cc`（新）：RSQRT 的 Prepare 把 `OpDataAbsRsqrt` 的參數登記給 fusion（`aaml_fusion_register_rsqrt`），int8 Eval 一開始呼叫 `aaml_fusion_eval`，讓 RSQRT 能當組員被跳過。
- 編譯時加 `-DAAML_NO_LN_NPU` 就不建 LN_NPU group。舊的 bitstream（Opt 4 以前）不認得 funct7 = 2，要配舊的 bitstream 時一定要加這個 flag。

**出錯時**
- `NPU_LN_NOT_RUN`：回 false，11 個 op 照原本的 kernel 一個一個跑。
- `NPU_LN_OUT_BAD`：out 可能已經蓋掉和它重疊的 in1、in2。memory planner 會讓 out 和 ADD 的輸入共用記憶體，BERT 每次 inference 有 6 處。NPU 直接讀原本的輸入：pass 1 就讀完，pass 3 才寫 out。
  - out 和輸入不重疊：回 false，op 照原本的 kernel 跑。
  - 重疊：14.11 起不再先備份輸入（原本的 `g_ln_save` 每次 inference 要 2.0M），輸入已經沒辦法還原。這時印出 `[NPU] ln ERROR: pass 3 AXI error, out overlaps an input: tensor N (LayerNorm output) is invalid`，`aaml_fusion_stats.ln_lost` 加一，回 true，不再跑 op。上板到現在沒有發生過 AXI 錯誤。
- host 測試：`-DNPU_LN_TEST_FAULT=1`、`2`、`3` 讓該 pass 回報 AXI 錯誤（3 的時候 out 已經整個寫完）。
  - 1、2：17 組都退回 op，golden 5/5。
  - 3：重疊的 6 組印出錯誤（lost 6），其餘 11 組退回 op。C model 的 out 已經寫完，所以 golden 仍是 5/5。

**驗證（host，C model）**
- golden 5/5，logits 和之前每個 bit 都一樣。
- `compare_random.sh` 400 筆隨機輸入完全一樣。
- `fusion_diff.py` 的期望值改成 266（258 個跳過的 op，加 8 個 ATTN 直接交給 BMM 的 softmax 輸出）。
- `run_host_test.sh` 全部通過：C model 1137、host 785、fast ops 5280、q8 371、mutant 15/15，ASan/UBSan 乾淨。
- 每次 invoke：LN_NPU 17 組、LN_TAIL / SQD_MEAN 0 組，npu ln 17 calls、51 passes、0 fallbacks。

**板子**（`make prog` 用 `69df924` 之後的 RTL 重新合成：Opt 4 P = 64 加 Opt 5，WNS +0.151 ns、WHS +0.011 ns；firmware 是這一版）
- 5 筆全部 PASS：平均 167.5M（167.3M / 167.2M / 167.4M / 167.7M / 168.0M），5 筆合計 837.5M（12.88 s）。
- profile（sample 0，176.9M）：
  - LN 17 組合計 17.0M，其中 LN_RUN 3.5M，其餘是 CPU 的 cbo（clean 和 inval 各約 6 萬條 line）、每列 MEAN 的 float 步驟和重疊段的備份。每組約 1.0–1.5M，profile 裡算在 residual ADD 上。
  - FULLY_CONNECTED 84.5M（48%）、MUL 58.3M（幾乎都是 8 組 ATTN）、ADD 19.3M（LN_NPU）、BATCH_MATMUL 12.5M。
  - MEAN、SQD、RSQRT 都被跳過，合計約 0.1M。

### 14.10 每列 MEAN 改用整數算（`fast_ops.cc` 的 `MeanQuant`）

**問題**
- 14.9 的 LN 17 組裡，NPU 只用了 3.5M，CPU 卻用了 13.5M。
- 拆開量測後發現，大部分時間花在每列兩次的 `fast_mean_quantize`：pass 1 之後算 mean，pass 2 之後算 var。
- 原因是 CPU 為 rv32im，沒有 FPU。`QuantizedMeanOrSum` 的 float 除法、乘法、加法和 round 都要用軟體模擬，每列要幾千 cycles，每次 inference 約 4000 列。

**做法**
- 每個 MEAN 開頭先呼叫一次 `mean_quant_init`，之後每列呼叫 `mean_quant(sum)`。結果和 float 算法每個 bit 都一樣。
- n 是 2 的冪次（BERT 的 n = 512）時：
  - `sum / n` 在 float 裡是精確的，所以 float 算法只有兩次 rounding，`* scale` 和 `+ bias`；
  - 這兩次都用整數照 IEEE single 的 round-to-nearest-even 做出來，之後的 `TfLiteRound`（.5 遠離 0）、`+ zp`、clamp 也照做；
  - 結果不是 normal float，或數值超出檢查範圍時，才改跑原本的 float 算法（BERT 裡沒有發生）。
- n 不是 2 的冪次時，改用 Q32 定點算精確值，再估 float 算法最多差多少：
  - 離進位邊界（x.5）比這個誤差上限還遠，就直接用定點結果；
  - 否則跑原本的 float 算法。
- 只有第一版（只有 Q32）時，LayerNorm 的 var MEAN 約有一半的列落在邊界附近（scale 比值約 1500，bias 約 1.4×10⁵，float 的 ulp 約 0.016），每次 inference 約 920 列還在跑 float。改成精確算法後是 0 列。
- 使用的地方：
  - LN_NPU 每列的 mean、var；
  - LN_TAIL（`SQD_MEAN`）；
  - `fast_mean_int8`（單獨的 MEAN op）。
- `npu_stats.ln` 多了 CPU 端的分段時間，印成 `phase setup= rows= out=`：
  - setup：LN_SET 和輸入的 clean；
  - rows：pass 1、2 之後每列的 CPU 步驟；
  - out：out 的 out_prepare 和最後的 inval。

**驗證**
- `fast_ops_test` 加了 MEAN quantizer 的窮舉測試：
  - 參數組含 BERT 實際的 var MEAN 參數、隨機參數、各種 2 的冪次 n，以及 q2、bias 很大但相減後很小的情形（1 ulp 就會改變輸出）；
  - 每組把範圍內的每個 sum 都和 `fast_mean_quantize` 比，共約 3800 萬個，全部一樣。
- 5 個故意改錯的版本都會被抓到：
  - ties 改成進位；
  - ties 改成捨去；
  - 拿掉加法的 rounding；
  - 拿掉乘法的 rounding；
  - round 改成截斷。
  另外，Q32 的邊界 margin 設成 0 時也會被抓到。
- host model：
  - golden 5/5；
  - `compare_random.sh` 和前一版各比 400 筆，完全一樣；
  - `-DAAML_NO_LN_NPU`（走 LN_TAIL / MEAN）比 200 筆，也完全一樣；
  - 每次 invoke 跑 float 的次數是 0，host_model 會印出 `mean float fallbacks`。
- `run_host_test.sh` 全部通過：C model 1137、host 785、fast ops 5620、q8 371、mutant 15/15，ASan/UBSan 乾淨。

**板子**（Opt 5 bitstream，和 14.9 相同；時間以 65 MHz 換算）

| 版本 | LN 17 組（sample 0） | 每筆平均 | 5 筆合計 |
|---|---|---|---|
| 14.9 | 17.0M（0.262 s） | 167.5M（2.58 s） | 837.5M（12.88 s） |
| Q32，邊界附近跑 float | 9.1M（0.140 s）；rows 4.3M | 159.6M（2.46 s） | 798.1M（12.28 s） |
| 精確算法（這一版） | 7.3M（0.112 s）；rows 2.5M | **158.0M（2.43 s）** | **790.1M（12.16 s）** |

- 5 筆全部 PASS：157.9M / 157.8M / 158.0M / 158.1M / 158.3M。
- rows 剩 2.5M（約 4000 列，每列約 600 cycles）：每列兩個 CFU 指令（讀 sum、寫 mean / rs）、callback 和整數運算。
- setup 0.7M、out 0.6M，是 cbo 約 12 萬條 line 的成本。

### 14.11 刪掉拖累的部分

都不改結果，只刪掉不需要的工作。

| 項目 | 原本 | 改成 | 為什麼可以 |
|---|---|---|---|
| `.rodata`（FC filter、bias、γ、β）的 `cbo.clean` | 第一次 inference clean 約 786k 條 line（`NPU_CLEAN_ONCE_SLOTS`） | 不 clean，刪掉 `g_clean_once` | firmware 用 JTAG-to-AXI 直接寫進 DDR，`.rodata` 不搬、CPU 不寫，cache 裡不會有 dirty line（7.5） |
| RUN_Q8 / LN pass 3 之後的 `cbo.inval` | out 的每一條 line | 只 inval 頭尾不完整的 line（`out_finish`） | 中間的 line 在 RUN 之前已經 inval；之後 CPU 沒碰、dcache 沒有 prefetch，所以還是 invalid（12.5、14.4） |
| LN 重疊輸入的備份（`g_ln_save`） | 6 組 × 64KB memcpy | 刪掉，pass 3 出錯時印出錯誤（14.9） | 只有 AXI 錯誤時才用得到 |

`out_finish` 在以下情況照舊 inval 每一條 line：
- 出錯（fallback 會用 CPU 寫 out）；
- RUN 之間 CPU 複製了 A、B，而且來源和 out 重疊，CPU 可能把 out 的 line 讀進 cache。

**驗證**
- host：
  - golden 5/5；
  - `compare_random.sh` 和 14.10 各比 400 筆，完全一樣；
  - `run_host_test.sh` 全部通過；
  - `NPU_LN_TEST_FAULT` 三種結果見 14.9。
- cache 的部分 host 驗證不到（cbo 在 host 上沒有作用），所以以板子為準。

**板子**（Opt 5 bitstream，65 MHz；這兩次都是開機後第一個就跑 `t`，sample 0 是冷的，和 grading 一樣）

| 版本 | 每筆平均 | 5 筆合計 | sample 0 |
|---|---|---|---|
| 14.10 | 158.0M（2.43 s） | 790.1M（12.16 s） | — |
| + 不 clean `.rodata`、只 inval 頭尾 | 155.3M（2.39 s） | 776.4M（11.94 s） | 156.2M（2.40 s） |
| + 刪掉 LN 備份 | **153.1M（2.35 s）** | **765.3M（11.77 s）** | 153.9M（2.37 s） |

- 5 筆全部 PASS：153.9M / 152.7M / 152.8M / 152.9M / 153.1M。
- 14.10 的數字是先跑過 profile 才跑 `t` 的，第一次 inference 的 `.rodata` clean 沒有算在裡面。用第一次 inference 的 profile 比，FC 從 84.3M 降到 75.0M（−9.3M），所以照 grading 的跑法，14.10 的 sample 0 實際上還要再多約 9M。
- 第一次 inference 的 cbo（sample 0 profile）：
  - FC clean：93.0 萬 → 13.0 萬條 line；
  - inval：FC 26.0 萬 → 13.0 萬，BMM 27.7 萬 → 13.9 萬，LN 6.0 萬 → 3.0 萬；
  - LN 的 out 階段：0.58M → 0.28M。
- LN 備份拿掉後，每筆再少約 2.2M，和 profile 估的一樣：有備份的 6 組每組約 0.84M，其他組約 0.50M。
- 和 v3 hardware、2c 合在一起（`integration-v3` `7f1509c`，60 MHz）：5 筆都 PASS，sample 1–4 平均 66.83M，1.114 s；LN 17 組從 19.71M 降到 6.90M。細節在 `OPTIMIZATION_LOG.md` 的「v3 + `sw-v3`」。

## 15. 自訂模型：最後一層只算 token 0

官網允許自訂模型：README 註明，並上傳 `.tflite` 和 `.h`。根目錄 `README.md` 已註明。`.h` 是 build 時從 `.tflite` 自動產生的（`Platform/build/sw/generated/model_data.h`）。

### 15.1 改了什麼

- 分類器只讀最後一層輸出的第 0 個 token：pooler 的 `STRIDED_SLICE`（begin [0,0,0]、end [0,1,512]、shrink axis 1）。
- 最後一層（layer 7）只有 K、V 需要全部 125 個 token。Q、attention、output projection、兩個 residual ADD、兩個 LayerNorm、FFN 都是逐列運算，第 0 列的結果不受其他列影響。
- 所以在最後一層的輸入 L（layer 6 的 LayerNorm 輸出）後面插一個 `STRIDED_SLICE`，取 L[:, 0:1, :]，接給 Q FC 和 residual ADD；K、V FC 照舊吃 L。下游 41 個 op 的 tensor shape 從 125 列改成 1 列，RESHAPE 的 shape 常數 [125,512] 換成新的 [1,512]。
- 權重和量化參數完全沒變，所以對任何輸入，logits 都跟原模型逐位元相同（hidden case 也一樣）。
- 檔名不變：直接覆蓋 `sw/models/bert_medium_int8.tflite`，評分用預設的 `MODEL_FILE` 就會讀到。原模型在 git 歷史裡（commit 71f7494 以前）。

### 15.2 工具（`project_tests/model_tools/`）

- `trim_last_layer.cc`：用 TFLM 的 `schema_generated.h` object API（UnPack → 修改 → Pack）改模型。不寫死 op 編號，依圖的結構找：
  1. 最後一個被 3 個以上 FULLY_CONNECTED 使用的 tensor，就是 L；
  2. L 的使用者裡，輸出經 RESHAPE / TRANSPOSE 變成 BATCH_MATMUL 第 2 個運算元的 FC（K、V）不動，其他改接 slice；
  3. 往下游傳遞：輸出 shape 裡第一個等於 125 的維度改成 1。
- `model_dump.cc`：印出指定範圍的 op（輸入、輸出、shape、量化、小常數的值）。
- 編譯和使用方法見該目錄的 `README.md`。

### 15.3 驗證

- host model（TFLM 原本的 kernel，關掉 fusion 和 fast ops）：原模型對新模型，200 筆隨機輸入 logits 完全一樣。這證明模型本身等價，不依賴我們的 kernel。
- host model（我們的 kernel）：
  - golden 5/5，logits 位元跟原本一樣；
  - 和原模型比對 400 筆隨機輸入，完全一樣；
  - fusion 74 組照常生效，`fusion_diff.py` 跳過 181 個 op，PASS。
- `run_host_test.sh` 全部通過：host_test 785、fast ops 5280、model 469、q8 371，ASan/UBSan 乾淨。

### 15.4 板子

- 5 筆全部 PASS：平均 424.0M（421.6M / 418.0M / 423.0M / 426.4M / 431.0M），5 筆合計 32.61 s。比 13.12 的 469.4M 少 9.7%。
- 最後一層（op 311 之後）合計從約 51M 降到 7.0M。剩下的主要是：
  - K、V FC 各約 1.5M（仍算 125 列）；
  - FFN 兩個 FC 各約 0.7M（只剩 1 列，但 1 MB 的權重仍要整個讀過）；
  - BMM 約 0.6M；
  - pooler TANH 約 0.4M。

---

## 16. 2c：分數是常數的 attention 只算一列（`fusion.cc`，陳彥儒）

### 16.1 為什麼可以

- 8 層 attention 裡有 6 層（layer 0、2、3、5、6、7，scale MUL 是 #24、#108、#150、#234、#276、#319），`MUL(scores, k1)` 對 256 種 int8 輸入都輸出同一個值（127）。所以 MUL → ADD(mask) → ADD(k2) 之後，分數只剩 mask 的部分，和 Q、K 無關。
- mask 的 shape 是 [1,1,1,125]，廣播到每個 head、每一列，所以這 6 層每個 head、每一列的 softmax 結果都一樣。
- 判斷只用 TFLM 在 Prepare 算好的 MUL 參數（`aaml_fusion_register_mul` 登記的 offset、multiplier、shift）和模型裡的常數 k1，256 種輸入全部試過，不看輸入資料，所以對任何輸入都成立（hidden case 也一樣）。layer 1、4 的 MUL 不是常數，照常算。

### 16.2 做法

- `plan_const_attn()`（在 `build_plan()` 最後）：每個 ATTN 組檢查三件事，全部符合才標記：
  1. MUL 對 −128..127 都輸出同一個值（用 `ref_mul`，和 kernel 同一套算法）；
  2. 分數來自一個 BATCH_MATMUL（QKᵀ），而且只有這個 MUL 讀它；
  3. 這個 BATCH_MATMUL 的兩個輸入都是 FC_HEADS 組（13.9）的輸出，而且只有它讀。
- 標記：Q、K 的 FC_HEADS 組 `dead`；QKᵀ 的角色是 3（不跑）；ATTN 組 `const_row`。`aaml_fusion_stats.const_attn` 是標記了幾層。
- 執行時：
  - `aaml_fusion_fc`：`dead` 的 FC 直接回傳 true，設 `g.done`，同組的 RESHAPE、TRANSPOSE 照 13.3 的機制跳過。
  - `aaml_fusion_eval`：角色 3 的 op 直接回傳 true。`batch_matmul.cc` 的 Eval 開頭多一行 `aaml_fusion_eval`，其他 BMM 都拿到 false，照原本的方式跑。
  - `run_attn`：查表結果對任何分數都一樣，所以只用 `luts[lut_of_col[c]][0]` 算第 0 列的 softmax，其他列直接複製。交給 P·V 的 `g_staged`（13.11）也一樣，第 0 列照算、其他列複製，padding 不動。
- P·V 和 FC(O) 照常在 NPU 上跑 125 列（2026-12-20 起只算一列，見 16.6）。每次 inference FC 50 → 38 次、BMM 128 → 80 次、`RUN_Q8` 613 → 469 次，全部走 NPU。

### 16.3 為什麼安全

- Q、K、QKᵀ 的輸出只有被跳過的 op 讀（條件 2、3），也不是 graph output，所以不算不影響別人。
- softmax 的輸出每一列都有寫：第 0 列照 TFLM 的算法算，其他列是複製，和照算的結果每個 byte 都一樣，所以 P·V 讀到的和原本完全相同。
- 任何條件不符就不標記，那一層照原本融合的方式算。
- 開關：`APP_DEFINES += -DAAML_NO_CONST_ATTN`（`project.mk`）只關 2c；`-DAAML_NO_FUSION` 也會關掉。執行時 `aaml_fusion_enabled = false` 時，QKᵀ 和 Q、K 的 FC 都照常算。

### 16.4 測試（host model，`HOST_DEFINES=-DNPU_SW_EMU=1`）

- golden 5/5，logits 和關掉 2c 時每個 bit 都一樣。stderr 的 `fusion:` 一行：`const_attn 6`，fused 57 → 45 組，跳過的 op 258 → 276 個；`npu:` 一行 FC 38 次、BMM 80 次，fallback 0、error 0。
- 和原模型（自訂模型之前）、原版 TFLM kernel 的 host model 比 400 筆隨機輸入（`compare_random.sh`，seed 1、7）：logits 全部一樣。關掉 2c 的版本 200 筆也一樣。
- 逐 op dump（2c 開對 2c 關，sample 0、3）：359 個 op 裡 279 個每個 byte 都一樣。不一樣的 80 個都是沒有被執行中的 op 讀到的中間結果：
  - 6 層 Q、K、分數鏈的 Q TRANSPOSE、K FC、K TRANSPOSE、QKᵀ、MUL、ADD、ADD、SOFTMAX：2c 不算，或是 ATTN 組本來就不寫回（SOFTMAX 的結果在 `g_staged`）；
  - 兩邊本來就不寫、內容是 buffer 殘值的 tensor：V 的 RESHAPE、P·V 的 BMM 和 TRANSPOSE（BMM_OUT），LN_NPU 裡的 MEAN、RSQRT、MUL。2c 改變了 arena 裡先前寫過的內容，所以殘值不同。
  - 用模型的圖檢查過：每個不一樣的 tensor，讀它的 op 要嘛也在不一樣的這 80 個裡（同一條被跳過的鏈），要嘛是融合組裡不執行的成員。沒有 graph output。每層真正往下傳的輸出（FC(O) 的輸入、17 組 LN 的輸出）都一樣。

### 16.5 上板（2026-12-15，`integration-v2` `ad3119f`）

- bitstream 從同一份 RTL 重新 build（Opt 4 + Opt 5）：WNS +0.151 ns、WHS +0.011 ns，資源和 14 節一樣（35,856 LUT）。
- 選單 `t` 五筆都 PASS：127.90M、119.45M、119.60M、119.80M、120.01M，平均 121.35M，五筆合計 9.33 s。Opt 5 是 167.5M、12.88 s，少 46.15M（−27.6%）。
- sample 0 多約 8M 是開機後第一次 inference 的一次性成本，和 2c 無關：FC 權重第一次用到時要 clean（+7.0M，13.11），第一次 Eval 建融合計畫（+1.3M，算在 op 3 SUB 上）。同一次開機先跑 `t` 再 profile sample 0，Invoke 是 119.82M。
- profile（sample 0，暖機後 119.82M）：FC 66.4M（55%）、ADD 21.6M（18%，大部分是 17 組 LN_NPU）、MUL 20.5M（17%）、BMM 10.3M（9%），其他約 1.0M。
  - MUL 幾乎都是 ATTN：layer 1、4 各 8.33M，2c 的 5 層各約 0.72M，最後一層 0.13M。
- 和 Opt 5 一樣用第一次 inference 的 profile 比：176.9M → 128.15M。FC 84.5M → 73.4M、MUL 58.3M → 20.5M、BMM 12.5M → 10.3M。
- Opt 4 的 bitstream 上（2026-12-14，沒有 LN_NPU、原模型）：平均 420.75M → 360.62M（−14.3%）。

### 16.6 P·V 和 O FC 也只算一列（2026-12-20，`plan_row0`）

2c 的層裡，同一個 head 的 125 列機率都一樣，所以 P·V 的 125 列一樣，O FC 的 125 列也一樣。這只靠 16.1 的條件，對任何輸入都成立。layer 7 只算 token 0（第 15 節），本來就是一列，所以用在 5 層。

**做法**
- `plan_row0()`（在 `plan_const_attn()` 之後）：`const_row` 的 ATTN → BMM_OUT → FULLY_CONNECTED，而且 RESHAPE 的輸出只有這個 FC 讀，才標記。`aaml_fusion_stats.row0` 是標記了幾層。
- `run_attn`：`g_staged` 只寫每個 head 一列（8 列，原本 1,000 列）。
- `batch_matmul.cc`：每個 head 只算第 0 列，RESHAPE 的輸出只寫第 0 列（512 bytes）。
- `npu_fc_int8_repeat`（`npu_api.cc`）：先用 N = 1 的 `RUN_Q8` 算出一列，再用兩筆 `RUN_Q8` 把它寫到 125 列。複製的 RUN 用 K = 4、A 和 B 都是 0，`bias[m] = 2 · row[m]`，multiplier 2^30、shift 0（剛好乘 1/2），所以輸出就是 `row[m]`。不用改 hardware。

**退回的路徑**：BMM 不能用時 `aaml_fusion_staged_release` 把那一列寫滿整個機率 tensor；FC 不能用時 `fc_row0` 先把輸入的其他列補滿，再跑原本的 FC；複製的 RUN 失敗時由 CPU 複製。`APP_DEFINES += -DAAML_NO_ROW0` 可以關掉。

**測試**
- host model（和 `2cccd3a` 比）：golden 5/5，400 筆隨機輸入（seed 1、7）每個 bit 都一樣。一筆 inference FC 38 → 43 次、`RUN_Q8` 267 → 277 次，fallback 0、error 0。
- 每個 op 的輸出（sample 4）：359 個裡 339 個一樣。不一樣的 20 個是這 5 層的 BMM、RESHAPE（只有第 0 列有寫），以及 LN_NPU 裡本來就不寫的 ADD、MUL（buffer 殘值）。O FC 和 LayerNorm 的輸出都一樣。
- 三條退回的路徑和 softmax 改在 CPU 算（`npu_use_sm = false`）各跑一次 golden，logits 不變；拿掉補滿的步驟，兩種都會 FAIL。
- `host_test`：`npu_fc_int8_repeat` 70 個 case，包含輸出和輸入重疊。`run_host_test.sh` 全部 PASS，21 個 mutant 都抓到。
- RTL simulation（Opt J 的 RTL，M = 256、K = 4、N = 125 兩筆，值包含全部 256 種 int8）：DDR latency 4 和 80 cycles 的結果都正確，沒有寫到範圍外。兩筆一共 69,449 cycles（latency 80），因為 `requant_unit` 一個 cycle 出一個值；算一列的兩個 tile 是 66,780 cycles。

**上板**：2026-12-20 和 Opt K 一起上板（第 27 節），五筆 golden 都 PASS。

## 17. v3 Opt A：讀 B、算、寫 C 重疊（`gemm_engine.v`）

指令、參數、C 的結果都和 v2 一樣，driver 和 C model 不用改。改的是一次 RUN 裡面的順序，還有 `READ_CNT` 裡 LOAD_B、WRITE_C 的意思。

### 17.1 為什麼

v2 每個 token 依序做 LOAD_B → COMPUTE → WRITE_C，讀寫的時候 dot array 是空的。Opt 4 上板 sample 0 的 FC：RUN 79.8M 裡 LOAD_B 18.5M、WRITE_C 3.5M，約佔 28%。AXI 的讀（AR/R）和寫（AW/W/B）是分開的 channel，`axi_read_engine` 和 `axi_write_engine` 也是兩個獨立的 engine，所以讀下一個 token 的 B、寫上一個 token 的 C 都可以和算這個 token 同時進行。

### 17.2 怎麼做

- B buffer 和 C buffer 各分兩個 bank，token t 用 bank t % 2。
- bias、LOAD_A 照舊先做完，之後讀、算、寫各自往前：
  - **讀**：token t 的 B 讀進 B bank t % 2，要等 token t − 2 算完。
  - **算**：要等 token t 的 B 讀完、token t − 2 寫回完（C bank 空出來）。每個 token 一樣要等 M 個結果都進 C buffer 才算完。算完的那個 cycle 決定下一個 token，條件都滿足就接著算，中間沒有空的 cycle。
  - **寫**：token t 算完就寫回，一次一個 token。
- 最後一個 token 的 BRESP 收到才回 response，和 v2 一樣。
- 資源：B buffer 深度加倍（P = 64 時一個 bank 32 entries，兩個 bank 64），C buffer 的 LUTRAM 從 4 × 256 × 8 變 4 × 512 × 8。BRAM 數量不變，合成結果見 17.7。

### 17.3 新的限制：B 和 C 不能重疊

寫回 token t 的 C 時，可能還在讀 token t + 1、t + 2 的 B。v2 每個 token 寫回完才讀下一個 B，所以就算重疊結果也剛好對；v3 不保證。hardware 不檢查，由 software 保證。現在的 driver 都符合：

- 一般的 FC、BMM：輸入和輸出是同時存在的不同 tensor。
- FC_HEADS（13.9）：執行時檢查輸入和輸出的位址，重疊就不融合。
- BMM_OUT（13.10）：第一次 RUN 前先把輸入全部複製到 `g_Apad`、`g_Bpad`，NPU 只讀這兩份。

A 和 bias 在第一個 token 寫回之前就讀完，和 C 重疊沒有關係（和 v2 一樣）。

### 17.4 AXI 出錯

R 或 B 回非 OKAY 之後不再開始新的讀、算、寫，等還在進行的做完（最多一個 B、一個 token 的計算、一個 token 的寫回）才回 status 1，避免下一個指令碰到還沒結束的 AXI transaction。C 可能已經寫了出錯前開始寫回的 token，寫了幾個要看時間。driver 本來就不用出錯那次 RUN 的 C：FC 回 false 照原本的 kernel 重算；BMM 從出錯的 batch 開始用 CPU 重算（`npu_api.cc` 的 `npu_bmm_int8_kn_batch`）。

### 17.5 `READ_CNT` 的意思

每個 cycle 還是剛好記在一個 phase，4 個加起來 + 固定的幾個 cycle = RUN 的時間：

| counter | v3 記的是 |
|---|---|
| LOAD_A | bias 和 A（不變） |
| COMPUTE | 在算。每個 token 一樣是 M·E + dot array latency + 2 個 cycle（RUN_Q8 再加 6） |
| LOAD_B | 沒在算，因為下一個 token 的 B 還沒讀完（包括決定開始算的那個 cycle） |
| WRITE_C | 沒在算，因為 B 讀完了但 C bank 還沒寫回完，或全部算完在等最後的寫回 |

所以 LOAD_B、WRITE_C 變成「沒藏掉的時間」。C model 的理想值（2.1 節）照舊是 v2 的定義，和 v3 的 LOAD_B、WRITE_C 不能直接比。

### 17.6 驗證和 simulation 的 cycle 數

- `NPU_tb`（P = 64）全部 PASS：531 次 RUN，含 C model 的 59 + 31 個 RUN case、111 + 25 個 RUN_Q8 case，C 每個 byte 都和 C model 一樣。
  - `READ_CNT`：每個 cycle 剛好記在一個 phase，4 個加起來 + 4 = RUN 的時間；COMPUTE 每個 token 和 v2 一樣多。
  - 每個 cycle 檢查順序：B bank 在算的時候沒有被寫、C bank 在寫回的時候沒有被寫、B 讀完才算、算完才寫回。
  - 新加 24 個重疊的 case：算比讀 B 短很多、寫回比算長、和 BERT FC 一樣的比例，N = 5、6，RUN 和 RUN_Q8，全速和隨機 stall。
  - AXI 錯誤：token 2 的 B 出錯時 token 0 一定已經寫回，token 1 可能也寫了（看讀 B 的 latency），tb 照實際的 AW 數檢查 C，沒寫的位置不能被動到。
- `ln_tb` PASS（LN 的 pass 之間插 gemm 的 RUN 也照常）。
- Verilator lint：整個 NPU 沒有 warning；`gemm_engine` 單獨在 P = 4、32、64 也沒有。

BERT 大小的 tile（`NPU_tb` 的 C model case，固定 latency 的 memory model，不 stall）：

| | M | K | N | v2 RUN | v3 RUN | v3 的 LOAD_B | v3 的 WRITE_C | 少了 |
|---|---|---|---|---|---|---|---|---|
| RUN | 128 | 512 | 125 | 179,711 | 146,109 | 137 | 136 | 18.7% |
| RUN | 32 | 2048 | 125 | 216,336 | 146,402 | 526 | 40 | 32.3% |
| RUN | 125 | 64 | 125 | 38,372 | 19,015 | 40 | 178 | 50.4% |
| RUN | 64 | 125 | 125 | 33,095 | 19,333 | 41 | 72 | 41.6% |
| RUN_Q8 | 128 | 512 | 125 | 168,597 | 146,899 | 137 | 40 | 12.9% |
| RUN_Q8 | 32 | 2048 | 125 | 214,126 | 147,168 | 526 | 16 | 31.3% |
| RUN_Q8 | 125 | 64 | 125 | 27,437 | 19,612 | 25 | 40 | 28.5% |
| RUN_Q8 | 64 | 125 | 125 | 27,845 | 20,035 | 41 | 24 | 28.0% |

- LOAD_A、COMPUTE 和 v2 完全一樣。v3 剩下的 LOAD_B 是第一個 token 的 B，WRITE_C 是最後一個 token 的寫回，其他都藏在 COMPUTE 裡。
- tb 的 memory latency 比板子上的 DDR 短，所以上板省的比例會比這張表多。Opt 4 上板 sample 0：FC 的 LOAD_B 18.51M、WRITE_C 3.45M，BMM 1.24M、1.00M。這幾種 tile 每個 token 讀 B、寫 C 的時間都比算的時間短，目前推測幾乎都會藏掉，每筆 inference 約少 20–24M（Opt 5 的 167.5M → 約 145M）。上板結果見 17.7。

### 17.7 板子

- 完整 SoC post-route（`make prog`，`hw-v3` `3c39781`）：WNS +0.166 ns、WHS +0.009 ns。NPU 多 356 LUT（LUTRAM 656 → 848，C buffer 變兩個 bank），BRAM、DSP 不變。
- 上板（2026-12-15，firmware 和 Opt 5 一樣）：選單 `t` 五筆都 PASS，155.13M、145.75M、145.93M、146.20M、146.51M。sample 1–4 平均從 167.6M 變 146.1M（−21.5M），在 17.6 估的範圍裡。
- sample 0 多的約 9.0M，目前推測是第一次 inference clean FC filter 的時間（7.5）。

## 18. v3 Opt B：P = 128（`NPU.v`）

指令、參數、C 的結果都和 v3 Opt A 一樣，driver 和 C model 不用改。只把 `NPU.v` 的 `NPU_P` 從 64 改成 128，一個 cycle 算 128 個 MAC。

### 18.1 為什麼

- Opt A 之後 FC 的 RUN 幾乎都是 COMPUTE。M = 128、K = 512 的 tile 一共 146,109 cycles，COMPUTE 佔 129,125、LOAD_A 佔 16,707，LOAD_B 和 WRITE_C 加起來不到 300（17.6）。NPU 這邊又卡在 MAC 數。
- Opt 4 的紀錄寫「P = 128 RTL 不支援」，是根據當時的註解（P 是 4–64）。`gemm_engine`、`dot_array`、`tile_buffer` 的位寬都是用 P 算的。P = 128 時 E 最多 16（5 bits），B 一個 bank 16 entries，A buffer 768 entries，lint 和 simulation 都沒有問題，所以 RTL 只改了註解。

### 18.2 會變的東西

- `dot_array`：128 個 lane，adder tree 7 層。register 還是放在離 leaf 第 2、4、6 層，latency 還是 7 cycles，和 P = 64 一樣。root 那一層和 accumulator 在同一個 cycle 相加，和 P = 32 的排法一樣。
- A buffer：32 塊 32-bit RAM 並排，深度 768（P = 64 時是 16 塊，深度 1,280）。B buffer：32 塊，兩個 bank 一共 32 entries。
- 每個 token 的 COMPUTE（M·E）大約變一半：
  - K = 512 時 E 從 8 變 4，K = 2048 時從 32 變 16。
  - K = 125 的 BMM（P×V）E 從 2 變 1。
  - K ≤ 64 的 tile E 本來就是 1，不會變快，例如 QKᵀ 的 BMM（K = 64）。
- K = 2048 的 FC（FFN 的第二個 FC）一個 token 的 B 有 512 個 beat，和算一個 token 的 521 cycles 差不多，讀 B 可能會有一部分藏不掉。
- 資源（post-route，18.4）：
  - `dot_array` 的 DSP 從 74 變成 149，整個 SoC 從 124 變成 199（一共 240）。
  - A buffer 還是 32 個 RAMB36。
  - B buffer 每塊只有 32 entries，用了 32 個 RAMB18（Opt A 是 16 個）。

### 18.3 驗證和 simulation 的 cycle 數

- `run_v2_sim.sh` 全部 PASS：
  - `dot_array_tb` 在 P = 32、64、128、4 都 PASS，P = 128 的 latency 是 7 cycles。
  - `NPU_tb`（P = 128）531 次 RUN，含 C model 的 59 + 31 個 RUN case、111 + 25 個 RUN_Q8 case，C 每個 byte 都和 C model 一樣。`READ_CNT` 和每個 cycle 的順序檢查（17.6）也都通過。
  - `ln_tb` PASS。
  - Verilator lint：整個 NPU 沒有 warning；`gemm_engine` 單獨在 P = 4、32、64、128 也沒有。
- `NPU_EMU_P=128 bash project_tests/run_host_test.sh`：model test 1,137 / 1,137、host test 783 / 783、fast ops 5,280 / 5,280、q8 example 371 / 371，15 個 mutant 全部抓到。C model 的理想 COMPUTE（RUN_Q8）：FC 49.16M → 24.58M，BMM 2.02M → 1.51M。

BERT 大小的 tile（`NPU_tb` 的 C model case，固定 latency 的 memory model，不 stall）：

| | M | K | N | Opt A（P = 64） | Opt B（P = 128） | Opt B 的 LOAD_B | Opt B 的 COMPUTE | 少了 |
|---|---|---|---|---|---|---|---|---|
| RUN | 128 | 512 | 125 | 146,109 | 82,109 | 137 | 65,125 | 43.8% |
| RUN | 32 | 2048 | 125 | 146,402 | 82,898 | 1,022 | 65,125 | 43.4% |
| RUN | 125 | 64 | 125 | 19,015 | 19,015 | 40 | 16,750 | 0 |
| RUN | 64 | 125 | 125 | 19,333 | 11,333 | 41 | 9,125 | 41.4% |
| RUN_Q8 | 128 | 512 | 125 | 146,899 | 82,899 | 137 | 65,875 | 43.6% |
| RUN_Q8 | 32 | 2048 | 125 | 147,168 | 83,168 | 526 | 65,875 | 43.5% |
| RUN_Q8 | 125 | 64 | 125 | 19,612 | 19,612 | 25 | 17,500 | 0 |
| RUN_Q8 | 64 | 125 | 125 | 20,035 | 12,035 | 41 | 9,875 | 39.9% |

- 省下的都是 COMPUTE，LOAD_A 和 WRITE_C 和 Opt A 一樣。K = 64 的 BMM 沒有變。
- RUN 的 M = 32、K = 2048：LOAD_B 從 526 變 1,022。讀一個 token 的 B 比算一個 token 長幾個 cycle，125 個 token 加起來約 500 cycles 藏不掉。RUN_Q8 每個 token 多算 6 cycles，所以還藏得住。板子上 DDR 的 latency 比 tb 長，這種 tile 藏不掉的部分會再多一些。
- 目前推測每筆 inference 再少約 22–25M（有 2c 時約 22M，因為 Q、K 的 FC 已經不算了；沒有 2c 約 25M），上板結果見 18.4。

### 18.4 合成和板子

- 65 MHz 的 post-route timing 沒過：WNS −0.255 ns，290 個 endpoint。報表列出的 10 條最慢的 path 都是 CPU 的 D-cache hit → instruction buffer 的 CE，不是 NPU 的 path。這條 path 在 Opt 5、Opt A 也是最慢的，只是那時還有 +0.17 ns 以上。細節在 `OPTIMIZATION_LOG.md` 的 v3 Opt B 一節。
- 用這個 bitstream 上板只是量 cycle：5 筆都 PASS，sample 1–4 平均 146.10M → 125.30M（−20.8M，−14.2%），比估的 22–25M 少一點。
- `PLATFORM_CLOCK_HZ` 改成 60 MHz 以後 timing 過了：WNS +0.103 ns。上板 5 筆都 PASS，sample 1–4 平均 124.69M，換成時間是 2.08 s（Opt A 在 65 MHz 是 2.25 s）。
- 和 2c 合在一起以後（`hw-v3` `fec7329`，60 MHz）：5 筆都 PASS，sample 1–4 平均 83.60M，1.393 s。Opt 5 + 2c 是 119.72M，65 MHz 1.842 s。細節在 `OPTIMIZATION_LOG.md` 的「v3：Opt A + Opt B + 2c 合併」。
- 再合進 `sw-v3`（`integration-v3` `7f1509c`）：sample 1–4 平均 66.83M，1.114 s（14.11）。

## 19. v3 Opt C：一個 DSP 同時算兩列（`dot_array.v`、`gemm_engine.v`）

指令、參數、C 的結果都和 v3 Opt B 一樣，driver 和 C model 不用改。能不能兩列一起算（下面叫 pack）由 hardware 在 RUN 開始時判斷：BERT 的 FC 會 pack，BMM 和原本一樣一次一列。

### 19.1 為什麼

- 合進 `sw-v3` 之後（`integration-v3`，Opt B 的 bitstream），FC 的 NPU RUN 一共 28.24M，其中 COMPUTE 19.87M（70%）。
- P 沒辦法再加倍：P = 128 時整個 SoC 已經用了 199 個 DSP（一共 240）。
- 每個 lane 的乘法是 9-bit × 9-bit，DSP48E1 的乘法器是 25 × 18，A port 大部分的 bit 沒用到。FC 的權重 zero point 是 0（a_off = 0），兩列權重可以放進同一個 A port，共用同一個 b，一個 DSP 一次算出兩個乘積。

### 19.2 怎麼做

每個 lane 的 DSP 算：

```
ax = a1·2^16 + (a0 + a_off)     25-bit signed，a0 是第 m 列、a1 是第 m + 1 列的同一個 k
bx = b + b_off                  9-bit signed
q  = ax·bx + 2^15
lo = q[15:0] − 2^15             16-bit signed（把 q[15] 反相）
hi = q[32:16]                   17-bit signed
```

- 不管乘積多少，ax·bx = hi·2^16 + lo 都成立。lo、hi 各自進一棵 adder tree，兩棵 tree 一樣的形狀，register 放在一樣的層。
- pack 時 a_off = 0、b_off ≠ −128，所以 |a0·bx| ≤ 128 × 255 = 32640，加上 2^15 之後在 [0, 65535] 裡面，不會借位到 bit 16 以上。所以 lo 就是 a0·bx，hi 就是 a1·bx，兩棵 tree 加出來就是兩列的結果。
- 不 pack 時 a1 = 0，結果 = Σlo + Σhi·2^16，和原本一樣，任何 a_off、b_off 都對。
- 第 m + 1 列從 A buffer 的第二個 port 讀：LOAD_A 寫完以後寫入的 port 就沒在用，改成讀 (m + 1)·E + e（`tile_buffer` 的 `RD2`）。這是 true dual-port BRAM 本來就有的 port，不用多 BRAM。
- 兩列的結果同一個 cycle 從 `dot_array` 出來，第二個晚一個 cycle 再交給後面。bias、`requant_unit`、C buffer 還是一個 cycle 收一個結果，順序照 m。
- M 是奇數時最後一列單獨算。

### 19.3 什麼時候 pack

RUN 開始時看三個條件，都成立才 pack，整個 RUN 不變：

| 條件 | 原因 |
|---|---|
| a_off = 0 | a + a_off 是 9 bits 時，乘積放不進 16 bits。BMM 的 A 是 activation，zero point 通常不是 0，不會 pack |
| b_off ≠ −128 | bx = −256、a0 = −128 時乘積是 32768，放不進 16-bit signed。TFLM 的 offset 範圍是 [−127, 128]，實際上不會遇到，但 hardware 接受 [−128, 128]，所以要擋 |
| K > P | 每列至少 2 個 entries，兩組結果至少差 2 個 cycle，第二個結果晚一個 cycle 不會撞到下一組。K ≤ P 時一組兩列一個 cycle 就算完，後面一個 cycle 只收得下一個結果，pack 也不會比較快 |

### 19.4 Cycle 數

- `dot_array` 的 latency 多 1 cycle（最後把兩個 field 合起來）：P = 64、128 是 8 cycles，P = 32 是 7，P = 4 是 6。
- 每個 token 的 COMPUTE（RUN_Q8 再加 6）：

```
rows    = pack ? ceil(M / 2) : M
COMPUTE = rows·E + dot array latency + 2 + (pack 而且 M 是偶數 ? 1 : 0)
```

- C model 的理想值（第 2 節）沒有算 pack，還是 N × M × ceil(K / P)。

### 19.5 驗證和 simulation 的 cycle 數

- `run_v2_sim.sh` 全部 PASS：
  - `dot_array_tb` 改成也測 pack：P = 32、64、128、4 各 2,018–2,266 列，其中 888–986 對是 pack。
  - `NPU_tb`（P = 128）543 次 RUN，其中 18 次 pack，C 每個 byte 都和 C model 一樣。`READ_CNT` 的 COMPUTE 照 19.4 的公式檢查，17.6 的每個 cycle 順序檢查也都通過。
  - `ln_tb` PASS。
  - Verilator lint：整個 NPU 沒有 warning；`gemm_engine` 單獨在 P = 4、32、64、128 也沒有。

BERT 大小的 tile（`NPU_tb` 的 C model case，固定 latency 的 memory model，不 stall）：

| | M | K | N | Opt B | Opt C | Opt C 的 LOAD_B | Opt C 的 COMPUTE | 差 |
|---|---|---|---|---|---|---|---|---|
| RUN_Q8 | 128 | 512 | 125 | 82,899 | 51,149 | 137 | 34,125 | −38.3% |
| RUN_Q8 | 32 | 2048 | 125 | 83,168 | 82,666 | 31,774 | 34,125 | −0.6% |
| RUN_Q8 | 125 | 64 | 125 | 19,612 | 19,737 | 25 | 17,625 | +0.6% |
| RUN_Q8 | 64 | 125 | 125 | 12,035 | 12,160 | 41 | 10,000 | +1.0% |

- M = 128、K = 512：每個 token 的 COMPUTE 從 527 變 273 cycles。
- M = 32、K = 2048：COMPUTE 一樣少一半，但一個 token 的 B 有 512 個 beat，算只要 273 cycles，變成在等 B，LOAD_B 從 526 變 31,774，RUN 幾乎沒變。這部分由 Opt D 處理（第 20 節）。
- K = 64、125 的 BMM 每列只有一個 entry，不 pack，每個 token 多 1 cycle 的 latency，一個 RUN 多 125 cycles。`NPU_tb` 裡 a_off ≠ 0 的 RUN case 也一樣。

### 19.6 合成和板子

- 完整 SoC post-route（60 MHz，`hw-v3` `e2ff4ce`）：WNS +0.537 ns、WHS +0.009 ns。最慢的還是 CPU 的 D-cache hit → instruction buffer，報表列出的 path 裡沒有 NPU 的。

| 資源 | Opt B | Opt C |
|---|---|---|
| `dot_array` | 738 LUT、84 FF、149 DSP | 5,088 LUT、1,880 FF、128 DSP |
| NPU | 8,723 LUT、4,913 FF、195 DSP | 13,097 LUT、6,685 FF、174 DSP |
| 整個 SoC | 37,415 LUT（59.0%）、83 BRAM tile、199 DSP | 41,778 LUT（65.9%）、83 BRAM tile、178 DSP |

- DSP 少了 21 個，LUT 多了約 4,350。目前推測 Opt B 的 adder tree 有一部分是用 DSP 裡的加法器做的；Opt C 的乘積要先拆成 lo、hi 兩個 field 才能相加，兩棵 tree 都只能放在 LUT 裡，現在每個 DSP 只做乘法。
- 上板（2026-12-17，firmware 是 `integration-v3` 原本那一份，沒有重新 build）：5 筆都 PASS，logits 和之前一樣。每一筆 62.43M、61.10M、61.20M、61.33M、61.49M，sample 1–4 平均 66.83M → 61.28M（−5.55M，−8.3%），1.021 s。
- FC 的 phase：COMPUTE 19.87M → 10.35M，LOAD_B 1.63M → 5.62M（K = 2048 的 tile 在等 B），NPU RUN 28.24M → 22.70M。

## 20. v3 Opt D：A buffer 用到 128 KB（`NPU.v`、`gemm_engine.v`、`npu_api.cc`）

一次 RUN 的 A 上限從 M × K4 ≤ 65536 改成 M × ceil(K / 128) ≤ 1024，K = 2048 的 FC 一個 tile 從 32 列變 64 列。指令、C 的結果不變，driver 的 tiling 跟著新的上限改。

### 20.1 為什麼

- Opt C 之後 FC 的 LOAD_B 從 1.63M 變 5.62M，主要是 FFN down（M × K = 512 × 2048）：一個 tile 只有 32 列，pack 之後每個 token 只要算 273 cycles，讀一個 token 的 B（2048 bytes，512 個 beat）比算還久。
- tile 是 32 列，FFN down 一次呼叫要把 125 個 token 的 B 讀 16 次。tile 變 64 列，B 只要讀 8 次，每個 token 算 529 cycles，讀 B 就藏得住。
- P = 128 時 A buffer 是 32 個 RAMB36 並排，每個 1K × 32 bits，一共 128 KB。舊的上限只用到 768 個 entries（65536 / 128 = 512，加上每列從新的 entry 開始最多多 256 個），用滿 1024 個不用多 BRAM。

### 20.2 新的限制

- M × ceil(K / 128) ≤ 1024：P = 128 時一列佔 ceil(K / 128) 個 entry。P 比較小時 A buffer 的深度是 131072 / P，一樣放得下。
- 舊的限制下合法的形狀，新的限制下都合法（M ≤ 256 時 M × ceil(K / 128) ≤ M × K4 / 128 + M ≤ 768），所以舊的 firmware 可以直接在 Opt D 的 bitstream 上跑。
- 反過來不行：新的 firmware 會送 64 列、K = 2048 的 tile，Opt C 以前的 bitstream 會回 `PARAM_ERR`。

| 檔案 | 改了什麼 |
|---|---|
| `NPU.v` | 參數檢查改成 M × ceil(K / 128) ≤ 1024 |
| `gemm_engine.v` | `A_DEPTH` = 131072 / P（P = 128 時 1024），LOAD_A 的 byte 數改成 18 bits |
| `axi_read_engine.v` | 長度改成 18 bits，一次最多讀 131072 bytes |
| `ln_engine.v` | 長度接 18 bits，LN 讀的長度不變 |
| `npu_cmd.h` | `NPU_A_BUF_CHUNKS`（1024）、`NPU_A_BUF_BYTES`（131072）、`NPU_A_MAX_ROWS(K)` |
| `npu_api.cc` | Mc = min(M, 256, `NPU_A_MAX_ROWS(K)`)，`g_Apad` 跟著變 128 KB |
| `npu_emu.cc` | C model 的參數檢查和 `NPU.v` 一樣 |

每筆 inference 的 RUN 數從 517 變 323（7.1）：K = 512 的 FC 每個 tile 128 → 256 列，FFN down 32 → 64 列。

### 20.3 驗證和 simulation 的 cycle 數

- `run_v2_sim.sh` 全部 PASS：
  - `axi_read_engine_tb` 577 次讀，長度加了 65536、131068、131072 bytes，最長的讀也測了 AXI 錯誤。
  - `NPU_tb`（P = 128）561 次 RUN，其中 33 次 pack，C 每個 byte 都和 C model 一樣。新的邊界：64 × 2048、256 × 512、204 × 513、255 × 384 合法；65 × 2048、129 × 1024、205 × 513 回 `PARAM_ERR`，沒有發 AXI request，C 沒被改到。
  - `ln_tb` PASS；Verilator lint 沒有 warning（整個 NPU，和 `gemm_engine` 單獨在 P = 4、32、64、128）。
- `NPU_EMU_P=128 bash project_tests/run_host_test.sh`：model test 1,141 / 1,141、host test 783 / 783、fast ops 5,280 / 5,280、q8 example 371 / 371，15 個 mutant 全部抓到。`host_test` 檢查每種形狀的 RUN 數和 7.1 的表一樣。
- 合進 `integration-v3` 以後的 host model：golden 5/5，和 Opt D 之前的 `integration-v3` 比 400 筆隨機輸入（`compare_random.sh`，seed 1、7），logits 每個 bit 都一樣。

BERT 大小的 tile（RUN_Q8，N = 125，和 19.5 一樣的 memory model）：

| | Opt C：兩個 tile | Opt D：一個 tile | Opt D 的 LOAD_A | Opt D 的 LOAD_B | Opt D 的 COMPUTE | 差 |
|---|---|---|---|---|---|---|
| FFN down，64 × 2048 | 2 × 82,666 = 165,332 | 100,162 | 33,483 | 526 | 66,125 | −39.4% |
| Q/K/V/O、FFN up，256 × 512 | 2 × 51,149 = 102,298 | 100,013 | 33,675 | 137 | 66,125 | −2.2% |

- FFN down：每個 token 算 32 × 16 + 17 = 529 cycles，讀 B 的 512 個 beat 藏得住，LOAD_B 只剩第一個 token 的 526。
- K = 512 的 tile 本來就沒有在等 B，只少了第二個 tile 的第一個 token 和每個 token 固定的幾個 cycle。

### 20.4 合成和板子

- 完整 SoC post-route（60 MHz，`hw-v3` `75fdbcc`）：WNS +0.246 ns、WHS +0.009 ns。最慢的是 reset 的 recovery path：`cpu_psr` → CPU register file 的 async clear，0 層 logic，94% 是 routing（Opt A、Opt B 最慢的也是這種 path）。不是 reset 的最慢 path 是 CPU 的 `m_EX_MEM` → instruction queue 的 CE，+0.575 ns。報表列出的 path 裡沒有 NPU 的。
- 資源：A buffer 還是 32 個 RAMB36，整個 SoC 83 個 BRAM tile 不變。LUT 41,778 → 41,831，DSP 178 → 177。
- 上板（2026-12-17，firmware 是 `integration-v3` `709b237`）：5 筆都 PASS。每一筆 57.73M、56.40M、56.51M、56.65M、56.83M，sample 1–4 平均 61.28M → 56.60M（−4.68M，−7.6%），0.943 s。
- FC：RUN 389 → 243 次，LOAD_B 5.62M → 1.28M，COMPUTE 10.35M → 10.08M，LOAD_A 6.68M → 6.67M，NPU RUN 22.70M → 18.07M。事先估約少 4.5M。

## 21. v3 Opt E：attention 的 softmax 在 NPU 做（funct7 = 4，`softmax_engine.v`）

ATTN group（第 13 節：MUL、mask 的 ADD、ADD、SOFTMAX）整個搬進 NPU。前面三個 int8 op 本來就在 `run_attn` 疊成一張 256 entry 的 table（LUT），NPU 讀進 QK^T 的分數，查 LUT、算 softmax，結果直接寫到 `g_staged`（下一個 BATCH_MATMUL 讀的 K4 排列）。

### 21.1 為什麼

Opt D 上板的 profile（sample 0）：一筆 inference 56.5M cycles，ATTN 20.3M，全部在 CPU。

| 層 | 每層 | 內容 |
|---|---|---|
| 2 層完整算（2c 不成立） | 8.31M | 8 個 head × 125 列 × 125，CPU 一個元素約 66 cycles |
| 5 層 2c const_row | 0.70M | 算第 0 列，再 memcpy 999 次 |
| 最後一層（第 15 節，只算 token 0） | 0.13M | |

### 21.2 算法（和 `fast_softmax_rows` bit-exact）

一列 C 個 int8 x（C ≤ 128）：

1. v[c] = LUT[x[c] + 128]，m = max v，d = m − v[c]（0–255）。
2. sum = Σ acc(EXP0[d])，acc(e) = e < 0 ? 0 : (e + 2^11) >> 12。EXP0 就是 `softmax_table` 的 `exp0`，`acc` 是它的 `Rescale<12>`，所以 NPU 只要 EXP0 一張 table。
3. TFLM 的 `GetReciprocal(sum, 12)` 拆成整數運算：h = clz(sum)，hd = (sum << h) >> 1（= gemmlowp 的 `RoundingHalfSum(sum·2^h − 2^31, One)`），x = 48/17 + SRDHM(hd, −32/17)，三次 x += SAT_SHL2(SRDHM(x, 2^29 − SRDHM(hd, x)))，ss = SAT_SHL1(x)，e = 35 − h（= num_bits_over_unit + 31 − 8）。
4. out[c] = EXP0[d] < 0 ? −128 : clamp(RDBPOT(SRDHM(ss, EXP0[d]), e) − 128)。

SRDHM(a, b) = floor((a·b + 2^30) / 2^31)，RDBPOT 是 gemmlowp 的 `RoundingDivideByPOT`，SAT_SHL 是 `SaturatingRoundingMultiplyByPOT`。sum 至少是 acc(EXP0[0]) = 2^19、最多 128 · 2^19 = 2^26，所以 h 是 5–12，e 是 23–30。C model（`npu_emu.cc` 的 `sm_row`）一步一步照這個寫，`gen_sm_vectors.cc` 每個 case 都拿它和 TFLM 的 `reference_ops::Softmax` 比。

### 21.3 指令（funct7 bit 2 = 1，不看 bit 0、1）

| funct3 | 名稱 | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `SM_SET` | 參數編號 | 值 | 0 |
| 1 | `SM_LOAD` | table 的 byte address（word aligned） | | status，blocking |
| 2 | `SM_RUN` | | | status，blocking |
| 3–6 | 不做事 | | | 0 |
| 7 | `READ_CNT`（不管 funct7） | | | counter，SM 不會動到 |

| `SM_SET` 編號 | 名稱 | 限制 |
|---|---|---|
| 0 | `NPU_SM_SRC`：input，rows_in × C 個 int8 連續放 | word aligned |
| 1 | `NPU_SM_DST`：第 0 列輸出的 address | word aligned |
| 2 | `NPU_SM_STRIDE`：輸出一列的 bytes | 4 的倍數，< 65536 |
| 3 | `NPU_SM_COLS`：C | 1–128 |
| 4 | `NPU_SM_ROWS` | 1–1024 |
| 5 | `NPU_SM_MODE`：bit 0 = repeat | 其他 bits 不檢查 |

- table（`NPU_SM_TAB_BYTES` = 1280）：LUT[256] int8，接著 EXP0[256] int32（little endian）。`SM_LOAD` 之後一直留著，下一次 `SM_LOAD` 才換。
- repeat：只讀、只算第 0 列，寫到全部 rows 列，給 2c 的 const_row 用。rows_in = repeat ? 1 : rows。
- 第 r 列寫到 DST + r × STRIDE 的前 C 個 bytes，最後一個 word 用 WSTRB，列和列之間的 bytes hardware 不會碰。
- 參數用完整 32 bits 檢查，不合法回 status 2，不發 AXI request。AXI 出錯回 status 1，輸出可能寫了一部分。
- input 和輸出的範圍不能重疊：hardware 讀 input 會比寫輸出領先幾列。

### 21.4 Hardware

`softmax_engine.v` 裡三件事同時跑，共用 NPU 的 AXI master（`NPU.v` 依最後接收的指令切到 gemm、LN 或 softmax）：

- reader：整段 input 用一次 `axi_read_engine` 讀（BERT 是 1000 × 125 = 125,000 bytes），每個 beat 的 4 個 byte 各查一份 LUT（4 份 64 × 32 的 LUTRAM），寫進 512 bytes 的環形 buffer（IB，4 個 byte lane 各 128 entries）。IB 裡還沒算完的列不會被蓋掉：RREADY 跟著剩下的空間。
- compute：一列分四段。MAX、SUM、OUT 一個 cycle 處理一個 word（4 個元素）；IB 的列從 r × C 開始，不一定對齊，4 個 lane 各自算 address 再轉回 lane 0–3。EXP0 有 4 份（256 × 32 的 LUTRAM）。RECIP 用一個 signed 32 × 32 乘法器依序做 7 次 SRDHM。OUT 是 4 個 32 × 32 乘法器，結果寫進 output buffer（OB，兩個 slot，各 32 words）。
- writer：OB 的 slot 滿了就用 `axi_write_engine` 寫一列（ceil(C / 4) 個 beat）。compute 寫另一個 slot，所以寫回藏在下一列的計算後面。

一列的 cycles（C = 125，32 個 word）：MAX 34、SUM 37、RECIP 30、OUT 39，加上幾個 cycle 的狀態切換，約 142。

### 21.5 驗證和 simulation 的 cycle 數

- `gen_sm_vectors`：132 個 case，C model 和 TFLM 的 softmax 每個 byte 都一樣。包含 BERT 的 1000 × 125（stride 128）、repeat、C = 1–8、31、64、125、127、128 配 5 種 LUT（亂數、identity、常數、只有幾個值、單調），scale 從 0.001 到 100，最大的 1024 × 128（128 KB 的 input）。
- `sm_tb.v`（NPU top）：132 個 case 都 PASS（9 個參數不合法、17 個 repeat）。每一列的前 C 個 bytes 和 C model 一樣；dst 前後、列和列之間、最後一個 word 超過 C 的 bytes 都沒被動到。另外檢查 beats 數、AXI protocol（含 WSTRB 的位置）、17 次 AXI 錯誤注入之後重跑、35 次在 `SM_LOAD` 和 `SM_RUN` 之間插 gemm 的 RUN、`SM_SET` 不認得的編號、`SM_LOAD` 沒對齊、funct3 = 3–6、`READ_CNT` 不變。一半的 case 開 AXI stall。
- BERT 大小，沒有 AXI stall：1000 × 125 一次 `SM_RUN` 142,085 cycles（一列 142），repeat 40,187 cycles。CPU 一層是 8.31M 和 0.70M。
- `NPU_tb`、`ln_tb` 只改了 funct7 的 bit 2 一定給 0（bit 2 = 1 現在是 softmax 的指令）。`run_v2_sim.sh` 全部 PASS：`NPU_tb` 561 次 RUN（33 次 pack）、`ln_tb` 的 cycle 數和 Opt D 一樣，整個 NPU 的 Verilator lint 沒有 warning。多了 `softmax_engine` 之後 iverilog 跑 `NPU_tb` 慢了約 1.5 倍（約 1 小時 45 分）。

### 21.6 Driver（`integration-v3`）

- `npu_softmax_rows`（`npu_api.cc`）：檢查形狀和對齊、把 LUT 和 EXP0 放進 `g_smtab` 再 clean、clean input、對輸出做 `out_prepare`，送 `SM_SET` × 6、`SM_LOAD`、`SM_RUN`，最後 `out_finish`。不合法或 NPU 回錯就回 false。`npu_use_sm = false` 可以關掉做 A/B。統計在 `npu_stats.sm`。
- `fast_softmax_exp0`（`fast_ops.cc`）：回傳 `softmax_table` 的 `exp0`，和 CPU 用的是同一張。
- `run_attn`（`fusion.cc`）：交給 BATCH_MATMUL 的路徑（`g_staged`）裡，每個 column 的 LUT 內容都一樣時呼叫 `npu_softmax_rows`，const_row 用 repeat。BERT 的 int8 model 裡不同的 mask 值建出來的 LUT 都一樣，host model 的 6 種隨機 mask（含 padding、mask 全 0、值 1 和 2）都走 NPU，沒有 fallback。其他情況或 NPU 回錯就走原本的 CPU 迴圈，每一列重寫一次。
- `host_test` 加了 54 個 `npu_softmax_rows` 的 case：BERT 的形狀（1000 × 125、repeat、最後一層 8 列）、40 組隨機的 C、stride、repeat、scale，1024 × 128，和 10 種要回 false 的情況（C = 0、129，rows = 1025，stride 不是 4 的倍數、小於 C、65536，x 或 out 沒對齊，x 和 out 重疊，`npu_use_sm = false`）。結果和 `fast_softmax_rows` 比，列和列之間、輸出前後的 bytes 都不能變。
- `integration-v3` 的 `NPU_EMU_P=128 bash project_tests/run_host_test.sh`：model test 1,141、host test 837、fast ops 5,620、q8 example 371，15 個 mutant 全部抓到。host model golden 5/5，logits 和 Opt E 之前每個 bit 都一樣，400 筆隨機輸入（seed 1、7）也一樣。rv32 `make sw_build` 沒有 warning。

### 21.7 合成和板子

- 完整 SoC post-route（60 MHz，`hw-v3` `05d03dd`）：WNS +0.245 ns、WHS +0.010 ns。最慢的還是 reset 的 recovery path：`cpu_psr` → CPU BTB `valid_array` 的 async clear，0 層 logic，97% 是 routing。不是 reset 的最慢 path 是 CPU 的 register file → EX 的 jalr target，+1.059 ns。報表列出的 path 裡沒有 NPU 的。
- 資源：`softmax_engine` 3,088 LUT（其中 780 個 LUTRAM）、1,561 FF、21 DSP，沒有用 BRAM。整個 SoC LUT 41,831 → 44,881（70.8%），FF 37,469 → 39,067，DSP 177 → 198（82.5%），BRAM 83 個 tile 不變。
- 上板（2026-12-17，firmware 是 `integration-v3` `23c4c36`）：5 筆都 PASS，logits 和 Opt D 一樣。每一筆 39.38M、38.03M、38.13M、38.26M、38.41M，sample 1–4 平均 56.60M → 38.21M（−18.39M，−32.5%），0.637 s。五筆一共 3,203 ms（Opt D 4,735 ms）。
- profile（sample 0，38.17M）：MUL（8 組 ATTN）20.32M → 2.04M。完整算的兩層各 8.31M → 0.34M，const_row 的五層各 0.70M → 0.23M，最後一層 0.126M → 0.125M。`npu_stats.sm`：8 次呼叫、0 次 fallback，一共 1.05M，其中 NPU 在跑 0.65M，複製 table、cbo、`SM_SET` 0.40M。MUL 剩下的約 1M 目前推測是 CPU 建 LUT（每層約 0.12M，最後一層只有 8 列，幾乎全是這部分）。

## 22. v3 Opt F：bias 照 vector 索引，V FC 直接寫出 V^T（`gemm_engine.v`、`NPU.v`）

`SET_BIAS` 的 rs2 選 bias 的索引。rs2 = 1 時 RUN_Q8 的每個結果加 `bias[n]`（第 n 個 vector），不是 `bias[m]`。這樣 FC 可以反過來跑：A = activation（token），B = 權重的列，C 的第 n 列是第 n 個輸出 feature 對所有 token 的結果，也就是轉置過的輸出。BERT 的 V FC 這樣跑，直接寫出 probs × V 那個 BATCH_MATMUL 要的 V^T（K4 排列），CPU 不用再轉置。

### 22.1 為什麼

Opt E 上板的 profile（sample 0，38.17M）：BATCH_MATMUL 7.28M，其中 NPU 在跑的只有 1.15M。8 層的 probs × V 每層約 0.88M，大部分在 CPU：

- `build_yt`：把 V（每個 head 125 × 64）轉置成 64 × 128 放進 `g_Apad`，一層 64,000 bytes，再 clean 2,000 個 line。
- 每個 head 一次 `run_op`，每次都對整個合併的輸出（`(125 − 1) × 512 + 64` bytes，約 1,986 個 line）做 `out_prepare`，8 個 head 約 16K 個 cbo。
- `g_staged`（softmax 的輸出）clean 4,000 個 line。Opt E 之後 `g_staged` 是 NPU 寫的，沒有 dirty line，這個 clean 已經不需要。

後兩項只要改 driver。第一項要讓 NPU 直接寫出 V^T。

### 22.2 指令

| `SET_BIAS` 的 rs2 | 意思 | 限制 |
|---|---|---|
| 0（`NPU_BIAS_ROW`） | `x = acc + bias[m]`，讀 M 個 int32，和 Opt 3 一樣 | – |
| 1（`NPU_BIAS_VEC`） | `x = acc + bias[n]`，讀 N 個 int32 | N ≤ 512（`NPU_BIAS_VEC_MAX_N`） |
| 其他 | `RUN_Q8` 回 status 2 | – |

- rs2 用完整 32 bits 檢查，有沒有 bias（rs1 = 0）都檢查。RUN（funct7 = 0）不看 rs2。
- 舊的 firmware 送 `SET_BIAS` 時 rs2 = 0，所以舊的 firmware 可以直接在 Opt F 的 bitstream 上跑。
- `npu_cmd.h`：`npu_set_bias(p)` 送 rs2 = 0，新的 `npu_set_bias_vec(p)` 送 rs2 = 1。`NPU_IF_VERSION` = 6。
- bias 的 words 算在 LOAD_A（第 12 節），`bias[n]` 時是 N 個。

### 22.3 Hardware

- `gemm_engine.v`：bias buffer 從 256 個 words 加深到 512 個（distributed RAM）。讀 bias 的長度是 N 或 M。requant 讀 bias 的位址在 `bias[n]` 時是目前在算的 token（`cp_n_r`）。一個 token 的 M 個結果在 `cp_fin` 之前都進了 `requant_unit`，這段時間 `cp_n_r` 不變。
- `NPU.v`：多一個 32-bit register 存 `SET_BIAS` 的 rs2，參數檢查加上 rs2 的規則。

### 22.4 V FC 反過來跑的算法

V FC：`V[t][f] = requant(Σ_k (x[t][k] + in_off)(W[f][k] + w_off) + bias[f])`，t = token、f = 輸出 feature。反過來跑：

- A = x（125 列 × 512），B = W 的 512 列，N = 512，C 的列距 128 bytes：C[f][t] 就是 V^T。head h 的 64 列（f = 64h … 64h + 63）剛好是 probs × V 的 A（64 × 128，K4 排列）。
- a_off 不是 0 就不能 pack（第 19 節）。把 in_off 併進 bias：`Σ_k (x + in_off)(W + w_off) = Σ_k x (W + w_off) + in_off · (Σ_k W[f][k] + K · w_off)`，後面那項只和 f 有關，所以 `bias'[f] = bias[f] + in_off · (rowsum(W[f]) + K · w_off)`，a_off = 0、b_off = w_off。int32 的加減在 mod 2^32 下一樣，結果和 TFLM bit-exact。
- `rowsum(W[f]) + K · w_off` 用 NPU 算：RUN（int32）的 A = W、B = 一個全 0 的 vector、a_off = w_off、b_off = 1，C[f] 就是這個值。每個權重只算一次，存起來給之後的 inference 用。

### 22.5 Driver（`integration-v3`）

- `npu_fc_int8_vt`（`npu_api.cc`）：檢查形狀（batches ≤ 256、M ≤ 512、K % 4 = 0、batches ≤ `NPU_A_MAX_ROWS(K)`、輸出放得進 64 KB 的 `g_vt`），算好 `bias'`（cache 16 個權重），送一次 `RUN_Q8`（`npu_set_bias_vec`）。輸出留在 `g_vt`，列距 128 bytes。
- `plan_vt`（`fusion.cc`）：FC_HEADS 的輸出只給一個 BATCH_MATMUL 當 rhs、而且沒有 adj_x / adj_y 時，這個 FC 走 `npu_fc_int8_vt`。BERT 的 8 個 V FC 都是。BATCH_MATMUL 拿 `g_vt` 直接當 A，不用 `build_yt`；NPU 不能跑時把 `g_vt` 轉回原本的排列（`npu_fc_vt_unpack`），走原本的路徑。
- `kn_batch`：輸出是合併的（`[R][batches · C]`）或疊起來的（`[batches][R][C]`）時，整個 BATCH_MATMUL 只做一次 `out_prepare` / `out_finish`，每個 head 不再各做一次。`g_staged` 是 NPU softmax 寫的時候不 clean。
- `g_vt` 和 `g_staged` 平常不留 cache line：第一次用的時候整塊 drop 一次，之後 CPU 讀完就 drop，所以 NPU 寫之前不用 `out_prepare`。
- host model：golden 5/5，logits 和 Opt E 一樣；`compare_random.sh` 400 筆隨機輸入（seed 1、7）每個 bit 都一樣。一筆 inference 的 RUN 323 → 267 次，BATCH_MATMUL 的 A 複製 64 → 0 次。

### 22.6 驗證

- `run_v2_sim.sh` 全部 PASS：`NPU_tb` 585 次 RUN，C model 的 case 有 RUN 73 + 32 個、RUN_Q8 118 + 24 個（status 0 + status 2），其中 40 個 pack；9,929 個 CUSTOM-0 指令（含 4,666 個 `READ_CNT`），21,037 個 AR、6,192 個 AW burst。`ln_tb` 139 個 case、`sm_tb` 132 個 case、`dot_array_tb`（P = 4、32、64、128）、`axi_read_engine_tb`、`axi_write_engine_tb`、`requant_unit_tb` 都 PASS，整個 NPU 的 Verilator lint 沒有 warning。

## 23. v3 Opt G：A prefetch（funct7 = 8，`gemm_engine.v`、`NPU.v`）

`SET_PF` 告訴 NPU 下一個 A tile 的位址和列數。下一筆 RUN 讀 B、算、寫回的同時，把這個 tile 讀進另一個 A bank；再下一筆 RUN 的 A 是這個 tile 時就不讀 A，LOAD_A 只剩 bias。

### 23.1 為什麼

Opt E 上板的 profile（sample 0）：FC 的 NPU RUN 18.07M，其中 LOAD_A 6.67M。讀 A 的時候 dot array 沒事做。以 FFN up 的 tile（256 × 512，N = 125）來看，pack 之後每個 token 算 128 × 4 = 512 cycles，讀 B 只要 128 個 beat，AXI 每個 token 約有 380 cycles 空著，125 個 token 加起來約 47K cycles，讀下一個 tile 的 32,768 個 beat 夠用。

- 藏得住的：O FC 的第二個 tile、FFN up 的第 2–8 個 tile。上板時 FC 的 LOAD_A 從 6.67M 降到 4.83M（23.6）。
- 藏不住的：Q/K 的 head tile（64 × 512）和 FFN down（64 × 2048）每個 token 讀 B 和算差不多久，AXI 沒有空，prefetch 只是把 LOAD_A 從下一筆 RUN 的開頭移到這一筆 RUN 的最後。N = 1 的 RUN（const_row 的層、最後一層）也一樣。
- 每個 FC 的第一個 tile 還是要讀（`SET_PF` 只看同一個 FC 裡的下一個 tile）。

### 23.2 指令（funct7 bit 3 = 1，不看 bit 0–2）

| funct3 | 名稱 | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `SET_PF` | 下一個 A tile 第 0 列的 byte address，0 = 不 prefetch | 那個 tile 的 M | 0 |
| 1、2 | `SP_CAP`、`RUN_SP`（v3 Opt K，第 27 節） | | | |
| 3–6 | 不做事 | – | – | 0 |
| 7 | `READ_CNT`（不管 funct7） | counter 編號 | – | counter 的值 |

- `SET_PF` 只給下一筆 `RUN` / `RUN_Q8` 用：RUN 收到時就清掉，回 status 2 也一樣。
- rs1 ≠ 0 時 RUN 多檢查三件事：rs1 word aligned、1 ≤ rs2 ≤ 256、rs2 · ceil(K / 128) ≤ 1024。K 是這筆 RUN 的 K，下一個 tile 的 K 一定和它一樣。不符合就回 status 2，不發 AXI request。
- 讀完之後 NPU 記下 (address, M, K)。下一筆參數合法的 RUN 收到時，A 的 address、M、K 都一樣就用另一個 bank（hit），不讀 A；有一個不一樣就照原本讀 A（miss）。不管 hit 或 miss，記錄都清掉。
- 有 AXI 錯誤（status 1）的 RUN 不留記錄。回 status 2 的 RUN、LN、softmax 的指令都不動記錄。
- software 要保證兩件事：兩筆 RUN 之間 tile 的內容不變（hit 時算的是上一筆 RUN 讀進來的值），以及 tile 和讀它的那筆 RUN 的 C 不重疊。
- 舊的 firmware 不送 `SET_PF`，每筆 RUN 都 miss，行為和 Opt F 一樣。`npu_cmd.h`：`npu_set_pf(p, M)`，`NPU_IF_VERSION` = 7。
- `READ_CNT`：hit 的 RUN 的 LOAD_A 只有 bias 的 words。prefetch 的 beats 夾在 LOAD_B、COMPUTE、WRITE_C 中間，不另外算；token 都寫回了、prefetch 還沒讀完的 cycles 算 LOAD_A。C model 的理想值不算 prefetch 的 beats。

### 23.3 Hardware

- `gemm_engine.v`：A buffer 從一個 128 KB 變成兩個 bank，各 128 KB（各 32 個 RAMB36）。`bank_r` 是正在算的 bank，它的兩個 port 都拿來讀（Opt C 的 pack 一次讀兩列）；另一個 bank 的寫入 port 給 prefetch 用。LOAD_A 寫 `bank_r`。兩個 bank 的輸出用 `bank_r` 選。
- prefetch 和讀 B 共用 `axi_read_engine`，每次讀 512 bytes（128 個 beat）。讀 B 優先：下一個要用的 B 還沒讀而且 B buffer 有空位時不開始 prefetch；prefetch 正在讀時，B 等這 512 bytes 讀完。
- prefetch 有自己的寫入 counters，排法和 LOAD_A 一樣（每列從新的 entry 開始，第 20 節），跨過每次 512 bytes 一直往下算。
- token 都寫回、prefetch 也讀完才回 response。prefetch 讀到錯誤和讀 B 讀到錯誤一樣，回 status 1。
- hit 時 IDLE 直接進 TOKENS（有 bias 時先讀 bias），不經過 A_START、A_RUN。
- `NPU.v`：`SET_PF` 的兩個 32-bit register、參數檢查。RUN 回 status 2 時馬上把 rs1 清成 0；參數合法時等 `gemm_engine` 收下這筆 command（下一個 cycle）才清。

### 23.4 Driver（`integration-v3`）

- `matrix_times_vectors`（`npu_api.cc`）：每筆 RUN 前送 `SET_PF`，指向同一個 chunk 的下一個 tile，或下一個 chunk 的第 0 個 tile。A 在呼叫一開始就 clean 過，呼叫期間不會改。`copy_a` 時不送（`g_Apad` 每個 tile 都會重寫）。最後一筆 RUN 不送，所以呼叫結束之後 NPU 不會留記錄。
- `kn_batch`：每個 batch 的 A 都事先放好（`all_y`）時，每筆 RUN 讀下一個 batch 的 A。`run_op` 沒有送 RUN 就回來時補送 `SET_PF(0, 0)`，不讓它留給之後的 RUN。
- `npu_use_pf = false` 可以關掉做 A/B，`npu_stats.*.prefetches` 是送了幾次。
- host model（C model，P = 128）：一筆 inference 送 205 次 `SET_PF`（FC 149、BATCH_MATMUL 56）。LOAD_A 的理想 beats（C model 不算 prefetch 讀的部分）FC 5,205,760 → 1,011,456，BATCH_MATMUL 163,072 → 48,384。golden 5/5，`compare_random.sh` 400 筆隨機輸入（seed 1、7）和 Opt F 每個 bit 都一樣。
- `host_test`：多個 tile 的 FC（FFN up、FFN down、Q/K heads、N = 1、最後一個 tile 比較短）只有第 0 個 tile 讀 A；權重改掉再呼叫一次，結果是新的權重算的（C model hit 時用的是 prefetch 當下的內容，所以留下的記錄會被抓到）；BERT 的 probs × V^T 8 個 head 送 7 次。

### 23.5 驗證

- `NPU_tb` 只跑 prefetch 的 case：96 次 RUN（45 次 hit）、1,673 個 CUSTOM-0 指令、7,699 個 AR、267 個 AW burst，PASS。
- `run_v2_sim.sh` 全部 PASS：`NPU_tb` 676 次 RUN（C model 的 case 有 RUN 73 + 32 個、RUN_Q8 118 + 24 個，70 個 pack，40 次 prefetch hit）、11,600 個 CUSTOM-0 指令（含 5,394 個 `READ_CNT`）、28,903 個 AR、6,411 個 AW burst。`ln_tb` 139 個 case、`sm_tb` 132 個 case、`dot_array_tb`（P = 4、32、64、128）、`axi_read_engine_tb`、`axi_write_engine_tb`、`requant_unit_tb` 都 PASS，整個 NPU 的 Verilator lint 沒有 warning。
- 合成（60 MHz，`hw-v3` `e8efc18`）：WNS +0.228 ns、WHS +0.011 ns，最慢的是 reset 的 recovery path（`cpu_psr` → CPU register file 的 async clear）。LUT 46,411（73.2%）、FF 41,479（32.7%）、BRAM 115（85.2%）、DSP 199（82.9%）。

### 23.6 上板

2026-12-18，bitstream 是 `hw-v3` `e8efc18`（含 Opt F），firmware 是 `integration-v3` `e79f7aa`（Opt F、Opt G 的 driver）。下面是 Opt F 和 Opt G 一起的結果。選單 `t` 五筆都 PASS。

| | Opt E | Opt F + G | 差 |
|---|---|---|---|
| sample 0 | 39.38M | 32.03M | −7.34M |
| sample 1–4 平均 | 38.21M | 29.86M | −8.34M（−21.8%） |
| 每筆時間（60 MHz） | 0.637 s | 0.498 s | −0.139 s |
| 五筆一共 | 3,203 ms | 2,524 ms | |

profile（sample 0，29.83M）：
- BATCH_MATMUL 7.28M → 1.65M：V FC 直接寫出 Vᵀ、每個 BMM 只做一次 `out_prepare`（Opt F）。`npu_stats.bmm` 2.38M → 1.41M，cbo 的 line 從 52K + 119K 變成 8K + 22K。
- FULLY_CONNECTED 20.39M → 18.01M：NPU 的 `load_a` 6.67M → 4.83M（187 次 RUN 裡 149 次有 prefetch），`load_b` 1.29M → 0.96M。
- MUL（8 組 ATTN）2.04M → 1.75M，ADD（17 組 LN_NPU）7.35M → 7.36M 不變。
- Log 在 integration 資料夾的 `Platform/build/board_logs/20261218-011626_optG.log`。
- host（`run_host_test.sh`，`NPU_EMU_P=128`）：model test 1281/1281、host test 865/865、fast ops 5620/5620、q8 371/371，ASan/UBSan 沒有錯，20 個 mutant 都抓到。

## 24. v3 Opt H：一條指令 clean / inval 一整段（CPU 的 `dcache_pro.v`、`MEM.v`、`Control.v`）

NPU 讀寫 memory 之前，driver 要把那一段的 cache line 寫回或丟掉（第 12.5 節）。原本每個 line 一條 `cbo.clean` / `cbo.inval`，走 LSU 和 MMU 的 slow path。這一節加一條 CPU 指令，D-cache 自己掃過那一段用到的 set，一個 cycle 一個 set。

### 24.1 為什麼

Opt E 上板的 profile（sample 0）：一筆 inference 的 cbo 有 FC 108K + 108K、BATCH_MATMUL 52K + 119K、LayerNorm 58K + 30K、softmax 8K + 28K 個 line（clean + inval）。LayerNorm 的 out phase 只有 `out_prepare`，0.28M cycles 做 30K 個 inval，一個 line 約 9.3 cycles；setup phase 0.65M cycles 做 58K 個 clean，一個 line 約 11 cycles。Opt F 之後 BATCH_MATMUL 剩約 8K + 22K、softmax 約 8K + 0（host model），合計還有約 34 萬個 line，目前推測約 3.4M cycles。

### 24.2 指令（custom-1，opcode `0101011`，R-type）

| funct3 | 動作 |
|---|---|
| 0 | clean：寫回範圍內 dirty 的 line，line 留著 |
| 1、3 | flush：寫回範圍內 dirty 的 line，再把範圍內的 line 丟掉 |
| 2 | inval：範圍內的 line 直接丟掉（dirty 的內容不寫回，和 `cbo.inval` 一樣） |

- funct7 = 0、rd = 0。rs1 = 第一個 byte，rs2 = 最後一個 byte 的下一個。範圍是和 [rs1, rs2) 有重疊的每一條 line，也就是 line address `rs1 / 32` 到 `ceil(rs2 / 32) − 1`。rs2 ≤ rs1 時什麼都不做。
- inval 也會丟掉頭尾只有一部分在範圍內的 line，所以 inval 只用在對齊的範圍（和每個 line 一條 `cbo.inval` 一樣）。
- 指令做完才算完成（和 fence.i 一樣是 blocking 的 mem op），下一個 mem op 要等它。driver 在後面接一條 `lw zero, 0(sp)`：這條 load 要等 walk 做完才會開始，後面的指令（例如 NPU 的指令）又排在這條 load 後面，所以 NPU 一定看到寫回之後的 memory。
- 沒有 Opt H 的 CPU 不認得這條指令，所以用了它的 firmware 只能在 Opt H 的 bitstream 上跑。`npu_use_cbo_range = false` 時 driver 照舊每個 line 一條 cbo，任何 bitstream 都能跑。

### 24.3 Hardware

- `Control.v`：decode 這條指令，`mem_ctrl` = `4'b1110`（bit 2:1 = 11，和 fence.i 一樣算 mem op，不寫 register）。
- `MEM.v`：dispatch 時存下 `lo = rs1[31:5]`、`hi = (rs2 + 31) >> 5`（28 bits）和 funct3 解出的 write back、invalidate 兩個 bit，送一個 level 的 request 給 `dcache_pro`，等到和 fence.i 共用的 `clean_done` 才完成。這條指令不經過 LSU。
- `dcache_pro.v`：沿用 fence.i 的 walk（`CL_SCAN` → `CL_WM` → `CL_WMEND`）。range 時 walk 從 `lo` 的 set 開始，做 `min(hi − lo, 512)` 個 set（index 到 511 之後繞回 0）。每個 set 兩個 way 的 `{tag, set}` 和 [lo, hi) 比較；在範圍內、dirty、要寫回的 line 照 fence.i 的方式寫回再清 dirty，同一個 set 重新看一次；沒有要寫回的 line 時，要 invalidate 就在這個 cycle 把範圍內的 line 的 valid、dirty 清掉，換下一個 set。`hi ≤ lo` 時直接回 done。fence.i 走同一段 logic，範圍是整個 cache、只寫回。
- Cycles：dispatch 到完成約 `min(line 數, 512) + 3`，加上寫回的 line。一個 4,000 個 line 的 activation 從約 40K cycles 變成約 520 cycles。

### 24.4 驗證（`tb/run_cbo_eq.sh`）

從 git 取出改之前（`e8efc18`）的 `Backend_top`、`Decode`、`Control`、`MEM`、`dcache_pro`，module 名稱加上 `_old`：

- `tb/cbo_eq_tb.v`：從 `tb/ras_eq_tb.v` 改來。新舊兩個 `Backend_top` 吃同樣的隨機指令和 bus 回應（包括 fence.i、`cbo.*`、NPU 指令、隨機的 32-bit word，只是不產生這條新指令的 encoding），每個 cycle 比對所有輸出，每 1000 cycles 比對 register file。
- `tb/cbo_range_tb.v`：同一串隨機操作做成兩個程式，舊的 CPU 每個 line 一條 cbo，新的 CPU 用這條指令。操作有 sw / sb、連續寫一整段（兩個 way 都 dirty）、lw（累加到一個 register）、三種 cbo、fence.i、整個 cache 的 clean（舊的用 fence.i）、NPU 指令（tb 在 `NPU_start` 時直接改 memory，模擬 NPU 寫入）。兩邊各自有 memory 和隨機延遲，跑完 memory 和 register 要一樣。範圍有空的、一兩個 line、剛好 512、超過 512、set index 繞回 0、頭尾不對齊。另外檢查 NPU 指令開始時 walk 已經做完。

`bash tb/run_cbo_eq.sh 4 300000 300` 和另外 6 個 seed 的 `cbo_range_tb`（各 300 個操作）都 PASS：

- `cbo_eq_tb`：4 個 seed × 300,000 cycles，每個 seed 約 320 次 fence.i 的 walk、9,800–15,600 個 `cbo.*`、約 950 個 NPU 指令，輸出和 register file 都一樣。
- `cbo_range_tb`：10 個 seed 一共 699 條 range 指令（233,484 個 line），其中 47 個空的、207 個超過 512 個 line、35 個 set index 繞回 0、555 個頭尾不對齊，另外 69 次整個 cache 的 clean、270 次 NPU 寫入。兩邊寫回 memory 的 line 數都一樣（共 15,261 個），最後的 memory 和 register 都一樣。一條 range 指令從 dispatch 到完成最長 3,416 cycles（含寫回）。
- 每個 seed 的舊程式約 45,000–67,000 條指令，新程式約 2,700–5,800 條。
- `verilator --lint-only -Wall`（`Backend_top`）：多出來的 warning 只有 `range_end_p31[4:0]` 沒用到。

### 24.5 Driver（`integration-v3`）

- `npu_api.cc`：`cache_clean`、`cache_inval` 一次送一條，`out_prepare` 中間完整的 line 一條 inval（頭尾不完整的 line 照舊 `cbo.clean`）。`out_finish` 只有頭尾兩個 line，照舊。`npu_stats` 的 `clean_lines` / `inval_lines` 照舊算 line 數。
- host 端 cbo 本來就是空的，所以 host model 和 host test 不受影響。`run_host_test.sh`（`NPU_EMU_P=128`）：model test 1281/1281、host test 865/865、fast ops 5620/5620、q8 371/371，ASan/UBSan 沒有錯，20 個 mutant 都抓到，`npu_stats` 的 line 數和 Opt G 一樣。
- rv32 `make sw_build` 沒有 warning；`npu_api.o` 裡每一處都是 `.word 0x00b5002b`（clean）或 `0x00b5202b`（inval）後面接 `lw zero, 0(sp)`。

### 24.6 合成和上板

Opt H 和 Opt I 一起合成、一起上板（`hw-v3` `31abf31`，firmware 是 `integration-v3` `eddfcf5`），總數見第 25.7 節。

- 合成（60 MHz）：WNS +0.044 ns、WHS +0.013 ns。最慢的 path 是 CPU 的 `m_EX_MEM` 的 `mem_ctrl` → D-cache 的 stall → instruction queue 的 CE，就是第 18 節提到的那條。Opt H 在這條 path 上多了一個 `mem_ctrl` 的解碼，slack 從 Opt D 的 +0.575 ns 變成 +0.044 ns，60 MHz 還是有過。
- 上板 profile（sample 0）：cbo 的 line 數和 Opt G 一樣，每個 line 的 cycle 變少：

| | Opt G | Opt H + I |
|---|---|---|
| FC 的 `cycles − run`（cbo 和 driver） | 2.02M | 0.14M |
| LN setup（clean in1、in2、γ、β） | 0.65M | 0.09M |
| LN out（`out_prepare`） | 0.28M | 0.02M |
| BMM 的 `cycles − run` | 0.24M | 0.10M |
| softmax 的 `cycles − run` | 0.14M | 0.05M |

加起來約 −2.9M（預估是 3.4M）。

## 25. v3 Opt I：LayerNorm 每一列的 MEAN、VAR 在 NPU 量化（`ln_engine.v`）

pass 1、pass 2 的元素迴圈做完之後，NPU 自己把每一列的 S 量化成 int8：pass 1 是 MEAN（同時寫進 MEAN[r]），pass 2 是 VAR。算法是 `fast_ops.cc` `mean_quant` 的 Q32 判斷，判斷不了的列（離四捨五入的邊界太近）留給 CPU 照原本的方式算。

### 25.1 為什麼

Opt E 上板的 profile：LayerNorm 7.35M 裡，CPU 每一列的處理（`npu_stats.ln` 的 `rows`）有 2.45M。17 組 LayerNorm × 125 列 × 2 次（MEAN、RSQRT 前的 VAR），一次約 576 cycles：`LN_RD_SUM`、`mean_quant`（n = 512 時走整數模擬 float 的 exact path，有好幾次 64-bit 的變數 shift 和 `__clzdi2`）、`LN_SET_MEAN` / RSQRT 的 memo、`LN_SET_RS`。

### 25.2 指令

- `LN_SET` idx 8–11：MEAN 的 `K_LO`、`K_HI`、`B_LO`、`B_HI`；idx 12–15：VAR 的同樣四個。k = sign extend `{K_HI[10:0], K_LO}`（43 bits），b = sign extend `{B_HI[20:0], B_LO}`（53 bits），其他 bits 不看。driver 送的是 `mean_quant_init` 算好的 `MeanQuant::k`、`::b`（`::fast` 時 |k| < 2^42、|b| < 2^52）。這幾個 idx 以前是忽略的。
- `FLAGS`：bit 1 = pass 1 最後量化 MEAN，bit 2 = pass 2 最後量化 VAR，[15:8] = MEAN 的 output zero point，[23:16] = VAR 的 output zero point（int8）。舊的 firmware 只送 0 或 1，行為不變。
- `LN_RD_Q`（funct3 = 5）：rs1 = row（< 128，其他值回 0），rd = `OK[row] << 8 | (uint8_t)Q[row]`，OK = 0 時 Q = 0。以前 funct3 = 5 不做事、回 0。
- 開著的 pass 狀態是 0 時，第 0 到 R − 1 列的 Q、OK 都會更新；pass 1 OK 的列同時寫 MEAN[r]。沒開、或 pass 回錯時 Q、OK 不變。
- `npu_cmd.h`：`NPU_LN_MQ_K_LO(i)` 等、`NPU_LN_FLAG_MQ_MEAN`、`NPU_LN_FLAG_MQ_VAR`、`NPU_LN_FLAGS_ZP(zp_mean, zp_var)`、`npu_ln_rd_q(row)`。`NPU_IF_VERSION` = 8。

### 25.3 算法和正確性

TFLM 的 MEAN（`reduce.h` `QuantizedMeanOrSum`，`compute_sum` = false）：`z = fl(fl(fl(sum / n) · scale) + bias)`，`out = clamp(TfLiteRound(z) + zp)`，scale、bias 是 float。NPU 算（單位 2^-32）：

```
p = S·k，t = p + b + 2^31，fl = t >> 32，frac = t mod 2^32
dist = min(frac, 2^32 − frac)                    // t 到最近的 2^32 倍數的距離
margin = ((3|p| + |b|) >> 23) + 2^16
OK = dist > margin 而且 −2^16 < fl < 2^16，Q = clamp(fl + zp, −128, 127)
```

- 令 r = S·scale/n + bias（實數）。k、b 是 double 算出來再四捨五入，所以 p + b 和 r·2^32 差最多 |S|·(1/2 + 2^-11) + 1/2 < 2^15 + 2（|S| ≤ 2^16）。
- float 的三次 rounding（`sum / n` 的 sum、n 都能用 float 精確表示）讓 z 和 r 差最多 (3|S·scale/n| + |bias|)·2^-24·(1 + 2^-22)，換成這個單位小於 (3|p| + |b|)·2^-24·1.0001 + 0.01。
- margin 比兩者加起來大（float 那一項留了 2 倍）。dist > margin 時 r + 1/2 和 z + 1/2 都在同一個整數區間的內部：z 不是 .5，`TfLiteRound(z)` = floor(z + 1/2) = fl。|fl| < 2^16 時加 zp 和 clamp 在 float 裡也是精確的。
- `fast_ops.cc` 的 CPU fast path 用的是比較鬆的 `((|p| + |b|) >> 20) + 2^20`。BERT 的 VAR（scale 的比值約 120–1500，bias 很大）用那個 margin 時，有 1–54% 的列判斷不了；這裡的 margin 讓 VAR 判斷不了的列降到 0–13%。

### 25.4 Hardware

- `ln_engine.v`：元素迴圈做完、FLAGS 對應的 bit 開著時進 `STATE_MQ`，一列 5 個 cycles（讀 S、乘、加 b 和 |p|、3|p| + |b|、比較並寫回），125 列約 625 cycles。18 × 43 bits 的乘法交給合成工具（合成後多 3 個 DSP），其他是加法和比較。
- Q、OK 存在 128 × 9 bits 的 distributed RAM。`sum_mem` 多一個讀出口（MQ 用），`mean_mem` 的寫入口多一個來源（CPU 只在 IDLE 寫，不會同時發生）。
- `NPU.v`：funct3 = 5 讀 Q。

### 25.5 驗證

- C model（`npu_emu.cc` 的 `npu_emu_ln_mq`）和 TFLM 的 float MEAN 比（`npu_model_test.cc` 的 `test_ln_mq`）：BERT 的 4 組參數（MEAN of x、3 組 VAR）、n = 256、128、125 的版本、1,500 組隨機參數。每組參數窮舉結果落在 [−140, 140] 的每一個 sum（超過 20,000 個時隨機取 20,000 個），再加 1,000 個全範圍的隨機 sum 和 400 個 .5 邊界兩側各 2 個 sum。OK 的結果全部和 TFLM 一樣，OK = 0 時 Q = 0。BERT 的 MEAN of x 有 99.8% 的 sum OK，3 組 VAR 分別是 100%、87%、93%。
- 拿掉 margin 比較的 mutant（`MUT_LN_MQ_NO_MARGIN`）會錯 347 個 check，`run_host_test.sh` 的 mutant 變成 21 個。
- `ln_tb`：`gen_ln_vectors` 多了 33 個開量化器的 case（BERT 大小、128 列一半是 tie、k、b 的極值、`K_HI`、`B_HI` 的高位亂填、只開 MEAN 或只開 VAR），716 列的 `LN_RD_Q` 和 C model 一樣，其中 54 列 MEAN 由 tb 補送；`LN_RD_Q` 的 row ≥ 128 讀回 0。BERT 大小的 case 開量化器後 pass 1 從 80,498 變成 81,100 cycles，pass 2 從 64,048 變成 64,646 cycles。全部 171 個 case PASS，整個 NPU 的 Verilator lint 沒有 warning。

### 25.6 Driver（`integration-v3`）

- `layernorm_body`（`npu_api.cc`）：`NpuLnJob` 的 `mq_ok[i]`（`MeanQuant::fast`）而且 k、b、zp 在範圍內時送 idx 8–15 和 FLAGS 的 bit。pass 1 之後每一列讀 `LN_RD_Q`，OK = 0 的列照舊 `LN_RD_SUM` → `mean_of_sum` → `LN_SET_MEAN`。pass 2 之後 OK 的列用 VAR 查 RSQRT 的 memo（`rs_of_var`），其他列照舊 `rs_of_sum`。`npu_stats.ln` 多 `mq_rows`、`mq_cpu_rows`。
- `fusion.cc`：`ln_rs_of_sum` 拆成 `ln_rs_of_var`（memo）加上 `mean_quant`。`run_ln_npu` 把兩個 `MeanQuant` 的 k、b、zp 放進 job。
- `npu_use_ln_mq = false` 時每一列都由 CPU 算（舊的 bitstream 用這個）。
- host model（`NPU_SW_EMU`，`NPU_EMU_P` = 128）：5 個 public sample 的 golden 都 PASS，`compare_random.sh` 200 筆的 logits 和 Opt G 的 binary 一樣。每筆 inference 要算 MEAN、VAR 的 3,754 列裡，NPU 量化 3,485–3,504 列，CPU 補 250–269 列（`host_main.cc` 的 `npu ln` 那一行會印）。`run_host_test.sh` 全部 PASS，21 個 mutant 都抓到。rv32 `make sw_build` 沒有 warning。

### 25.7 合成和上板

- 合成（60 MHz，`hw-v3` `31abf31`，含 Opt H）：timing 見第 24.6 節。`ln_engine` LUT 4,069 → 4,793、FF 3,216 → 3,637、DSP 40 → 43。整個 SoC LUT 46,411 → 47,799（75.4%），FF 41,479 → 41,978，DSP 199 → 202（84.2%），BRAM 115 不變。
- 上板（2026-12-18，firmware 是 `integration-v3` `eddfcf5`）：選單 `t` 五筆都 PASS。

| | Opt G | Opt H + I | 差 |
|---|---|---|---|
| sample 0 | 32.03M | 27.22M | −4.81M |
| sample 1–4 平均 | 29.86M | 25.12M | −4.75M（−15.9%） |
| 每筆時間（60 MHz） | 0.498 s | 0.419 s | −0.079 s |
| 五筆一共 | 2,524 ms | 2,128 ms | |

- Opt I 的部分（sample 0 profile）：LN 的 `rows` 2.42M → 0.64M（−1.78M）。3,754 列裡 CPU 補 269 列，和 host model 一樣。NPU 跑 LN 的時間 3.50M → 3.52M。
- profile（sample 0，24.83M）：FULLY_CONNECTED 15.92M（64%）、ADD（17 組 LN_NPU）4.76M（19%）、MUL 1.67M、BATCH_MATMUL 1.39M、其他 0.99M。FC 裡 NPU 的 compute 10.02M、`load_a` 4.78M。
- Log 在 integration 資料夾的 `Platform/build/board_logs/20261218-020614_optHI.log`。

## 26. v3 Opt J：AXI 4-outstanding burst 與 90 MHz timing 優化

這輪不改 ISA、不改 NPU 指令 interface，現有 firmware 不用改 driver，只要把 `PLATFORM_CLOCK_HZ` 調到對應頻率就能直接跑。

### 26.1 為什麼

Opt H + Opt I 在 60 MHz 上板是 25.12M cycles（0.419 s）。當時 SoC 頻率被原本 CPU 的 critical path 卡在 60 MHz（WNS +0.044 ns），而且 NPU 的 `axi_read_engine` 與 `axi_write_engine` 一次只發一筆 AXI4 burst，每次 burst 之間都會等完一整段 DDR 加 SmartConnect 的 round-trip latency，頻率拉高後這段等待佔比會更大。這輪同時把 AXI engine 改成多筆 outstanding burst，並把 NPU 與 CPU 的長 path 切開，目標先在 90 MHz 過 timing。

### 26.2 NPU 修改

- `axi_read_engine.v`、`axi_write_engine.v`：加入最多 4 筆 outstanding burst 的佇列（`MAX_OUT = 4`）。讀引擎可連續預發最多 4 個 AR，在 R channel 無空檔銜接下一筆 burst；寫引擎允許最多 4 筆還沒收到 BRESP 的 AW/W，並累積錯誤旗標。`gemm_engine`、`ln_engine`、`softmax_engine` 共用這兩個 module。
- `gemm_engine.v`：A prefetch 在 token 進行中每次發 1,024 bytes，等所有 token 的 B 讀完後把剩下的 `pf_left_r` 一次送完。送進 96 顆 BRAM 的寫入資料 register 複製成 4 份 `beat_d_*_r`，降低高扇出負載。
- `dot_array.v`：S1 的控制訊號與 `a_off`、`b_off` 複製成 16 組本地 register，不增加 latency。
- `ln_engine.v`：`LN_SET` 輸入端加 1 個 register，範圍檢查改寫成不經進位鏈的比較。
- `NPU.v`：新增 1 個 cycle 的 `STATE_CHECK`，把 `a_chunks = M · ceil(K/128)` 與 `pf_chunks = pf_m · ceil(K/128)` 的乘法和上限比較拆開，`NPU_tb.v` 的 `RUN_OVH` 從 4 改成 5。另外在 `NPU` top 的 `rst_top_n` 與三個子引擎入口各放 1 個同步 reset register，把 `cpu_psr` 跨晶片到 NPU 的 async reset 扇出從 785 降到 4。

### 26.3 CPU 修改

全部屬於微架構內部 timing 調整，不改動 ISA、register 語意、memory map 或 AXI interface，對任何 public 或 hidden 程式維持行為等價。

- **第一輪（Opt J2，12 個檔案）：**
  - `Register.v`：寫回從 negedge 改成 posedge，並補上 WB 到 ID 的 bypass，把半週期路徑改回全週期。
  - `DIV_Reg.v`、`SRTDivider.v`：移除約 6,405 個資料 register 的 async reset，除法器進出端各補 1 個 register，latency 多 2 cycles。
  - `ALU.v`、`ALU_top.v`、`BranchUnit.v`：合併加減法進位鏈，並共用 33-bit signed/unsigned 比較器。
  - `Exec.v`、`EX_MEM_Reg.v`、`MEM.v`、`Backend_top.v`：`mem_fast_elig` 提前在 EX 算好存進 `EX_MEM_Reg`，`Backend_top` 停用 combinational 的 `mem_confirmed_hit_i` 並固定接 `1'b0`。
  - `CPU.v`、`tag_block19bx256.v`：移除 `rst_n` 上的 `mark_debug`。Backend 到 Frontend 的 `redirect`、`invalidate`、`resolve` 加 1 個 register，在 `fe_redirect_valid_r` 為 1 的該 cycle 把 `inst_rdy_i` gate 成 0，避免讀到錯路指令；I-cache tag 輸出端加 1 個 register。
- **第二輪（Opt J3，處理 90 MHz 第一輪 post-route 剩餘的 3 條瓶頸）：**
  - `PipelineCtrl.v`、`lB_queue.v`：`req_inst_o` 改成 `inst_rdy_i & ~admit_stall`，拿掉 `~redirect_flush`；該 cycle 仍由 `ID_clear` squash，下一個 cycle 由 `CPU.v` flush `Inst_buf` 並把 `inst_rdy_i` 擋成 0。`lB_queue.v` 的 `accept` 改成 `~full`，因為 `Fetch_ctrl` 在 `almost_full = 14` 就會停抓，同時把 `ram_q` 寫入從 async reset 與 flush 區塊分離，移除 `req_inst_o` 到 1,040 個 `ram_q` CE 的 22 層路徑。
  - `dcache_pro.v`：加入 `LOOKUP` 與 `CL_RD` 兩個 state。`IDLE` 只讀 512-entry LUTRAM 的 `tag`、`vld`、`dty`、`lru` 進 register，下一個 cycle 到 `LOOKUP` 再比對並驅動 `cpu_wr`、`wr_vld`、`wr_dty`、`do_lru`。`cbo range` 與 `fence.i` 先在 `CL_RD` 鎖存 LUTRAM，再到 `CL_SCAN` 做 28-bit `[range_lo, range_hi)` 比較。`WM`、`WMEND`、`RMEND`、`RECOMP` 全改用 `hold_lru`，`cpu_data_o` 改用 registered `data_o_sel` 選 way。
  - `CPU.v`：Frontend 與 Backend 各加 2 個串聯的同步 reset register（`rst_s1_*_n` 到 `rst_*_n`），兩側在同一個 cycle 進入與離開 reset，消除 `cpu_psr` 跨晶片 async recovery 違規。

- **第三輪（Opt J4，處理 90 MHz 第二輪剩餘的 `m_RAS` 路徑，WNS −0.343 ns、229 endpoints）：**
  - `RAS.v`：`stack[sp] <= id_pc_p4`（256 個 FF）改以 `en & ~hold & is_call & (sp != DEPTH)` 寫入，不接 `~redirect_flush`；`sp` 仍看 `fire = en & ~clear`。因為有效內容在 `stack[0..sp-1]`、`stack[sp]` 是還沒用到的空位，行為與原本每個 cycle 一致，將 229 個違規 endpoint 移出 `redirect_flush`。
  - `Exec.v`、`ID_Reg.v`：`BranchUnit` 直接吃 `current_fwd_data1/2`（branch 永遠在 `started == 0` 的第一個 cycle 完成，略過 `held_fwd_data` mux）；`Exec.v` 9 組純資料 register 與 `ID_Reg.v` 的 `reg_pc`、`reg_pc4` 拿掉多餘的 `clear`。
- **第四輪（Opt J5，處理 90 MHz 第三輪剩餘的 50 個 endpoints，WNS −0.084 ns）：**
  - `DSP_Multiplier.v`：改為 3 個 stage 的管線化 33 × 33 signed multiplier（輸入鎖存進 `a_r`/`b_r`，下一 stage 用 4 顆並行 DSP48E1 算 4 塊 partial product 且 datapath 不接 async reset，第三 stage 加總輸出 `dsp_p`），維持 4 顆 DSP，將 9.74 ns 路徑壓到約 3.5 ns。
  - `BranchUnit.v`：將 7-input 的 `case (cmp_op)` 化簡為 `(use_lt ? lt_w : eq_w) ^ cmp_op[0]`，減少 1 層 LUT 與繞線。
  - `ForwardUnit.v`、`Exec.v`：改輸出獨立的 1-bit `EX_fwd*_mem` 與 `EX_fwd*_wb` 並加 `max_fanout = 16`；`Exec.v` 再移除 15 個已由 `pc_valid_o` 保護的非 hazard register 的 `clear`（含原本 −0.084 ns 的 `reg_is_npu`）。

### 26.4 驗證

- Verilator `--lint-only`（`NPU` 與 `CPU`）：0 新增 warning。
- NPU：`NPU_tb` 683 次 RUN（含 73 + 32 個 RUN 與 118 + 24 個 RUN_Q8 C model case、70 次 pack、47 次 prefetch hit；改完 `NPU.v` 同步 reset 後重跑 prefetch 93 次 RUN）、`ln_tb`（171 case、32 次 AXI 錯誤、43 次 GEMM RUN、716 列 `LN_RD_Q`）、`sm_tb`（132 case、17 次 AXI 錯誤、36 次 GEMM RUN）、`axi_read_engine_tb`（1,154 runs，測 slave depth 1 與 4）、`axi_write_engine_tb`（204 runs）、`dot_array_tb`（P = 4、32、64、128）、`requant_unit_tb`（590,400 outputs）全部 PASS。
- 外部記憶體延遲測試 `npu_out4_tb`：FFN down tile 在 60 MHz 少 17.5%、100 MHz 少 24.6%，`load_a` bus 效率 99.9%。
- CPU 差異驗證：
  - `DSP_Multiplier` 單元測試：4 種 opcode × 256 組極端邊界值加上 20,000 筆隨機（共 21,024 筆）全部 PASS。
  - 全 `CPU`（Frontend + Backend + I/D-cache + BTB + RAS + `lB_queue`）隨機程式差異測試 12 個 seed × 300 blocks，涵蓋 ALU、RAW、BTB、RAS、分支、cache hit/miss/evict、MUL/DIV、CBO 與 CBO range、自修改程式與 `fence.i`、MMIO/NPU，對比 `HEAD` 原版 `CPU` 結果 12/12 PASS，x1–x31、DRAM、MMIO log 每個 bit 都一致。
  - `cbo_range_tb` 對比 `e8efc18` 全數 PASS，write-back 次數、記憶體與 `x19` checksum 全部一致。

### 26.5 合成與上板（90 MHz）

- 合成（90 MHz post-route，2026-12-18，`make prog`）：WNS **+0.182 ns**（0 / 173,600 failing endpoints）、WHS **+0.007 ns**（`clk_out2` 為 +0.086 ns，0 violation）。整個 SoC 46,801 LUT（73.8%）、44,405 FF（35.0%）、115 BRAM（85.2%）、202 DSP（84.2%）；NPU 18,731 LUT（LUTRAM 1,900）、14,564 FF、80 RAMB36 + 32 RAMB18、198 DSP。
- 上板（2026-12-18，90 MHz）：`l → a` 全部 PASS（CPU 16/16、NPU interface v8 全部 PASS），選單 `t` 五筆 Golden Test 全部 PASS，logits 與 60 MHz Opt H + I 一致。

| | Opt H + I（60 MHz） | Opt J（90 MHz） | 差 |
|---|---|---|---|
| sample 0 | 27.22M（0.454 s） | 26.64M（0.295 s） | −0.58M（−35.0% 時間） |
| sample 1–4 平均 | 25.12M（0.419 s） | 24.27M（0.270 s） | −0.85M（−35.6% 時間） |
| 五筆合計 | 2,128 ms | 1,374 ms | −754 ms（−35.4%） |

- profile（sample 0，24.21M，268 ms）：FULLY_CONNECTED 14.37M（59.3%，NPU `compute` 10.02M、`load_a` 4.78M → 3.31M、`load_b` 0.56M、`write_c` 0.06M）、ADD（17 組 LN_NPU）5.03M（20.7%，`ln.run` 3.41M、`ln.rows` 0.86M）、MUL 1.92M（7.9%，`sm.run` 0.66M）、BATCH_MATMUL 1.51M（6.2%，`bmm.run` 1.21M）、TANH 0.50M、GATHER 0.39M。

## 27. v3 Opt K：FFN 第二個 FC 跳過 0（funct7 = 8，`sparse_unit.v`、`dsp_lane.v`、`dot_array.v`、`gemm_engine.v`）

FFN 是兩個 FC：up（512 → 2048，後面接 ReLU）和 down（2048 → 512）。ReLU 之後大部分是 0，0 乘權重不影響結果。這一節讓 NPU 在算 up 的時候記下哪些輸出不是 0，算 down 的時候只讀、只算用得到的權重。

### 27.1 為什麼

- down 的輸入 zero point 在 8 層都是 −128，權重的 zero point 是 0，所以輸入是 −128 的那一項 `(x + 128) · w` 剛好是 0。跳過它對任何輸入都和完整計算一樣，不是近似。
- 五筆 golden sample 平均只有約 8% 的輸入不是 0：第 0 層約 23–25%，第 1 層約 12–14%，其他層 3–8%。隨機輸入也差不多。
- 有些 k 在 125 個 token 裡都是 0，那一個 k 的權重連讀都不用讀。五筆平均約 39% 的 k 用得到。
- 原本 down 每層要讀 1 MB 權重、每個 token 算 4,096 cycles，8 層理想值約 4.7M cycles。

### 27.2 指令（funct7 bit 3 = 1）

| funct3 | 名稱 | rs1 | rs2 | rd |
|---|---|---|---|---|
| 1 | `SP_CAP` | tile 編號 + 1（1–8），0 = 不記錄 | – | 0 |
| 2 | `RUN_SP` | – | – | status |

**`SP_CAP`** 只給下一筆 `RUN` / `RUN_Q8` / `RUN_SP` 用，收到時就清掉。下一筆 `RUN_Q8` 照常算、照常寫 C，另外把不是 −128 的輸出記進 NPU，第 n 個 token 的第 m 個輸出記成 k = 256 · tile + m。

- 記錄的條件：`RUN_Q8`、tile 0–7、M = 256、N ≤ 128，而且 tile 照順序、N 都一樣。tile 0 開始一份新的記錄。
- 下面任何一種情況都會丟掉整份記錄：條件不符、那筆 RUN 回 status 1 或 2、不是 0 的值超過 65,536 個。RUN 本身的結果和 status 不受影響。
- 參數合法的 `LN_RUN` 也會丟掉記錄，因為值放在 LayerNorm 的 X buffer。

**`RUN_SP`** 是 blocking，算 M 個輸出（M ≤ 128）：

`C[n·ldc + m] = requant(Σ_k WT[k][m] · (x[n][k] + 128) + bias[m])`

- `SET_A` 給轉置後的權重 `WT`，int8 `[K][128]`，一個 k 一列 128 bytes，要對齊 128 bytes。M 不到 128 時每列還是 128 bytes。
- `SET_C`、`SET_MK`、`SET_NL`、`SET_BIAS`、`SET_QM`、`SET_QO` 和 `RUN_Q8` 一樣。`SET_B` 用不到。
- 回 status 2 的條件：沒有記錄、1 ≤ M ≤ 128 不成立、K 不等於 256 × 記錄的 tile 數、N 和記錄不同、a_off ≠ 0、b_off ≠ 128、A 沒有對齊、bias 不是照 m 索引，或不符合 `RUN_Q8` 的 ldc、bias、multiplier、shift、output offset、activation 限制。
- 記錄在 `RUN_SP` 之後還在，所以 512 個輸出就送 4 筆 `RUN_SP`。
- `RUN_SP` 會蓋掉兩個 A bank，之前 prefetch 的 tile 不能再用。
- `READ_CNT`：讀權重和 bias 算 LOAD_A，從第一個 token 到最後一個 token 算完是 COMPUTE，剩下等寫回的是 WRITE_C，LOAD_B 不會增加。C model 的 COMPUTE 是不是 0 的個數。
- `npu_cmd.h`：`npu_sp_cap(tile)`、`npu_run_sp()`，`NPU_IF_VERSION` = 9。這兩個指令在 Opt J 的 bitstream 不做事而且回 0，所以新的 firmware 一定要配新的 bitstream。

### 27.3 Hardware

- **記錄**（`sparse_unit.v`）：`requant_unit` 每個 cycle 出一個 int8，一邊寫 C buffer 一邊記錄，不多花時間。
  - 值：一個 byte 一個，依序寫進 `ln_engine` 的 64 KB X buffer。FC 的時候 LayerNorm 沒有在跑。
  - bitmap：2048 bits × 128 個 token（8 個 RAMB36）。
  - 每個 token、每個 tile 的第一個值放在哪裡：1024 × 16 bits。
  - 每個 k 有沒有任何一個 token 不是 0：2048 × 1 bit（LUTRAM）。
- **讀權重**：從 k = 0 掃到 K − 1，用得到的 k 才發一筆 32 beats 的 burst，最多 8 筆 outstanding。兩個 A bank 接起來放，最多 2048 列，另外記下每個 k 放在第幾列（2048 × 11 bits）。
- **算**：每個 cycle 從 bitmap 找下一個不是 0 的 k，讀出它的權重和值。`dot_array` 的 128 個 DSP 把同一個值乘 128 個輸出的權重，各自累加。
- **累加在 DSP 裡做**（`dsp_lane.v`）：DSP48E1 的 Z 輸入用 OPMODE 選 C（固定 2^15，原本 pack 兩列用的）或 P（累加），不用多的 LUT。合成時直接放 DSP48E1，simulation 用行為描述。
- **輸出**：一個 token 送完之後，128 個和存進另一組 register，DSP 馬上算下一個 token。和一個 cycle 讀出一個，走原本的 bias、requantize、C buffer、寫回。
- 一筆 `RUN_SP` 的時間約是 32 × 用得到的 k + Σ_token max(不是 0 的個數, 約 139) cycles。

### 27.4 驗證

- C model（`npu_emu.cc`）：`npu_model_test` 加了 `SP_CAP` / `RUN_SP` 的測試，和不跳過 0 的加總比，另外檢查每一個限制和每一種丟掉記錄的情況。4 個新的 `MUT_SP_*` 都抓到。
- `tb/gen_sp_vectors.cc` 用 C model 產生測資（同時和不跳過 0 的 `RUN_Q8` 比），`tb/sp_tb.v` 用 Verilator 跑整個 NPU：一般大小 133 筆 `RUN_SP`（含 43 筆要被拒絕、12 次 AXI 錯誤、每個 channel 隨機停），BERT 大小（K = 2048、N = 125）12 筆，C 的內容、status、讀寫的 beats 都和 C model 一樣。
- `tb/dsp_lane_tb.v`：DSP48E1 用 Xilinx 的 unisims model 跑 50,000 cycles，和行為描述每個 cycle 都一樣。
- 故意改錯 RTL 的 15 種修改：13 種 `sp_tb` 抓到。另外 2 種改完結果不會變：一種是多餘的 register，已經拿掉；一種是 `RUN_SP` 期間多送的 valid，輸出本來就不看。
- `sp_tb` 和 `NPU_tb` 的 register、memory 初始值用亂數跑（Verilator `+verilator+rand+reset+2`），`sp_tb` 兩個 seed 都 PASS。
- `run_v2_sim.sh`：`NPU_tb` 678 次 RUN（73 + 32 個 RUN、118 + 24 個 RUN_Q8 的 C model case，67 次 pack、42 次 prefetch hit，RUN 之間隨機插入 `SP_CAP`）、`ln_tb` 171 個 case、`sm_tb` 132 個 case、`dot_array_tb`（P = 4、32、64、128）、`axi_read_engine_tb`、`axi_write_engine_tb`、`requant_unit_tb` 都 PASS，整個 NPU 的 Verilator lint 沒有 warning。`NPU_tb` 改用 Verilator 跑，iverilog 要 40 分鐘以上。
- 合成（2026-12-20，90 MHz，完整 SoC post-route）：WNS +0.162 ns、WHS +0.008 ns，0 個違規。48,423 LUT（76.4%）、48,612 FF（38.3%）、124.5 BRAM（92.2%）、202 DSP（84.2%）。`sparse_unit` 是 535 LUT、360 FF、9.5 BRAM。
- 上板（2026-12-20，90 MHz，firmware `integration-v3` `6931cb0`）：五筆 golden 都 PASS，sample 1–4 平均 17.11M cycles（0.190 s），五筆合計 988 ms。

### 27.5 Driver（`integration-v3`）

- `plan_fc_sp`（`fusion.cc`）：第 i 個和第 i + 1 個 op 都是 FULLY_CONNECTED，而且後者的輸入就是前者的輸出，才標記成一組。兩個 op 連著執行，中間沒有別的 op 會改 tensor 或 NPU 的記錄。8 層的 FFN 都符合（`aaml_fusion_stats.fc_sp` = 8）。
- 第一個 FC：`npu_fc_int8_cap`，和原本的 FC 一樣，另外每筆 `RUN_Q8` 前送 `SP_CAP`。輸出照常寫到 tensor。
- 第二個 FC：`npu_fc_int8_sp`，4 筆 `RUN_SP`。driver 記住記錄是哪個 tensor、N、K，之後任何一次 `npu_*` 呼叫都會清掉，對不上就不用。
- 轉置的權重：`npu_sp_pack` 在 FULLY_CONNECTED 的 `Prepare` 做，條件是權重是常數、zero point 是 0、輸入 zero point 是 −128。排法是 `[M / 128][K][128]`，8 個 FC 共 8 MB，放在 `.bss`。原本的權重還在，退回原本的 FC 時會用到。
- **退回的路徑**：沒有記錄、沒有轉置的權重、`RUN_SP` 回 status 2（例如不是 0 的值超過 65,536 個）或 AXI 出錯時，跑原本的 `npu_fc_int8`，結果一樣。五筆 sample 最多的是 sample 4 的第 0 層，64,428 個，離上限很近，所以有些輸入的第 0 層會退回。
- 開關：`npu_use_sp = false`（執行時）或 `APP_DEFINES += -DAAML_NO_FC_SP`。
- `npu_stats.fc.sp_runs` 是 `RUN_SP` 的次數。選單 `a` 的 NPU 測試多一項 `SP_CAP + RUN_SP`，bitstream 太舊時會 FAIL。

**測試（host，和 `315d93c` 比）**
- host model：golden 5/5，400 筆隨機輸入（seed 11、12）的 logits 每個 bit 都一樣。一筆 inference 有 32 筆 `RUN_SP`，fallback 0、error 0。
- `host_test` 952/952：`FC -> FC` 17 個 case，包含 BERT 的大小、全部是 0、超過 65,536 個、中間插別的 FC 或 LayerNorm、輸入不是記錄的 tensor、權重沒有轉置、開關關掉。
- `run_host_test.sh`（`NPU_EMU_P=128`）全部 PASS，ASan/UBSan 沒有錯，25 個 mutant 都抓到。

**效果**：第二個 FC 8 層合計，原本的算法理想值是 4.73M cycles，跳過 0 之後上板量到 1.42M。
