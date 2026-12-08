# NPU 軟體端說明（Interface v2 草稿）

> 狀態：2026-12-07 的草稿，hardware 端提出，給 software 端 review。還沒接進韌體。
> 2026-12-08 更新：funct3 = 7 改成 `READ_CNT`，讀 4 個 phase cycle counter（第 2.1 節）。RTL 在 `hw-v2` branch 開發中，simulation 通過，還沒上板。
> 這個資料夾 `sw/npu_v2_draft/` 不在 `app/`、`project/` 底下，Makefile 不會編譯它，不影響目前的 v1 build。
> 確認之後，`npu_cmd_v2.h` 取代 `project/npu_cmd.h`，本文件取代 `project/NPU_README.md`，C model 搬進 `npu_api.cc`。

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

Bias 和 requantize 還是 software 做。

### 檔案

| 檔案 | 內容 |
|---|---|
| `npu_cmd_v2.h` | 指令編碼、status、限制、呼叫 NPU 的 wrapper |
| `npu_emu_v2.cc` | bit-exact C model，`-DNPU_SW_EMU` 時取代 hardware |
| `host_test_v2.cc` | host 端測試：C model 本身，以及一個範例 software 流程對照 TFLM reference |
| `run_host_test_v2.sh` | 編譯並執行上面的測試，另外跑 ASan/UBSan 和 5 個故意放錯的 mutant |

---

## 2. CFU 指令

呼叫方式不變：`rd = cfu_raw_op(funct3, funct7, rs1, rs2)`，funct7 一律送 0。

| funct3 | 名稱 | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `SET_A` | A tile 第 0 列的 byte address | – | 0 |
| 1 | `SET_B` | 第 0 個向量的 byte address | – | 0 |
| 2 | `SET_C` | `C[0][0]` 的 byte address | – | 0 |
| 3 | `SET_MK` | M（列數） | K（深度） | 0 |
| 4 | `RUN` | – | – | status |
| 5 | `SET_NL` | N（向量數） | ldc（C 的 row stride，單位 word） | 0 |
| 6 | `SET_OFS` | a_off（signed） | b_off（signed） | 0 |
| 7 | `READ_CNT` | counter 編號（第 2.1 節） | – | counter 的值 |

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
- **不算在內的 cycle**：每次 RUN 開頭的參數檢查和結尾回傳 status 的幾個 cycle。回傳 `PARAM_ERR` 的 RUN 不會進任何 phase，counter 不變。AXI error 的 RUN 記到出錯為止。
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

P 是 hardware 的 lane 數，C model 用 `-DNPU_EMU_P=` 指定，預設 32。實際 hardware 還會多 AXI latency 和每個向量幾個 cycle 的 pipeline 延遲。RTL simulation 裡 BERT 的 tile（N = 125）比理想值多 1~6%。實際的數字以上板量到的為準。

---

## 3. 單次 RUN 的限制

K4 = K 往上取到 4 的倍數。每個值都用完整 32 bits 比較，例如 M = 0x80000001 不會被當成 1。

| 限制 | 值 | 原因 |
|---|---|---|
| M | 1 ~ 256 | 每個向量的 M 個 C 先暫存在 NPU 裡再 burst 寫回 |
| K | 1 ~ 2048 | B buffer 2 KB，BERT 最大的 K 是 2048 |
| M × K4 | ≤ 65536 | A buffer 64 KB |
| N | 1 ~ 4096 | counter 寬度，BERT 最多用到 125 |
| ldc | M ~ 4096 | C 一列至少要放得下 M 個結果 |
| a_off、b_off | -128 ~ 128 | TFLM 的 offset 是 `-zero_point`，範圍 [-127, 128]，加上 int8 之後還是 9-bit signed |
| 對齊 | A、B、C 的 address 都是 word 對齊 | |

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

C 就是 TFLM reference 內層迴圈的 `acc`，software 只剩：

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

## 7. 建議的軟體流程

這一節是建議，實際寫法由 software 端決定。`host_test_v2.cc` 的 `example_matrix_times_vectors` 是照這個流程寫的範例，已經對照 TFLM reference 測過。

### 7.1 Tiling

只切 M，K 不切：

```
K4 = round_up(K, 4)
Mc = min(M, 256, floor(65536 / K4))
nm = ceil(M / Mc)
N 超過 4096 時再切 N（BERT 用不到）
```

| 層 | M × K | Mc | 一次呼叫幾次 RUN | 每筆 inference |
|---|---|---|---|---|
| FC Q/K/V/O | 512 × 512 | 128 | 4 | 4 × 4 × 8 = 128 |
| FC FFN up | 2048 × 512 | 128 | 16 | 128 |
| FC FFN down | 512 × 2048 | 32 | 16 | 128 |
| Pooler / classifier | 512 × 512、2 × 512 | 128、2 | 4、1 | 5 |
| BMM scores | 125 × 64 | 125 | 1 | 64 |
| BMM context | 64 × 125 | 64 | 1 | 64 |
| 合計 | | | | 517 |

### 7.2 一次呼叫的流程

```
npu_fc_int8 / npu_bmm_int8:
  1. 檢查：1 ≤ K ≤ 2048、M ≤ 4096、offset 在 [-128, 128]，不符合就 return false
  2. K % 4 != 0 或指標沒有 word 對齊 → 把 A、B 複製成 stride K4 的版本
  3. cbo.clean A、B
  4. SET_NL(N, M)、SET_OFS(a_off, b_off)
  5. 對每個 M tile：SET_A(A + m0*K4)、SET_B(B)、SET_C(g_C + m0)、SET_MK(mc, K)、RUN
  6. cbo.inval g_C
  7. out[n*M + m] = requant(g_C[n*M + m] + bias[m])
  8. 任何一次 RUN 回傳非 0 → return false
```

Fallback 和 v1 一樣：回傳 false 時，patch 後的 kernel 跑原本的 reference 迴圈。`npu_fc_int8` / `npu_bmm_int8` 的 function signature 不用改，所以 `tflm_patches/` 不用動。

### 7.3 靜態 buffer

| buffer | 大小 | 用途 |
|---|---|---|
| `g_C` | 125 × 2048 int32 = 1 MB | 一次呼叫的完整 int32 結果，夠放 FFN up |
| padded A | 64 KB 左右 | K 不是 4 的倍數時用，BMM context 只要 64 × 128 bytes |
| padded B | 64 KB 左右 | 同上，BMM context 要 125 × 128 bytes |

v1 的 `g_A`（約 1 MB）、`g_B`、`g_acc`、`g_term` 都不用了。超過這些大小的情況走 fallback。

---

## 8. C model 與 host 測試

```bash
cd Platform/sw
bash npu_v2_draft/run_host_test_v2.sh
```

- **C model 本身**：K % 4 的每一種情況，而且 pad bytes 放亂數，確認有遮掉；ldc > M 時 C 列與列之間的 words 不會被改到；最壞情況 (-256)² × 2048 = 2²⁷；每個限制的邊界兩側，不合法時回 status 2 而且 C 完全沒被改到。
- **範例流程對照 TFLM reference**：BERT 的 5 種 FC 和 2 種 BMM，加上 K = 1~2048、M = 1~1000 的邊界組合、tensor 沒有對齊、K > 2048 走 fallback。輸出每個 byte 都和 TFLM 的 reference 迴圈比對。
- **READ_CNT**：每種 K % 4、K % P 的理想值，兩次 RUN 會累加，`PARAM_ERR` 的 RUN 不改 counter，讀兩次值一樣，編號 4、0x80000000、0xFFFFFFFF 等讀到 0。
- **目前結果**：420 / 420 通過，ASan/UBSan 沒有錯誤。
- **測試本身會抓錯**：故意放 7 種錯誤到 C model 裡（不遮 pad、忽略 ldc、對調兩個 offset、不檢查 offset 範圍、M 上限多 1、被擋下的 RUN 也加 counter、counter 編號只看低 2 bits），7 種都會被抓到。
- 測試也印出每筆 inference 的 RUN 數：FC 389 + BMM 128 = 517。
- 另外印出 C model counter 加起來的每筆 inference 理想 cycle 數。`NPU_EMU_P=4 bash npu_v2_draft/run_host_test_v2.sh` 可以看 P = 4 的情況：

| phase | FC，P = 4 | BMM，P = 4 | FC，P = 32 | BMM，P = 32 |
|---|---|---|---|---|
| LOAD_A | 6,357,248 | 259,072 | 6,357,248 | 259,072 |
| LOAD_B | 12,288,640 | 384,000 | 12,288,640 | 384,000 |
| COMPUTE | 786,497,792 | 32,384,000 | 98,312,224 | 4,048,000 |
| WRITE_C | 4,608,514 | 1,512,000 | 4,608,514 | 1,512,000 |
| 合計 | 809,752,194 | 34,539,072 | 121,566,626 | 6,203,072 |

這只是 NPU 執行 RUN 的時間，不含 software 的 `cbo`、padded 複製和 requantize。對照 v1 上板量到的 FC + BMM 是 2.96G cycles（含 software，見 repo 根目錄的 `BASELINE_LAB2.md`）。

---

## 9. 從 v1 換到 v2 要改的地方

| 檔案 | 要改的事 |
|---|---|
| `project/npu_cmd.h` | 換成 `npu_cmd_v2.h` 的內容 |
| `project/npu_api.cc` | tiling 只切 M；拿掉 `npu_pack_A`、`pack_B_sum`、`g_term`、K 段加總；加上 K % 4 的 padded 複製；C 改成 `[N][M]`；最後一次 requantize；C model 換成 `npu_emu_v2.cc` |
| `project/npu_api.h` | `npu_pack_A`、`npu_pack_B`、`npu_gemv` 這些 v1 low-level 函式可以拿掉 |
| `project_tests/host_test.cc` | 原本的 BMM broadcast 和 patched kernel 測試照用，C model 換成 v2 |
| `tflm_patches/` | 不用改 |
| `project/platform_test.cc` | NPU 測試要照 v2 改 |

---

## 10. 尚待確認

- 是否直接換成 v2，而不是 v1 README 第 11 節的 `KEEP_A` / `ACCUM`。
- TFLM arena 裡 FC 的 filter / input tensor 是否都 word 對齊。不對齊時這份流程會複製一份，FFN 那麼大的 tensor 複製成本不小，最好先確認。
- `g_C` 1 MB 加上 `cbo.inval` 的成本，以及 requantize 一個輸出實際要幾個 cycles。
- 單次 RUN 最長約 27 萬 cycles（約 4 ms），CPU 停在 blocking 的 CUSTOM-0 上，要上板確認沒有問題。
- 非 blocking RUN 先不做。`funct3 = 7` 已經給 `READ_CNT` 用了，之後要做的話改用 funct7 區分（例如 RUN 帶 funct7 = 1）。等 requantize 變成主要成本，再讓 software 在 NPU 算下一塊 tile 時 requantize 上一塊。
