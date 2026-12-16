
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
| `project_tests/run_host_test.sh` | 編譯並執行上面四個測試，另外跑 ASan/UBSan 和 15 個故意放錯的 mutant |

---

## 2. CFU 指令

呼叫方式不變：`rd = cfu_raw_op(funct3, funct7, rs1, rs2)`。這一節的指令 funct7 送 0；funct7 = 1 是 Opt 3 的指令，見第 12 節；funct7 = 2 是 Opt 5 的 LayerNorm 指令，見第 14 節。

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

## 7. 軟體流程（`npu_api.cc`）

### 7.1 Tiling

只切 M，K 不切；N 通常一次做完：

```
K4 = round_up(K, 4)
Mc = min(M, 256, floor(65536 / K4))                 每次 RUN 的列數
Nc = min(N, 4096, floor(g_C 的 words / M))           一個 N chunk 的向量數
     B 要複製時再 min(Nc, floor(g_Bpad 的 bytes / K4))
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

BERT 的形狀都是一個 N chunk。`host_test.cc` 會檢查每種形狀的 RUN 數和這張表一樣。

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
- A 是一個 tile 一個 tile 複製，所以 g_Apad 只要 64 KB，M 再大都可以。N 分好幾個 chunk 又要複製 A 時，A 會被重複複製，BERT 不會遇到。
- pad bytes（每列 K..K4-1）不會清 0，hardware 會遮掉。

### 7.3 靜態 buffer（`.bss`，在 DDR）

| buffer | 大小 | 用途 |
|---|---|---|
| `g_C` | 2¹⁸ int32 = 1 MB | 一個 N chunk 的 int32 結果 `[nc][M]`，夠放 FFN up 的 125 × 2048 |
| `g_Apad` | 64 KB | 一個 A tile 的 stride-K4 複本 |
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

1. **只驗證軟體**（hardware 還沒好時）：`project.mk` 加 `APP_DEFINES += -DNPU_SW_EMU`，只跑一筆測試輸入，確認 golden PASS。C model 跑在 CPU 上，會很慢。
2. **NPU 自我測試**：拿掉 `-DNPU_SW_EMU`，選單 `a`。除了 CPU load/store，還會跑 4 個 RUN（K % 4 ≠ 0 且 ldc > M、FC 大小、a_off ≠ b_off、2²⁷ 最壞情況）對照 CPU 算的結果，加上 `PARAM_ERR` 不會改 C 和 counter、`READ_CNT` 讀兩次一樣、未知編號讀到 0。每個 RUN 也印出 mcycle 和 4 個 phase counter 的差。
3. **跑模型**：`make prog && make run`，跑完 5 筆 golden test。
4. **確認 NPU 路徑有效、看時間花在哪**：選單 `p` 會在 per-op profile 前印出 `npu_print_stats()`。`fallbacks` 和 `errors` 都要是 0。**交作業前**不要讓評分用的路徑印這些。

---

## 9. TFLM 修改點與編譯選項

`tflm_patches/` 和 v1 一樣，沒有改：

- `reference/batch_matmul.h`：`batch_matmul::NpuSlice<T>` 一般版本回傳 false，`int8_t` 特化版呼叫 `npu_bmm_int8`。成功就跳過原本的 j / i / k 迴圈，broadcast 仍由原本的外層迴圈處理。
- `reference/integer_ops/fully_connected.h`：int8 `FullyConnected` 算完 `batches / output_depth / accum_depth` 之後呼叫 `npu_fc_int8`，成功就 `return`。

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

### 10.5 預估效果

依 rv32im 編出來的內層迴圈估計（每個元素：ADD / SUB / SQUARED_DIFFERENCE 約 30 道指令、MUL 約 25、Softmax 約 35、MEAN 約 4、純量查表約 5）：

| | baseline（上板量測） | 估計 |
|---|---|---|
| LayerNorm（17 組） | 1.58G | 約 0.19G |
| Softmax（8 個） | 0.95G | 約 0.04G |
| attention score 的 MUL / ADD / ADD | 0.68G | 約 0.04G |
| residual ADD | 0.15G | 約 0.03G |

只是指令數，沒算 cache miss。實際數字以選單 `p` 的 per-op profile 為準。

---

## 11. 尚待確認

> 2026-12-11：上板量到 requantize 每個輸出 FC 約 43、BMM 約 36 cycles，一筆 inference 共 0.253G，Opt 3 把它搬進 NPU（第 12 節）。

- TFLM arena 裡 FC 的 filter / input tensor 是否都 word 對齊。不對齊時這份流程會複製一份，FFN 那麼大的 tensor 複製成本不小，最好先確認。
- `g_C` 1 MB 加上 `cbo.inval` 的成本，以及 requantize 一個輸出實際要幾個 cycles。
- 單次 RUN 最長約 27 萬 cycles（約 4 ms），CPU 停在 blocking 的 CUSTOM-0 上，要上板確認沒有問題。
- 非 blocking RUN 先不做。`funct3 = 7` 已經給 `READ_CNT` 用了，之後要做的話改用 funct7 區分（例如 RUN 帶 funct7 = 1）。等 requantize 變成主要成本，再讓 software 在 NPU 算下一塊 tile 時 requantize 上一塊。

- 作業要求改 `reference/fully_connected.h`，但 BERT 的 int8 FC 走的是 `reference/integer_ops/fully_connected.h`（`reference/fully_connected.h` 只有 float / uint8），我們改的是後者。**需要跟助教確認。**

`npu_stats` 可以直接回答其中幾項：`copies_a` / `copies_b` 是對齊的問題（BERT 的 FC 應該都是 0），`requant` 和 `cycles − run − requant` 是 software 的成本，`run` 和 `phase` 的差是 AXI latency 和 pipeline 延遲。

---

## 12. Opt 3：Requantize 在 NPU 做（funct7 = 1）

> 2026-12-11 定案，hardware 端提出。上板量到 CPU requantize 每筆 inference 0.253G，是 NPU RUN（0.137G）的 1.84 倍，所以把 bias、requantize 和 int8 寫回都搬進 NPU。funct7 = 0 的指令（第 2–6 節）完全不變，現在的 `npu_api.cc` 和選單 `a` 的自我測試不用改。RTL 在 `hw-v2`，simulation 通過，完整 SoC post-route WNS = +0.142 ns（tag `opt3`）。driver 已改成用 RUN_Q8（第 12.8 節），host 上用 C model 驗證過，還沒上板。

### 12.1 指令

NPU 只看 funct7 的 bit 0，software 送 0 或 1。funct7 = 1 時，funct3 = 0、1、2、4 換成下面的意思；funct3 = 3、5、6、7 和 funct7 = 0 一樣，所以 `SET_A/B/C/MK/NL/OFS` 兩種 RUN 共用。

| funct3 | 名稱（funct7 = 1） | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `SET_BIAS` | `bias[0]` 的 byte address（int32 陣列），0 表示沒有 bias | – | 0 |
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
- 小的全域變數放在同一個 struct：單獨的 int、bool 會進 `.sbss`，板子開機不會清零（`linker.ld` 只清 `.bss`、`.bss.*`、COMMON）。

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
| + 刪掉權重 clean、多餘的 inval、LN 重疊備份（14.11） | 153.1M | −80.4% |
| + uniform 層：ATTN 只算一列、BMM 用 column sum、out-proj FC 只算一列、跳過死掉的 Q / K / Q·Kᵀ（14.12） | 98.8M | −87.4% |
| + 非 uniform 層的 ATTN 融合 softmax、整列落在同一個平台就直接填（14.13） | 85.25M | −89.1% |
| + LN 每列 MEAN 的區間快取、RSQRT 表跨 inference 保留（14.14） | 84.1M | −89.3% |
| + 非 uniform 層 ATTN 的迴圈無分支、跳過已知乾淨的 clean（14.15） | 81.6M | −89.6% |
| + 非 uniform 層 ATTN → BMM 只交不同的列（14.16） | **80.9M** | **−89.7%** |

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

5 筆 public golden 總時間（65 MHz）：Opt 3 約 60.2 s → 38.8 s（BMM_OUT）→ 37.5 s（13.11）→ 36.1 s（13.12）→ 32.6 s（15）→ 12.9 s（14.9，Opt 5 bitstream）→ 12.2 s（14.10）→ 11.8 s（14.11）→ 7.6 s（14.12）→ 6.56 s（14.13）→ 6.47 s（14.14）→ 6.28 s（14.15）→ 6.22 s（14.16）。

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
- **輸出和輸入重疊**：memory planner 把 RESHAPE 輸出放在機率的同一段記憶體（這個 BMM 是機率的最後一個使用者；實際位址：輸出從機率的第 63488 byte 開始）。所以 `stage_all`：第一次 RUN 前先把 8 個 head 的機率全部複製到 `g_Bpad`（128 KB）、V 轉置全部寫到 `g_Apad`（剛好 64 KB），之後 NPU 只讀這兩份。放不下就什麼都不寫、回 false，照原本流程跑。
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
| 5、6 | – | – | – | 0，不做事 |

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
| 7 `NPU_LN_FLAGS` | bit 0 = 1：pass 1 做 residual ADD | 其他 bits 不看，送 0 |
| `NPU_LN_Q(op, field)` = 16 + 16·op + field | 量化參數，見下面兩張表 | 見下表 |

其他 idx（8–15、field 9–15、≥ 128）忽略。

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

- 目前推測：板子上 AXI 每個 burst 多約 50–60 cycles，每組約 24 萬 cycles，17 組約 4M；加上 CPU 每列的 MEAN、RSQRT、`LN_RD_SUM`、`LN_SET_*` 和 cbo，每筆 inference 從 251.5M 降到 10M 以下，總共約 175M。這是原本模型的估計；第 15 節的自訂模型最後一層的兩組只有 1 列，NPU 的部分變成約 15 組 × 24 萬 ≈ 3.6M，每筆 inference 的總數要等 Opt 4 bitstream 加上自訂模型的 profile 再重算。
- pass 1 讀 in1 和 pass 3 寫 out 都沒有和元素迴圈重疊，各約 16,000 cycles。之後需要再快時可以讓兩者重疊。

### 14.8 C model 與測試

- **C model**：`npu_emu.cc` 照第 14.1–14.3 節寫，運算依定義重寫，沒有呼叫 TFLM。
- **`npu_model_test`**：拿 C model 和 TFLM 自己的 kernel 比（`AddFunc`、`MulElementwise`、`SubElementwise`，`SQUARED_DIFFERENCE` 照抄 `squared_difference.cc`），S 和 out 的每個 byte 都比：BERT 的參數和大小（125 × 512 有無 ADD、R = 1、128 × 512）、120 組隨機參數和形狀；第 14.2 節每個限制的兩側、不認得的 idx、不合法的 field 之後再 SET 合法的值、pass 不是 1–3、row ≥ 128。新增 3 個 mutant（不檢查參數、SUB 反過來、S 寫錯列），都會 FAIL。
- **RTL**（`Platform/hw`，`bash tb/run_v2_sim.sh`）：`gen_ln_vectors.cc` 用 C model 產生 52 個合法和 87 個不合法的 case，`ln_tb.v` 送給 NPU top 跑三個 pass，S、out 每個 byte 都一樣，不合法的三個 pass 都回 status 2、不發 AXI request。另外測：
  - AXI 隨機 stall、out 跨 4 KiB、out 分好幾段寫、out 前後的 words 不被改
  - R 或 B 回 SLVERR 時 status 1，重跑正常（pass 3 寫出錯時從 pass 1 重來）
  - pass 之間插入 gemm 的 `RUN`：C 正確，X、S、MEAN、RS 不受影響
  - `LN_SET` 打亂順序、只差高位的 idx、funct3 = 5、6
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
- rows 剩 2.5M（約 4000 列，每列約 600 cycles）：每列兩個 CFU 指令（讀 sum、寫 mean / rs）、callback 和整數運算，還沒有再拆開量。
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

### 14.12 uniform 的 attention 層（`fusion.cc`、`batch_matmul.cc` patch）

**觀察**
- ATTN 的 MUL k1 → ADD mask → ADD k2 三步合起來的表（`attn_tables`），在 8 層裡有 6 層是常數 127：k1 的量化讓 Q·Kᵀ 不管多少都飽和。
- mask 也一直是 127：SUB 的 scale 是 39.2，attention mask 的 0 / 1 量化後都一樣，所以 padding 的位置也照算。
- 所以這 6 層 softmax 的每一列輸入都相同，輸出每一列都是同一個值 p，和 x（Q·Kᵀ）無關。
- 表是每次 inference 依 mask 重算的（mask 由輸入算出），不是寫死的；不是常數的層照原本的路走（14.13）。

**做法**（都和原本的結果逐位元相同）

| 部分 | 原本 | 改成 |
|---|---|---|
| ATTN（`run_attn`） | 125 列各算一次 softmax | 算第 0 列，其他列複製；交給 BMM 時只放最多 64 列（`staged_uniform`） |
| BMM 機率 × V（`AamlBmmUniform`） | NPU 算 125 × 64 | 輸出第 m 欄 = (p + b_off)·(Σ_k V[k][m] + K·a_off) 再 requant：每個 head 對 V 做 column sum，K ≤ 257、C % 32 == 0 時用 SWAR（一次加 4 個 byte）；只寫第 0 列，交給下一個 FC |
| out-proj FC（`fc_uniform_rows`） | 125 列 | NPU 只算 1 列再複製到 125 列（各列輸入相同） |
| Q FC、K FC、Q·Kᵀ BMM（`plan_attn_dead`、`dead_skip`） | 照算 | 輸出只給這個 ATTN 用（uses == 1），又已知不會被讀，就整個跳過 |

- 跳過的判斷在死掉那串 op 的第一個（`dead_first`）做：那時 mask 已經算好（producer 在前面），算出表是 uniform 才跳。
- 任何一步不成立（不是 uniform、shape 不合、NPU 出錯）就回到原本的路：
  - BMM 拒絕 uniform → NPU 算 1 列再複製，或整個照算；
  - FC 失敗 → 還原第 0 列輸入、填滿其他列（`uni_rows_fill`），再照算。
- host_model 會印 `attn uniform / bmm uniform (column sums) / fc one row / dead ops skipped`；BERT 每次 inference：6 / 6 / 6 / 42。

**驗證**
- host：
  - golden 5/5；
  - `compare_random.sh` 和 14.11 比 400 筆（5 個 seed）完全一樣；
  - 五種退回的版本（BMM 拒絕 uniform、ATTN 不交接、不只寫第 0 列、FC 拒絕、不用 column sum）各比 100 筆，也完全一樣；
  - `run_host_test.sh` 全部通過。

**板子**（Opt 5 bitstream，65 MHz，sample 0 是冷的）

| 版本 | 每筆平均 | 5 筆合計 |
|---|---|---|
| 14.11 | 153.1M（2.35 s） | 765.3M（11.77 s） |
| + ATTN 只算一列、BMM 只算一列 | 111.3M（1.71 s） | 556.7M（8.56 s） |
| + 跳過死掉的 Q / K / Q·Kᵀ | 100.0M（1.54 s） | 499.8M（7.69 s） |
| + BMM column sum、FC 只算一列、14.13 的第一版 | 98.8M（1.52 s） | 493.8M（7.60 s） |

- column sum 第一版是逐 byte 加，比 NPU 還慢（1.01M 對 0.875M）；改成 SWAR 後每個 0.48M。

### 14.13 非 uniform 層的 ATTN（`fast_ops.cc` 的 `fast_softmax_rows_mapped`）

剩下 2 層（layer 1 的 op 66、layer 4 的 op 192）的表不是常數。

- 原本：先用表把 x 換成 softmax 的輸入、寫到暫存，再對每列跑 softmax。
- 改成一次做完：`fast_softmax_rows_mapped(params, lut, ...)` 讀 x、查表、softmax 一起做，depth ≤ 1024。
- 加速的主要來源是「整列平的」：
  - 預先算每個 x 所在的平台 [plo[x], phi[x]]（表值都一樣的最大區間）；
  - 一列的每個值都落在第 0 個值的平台裡，整列的 softmax 輸入就一樣，每個 d = 0、sum = depth·acc[0]，輸出是同一個值（cache 起來），直接 memset；
  - 其他列走三個 pass：查表（記最小值）、sum、每個不同的 d 才算一次輸出（每列用 uint16 stamp 判斷）。
- layer 1 的表中間有一段平台（例如 x 在 [2, 36] 都對到 126），1000 列裡 887 列落在裡面。只看表兩端的平台抓不到，所以改成任何平台。

**驗證**
- `fast_ops_test`：
  - 表的種類 0–6：一般、常數、兩端飽和、單調飽和、階梯（中間有寬平台），輸入集中在平台邊界；
  - 另有 row id 繞回（70000 列）、最大 depth、depth 1、隨機、整列平的、depth 超過上限要回 false；
  - 共 5761 項通過；
  - 故意改錯（平台上界 +1、下界 −1、平台用「差 1 也算相同」）都會被抓到。
- host：golden 5/5，`compare_random.sh` 400 筆完全一樣，`run_host_test.sh` 全部通過。

**板子**

| 版本 | op 66 | op 192 | 每筆平均 | 5 筆合計 |
|---|---|---|---|---|
| 14.12 | 8.0M | 8.0M | 98.8M（1.52 s） | 493.8M（7.60 s） |
| + SWAR、整列平（只看表的上端） | 8.0M | 2.97M | 90.5M（1.39 s） | 452.7M（6.96 s） |
| + 兩端 | 8.0M | 2.96M | 90.35M（1.39 s） | 451.8M（6.95 s） |
| + 任何平台（這一版） | 2.73M（0.042 s） | 3.09M | **85.25M（1.31 s）** | **426.3M（6.56 s）** |

- 5 筆全部 PASS：86.2M / 84.7M / 84.7M / 85.0M / 85.6M。

### 14.14 LN 每列的 CPU：區間快取（`fast_ops.cc` 的 `MeanCache`）

14.10 之後 LN 的 rows 還有 2.42M（約 4000 次，每次約 600 cycles），大多是 `mean_quant` 精確算法裡的 64 位元 rounding 和 clz。

- `mean_quant` 對 sum 單調：float 的每一步（轉 float、除 n、乘 scale、加 bias、round、clamp）都單調。所以兩個 sum 的結果相同時，中間的每個 sum 結果也相同。
- `MeanCache` 對每個輸出值記看過的最小和最大 sum（lo、hi）：
  - 查詢時用 Q16 的估計值（`k >> 16`、`b + 1/2`）找候選 e，檢查 e、e − 1、e + 1 的 [lo, hi]；
  - 落在裡面就直接回傳，否則跑 `mean_quant` 並擴大該值的區間；
  - 估計只決定先看哪個區間，結果一定是 `mean_quant` 的，估錯只是慢。
- 快取只取決於量化參數，所以每個 LN group 一份（`LnMemo`，最多 24 份，BERT 用 17），跨 inference 保留；`rs_of_var`（RSQRT(var + eps) 的表）也一起保留。
  - 參數不同（`same_mean_quant`）就重設；`build_plan` 全部清掉；
  - 用完 24 份時用一份臨時的，每次重設。
- 命中率（host）：第一次 inference 77%，之後 90% 以上；host_model 印出 `mean cache hits / misses`。
- callback 沒有拿掉：每列只省約十幾個 cycles。

**驗證**
- `fast_ops_test`：
  - 對 `mean_quant` 比：BERT 的 mean、var 參數、n = 2、n = 768、負 scale、關掉（n = 2^24）、12 組隨機參數；
  - 先隨機順序查 3000 個，再兩次掃過整個範圍和極端值；
  - 共 5780 項通過，故意改錯（區間上界 +1、候選 e − 1 回傳 e、下界 −1、記錄的上界 +1）都會被抓到。
- host：golden 5/5，`compare_random.sh` 400 筆完全一樣，`run_host_test.sh` 全部通過（C model 1137、host 785、fast ops 5780、q8 371、mutant 15/15，ASan/UBSan 乾淨）。

**板子**

| 版本 | LN 17 組（sample 0 profile） | 每筆平均 | 5 筆合計 |
|---|---|---|---|
| 14.13 | 6.95M；rows 2.42M（37 ms） | 85.25M（1.31 s） | 426.3M（6.56 s） |
| 區間快取（這一版） | 5.22M；rows 0.69M（11 ms） | **84.1M（1.29 s）** | **420.5M（6.47 s）** |

- 5 筆全部 PASS：85.7M / 83.3M / 83.4M / 83.8M / 84.3M。sample 0 是冷的，比其他筆多約 2M。
- 這一版 sample 0 的 profile：FC 63.9M（76.5%，NPU run 約 59.7M：compute 36.5M、load_b 14.0M、load_a 6.8M、write 2.4M）、MUL 6.7M、BMM 5.9M、ADD（LN）5.7M。
- 剩下最大的是 FC 的 load_b 和 write：要和 compute 重疊得改 `gemm_engine.v`（B、C 雙 buffer），這次沒有做。

### 14.15 非 uniform 層 ATTN 的迴圈、跳過已知乾淨的 clean

**1. 非 uniform 層的 ATTN（`fast_softmax_rows_mapped`）**

上板量 14.13 版本的時間分布（sample 0，兩層合計 5.9M）：

| 部分 | 列數 | cycles | 每列 |
|---|---|---|---|
| 整列平的 | 1716 | 3.26M | 約 1.9k |
| 不平的：pass 1（查表、找最大） | 284 | 0.86M | 約 3.0k |
| 不平的：pass 2（exp sum） | 284 | 0.54M | 約 1.9k |
| 不平的：GetReciprocal | 284 | 0.12M | 約 0.4k |
| 不平的：pass 3（輸出） | 284 | 1.02M | 約 3.6k |
| 建表（`attn_tables`，8 層） | — | 0.72M | — |

- 每個元素約 15 cycles：這顆 CPU 每個 taken branch 都要付代價。
- 這兩層的 softmax 參數 `diff_min = 0`：只有 d = 0 有 exp 項，其他輸出都是 −128（`ncut = 1`）。
- 改法（結果不變）：
  - 平台檢查改成 `(unsigned)(x − lo) > w` 的 OR 累加，一次 8 個，每 8 個才判斷一次；
  - pass 1、2、3 一次做 4 個；pass 1 用預先算好的 127 − lut 表，最大值用兩兩比較；
  - `ncut ≤ 16`（`kSoftmaxFewD`）時，每列先算 d < ncut 的輸出，其他固定 −128，pass 3 只剩查表；否則照舊用 stamp。
- 結果：#66 2.73M → 2.25M，#192 3.09M → 2.51M。剩下的大多應該是讀 x、寫輸出的 cache miss（推測，沒有再拆開量）。
- 驗證：`fast_ops_test` 5780 項通過；故意改錯（ncut 少算一個、平台檢查漏一個、最大值少比一個、sum 漏一個、輸出用錯欄）都會被抓到或 crash。

**2. 跳過已知乾淨的 clean（`npu_api.cc` 的 known-clean、`tflm_patches` 的 `micro_graph.cc`）**

- 觀察：NPU 讀的運算元大多是上一個 NPU op 寫出的。RUN_Q8 / LN pass 3 寫完並 `out_finish` 之後，那段在 cache 裡一條 line 都沒有；只要 CPU 之後沒寫，就不會有 dirty line，`cbo.clean` 是白做。
- 紀錄（最多 32 段）只表示「這段沒有 dirty line」：
  - 新增：`npu_fc_int8`（RUN_Q8）、`npu_fc_int8_heads` 成功後加 [out, out + N·M)；`npu_layernorm` 成功後加 out；
  - 移除：NPU 要寫的範圍（`out_prepare`）；TFLM 每個 op 執行前，這個 op 的輸出（CPU 可能寫）；
  - CPU group（LN_TAIL、SQD_MEAN、ATTN、BMM_OUT）的 head 會提前寫 group 的最後輸出，所以 head 執行前移除整個 group 所有 op 的輸出；
  - 已經跑過的 group 成員不寫任何東西，不動；
  - 每次 Invoke 的 op 0 前全部清掉（輸入是 CPU 寫的）；
  - 移除永遠安全（只是照舊 clean），所以滿了就丟最舊的。
- `clean_operand` 的範圍整段落在某一段紀錄內就不 clean。
- hook：`MicroGraph::InvokeSubgraph` 在每個 op 的 invoke 前呼叫 `aaml_op_begin(context, node, i)`（weak，沒有 `fusion.cc` 的程式也能 link）。這是 `tflm_patches` 新增的檔案，tflite-micro 本身沒改。
- 為什麼正確：紀錄只加在剛被 NPU 寫的 live tensor 上。它活著時，planner 不會讓別的 tensor 或 scratch 和它重疊，所以 CPU 寫進來只可能是寫它自己，而會這樣寫的地方（op 的輸出、group 提前寫出）都在寫之前移除。它死後同一塊被重用時，新 tensor 的寫入者在寫之前也會移除（CPU 寫），或者由 `out_prepare` 移除（NPU 寫）。
- host 驗證不到 cache（cbo 在 host 上沒有作用），所以 host 加了一個檢查器（`NPU_SW_EMU`）：
  - 新增紀錄時存一份資料，跳過 clean 時比對，不同就印 `known-clean VIOLATION`；
  - golden 和隨機輸入都是 0 次；
  - 故意在 LN 成功後用 CPU 改一個 byte（沒有移除紀錄），檢查器每次 inference 都會報出來。
- 注意：把 hook 整個拿掉，在目前的輸入上也是 0 次違規。也就是說這個模型目前的記憶體配置用不到它，hook 是給其他情況的保險（例如不同輸入讓不同層變成 uniform，CPU 寫的位置跟著變）。
- 板子上 clean 的條數（sample 0）：FC 98242 → 4151，LN 58086 → 12031，BMM 20158 → 12126；共跳過 148128 條。

**驗證**
- host：golden 5/5，`compare_random.sh` 和 14.14 比 400 筆完全一樣，`run_host_test.sh` 全部通過（C model 1137、host 785、fast ops 5780、q8 371、mutant 15/15，ASan/UBSan 乾淨）。

**板子**（Opt 5 bitstream，65 MHz，sample 0 是冷的）

| 版本 | ATTN #66 + #192 | FC 的 NPU 外時間 | LN setup | 每筆平均 | 5 筆合計 |
|---|---|---|---|---|---|
| 14.14 | 5.82M | 2.00M | 0.72M | 84.1M（1.29 s） | 420.5M（6.47 s） |
| 這一版 | 4.76M | 1.07M | 0.27M | **81.6M（1.26 s）** | **408.1M（6.28 s）** |

- 5 筆全部 PASS：83.2M / 80.9M / 81.0M / 81.3M / 81.7M。
- sample 0 的 profile（81.0M）：FC 63.0M（77.7%，NPU run 59.7M）、BMM 5.8M、MUL 5.6M、ADD（LN）5.3M。

### 14.16 非 uniform 層：ATTN 只把不同的列交給 BMM（compact hand-off）

- 觀察：非 uniform 的 2 層裡約 85% 的列是「平的」（14.13），它們的 softmax 輸出都是同一列，所以 BMM（機率 × V）在同一個 head 裡對這些列的輸出也都一樣。
- ATTN（`run_attn`）：
  - `fast_softmax_rows_mapped` 多兩個參數 `flat_rows`、`flat_value`：平的列不寫，只標記並回傳那個值；
  - 每個 batch（head）把不平的列往前搬（`memmove`，目的地永遠不超過來源），後面接一列平的列（若有）；
  - 記下每個 batch 的起點和列數（`g_comp_base`、`g_comp_n`），以及每一列對應到第幾列（`g_comp_slot`）；
  - BERT 兩層的 2000 列只剩約 300–360 列。
- BMM（`batch_matmul.cc` patch，`aaml_fusion_staged_compact`）：
  - 每個 head 呼叫一次 `npu_bmm_int8_kn_batch`，只算壓緊的列，輸出到 `g_bmm_comp`（128 KB）；
  - 全部算完才由 CPU 把每列複製到輸出（或 BMM_OUT 的 merged 排列）的每個位置，所以輸出和 V 重疊也沒關係；
  - 失敗就回 false，不會落到後面讀完整列的路徑；`aaml_fusion_staged_release(false)` 依對應寫回完整的機率矩陣，再走原本的路。
- 每一列的 NPU 計算和原本完全相同（同一個機率列、同一個 V），所以結果逐位元一樣。

**驗證**
- `fast_ops_test`：每個 mapped 測試都另外跑 `flat_rows` 模式，平的列不能被寫，用回傳值補回後要和參考一樣；共 5780 項通過。
- host：
  - golden 5/5；`compare_random.sh` 和 14.15 比 400 筆完全一樣；
  - 強迫 compact 路徑失敗（走 release 寫回）的版本比 100 筆，也完全一樣；
  - 故意寫錯列的對應（平的列指到第 0 列、不平的列差一列）都會讓 golden 失敗；
  - `run_host_test.sh` 全部通過，known-clean 檢查 0 次違規。

**板子**（Opt 5 bitstream，65 MHz，sample 0 是冷的）

| 版本 | #66 / #192（ATTN） | #73 / #199（BMM） | BMM 的 NPU run | 每筆平均 | 5 筆合計 |
|---|---|---|---|---|---|
| 14.15 | 2.25M / 2.51M | 1.10M / 1.10M | 1.21M | 81.6M（1.26 s） | 408.1M（6.28 s） |
| 這一版 | 1.93M / 2.27M | 0.94M / 0.98M | 0.73M | **80.9M（1.24 s）** | **404.4M（6.22 s）** |

- 5 筆全部 PASS：82.4M / 80.1M / 80.2M / 80.5M / 81.1M。
- 比預估（2–3M）少：BMM 剩下的大多是和列數無關的 CPU 開銷（每個 head 轉置 V、clean，最後複製回 1000 列）；ATTN 省掉寫平的列，但讀 x 的 cache miss 還在。
- sample 0 的 profile（80.1M）：FC 63.0M（78.6%，NPU run 59.7M）、BMM 5.5M、ADD（LN）5.3M、MUL 5.1M。之後軟體剩下的每項都在 1M 以下，FC 的 NPU 時間要改硬體（`gemm_engine.v`）才動得了。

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
