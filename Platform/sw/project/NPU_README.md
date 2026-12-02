# NPU 軟體端說明（Interface v1，basic 版）

本文件是 NPU 軟硬體介面的完整規格，也是軟體端目前的實作說明。
`npu_cmd.h` 只保留指令、限制與呼叫用的 wrapper；介面若有更動，請同時更新本文件和 `npu_cmd.h`，並把 `NPU_IF_VERSION` 加一。

---

## 1. 概覽

BERT-Medium 推論時間主要花在兩種 int8 運算：**FullyConnected（FC）** 和 **BatchMatMul（BMM）**。
軟體把這兩種運算都改寫成「一個矩陣 A × 多個向量 B」，再把每個向量切成 NPU 一次做得完的 GEMV，交給 NPU 計算。

| 運算 | 矩陣 A（打包一次） | 向量 B（逐一送進 NPU） | 輸出 |
|---|---|---|---|
| FC | filter `[M][K]` | input 的每一列（每個 token）`[K]` | `output[b][m]` |
| BMM（每個 2-D slice） | lhs `[rows][K]` | rhs 的每一列 `[K]` | `out[j][i]` |

分工原則：**NPU 只做純 int8 內積**，zero-point、bias、requantize 全部由軟體處理，以確保跟 TFLM reference 完全 bit-exact。

### 檔案

| 檔案 | 內容 |
|---|---|
| `project/npu_cmd.h` | 指令編碼、RUN status、硬體限制、呼叫 NPU 的 wrapper |
| `project/npu_api.h` | 對外函式：`npu_fc_int8`、`npu_bmm_int8`、統計資料 |
| `project/npu_api.cc` | tiling、打包、offset 折算、requantize、cache 同步、NPU C model |
| `tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h` | BMM 接上 NPU |
| `tflm_patches/tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h` | int8 FC 接上 NPU |
| `project_tests/` | host 端 bit-exact 測試（不會被編進韌體） |

`project/*.cc` 會被 Makefile 自動編譯，`project/` 也在 include path 上，不需要改 Makefile。

---

## 2. CFU 指令介面

呼叫方式：`rd = cfu_raw_op(funct3, funct7, rs1, rs2)`。funct7 在 v1 一律送 0，硬體不看。

| funct3 | 名稱 | rs1 | rs2 | rd |
|---|---|---|---|---|
| 0 | `SET_A` | packed A 的 byte 位址 | – | 0 |
| 1 | `SET_B` | packed B 的 byte 位址 | – | 0 |
| 2 | `SET_C` | C（`int32[M]`）的 byte 位址 | – | 0 |
| 3 | `SET_MK` | M（列數） | K（深度） | 0 |
| 4 | `RUN` | – | – | status |
| 5–7 | 保留 | – | – | 0，不做任何事 |

- **SET_\***：只是把值存進暫存器，送出順序不限，而且 RUN 之後值仍然保留。
- **RUN 是 blocking**：`cfu_raw_op` 返回時，C 已經寫回記憶體。所以 v1 不需要另外查詢 busy / done。
- **結果不經過 rd**：結果在 C 指向的記憶體裡，rd 只用來回傳 status。

| status | 意義 |
|---|---|
| 0 `NPU_STATUS_OK` | 成功 |
| 1 `NPU_STATUS_AXI_ERR` | AXI 回應錯誤，或 burst 長度不符 |

軟體只透過 `npu_cmd.h` 裡的 `npu_set_a / npu_set_b / npu_set_c / npu_set_mk / npu_run` 操作 NPU。

---

## 3. 單次 RUN 的硬體限制

一次 RUN 就是一個 GEMV tile：**M × K × N，其中 N = 1**。

| 限制 | 值 | 原因 |
|---|---|---|
| M | 1 ~ 252 | C buffer 有 256 格，M 欄位 8 bit；軟體取 4 的倍數 252 當上限 |
| K | 1 ~ 254 | B buffer 有 256 格，K 欄位 8 bit |
| ⌈M/4⌉ × K | ≤ 1024 | A buffer 有 1024 words |
| 對齊 | word（4 byte） | 軟體另外把 buffer 對齊到 32 byte（cache line） |

每次 RUN 最多做 4 × 1024 = 4096 個 MAC。
AXI 的 burst 切法由硬體決定，軟體只保證位址是 word 對齊，不需要知道 burst 長度。

---

## 4. 資料格式

記憶體是 little endian。下面的 bit 位置指的是 32-bit word 裡的位置：bits[31:24] 是位址 +3 的 byte，bits[7:0] 是位址 +0 的 byte。

### A：矩陣，M × K，signed int8，每個 word 放 4 列

```
group g = 第 4g ~ 4g+3 列,   word 索引 = g*K + k
bits[31:24] = A[4g+0][k]    bits[23:16] = A[4g+1][k]
bits[15: 8] = A[4g+2][k]    bits[ 7: 0] = A[4g+3][k]
總 word 數 = ceil(M/4) * K
```

- 最後一組不滿 4 列時，缺的列填 0。**padding 由軟體做**，硬體從不 padding。
- K 不需要 padding，任何 1 ≤ K ≤ 254 都可以。

### B：向量，K × 1，signed int8，每個 word 放 1 個元素

```
word k 的 bits[31:24] = B[k]   （bits[23:0] 硬體不看，軟體寫 0）
總 word 數 = K
```

### C：結果，M × 1，int32

```
word m = C[m]
```

### 原始 tensor 的排列

TFLM 裡的 tensor 維持原本的 row-major（`[M][K]`，K 連續），**軟體在執行時才打包成上面的格式**。
v1 沒有改模型的 memory layout，所以不需要另外繳交自訂的 `.tflite` / `.h`，README 也不用註明。

### BMM 的轉置（adj_x / adj_y）

轉置**完全由軟體處理**，硬體不做。micro kernel（`tflm_patches/.../micro/kernels/batch_matmul.cc`）已經先把需要轉置的運算元轉好放在 scratch buffer。所以到了 reference `BatchMatMul` 裡，兩個運算元的 K 維都是連續的：lhs `[rows][K]` 當 A，rhs 的每一列 `[K]` 當 B。

---

## 5. RUN 的語意與量化分工

### 硬體做的事

```
for m in 0..M-1:
    C[m] = Σ_{k=0}^{K-1} (int8)A[m][k] × (int8)B[k]      // int32 累加
```

單次 RUN 不會溢位：|C| ≤ 254 × 128 × 128 = 4,161,536。

### 軟體做的事

TFLM 兩個 kernel 的數學都是：

```
acc = Σ_k (A[m][k] + a_off) × (B[k] + b_off)  (+ bias[m])
```

| | FC | BMM |
|---|---|---|
| A | filter | lhs |
| B | input 的一列 | rhs 的一列 |
| `a_off` | `weights_offset` | `weights_offset` |
| `b_off` | `input_offset` | `input_offset` |
| bias | 有（可能是 nullptr） | 無 |

> 注意：micro 的 `batch_matmul.cc` 呼叫 reference 時是**先傳 RHS**，所以在 reference 裡，lhs 加的是 `weights_offset`、rhs 加的是 `input_offset`。我們完全照 reference 的寫法。

軟體把 offset 拆開，改用 row sum 補回：

```
acc = Σ A·B                          ← NPU 算（K 超過 254 時，軟體把各段 K 的結果加總）
    + b_off × Σ_k A[m][k]            ← 每列一個常數，打包 A 時順便算好
    + K × a_off × b_off              ← 常數
    + bias[m]
    + a_off × Σ_k B[k]               ← 每個向量一個常數，打包 B 時順便算好

out = clamp( MultiplyByQuantizedMultiplier(acc, multiplier, shift) + output_offset,
             act_min, act_max )
```

- Requantize 直接呼叫 TFLM 自己的 `tflite::MultiplyByQuantizedMultiplier`，所以 rounding 一定 bit-exact。
- 累加用 int32，跟 TFLM reference 的 accumulator 寬度相同。
- **參數粒度**：BERT 的 FC 與 BMM 都是 per-tensor（每個 op 一組 multiplier / shift）。micro 的 FC kernel 不會走 per-channel 路徑。

---

## 6. Cache coherence

NPU 透過 AXI 直接讀寫 DDR，不經過 CPU 的 D-cache，所以**由軟體負責同步**，用 Zicbom 指令（`app/cbo.h`），cache line 是 32 byte。

| 時機 | 動作 | 範圍 |
|---|---|---|
| 打包完整個矩陣 A 後 | `cbo.clean` | 整個 packed A（每次呼叫只做一次） |
| 打包完一個向量 B 後 | `cbo.clean` | 這個向量的 K words |
| 每次 RUN 結束後 | `cbo.inval` | C 的 M words |

- 所有 NPU buffer 都對齊到 32 byte，大小也是 cache line 的整數倍，所以 `cbo.inval` 不會清掉不相關的資料。
- 如果之後硬體自己做 cache maintenance，在 `project.mk` 加 `APP_DEFINES += -DNPU_HW_COHERENCE`，軟體就會跳過所有 cbo 指令。

---

## 7. 軟體流程

### 7.1 Tiling

給定矩陣 M × K：

```
nk = ceil(K / 254)              # K 切成幾段
Kc = ceil(K / nk)               # 每段 K（盡量平均）
Mc = min(4 × floor(1024 / Kc), 252, M)   # 每段 M（4 的倍數）
nm = ceil(M / Mc)
```

A 的第 (mt, kt) 塊在 packed buffer 裡的起點：`mt × (Mc/4) × K + ceil(mc/4) × (kt × Kc)`。整個矩陣會一塊一塊連續放好。

以 BERT-Medium 的預期尺寸估算（seq 125、hidden 512、FFN 2048、head dim 64，請以 Netron 確認）：

| 層 | M × K | nk × Kc | Mc | 每個向量要 RUN 幾次 |
|---|---|---|---|---|
| FC Q/K/V/O | 512 × 512 | 3 × 171 | 20 | 78 |
| FC FFN up | 2048 × 512 | 3 × 171 | 20 | 309 |
| FC FFN down | 512 × 2048 | 9 × 228 | 16 | 288 |
| BMM scores | 125 × 64 | 1 × 64 | 64 | 2 |
| BMM context | 64 × 125 | 1 × 125 | 32 | 2 |

### 7.2 一次呼叫的流程

```
npu_fc_int8 / npu_bmm_int8:
  1. 檢查尺寸放不放得進 buffer，放不下就 return false
  2. 把整個 A 打包進 g_A，cbo.clean
  3. 算出每列的常數項 g_term[m] = b_off·ΣA[m] + K·a_off·b_off + bias[m]
  4. 對每個向量 v:
       a. 打包 B 進 g_B，同時算 ΣB；cbo.clean
       b. 對每個 (mt, kt): SET_A/B/C/MK → RUN → cbo.inval C → 加進 g_acc
       c. out[v][m] = requant(g_acc[m] + g_term[m] + a_off·ΣB)
  5. 任何一次 RUN 回傳錯誤 → return false
```

### 7.3 Fallback

`npu_fc_int8` 或 `npu_bmm_int8` 回傳 false 時，patch 後的 kernel 會接著跑**原本的 reference 迴圈**，把輸出整個重算一次。所以就算 NPU 出錯或某層太大，結果仍然正確，只是會變慢。統計資料裡的 `fallbacks` 會記錄次數。

### 7.4 靜態 buffer（`.bss`，在 DDR）

| buffer | 大小 | 用途 |
|---|---|---|
| `g_A` | 270,336 words（約 1.03 MB） | packed 矩陣，夠放 2048 × 512 |
| `g_B` | 4,096 words | packed 向量，K ≤ 4096 |
| `g_C` | 256 words | 單次 RUN 的結果 |
| `g_acc`、`g_term` | 各 4,096 個 int32 | 累加值、每列常數 |

超過這些大小的層會自動 fallback。

---

## 8. TFLM 修改點

兩處修改都是「先試 NPU，失敗就跑原本的迴圈」，原本的程式碼完全沒動。

### `reference/batch_matmul.h`

- 新增 `batch_matmul::NpuSlice<T>`：一般版本直接回傳 false，`int8_t` 特化版才呼叫 `npu_bmm_int8`。專案用 `-std=c++11`，不能用 `if constexpr`，所以改用 template 特化。
- 在三層 batch 迴圈裡、算完 `out_ptr` 之後呼叫它，成功就 `continue` 跳過原本的 j / i / k 迴圈。broadcast 仍由原本的外層迴圈處理。

### `reference/integer_ops/fully_connected.h`

- 在 int8 `FullyConnected` 算完 `batches / output_depth / accum_depth` 之後呼叫 `npu_fc_int8`，成功就 `return`。

### 關於作業指定的 `reference/fully_connected.h`

BERT 的 int8 FC 由 `micro/kernels/fully_connected.cc` 呼叫 `reference_integer_ops::FullyConnected`，定義在 `reference/integer_ops/fully_connected.h`。`reference/fully_connected.h` 只有 float / uint8 版本，BERT 不會用到。作業列的是後者，**需要跟助教確認改前者是否可以**。

---

## 9. 編譯選項

在 `project.mk` 用 `APP_DEFINES += ...` 設定，只會影響 `app/`、`project/` 的程式。

| 選項 | 作用 | 交作業時 |
|---|---|---|
| `-DNPU_SW_EMU` | NPU 指令改跑 `npu_api.cc` 裡的 C model，同時檢查每次 RUN 是否違反硬體限制 | **一定要拿掉** |
| `-DNPU_HW_COHERENCE` | 跳過 cbo 指令（硬體自己做 coherence 時才用） | 看硬體設計 |
| `USE_SOFTWARE_CFU=1` | 軟體 CFU 不懂 NPU 指令，所以會自動改用 C model | 不要用 |

---

## 10. 驗證與上板

### Host 端測試（不需要板子）

```bash
cd Platform/sw
bash project_tests/run_host_test.sh
```

- 測試用真的 TFLM header 加上我們的 patch，跑在 C model 上，跟原始 reference 迴圈逐 byte 比對。
- 涵蓋：BERT 尺寸、BMM broadcast、tile 邊界（K = 1~777、M = 1~1023）、有無 bias、`weights_offset` 為 0 或非 0、超大尺寸的 fallback。
- 目前結果：**209 / 209 通過**，ASan / UBSan 也沒有錯誤。
- 測試本身會抓錯：故意把 BMM 的兩個 offset 對調，只剩 143 / 209 通過。

### 上板步驟

1. **只驗證軟體**（硬體還沒好時）：加 `-DNPU_SW_EMU`，只跑一筆測試輸入，確認 golden PASS。C model 跑在 CPU 上，會很慢。
2. **接真 NPU**：拿掉 `-DNPU_SW_EMU`，`make prog && make run`，跑完 5 筆 golden test。
3. **確認 NPU 路徑有效**：debug 時可以暫時在 `models/bert_stream_fe_profile.cc` 的 `print_profile_summary()` 呼叫 `npu_print_stats()`（要 `#include "npu_api.h"`）：
   ```
   [NPU] fc  calls=... fallbacks=0 cycles=...
   [NPU] bmm calls=... fallbacks=0 cycles=...
   [NPU] gemv runs=... errors=0
   ```
   `fallbacks` 和 `errors` 都要是 0。`cycles` 可以拿來做簡報。**交作業前要把這行拿掉**，免得干擾評分腳本。

---

## 11. v1 的效能限制與下一步

v1 的目標是先求正確、確保拿到 BASIC。目前的瓶頸：

- **沒有 on-chip 重用**：每次 RUN 都從 DDR 重新載入 A 和 B。迴圈是向量在外、tile 在內，所以每個 token 都會把整層 weight 重讀一次。
- **不能重疊**：RUN 是 blocking，軟體打包下一個向量時，NPU 是閒著的。
- **CPU 負擔**：每次 RUN 後要做 cbo.inval、累加各段 K、requantize。

v2 規劃（funct3 5–7 保留給這些功能）：

| 提案 | 內容 | 效果 |
|---|---|---|
| `SET_FLAGS` · KEEP_A | RUN 時跳過載入 A，沿用 A buffer | 迴圈改成 weight 塊在外、125 個 token 在內，A 只要載一次 |
| `SET_FLAGS` · ACCUM | C buffer 改成累加，而不是覆寫 | 各段 K 的加總交給硬體，CPU 少做加法和 cbo |
| `READ_INFO` | 讀介面版本、上一次 RUN 的 cycle 數 | debug 和分析效能用 |
| 非 blocking 的 START + STATUS | 送出後立刻返回，之後再查狀態 | 軟體打包和 NPU 計算可以重疊 |
