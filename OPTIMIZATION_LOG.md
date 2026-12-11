# Optimization 紀錄

每一項 optimization 一個 commit，commit 之後打 tag（`opt1`、`opt2`…）。這份文件記錄每一項改了什麼、怎麼量、量到的數字。
除非另外寫，cycle 數都是 65 MHz、sample 0 的 `Invoke` cycles。

## 總表

| 版本 | 改了什麼 | 每筆 inference | FC + BMM | 其他 op | 狀態 |
|---|---|---|---|---|---|
| Baseline（v1） | interface v1：一次 RUN 一個 token 的 GEMV tile，一個 cycle 4 個 MAC | 6.37G | 2.96G | 3.42G | 上板 5/5 PASS |
| 參考：Lab 2 mode 1 | Lab 2 的 NPU，`LOAD_A` + `MAC` | 5.71G | 2.29G | 3.42G | 上板 5/5 PASS |
| Opt 1 | interface v2，P = 4，phase counter | 尚待上板 | 尚待上板 | – | simulation 通過，完整 SoC post-route WNS +0.163 ns |
| Opt 2 | P = 32：一個 cycle 32 個 MAC | 尚待上板 | 尚待上板 | – | simulation 通過。修了 CPU 的 RAS 之後，完整 SoC post-route WNS +0.173 ns |
| Opt 3 | requantize 搬進 NPU：bias、requantize、int8 寫回 | 尚待上板 | 尚待上板 | – | simulation 通過，完整 SoC post-route WNS +0.142 ns，尚待 driver |

Baseline 和 Lab 2 的數字來自 `BASELINE_LAB2.md`（2026-12-07 上板）。

---

## Baseline：v1

- 一次 RUN 只算一個 token 的一塊 GEMV：M ≤ 252 列、K ≤ 254。
- A 要 software 打包（一個 word 放 4 列），K > 254 要切段再由 software 加總，zero-point offset 用 row sum 摺疊。
- 每筆 inference 941,081 次 RUN。FC 42.2%、BMM 4.3%、其他 op 53.5%（2026-12-05 上板）。

---

## Opt 1：interface v2，P = 4

**改了什麼：**

- 一次 RUN 做一塊 A（M ≤ 256 列、K ≤ 2048）對 N 個 token。A 讀進 NPU 之後給 N 個 token 重複用，每筆 inference 的 RUN 從 941,081 次降到 517 次（照 `NPU_README_v2.md` 第 7 節的 tiling 算）。
- K 一次做完，software 不用切段再加總。
- A、B 直接用 TFLM 原本的 row-major，不用打包。
- Zero-point offset 在 hardware 乘之前加上去。
- 一個 cycle 還是 4 個 MAC（P = 4），和 v1 一樣。加 lane 的效果留到 Opt 2 再算。
- 加上 4 個 phase cycle counter（`READ_CNT`），之後每一項都用它看時間花在哪個 phase。規格見 `Platform/sw/npu_v2_draft/NPU_README_v2.md` 第 2.1 節。

**沒辦法再拆的部分：** 前四點都綁在新的 interface 上，hardware 沒辦法一項一項關掉。Software 改成 v2 之後，可以用兩個 ablation 拆開：每次 RUN 只給 N = 1，看 A 重複用的效果；offset 傳 0、改回 software 摺疊，看 offset 放 hardware 的效果。

**RTL（`Platform/hw/srcs/`）：**

| File | 內容 |
|---|---|
| `NPU.v` | interface v2 的指令和參數檢查、4 個 phase counter、`NPU_P = 4` |
| `gemm_engine.v` | LOAD_A，接著每個 token 做 LOAD_B → COMPUTE → WRITE_C 的 controller；`phase_o` 給 counter 用 |
| `dot_array.v` | P lanes：加 offset、乘、adder tree、累加，最後一個 entry 遮掉 k ≥ K |
| `tile_buffer.v` | A、B buffer，P/4 塊 32-bit RAM 並排，P = 4 時只有一塊 |
| `axi_read_engine.v` | 長度改成 17 bits，LOAD_A 一次最多讀 64 KB |
| `axi_write_engine.v` | 只改註解 |

v1 的 `gemv_engine`、`gemv_mac_unit`、`lhs_buffer`、`c_buffer`、`vector_aligner`、`dot_product_*` 和它們的 testbench 都刪掉了，v1 在 `main` 還找得到。

**Simulation（2026-12-08，在 `Platform/hw` 執行 `bash tb/run_v2_sim.sh`）：**

- `NPU_tb.v`：196 次 RUN、2,936 條 CUSTOM-0（其中 1,570 條 `READ_CNT`），全部 PASS。59 個 C model case 的 C bit-exact，31 個不合法的 case 回 status 2。
- Counter 的檢查：每次 RUN 前後各讀一次 4 個 counter，要等於 tb 從 `gemm_engine` 的 state 自己數的值；4 個加起來 + 4 = RUN 的 latency；COMPUTE 每個 token 剛好 M·⌈K/P⌉ + 7 cycles（`dot_array` latency 5，加 2）；`PARAM_ERR` 的 RUN 不改 counter；編號 4 以上讀到 0；counter 繞過 2³² 之後差值還是對。
- `dot_array_tb`（P = 4、32、64）、`axi_read_engine_tb`、`axi_write_engine_tb` 都 PASS，Verilator `--lint-only -Wall` 沒有 warning。
- Mutation：43 個 mutants，P = 4 抓到 40 個，P = 32（把 `NPU_P` 改成 32）抓到 41 個。兩種 P 都沒抓到的只有 1 個，是之前就知道的等價 mutant（拿掉「B 要寫滿 1 列」這個條件，結果剛好一樣）。P = 4 漏掉的 2 個只改到 P > 4 才會用的 slot 邏輯，P = 32 漏掉的 1 個只改到 P = 4 才會用的路徑。

BERT 的 tile，N = 125，memory model 的讀取 latency 固定 3 cycles：

| Tile | M × K | 理想值 | Simulation | LOAD_A | LOAD_B | COMPUTE | WRITE_C |
|---|---|---|---|---|---|---|---|
| Q/K/V/O、FFN up | 128 × 512 | 2,096,384 | 2,099,461 | 16,707 | 17,000 | 2,048,875 | 16,875 |
| FFN down | 32 × 2048 | 2,132,384 | 2,136,086 | 16,707 | 65,625 | 2,048,875 | 4,875 |
| BMM QKᵀ | 125 × 64 | 269,625 | 272,497 | 2,043 | 3,000 | 250,875 | 16,575 |
| BMM AV | 64 × 125 | 270,048 | 272,845 | 2,091 | 5,000 | 256,875 | 8,875 |

- 理想值是每個 beat、每個 entry 都只算 1 cycle。Simulation 的 RUN cycles = 4 個 phase 加上 4 cycles。
- Simulation 比理想值多 0.1–1.1%。
- COMPUTE 佔 92–98%。一個 cycle 只做 4 個 MAC，計算比搬資料慢很多，Opt 2 就是要處理這個。

**C model 估的每筆 inference：** FC 809,752,194 + BMM 34,539,072，約 0.84G cycles（在 `Platform/sw` 執行 `NPU_EMU_P=4 bash npu_v2_draft/run_host_test_v2.sh`）。這只有 NPU 執行 RUN 的時間，不含 software 的 `cbo`、padded 複製和 requantize。對照 v1 上板的 FC + BMM 是 2.96G（含 software）。

**Synthesis（2026-12-08）：** 用 `Platform/hw/tb/synth_standalone.tcl` 只合成 `NPU`，clock 15.385 ns（65 MHz），part xc7a100tcsg324-1。WNS = +4.776 ns，報表在 `Platform/build/unit_synth/npu_v2_opt1/`。

| 資源 | Opt 1（P = 4） | 參考：P = 32、還沒加 counter | 參考：v1（完整 SoC post-route） |
|---|---|---|---|
| LUT | 1,074（LUTRAM 176） | 1,541（LUTRAM 176） | 628（LUTRAM 172） |
| FF | 1,042 | 917 | 815 |
| BRAM | 16 RAMB36 + 1 RAMB18 | 32 RAMB36 + 8 RAMB18 | 1 RAMB18 |
| DSP | 6 | 39 | 8 |

- 最慢的 path 和 P = 32 時一樣，是 `NPU.v` 的參數檢查：`k_r` → M·K4 的乘法（DSP）→ 和 65536 比較 → `NPU_done`，10.5 ns、8 層 logic。
- 4 個 counter 讓 `NPU.v` 這一層多了約 160 個 FF、50 個 LUT。
- A buffer 剛好 16 個 RAMB36。P = 4 時深度是 16,384，是 2 的次方，沒有 P = 32 時 2,304 深的浪費。
- DRC 和 P = 32 時是同樣幾類 warning，沒有 error。

**完整 SoC 的 post-route（2026-12-08，`make prog`）：**

- WNS = +0.163 ns、WHS = +0.009 ns，timing 有過。v1 是 +0.331 / +0.014 ns。
- 最慢的 10 條 setup path 都在 CPU 裡面（`m_EX_MEM` 的 `r_mem_addr` → instruction buffer 的 PC queue，20 層 logic），hold 最小的在 smartconnect，都不是 NPU 的 path。
- NPU 用 1,075 LUT、1,056 FF、16 RAMB36 + 1 RAMB18、6 DSP，和 standalone 差不多。整個 SoC 是 29,802 LUT（47%）、35.5 個 BRAM tile（26%）、10 個 DSP；v1 是 29,325 LUT、19.5 個 BRAM tile、12 個 DSP。
- WNS 比 v1 少 0.17 ns，但 worst path 是 CPU 的。目前推測是 NPU 變大之後 placement 跟著改變，拉長了 CPU 的 path。

**上板：** 要等 software 的 v2 driver。要量每筆 inference 的 total cycles、FC/BMM 的 per-op cycles，以及每次 FC/BMM 呼叫前後 4 個 counter 的差。

---

## Opt 2：P = 32

**改了什麼：** `NPU.v` 的 `NPU_P` 從 4 改成 32，一個 cycle 做 32 個 MAC，其他 RTL 都沒動。A buffer 變成 8 塊 32-bit RAM 並排、深度 2,304，B buffer 8 塊、深度 64。

**為什麼：** Opt 1 的 phase counter 顯示 COMPUTE 佔 RUN 的 92–98%。A 已經在 BRAM 裡，一個 cycle 可以讀 8 塊 RAM 並排的 256 bits，lane 數不再被 32-bit AXI 限制。

**Simulation（2026-12-08，`bash tb/run_v2_sim.sh`）：**

- `NPU_tb.v`：196 次 RUN、2,936 條 CUSTOM-0（其中 1,570 條 `READ_CNT`），全部 PASS，counter 的檢查和 Opt 1 一樣。COMPUTE 每個 token 剛好 M·⌈K/32⌉ + 8 cycles（`dot_array` latency 6，加 2）。
- `dot_array_tb`（P = 4、32、64）、`axi_read_engine_tb`、`axi_write_engine_tb` 都 PASS，Verilator `--lint-only -Wall` 沒有 warning。
- Mutation：43 個 mutants 抓到 41 個，和 Opt 1 記的 P = 32 結果一樣。沒抓到的 2 個是等價的那個（拿掉「B 要寫滿 1 列」），和只改到 P = 4 路徑的那個。

BERT 的 tile，N = 125，memory model 和 Opt 1 一樣：

| Tile | M × K | Opt 1（P = 4） | Opt 2（P = 32） | 少了 | COMPUTE：P = 4 → 32 | P = 32 理想值 |
|---|---|---|---|---|---|---|
| Q/K/V/O、FFN up | 128 × 512 | 2,099,461 | 307,586 | 85.3% | 2,048,875 → 257,000 | 304,384 |
| FFN down | 32 × 2048 | 2,136,086 | 344,211 | 83.9% | 2,048,875 → 257,000 | 340,384 |
| BMM QKᵀ | 125 × 64 | 272,497 | 53,872 | 80.2% | 250,875 → 32,250 | 50,875 |
| BMM AV | 64 × 125 | 272,845 | 48,970 | 82.1% | 256,875 → 33,000 | 46,048 |

- LOAD_A、LOAD_B、WRITE_C 和 Opt 1 完全一樣，少掉的 cycles 全部來自 COMPUTE。
- P = 32 之後搬資料的比例變大：BMM QKᵀ 的 WRITE_C 佔 31%（16,575 / 53,872），FFN down 的 LOAD_B 佔 19%（65,625 / 344,211）。之後要不要做 B 的 double buffer、C 寫回和計算重疊，等上板看 counter 再決定。

**C model 估的每筆 inference：** FC 121,566,626 + BMM 6,203,072，約 0.13G cycles（在 `Platform/sw` 執行 `bash npu_v2_draft/run_host_test_v2.sh`，預設 P = 32）。Opt 1 是 0.84G。

**Synthesis（2026-12-08）：** 和 Opt 1 同一個 script，報表在 `Platform/build/unit_synth/npu_v2_opt2/`。WNS = +4.525 ns。

| 資源 | Opt 1（P = 4） | Opt 2（P = 32） | 參考：P = 32、還沒加 counter |
|---|---|---|---|
| LUT | 1,074（LUTRAM 176） | 1,601（LUTRAM 176） | 1,541（LUTRAM 176） |
| FF | 1,042 | 1,075 | 917 |
| BRAM | 16 RAMB36 + 1 RAMB18 | 32 RAMB36 + 8 RAMB18 | 32 RAMB36 + 8 RAMB18 |
| DSP | 6 | 39 | 39 |

- 最慢的 path 和 Opt 1 一樣是 `NPU.v` 的參數檢查（`k_r` → DSP → `NPU_done`），10.7 ns、8 層 logic。`dot_array` 的 32 個乘法不在最慢的 path 上。
- 比 Opt 1 多出來的 LUT 主要在 `dot_array`（100 → 240）和兩個 buffer（A 45 → 266、B 33 → 266）。`dot_array` 的 DSP 從 4 個變 37 個。
- BRAM：Opt 1 的完整 SoC 用了 35.5 個 BRAM tile，其中 NPU 佔 16.5 個。Opt 2 的 NPU 要 36 個，整個 SoC 估計約 55 / 135。
- DRC 和 Opt 1 是同樣幾類 warning，沒有 error。`DPIP`、`DPOP` 變多是因為 DSP 變多。

**完整 SoC 的 post-route（2026-12-08，`make prog`）：timing 沒過。**

- WNS = -0.085 ns（TNS = -1.290 ns，21 個 endpoint 沒過），WHS = +0.013 ns。
- 沒過的 path 全部在 CPU 裡面，都是同一種：`m_WB` 的 `r_rd` → forwarding → branch 比較 → RAS → redirect → icache 的 `cpu_inst_o` 的 CE，17 層 logic，15.03 ns 裡 80% 是 routing。這條 path 沒有經過 NPU。
- Opt 1 時最慢的是另一條 CPU path，還有 +0.163 ns。目前推測是 NPU 的 BRAM 從 16.5 個 tile 變成 36 個、DSP 從 6 個變成 39 個之後，placement 跟著改變，拉長了 CPU 的 routing。
- NPU 用 1,579 LUT、1,074 FF、32 RAMB36 + 8 RAMB18、39 DSP，和 standalone 差不多。整個 SoC 是 30,310 LUT（48%）、55 個 BRAM tile（41%）、43 個 DSP。

**修 timing：改 CPU 的 RAS（2026-12-08）：** TA 說可以改 CPU 的微架構（2026-12-03 Discord）。

- 沒過的 path 在 `redirect_flush` 之後，會先繞進 RAS（`ras_clear` → `fire` → `predict_valid_o`），才到 `redirect_valid_o` 和 icache。
- 可是 `redirect_flush = 1` 的時候，`ras_predict_valid` 是多少都沒差：`redirect_valid_o`、`ID_clear` 都是和 `redirect_flush` OR 起來，`redirect_pc_o` 讓 `redirect_flush` 優先，EX 的 `ras_predicted` 會被 `EX_clear` 清掉。
- 所以 RAS 的 `predict_valid_o` 改用 `hold`（`ras_clear` 去掉 `redirect_flush`），RAS 自己 push、pop 還是用原本的 `clear`。改了 `RAS.v`、`PipelineCtrl.v`、`Backend_top.v`，大約 20 行。
- 沒有加 register，每個 cycle 的行為和原本一樣，cycle 數不會變。
- 照 timing 報表，`redirect_flush` 到 `ras_predict_valid` 這段約 2.5 ns，改完剩一個 OR。目前推測這條 path 會多出約 2 ns，但 CPU 還有別的 path 很緊，要重跑才知道。
- 驗證（`bash tb/run_ras_eq.sh`）：改之前和改之後的 `Backend_top` 一起跑，吃同樣的隨機指令（branch、jal、call、ret、load、store、`cbo`、`fence.i`、CUSTOM-0、M extension）和隨機的 bus 回應，每個 cycle 比對所有輸出和 RAS 的 sp，每 1,000 cycles 比對 register file。8 個 seed、每個 300,000 cycles，全部一樣。CPU 一共吃了 304,923 條指令，`redirect_flush` 59,281 次，RAS 預測 14,279 次，其中 1,518 次和 `redirect_flush` 在同一個 cycle，也就是唯一行為有改的情況。隨機指令偶爾會讓 CPU 一直等，例如打到沒有 slave 的位址，tb 遇到 3,000 cycles 沒吃新指令就兩邊一起 reset，8 個 seed 共 reset 12 次。
- 3 個故意改錯的版本都抓到：RAS 在 flush 的 cycle 也 push/pop、`predict_valid_o` 不看 `hold`、`redirect_pc_o` 讓 RAS 優先（這個只在兩個同時發生時才會錯，抓到 28 個 cycle）。
- Verilator lint：`Backend_top` 改之前、改之後都是同樣 96 個 warning，都是 CPU 原本就有的。

**改完 RAS 之後的完整 SoC post-route（2026-12-08，`make prog`，commit `d047faa`）：timing 過了。**

- WNS = +0.173 ns、WHS = +0.013 ns，沒有 endpoint 不過。Synthesis log 確認用的是改過的 `RAS.v`。
- 原本沒過的 RAS path 不在最慢的 path 裡了。
- 現在最慢的是 reset：`cpu_psr`（processor system reset）→ NPU `gemm_engine` 的 `c_idx_r` 的 async clear，+0.173 ns，0 層 logic，14.3 ns 都是 routing。第二慢是 CPU 的 `m_EX_MEM` → PC queue 的 CE，+0.199 ns，和 Opt 1 時最慢的是同一類。
- NPU 用 1,581 LUT、1,074 FF、32 RAMB36 + 8 RAMB18、39 DSP。整個 SoC 是 30,280 LUT（48%）、55 個 BRAM tile（41%）、43 個 DSP。
- Slack 還是很小。之後 NPU 再變大，reset 到 NPU 的 routing 和 CPU 的 path 都可能先不過。

**上板：** 和 Opt 1 一樣要等 software 的 v2 driver。

---

## Opt 3：requantize 搬進 NPU

**改了什麼：** 新增 funct7 = 1 的 4 條指令（`SET_BIAS`、`SET_QM`、`SET_QO`、`RUN_Q8`），規格見 `Platform/sw/npu_v2_draft/NPU_README_v2.md` 第 11 節。`RUN_Q8` 在 NPU 裡把 `acc` 加上 bias、照 TFLM 的 `MultiplyByQuantizedMultiplier` requantize、加 output offset、clamp，直接把 int8 寫進 output tensor。funct7 = 0 的指令完全不變。

**為什麼：** `integration-v2` 上板（2026-12-11，sample 0）CPU requantize 一共 252.8M cycles，佔一筆 inference 的 24.2%，是 NPU RUN（137.1M）的 1.84 倍。

**規格（2026-12-11 定案）：**

- requantize 放在 `dot_array` 和 C buffer 中間，一個 cycle 收一個，和 COMPUTE 重疊。
- C 可以是任何 byte address，ldc 單位是 byte。第一個和最後一個 W beat 用 `WSTRB` 遮掉不屬於這列的 bytes。
- 有 bias 時，RUN 一開始先讀 M 個 int32 進 bias buffer（256 × 32 LUTRAM），算在 LOAD_A。
- 只做右移：shift −31 ~ 0。shift > 0 時 software 改用 RUN 加 CPU requantize，BERT 沒有這種 op。
- `act_min`、`act_max` 包在 `SET_QO` 的 rs2，各 16 bits。NPU 只看 funct7 的 bit 0。

**RTL（`Platform/hw/srcs/`）：**

| File | 內容 |
|---|---|
| `requant_unit.v`（新） | 6 個 cycle 的 pipeline：加 bias、32 × 32 乘法（乘積存兩次給 DSP 用）、加 2³⁰ 取高 32 bits、右移和 rounding bit、加 rounding 和 output offset；clamp 是組合邏輯，在寫進 C buffer 的同一個 edge |
| `gemm_engine.v` | `BIAS_START`、`BIAS_RUN` 兩個 state；C buffer 拆成 4 個 byte lane；int8 模式的 byte 位置、寫回長度、`WSTRB`；int8 模式等 M 個 requantize 結果寫完才離開 COMPUTE |
| `NPU.v` | funct7 bit 0 的 decode、5 個新的 register、`RUN_Q8` 的參數檢查；`M_AXI_WSTRB` 改成 `gemm_engine` 給 |
| `axi_write_engine.v` | 只改註解 |

**C model 和 host test（在 `Platform/sw` 執行 `bash npu_v2_draft/run_host_test_v2.sh`）：** `npu_emu_run_q8()` 和 TFLM 自己的 `MultiplyByQuantizedMultiplier` 比，840 / 840 PASS，ASan/UBSan 沒有錯；故意放進 C model 的 12 種錯誤全部抓到，其中 5 種是 `RUN_Q8` 的。理想 cycle 數（只算 RUN）：FC 121,566,626 → 118,147,617，BMM 6,203,072 → 5,075,072，主要是 WRITE_C 少了 4 倍。CPU requantize 省下的時間不在這裡面。

**Simulation（2026-12-11，在 `Platform/hw` 執行 `bash tb/run_v2_sim.sh`）：**

- `NPU_tb.v`：507 次 RUN、8,594 條 CUSTOM-0（其中 4,042 條 `READ_CNT`），全部 PASS。C model 的 case：RUN 59 個 + 不合法 31 個，RUN_Q8 111 個 + 不合法 25 個，int8 的 C 每個 byte 都一樣。
- RUN_Q8 另外由 tb 自己照 gemmlowp 的寫法算 reference（64-bit、除法向 0 截斷，和 RTL 的 pipeline 寫法不同），測 C 的 4 種 byte 位置、ldc = M（列和列共用 word）、M = 256 從 byte 3 開始（65 words）、一列跨 4 KiB、每一種 shift、mult = 0 和 2³¹ − 1、`act_min = act_max`、bias 用到 int32 全範圍、bias 讀取和 write response 的 AXI 錯誤、RUN_Q8 和 RUN 交錯、只換資料或只換 `SET_QO` 再 RUN_Q8。AXI slave 照 `WSTRB` 寫 byte，C 前後和列之間的 bytes 不能被動到，RUN 的 `WSTRB` 一定要是 1111。
- Counter：bias 算在 LOAD_A；RUN_Q8 的 COMPUTE 每個 token 剛好 M·⌈K/32⌉ + 14 cycles（比 RUN 多 requantize 的 6 cycles）。
- `requant_unit_tb.v`（新）：590,400 筆，包含每一種 shift、INT32 的極端值、`acc + bias` overflow、13,525 筆剛好在 rounding 一半的值，全部一樣；latency 固定 6 cycles、每個 cycle 都能收一筆。故意改錯的 6 種版本全部抓到。
- `dot_array_tb`（P = 4、32、64）、`axi_read_engine_tb`、`axi_write_engine_tb` 都 PASS，Verilator `--lint-only -Wall` 沒有 warning。
- Mutation：RUN_Q8 相關的 25 個 mutants（`WSTRB`、byte 位置、寫回長度、bias 的讀取和 index、COMPUTE 提早結束、ldc 單位、funct7 decode、每一項參數檢查）抓到 24 個。沒抓到的是拿掉「bias 要寫滿 M 個 words」：`axi_read_engine` 進 DONE 的同一個 edge 已經存下最後一個 beat，所以結果一樣，是等價 mutant，和 Opt 1 記的 B 那個同一類。

BERT 的 tile，N = 125，memory model 的讀取 latency 固定 3 cycles：

| Tile | RUN（Opt 2） | RUN_Q8 | 少了 | RUN_Q8 理想值 | LOAD_A | COMPUTE | WRITE_C：RUN → RUN_Q8 |
|---|---|---|---|---|---|---|---|
| Q/K/V/O、FFN up（有 bias） | 307,586 | 296,472 | 3.6% | 292,512 | 16,707 → 16,843 | 257,000 → 257,750 | 16,875 → 4,875 |
| FFN down（有 bias） | 344,211 | 342,001 | 0.6% | 337,416 | 16,707 → 16,747 | 257,000 → 257,750 | 4,875 → 1,875 |
| BMM QKᵀ（一列 125 bytes） | 53,872 | 42,937 | 20.3% | 39,250 | 2,043 → 2,043 | 32,250 → 33,000 | 16,575 → 4,890 |
| BMM AV | 48,970 | 43,720 | 10.7% | 40,048 | 2,091 → 2,091 | 33,000 → 33,750 | 8,875 → 2,875 |

- NPU 這邊省的主要是 WRITE_C。COMPUTE 每個 tile 多 750 cycles（125 個 token × 6），LOAD_A 多了讀 bias。
- 真正大的是 CPU 不用再做 requantize（上板 252.8M），這要等 driver 改好上板才量得到。

**完整 SoC 的 post-route（2026-12-11，`make prog`，commit `eac954b`）：timing 過了。**

- WNS = +0.142 ns、WHS = +0.011 ns，沒有 endpoint 不過。`post_route_utilization_npu.rpt` 裡有 `u_requant_unit`，確認是 Opt 3 的 RTL。
- 最慢的是 reset：`cpu_psr` → CPU register file 的 async clear，+0.142 ns，0 層 logic，7.2 ns 裡 94% 是 routing。不是 reset 的 path 最慢是 CPU 的 `m_EX_MEM` → PC queue 的 CE，+0.330 ns，和 Opt 2 第二慢的是同一類。
- 報表列出的最慢 10 條 setup path 和最慢 10 條 recovery path 都在 CPU，沒有 NPU 的。所以 NPU 的 setup slack 至少 +0.416 ns，reset 至少 +0.159 ns。Opt 2 時最慢的 reset 到 NPU `c_idx_r` 那條，這次不在前 10 條裡。
- `requant_unit` 用 277 LUT、151 FF、4 DSP。報表裡 `prod1_r` 是 DSP48E1 裡的 register，32 × 32 乘法用 4 個 DSP 串起來。

| 資源 | Opt 2 | Opt 3 | 多了 |
|---|---|---|---|
| NPU LUT | 1,581（LUTRAM 176） | 2,341（LUTRAM 368） | +760 |
| NPU FF | 1,074 | 1,541 | +467 |
| NPU BRAM | 32 RAMB36 + 8 RAMB18 | 32 RAMB36 + 8 RAMB18 | 0 |
| NPU DSP | 39 | 43 | +4 |
| 整個 SoC | 30,280 LUT（48%）、43 DSP | 31,066 LUT（49%）、47 DSP | +786 LUT、+4 DSP |

- LUTRAM 多了 192 個，目前推測是 bias buffer（256 × 32），因為 C buffer 拆成 4 個 lane 前後的 bit 數一樣。`gemm_engine` 自己的 LUT 從 405 變成 676，`NPU.v` 從 195 變成 290，是 byte lane、`WSTRB`、新的 register 和參數檢查。
- Slack 比 Opt 2 少 0.031 ns，最慢的還是 reset 和 CPU 的 routing，目前推測是 placement 每次不一樣造成的，不是 NPU 變慢。

**上板：** 要等 driver 改用 `RUN_Q8`。`npu_api.cc` 是張睿承的檔案，交給他改。

---

## 怎麼重現

```bash
cd Platform/hw && bash tb/run_v2_sim.sh                              # 所有 v2 testbench 和 lint
cd Platform/hw && bash tb/run_ras_eq.sh                              # CPU 的 RAS 修改，和改之前的等價檢查
cd Platform/sw && bash npu_v2_draft/run_host_test_v2.sh             # C model 測試和理想 cycle 估計（P = 32）
cd Platform/sw && NPU_EMU_P=4 bash npu_v2_draft/run_host_test_v2.sh  # 同上，P = 4（Opt 1）
# Opt 3：run_v2_sim.sh 已經包含 requant_unit_tb 和 RUN_Q8 的測資，host test 包含 RUN_Q8 的部分
```
