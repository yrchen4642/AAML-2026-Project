# Optimization 紀錄

每一項 optimization 一個 commit，commit 之後打 tag（`opt1`、`opt2`…）。這份文件記錄每一項改了什麼、怎麼量、量到的數字。
除非另外寫，cycle 數都是 65 MHz、sample 0 的 `Invoke` cycles。

## 總表

| 版本 | 改了什麼 | 每筆 inference | FC + BMM | 其他 op | 狀態 |
|---|---|---|---|---|---|
| Baseline（v1） | interface v1：一次 RUN 一個 token 的 GEMV tile，一個 cycle 4 個 MAC | 6.37G | 2.96G | 3.42G | 上板 5/5 PASS |
| 參考：Lab 2 mode 1 | Lab 2 的 NPU，`LOAD_A` + `MAC` | 5.71G | 2.29G | 3.42G | 上板 5/5 PASS |
| Opt 1 | interface v2，P = 4，phase counter | 尚待上板 | 尚待上板 | – | simulation 通過，完整 SoC post-route WNS +0.163 ns |
| Opt 2 + `sw-v2` | P = 32：一個 cycle 32 個 MAC；software 換成 v2 driver 和 `fast_ops.cc` | 1.05G | 0.426G | 0.619G | 上板 5/5 PASS（`integration-v2`），完整 SoC post-route WNS +0.173 ns |
| Opt 3 | requantize 搬進 NPU：bias、requantize、int8 寫回；driver 改用 `RUN_Q8` | 0.783G | – | – | 上板 5/5 PASS（`integration-v2` `ce3525d`），完整 SoC post-route WNS +0.142 ns |
| Opt 3 + fusion | software：連續的 int8 op 合成一次算（`fusion.cc`），FC、BMM 直接寫出 TRANSPOSE、RESHAPE 之後的排列 | 0.469G | 0.149G | 0.319G | 上板 5/5 PASS（`integration-v2` `71f7494`） |
| Opt 4 | P = 64：一個 cycle 64 個 MAC | 0.421G | 0.098G | 0.319G | 上板 5/5 PASS（`hw-v2` `7cb9b74`），完整 SoC post-route WNS +0.062 ns |
| Opt 5 | residual ADD + LayerNorm 搬進 NPU（funct7 = 2，三個 pass）；driver 是張睿承寫的 | 0.168G | – | – | 上板 5/5 PASS（`integration-v2` `715299a`，含自訂模型），完整 SoC post-route WNS +0.151 ns |
| Opt 5 + 2c | software（陳彥儒）：6 層 attention 的分數是常數，Q、K、QKᵀ 不算，分數鏈只算一列 | 0.121G | 0.084G | 0.044G | 上板 5/5 PASS（`integration-v2` `ad3119f`），bitstream 和 Opt 5 同一份 RTL |
| v3 Opt A | `gemm_engine` 讀 B、算、寫 C 重疊（B、C buffer 各兩個 bank），指令和 driver 不變 | 0.148G | – | – | 上板 5/5 PASS（`hw-v3` `3c39781`，firmware 和 Opt 5 一樣），完整 SoC post-route WNS +0.166 ns |
| v3 Opt B | P = 128：一個 cycle 128 個 MAC，只改 `NPU_P`；clock 從 65 MHz 改成 60 MHz | 0.126G | – | – | 上板 5/5 PASS（`hw-v3-optb` `901a231`，firmware 和 Opt 5 一樣），完整 SoC post-route（60 MHz）WNS +0.103 ns |
| v3 Opt A + Opt B + 2c | 合併：team/main（`v2`，含 2c）加上 v3 Opt A、Opt B，clock 60 MHz | 0.084G | 0.040G | 0.043G | 上板 5/5 PASS（`hw-v3` `fec7329`），完整 SoC post-route（60 MHz）WNS +0.103 ns |
| v3 + `sw-v3` | software（張睿承）：LN 每列 MEAN 改用整數算（`MeanQuant`），刪掉不需要的 cbo 和 LN 備份 | 0.067G | 0.038G | 0.029G | 上板 5/5 PASS（`integration-v3` `7f1509c`），bitstream 和上一列相同 |
| v3 Opt C | FC 一個 DSP 同時算兩列：a_off = 0 時兩列權重放進同一個 A port，由 hardware 判斷，driver 不變 | 0.061G | 0.032G | 0.029G | 上板 5/5 PASS（`hw-v3` `e2ff4ce`，firmware 是 `integration-v3`），完整 SoC post-route（60 MHz）WNS +0.537 ns |
| v3 Opt D | A buffer 用到 128 KB：M × ceil(K/128) ≤ 1024，FFN down 一個 tile 從 32 列變 64 列，driver 的 tiling 跟著改 | 0.057G | 0.028G | 0.029G | 上板 5/5 PASS（`hw-v3` `75fdbcc`，firmware 是 `integration-v3` `709b237`），完整 SoC post-route（60 MHz）WNS +0.246 ns |
| v3 Opt E | attention 的 softmax 搬進 NPU（funct7 = 4）：MUL、mask ADD、ADD 疊成的 LUT 和 softmax 一起算，結果直接寫成下一個 BMM 的排列 | 0.038G | 0.028G | 0.010G | 上板 5/5 PASS（`hw-v3` `05d03dd`，firmware 是 `integration-v3` `23c4c36`），完整 SoC post-route（60 MHz）WNS +0.245 ns |
| v3 Opt F + Opt G | Opt F：bias 照 vector 索引，V FC 直接寫出 Vᵀ；Opt G：算的時候先把下一個 A tile 讀進另一個 A bank（funct7 = 8） | 0.030G | 0.020G | 0.010G | 上板 5/5 PASS（`hw-v3` `e8efc18`，firmware 是 `integration-v3` `e79f7aa`），完整 SoC post-route（60 MHz）WNS +0.228 ns |
| v3 Opt H + Opt I | Opt H：CPU 一條指令 clean / inval 一整段（custom-1），D-cache 一個 cycle 掃一個 set；Opt I：LayerNorm 每一列的 MEAN、VAR 在 NPU 量化，CPU 只補判斷不了的列 | 0.025G | 0.017G | 0.008G | 上板 5/5 PASS（`hw-v3` `31abf31`，firmware 是 `integration-v3` `eddfcf5`），完整 SoC post-route（60 MHz）WNS +0.044 ns |
| v3 Opt J | NPU 改用 AXI 4-outstanding burst 與 full-tail prefetch；CPU 與 NPU 切開 critical path、整理 reset tree，clock 拉到 90 MHz，指令和 driver 不變 | 0.024G | 0.016G | 0.008G | 上板 5/5 PASS（`hw-v3`，90 MHz 每筆 0.270 s、五筆合計 1.374 s），完整 SoC post-route（90 MHz）WNS +0.182 ns |
| TANH 查表 | software（陳彥儒）：pooler 的 int8 TANH 在 Prepare 用原本的 reference 把 256 種輸入算成一張表，Eval 只查表 | 0.0237G | 0.016G | 0.008G | 上板 5/5 PASS（`integration-v3`，bitstream 和 Opt J 同一份 RTL），五筆合計 1.345 s（同一塊板子上 Opt J 是 1.373 s） |
| ATTN 表快取 | software（陳彥儒）：`run_attn` 每組 ATTN 記住上次建好的 MUL／mask ADD／ADD 合成表，k1、k2 和 mask 都沒變就沿用，不再每次 Eval 重建 | 0.0227G | 0.016G | 0.007G | 上板 5/5 PASS（`integration-v3`，同一份 optJ bitstream），五筆合計 1.298 s（同一塊板子上 TANH 查表是 1.345 s） |
| 2c 的 P·V、O FC 只算一列 | software：2c 的 5 層裡 125 列都一樣，P·V 和 O FC 只算第 0 列，再由 NPU 複製成 125 列（`NPU_README.md` 第 16.6 節） | 沒有單獨上板 | – | – | 和 Opt K 一起量，bitstream 和 Opt J 相同 |
| v3 Opt K | FFN 第一個 FC 記下不是 0 的輸出，第二個 FC 只讀、只算這些（`SP_CAP`、`RUN_SP`，`NPU_README.md` 第 27 節） | 0.0171G | 0.0134G | 0.0036G | 上板 5/5 PASS（`hw-v3` `469653c`，firmware 是 `integration-v3` `6931cb0`，包含上一列），每筆 0.190 s、五筆合計 0.988 s，完整 SoC post-route（90 MHz）WNS +0.162 ns |

Baseline 和 Lab 2 的數字來自 `BASELINE_LAB2.md`（2026-12-07 上板）。

v3 Opt A、Opt B 那兩列是在沒有 2c 的 firmware（和 Opt 5 一樣）上量的，三個合在一起是「v3 Opt A + Opt B + 2c」那一列。從那一列開始，每筆 inference 是 sample 1–4 的平均，FC + BMM、其他 op 是暖機後 sample 0 的 profile，和前面幾列用第一次 inference 不同。

v3 Opt B 起 clock 是 60 MHz，之前都是 65 MHz。表裡是 cycles，換成時間要用各自的 clock。

v3 Opt C 之後的列用的都是 `integration-v3` 的 firmware（`hw-v3` 加上張睿承的 `sw-v3`），Opt C 之前同一份 firmware 在 Opt B 的 bitstream 上是 66.83M。

Opt 3 的兩列是張睿承用 Opt 3 的 bitstream 上板量的，total 是選單 `t` 五筆的平均（`Platform/sw/project/NPU_README.md` 第 13.8 節）。Opt 3 + fusion 的 FC + BMM 和其他 op 是 2026-12-12 在劉冠璘的板子上跑 sample 0 profile 量的（467.85M），同一塊板子 `t` 五筆平均 471.66M，比張睿承量的多 0.5%。Driver 和 fusion 都是張睿承的 software，見下面 Opt 3 一節。

Opt 2 那一列是 `integration-v2` 修正 `g_clean_once` 之後（`d0d8773`）上板量的（Opt 2 的 hardware 加上張睿承的 `sw-v2`）：total 是選單 `t` 五筆的平均，FC + BMM 和其他 op 是 `t` 之後再跑一次 sample 0 的 per-op profile。其他 op 從 3.42G 降到 0.62G 是 `sw-v2` 的 `fast_ops.cc`，不是 hardware；FC + BMM 也包含 CPU 做的 requantize。Opt 1 沒有和 `sw-v2` 一起上板。

---

## Baseline：v1

- 一次 RUN 只算一個 token 的一塊 GEMV：M ≤ 252 列、K ≤ 254。
- A 要 software 打包（一個 word 放 4 列），K > 254 要切段再由 software 加總，zero-point offset 用 row sum 摺疊。
- 每筆 inference 941,081 次 RUN。FC 42.2%、BMM 4.3%、其他 op 53.5%（2026-12-05 上板）。

---

## Opt 1：interface v2，P = 4

**改了什麼：**

- 一次 RUN 做一塊 A（M ≤ 256 列、K ≤ 2048）對 N 個 token。A 讀進 NPU 之後給 N 個 token 重複用，每筆 inference 的 RUN 從 941,081 次降到 517 次（照 `Platform/sw/project/NPU_README.md` 第 7 節的 tiling 算）。
- K 一次做完，software 不用切段再加總。
- A、B 直接用 TFLM 原本的 row-major，不用打包。
- Zero-point offset 在 hardware 乘之前加上去。
- 一個 cycle 還是 4 個 MAC（P = 4），和 v1 一樣。加 lane 的效果留到 Opt 2 再算。
- 加上 4 個 phase cycle counter（`READ_CNT`），之後每一項都用它看時間花在哪個 phase。規格見 `Platform/sw/project/NPU_README.md` 第 2.1 節。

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

**C model 估的每筆 inference：** FC 809,752,194 + BMM 34,539,072，約 0.84G cycles（在 `Platform/sw` 執行 `NPU_EMU_P=4 bash project_tests/run_host_test.sh`）。這只有 NPU 執行 RUN 的時間，不含 software 的 `cbo`、padded 複製和 requantize。對照 v1 上板的 FC + BMM 是 2.96G（含 software）。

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

**C model 估的每筆 inference：** FC 121,566,626 + BMM 6,203,072，約 0.13G cycles（在 `Platform/sw` 執行 `bash project_tests/run_host_test.sh`，預設 P = 32）。Opt 1 是 0.84G。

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

**上板（2026-12-10，`integration-v2` 的 `95ad0f0`：Opt 2 的 hardware 加上 `sw-v2` 的 `8ac6110`）：**

- `make prog`：WNS = +0.173 ns、WHS = +0.013 ns，和 `hw-v2` 一樣，報表確認是 `u_gemm_engine`。
- 選單 `t`：五筆 Golden Test 全部 PASS。每筆 1,051,586,332–1,051,978,633 cycles（約 16.18 s），五筆合計 5,258,654,171 cycles（80,902 ms）。
- 比 v1（6.37G）快 6.06 倍，比 Lab 2 mode 1（5.71G）快 5.43 倍。
- 選單 `l` → `p`（sample 0，1,051,827,590 cycles）：FC 50 次呼叫、389 次 RUN，BMM 128 次呼叫、128 次 RUN，`fallbacks`、`errors` 都是 0。BMM 有 64 次要複製 A 和 B（AV 的 K = 125 不是 4 的倍數）。

FC 和 BMM 的時間（sample 0，`npu_print_stats()` 和 per-op profile）：

| | FC | BMM | 合計 | 佔 Invoke |
|---|---|---|---|---|
| op 的 cycles（per-op profile） | 342,672,341 | 91,278,295 | 433,950,636 | 41.3% |
| NPU RUN（`run`） | 129,154,480 | 7,912,201 | 137,066,681 | 13.0% |
| CPU requantize（`requant`） | 197,684,368 | 54,780,698 | 252,465,066 | 24.0% |
| driver 其他：`cbo`、BMM 的複製、CUSTOM-0（`cycles − run − requant`） | 15,624,479 | 20,866,025 | 36,490,504 | 3.5% |
| kernel 在 driver 外面 | 209,014 | 7,719,371 | 7,928,385 | 0.8% |
| `clean_lines` / `inval_lines` | 938,762 / 576,065 | 80,512 / 189,056 | | |

RUN 的 4 個 phase，和 C model 的理想值比：

| Phase | FC 上板 | FC 理想 | BMM 上板 | BMM 理想 |
|---|---|---|---|---|
| LOAD_A | 7,638,358 | 6,357,248 | 316,788 | 259,072 |
| LOAD_B | 16,227,411 | 12,288,640 | 1,247,170 | 384,000 |
| COMPUTE | 98,696,264 | 98,312,224 | 4,176,000 | 4,048,000 |
| WRITE_C | 6,587,456 | 4,608,514 | 2,170,963 | 1,512,000 |
| 合計 | 129,149,489 | 121,566,626 | 7,910,921 | 6,203,072 |

- 4 個 phase 加起來和 `run` 只差 1–5k cycles（每次 RUN 約 10–13 cycles），counter 量到的就是 RUN 的全部時間。
- COMPUTE 只比理想值多 0.4%（FC）和 3.2%（BMM），多出來的主要在搬資料。用 burst 數換算，每個 read burst 約多 52–62 cycles，每個 token 的 C 寫回約多 41 cycles，目前推測就是 DDR 的 read latency 和等 BRESP 的時間。RUN 一共比理想值多 9.3M cycles（7.3%）。
- **CPU requantize 是 NPU RUN 的 1.84 倍：** FC 每個 output 約 42.9 cycles（4,608,514 個），BMM 約 36.2 cycles（1,512,000 個）。
- `clean_lines` 的 938,762 條裡，約 795k 條是 50 個 FC filter。五筆 sample 的 cycles 幾乎一樣，表示 filter 每筆都重新 clean 了，`clean_operand` 只 clean 一次的設計沒有生效。原因是 `g_clean_once_n` 被編進 `.sbss`，位址在 `__bss_end` 後面，crt0 開機時不會清零（`linker.ld` 的 `.bss` 只收 `.bss`、`.bss.*`、`COMMON`）。開機時它是 DDR 裡剩下的值。2026-12-10 修正：把 count 和 64 個 slot 放進同一個 struct（516 bytes），compiler 改放 `.bss`，開機會清零；重編之後 `g_clean_once` 在 `0x62cb3d10`，`__bss_end` 後面已經沒有 `npu_api.cc` 的變數。修正後的上板結果在下面「修正 `g_clean_once` 之後」。

其他 op（sample 0 的 per-op profile，照 model 裡的位置分）：

| 部分 | cycles | 佔 Invoke |
|---|---|---|
| LayerNorm 17 組（MEAN ×2、SQUARED_DIFFERENCE、ADD ×2、RSQRT、MUL ×3、SUB） | 345,385,829 | 32.8% |
| attention score 的 MUL、ADD mask、ADD | 95,664,911 | 9.1% |
| Softmax | 66,481,121 | 6.3% |
| residual ADD、embedding 的 ADD | 66,426,516 | 6.3% |
| Transpose、Reshape | 42,881,266 | 4.1% |
| 其他（GATHER、TANH、QUANTIZE 等） | 808,230 | 0.1% |
| 合計 | 617,647,873 | 58.7% |

和 v1 比，LayerNorm 從 1.58G 降到 0.35G，Softmax 從 0.95G 降到 0.066G（`fast_ops.cc`）。現在最大的兩塊是 LayerNorm（32.8%）和 CPU requantize（24.0%），NPU RUN 只佔 13.0%。

**修正 `g_clean_once` 之後上板（2026-12-11，`integration-v2` 的 `d0d8773`，hardware 沒變，只重跑 `make run`）：**

- 選單 `l` → `a`：CPU load/store 16 筆、NPU self-test（4 組 RUN、PARAM_ERR、READ_CNT）全部 PASS。
- 選單 `t`：五筆全部 PASS。sample 0 是 1,053,280,296 cycles，sample 1–4 是 1,045,112,981–1,045,513,944。五筆合計 5,234,244,455 cycles（80,526 ms），比修正前少 24,409,716（0.46%）。
- 五筆平均 1,046,848,891 cycles，比 v1（6.37G）快 6.08 倍，比 Lab 2 mode 1（5.71G）快 5.45 倍。
- Sample 1–4 每筆比修正前少約 6.47M cycles（0.62%）。Sample 0 是開機後第一筆，filter 還是要 clean 一次，比 sample 1–4 多約 8.0M。

選單 `l` → `p` 的 sample 0（在 `t` 之後跑，filter 已經 clean 過）：

| | 修正前（`95ad0f0`） | 修正後（`d0d8773`） | 差 |
|---|---|---|---|
| Invoke | 1,051,827,590 | 1,045,347,613 | −6,479,977 |
| FC 的 `clean_lines` | 938,762 | 144,056 | −794,706 |
| FC 的 driver 其他（`cycles − run − requant`） | 15,624,479 | 7,700,192 | −7,924,287 |
| NPU RUN（FC + BMM） | 137,066,681 | 137,120,201 | +53,520 |
| CPU requantize（FC + BMM） | 252,465,066 | 252,825,353 | +360,287 |
| FC + BMM（per-op profile） | 433,950,636 | 426,487,601 | −7,463,035 |
| 其他 op | 617,647,873 | 618,634,408 | +986,535 |

- 少掉的 794,706 條就是 50 個 FC filter：filter 共 25,428,992 bytes，是 794,656 條，多的 50 條目前推測是每個 filter 的起點沒有對齊 32 bytes，各多碰到 1 條。剩下的 144,056 條是 FC 的 A（M = 125 算出來是 144,032 條）。
- FC 的 driver 其他少了 7.92M cycles，平均每條 `cbo.clean` 約 10 cycles。
- 除了 filter 的 clean，其他部分多了約 1.44M（0.14%）：COMPUTE 一個 cycle 都沒變；requantize 多 0.14%，NPU 搬資料的 3 個 phase 各多 0.1–0.5%，其他 op 合計多 0.16%。Sample 0 在兩版都要 clean filter，也一樣多了 0.14%，所以這不是修正造成的。`fast_ops.cc` 在 link 順序裡排在 `npu_api.cc` 前面，code 位址不會動，`g_model` 兩版都在 `0x60053920`；NPU 搬資料的時間也變了，這和 CPU 的 code 無關，目前推測是兩次上板之間 DDR 的時間不同，尚待確認。之後比較兩個版本時，0.2% 以內的差異先不要當成改進或退步。

---

## Opt 3：requantize 搬進 NPU

**改了什麼：** 新增 funct7 = 1 的 4 條指令（`SET_BIAS`、`SET_QM`、`SET_QO`、`RUN_Q8`），規格見 `Platform/sw/project/NPU_README.md` 第 12 節（在 `hw-v2` 上時是 `npu_v2_draft/NPU_README_v2.md` 第 11 節）。`RUN_Q8` 在 NPU 裡把 `acc` 加上 bias、照 TFLM 的 `MultiplyByQuantizedMultiplier` requantize、加 output offset、clamp，直接把 int8 寫進 output tensor。funct7 = 0 的指令完全不變。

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

**C model 和 host test（`hw-v2` 上在 `Platform/sw` 執行 `bash npu_v2_draft/run_host_test_v2.sh`；合進 `integration-v2` 之後是 `bash project_tests/run_host_test.sh`）：** `npu_emu_run_q8()` 和 TFLM 自己的 `MultiplyByQuantizedMultiplier` 比，840 / 840 PASS，ASan/UBSan 沒有錯；故意放進 C model 的 12 種錯誤全部抓到，其中 5 種是 `RUN_Q8` 的。理想 cycle 數（只算 RUN）：FC 121,566,626 → 118,147,617，BMM 6,203,072 → 5,075,072，主要是 WRITE_C 少了 4 倍。CPU requantize 省下的時間不在這裡面。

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

**合進 `integration-v2`（2026-12-11）：** `hw-v2` 的 C model 和測試原本在 `sw/npu_v2_draft/`，`sw-v2` 已經把這個資料夾拆到 `project/` 和 `project_tests/`，所以 RUN_Q8 的部分照新的位置搬過去：

- `npu_cmd.h` 加上 funct7 = 1 的指令和 wrapper，`npu_emu.cc` 加上 `npu_emu_run_q8()`，`NPU_README.md` 加上第 12 節（12.6 節是 `npu_api.cc` 要改的地方）。
- `npu_model_test.cc` 加上 RUN_Q8 對照 TFLM 的測試；FC/BMM 用 RUN_Q8 的範例流程放在新的 `q8_example_test.cc`；`run_host_test.sh` 多跑這個範例和 5 個 RUN_Q8 的 mutant。
- RTL 和 `hw-v2` 只差註解（README 的路徑）。
- 結果：`run_host_test.sh` 的 model test 469 / 469、host test 737 / 737、fast ops 4,664 / 4,664、q8 example 371 / 371，ASan/UBSan 沒有錯，12 個 mutant 全部抓到；`run_v2_sim.sh` 全部 PASS，數字和 `hw-v2` 一樣；rv32 `make sw_build` 沒有 warning。`npu_api.cc` 沒動，所以現在的 driver 還是用 RUN。

**Driver（張睿承，`ce3525d`，2026-12-11）：** `npu_api.cc` 照 `NPU_README.md` 第 12.5、12.6 節改用 `RUN_Q8`：

- C 直接是 output tensor 裡的位置 `out + n0·M + m0`，ldc = M bytes；bias 每塊 tile 送 `bias + m0`，BMM 送 0；`SET_QM`、`SET_QO` 每次呼叫送一次。
- 第一次 RUN 前 clean output 頭尾不完整的 line、inval 中間的 line；最後一次 RUN 之後 inval 整段，出錯時也一樣。
- 量化參數不在第 12.3 節的範圍內就走原本的 RUN 加 CPU requantize。BERT 的 op 都在範圍內。
- bias 在 `.rodata`，和 filter 一樣只 clean 第一次。`NPU_CLEAN_ONCE_SLOTS` 後來從 64 改成 160（`4ceedb6`），50 個 FC 的 filter 加 bias 共 100 段才放得下。

**Fusion（張睿承，`e15d3e0`～`71f7494`，2026-12-12）：** 連續的 int8 op 由第一個 op 一次算完，後面的 op 偵測到已經算完就跳過，符合助教 2026-12-07 的說明。每次 inference 74 組、跳過 173 個 op，細節在 `NPU_README.md` 第 13 節。和 NPU 有關的兩種：

- FC_HEADS：Q、K、V 的 FC 用 `RUN_Q8` 把每個 head 的 64 欄寫到 TRANSPOSE 輸出裡的位置（C = 該 head 區塊裡的位置，ldc = 64），RESHAPE 和 TRANSPOSE 跳過。一次 RUN 不能跨 head，所以 A tile 從 128 列變 64 列。
- BMM_OUT：attention 輸出的 BMM 不呼叫 TFLM 的 `TransposeRowsColumns`，V 直接轉置進 `g_Apad`；每個 head 以列間距 512 寫進 RESHAPE 的輸出，TRANSPOSE 和 RESHAPE 跳過。memory planner 把這個輸出放在機率的同一段記憶體，所以第一次 RUN 前先把 8 個 head 的輸入全部複製走（`stage_all`）。
- 兩種的 output 範圍都只有 NPU 在寫，輸入在第一次 RUN 前已經讀完，第 12.5 節的 clean / inval 規則照樣成立。BMM_OUT 每個 head 的範圍裡夾著其他 head 的欄位，那些欄位同樣是 NPU 寫的，inval 不會丟掉有用的資料。

**上板（張睿承量，Opt 3 bitstream，選單 `t` 五筆平均，五筆都 PASS）：**

| 版本 | cycles / inference | 和 Opt 2 比 |
|---|---|---|
| Opt 2 + `sw-v2`（`d0d8773` 之後） | 1,046.8M | – |
| Opt 3 `RUN_Q8`，不融合 | 782.55M | −25.2% |
| + LayerNorm、attention 的 op 融合，Softmax 每列查表，TRANSPOSE 整塊複製 | 542.5M | −48.2% |
| + FC_HEADS，SQD_MEAN 依 mean 共用表 | 513.7M | −50.9% |
| + BMM_OUT | 503.9M | −51.9% |
| + FC 權重只 clean 一次，ATTN 機率直接交給 BMM，V 4 × 4 區塊轉置 | 487.4M | −53.4% |
| + residual ADD 用 2D 表 | **469.4M** | **−55.2%** |

- `RUN_Q8` 比 Opt 2 少了約 264M。CPU requantize 在 Opt 2 是 252.8M（sample 0），目前推測省下的大多是這部分，`RUN_Q8` 不融合那一版沒有 FC、BMM 的 profile 可以對。
- 最後一版 469.4M 比 v1（6.37G）快 13.6 倍，比 Lab 2 mode 1（5.71G）快 12.2 倍。五筆合計 36.10 s。

**Host 上重跑（2026-12-12，`71f7494`，沒有重新上板）：**

- `run_host_test.sh`：model test 469 / 469、host test 785 / 785、fast ops 5,280 / 5,280、q8 example 371 / 371，ASan/UBSan 沒有錯，12 個 mutant 全部抓到。
- rv32 `make sw_build` 沒有 warning。
- host model（`HOST_DEFINES=-DNPU_SW_EMU=1`）：golden 5 / 5 PASS，logits 和合進 Opt 3 之前的 `db9e958` 每個 bit 都一樣；`compare_random.sh` 200 筆隨機輸入和 `db9e958` 全部一樣。
- 每次 inference 613 次 RUN 都是 `RUN_Q8`（FC_HEADS 把 tile 切小，所以比 517 次多），沒有 fallback、沒有 error。

---

## Opt 4：P = 64

**改了什麼：** `NPU.v` 的 `NPU_P` 從 32 改成 64，一個 cycle 算 64 個 MAC。`gemm_engine`、`dot_array` 在 Opt 2 就寫成 P = 4–64 都能用，`dot_array` 的 latency 從 6 變 7 cycles。Driver、C model 和指令都不用改。

**為什麼：** Opt 3 + fusion 上板 profile（2026-12-12，`71f7494`，sample 0，467.85M）：

- FC 的 COMPUTE 是 99.15M，P = 32 的理想值是 98.31M（3.146G MAC ÷ 32），只多 1%。四個 phase 加起來只比 CPU 等 RUN 的時間少 0.04M，NPU 這邊卡在 MAC 數。
- FC + BMM 一共 149.0M（31.9%），其他 318.8M 是 CPU 上的 element-wise op：LayerNorm 202.4M（43.3%）、attention 的 scale、mask、Softmax 66.4M（14.2%）、residual ADD 49.1M（10.5%）。
- MAC 加倍最多省 51.7M（11%），改動最小，所以先做。

**驗證（2026-12-12）：**

- `run_v2_sim.sh`：`dot_array_tb` 在 P = 32、64、4 都 PASS（P = 64 時 latency 7），`NPU_tb` 在 P = 64 下 507 次 RUN 全部 PASS，Verilator lint 沒有 warning。
- `NPU_EMU_P=64 bash project_tests/run_host_test.sh`：model test 469 / 469、host test 783 / 783（少的 2 項只在 P = 32 時檢查理想值）、fast ops 5,280 / 5,280、q8 example 371 / 371，ASan/UBSan 沒有錯，12 個 mutant 全部抓到。
- C model 的理想值（`RUN_Q8`，只算 RUN）：FC 的 COMPUTE 98.31M → 49.16M，BMM 4.05M → 2.02M。

**完整 SoC 的 post-route（2026-12-12，`make prog`）：timing 過了。** 跑 `make prog` 時的 commit 是 `4aa5ea3`，之後接到 `2e53e4a` 後面變成 `7cb9b74`，RTL 一樣。

- WNS = +0.062 ns、WHS = +0.016 ns，沒有 endpoint 不過。`u_dot_array` 用 74 個 DSP，確認是 P = 64 的 RTL。
- 最慢的是 CPU 的 `m_EX_MEM` → PC queue 的 CE，20 層 logic，14.9 ns 裡 73% 是 routing，和 Opt 3 裡不是 reset 的最慢 path 同一類（Opt 3 是 +0.330 ns）。最慢的 reset path 是 `cpu_psr` → CPU divider 的 async clear，+0.909 ns。
- 報表列出的最慢 10 條 setup path 都在 CPU，所以 NPU 的 setup slack 至少 +0.150 ns。

| 資源 | Opt 3 | Opt 4 | 多了 |
|---|---|---|---|
| NPU LUT | 2,341（LUTRAM 368） | 2,991（LUTRAM 368） | +650 |
| NPU FF | 1,541 | 1,544 | +3 |
| NPU BRAM | 32 RAMB36 + 8 RAMB18 | 32 RAMB36 + 16 RAMB18 | +8 RAMB18 |
| NPU DSP | 43 | 80 | +37 |
| 整個 SoC | 31,066 LUT（49%）、55 BRAM tile、47 DSP | 31,702 LUT（50%）、59 BRAM tile（43.7%）、84 DSP（35%） | +636 LUT、+4 BRAM tile、+37 DSP |

- `dot_array` 的 DSP 從 37 變 74，LUT 從 282 變 415。
- A buffer 和 B buffer 的 LUT 各從約 262 變約 528，B buffer 的 RAMB18 從 8 變 16。目前推測是 entry 從 256 bits 變 512 bits，寫入時選 slot 的 mux 跟著加倍。A buffer 的 RAMB36 還是 32 個。
- Slack 比 Opt 3 少，最慢的還是 CPU，目前推測是 NPU 變大之後 placement 不一樣造成的。

**上板（2026-12-12，劉冠璘的板子，`integration-v2` `2e53e4a` 的 firmware，5 筆都 PASS）：**

| | Opt 3 + fusion | Opt 4 | 差 |
|---|---|---|---|
| 選單 `t` 五筆平均 | 471.66M | 420.75M | −50.91M（−10.8%） |
| 五筆合計 | 36.28 s | 32.37 s | −3.91 s |
| sample 0 profile 的 `Invoke` | 467.85M | 416.95M | −50.90M |
| FC | 133.51M | 84.49M | −49.02M |
| FC 的 COMPUTE | 99.15M | 50.06M（理想值 49.16M） | −49.09M |
| BMM | 15.53M | 13.55M | −1.98M |
| 其他 op | 318.81M | 318.91M | 0 |

- 和事先估的一樣：sample 0 約 416M，五筆平均約 420M。省下的全部是 COMPUTE，LOAD、WRITE_C 和 CPU 上的 op 都沒變。
- 比 v1（6.37G）快 15.1 倍，比 Lab 2 mode 1（5.71G）快 13.6 倍。
- 現在 FC + BMM 只占 23.5%，其他 76.5% 是 CPU 上的 element-wise op。NPU 這邊剩下最大的是 LOAD_A + LOAD_B 27.8M（6.7%），比再把 MAC 加倍（P = 128，RTL 不支援）會省的 26.2M 還多。
- 拆 profile 用的 script 還沒放進 repo，log 和 CSV 在 `Platform/build/board_logs/`、`Platform/build/profiles/`（不在 git 裡）。

---

## Opt 5：residual ADD + LayerNorm 搬進 NPU

**改了什麼：** 新增 funct7 = 2 的 5 個指令（`LN_SET`、`LN_RUN`、`LN_RD_SUM`、`LN_SET_MEAN`、`LN_SET_RS`）和 `ln_engine.v`。一個 LayerNorm 分三個 pass：pass 1 讀 in1、in2 做 residual ADD 存進 NPU 裡的 X buffer（64 KB），算每列的和；pass 2 算每列 `SQUARED_DIFFERENCE(x, mean)` 的和；pass 3 讀 γ、β，做 MUL、MUL、MUL、SUB、ADD 寫出 out。每個 op 都和 TFLM 的 int8 kernel bit-exact。MEAN 最後一步用 float、RSQRT 一列只算一次，留在 CPU，在 pass 之間用 `LN_RD_SUM` 讀和、用 `LN_SET_MEAN`、`LN_SET_RS` 寫回。規格在 `Platform/sw/project/NPU_README.md` 第 14 節。funct7 = 0、1 的指令不變。

**為什麼：** Opt 4 上板 profile（sample 0，416.95M）裡 LayerNorm 相關的 op 合計 251.5M（60%）：LN_TAIL 155.56M、residual ADD 49.14M、SQD_MEAN 31.78M、第一個 MEAN 12.78M、eps + RSQRT 2.28M。17 個 LayerNorm 前面都是一個 ADD，輸出只給 LayerNorm 用（從 model 檔確認過），所以一起做。陳彥儒建議 residual ADD 一起做、softmax 先不放（他的 software 優化會讓 8 層裡 6 層的 softmax 只算一列）。

**驗證（2026-12-13）：**

- `run_host_test.sh`：`npu_model_test` 拿 C model 和 TFLM 的 `AddFunc`、`MulElementwise`、`SubElementwise`、`SquaredDifference` 比：BERT 的參數和大小、120 組隨機參數和形狀、每個限制的兩側，1,137 / 1,137。新增 3 個 C model mutant，都抓到。
- `run_v2_sim.sh` 的 `ln_tb`：C model 產生的 52 個合法、87 個不合法的 case，S 和 out 每個 byte 都一樣；另外測 AXI stall、SLVERR、pass 之間插 gemm 的 `RUN`、row ≥ 128、不認得的 idx。手動跑 15 個 RTL mutant 全部抓到。
- 陳彥儒用 host model 匯出的真實資料（2026-12-14）：sample 0、3 和 3 筆隨機輸入，每筆取 op 6、35、329 的 LayerNorm，一共 15 組 125 × 512。C model、RTL（`LN_GOLDEN` 加進 `ln_tb`）的 S1、S2、out，和 CPU 用每列的和算出的 mean、var（1,875 列），都和 TFLM 每個 byte 一樣。
- `NPU_tb` 改成 funct3 = 0–6 時 funct7[1] 送 0（原本亂數，現在 funct7[1] = 1 是 LN 指令）。
- RTL simulation 的 cycles（memory model latency 3 cycles，R = 125、C = 512）：pass 1 80,498、pass 2 64,048、pass 3 80,748，合計 225,294。

**完整 SoC 的 post-route（2026-12-14，`make prog`，`a5bdd04`）：timing 過了。**

- WNS = +0.151 ns、WHS = +0.011 ns，沒有 endpoint 不過。報表裡有 `u_ln_engine`，確認是 Opt 5 的 RTL。
- 最慢的是 reset：`cpu_psr` → CPU register file 的 async clear（recovery），0 層 logic，7.18 ns 裡 93% 是 routing。不是 reset 的最慢是 CPU 的 `m_EX_MEM` → instruction queue 的 CE，+0.190 ns，20 層 logic，和 Opt 4 最慢的 path 同一類（Opt 4 是 +0.062 ns）。
- 報表列出的最慢 20 條 setup path 都在 CPU（+0.190 ~ +0.228 ns），所以 NPU 的 setup slack 至少 +0.228 ns。

| 資源 | Opt 4 | Opt 5 | 多了 |
|---|---|---|---|
| NPU LUT | 2,991（LUTRAM 368） | 7,116（LUTRAM 656） | +4,125 |
| NPU FF | 1,544 | 4,770 | +3,226 |
| NPU BRAM | 32 RAMB36 + 16 RAMB18 | 48 RAMB36 + 16 RAMB18 | +16 RAMB36 |
| NPU DSP | 80 | 120 | +40 |
| 整個 SoC | 31,702 LUT（50%）、59 BRAM tile、84 DSP | 35,856 LUT（56.6%）、75 BRAM tile（55.6%）、124 DSP（51.7%） | +4,154 LUT、+16 BRAM tile、+40 DSP |

- `ln_engine` 自己是 4,134 LUT（LUTRAM 288）、3,221 FF、16 RAMB36、40 DSP。16 個 RAMB36 是 64 KB 的 X buffer；LUTRAM 是 γ、β 和每列的 MEAN、RS、S。
- 40 個 DSP 裡 38 個在 15 個 MBQM：ADD、SQD、SUB、ADD_E 各 3 個 MBQM，兩個輸入各 2 個 DSP、輸出 4 個；三個 MUL 各 1 個 MBQM、2 個 DSP。剩下 SQD 的平方 1 個、`ln_engine` 本身 1 個。
- FF：`ln_engine` 本身 1,343（control、參數 register、AXI read/write engine 和 delay line），`ln_tail` 1,053，ADD 363，SQD 269。
- FF 只用了 28%，DSP 和 BRAM 都在 56% 以下，之後要再放東西還有空間。

**上板回歸（2026-12-14，劉冠璘的板子）：** Opt 5 的 bitstream 加上 `integration-v2` `38e50ff` 的 firmware，firmware 還沒呼叫 LN 指令，只確認多了 `ln_engine` 之後原本的 FC、BMM 沒有被影響。選單 `t` 五筆都 PASS。

| | Opt 4 | Opt 5 bitstream | 差 |
|---|---|---|---|
| 五筆平均 | 420.75M | 420.54M | −0.21M（−0.05%） |
| 五筆合計 | 32.37 s | 32.35 s | −0.02 s |

- 每一筆都少 0.20–0.21M（−0.048% ~ −0.050%）。Firmware 的 source 和 Opt 4 那次一樣，原因尚待確認。
- Log 在 integration 資料夾的 `Platform/build/board_logs/`（不在 git 裡）。

**預估（上板前）：** 目前推測 17 組加上 CPU 的每列計算和 cbo，每筆 inference 從 251.5M 降到 10M 以下，總共約 175M。加上陳彥儒的 softmax 優化約 123M。

**上板（2026-12-14，`integration-v2` `715299a`）：** driver 是張睿承寫的（`npu_layernorm` 和 `fusion.cc` 的 LN_NPU group）。bitstream 是 Opt 4 P = 64 加 Opt 5（WNS +0.151 ns），firmware 也包含 `NPU_README.md` 第 15 節的自訂模型。選單 `t` 五筆都 PASS。host model 上每次 invoke 的 17 組都交給 NPU，沒有 fallback。

| | Opt 4（原本的模型） | Opt 5 + driver（自訂模型） | 差 |
|---|---|---|---|
| 五筆平均 | 420.75M | 167.5M | −253.3M（−60.2%） |
| 五筆合計 | 32.37 s | 12.88 s | −19.49 s |

- 每一筆：167.3M、167.2M、167.4M、167.7M、168.0M。
- 這個差也包含自訂模型省下的部分。自訂模型在 Opt 4 的 bitstream 上沒有單獨量過，所以分不出兩邊各省多少。
- profile（sample 0，176.9M）：LN 17 組合計 17.0M，其中 NPU 的三個 pass 3.5M，其他是 cbo、每列 MEAN 的 float 步驟和輸入重疊段的備份。剩下最大的是 FC 84.5M（48%）、MUL 58.3M（幾乎都在 8 組 ATTN 裡）、BMM 12.5M。
- 細節見 `Platform/sw/project/NPU_README.md` 的 14.9。

---

## 2c：分數是常數的 attention 只算一列（software，陳彥儒）

**改了什麼：** `fusion.cc` 的 `plan_const_attn()`。8 層 attention 裡有 6 層（layer 0、2、3、5、6、7）的 scale MUL 對 256 種 int8 輸入都輸出同一個值，所以分數只剩 mask，每個 head、每一列都一樣。這 6 層的 Q FC、K FC（連同它們的 RESHAPE、TRANSPOSE）和 QKᵀ 都不跑，MUL → ADD → ADD → SOFTMAX 只算第 0 列，其他列複製。P·V、FC(O) 照常在 NPU 上跑。判斷只用量化參數和模型常數，對任何輸入都成立。細節見 `Platform/sw/project/NPU_README.md` 第 16 節。

**為什麼：** Opt 5 的 profile（sample 0，176.9M）裡 MUL 58.3M 幾乎都在 8 組 ATTN，是 FC 之後最大的一塊。

**驗證：** host model golden 5/5；和原模型、原版 TFLM kernel 比 400 筆隨機輸入，logits 每個 bit 都一樣；逐 op dump 不一樣的 80 個都是沒有被執行中的 op 讀到的中間結果。每次 inference FC 50 → 38 次、BMM 128 → 80 次，板上 `npu_stats` 沒有 fallback、error。

**上板（2026-12-15，`integration-v2` `ad3119f`）：** bitstream 從同一份 RTL 重新 build（WNS +0.151 ns、WHS +0.011 ns）。選單 `t` 五筆都 PASS。

| | Opt 5（自訂模型） | Opt 5 + 2c | 差 |
|---|---|---|---|
| 五筆平均 | 167.5M | 121.35M | −46.15M（−27.6%） |
| 五筆合計 | 12.88 s | 9.33 s | −3.55 s |

- 每一筆：127.90M、119.45M、119.60M、119.80M、120.01M。sample 0 多的約 8M 是開機後第一次 inference 的一次性成本（FC 權重第一次 clean 7.0M、建融合計畫 1.3M）；同一次開機先跑 `t` 再 profile sample 0 是 119.82M。
- 總表的 FC + BMM、其他 op 是第一次 inference 的 profile（128.15M），和前面幾列一樣。暖機後（119.82M）：FC 66.4M（55%）、ADD 21.6M（18%，大部分是 LN_NPU）、MUL 20.5M（17%，layer 1、4 的 ATTN 各 8.33M）、BMM 10.3M（9%）。

---

## v3 Opt A：讀 B、算、寫 C 重疊

**改了什麼：** 只改 `gemm_engine.v`。v2 每個 token 依序做 LOAD_B → COMPUTE → WRITE_C；v3 在 bias、LOAD_A 之後讓讀、算、寫各自往前：

- B buffer、C buffer 各分兩個 bank，token t 用 bank t % 2。
- token t 的 B 要等 token t − 2 算完才讀；token t 要等自己的 B 讀完、token t − 2 寫回完才算；算完就寫回，一次一個 token。
- 一個 token 算完的同一個 cycle 決定下一個，可以接著算。
- 指令、參數、C 的結果都不變，driver 和 C model 不用改。新的前提是 B 和 C 的範圍不能重疊，現在的 driver 都符合。
- `READ_CNT` 的 LOAD_B、WRITE_C 改成「沒在算、在等 B」和「沒在算、在等寫回」，每個 cycle 還是剛好記一個 phase。
- 規格在 `Platform/sw/project/NPU_README.md` 第 17 節。

**為什麼：** Opt 4 上板 sample 0 的 FC：RUN 79.77M 裡 LOAD_B 18.51M、WRITE_C 3.45M，BMM 還有 1.24M、1.00M。AXI 的讀和寫是分開的 channel，讀寫的時候 dot array 是空的。

**驗證（2026-12-15）：**

- `NPU_tb`（P = 64）531 次 RUN 全部 PASS，包括 C model 的 case、新加的 24 個重疊 case、AXI 錯誤，另外每個 cycle 檢查讀、算、寫的順序和 bank 有沒有被提早覆蓋。
- `ln_tb` PASS；Verilator lint 沒有 warning（整個 NPU，和 `gemm_engine` 單獨在 P = 4、32、64）。
- BERT 大小的 tile（固定 latency 的 memory model）：RUN 少 13–50%，LOAD_A、COMPUTE 不變，LOAD_B 只剩第一個 token、WRITE_C 只剩最後一個 token。例如 FC 的 M = 128、K = 512、N = 125：RUN_Q8 168,597 → 146,899。完整的表在 `NPU_README.md` 17.6。

**預估：** 目前推測 FC、BMM 的 LOAD_B 和 WRITE_C 幾乎都會藏掉，每筆 inference 約少 20–24M（167.5M → 約 145M）。資源上 B buffer 深度加倍、C buffer 的 LUTRAM 從 4 × 256 × 8 變 4 × 512 × 8，尚待合成確認。

**完整 SoC 的 post-route（2026-12-15，`make prog`，`hw-v3` `3c39781`）：timing 過了。**

- WNS = +0.166 ns、WHS = +0.009 ns（Opt 5 是 +0.151、+0.011）。最慢的是 reset 的 recovery path：`cpu_psr` → `u_gemm_engine` 的 `w_entry_r` async clear，0 層 logic，14.7 ns 幾乎都是 routing。Opt 5 最慢的也是這種 path，終點在 CPU 的 register file。
- 不是 reset 的最慢 path 還是 CPU 的 `m_EX_MEM` → instruction queue 的 CE，+0.172 ns（Opt 5 是 +0.190 ns）。報表列出的 path 裡沒有 NPU 的同步 path，所以 NPU 的 setup slack 至少 +0.172 ns。

| 資源 | Opt 5 | Opt A | 多了 |
|---|---|---|---|
| NPU LUT | 7,116（LUTRAM 656） | 7,472（LUTRAM 848） | +356 |
| NPU FF | 4,770 | 4,808 | +38 |
| NPU BRAM | 48 RAMB36 + 16 RAMB18 | 48 RAMB36 + 16 RAMB18 | 0 |
| NPU DSP | 120 | 120 | 0 |
| 整個 SoC | 35,856 LUT（56.6%）、75 BRAM tile、124 DSP | 36,197 LUT（57.1%）、75 BRAM tile、124 DSP | +341 LUT |

- `gemm_engine` 自己的 LUTRAM 從 368 變 560，是 C buffer 變兩個 bank。B buffer 深度加倍後還是 16 個 RAMB18。`axi_write_engine` 的 LUT 從 157 變 223。

**上板（2026-12-15，劉冠璘的板子）：** bitstream 是上面這一版，firmware 是 `integration-v2` `d57632e`，和 Opt 5 一樣。選單 `t` 五筆都 PASS。

| | Opt 5 | Opt A | 差 |
|---|---|---|---|
| sample 0 | 167.3M | 155.13M | −12.2M |
| sample 1–4 平均 | 167.6M | 146.10M | −21.5M（−12.8%） |
| 五筆平均 | 167.5M | 147.90M | −19.6M（−11.7%） |
| 五筆合計 | 12.88 s | 11.38 s | −1.50 s |

- 每一筆：155.13M、145.75M、145.93M、146.20M、146.51M。
- sample 1–4 少 21.5M，在事先估的 20–24M 裡面。
- 這次 sample 0 比其他筆多約 9.0M。目前推測是第一次 inference 要 clean FC 的 filter（約 786k 條 cache line，`NPU_README.md` 7.5）。Opt 5 那次 sample 0 沒有多，目前推測是 `t` 之前先跑過 profile，filter 已經 clean 過，尚待確認。所以這裡用 sample 1–4 比。

---

## v3 Opt B：P = 128

**改了什麼：** `NPU.v` 的 `NPU_P` 從 64 改成 128，一個 cycle 算 128 個 MAC。`gemm_engine`、`dot_array`、`tile_buffer` 的位寬本來就是用 P 算的，只改了註解裡寫的範圍（4–64 改成 4–128）。`run_v2_sim.sh` 的 `dot_array_tb` 多跑 P = 128。指令、driver、C model 都不用改。規格在 `Platform/sw/project/NPU_README.md` 第 18 節。分支是 `hw-v3-optb`，從 `hw-v3`（Opt A）開出來，和之後要合進 `hw-v3` 的 2c 分開。

**為什麼：** Opt A 之後 FC 的 RUN 幾乎都是 COMPUTE。M = 128、K = 512 的 tile 一共 146,109 cycles，COMPUTE 佔 129,125、LOAD_A 佔 16,707，LOAD_B 和 WRITE_C 加起來不到 300。Opt 4 寫的「P = 128 RTL 不支援」是根據當時的註解，實際的位寬在 P = 128 也夠：E 最多 16、B 一個 bank 16 entries、A buffer 768 entries。

**驗證（2026-12-15）：**

- `run_v2_sim.sh` 全部 PASS：`dot_array_tb` 在 P = 32、64、128、4 都過（P = 128 的 latency 7 cycles，和 P = 64 一樣），`NPU_tb`（P = 128）531 次 RUN 全部 PASS，`ln_tb` PASS，Verilator lint 沒有 warning（整個 NPU，和 `gemm_engine` 單獨在 P = 4、32、64、128）。
- `NPU_EMU_P=128 bash project_tests/run_host_test.sh`：model test 1,137 / 1,137、host test 783 / 783、fast ops 5,280 / 5,280、q8 example 371 / 371，15 個 mutant 全部抓到。
- C model 的理想 COMPUTE（RUN_Q8，只算 RUN）：FC 49.16M → 24.58M，BMM 2.02M → 1.51M。
- BERT 大小的 tile（固定 latency 的 memory model）：K = 512、2048 的 FC tile RUN 少約 43%（例如 RUN_Q8 M = 128、K = 512：146,899 → 82,899），K = 125 的 BMM 少約 40%，K = 64 的 BMM 不變。RUN 的 M = 32、K = 2048 讀 B 開始比算長一點，LOAD_B 從 526 變 1,022。完整的表在 `NPU_README.md` 18.3。

**預估：** 目前推測每筆 inference 再少約 22–25M（有 2c 時約 22M，沒有約 25M）。資源上 `dot_array` 的 DSP 從 74 變約 140，整個 SoC 從 124 變約 190（一共 240），A buffer 還是 32 個 RAMB36。128 個 lane 的 DSP 分得比較開，從 buffer 到 DSP 的 routing 變長，是主要的 timing 風險。尚待合成確認。

**完整 SoC 的 post-route（2026-12-15，`make prog`，`hw-v3-optb` `8052a6e`）：65 MHz 的 timing 沒過。**

- WNS = −0.255 ns、TNS = −29.4 ns，65 MHz 的 clock（CPU 和 NPU）有 290 個 endpoint 沒過；WHS = +0.011 ns。
- 報表列出的 10 條最慢的 path 都是 CPU 自己的：`m_EX_MEM` 的 `r_mem_addr` → D-cache tag（LUTRAM）比對 → `dcache_hit` → stall → instruction buffer `m_pc_queue` 的 CE，20 層 logic，routing 佔 74%。
- 這條 path 在 Opt 5、Opt A 也是不是 reset 的最慢 path：14.86 ns、14.97 ns（slack +0.190、+0.172），這次 15.30 ns。logic 一樣，多的是 routing。目前推測是 NPU 多了 75 個 DSP 和 16 個 RAMB18，CPU 的 placement 被擠開。
- 報表只列 10 條，另外 280 個 endpoint 是哪些 path 尚待確認。

| 資源 | Opt A | Opt B | 多了 |
|---|---|---|---|
| NPU LUT | 7,472（LUTRAM 848） | 8,724（LUTRAM 848） | +1,252 |
| NPU FF | 4,808 | 4,913 | +105 |
| NPU BRAM | 48 RAMB36 + 16 RAMB18 | 48 RAMB36 + 32 RAMB18 | +16 RAMB18 |
| NPU DSP | 120 | 195 | +75 |
| 整個 SoC | 36,197 LUT（57.1%）、75 BRAM tile、124 DSP | 37,448 LUT（59.1%）、83 BRAM tile、199 DSP（82.9%） | +1,251 LUT、+8 BRAM tile、+75 DSP |

- `dot_array` 的 DSP 從 74 變 149，LUT 從 416 變 740。
- A buffer、B buffer 的 LUT 都約加倍（526 → 1,053、528 → 1,057），目前推測是 32 塊 RAM 前後的選擇 logic。B buffer 用 32 個 RAMB18，每塊只用到 32 entries。

**上板（2026-12-15，劉冠璘的板子）：** bitstream 是上面這一版，65 MHz 的 timing 沒過，所以只是用來量 cycle，不能拿來交。firmware 是 `integration-v2` `d57632e`，和 Opt 5、Opt A 一樣。選單 `t` 五筆都 PASS。

| | Opt A | Opt B | 差 |
|---|---|---|---|
| sample 0 | 155.13M | 134.33M | −20.8M |
| sample 1–4 平均 | 146.10M | 125.30M | −20.8M（−14.2%） |
| 五筆平均 | 147.90M | 127.11M | −20.8M（−14.1%） |
| 五筆合計（65 MHz） | 11.38 s | 9.78 s | −1.60 s |

- 每一筆：134.33M、124.95M、125.13M、125.41M、125.71M。每筆都少 20.79–20.80M，和輸入無關。
- 比事先估的 22–25M 少一點。C model 的理想 COMPUTE 少 25.1M（FC 24.58M、BMM 0.51M），差的約 4M 目前推測是 K = 2048 的 FC 讀 B 開始藏不掉（`NPU_README.md` 18.3），加上板子 DDR 的 latency 比 tb 長，尚待 profile 確認。
- sample 0 比其他筆多約 9.0M，和 Opt A 一樣，目前推測是第一次 inference 的 filter clean。

**Clock 改成 60 MHz（`901a231`）：** 要交的版本不能是 65 MHz 這一版。不改 RTL 的話，能動的只有 `PLATFORM_CLOCK_HZ`（`Platform/sw/app/platform_config.h`，每次 5 MHz），`build_SoC.tcl` 用它設定 CPU 和 NPU 的 clock，firmware 印 ms 也用它。

**完整 SoC 的 post-route（2026-12-15，60 MHz）：timing 過了。**

- WNS = +0.103 ns、WHS = +0.012 ns。最慢的是 reset 的 recovery path：`cpu_psr` → CPU register file 的 async clear，0 層 logic。
- 不是 reset 的最慢 path 還是 CPU 的 `m_EX_MEM` → `m_pc_queue` 的 CE，+0.115 ns，delay 從 15.30 ns 變 16.12 ns。之前估這條 path 會有約 +1.0 ns，結果沒有：period 變長以後 Vivado 把它擺得比較鬆，timing 過了就不再往下收。
- 資源和 65 MHz 那一版一樣。
- Vivado 會把 `MMIO.bd` 和 9 個 IP 的 `.xci` 裡的頻率改成 60 MHz（UART Lite 也是）。build 時會從 `platform_config.h` 重新產生，不用 commit。

**上板（2026-12-15，劉冠璘的板子，60 MHz）：** firmware 是 `integration-v2` `d57632e`，裡面的 `PLATFORM_CLOCK_HZ` 還是 65 MHz，所以 log 印的 ms 不對，下面的時間是用 cycles 除以 60 MHz 算的。選單 `t` 五筆都 PASS。

| | Opt A（65 MHz） | Opt B（65 MHz，timing 沒過） | Opt B（60 MHz） |
|---|---|---|---|
| sample 0 | 155.13M | 134.33M | 133.71M |
| sample 1–4 平均 | 146.10M | 125.30M | 124.69M |
| 五筆平均 | 147.90M | 127.11M | 126.49M |
| sample 1–4 平均的時間 | 2.248 s | 1.928 s | 2.078 s |
| 五筆合計 | 11.38 s | 9.78 s | 10.54 s |

- 每一筆（60 MHz）：133.71M、124.35M、124.53M、124.79M、125.09M。
- 和 Opt A 比：sample 1–4 平均少 21.4M（−14.7%），時間少 7.5%。
- 60 MHz 比 65 MHz 每筆再少約 0.61M cycles。目前推測是 DDR 的 clock 沒變，CPU 慢一點以後等 DDR 的 cycle 變少，尚待確認。

---

## v3：Opt A + Opt B + 2c 合併

**合併了什麼：** `hw-v3` 的 `0e053c3` 把 team/main（`v2` tag，`744036a`，含陳彥儒的 2c）合進 v3 Opt A，`fec7329` 再合進 v3 Opt B（`hw-v3-optb`）。SW 和 main 一樣，只有 `PLATFORM_CLOCK_HZ` 改成 60 MHz；RTL 和 `hw-v3-optb` 一樣。`NPU_README.md` 的 2c 留在第 16 節，Opt A、Opt B 改成第 17、18 節。張睿承的 `sw-v3` 還沒合進來。

**驗證（host，2026-12-16）：**

- golden 5/5。每次 inference：2c 標記 6 層，FC 38 次、BMM 80 次、`RUN_Q8` 469 次，沒有 fallback、error。
- 和合併前（沒有 2c，`d57632e`）的 host model 比 400 筆隨機輸入（`compare_random.sh`，seed 1、7）：logits 每個 bit 都一樣。
- C model 暫時加上「B 和 C 的範圍不能重疊」的檢查（Opt A 的前提，`NPU_README.md` 17.3），golden 和 400 筆隨機輸入都沒有觸發。這個檢查只用來驗證，沒有 commit。
- `NPU_EMU_P=128 bash project_tests/run_host_test.sh`：model test 1,137、host test 783、fast ops 5,280、q8 example 371 全部通過，15 個 mutant 全部抓到。rv32 `make sw_build` 沒有 warning。

**上板（2026-12-16，劉冠璘的板子）：** bitstream 是 v3 Opt B 60 MHz 那一版（WNS +0.103 ns），firmware 是 `fec7329`。選單 `t` 五筆都 PASS。

| | Opt 5 + 2c（65 MHz） | 合併（60 MHz） | 差 |
|---|---|---|---|
| sample 0 | 127.90M | 91.77M | −36.1M |
| sample 1–4 平均 | 119.72M | 83.60M | −36.1M（−30.2%） |
| sample 1–4 平均的時間 | 1.842 s | 1.393 s | −24.3% |
| 五筆合計 | 9.33 s | 7.10 s | −2.23 s |

- 每一筆：91.77M、83.33M、83.49M、83.67M、83.91M。sample 0 多約 8M，和 2c 那次一樣是第一次 inference 的一次性成本（第 16 節）。
- Opt 5 + 2c 的 sample 1–4 平均是用陳彥儒量的每一筆算的（119.45M、119.60M、119.80M、120.01M）。
- 和 v2 的 Opt 5（sample 1–4 平均 167.6M，65 MHz 2.58 s）比，時間少 46%。

**profile（sample 0，先跑 `t` 再 profile，83.55M）：**

| op | cycles | 佔比 | 說明 |
|---|---|---|---|
| FULLY_CONNECTED | 31.68M | 38% | NPU 在跑 28.24M：COMPUTE 19.87M、LOAD_A 6.68M、LOAD_B 1.64M。其餘是 cbo（clean 10.8 萬條、inval 21.6 萬條 line）和下指令 |
| ADD（17 組 LN_NPU） | 21.83M | 26% | `npu_stats.ln` 19.71M，NPU 三個 pass 只佔 3.51M，其他是 CPU：每列 MEAN 的 float 步驟、cbo、重疊段的備份（14.9） |
| MUL（8 組 ATTN） | 20.35M | 24% | layer 1、4 各 8.31M，是沒有被 2c 跳過的兩層 |
| BATCH_MATMUL | 8.60M | 10% | NPU 在跑 1.15M，`npu_stats.bmm` 3.57M，其餘是 cbo 和複製 |
| 其他 | 0.98M | 1% | TANH 0.42M、GATHER 0.26M 等 |

- 陳彥儒在 Opt 5 + 2c 量的 FC 是 66.4M（55%）。Opt A、Opt B 之後 FC 降到 31.7M（38%），現在 LN 的 CPU 部分（約 16M）和 ATTN（20.4M）加起來比 FC 多。
- FC 裡 NPU 沒在算的部分主要剩 LOAD_A 6.7M：每個 tile 先把 A 讀進來，這段時間 dot array 是空的。
- Log 在 integration 資料夾的 `Platform/build/board_logs/20261216-230148_v3-merged-60MHz.log`，profile 在 `Platform/build/profiles/`（不在 git 裡）。

---

## v3 + `sw-v3`：LN 整數 MEAN、減少 cbo（`integration-v3`）

**合併了什麼：** `integration-v3` 從 `hw-v3`（`74e71e3`）開出來，`7f1509c` 合進張睿承的 `sw-v3`（`5ab7dbe`、`bea4263`），沒有衝突：`fusion.h` 的統計欄位兩邊都保留（2c 的 `const_attn`、`sw-v3` 的 `ln_lost`）。`sw-v3` 改的內容在 `NPU_README.md` 14.10、14.11，hardware 沒有變。

**驗證（host，2026-12-16）：**

- golden 5/5，logits 和 `hw-v3` 每個 bit 都一樣。每次 inference：2c 標記 6 層，FC 38 次、BMM 80 次、LN 17 次，沒有 fallback、error，`MeanQuant` 的 float fallback 是 0。
- 和 `hw-v3` 的 host model 比 400 筆隨機輸入（`compare_random.sh`，seed 1、7）：logits 每個 bit 都一樣。
- C model 暫時加上 B、C 重疊的檢查（`NPU_README.md` 17.3），golden 和 400 筆隨機輸入都沒有觸發，檢查沒有 commit。
- `NPU_EMU_P=128 bash project_tests/run_host_test.sh`：model test 1,137、host test 783、fast ops 5,620、q8 example 371 全部通過，15 個 mutant 全部抓到。rv32 `make sw_build` 沒有 warning。

**上板（2026-12-17，劉冠璘的板子）：** bitstream 是 v3 Opt B 60 MHz 那一版，firmware 是 `7f1509c`。選單 `t` 五筆都 PASS。

| | `hw-v3`（Opt A + Opt B + 2c） | `integration-v3`（+ `sw-v3`） | 差 |
|---|---|---|---|
| sample 0 | 91.77M | 67.97M | −23.8M |
| sample 1–4 平均 | 83.60M | 66.83M | −16.8M（−20.1%） |
| sample 1–4 平均的時間（60 MHz） | 1.393 s | 1.114 s | −0.279 s |
| 五筆合計 | 7.10 s | 5.59 s | −1.51 s |

- 每一筆：67.97M、66.65M、66.75M、66.88M、67.04M。
- sample 0 只比其他筆多約 1.1M：第一次 inference 不再 clean `.rodata`（14.11），原本多出的約 8M 沒有了。
- 和 Opt 5 + 2c（119.72M，65 MHz 1.842 s）比，時間少 39.5%；和 v2 的 Opt 5（167.6M，65 MHz 2.58 s）比，時間少 56.8%。

**profile（sample 0，先跑 `t` 再 profile，66.79M）：**

| op | `hw-v3` | `integration-v3` | 佔比 | 說明 |
|---|---|---|---|---|
| FULLY_CONNECTED | 31.68M | 30.56M | 46% | NPU 在跑 28.24M，和 `hw-v3` 一樣。inval 從 21.6 萬條 line 降到 10.8 萬條（只 inval 頭尾） |
| MUL（8 組 ATTN） | 20.35M | 20.34M | 30% | `sw-v3` 沒有改這部分；layer 1、4 各約 8.3M |
| ADD（17 組 LN_NPU） | 21.83M | 7.38M | 11% | `npu_stats.ln` 19.71M → 6.90M：setup 0.65M、rows 2.45M、out 0.28M，NPU 三個 pass 3.51M |
| BATCH_MATMUL | 8.60M | 7.39M | 11% | `npu_stats.bmm` 3.57M → 2.36M（inval 23.8 萬 → 11.9 萬條），NPU 在跑 1.14M |
| 其他 | 0.98M | 1.02M | 2% | TANH 0.43M、GATHER 0.26M 等 |

- 現在最大的是 FC 30.6M，其中 COMPUTE 19.87M、LOAD_A 6.68M、LOAD_B 1.63M；第二是 layer 1、4 的 ATTN 共約 16.6M，全部在 CPU 上算。
- Log 在 integration 資料夾的 `Platform/build/board_logs/20261217-000232_integration-v3.log`，profile 在 `Platform/build/profiles/`（不在 git 裡）。

---

## v3 Opt C：一個 DSP 同時算兩列

**改了什麼：** `dot_array.v`、`gemm_engine.v`、`tile_buffer.v`。FC 的權重 zero point 是 0，兩列權重放進同一個 DSP 的 A port（a1·2^16 + a0），共用同一個 b，一個 DSP 一次算兩個乘積，再用兩棵 adder tree 分開加。a_off = 0、b_off ≠ −128、K > P 時才這樣算，由 hardware 在 RUN 開始時判斷，指令、driver、C model 都不用改。第 m + 1 列從 A buffer 的第二個 port 讀，BRAM 不變。`dot_array` 的 latency 多 1 cycle。規格在 `Platform/sw/project/NPU_README.md` 第 19 節。

**為什麼：** `integration-v3` 上板 sample 0 的 FC：NPU RUN 28.24M 裡 COMPUTE 19.87M。P = 128 時整個 SoC 已經用了 199 個 DSP（一共 240），P 沒辦法再加倍；每個 lane 只用到 DSP 乘法器 25 × 18 裡的 9 × 9 bits。

**驗證（2026-12-17）：**

- `run_v2_sim.sh` 全部 PASS：`dot_array_tb` 在 P = 32、64、128、4 都過（加了 pack 的 case），`NPU_tb`（P = 128）543 次 RUN 其中 18 次 pack，`ln_tb` PASS，Verilator lint 沒有 warning。
- BERT 大小的 tile（RUN_Q8，N = 125）：M = 128、K = 512 從 82,899 變 51,149（−38.3%）；M = 32、K = 2048 只從 83,168 變 82,666，因為算變快以後在等 B（LOAD_B 31,774）。BMM 不 pack，每個 RUN 多 125 cycles。完整的表在 `NPU_README.md` 19.5。

**預估：** 目前推測每筆 inference 少約 5.5M（66.8M → 約 61M）。K = 2048 的 FC 會在等 B，主要是 K = 512 的 FC 省得到。

**完整 SoC 的 post-route（2026-12-17，`make prog`，`hw-v3` `e2ff4ce`，60 MHz）：timing 過了。**

- WNS = +0.537 ns、WHS = +0.009 ns。最慢的是 CPU 的 D-cache hit → instruction buffer 的 CE，報表列出的 path 裡沒有 NPU 的。

| 資源 | Opt B | Opt C | 差 |
|---|---|---|---|
| `dot_array` | 738 LUT、84 FF、149 DSP | 5,088 LUT、1,880 FF、128 DSP | +4,350 LUT、−21 DSP |
| NPU | 8,723 LUT、4,913 FF、48 RAMB36 + 32 RAMB18、195 DSP | 13,097 LUT、6,685 FF、48 RAMB36 + 32 RAMB18、174 DSP | +4,374 LUT、−21 DSP |
| 整個 SoC | 37,415 LUT（59.0%）、83 BRAM tile、199 DSP | 41,778 LUT（65.9%）、83 BRAM tile、178 DSP | +4,363 LUT、−21 DSP |

- 目前推測 Opt B 的 adder tree 有一部分是用 DSP 裡的加法器做的；Opt C 的乘積要先拆成 lo、hi 兩個 field 才能相加，兩棵 tree 都放在 LUT 裡。

**上板（2026-12-17，劉冠璘的板子）：** bitstream 是上面這一版，firmware 是 `integration-v3` 原本那一份（Opt C 不用改 software）。選單 `t` 五筆都 PASS，logits 和之前一樣。

| | `integration-v3`（Opt B 的 bitstream） | Opt C | 差 |
|---|---|---|---|
| sample 0 | 67.97M | 62.43M | −5.54M |
| sample 1–4 平均 | 66.83M | 61.28M | −5.55M（−8.3%） |
| sample 1–4 平均的時間 | 1.114 s | 1.021 s | −0.093 s |
| 五筆合計 | 5.59 s | 5.13 s | −0.46 s |

- 每一筆：62.43M、61.10M、61.20M、61.33M、61.49M。和預估的約 5.5M 一樣。
- FC（sample 0 profile）：FULLY_CONNECTED 30.56M → 25.02M，其他 op 不變。NPU RUN 28.24M → 22.70M：COMPUTE 19.87M → 10.35M，但 FFN down 的 tile 在等 B，LOAD_B 1.63M → 5.62M。

---

## v3 Opt D：A buffer 用到 128 KB

**改了什麼：** 一次 RUN 的 A 上限從 M × K4 ≤ 65536 改成 M × ceil(K/128) ≤ 1024。P = 128 時 A buffer 本來就是 32 個 RAMB36（每個 1K × 32 bits，一共 128 KB），舊的上限只用到 768 個 entries。

- hardware：`NPU.v` 的參數檢查、`gemm_engine.v` 的 `A_DEPTH` 和 LOAD_A 的長度、`axi_read_engine.v` 的長度改成 18 bits。
- software：`npu_cmd.h` 加 `NPU_A_MAX_ROWS(K)`，`npu_api.cc` 的 Mc 用它算，`g_Apad` 變 128 KB；C model 的參數檢查跟著改。
- K = 512 的 FC 每個 tile 從 128 列變 256 列，FFN down 從 32 列變 64 列。每筆 inference 的 RUN 從 517 次變 323 次（原模型，沒有 2c）。
- 舊的 firmware 可以在 Opt D 的 bitstream 上跑；新的 firmware 不能在 Opt C 以前的 bitstream 上跑，64 列的 FFN down tile 會回 `PARAM_ERR`。
- 規格在 `Platform/sw/project/NPU_README.md` 第 20 節。

**為什麼：** Opt C 之後 FFN down（512 × 2048）的 tile 在等 B：32 列 pack 之後每個 token 只算 273 cycles，讀一個 token 的 B 要 512 個 beat，FC 的 LOAD_B 從 1.63M 變 5.62M。tile 變 64 列，B 讀的次數少一半，每個 token 算 529 cycles，讀 B 藏得住。

**驗證（2026-12-17）：**

- `run_v2_sim.sh` 全部 PASS：`axi_read_engine_tb` 加了 65536–131072 bytes 的讀，`NPU_tb`（P = 128）561 次 RUN 其中 33 次 pack，新上限兩邊的形狀都測了，`ln_tb` PASS，Verilator lint 沒有 warning。
- `NPU_EMU_P=128 bash project_tests/run_host_test.sh`：model test 1,141、host test 783、fast ops 5,280、q8 example 371 全部通過，15 個 mutant 全部抓到。
- 合進 `integration-v3` 以後：golden 5/5，和 Opt D 之前的 `integration-v3` 比 400 筆隨機輸入（`compare_random.sh`，seed 1、7），logits 每個 bit 都一樣。rv32 `make sw_build` 沒有 warning。
- BERT 大小的 tile（RUN_Q8，N = 125）：FFN down 兩個 32 列的 tile 一共 165,332 cycles，一個 64 列的 tile 100,162（−39.4%），LOAD_B 只剩 526；K = 512 兩個 128 列 102,298，一個 256 列 100,013（−2.2%）。

**預估：** 目前推測每筆 inference 再少約 4.5M（61.3M → 約 56.8M），主要是 FFN down 的 LOAD_B。BRAM 不變。

**完整 SoC 的 post-route（2026-12-17，`make prog`，`hw-v3` `75fdbcc`，60 MHz）：timing 過了。**

- WNS = +0.246 ns、WHS = +0.009 ns。最慢的是 reset 的 recovery path：`cpu_psr` → CPU register file 的 async clear，0 層 logic，94% 是 routing。不是 reset 的最慢 path 是 CPU 的 `m_EX_MEM` → instruction queue 的 CE，+0.575 ns。報表列出的 path 裡沒有 NPU 的。
- BRAM 83 個 tile 不變，A buffer 還是 32 個 RAMB36。LUT 41,778 → 41,831，FF 37,471 → 37,469，DSP 178 → 177。

**上板（2026-12-17，劉冠璘的板子）：** bitstream 是上面這一版，firmware 是 `integration-v3` `709b237`（含 Opt D 的 driver）。選單 `t` 五筆都 PASS。

| | Opt C | Opt D | 差 |
|---|---|---|---|
| sample 0 | 62.43M | 57.73M | −4.70M |
| sample 1–4 平均 | 61.28M | 56.60M | −4.68M（−7.6%） |
| sample 1–4 平均的時間 | 1.021 s | 0.943 s | −0.078 s |
| 五筆合計 | 5.13 s | 4.74 s | −0.39 s |

- 每一筆：57.73M、56.40M、56.51M、56.65M、56.83M。比預估的 4.5M 多一點。
- 和 Opt C 之前的 `integration-v3`（66.83M，1.114 s）比，Opt C + Opt D 一共少 10.23M（−15.3%）。

**profile（sample 0，先跑 `t` 再 profile，56.53M）：**

| op | Opt C | Opt D | 佔比 | 說明 |
|---|---|---|---|---|
| FULLY_CONNECTED | 25.02M | 20.39M | 36% | NPU RUN 22.70M → 18.07M：RUN 389 → 243 次，LOAD_B 5.62M → 1.28M，COMPUTE 10.35M → 10.08M，LOAD_A 6.67M 不變 |
| MUL（8 組 ATTN） | 20.33M | 20.32M | 36% | 全部在 CPU 上算 |
| BATCH_MATMUL | 7.40M | 7.39M | 13% | NPU 在跑 1.14M |
| ADD（17 組 LN_NPU） | 7.38M | 7.33M | 13% | `npu_stats.ln` 6.84M，NPU 三個 pass 3.51M |
| 其他 | 1.02M | 1.00M | 2% | TANH 0.43M、GATHER 0.26M 等 |

- 現在 FC 和 ATTN 差不多大。FC 裡 NPU 沒在算的主要剩 LOAD_A 6.67M：每個 tile 先把 A 讀進來，這段時間 dot array 是空的。
- Log 在 integration 資料夾的 `Platform/build/board_logs/`（Opt C `20261217-043150_hw-v3-optc.log`、Opt D `20261217-120736_optD.log`），profile 在 `Platform/build/profiles/`，都不在 git 裡。

---

## v3 Opt E：attention 的 softmax 搬進 NPU

**改了什麼：** 第 13 節的 ATTN group（MUL、mask 的 ADD、ADD、SOFTMAX）整個在 NPU 做。`run_attn` 本來就把前三個 op 疊成一張 256 entry 的 LUT，NPU 讀 QKᵀ 的分數，查 LUT、算 softmax，結果直接寫到 `g_staged`（下一個 BATCH_MATMUL 讀的 K4 排列）。

- hardware：新的 `softmax_engine.v`，`NPU.v` 接 funct7 bit 2 的指令（`SM_SET`、`SM_LOAD`、`SM_RUN`），AXI master 在 gemm、LN、softmax 三個之間切換。一個 cycle 處理 4 個元素；GetReciprocal 用一個 32 × 32 乘法器依序算。
- software：`npu_cmd.h`、C model（`npu_emu.cc`）加 softmax 指令。`integration-v3` 的 `npu_api.cc` 加 `npu_softmax_rows`，`fast_ops.cc` 匯出 EXP0 table，`fusion.cc` 的 `run_attn` 在每個 column 的 LUT 都一樣時呼叫 NPU，2c 的 const_row 用 repeat mode（只算一列，寫到每一列）。
- NPU 回錯或形狀不合就走原本的 CPU 迴圈，結果一樣。
- 規格在 `Platform/sw/project/NPU_README.md` 第 21 節。

**為什麼：** Opt D 的 profile 裡 ATTN（MUL）20.32M，佔 36%，全部在 CPU：2 層完整算的各 8.31M（一個元素約 66 cycles），5 層 const_row 各約 0.70M，最後一層 0.13M。

**驗證（2026-12-17）：**

- `gen_sm_vectors`：132 個 case，C model 和 TFLM 的 `reference_ops::Softmax` 每個 byte 都一樣（C = 1–128、5 種 LUT、scale 0.001–100、1024 × 128）。
- `sm_tb`（NPU top）：132 個 case 都 PASS，其中 9 個參數不合法、17 個 repeat、17 次 AXI 錯誤注入、35 次中間插 gemm 的 RUN。輸出每個 byte 和 C model 一樣，輸出範圍以外和列與列之間的 bytes 沒被動到。
- `run_v2_sim.sh` 全部 PASS：`NPU_tb` 561 次 RUN（33 次 pack）、`ln_tb`、Verilator lint 沒有 warning。
- `NPU_EMU_P=128 bash project_tests/run_host_test.sh`（`hw-v3`）：model test 1,141、host test 783、fast ops 5,280、q8 example 371 全部通過，15 個 mutant 全部抓到。
- host model（`integration-v3` 加上 Opt E）：golden 5/5，logits 和 Opt E 之前每個 bit 都一樣；400 筆隨機輸入（seed 1、7）每個 bit 都一樣。每筆 inference 8 次 `npu_softmax_rows`，0 次 fallback，6 種 mask（含 padding）都一樣。

**Simulation 的 cycle 數（沒有 AXI stall）：** 1000 × 125 一次 `SM_RUN` 142,085 cycles（一列 142），repeat 40,187 cycles。

**預估：** ATTN 從 20.3M 降到 2M 以下（2 × 約 0.2M + 5 × 約 0.05M，加上 cbo 和 `SM_SET`），每筆 inference 約 37M，60 MHz 約 0.62 s。實際是 38.21M，多出來的主要是 CPU 建 LUT（見下面的 profile）。

**完整 SoC 的 post-route（2026-12-17，`make prog`，`hw-v3` `05d03dd`，60 MHz）：timing 過了。**

- WNS = +0.245 ns、WHS = +0.010 ns。最慢的是 reset 的 recovery path：`cpu_psr` → CPU BTB `valid_array` 的 async clear，0 層 logic，97% 是 routing。不是 reset 的最慢 path 是 CPU 的 register file → EX 的 jalr target，+1.059 ns（Opt D 是 `m_EX_MEM` → instruction queue 的 CE，+0.575 ns）。報表列出的 path 裡沒有 NPU 的。
- `softmax_engine` 3,088 LUT（780 個 LUTRAM）、1,561 FF、21 DSP、0 BRAM。整個 SoC LUT 41,831 → 44,881（70.8%），FF 37,469 → 39,067，DSP 177 → 198（82.5%），BRAM 83 個 tile 不變。

**上板（2026-12-17，劉冠璘的板子）：** bitstream 是上面這一版，firmware 是 `integration-v3` `23c4c36`（含 Opt E 的 driver）。選單 `t` 五筆都 PASS，logits 和 Opt D 一樣。

| | Opt D | Opt E | 差 |
|---|---|---|---|
| sample 0 | 57.73M | 39.38M | −18.35M |
| sample 1–4 平均 | 56.60M | 38.21M | −18.39M（−32.5%） |
| 每筆時間（60 MHz） | 0.943 s | 0.637 s | −0.306 s |
| 五筆一共 | 4,735 ms | 3,203 ms | |

**profile（sample 0，先跑 `t` 再 profile，38.17M）：**

| op | Opt D | Opt E | 佔比 | 說明 |
|---|---|---|---|---|
| FULLY_CONNECTED | 20.39M | 20.39M | 53% | NPU RUN 18.07M：COMPUTE 10.08M、LOAD_A 6.67M、LOAD_B 1.29M |
| ADD（17 組 LN_NPU） | 7.33M | 7.35M | 19% | `npu_stats.ln` 6.89M：NPU 三個 pass 3.51M，CPU 每列的步驟 2.45M |
| BATCH_MATMUL | 7.39M | 7.28M | 19% | `npu_stats.bmm` 2.38M，其中 NPU 在跑 1.15M |
| MUL（8 組 ATTN） | 20.32M | 2.04M | 5% | `npu_stats.sm` 1.05M（NPU 在跑 0.65M）；完整算的兩層 8.31M → 0.34M，const_row 五層 0.70M → 0.23M，最後一層 0.126M → 0.125M |
| 其他 | 1.00M | 1.11M | 3% | TANH 0.43M、GATHER 0.26M 等 |

- MUL 剩下的約 1M 目前推測是 CPU 建 LUT：每層約 0.12M，最後一層只有 8 列，0.125M 幾乎全是這部分。
- 現在 FC 佔一半以上。FC 裡 NPU 沒在算的主要是 LOAD_A 6.67M。
- Log 在 integration 資料夾的 `Platform/build/board_logs/20261217-181325_optE.log`，profile 在 `Platform/build/profiles/`，都不在 git 裡。

## v3 Opt F + Opt G：Vᵀ、A prefetch

細節在 `Platform/sw/project/NPU_README.md` 第 22、23 節。

- Opt F：`SET_BIAS` rs2 = 1 時 bias 照 vector 索引（bias[n]，N ≤ 512），V FC 可以反過來跑，直接寫出下一個 BMM 要的 Vᵀ；每個 BMM 只做一次 `out_prepare`。FC 和 BMM 的 RUN 從 323 次變成 267 次。
- Opt G：funct7 = 8 的 `SET_PF` 在 RUN 的同時把下一個 A tile 讀進另一個 128 KB 的 A bank（多 32 個 RAMB36），和讀 B 共用 `axi_read_engine`，B 優先。
- 合成（60 MHz，`hw-v3` `e8efc18`）：WNS +0.228 ns、WHS +0.011 ns，LUT 46,411（73.2%）、BRAM 115（85.2%）、DSP 199。

**上板（2026-12-18）：** firmware 是 `integration-v3` `e79f7aa`，五筆都 PASS。

| | Opt E | Opt F + G | 差 |
|---|---|---|---|
| sample 1–4 平均 | 38.21M | 29.86M | −8.34M（−21.8%） |
| 每筆時間（60 MHz） | 0.637 s | 0.498 s | −0.139 s |
| 五筆一共 | 3,203 ms | 2,524 ms | |

profile（sample 0，29.83M）：BATCH_MATMUL 7.28M → 1.65M，FULLY_CONNECTED 20.39M → 18.01M（NPU `load_a` 6.67M → 4.83M），MUL 2.04M → 1.75M，ADD（LN）7.36M 不變。

## v3 Opt H + Opt I：cbo range 指令、LayerNorm 的 MEAN 和 VAR 在 NPU 量化

細節在 `Platform/sw/project/NPU_README.md` 第 24、25 節。

- Opt H：CPU 多一條 custom-1 指令（funct3 0 clean、1 或 3 flush、2 inval，rs1 = 開頭、rs2 = 結尾），D-cache 最多掃 512 個 set，一個 cycle 一個 set，取代每個 line 一條 `cbo`（約 10 cycles）。driver 的 `cache_clean`、`cache_inval`、`out_prepare` 改用這條指令。
- Opt I：pass 1、pass 2 最後 NPU 用 `mean_quant` 的 Q32 判斷把每一列的 S 量化成 MEAN、VAR，OK 的結果和 TFLM 的 float MEAN 一樣（證明在 NPU_README 第 25.3 節），一列 5 cycles。CPU 只補離 .5 邊界太近的列。
- 合成（60 MHz，`hw-v3` `31abf31`）：WNS +0.044 ns（CPU 的 `m_EX_MEM` → instruction queue 的 CE，Opt H 多了一個解碼）、WHS +0.013 ns，LUT 47,799（75.4%）、BRAM 115、DSP 202。

**上板（2026-12-18）：** firmware 是 `integration-v3` `eddfcf5`，五筆都 PASS。

| | Opt F + G | Opt H + I | 差 |
|---|---|---|---|
| sample 1–4 平均 | 29.86M | 25.12M | −4.75M（−15.9%） |
| 每筆時間（60 MHz） | 0.498 s | 0.419 s | −0.079 s |
| 五筆一共 | 2,524 ms | 2,128 ms | |

- Opt H 約 −2.9M：cbo 的 line 數不變，FC 的 cbo 時間 2.02M → 0.14M，LN 的 setup 和 out 0.93M → 0.11M，BMM 和 softmax 一共少 0.22M。
- Opt I 約 −1.78M：LN 每一列的 CPU 時間 2.42M → 0.64M，3,754 列裡 CPU 只補 269 列。
- profile（sample 0，24.83M）：FULLY_CONNECTED 15.92M（64%，NPU compute 10.02M、`load_a` 4.78M）、ADD（LN）4.76M、MUL 1.67M、BATCH_MATMUL 1.39M。

## v3 Opt J：AXI 4-outstanding burst 與 90 MHz timing 優化

細節在 `Platform/sw/project/NPU_README.md` 第 26 節。這輪不改 ISA、不改 NPU 指令 interface，現有 `integration-v3` firmware 只要把 `PLATFORM_CLOCK_HZ` 調成相同頻率就能直接跑。

- **NPU（`axi_read_engine.v`、`axi_write_engine.v`、`gemm_engine.v`、`dot_array.v`、`ln_engine.v`、`NPU.v`）：**
  - `axi_read_engine` 和 `axi_write_engine` 從單筆阻塞改成最多 4 筆 outstanding AXI4 burst，gemm、LN、softmax 三個引擎共用這項改動。`gemm_engine` 的 prefetch 在 token 進行中每次發 1,024 bytes，最後一個 token 讀完 B 後把剩下的 prefetch 一次送完。
  - `NPU.v` 把 `a_chunks` 與 `pf_chunks` 的乘法範圍檢查延遲 1 cycle 到 `STATE_CHECK`。`dot_array.v` 複製 S1 控制與 offset register，`gemm_engine.v` 複製 4 份 BRAM 寫入資料 register，`ln_engine.v` 在 `LN_SET` 輸入端補 1 個 register 並簡化範圍比較。
- **CPU（19 個 RTL 檔，分四輪收斂 90 MHz timing，不改 ISA、memory map 與 AXI interface）：**
  - Opt J2（12 檔）：`Register.v` 改成 posedge 寫入加 WB 到 ID 的 bypass；`DIV_Reg.v` 移除約 6,405 個資料 register 的 async reset，`SRTDivider.v` 進出端各補 1 個 register；`ALU.v`、`ALU_top.v`、`BranchUnit.v` 共用加減法與 33-bit 比較鏈；`Exec.v`、`EX_MEM_Reg.v`、`MEM.v` 預先算好 `mem_fast_elig`；`Backend_top.v` 停用 combinational 的 `mem_confirmed_hit_i`；`CPU.v` 把 Backend 到 Frontend 的 redirect、invalidate、resolve 延遲 1 cycle 並用 `~fe_redirect_valid_r` 擋住 `inst_rdy_i`；`tag_block19bx256.v` 輸出端加 1 個 register。第一輪 90 MHz post-route：NPU 內 0 violation，CPU WNS −1.387 ns（2,499 endpoints）。
  - Opt J3（5 檔）：`PipelineCtrl.v` 的 `req_inst_o` 拿掉 `~redirect_flush`，`lB_queue.v` 的 `accept` 改成 `~full` 並把 `ram_q` 寫入從 async reset 分開；`dcache_pro.v` 新增 `LOOKUP` 與 `CL_RD` 兩個 state 把 LUTRAM 讀取與 tag、`cbo range` 比對拆成 2 個 cycle，`cpu_data_o` 改用 registered `data_o_sel`；`CPU.v` 兩側改用 2 個串聯的同步 reset register，`NPU.v` top 與三個子引擎各加 1 個同步 reset register（`cpu_psr` 扇出從 785 降到 6）。第二輪 90 MHz post-route：WNS −0.343 ns（229 endpoints，全在 `m_RAS/stack_reg`）。
  - Opt J4（3 檔）：`RAS.v` 把 256 個 `stack` register 寫入條件改為 `en & ~hold & is_call`（`sp` 仍看 `fire = en & ~clear`，行為完全一致）；`Exec.v` 讓單 cycle 的 `BranchUnit` 直接吃 `current_fwd_data1/2`，並從 9 組純資料 register 移除多餘的 `clear`；`ID_Reg.v` 移除 `reg_pc`、`reg_pc4` 的 `clear`。第三輪 90 MHz post-route：WNS −0.084 ns（50 endpoints：46 個在 `m_DSP_Multiplier`，4 個在 `EX_clear → reg_is_npu`）。
  - Opt J5（4 檔）：`DSP_Multiplier.v` 改成 3 個 stage 的管線化 33 × 33 乘法器（4 顆並行 DSP48E1、datapath 不接 async reset，仍用 4 顆 DSP）；`BranchUnit.v` 化簡 7-input case；`ForwardUnit.v` 改輸出獨立的 1-bit `EX_fwd*_mem` / `EX_fwd*_wb` 並限制 `max_fanout = 16`；`Exec.v` 再移除 15 個已由 `pc_valid_o` 保護的非 hazard register 的 `clear`。
- **驗證（2026-12-18）：**
  - Verilator `--lint-only`（`NPU` 與 `CPU`）：0 新增 warning。
  - NPU：`NPU_tb` 683 次 RUN（含同步 reset 重測 prefetch 93 次 RUN）、`ln_tb` 171 case、`sm_tb` 132 case、`axi_read_engine_tb` 1,154 runs（測 slave depth 1 與 4）、`axi_write_engine_tb` 204 runs、`dot_array_tb`（P = 4、32、64、128）、`requant_unit_tb` 590,400 outputs 全部 PASS。`npu_out4_tb` 模擬外部 DDR 延遲時，FFN down tile 在 60 MHz 少 17.5%、100 MHz 少 24.6%，`load_a` bus 效率 99.9%。
  - CPU：`DSP_Multiplier` 單元測試 21,024 筆（4 種 opcode × 256 組極端邊界值 + 20,000 筆隨機）PASS；全 CPU 隨機差異測試 `cpu_diff_tb.v` 12 個 seed × 300 blocks 對比 `HEAD` 原版 CPU 結果 12/12 PASS（x1–x31、DRAM、MMIO log 每個 bit 一致）；`cbo_range_tb` 對比 `e8efc18` 全數 PASS。
- **合成（90 MHz post-route，2026-12-18，`make prog`）：** WNS **+0.182 ns**（0 / 173,600 failing endpoints）、WHS **+0.007 ns**（`clk_out2` 為 +0.086 ns，0 violation）。整個 SoC 46,801 LUT（73.8%，比 60 MHz Opt H + I 少 998 LUT）、44,405 FF（35.0%）、115 BRAM（85.2%）、202 DSP（84.2%）；其中 NPU 18,731 LUT、14,564 FF、80 RAMB36 + 32 RAMB18、198 DSP。

**上板（2026-12-18，90 MHz）：** `l → a` 全部 PASS（CPU 16/16、NPU interface v8 全部 PASS），選單 `t` 五筆 Golden Test 全部 PASS，logits 與 60 MHz Opt H + I 一致。

| | Opt H + I（60 MHz） | Opt J（90 MHz） | 差 |
|---|---|---|---|
| sample 0 | 27.22M（0.454 s） | 26.64M（0.295 s） | −0.58M（−35.0% 時間） |
| sample 1–4 平均 | 25.12M（0.419 s） | 24.27M（0.270 s） | −0.85M（−35.6% 時間） |
| 五筆合計 | 2,128 ms | 1,374 ms | −754 ms（−35.4%） |

- 每一筆：26.64M（295 ms）、24.06M（267 ms）、24.18M（268 ms）、24.33M（270 ms）、24.50M（272 ms），五筆合計 123.71M cycles（1,374 ms）。
- 即使時脈從 60 MHz 拉到 90 MHz（DDR 延遲換算成 CPU cycle 增加 1.5 倍）且 `dcache_pro` 多 1 cycle `LOOKUP`，4-outstanding burst 仍讓每筆 cycles 再降 0.85M。
- profile（sample 0，24.21M，268 ms）：FULLY_CONNECTED 14.37M（59.3%，其中 NPU `compute` 10.02M、`load_a` 4.78M → 3.31M、`load_b` 0.56M、`write_c` 0.06M）、ADD（17 組 LN_NPU）5.03M（20.7%，`ln.run` 3.41M、`ln.rows` 0.86M）、MUL 1.92M（7.9%，`sm.run` 0.66M）、BATCH_MATMUL 1.51M（6.2%，`bmm.run` 1.21M）、TANH 0.50M、GATHER 0.39M。

## TANH 查表（software，陳彥儒）

**改了什麼：** 新增 `Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/tanh.cc`，是 TFLM 原檔加三處：

- `OpData` 多一張 `int8_t lut[256]`（`TanhInit` 用 `sizeof(OpData)` 配 persistent buffer，所以不用另外配）。
- `TanhPrepare` 算完原本的參數後，把 −128…127 排成一個 256 個元素的陣列，用原本的 `reference_integer_ops::Tanh` 和同一組參數算一次，結果寫進表：`lut[k]` 就是輸入 `k − 128` 的輸出。
- `TanhEval` 的 int8 分支改成 `out[i] = lut[in[i] + 128]`。

**為什麼結果一樣：** int8 TANH 每個元素的輸出只取決於它自己的值和 Prepare 算好的參數。表的每一格都是原本的函數在同一組參數下算出來的，所以對任何輸入都和 reference 逐 bit 相同。建表在 Prepare，不計時（README 的「Extra work in `Prepare`」有寫）。

**為什麼：** Opt J 的 profile 裡 TANH（op 356，pooler，1 × 512）每筆 0.50M：每個元素都跑一次 gemmlowp 的定點 tanh，約 1,000 cycles。

**驗證（2026-12-19，host model，`HOST_DEFINES=-DNPU_SW_EMU=1`，和 optJ 原版比）：**

- golden 5/5，logits 每個 bit 都一樣。
- 400 筆隨機輸入（seed 1、7）每個 bit 都一樣。
- `--dump` 比每個 op 的輸出：12 筆隨機輸入（seed 3）4,308/4,308、golden sample 4 359/359 都一樣，TANH 那一層的 512 個值也一樣。

**上板（2026-12-19，陳彥儒的板子，90 MHz）：** bitstream 是從 optJ（`074583b`）乾淨 clone 重新 build 的，WNS +0.182 ns、WHS +0.007 ns，和 Opt J 一樣。同一塊板子、同一份 bitstream 前後比，選單 `t` 五筆都 PASS：

| | optJ | optJ + TANH 查表 | 差 |
|---|---|---|---|
| sample 0 | 26,603,518 | 26,108,358 | −0.50M |
| sample 1–4 平均 | 24,241,796 | 23,741,406 | −0.50M（−2.1%） |
| 五筆合計 | 123,570,700（1,373 ms） | 121,073,983（1,345 ms） | −2.50M（−2.0%，−28 ms） |

- 劉冠璘的板子上 optJ 五筆是 123.71M（1,374 ms），兩塊板子差約 0.1%。
- profile（sample 0，先跑 `t` 再 profile，23.73M）：TANH 0.50M → 13,352 cycles；FULLY_CONNECTED 14.37M（60.5%）、ADD（LN）5.01M（21.1%）、MUL 1.93M（8.1%）、BATCH_MATMUL 1.51M（6.3%）、GATHER 0.38M（1.6%）。

## ATTN 表快取（software，陳彥儒）

**改了什麼：** 只改 `Platform/sw/project/fusion.cc` 的 `run_attn`。

- 新增 `struct AttnCache`：每組 ATTN 一格，存上次建好的 `mask`、`lut_of_col`、`luts`、`nvals`，以及當時的 `k1`、`k2`、`c`（mask 長度）和 `valid`。用 group 的輸出 tensor `g.out` 當名字找格子（`attn_cache_for`），BERT 8 組正好 8 格，另有一格備用格，每次都標成無效、永遠不沿用。陣列在 .bss，開機全 0 就是「空格」，不靠全域建構子。
- `run_attn` 讀完 k1、k2 後先查格子：`valid`、k1、k2、C 和 mask 的 C 個 byte 都和上次一樣就算命中，跳過 f1、f3、t_a1 和合成表的整段建表；不命中就照原本的程式重建（寫進格子），建完才記下 k1、k2、C 並設 `valid`。
- 原本的 `static` 陣列 `mask_l`、`lut_of_col`、`luts` 和區域變數 `nvals` 改成指向格子的指標／參考，後面送 NPU 和 CPU 迴圈的程式不用改。

**為什麼結果一樣：** 這些表只取決於三個 op 的量化參數（Prepare 從同一個模型算出，不會變）、group 的固定欄位、k1、k2 和 mask 的值。後兩者每次都比對，命中時重建出來的表和存著的完全相同，所以對任何輸入都和每次重建逐 bit 相同。重建前先把 `valid` 設成 false：建到一半遇到超過 16 種 mask 值而 `return false` 時，這格不會被當成可用。重建只用到 `lut_of_col` 前 C 格和 `luts` 前 `nvals` 張，這兩段每次都整段重寫，不會讀到上次留下的資料。

**為什麼：** Opt E 那節推測 `run_attn` 每層每次重建表約 0.12M；TANH 查表後的 profile 裡 MUL（8 組 ATTN 都記在 MUL 上）每筆 1.93M。

**驗證（2026-12-19，host model，`HOST_DEFINES=-DNPU_SW_EMU=1`，和 TANH 查表版 `7900268` 比）：**

- golden 5/5，logits 每個 bit 都一樣。
- 400 筆隨機輸入（seed 1、7）每個 bit 都一樣。
- `--dump` 比每個 op 的輸出：12 筆隨機輸入（seed 3）4,308/4,308、golden sample 4 359/359 都一樣。

**上板（2026-12-19，陳彥儒的板子，90 MHz，同一份 optJ bitstream）：** 選單 `t` 五筆都 PASS：

| | TANH 查表 | + ATTN 表快取 | 差 |
|---|---|---|---|
| sample 0 | 26,108,358 | 26,052,430 | −0.06M |
| sample 1–4 平均 | 23,741,406 | 22,714,158 | −1.03M（−4.3%） |
| 五筆合計 | 121,073,983（1,345 ms） | 116,909,063（1,298 ms） | −4.16M（−3.4%，−47 ms） |

- sample 0 是開機後第一次 inference，8 個格子都是空的，表還是要各建一次，所以幾乎沒省；sample 1 起全部命中。現在 sample 0 比其他筆多約 3.5M（建融合計畫、FC 權重第一次 clean、第一次建表），是下一個可以看的地方。
- profile（sample 0，先跑 `t` 再 profile，表已經存好，22.66M）：每組 ATTN 的 MUL 約省 0.13M（例如 op 108：219,823 → 92,971），MUL 合計 1.93M → 0.92M（4.0%）；FULLY_CONNECTED 14.36M（63.3%）、ADD（LN）4.99M（22.0%）、BATCH_MATMUL 1.51M（6.6%）、GATHER 0.38M（1.6%）。

## v3 Opt K：FFN 第二個 FC 跳過 0（hardware + driver）

**改了什麼：**

- Hardware（`hw-v3`）：新的 `sparse_unit.v`、`dsp_lane.v`，改 `dot_array.v`、`gemm_engine.v`、`ln_engine.v`、`NPU.v`。新指令 `SP_CAP`、`RUN_SP`（`NPU_README.md` 第 27 節）。`NPU_IF_VERSION` 8 → 9。
- Driver（`npu_api.cc`）：`npu_fc_int8_cap` 算第一個 FC 並記錄不是 0 的輸出，`npu_fc_int8_sp` 用 4 筆 `RUN_SP` 算第二個 FC，`npu_sp_pack` 在 `Prepare` 把第二個 FC 的權重轉置（8 層共 8 MB）。
- `fusion.cc`：`plan_fc_sp` 找出連續兩個 FC，8 層都有。`fully_connected.cc` 的 `Prepare` 多一個呼叫。

**為什麼：** FFN 第二個 FC 的輸入是 ReLU 的輸出，五筆 golden sample 平均約 92% 是 0。這些項乘出來剛好是 0，跳過它對任何輸入都和完整計算一樣。

**估計（目前推測）：** 用五筆 sample 的實際輸入算，這個 FC 8 層合計 4.73M → 1.13–1.84M cycles，每筆省 2.9–3.6M。`Prepare` 多一次權重轉置，不在 inference 的時間裡，時間尚待確認。

**什麼時候不用新的路徑：** 不是 0 的值超過 65,536 個時，NPU 丟掉記錄，那一層改走原本的 FC，結果一樣。五筆 sample 裡最多的是 64,428 個（sample 4 的第 0 層），所以有些輸入的第 0 層會走原本的路徑，那一層約慢 0.1M cycles。

**驗證：** 見 `NPU_README.md` 27.4、27.5。

**合成（2026-12-20，90 MHz post-route）：** WNS +0.162 ns、WHS +0.008 ns，0 個違規。48,423 LUT（76.4%）、48,612 FF（38.3%）、124.5 BRAM（92.2%）、202 DSP（84.2%）。

**上板（2026-12-20，90 MHz）：** 選單 `t` 五筆都 PASS。前一版是 ATTN 表快取（五筆合計 1.298 s，陳彥儒的板子），差值包含「P·V、O FC 只算一列」，兩個沒有分開量。

| sample | cycles | 時間 |
|---|---|---|
| 0（含第一次執行） | 20,503,085 | 227 ms |
| 1 | 16,533,595 | 183 ms |
| 2 | 16,961,870 | 188 ms |
| 3 | 17,271,096 | 191 ms |
| 4 | 17,690,134 | 196 ms |
| 1–4 平均 | 17,114,174 | 190 ms |
| 五筆合計 | 88,959,780 | 988 ms |

- profile（sample 0，16.99M）：FULLY_CONNECTED 9.53M（56.1%）、ADD（含 LayerNorm）5.03M（29.6%）、BATCH_MATMUL 0.98M（5.8%）、MUL 0.55M（3.2%）、GATHER 0.38M（2.3%）。
- 第二個 FC 8 層合計 1.42M cycles（估計的範圍是 1.13–1.84M）。`RUN_SP` 32 次，fallback 0，error 0。
- log 裡 `%.6f` 印出的 logit 有一部分變成 NUL，12-12 起的好幾份舊 log 也有。PASS 是直接比 float，不受影響。
  - 原因：newlib 的 `__malloc_top_pad` 在 `.sbss`，`crt0` 只清 `.bss`，所以它是 DDR 的殘值。值很大時 `malloc` 回 NULL，數字字串寫到位址 0。
  - 修法（這次上板之後）：`main.cc` 的 `main()` 第一行把 `_bss_end` 到 `_heap_start` 清成 0。在指令模擬器裡先填垃圾值，確認進選單前都清成 0、`malloc` 正常。
  - 上板確認（2026-12-20，`193cb60`，同一份 bitstream）：logit 都印對，log 沒有 NUL。選單 `t` 五筆都 PASS，sample 1–4 平均 17.12M（0.190 s），五筆合計 89.01M（988 ms）。選單 `l → a` 全部 PASS，包含 `SP_CAP + RUN_SP`。

firmware 一定要配新的 bitstream：Opt J 的 bitstream 不認得 `RUN_SP` 但會回 0，結果會錯。

---

## 怎麼重現

```bash
cd Platform/hw && bash tb/run_v2_sim.sh                              # 所有 v2 testbench 和 lint
cd Platform/hw && bash tb/run_ras_eq.sh                              # CPU 的 RAS 修改，和改之前的等價檢查
cd Platform/sw && bash project_tests/run_host_test.sh                # C model、driver、fast ops 測試和理想 cycle 估計（P = 32）
cd Platform/sw && NPU_EMU_P=4 bash project_tests/run_host_test.sh    # 同上，P = 4（Opt 1）
cd Platform/sw && NPU_EMU_P=64 bash project_tests/run_host_test.sh   # 同上，P = 64（Opt 4）
cd Platform/sw && NPU_EMU_P=128 bash project_tests/run_host_test.sh  # 同上，P = 128（v3 Opt B）
# Opt 3：run_v2_sim.sh 已經包含 requant_unit_tb 和 RUN_Q8 的測資；host test 的 npu_model_test 和 q8_example_test 包含 RUN_Q8
# Opt 5：run_v2_sim.sh 已經包含 ln_tb 和 gen_ln_vectors 的測資；host test 的 npu_model_test 包含 LayerNorm
# v3 Opt E：run_v2_sim.sh 已經包含 sm_tb 和 gen_sm_vectors 的測資（gen_sm_vectors 要 tflite-micro 的 header）
# v3 Opt I：run_v2_sim.sh 的 ln_tb 包含 NPU 量化 MEAN、VAR 的 case；host test 的 npu_model_test 和 TFLM 比
# v3 Opt K：run_v2_sim.sh 包含 sp_tb、dsp_lane_tb；host test 的 npu_model_test 和 host_test 包含 SP_CAP / RUN_SP
cd Platform/hw && bash tb/run_cbo_eq.sh                              # v3 Opt H：cbo range 指令和每個 line 一條 cbo 的等價檢查
cd Platform && make sw_build -j12                                    # 先產生 host model 要用的 TFLM tree（套好 tflm_patches）
cd Platform/sw && make -C project_tests/host_model -j12 HOST_DEFINES=-DNPU_SW_EMU=1 && ../build/sw/host/host_model --golden
cd Platform/sw && bash project_tests/host_model/compare_random.sh REF_BIN NEW_BIN 200   # 兩個 build 的 logits 每個 bit 都要一樣
```
