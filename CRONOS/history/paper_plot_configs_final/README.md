# 論文圖最終設定（Q1–Q6）

這個資料夾是論文 Q1–Q6 圖的**最終版**畫圖設定。由 `make_final_plot_configs.py` 產生，不要手改；要改請改產生器後重跑。

- **來源**：`history/paper_plot_configs/`（2026-11-13 commit `5a44158`），原檔沒有修改。
- **與來源的差別只有**：run 路徑改指 `CRONOS_database/V2_exp`、`name` 和檔名改成描述性名稱、`out_dir` 改到 `fig_final/`、加 `_comment` 說明；`plot_segment_positions` 用的 `phase` 從命令列移進 config；`Q6_seqeval_*` 補上每個 series 的 `final_eval_runs`（見注意事項 3）。
- **繪圖程式**：`plotting/`（最後修改 commit `e447d76`）。只需要 pandas / numpy / matplotlib，例如 `~/miniconda3/envs/EXP`。
- **驗證（2026-11-17）**：用這裡的設定重畫，與 `fig/` 裡既有輸出的 `*_aggregated.csv`、`*_summary.csv`（10 組 eval 圖）和 seq eval 的 3 種 CSV（2 組）逐值比對，**全部相同**。

## 怎麼跑

```bash
cd <repo>/CRONOS
PY=~/miniconda3/envs/EXP/bin/python bash history/paper_plot_configs_final/plot_all_final.sh
```

輸出到 `/mnt/scratch/AutoRL_Dian/CRONOS/fig_final/<Q>/`，檔名前綴 = config 檔名（例如 `Q3_reset_SpVLA_in_domain_total_resets.png`）。單張圖：`python plotting/<工具>.py --config history/paper_plot_configs_final/<檔名>.json`。

## 命名規則

`Q<n>_<比較主題>_<模型>[_<變體>]`：模型 `opVLA` = OpenVLA、`SpVLA` = SpatialVLA；變體 `startpos` / `endpos` = segment 起始 / 結束位置分布。不屬於 Q1–Q6 的放 `extra_` 開頭。

## 對照表

| 設定檔 | 舊設定檔 | 舊圖檔前綴 | 工具 | 內容 |
|---|---|---|---|---|
| `Q1_horizon_opVLA.json` | `Q1_opVLA.json` | `Q1_opVLA` | plot_eval_success | Q1 訓練長度 T=80/320/2560（無 EER）的 eval SR，OpenVLA |
| `Q1_horizon_SpVLA.json` | `Q1_SpVLA.json` | `Q1_SpVLA` | plot_eval_success | Q1 訓練長度 T=80/320/2560（無 EER）的 eval SR，SpatialVLA |
| `Q1_horizon_SpVLA_startpos.json` | `Q1_SpVLA_early.json` | `Q1_SpVLA_early` | plot_segment_positions | Q1 各 T 的 segment 起始位置分布（物件 / 容器），SpatialVLA |
| `Q2_EER_SpVLA.json` | `Q2.json` | `Q2` | plot_eval_success, plot_rollout_success, plot_segment_positions | Q2 有無 EER（T=320 / T=2560）的 eval SR、rollout SR、segment 起始位置，SpatialVLA |
| `Q2_EER_SpVLA_endpos.json` | `Q2_b.json` | `Q2b` | plot_segment_positions | Q2 T=2560 w/ EER 前兩個 episode 的 segment 結束位置，依場景上色，SpatialVLA |
| `Q3_reset_SpVLA.json` | `Q3.json` | `Q3` | plot_eval_success | Q3 reset 策略比較 PR / HSR / LSR / PER / HSR-only（T=2560），SpatialVLA |
| `Q3_reset_HSR_SpVLA.json` | `Q3_few.json` | `Q3f` | plot_eval_success | Q3 精簡版：w/o HSR（=PR）vs w/ HSR，SpatialVLA |
| `Q4_CL_EER_SpVLA.json` | `Q4.json` | `Q4` | plot_eval_success | Q4 CL × EER 2x2 消融（T=320→2560 curriculum），SpatialVLA |
| `Q4_CL_SpVLA.json` | `Q4_few.json` | `Q4f` | plot_eval_success | Q4 精簡版：皆有 EER，w/o CL vs w/ CL，SpatialVLA |
| `Q5_PPO_GRPO_SpVLA.json` | `Q5.json` | `Q5` | plot_eval_success | Q5 PPO vs GRPO（T=80 / T=2560），SpatialVLA |
| `Q6_overall_opVLA.json` | `Q6_opVLA.json` | `Q6_opVLA` | plot_eval_success, plot_rollout_success | Q6 總比較 T=80 / T=320 w/ EER / T=2560 w/ EER / T=2560 w/ CL+EER，OpenVLA |
| `Q6_overall_SpVLA.json` | `Q6_SpVLA.json` | `Q6_SpVLA` | plot_eval_success, plot_rollout_success | Q6 總比較 T=80 / T=320 w/ EER / T=2560 w/ EER / T=2560 w/ CL+EER，SpatialVLA |
| `Q6_seqeval_opVLA.json` | `Q6_seq_opVLA.json` | `seq_eval` | plot_sequence_eval | Q6 sequential eval（每個序列位置的 SR / chained SR），OpenVLA |
| `Q6_seqeval_SpVLA.json` | `Q6_seq_SpVLA.json` | `seq_eval` | plot_sequence_eval | Q6 sequential eval（每個序列位置的 SR / chained SR），SpatialVLA |
| `extra_hsr_need_SpVLA.json` | `hsr_need_config.json` | `spvla` | plot_hsr_envs_curve + plot_hsr_need_panels | 附錄：HSR 需求（每個 env 何時需要 HSR），T2560 w/ / w/o EER、T320 w/ EER，SpatialVLA |

## 各圖用到的資料

路徑相對於 `/mnt/scratch/CRONOS_database/V2_exp/`；每個 seed 一行，`→` 表示接續訓練（resume chain）的各段。完整的新舊路徑對照在 `PATH_MAP.tsv`。

### `Q1_horizon_opVLA`
- **T=80**
  - `opVLA/T80/noEER/seed0`
  - `opVLA/T80/noEER/seed1`
- **T=320**
  - `opVLA/T320/noEER/seed0`
  - `opVLA/T320/noEER/seed1`
- **T=2560**
  - `opVLA/T2560/noEER/seed0`
  - `opVLA/T2560/noEER/seed1`

### `Q1_horizon_SpVLA`
- **T=80**
  - `SpVLA/T80/noEER/seed0`
  - `SpVLA/T80/noEER/seed1`
- **T=320**
  - `SpVLA/T320/noEER/seed0`
  - `SpVLA/T320/noEER/seed1`
- **T=2560**
  - `SpVLA/T2560/noEER/seed0/p0`
  - `SpVLA/T2560/noEER/seed1/p0`

### `Q1_horizon_SpVLA_startpos`
- **T=80**
  - `SpVLA/T80/noEER/seed0`
  - `SpVLA/T80/noEER/seed1`
- **T=320**
  - `SpVLA/T320/noEER/seed0`
  - `SpVLA/T320/noEER/seed1`
- **T=2560**
  - `SpVLA/T2560/noEER/seed0/p0`
  - `SpVLA/T2560/noEER/seed1/p0`

### `Q2_EER_SpVLA`
- **T=320 w\o EER**
  - `SpVLA/T320/noEER/seed0`
  - `SpVLA/T320/noEER/seed1`
- **T=320 w\   EER**
  - `SpVLA/T320/base/seed0/run-20260618_024221-hx0auaz4`
  - `SpVLA/T320/base/seed1/run-20260716_142950-kswafd2b`
- **T=2560 w\o EER**
  - `SpVLA/T2560/noEER/seed0/p0`
  - `SpVLA/T2560/noEER/seed1/p0`
- **T=2560 w\   EER**
  - `SpVLA/T2560/base/seed0/p0`
  - `SpVLA/T2560/base/seed1/p0`

### `Q2_EER_SpVLA_endpos`
- **T=2560 w\ EER**
  - `SpVLA/T2560/base/seed0/p0`
  - `SpVLA/T2560/base/seed1/p0`

### `Q3_reset_SpVLA`
- **PR**
  - `SpVLA/T2560/base/seed0/p0` → `SpVLA/T2560/base/seed0/p1` → `SpVLA/T2560/base/seed0/p2`
  - `SpVLA/T2560/base/seed1/p0` → `SpVLA/T2560/base/seed1/p1` → `SpVLA/T2560/base/seed1/p2`
- **HSR**
  - `SpVLA/T2560/HSR/seed0/run-20260826_111110-z7bp4a01` → `SpVLA/T2560/HSR/seed0/run-20260906_211312-te2l90g0`
  - `SpVLA/T2560/HSR/seed1/run-20260826_111112-9od26c34` → `SpVLA/T2560/HSR/seed1/run-20260906_211317-r719de9f`
- **LSR**
  - `SpVLA/T2560/LSR/seed0/run-20260826_014820-qhkdy954` → `SpVLA/T2560/LSR/seed0/run-20260908_141923-ci7ixvzn` → `SpVLA/T2560/LSR/seed0/run-20260929_141612-2jpkzyy3` → `SpVLA/T2560/LSR/seed0/run-20261001_135859-bli3damf`
  - `SpVLA/T2560/LSR/seed1/run-20260826_015516-w3rry7iq` → `SpVLA/T2560/LSR/seed1/run-20260908_141923-81ugx7q4` → `SpVLA/T2560/LSR/seed1/run-20260929_141600-679ts0md` → `SpVLA/T2560/LSR/seed1/run-20261001_135912-yi3gcwh4`
- **PER**
  - `SpVLA/T2560/PER/seed0/run-20260829_024648-erwe9emn` → `SpVLA/T2560/PER/seed0/run-20260910_112051-mwr84gln` → `SpVLA/T2560/PER/seed0/run-20260915_015958-nkvbnyym` → `SpVLA/T2560/PER/seed0/run-20261001_140539-n23g2kav` → `SpVLA/T2560/PER/seed0/run-20261003_135620-i55eaedy`
  - `SpVLA/T2560/PER/seed1/run-20260829_033735-r716nmes` → `SpVLA/T2560/PER/seed1/run-20260910_112108-488z3hii` → `SpVLA/T2560/PER/seed1/run-20260915_020026-j21huncu` → `SpVLA/T2560/PER/seed1/run-20261001_140621-9lype3br` → `SpVLA/T2560/PER/seed1/run-20261003_135710-bqc0xl9i`
- **HSR-only**
  - `SpVLA/T2560/noReset_HSR/seed0/run-20260902_235331-m3kyx1e2` → `SpVLA/T2560/noReset_HSR/seed0/run-20260911_092305-h03pwicg` → `SpVLA/T2560/noReset_HSR/seed0/run-20261003_135909-ry3ibmjx`
  - `SpVLA/T2560/noReset_HSR/seed1/run-20260902_235354-3frjuvmf` → `SpVLA/T2560/noReset_HSR/seed1/run-20260911_092326-4rfh45br` → `SpVLA/T2560/noReset_HSR/seed1/run-20261003_135926-ufs7iwlc`

### `Q3_reset_HSR_SpVLA`
- **w\o HSR**
  - `SpVLA/T2560/base/seed0/p0` → `SpVLA/T2560/base/seed0/p1` → `SpVLA/T2560/base/seed0/p2`
  - `SpVLA/T2560/base/seed1/p0` → `SpVLA/T2560/base/seed1/p1` → `SpVLA/T2560/base/seed1/p2`
- **w\   HSR**
  - `SpVLA/T2560/HSR/seed0/run-20260826_111110-z7bp4a01` → `SpVLA/T2560/HSR/seed0/run-20260906_211312-te2l90g0`
  - `SpVLA/T2560/HSR/seed1/run-20260826_111112-9od26c34` → `SpVLA/T2560/HSR/seed1/run-20260906_211317-r719de9f`

### `Q4_CL_EER_SpVLA`
- **no CL, no EER**
  - `SpVLA/T2560/noEER/seed0/p0` → `SpVLA/T2560/noEER/seed0/p1`
  - `SpVLA/T2560/noEER/seed1/p0` → `SpVLA/T2560/noEER/seed1/p1`
- **CL-only**
  - `SpVLA/T320/noEER/seed0` → `SpVLA/T2560/noEER_CL320/seed0/p1`
  - `SpVLA/T320/noEER/seed1` → `SpVLA/T2560/noEER_CL320/seed1/p1`
- **EER-only**
  - `SpVLA/T2560/base/seed0/p0` → `SpVLA/T2560/base/seed0/p1` → `SpVLA/T2560/base/seed0/p2` → `SpVLA/T2560/base/seed0/run-20260919_004520-g8iy3q3c`
  - `SpVLA/T2560/base/seed1/p0` → `SpVLA/T2560/base/seed1/p1` → `SpVLA/T2560/base/seed1/p2` → `SpVLA/T2560/base/seed1/run-20260919_004538-irokgw0w`
- **CL+EER**
  - `SpVLA/T320/base/seed0/p0` → `SpVLA/T2560/CL320/seed0/p1` → `SpVLA/T2560/CL320/seed0/p2`
  - `SpVLA/T320/base/seed1/p0` → `SpVLA/T2560/CL320/seed1/p1` → `SpVLA/T2560/CL320/seed1/p2`

### `Q4_CL_SpVLA`
- **w\  EER, w\o CL**
  - `SpVLA/T2560/base/seed0/p0` → `SpVLA/T2560/base/seed0/p1` → `SpVLA/T2560/base/seed0/p2` → `SpVLA/T2560/base/seed0/run-20260919_004520-g8iy3q3c`
  - `SpVLA/T2560/base/seed1/p0` → `SpVLA/T2560/base/seed1/p1` → `SpVLA/T2560/base/seed1/p2` → `SpVLA/T2560/base/seed1/run-20260919_004538-irokgw0w`
- **w\  EER, w\   CL**
  - `SpVLA/T320/base/seed0/p0` → `SpVLA/T2560/CL320/seed0/p1` → `SpVLA/T2560/CL320/seed0/p2`
  - `SpVLA/T320/base/seed1/p0` → `SpVLA/T2560/CL320/seed1/p1` → `SpVLA/T2560/CL320/seed1/p2`

### `Q5_PPO_GRPO_SpVLA`
- **GRPO T=80**
  - `SpVLA/T80/GRPO/seed0/run-20260901_234655-fdh5hwcw` → `SpVLA/T80/GRPO/seed0/run-20260904_140641-0fddmf8i` → `SpVLA/T80/GRPO/seed0/run-20260906_211956-5f7llcd0`
  - `SpVLA/T80/GRPO/seed1/run-20260901_234659-jae20zns` → `SpVLA/T80/GRPO/seed1/run-20260904_140644-5st8d9e6`
- **PPO T=80**
  - `SpVLA/T80/noEER/seed0`
  - `SpVLA/T80/noEER/seed1`
- **GRPO T=2560**
  - `SpVLA/T2560/GRPO/seed0/run-20260829_165226-41unprib`
  - `SpVLA/T2560/GRPO/seed1/run-20260829_165231-80pznnd9`
- **PPO T=2560**
  - `SpVLA/T2560/base/seed0/p0`
  - `SpVLA/T2560/base/seed1/p0`

### `Q6_overall_opVLA`
- **T=80**
  - `opVLA/T80/base/seed0/run-20260705_224522-b2fskd0o` → `opVLA/T80/base/seed0/run-20260709_103147-fox8odd9` → `opVLA/T80/base/seed0/run-20260717_033208-tjfhvk5l` → `opVLA/T80/base/seed0/run-20260726_171449-w2yj48mz` → `opVLA/T80/base/seed0/run-20260916_125842-ukalwn2k`
  - `opVLA/T80/base/seed1/run-20260705_224522-x8ith5h7` → `opVLA/T80/base/seed1/run-20260709_103147-8bksijet` → `opVLA/T80/base/seed1/run-20260714_215034-gifyuend`
- **T=320 w\ EER**
  - `opVLA/T320/base/seed0/run-20260606_030246-u970egwv` → `opVLA/T320/base/seed0/run-20260629_220308-rhraxpqq` → `opVLA/T320/base/seed0/run-20260712_034802-3lf3fdsz`
  - `opVLA/T320/base/seed1/run-20260602_200103-21hzvche` → `opVLA/T320/base/seed1/run-20260629_220404-d23mli2z` → `opVLA/T320/base/seed1/run-20260712_034822-xrug4kpa`
- **T=2560 w\ EER**
  - `opVLA/T2560/base/seed0/p0` → `opVLA/T2560/base/seed0/p1` → `opVLA/T2560/base/seed0/p2`
  - `opVLA/T2560/base/seed1/p0` → `opVLA/T2560/base/seed1/p1` → `opVLA/T2560/base/seed1/p2`
- **T=2560 w\ CL, EER**
  - `opVLA/T320/base/seed0/run-20260606_030246-u970egwv` → `opVLA/T2560/CL320/seed0/run-20260705_224551-9upn5z9r` → `opVLA/T2560/CL320/seed0/run-20260713_023408-ug438a8s` → `opVLA/T2560/CL320/seed0/run-20260714_214755-6n2szqlc` → `opVLA/T2560/CL320/seed0/run-20260717_033206-1qprqqv2`
  - `opVLA/T320/base/seed1/run-20260602_200103-21hzvche` → `opVLA/T2560/CL320/seed1/run-20260705_224624-9c7ae9gz` → `opVLA/T2560/CL320/seed1/run-20260713_023335-xol2voqw` → `opVLA/T2560/CL320/seed1/run-20260714_214848-tlxlq7wl` → `opVLA/T2560/CL320/seed1/run-20260717_033206-xgnyi26e`

### `Q6_overall_SpVLA`
- **T=80**
  - `SpVLA/T80/base/seed0/run-20260617_110433-jmywnzb4` → `SpVLA/T80/base/seed0/run-20260622_094423-cj1f2n49` → `SpVLA/T80/base/seed0/run-20260627_212352-fujzvku5`
- **T=320 w\ EER**
  - `SpVLA/T320/base/seed0/p0` → `SpVLA/T320/base/seed0/p1` → `SpVLA/T320/base/seed0/p2`
  - `SpVLA/T320/base/seed1/p0` → `SpVLA/T320/base/seed1/p1` → `SpVLA/T320/base/seed1/p2`
- **T=2560 w\ EER**
  - `SpVLA/T2560/base/seed0/p0` → `SpVLA/T2560/base/seed0/p1` → `SpVLA/T2560/base/seed0/p2` → `SpVLA/T2560/base/seed0/run-20260919_004520-g8iy3q3c`
  - `SpVLA/T2560/base/seed1/p0` → `SpVLA/T2560/base/seed1/p1` → `SpVLA/T2560/base/seed1/p2` → `SpVLA/T2560/base/seed1/run-20260919_004538-irokgw0w`
- **T=2560 w\ CL, EER**
  - `SpVLA/T320/base/seed0/p0` → `SpVLA/T2560/CL320/seed0/p1` → `SpVLA/T2560/CL320/seed0/p2`
  - `SpVLA/T320/base/seed1/p0` → `SpVLA/T2560/CL320/seed1/p1` → `SpVLA/T2560/CL320/seed1/p2`

### `Q6_seqeval_opVLA`
- **T=80**
  - `opVLA/T80/base/seed0/offline-run-20260922_111815-s0s6mexv`
  - `opVLA/T80/base/seed1/offline-run-20260916_195552-6o09eg4q`
- **T=320 w/ EER**
  - `opVLA/T320/base/seed0/offline-run-20260917_011600-4r9pz4xt`
  - `opVLA/T320/base/seed1/offline-run-20260917_063615-19ovk54y`
- **T=2560 w/ EER**
  - `opVLA/T2560/base/seed0/offline-run-20260919_003957-vnwphvho`
  - `opVLA/T2560/base/seed1/offline-run-20260919_055702-77if3ea3`
- **T=2560 w/ CL, EER**
  - `opVLA/T2560/CL320/seed0/offline-run-20260918_022804-s70eudbg`
  - `opVLA/T2560/CL320/seed1/offline-run-20260918_061107-1vuygmwi`

### `Q6_seqeval_SpVLA`
- **T=80**
  - `SpVLA/T80/base/seed0/offline-run-20260922_175925-cyqug0u2`
- **T=320 w/ EER**
  - `SpVLA/T320/base/seed0/offline-run-20260922_111726-3vv47mqr`
  - `SpVLA/T320/base/seed1/offline-run-20260922_144102-acwru9o5`
- **T=2560 w/ EER**
  - `SpVLA/T2560/base/seed0/offline-run-20260920_192340-cclm17hb`
  - `SpVLA/T2560/base/seed1/offline-run-20260921_005935-bs7lv0vl`
- **T=2560 w/ CL, EER**
  - `SpVLA/T2560/CL320/seed0/offline-run-20260919_113902-kmwdjpdg`
  - `SpVLA/T2560/CL320/seed1/offline-run-20260919_154140-rit9yu51`

### `extra_hsr_need_SpVLA`
- **T2560 w/ EER**
  - `SpVLA/T2560/base/seed0/p0` → `SpVLA/T2560/base/seed0/p1` → `SpVLA/T2560/base/seed0/p2` → `SpVLA/T2560/base/seed0/run-20260919_004520-g8iy3q3c`
  - `SpVLA/T2560/base/seed1/p0` → `SpVLA/T2560/base/seed1/p1` → `SpVLA/T2560/base/seed1/p2` → `SpVLA/T2560/base/seed1/run-20260919_004538-irokgw0w`
- **T2560 w/o EER**
  - `SpVLA/T2560/noEER/seed0/p0` → `SpVLA/T2560/noEER/seed0/p1`
  - `SpVLA/T2560/noEER/seed1/p0` → `SpVLA/T2560/noEER/seed1/p1`
- **T320 w/ EER**
  - `SpVLA/T320/base/seed0/p0` → `SpVLA/T320/base/seed0/p1` → `SpVLA/T320/base/seed0/p2`
  - `SpVLA/T320/base/seed1/p0` → `SpVLA/T320/base/seed1/p1` → `SpVLA/T320/base/seed1/p2`

## 注意事項

1. **4 個 guest run 還沒複製進 V2_exp**（`hx0auaz4`、`kswafd2b`、`cj1f2n49`、`fujzvku5`）。設定已指向它們在 V2_exp 的位置，要先跑 `cleanup_lists/Q1-Q6_guest.sh` 補齊；在那之前 `Q2_EER_SpVLA`（T=320 w/ EER）、`Q6_overall_SpVLA`（T=80）、`Q6_seqeval_SpVLA`（T=80 的 final eval）會缺那幾條資料。驗證時是暫時改指 guest 原始位置來跑的。
2. **圖檔名改了**：舊前綴見對照表。若論文 LaTeX 直接引用 `fig/` 的檔名，要改成新檔名（輸出在 `fig_final/`，舊 `fig/` 沒動）。
3. **seq eval 的 `final_eval_runs`**：`plot_sequence_eval` 原本靠 eval run 記錄的 `vla_load_path` 找訓練時的 eval，但那是搬家前的路徑，有 3 個 series 已經找不到、其他的也會在 home / guest 清掉後失效，所以全部明確指到 V2_exp。
4. **`Q2_EER_SpVLA_endpos`**：原 `Q2_b.json` 設 `phase: end`，但舊 `plot_all.sh` 那行（註解掉、從沒畫過）用 `--phase start` 覆蓋。這裡保留 config 自己的 `end`。
5. **rollout 圖有些組沒有曲線**：較舊的 run 沒有 `rollout_success.csv`（Q2 的 T=320 w/ EER、Q6 OpenVLA 的 T=80 / T=320 / CL、Q6 SpatialVLA 的 T=80），跟搬家前一樣。
6. **同一份資料的別名**：搬家時把重複的資料合併，所以有些不同的舊路徑現在指向同一個位置（例如 `uber_exp/Q2/T2560-normal-EER__s0` 和 `uber_exp/Q6/spatial_noCL/s0__p0` → `SpVLA/T2560/base/seed0/p0`）。
7. `Q6_overall_SpVLA` 的 T=80 只有 1 個 seed（沒有陰影）。

## 重新產生

```bash
python /mnt/scratch/AutoRL_Dian/CRONOS/cleanup_lists/_generator/make_final_plot_configs.py
```
