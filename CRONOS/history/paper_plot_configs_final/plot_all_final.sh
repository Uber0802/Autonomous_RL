#!/usr/bin/env bash
# 重畫論文 Q1-Q6 全部圖（最終版設定）。在 <repo>/CRONOS 底下執行：
#   bash history/paper_plot_configs_final/plot_all_final.sh
# 輸出到 /mnt/scratch/AutoRL_Dian/CRONOS/fig_final/<Q>/，檔名前綴 = config 檔名。說明見同資料夾 README.md。
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}

# ---- Q1 ----
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q1_horizon_opVLA.json
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q1_horizon_SpVLA.json
"$PY" plotting/plot_segment_positions.py --config history/paper_plot_configs_final/Q1_horizon_SpVLA_startpos.json

# ---- Q2 ----
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q2_EER_SpVLA.json
"$PY" plotting/plot_rollout_success.py --config history/paper_plot_configs_final/Q2_EER_SpVLA.json
"$PY" plotting/plot_segment_positions.py --config history/paper_plot_configs_final/Q2_EER_SpVLA.json
"$PY" plotting/plot_segment_positions.py --config history/paper_plot_configs_final/Q2_EER_SpVLA_endpos.json

# ---- Q3 ----
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q3_reset_SpVLA.json
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q3_reset_HSR_SpVLA.json

# ---- Q4 ----
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q4_CL_EER_SpVLA.json
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q4_CL_SpVLA.json

# ---- Q5 ----
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q5_PPO_GRPO_SpVLA.json

# ---- Q6 ----
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q6_overall_opVLA.json
"$PY" plotting/plot_rollout_success.py --config history/paper_plot_configs_final/Q6_overall_opVLA.json
"$PY" plotting/plot_eval_success.py --config history/paper_plot_configs_final/Q6_overall_SpVLA.json
"$PY" plotting/plot_rollout_success.py --config history/paper_plot_configs_final/Q6_overall_SpVLA.json
"$PY" plotting/plot_sequence_eval.py --config history/paper_plot_configs_final/Q6_seqeval_opVLA.json
"$PY" plotting/plot_sequence_eval.py --config history/paper_plot_configs_final/Q6_seqeval_SpVLA.json

# ---- extra ----
"$PY" plotting/plot_hsr_envs_curve.py --config history/paper_plot_configs_final/extra_hsr_need_SpVLA.json
"$PY" plotting/plot_hsr_need_panels.py --config history/paper_plot_configs_final/extra_hsr_need_SpVLA.json
