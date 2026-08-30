#!/usr/bin/env bash
# =====================================================================
#  NWFP P21c — 完整重跑脚本 (Linux / macOS)
#  在 code/ 目录下运行:   bash run_all.sh
# =====================================================================
set -euo pipefail

# ---------------------------------------------------------------------
# 0. 路径配置  ←←← 只有这一段需要你改
# ---------------------------------------------------------------------
export NWFP_OUT="../data"
export NWFP_RES="../results"
export NWFP_FIG="../figures"

# 原始门户 CSV 所在目录  ←←← 改成你本地的实际路径
export NWFP_RAW="$HOME/NWFP/raw/measurements"      # measurements_*.csv
export NWFP_RAW_EC="$HOME/NWFP/raw/greenhouse"     # greenhouse_*.csv
export NWFP_RAW_ANC="$HOME/NWFP/raw/ancillary"     # Field Survey / Field Event / Livestock
export NWFP_SOC_HIST="$HOME/NWFP/raw/soc_gridded"  # 2012 / 2016 网格调查
export NWFP_SURVEY_RAW="../data/raw_surveys"       # 已随项目提供，不用改

mkdir -p "$NWFP_OUT" "$NWFP_RES" "$NWFP_FIG"

step () {
  printf '\n%s\n\033[36m[%s] %s\033[0m\n%s\n' \
    "$(printf '=%.0s' {1..70})" "$1" "$2" "$(printf '=%.0s' {1..70})"
  local t0=$SECONDS
  python3 "$3"
  printf '\033[32m  完成，用时 %d 秒\033[0m\n' $((SECONDS-t0))
}

# ---------------------------------------------------------------------
# 1. 依赖
# ---------------------------------------------------------------------
echo "安装依赖..."
pip install --quiet pandas pyarrow numpy scipy matplotlib scikit-learn xgboost shap torch

# ---------------------------------------------------------------------
# 2. 基础数据组装（需要原始 CSV；数据未变则可跳过）
# ---------------------------------------------------------------------
step 01  "组装水质/气象/土壤传感器数据"       01_assemble_measurements.py
step 02  "组装涡度相关通量数据"               02_assemble_ec.py
step 03  "组装田间调查/事件/牲畜数据"         03_assemble_ancillary.py
step 04  "日聚合与特征工程"                   04_daily_features.py
step 05  "EDA 报告与图 1-4"                   05_eda_report.py

# ---------------------------------------------------------------------
# 3. EC 插补
# ---------------------------------------------------------------------
step 06a "EC 插补 (<7天 MDS, >=7天 随机森林)"  06a_ec_gapfill.py
step 06b "插补后 EC 日聚合"                    06b_daily_ec_gapfilled.py

# ---------------------------------------------------------------------
# 4. 三个实验 + 整合
# ---------------------------------------------------------------------
step 07  "Experiment 2: CO2/CH4 + Tier 1 基准"  07_experiment2_full.py
step 08  "Experiment 2 调参 (耗时较长)"          08_experiment2_tune.py
step 09  "Experiment 1: FDOM 软传感器"           09_experiment1_fdom.py
step 10  "SOC 数据集组装"                        10_assemble_soc_longterm.py
step 11  "Experiment 3: SOC 归因 + SHAP"         11_experiment3_soc.py
step 12  "Objective D: 碳预算 + 情景"            12_objectiveD_carbon_budget.py

# ---------------------------------------------------------------------
# 5. 补强分析
# ---------------------------------------------------------------------
step 13  "Conformal 预测区间"                    13_conformal_uncertainty.py
step 14  "IPCC 2019 Refinement Ch.6 Tier 1"      14_tier1_ipcc.py
step 15  "学习曲线 + 训练目标消融 (约 8 分钟)"    15_learning_curve.py
step 16  "SOC 台阶取证 (八条检验)"                16_soc_step_forensics.py

# ---------------------------------------------------------------------
# 6. 自检
# ---------------------------------------------------------------------
printf '\n%s\n\033[33m自检：核对关键数字\033[0m\n%s\n' \
  "$(printf '=%.0s' {1..70})" "$(printf '=%.0s' {1..70})"
python3 - <<'PY'
import pandas as pd, os, sys
R = os.environ['NWFP_RES']; ok = True
def chk(label, got, want, tol):
    global ok
    good = abs(got-want) < tol; ok &= good
    print(f'  {"OK " if good else "!! "} {label:38s} {got:.4f}  (期望 {want})')

m = pd.read_csv(f'{R}/exp2_metrics_CO2_flux.csv')
t = m[(m.split=='test') & (m.model=='random_forest')].iloc[0]
chk('Exp2 CO2 RF test R2',   t.R2,   0.3810, 0.002)
chk('Exp2 CO2 RF test RMSE', t.RMSE, 3.1403, 0.01)

c = pd.read_csv(f'{R}/exp2_conformal_coverage.csv')
chk('Conformal split PICP@90',
    c[(c.method=='split_conformal')&(c.nominal==0.9)].PICP.iloc[0], 0.915, 0.02)
chk('未校准 QR PICP@90 (应偏低)',
    c[(c.method=='naive_QR')&(c.nominal==0.9)].PICP.iloc[0], 0.661, 0.03)

i = pd.read_csv(f'{R}/exp2_tier1_ipcc_metrics.csv')
chk('IPCC Tier1 CO2 test R2',
    i[(i.model=='tier1_ipcc_zero')&(i.split=='test')&(i.target=='CO2_flux')].R2.iloc[0],
    -0.077, 0.005)

print()
print('  全部通过，环境与数据一致。' if ok else '  有偏差，检查上面标 !! 的项。')
sys.exit(0 if ok else 1)
PY

printf '\n\033[32m全部完成。\033[0m\n  结果 CSV -> %s\n  图       -> %s\n' "$NWFP_RES" "$NWFP_FIG"
