# =====================================================================
#  NWFP P21c — 完整重跑脚本 (Windows PowerShell)
#  在 code/ 目录下运行:   .\run_all.ps1
# =====================================================================

$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------
# 0. 路径配置  ←←← 只有这一段需要你改
# ---------------------------------------------------------------------
# 输出目录（相对 code/，一般不用改）
$env:NWFP_OUT = "../data"
$env:NWFP_RES = "../results"
$env:NWFP_FIG = "../figures"

# 原始门户 CSV 所在目录  ←←← 改成你本地的实际路径
$env:NWFP_RAW        = "D:\NWFP\raw\measurements"    # measurements_*.csv
$env:NWFP_RAW_EC     = "D:\NWFP\raw\greenhouse"      # greenhouse_*.csv
$env:NWFP_RAW_ANC    = "D:\NWFP\raw\ancillary"       # Field Survey / Field Event / Livestock
$env:NWFP_SOC_HIST   = "D:\NWFP\raw\soc_gridded"     # 2012 / 2016 网格调查
$env:NWFP_SURVEY_RAW = "../data/raw_surveys"         # 已随项目提供，不用改

New-Item -ItemType Directory -Force -Path $env:NWFP_OUT,$env:NWFP_RES,$env:NWFP_FIG | Out-Null

function Step($n, $desc, $script) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor DarkGray
    Write-Host "[$n] $desc" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor DarkGray
    $t = Get-Date
    python $script
    if ($LASTEXITCODE -ne 0) { throw "$script 失败 (exit $LASTEXITCODE)" }
    Write-Host ("  完成，用时 {0:N1} 秒" -f ((Get-Date)-$t).TotalSeconds) -ForegroundColor DarkGreen
}

# ---------------------------------------------------------------------
# 1. 依赖
# ---------------------------------------------------------------------
Write-Host "安装依赖..." -ForegroundColor Yellow
pip install --quiet pandas pyarrow numpy scipy matplotlib scikit-learn xgboost shap torch

# ---------------------------------------------------------------------
# 2. 基础数据组装（需要原始 CSV；数据未变则可跳过）
# ---------------------------------------------------------------------
Step "01" "组装水质/气象/土壤传感器数据"      "01_assemble_measurements.py"
Step "02" "组装涡度相关通量数据"              "02_assemble_ec.py"
Step "03" "组装田间调查/事件/牲畜数据"        "03_assemble_ancillary.py"
Step "04" "日聚合与特征工程"                  "04_daily_features.py"
Step "05" "EDA 报告与图 1-4"                  "05_eda_report.py"

# ---------------------------------------------------------------------
# 3. EC 插补
# ---------------------------------------------------------------------
Step "06a" "EC 插补 (<7天 MDS, >=7天 随机森林)" "06a_ec_gapfill.py"
Step "06b" "插补后 EC 日聚合"                   "06b_daily_ec_gapfilled.py"

# ---------------------------------------------------------------------
# 4. 三个实验 + 整合
# ---------------------------------------------------------------------
Step "07" "Experiment 2: CO2/CH4 + Tier 1 基准"  "07_experiment2_full.py"
Step "08" "Experiment 2 调参 (耗时较长)"          "08_experiment2_tune.py"
Step "09" "Experiment 1: FDOM 软传感器"           "09_experiment1_fdom.py"
Step "10" "SOC 数据集组装"                        "10_assemble_soc_longterm.py"
Step "11" "Experiment 3: SOC 归因 + SHAP"         "11_experiment3_soc.py"
Step "12" "Objective D: 碳预算 + 情景"            "12_objectiveD_carbon_budget.py"

# ---------------------------------------------------------------------
# 5. 补强分析
# ---------------------------------------------------------------------
Step "13" "Conformal 预测区间"                    "13_conformal_uncertainty.py"
Step "14" "IPCC 2019 Refinement Ch.6 Tier 1"      "14_tier1_ipcc.py"
Step "15" "学习曲线 + 训练目标消融 (约 8 分钟)"    "15_learning_curve.py"
Step "16" "SOC 台阶取证 (八条检验)"                "16_soc_step_forensics.py"

# ---------------------------------------------------------------------
# 6. 自检
# ---------------------------------------------------------------------
Write-Host ""
Write-Host ("=" * 70) -ForegroundColor DarkGray
Write-Host "自检：核对关键数字" -ForegroundColor Yellow
Write-Host ("=" * 70) -ForegroundColor DarkGray
python -c @"
import pandas as pd, os, sys
R = os.environ['NWFP_RES']
ok = True
def chk(label, got, want, tol):
    global ok
    good = abs(got-want) < tol
    ok &= good
    print(f'  {\"OK \" if good else \"!! \"} {label:38s} {got:.4f}  (期望 {want})')

m = pd.read_csv(f'{R}/exp2_metrics_CO2_flux.csv')
t = m[(m.split=='test') & (m.model=='random_forest')].iloc[0]
chk('Exp2 CO2 RF test R2', t.R2, 0.3810, 0.002)
chk('Exp2 CO2 RF test RMSE', t.RMSE, 3.1403, 0.01)

c = pd.read_csv(f'{R}/exp2_conformal_coverage.csv')
chk('Conformal split PICP@90', c[(c.method=='split_conformal')&(c.nominal==0.9)].PICP.iloc[0], 0.915, 0.02)
chk('未校准 QR PICP@90 (应偏低)', c[(c.method=='naive_QR')&(c.nominal==0.9)].PICP.iloc[0], 0.661, 0.03)

i = pd.read_csv(f'{R}/exp2_tier1_ipcc_metrics.csv')
chk('IPCC Tier1 CO2 test R2', i[(i.model=='tier1_ipcc_zero')&(i.split=='test')&(i.target=='CO2_flux')].R2.iloc[0], -0.077, 0.005)

print()
print('  全部通过，环境与数据一致。' if ok else '  有偏差，检查上面标 !! 的项。')
sys.exit(0 if ok else 1)
"@

Write-Host ""
Write-Host "全部完成。" -ForegroundColor Green
Write-Host "  结果 CSV -> $env:NWFP_RES"
Write-Host "  图       -> $env:NWFP_FIG"
