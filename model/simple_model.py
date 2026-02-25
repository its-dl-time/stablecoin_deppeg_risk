import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =============================================================
# CONFIG
# =============================================================

PANEL_FILE = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\data\processed\stablecoin_panel_full_features.csv"
OUT_FILE   = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\model\simple_logit_results.xlsx"


# Train/test split
TRAIN_START = "2024-01-01"
TRAIN_END   = "2024-12-31"
TEST_START  = "2025-01-01"
TEST_END    = "2025-12-31"

# Label: dùng STATIC (±1%)
Y_COL = "depeg_static"

# =============================================================
# MODEL 1: BASELINE (chỉ 3 biến cơ bản)
# =============================================================
# Mục đích: Hiểu mechanism đơn giản nhất
# 
# Model: P(depeg=1) = logit⁻¹(β₀ + β₁·dev + β₂·vol + β₃·dummy)
#
# Giải thích:
# - dev_abs: Độ lệch tuyệt đối khỏi peg ($1)
# - sigma_dev_30d: Biến động 30 ngày
# - dummy: Loại stablecoin (0=fiat, 1=crypto)
# =============================================================

X_BASELINE = [
    'dev_abs',         # Độ lệch khỏi peg
    'sigma_dev_30d',   # Biến động
    'dummy',           # Loại stablecoin
]

# =============================================================
# MODEL 2: WITH INTERACTIONS
# =============================================================
# Thêm interaction để test: "dev_abs có ảnh hưởng KHÁC NHAU 
# giữa fiat vs crypto không?"
#
# Model: P(depeg=1) = logit⁻¹(β₀ + β₁·dev + β₂·vol + β₃·dummy 
#                              + β₄·dev×dummy + β₅·vol×dummy)
#
# Test: 
# - Nếu β₄ ≠ 0 (p<0.05) → dev ảnh hưởng KHÁC NHAU giữa 2 loại
# - Nếu β₄ = 0 → dev ảnh hưởng GIỐNG NHAU
# =============================================================
X_INTERACTION = [
    'dev_abs_c',
    'sigma_dev_30d_c',
    'dummy',
    'dev_abs_c_x_dummy',
    'sigma_dev_30d_c_x_dummy',
]
# =============================================================
# MODEL 3: EXTENDED (thêm spillover & macro)
# =============================================================
# Thêm BTC/ETH spillover & macro indicators
# =============================================================

X_EXTENDED = X_INTERACTION + [
    'BTC_Realized_Daily_Volatility',
    'global_mcap_logret',
    'fear_greed_index',
]

# =============================================================
# MODEL 4: DYNAMIC (dùng static label + biến ngoại sinh)
# =============================================================
# Fix nội sinh: KHÔNG dùng dev_abs/sigma_dev_30d (vì tham gia threshold)
# CHỈ dùng biến hoàn toàn ngoại sinh:
# - illiq: thanh khoản (độc lập với price deviation)
# - supply changes: cú sốc nguồn cung
# - BTC/ETH spillovers: yếu tố thị trường
# - macro: vĩ mô

X_DYNAMIC_FIXED = [
    'illiq',                                    # Thanh khoản (ngoại sinh)
    'circulating_supply_percent_change_7d',     # Supply shock
    'BTC_Realized_Daily_Volatility',            # BTC spillover
    'ETH_percent_change_24h',                   # ETH spillover
    'global_mcap_logret',                       # Macro
    'fear_greed_index',                         # Sentiment
    'dummy',                                    # Loại stablecoin
    # Interactions
    # 'illiq_x_dummy',
]

# Note: Model này dùng Y = depeg_static (±1%)
# Tránh hoàn toàn vấn đề nội sinh vì X không overlap với Y

# =============================================================
# MODEL 5: STATIC BENCHMARK - Dùng tất cả biến (academic standard)
# =============================================================
# Ngưỡng tĩnh ±1% = tiêu chuẩn vàng (Fed, BIS)
# Không có vấn đề nội sinh vì threshold khách quan

X_STATIC_FULL = [
'dev_abs_c',
'sigma_dev_30d_c',   # Có thể dùng
    'illiq',
    'log_volume',
    'BTC_Realized_Daily_Volatility',
    'ETH_percent_change_24h',
    'global_mcap_logret',
    'fear_greed_index',
    'dummy',
    # Interactions
# Interactions (centered)
'dev_abs_c_x_dummy',
'sigma_dev_30d_c_x_dummy',
    # 'illiq_x_dummy',
]


# =============================================================
# LOAD & PREPARE DATA
# =============================================================

print("="*60)
print("ĐANG TẢI DỮ LIỆU...")
print("="*60)

panel = pd.read_csv(PANEL_FILE)
panel['date'] = pd.to_datetime(panel['date'], errors='coerce')


# # =============================================================
# # CENTERING for interaction terms (reduce VIF)
# # =============================================================

# # Center continuous variables (global mean; alternative: train mean, see note below)
# panel['dev_abs_c'] = panel['dev_abs'] - panel['dev_abs'].mean()
# panel['sigma_dev_30d_c'] = panel['sigma_dev_30d'] - panel['sigma_dev_30d'].mean()

# # Interactions using centered versions
# panel['dev_abs_c_x_dummy'] = panel['dev_abs_c'] * panel['dummy']
# panel['sigma_dev_30d_c_x_dummy'] = panel['sigma_dev_30d_c'] * panel['dummy']

print(f"✅ Tổng dòng: {len(panel):,}")
print(f"✅ Coins: {sorted(panel['coin'].unique())}")
print(f"✅ Date range: {panel['date'].min()} → {panel['date'].max()}")

# Check dummy mapping
print("\n📊 DUMMY MAPPING:")
print(panel.groupby(['coin', 'dummy']).size().unstack(fill_value=0))

# Label distribution
print(f"\n📊 DEPEG RATE (static ±1%):")
print(f"   Overall: {panel[Y_COL].mean():.2%}")
print(f"   By type:")
print(panel.groupby('dummy')[Y_COL].agg(['sum', 'mean', 'count']))

# Split train/test
train = panel[
    (panel['date'] >= pd.Timestamp(TRAIN_START)) &
    (panel['date'] <= pd.Timestamp(TRAIN_END))
].copy()

test = panel[
    (panel['date'] >= pd.Timestamp(TEST_START)) &
    (panel['date'] <= pd.Timestamp(TEST_END))
].copy()

# =============================================================
# CENTERING using TRAIN mean (no leakage)
# =============================================================
dev_mean = train['dev_abs'].mean()
sig_mean = train['sigma_dev_30d'].mean()

for df in [train, test]:
    df['dev_abs_c'] = df['dev_abs'] - dev_mean
    df['sigma_dev_30d_c'] = df['sigma_dev_30d'] - sig_mean
    df['dev_abs_c_x_dummy'] = df['dev_abs_c'] * df['dummy']
    df['sigma_dev_30d_c_x_dummy'] = df['sigma_dev_30d_c'] * df['dummy']

print(f"\n✅ Train: {len(train):,} rows | Depeg rate: {train[Y_COL].mean():.2%}")
print(f"✅ Test : {len(test):,} rows  | Depeg rate: {test[Y_COL].mean():.2%}")

# =============================================================
# HELPER FUNCTIONS
# =============================================================

def run_logit(train_df, test_df, y_col, x_cols, model_name):
    """
    Chạy logistic regression với cluster SE
    
    Returns:
        - Coefficients table (với giải thích)
        - Predictions
        - Metrics
    """
    print("\n" + "="*60)
    print(f"MODEL: {model_name}")
    print("="*60)
    print(f"Số biến: {len(x_cols)}")
    print(f"Biến: {x_cols}")
    
    # Drop missing
    model_data_train = train_df[[y_col, 'coin'] + x_cols].dropna()
    model_data_test  = test_df[[y_col, 'coin'] + x_cols].dropna()
    
    print(f"   Train: {len(model_data_train)} rows (sau dropna)")
    print(f"   Test : {len(model_data_test)} rows")
    
    # GLM with cluster SE
    X_train = sm.add_constant(model_data_train[x_cols])
    y_train = model_data_train[y_col].astype(int)
    coin_train = model_data_train['coin']

    # =====================================================
    # VIF TEST (Multicollinearity Check)
    # =====================================================
    
    vif_data = pd.DataFrame()
    vif_data["variable"] = X_train.columns
    vif_data["VIF"] = [
        variance_inflation_factor(X_train.values, i)
        for i in range(X_train.shape[1])
    ]
    
    print("\n📌 VIF CHECK:")
    print(vif_data.sort_values("VIF", ascending=False).to_string(index=False))
    
    glm = sm.GLM(y_train, X_train, family=sm.families.Binomial())
    
    # Try cluster SE, fallback to HC1 if singular
    try:
        res = glm.fit(cov_type='cluster', cov_kwds={'groups': coin_train}, maxiter=200)
        se_type = "cluster"
    except:
        res = glm.fit(cov_type='HC1', maxiter=200)
        se_type = "HC1 (fallback)"
    
    # Coefficients table
    coef_df = pd.DataFrame({
        'biến': res.params.index,
        'hệ_số': res.params.values,
        'sai_số': res.bse.values,
        'z_stat': res.tvalues.values,
        'p_value': res.pvalues.values,
        'có_ý_nghĩa': (res.pvalues < 0.05).map({True: '***', False: ''})
    })
    
    # Pseudo R²
    pseudo_r2 = 1 - (res.llf / res.llnull) if res.llnull != 0 else np.nan
    
    # Predictions on test
    X_test = sm.add_constant(model_data_test[x_cols], has_constant='add')
    y_test = model_data_test[y_col].astype(int)
    
    p_test = res.predict(X_test)
    pred_test = (p_test >= 0.5).astype(int)
    
    # Metrics
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    
    metrics = {
        'model_name': model_name,
        'n_features': len(x_cols),
        'n_train': len(model_data_train),
        'n_test': len(model_data_test),
        'se_type': se_type,
        'pseudo_r2': pseudo_r2,
        'f1': f1_score(y_test, pred_test, zero_division=0),
        'precision': precision_score(y_test, pred_test, zero_division=0),
        'recall': recall_score(y_test, pred_test, zero_division=0),
        'roc_auc': roc_auc_score(y_test, p_test) if len(np.unique(y_test)) > 1 else np.nan,
    }
    
    print(f"\n📊 KẾT QUẢ:")
    print(f"   SE type: {se_type}")
    print(f"   Pseudo R²: {pseudo_r2:.4f}")
    print(f"   F1-score: {metrics['f1']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall: {metrics['recall']:.4f}")
    
    return {
    'coef': coef_df,
    'metrics': metrics,
    'vif': vif_data,
    'summary': res.summary().as_text(),
}

# =============================================================
# RUN 3 MODELS
# =============================================================

results = {}

# Model 1: Baseline
results['baseline'] = run_logit(train, test, Y_COL, X_BASELINE, "BASELINE")

# Model 2: With interactions
results['interaction'] = run_logit(train, test, Y_COL, X_INTERACTION, "WITH INTERACTIONS")

# Model 3: Extended
results['extended'] = run_logit(train, test, Y_COL, X_EXTENDED, "EXTENDED")

# Model 4: Dynamic (fix nội sinh)
results['dynamic_fixed'] = run_logit(train, test, Y_COL, X_DYNAMIC_FIXED, "DYNAMIC (Fixed Endogeneity)")

# Model 5: Static Full (Benchmark)
results['static_full'] = run_logit(train, test, Y_COL, X_STATIC_FULL, "STATIC FULL (Benchmark)")

# =============================================================
# EXPORT TO EXCEL (2 SHEETS ONLY)
# =============================================================

print("\n" + "="*60)
print("ĐANG XUẤT KẾT QUẢ...")
print("="*60)

with pd.ExcelWriter(OUT_FILE, engine='openpyxl') as writer:
    
    # ══════════════════════════════════════════════════════════
    # SHEET 1: COEFFICIENTS (all models stacked)
    # ══════════════════════════════════════════════════════════
    
    coef_all = []
    for name, res in results.items():
        coef = res['coef'].copy()
        coef.insert(0, 'model', name)
        coef_all.append(coef)
    
    coef_df = pd.concat(coef_all, ignore_index=True)
    coef_df.to_excel(writer, sheet_name='Coefficients', index=False)
    print("  ✅ Sheet 1: Coefficients")
    
    # ══════════════════════════════════════════════════════════
    # SHEET 2: METRICS SUMMARY
    # ══════════════════════════════════════════════════════════
    
    metrics_df = pd.DataFrame([res['metrics'] for res in results.values()])
    metrics_df.to_excel(writer, sheet_name='Summary', index=False)
    print("  ✅ Sheet 2: Summary")
    # ══════════════════════════════════════════════════════════
    # SHEET 3: VIF
    # ══════════════════════════════════════════════════════════
    
    vif_all = []
    for name, res in results.items():
        vif = res['vif'].copy()
        vif.insert(0, 'model', name)
        vif_all.append(vif)
    
    vif_df = pd.concat(vif_all, ignore_index=True)
    vif_df.to_excel(writer, sheet_name='VIF', index=False)
    print("  ✅ Sheet 3: VIF")
    
print(f"\n✅ ĐÃ LƯU: {OUT_FILE}")

# =============================================================
# GIẢI THÍCH KẾT QUẢ (in ra terminal)
# =============================================================

# =============================================================
# SO SÁNH MODELS
# =============================================================

print("\n" + "="*60)
print("📊 SO SÁNH MODELS")
print("="*60)

comparison = pd.DataFrame([res['metrics'] for res in results.values()])
comparison = comparison[['model_name', 'n_features', 'pseudo_r2', 'f1', 'precision', 'recall']]

print("\nBẢNG SO SÁNH:")
print(comparison.to_string(index=False))

print("\n💡 NHẬN XÉT:")
print("- Model 1-3: Có thể bị nội sinh (nếu dùng dynamic threshold)")
print("- Model 4 (Dynamic Fixed): Tránh nội sinh nhưng mất info từ price deviation")
print("- Model 5 (Static Full): Benchmark chuẩn, không nội sinh, dùng đầy đủ biến")
print("\n→ KHUYẾN NGHỊ: Dùng Model 5 (Static Full) cho main results")
print("→ Model 4 có thể dùng làm robustness check")

