# =============================================================
# STABLECOIN PANEL - FULL FEATURE ENGINEERING  (v2)
# Purpose : Build complete dataset with all paper variables
# Input   : stablecoin_panel_mvp.csv  +  macro/sentiment files
# Output  : stablecoin_panel_full_features.csv
# Note    : Close-price only (no OHLC). All volatility uses
#           rolling std of log returns / deviation from peg.
# =============================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# =============================================================
# CONFIGURATION  (edit paths here only)
# =============================================================

MASTER_FILE       = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\data\processed\stablecoin_panel_mvp.csv"
BTC_ETH_FILE      = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\data\crypto_history_yfinance_clean.csv"
GLOBAL_MCAP_FILE  = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\data\global_crypto_market_cap_daily_2024_2026.csv"
TOTAL_STABLE_FILE = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\data\defillama_total_stablecoin_cap.csv"
FEAR_GREED_FILE   = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\data\crypto_fear_and_greed_index.csv"
OUTPUT_FILE       = r"D:\SCHOOL\HK5 (25-26)\GOI_2\mid_term\data\processed\stablecoin_panel_full_features.csv"

START_DATE = "2024-01-01"
END_DATE   = "2025-12-31"

# Hybrid dynamic threshold parameters
DELTA0    = 0.0005
DELTA1    = 3.0
DELTA2    = 0.01
ILLIQ_CAP = 2.0
EPS_MIN   = 0.001
EPS_MAX   = 0.03
SIGMA_WIN = 30
MIN_PERD  = 10

W_LOW  = 0.01   # winsorisation lower bound
W_HIGH = 0.99   # winsorisation upper bound

# Fiat-backed tickers → dummy = 0  (crypto-backed → dummy = 1)
FIAT_BACKED = [
    "Tether USDt",       # USDT
    "USDC",              # USDC
    "PayPal USD",        # PYUSD
    "First Digital USD", # FDUSD
]

# =========================
# MINIMAL PANEL FOR MODELS
# =========================
KEEP_COLS = [
    'date','coin','close','volume','market_cap','circ_supply','backing_type',
    'dev_abs','sigma_dev_30d','log_volume','illiq',
    'circulating_supply_percent_change_7d',
    'BTC_Realized_Daily_Volatility','ETH_percent_change_24h',
    'global_mcap_logret','fear_greed_index',
    'depeg' 
]

LAG_TARGETS = [
    'dev_abs','sigma_dev_30d','log_volume','illiq',
    'circulating_supply_percent_change_7d',
    'BTC_Realized_Daily_Volatility','ETH_percent_change_24h',
    'global_mcap_logret','fear_greed_index'
]

FALLBACK_BACKING = {
    'Dai': 'Crypto-backed',
    'GHO': 'Crypto-backed',
    'Liquity USD': 'Crypto-backed',
    'crvUSD': 'Crypto-backed',
    'USDC': 'Fiat-backed',
    'Tether USDt': 'Fiat-backed',
    'PayPal USD': 'Fiat-backed',
    'First Digital USD': 'Fiat-backed',
}

# =============================================================
# HELPER FUNCTIONS
# =============================================================

def safe_pct(series, periods):
    return series.pct_change(periods).replace([np.inf, -np.inf], np.nan)

def safe_log_ret(series):
    s = series.replace(0, np.nan)
    return np.log(s / s.shift(1)).replace([np.inf, -np.inf], np.nan)

def winsorize(series):
    lo = series.quantile(W_LOW)
    hi = series.quantile(W_HIGH)
    return series.clip(lo, hi)

def roll_std(series, window, min_periods=None):
    mp = min_periods if min_periods is not None else max(1, window // 2)
    return series.rolling(window, min_periods=mp).std()

def price_deviation(close, window):
    """sqrt( mean( (P-1)^2 ) )"""
    mp = min(window, MIN_PERD)
    return (((close - 1) ** 2)
            .rolling(window, min_periods=mp)
            .mean()
            .pipe(np.sqrt))

def downward_price_deviation(close, window):
    """sqrt( mean( min(P-1,0)^2 ) )"""
    mp = min(window, MIN_PERD)
    return ((np.minimum(close - 1, 0) ** 2)
            .rolling(window, min_periods=mp)
            .mean()
            .pipe(np.sqrt))

def find_col(df, candidates):
    """Return the first column whose lowercase name matches a candidate."""
    mapping = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in mapping:
            return mapping[cand]
    return None

# =============================================================
# STEP 1 — LOAD MASTER STABLECOIN PANEL
# =============================================================
print("=" * 60)
print("STEP 1: Loading master stablecoin panel...")
print("=" * 60)

raw = pd.read_csv(MASTER_FILE)
raw.columns = raw.columns.str.strip()
print(f"   Raw shape   : {raw.shape}")
print(f"   Raw columns : {list(raw.columns)}")

# Detect columns
date_col    = find_col(raw, ['date'])
coin_col    = find_col(raw, ['coin'])
close_col   = find_col(raw, ['close', 'price'])
volume_col  = find_col(raw, ['volume'])
mcap_col    = find_col(raw, ['market_cap', 'marketcap'])
supply_col  = find_col(raw, ['circ_supply', 'supply', 'circulatingsupply'])
backing_col = find_col(raw, ['backing_type', 'category', 'type'])

print(f"   date→{date_col} | coin→{coin_col} | close→{close_col} | "
      f"volume→{volume_col} | mcap→{mcap_col} | supply→{supply_col} | backing→{backing_col}")

stable = pd.DataFrame({
    'date'        : pd.to_datetime(raw[date_col]).dt.date,
    'coin'        : raw[coin_col].astype(str).str.strip(),
    'close'       : pd.to_numeric(raw[close_col],  errors='coerce'),
    'volume'      : pd.to_numeric(raw[volume_col], errors='coerce'),
    'market_cap'  : pd.to_numeric(raw[mcap_col],   errors='coerce') if mcap_col  else np.nan,
    'circ_supply' : pd.to_numeric(raw[supply_col], errors='coerce') if supply_col else np.nan,
    'backing_type': raw[backing_col].astype(str).str.strip() if backing_col else 'Unknown',
})

stable = stable.sort_values(['coin', 'date']).reset_index(drop=True)
print(f"\n✅ {len(stable):,} rows | {stable['coin'].nunique()} coins")
print(f"   Date range : {stable['date'].min()} → {stable['date'].max()}")
print(f"   Coins      : {sorted(stable['coin'].unique())}")

# =============================================================
# STEP 2 — STABLECOIN-LEVEL FEATURES
# =============================================================
print("\n" + "=" * 60)
print("STEP 2: Computing stablecoin-level features...")
print("=" * 60)

g = stable.groupby('coin', group_keys=False)

# 2A  Volatility indicators (close-based, no OHLC needed)
print("  → Volatility indicators...")
stable['log_ret'] = g['close'].transform(safe_log_ret)
stable['Realized_Daily_Volatility']      = g['log_ret'].transform(lambda x: roll_std(x, 5, 1))
stable['Price_Deviation_5d']             = g['close'].transform(lambda x: price_deviation(x, 5))
stable['Price_Deviation_30d']            = g['close'].transform(lambda x: price_deviation(x, 30))
stable['Downward_Price_Deviation_5d']    = g['close'].transform(lambda x: downward_price_deviation(x, 5))
stable['Downward_Price_Deviation_30d']   = g['close'].transform(lambda x: downward_price_deviation(x, 30))

# 2B  Price % changes
print("  → Price % changes...")
stable['percent_change_24h'] = g['close'].transform(lambda x: safe_pct(x, 1))
stable['percent_change_7d']  = g['close'].transform(lambda x: safe_pct(x, 7))
stable['percent_change_30d'] = g['close'].transform(lambda x: safe_pct(x, 30))

# 2C  Volume % changes
print("  → Volume % changes...")
stable['volume_percent_change_24h'] = g['volume'].transform(lambda x: safe_pct(x, 1))
stable['volume_percent_change_7d']  = g['volume'].transform(lambda x: safe_pct(x, 7))
stable['volume_percent_change_30d'] = g['volume'].transform(lambda x: safe_pct(x, 30))

# 2D  Market cap % changes
print("  → Market cap % changes...")
stable['market_cap_percent_change_24h'] = g['market_cap'].transform(lambda x: safe_pct(x, 1))
stable['market_cap_percent_change_7d']  = g['market_cap'].transform(lambda x: safe_pct(x, 7))
stable['market_cap_percent_change_30d'] = g['market_cap'].transform(lambda x: safe_pct(x, 30))

# 2E  Supply % changes
print("  → Supply % changes...")
stable['circulating_supply_percent_change_24h'] = g['circ_supply'].transform(lambda x: safe_pct(x, 1))
stable['circulating_supply_percent_change_7d']  = g['circ_supply'].transform(lambda x: safe_pct(x, 7))
stable['circulating_supply_percent_change_30d'] = g['circ_supply'].transform(lambda x: safe_pct(x, 30))
# total_supply ≈ circ_supply in this dataset
stable['total_supply_percent_change_24h'] = stable['circulating_supply_percent_change_24h']
stable['total_supply_percent_change_7d']  = stable['circulating_supply_percent_change_7d']
stable['total_supply_percent_change_30d'] = stable['circulating_supply_percent_change_30d']

# 2F  Legacy / base features
print("  → Legacy base features...")
stable['dev_abs']    = (stable['close'] - 1).abs()
stable['down_dev']   = np.maximum(1 - stable['close'], 0)
stable['vol_7d']     = g['close'].transform(lambda x: roll_std(x, 7, 1))
stable['vol_30d']    = g['close'].transform(lambda x: roll_std(x, 30, MIN_PERD))
stable['log_volume'] = np.log1p(stable['volume'])
stable['illiq']      = (1 / stable['log_volume']).clip(upper=ILLIQ_CAP)

print(f"✅ Shape after stablecoin features: {stable.shape}")


# =============================================================
# STEP 3 — BTC / ETH SPILLOVER FEATURES
# =============================================================
print("\n" + "=" * 60)
print("STEP 3: BTC / ETH spillover features...")
print("=" * 60)

crypto = pd.read_csv(BTC_ETH_FILE)
crypto.columns = crypto.columns.str.strip()
crypto['date'] = pd.to_datetime(crypto['date']).dt.date

sym_col = find_col(crypto, ['symbol'])

def build_crypto_features(sub_df, prefix):
    sub = sub_df.sort_values('date').reset_index(drop=True).copy()
    p = sub['price'].replace(0, np.nan)
    v = sub['volume'].replace(0, np.nan)
    lr = safe_log_ret(p)
    out = pd.DataFrame({'date': sub['date']})
    out[f'{prefix}_price']                     = p.values
    out[f'{prefix}_Realized_Daily_Volatility'] = roll_std(lr, 5, 1).values
    out[f'{prefix}_percent_change_24h']        = safe_pct(p, 1).values
    out[f'{prefix}_percent_change_7d']         = safe_pct(p, 7).values
    out[f'{prefix}_percent_change_30d']        = safe_pct(p, 30).values
    out[f'{prefix}_volume_percent_change_24h'] = safe_pct(v, 1).values
    out[f'{prefix}_volume_percent_change_7d']  = safe_pct(v, 7).values
    out[f'{prefix}_volume_percent_change_30d'] = safe_pct(v, 30).values
    return out

btc_feat = build_crypto_features(crypto[crypto[sym_col] == 'BTC'], 'BTC')
eth_feat = build_crypto_features(crypto[crypto[sym_col] == 'ETH'], 'ETH')
print(f"✅ BTC: {len(btc_feat.columns)-1} features | ETH: {len(eth_feat.columns)-1} features")

# =============================================================
# STEP 4 — MACRO & SENTIMENT INDICATORS
# =============================================================
print("\n" + "=" * 60)
print("STEP 4: Macro & sentiment indicators...")
print("=" * 60)

# Global market cap
gmcap = pd.read_csv(GLOBAL_MCAP_FILE)
gmcap.columns = gmcap.columns.str.strip()
date_c = find_col(gmcap, ['date', 'datetime'])
gmcap['date'] = pd.to_datetime(gmcap[date_c]).dt.date
if find_col(gmcap, ['log_return']):
    gmcap = gmcap.rename(columns={find_col(gmcap, ['log_return']): 'global_mcap_logret'})
else:
    mc = find_col(gmcap, ['market_cap', 'marketcap'])
    gmcap['global_mcap_logret'] = safe_log_ret(gmcap[mc])
gmcap = gmcap[['date', 'global_mcap_logret']].drop_duplicates('date')
print(f"✅ Global market cap logret  |  {len(gmcap)} rows")

# Total stablecoin cap
stab_tot = pd.read_csv(TOTAL_STABLE_FILE)
stab_tot.columns = stab_tot.columns.str.strip()
date_c2 = find_col(stab_tot, ['date'])
cap_c2  = find_col(stab_tot, ['total_stable_cap', 'stable_cap', 'cap'])
stab_tot['date'] = pd.to_datetime(stab_tot[date_c2]).dt.date
stab_tot['stable_total_mcap_logret'] = safe_log_ret(
    np.log(stab_tot[cap_c2].replace(0, np.nan))
)
stab_tot = stab_tot[['date', 'stable_total_mcap_logret']].drop_duplicates('date')
print(f"✅ Total stablecoin cap logret  |  {len(stab_tot)} rows")

# Fear & Greed Index
fgi = pd.read_csv(FEAR_GREED_FILE)
fgi.columns = fgi.columns.str.strip()
ts_col = find_col(fgi, ['timestamp', 'date'])
fgi['date'] = pd.to_datetime(fgi[ts_col]).dt.date
fgi = fgi.rename(columns={
    find_col(fgi, ['value']): 'fear_greed_index',
    find_col(fgi, ['value_classification']): 'fear_greed_class',
})
fgi = fgi[['date', 'fear_greed_index', 'fear_greed_class']].drop_duplicates('date').sort_values('date')
print(f"✅ Fear & Greed Index  |  {len(fgi)} rows")

# =============================================================
# STEP 5 — MERGE ALL SOURCES
# =============================================================
print("\n" + "=" * 60)
print("STEP 5: Merging...")
print("=" * 60)

# Ensure uniform date type
for df in [btc_feat, eth_feat, gmcap, stab_tot, fgi]:
    df['date'] = pd.to_datetime(df['date']).dt.date

stable['date'] = pd.to_datetime(stable['date']).dt.date

panel = (stable
         .merge(btc_feat,  on='date', how='left')
         .merge(eth_feat,  on='date', how='left')
         .merge(gmcap,     on='date', how='left')
         .merge(stab_tot,  on='date', how='left')
         .merge(fgi,       on='date', how='left'))

panel = panel.sort_values(['coin', 'date']).reset_index(drop=True)

# Forward-fill Fear & Greed gaps (weekends etc.)
panel['fear_greed_index'] = panel.groupby('coin')['fear_greed_index'].ffill()
panel['fear_greed_class'] = panel.groupby('coin')['fear_greed_class'].ffill()

print(f"✅ Panel after merge: {panel.shape}")

# ---------- ensure sigma_dev_30d exists ----------
if 'sigma_dev_30d' not in panel.columns:
    if 'vol_30d' in panel.columns:
        panel['sigma_dev_30d'] = panel['vol_30d']
    elif 'Realized_Daily_Volatility' in panel.columns:
        panel['sigma_dev_30d'] = panel['Realized_Daily_Volatility']
    elif 'Realized_Daily_Volatility' in panel.columns:
        panel['sigma_dev_30d'] = panel['Realized_Daily_Volatility']
    else:
        raise KeyError("sigma_dev_30d not found and no fallback (vol_30d / Realized_Daily_Volatility).")
    
# =============================================================
# MINIMAL KEEP (drop feature bloat)
# =============================================================
needed = [c for c in KEEP_COLS if c in panel.columns]
panel = panel[needed].copy()
print(f"✅ Kept minimal columns: {len(panel.columns)}")

# dynamic label (keep if you want diagnostics / robustness)
if 'threshold_down' in panel.columns and 'threshold_up' in panel.columns and 'close' in panel.columns:
    panel['depeg'] = ((panel['close'] < panel['threshold_down']) | (panel['close'] > panel['threshold_up'])).astype(int)
else:
    panel['depeg'] = np.nan

# # =============================================================
# # STEP 6 — DEPEGGING LABELS
# # =============================================================
# print("\n" + "=" * 60)
# print("STEP 6: Depegging labels...")
# print("=" * 60)

# panel['sigma_dev_30d'] = (
#     panel.groupby('coin')['dev_abs']
#     .transform(lambda x: x.rolling(SIGMA_WIN, min_periods=MIN_PERD).std())
# )

# panel['eps_hybrid'] = (DELTA0
#                        + DELTA1 * panel['sigma_dev_30d']
#                        + DELTA2 * panel['illiq'])
# panel['eps_hybrid']      = panel['eps_hybrid'].clip(EPS_MIN, EPS_MAX)
# panel['threshold_down']  = 1 - panel['eps_hybrid']
# panel['threshold_up']    = 1 + panel['eps_hybrid']
# panel['depeg']           = (panel['dev_abs'] > panel['eps_hybrid']).astype(int)
# panel['depeg_static']    = ((panel['close'] < 0.99) | (panel['close'] > 1.01)).astype(int)

# print(f"✅ Dynamic depeg rate : {panel['depeg'].mean():.4f}")
# print(f"✅ Static  depeg rate : {panel['depeg_static'].mean():.4f}")

# =============================================================
# STEP 6: Static labels (from dev_abs)
# =============================================================

panel['depeg_static_005'] = (panel['dev_abs'] >= 0.005).astype(int)  # ±0.5%
panel['depeg_static_010'] = (panel['dev_abs'] >= 0.010).astype(int)  # ±1.0%
panel['depeg_static_015'] = (panel['dev_abs'] >= 0.015).astype(int)  # ±1.5%

# main label
panel['depeg_static'] = panel['depeg_static_010']

print(f"✅ Static depeg rate (±1.0%): {panel['depeg_static'].mean():.4f}")

# # =============================================================
# # STEP 7 — DUMMY & INTERACTIONS
# # =============================================================
# print("\n" + "=" * 60)
# print("STEP 7: Dummy & interaction terms...")
# print("=" * 60)

# panel['dummy'] = (~panel['coin'].isin(FIAT_BACKED)).astype(int)

# INTERACT_FEATURES = [
#     'Realized_Daily_Volatility',
#     'Price_Deviation_5d', 'Price_Deviation_30d',
#     'Downward_Price_Deviation_5d', 'Downward_Price_Deviation_30d',
#     'percent_change_24h', 'percent_change_7d', 'percent_change_30d',
#     'volume_percent_change_24h', 'volume_percent_change_7d', 'volume_percent_change_30d',
#     'market_cap_percent_change_24h', 'market_cap_percent_change_7d', 'market_cap_percent_change_30d',
#     'circulating_supply_percent_change_24h', 'circulating_supply_percent_change_7d',
#     'circulating_supply_percent_change_30d',
#     'total_supply_percent_change_24h', 'total_supply_percent_change_7d',
#     'total_supply_percent_change_30d',
#     'dev_abs', 'down_dev', 'vol_7d', 'vol_30d', 'log_volume', 'illiq',
# ]

# for feat in INTERACT_FEATURES:
#     if feat in panel.columns:
#         panel[f'{feat}_x_dummy'] = panel[feat] * panel['dummy']

# n_inter = sum(1 for f in INTERACT_FEATURES if f in panel.columns)
# print(f"✅ Created {n_inter} interaction terms")

# =============================================================
# STEP 7: Dummy (NO interaction terms in panel)
# =============================================================

panel['backing_type'] = panel['backing_type'].fillna('Unknown')

mask_unknown = panel['backing_type'].eq('Unknown')
panel.loc[mask_unknown, 'backing_type'] = (
    panel.loc[mask_unknown, 'coin'].map(FALLBACK_BACKING).fillna('Unknown')
)

# dummy = 1 for Crypto-backed, 0 for Fiat-backed
panel['dummy'] = (panel['backing_type'].eq('Crypto-backed')).astype(int)

unknown_coins = sorted(panel.loc[panel['backing_type'].eq('Unknown'), 'coin'].unique())
if unknown_coins:
    print("⚠️ Unknown backing_type coins:", unknown_coins)

# # =============================================================
# # STEP 8 — WINSORIZE + LAG t-1
# # =============================================================
# print("\n" + "=" * 60)
# print("STEP 8: Winsorization & t-1 lag...")
# print("=" * 60)

# WINSOR_COLS = [c for c in panel.columns
#                if 'percent_change' in c or 'logret' in c.lower()]
# for col in WINSOR_COLS:
#     if panel[col].notna().any():
#         panel[col] = winsorize(panel[col])
# print(f"✅ Winsorized {len(WINSOR_COLS)} columns")

# NO_LAG = {
#     'coin', 'date', 'backing_type', 'dummy',
#     'depeg', 'depeg_static',
#     'eps_hybrid', 'threshold_down', 'threshold_up',
#     'fear_greed_index', 'fear_greed_class',
# }

# LAG_COLS = [c for c in panel.columns
#             if c not in NO_LAG and not c.endswith('_x_dummy')]

# panel = panel.sort_values(['coin', 'date'])
# for col in LAG_COLS:
#     panel[col] = panel.groupby('coin')[col].shift(1)

# # Recompute interactions with lagged values
# for feat in INTERACT_FEATURES:
#     if feat in panel.columns:
#         panel[f'{feat}_x_dummy'] = panel[feat] * panel['dummy']

# print(f"✅ Lagged {len(LAG_COLS)} features")

# =============================================================
# STEP 8: Winsorization (selected) & lags (NO overwrite)
# =============================================================

# --- winsorize only numeric cols you actually keep ---
WINSOR_COLS = [
    'dev_abs','sigma_dev_30d','log_volume','illiq',
    'circulating_supply_percent_change_7d',
    'BTC_Realized_Daily_Volatility','ETH_percent_change_24h',
    'global_mcap_logret','fear_greed_index'
]
WINSOR_COLS = [c for c in WINSOR_COLS if c in panel.columns]

for c in WINSOR_COLS:
    lo = panel[c].quantile(0.01)
    hi = panel[c].quantile(0.99)
    panel[c] = panel[c].clip(lo, hi)

print(f"✅ Winsorized {len(WINSOR_COLS)} columns")

# --- create lag columns (do NOT overwrite originals) ---
panel = panel.sort_values(['coin','date'])
for v in LAG_TARGETS:
    if v in panel.columns:
        panel[f'{v}_lag1'] = panel.groupby('coin')[v].shift(1)

print(f"✅ Created lag1 for {len([v for v in LAG_TARGETS if v in panel.columns])} variables")

# =============================================================
# STEP 9 — FILTER TO STUDY PERIOD
# =============================================================
print("\n" + "=" * 60)
print("STEP 9: Study period filter...")
print("=" * 60)

panel['date'] = pd.to_datetime(panel['date'])
panel = panel[
    (panel['date'] >= pd.Timestamp(START_DATE)) &
    (panel['date'] <= pd.Timestamp(END_DATE))
].copy()
panel['date'] = panel['date'].dt.strftime('%Y-%m-%d')

print(f"✅ {START_DATE} → {END_DATE}")
print(f"✅ Final panel : {panel.shape[0]:,} rows | {panel.shape[1]} columns")

# =============================================================
# STEP 10 — SAVE & DIAGNOSTICS
# =============================================================
print("\n" + "=" * 60)
print("STEP 10: Save & diagnostics...")
print("=" * 60)

panel.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Saved → {OUTPUT_FILE}")

print("\n📊 Depeg rate by coin:")
print(panel.groupby('coin')['depeg'].mean().round(4).sort_values(ascending=False))

print("\n📊 Depeg rate by backing type (dummy):")
by_type = panel.groupby('dummy')['depeg'].mean()
print(f"   Fiat-backed   (0): {by_type.get(0, np.nan):.4f}")
print(f"   Crypto-backed (1): {by_type.get(1, np.nan):.4f}")

print("\n📊 Label crosstab (static vs dynamic):")
print(pd.crosstab(panel['depeg_static'], panel['depeg'],
                  rownames=['static'], colnames=['dynamic']))

miss = panel.isna().mean().sort_values(ascending=False)
high = miss[miss > 0.1]
if not high.empty:
    print(f"\n⚠️  Columns >10% missing:\n{high.round(3)}")
else:
    print("\n✅ No column >10% missing")

print("\n📊 Feature count summary:")
print(f"   Volatility (RDV + deviations)  : {len([c for c in panel.columns if 'Volatility' in c or 'Deviation' in c])}")
print(f"   Price % changes (stable)        : {len([c for c in panel.columns if 'percent_change' in c and not c.startswith(('BTC','ETH')) and 'volume' not in c and 'x_dummy' not in c])}")
print(f"   Volume % changes (stable)       : {len([c for c in panel.columns if 'volume_percent' in c and not c.startswith(('BTC','ETH')) and 'x_dummy' not in c])}")
print(f"   Market cap % changes            : {len([c for c in panel.columns if 'market_cap_percent' in c and 'x_dummy' not in c])}")
print(f"   Supply % changes                : {len([c for c in panel.columns if 'supply_percent' in c and 'x_dummy' not in c])}")
print(f"   BTC/ETH spillovers              : {len([c for c in panel.columns if c.startswith(('BTC_','ETH_'))])}")
print(f"   Macro / sentiment               : {len([c for c in panel.columns if c in ['global_mcap_logret','stable_total_mcap_logret','fear_greed_index','fear_greed_class']])}")
print(f"   Interaction terms (_x_dummy)    : {len([c for c in panel.columns if '_x_dummy' in c])}")
print(f"   {'─'*40}")
print(f"   TOTAL columns                   : {panel.shape[1]}")

print("\n" + "=" * 60)
print("✅  FEATURE ENGINEERING COMPLETE")
print(f"🚀  Next: run model with PANEL_FILE = r\"{OUTPUT_FILE}\"")
print("=" * 60)

g = panel[panel['coin']=='GHO'].copy()

# ensure datetime
g['date'] = pd.to_datetime(g['date'], errors='coerce')

g = g.sort_values('date')
print("GHO n_rows:", len(g), "date min/max:", g['date'].min(), g['date'].max())
print("GHO missing days (diff distribution):")
print(g['date'].diff().dt.days.value_counts(dropna=False).head(10))
#