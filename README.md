# Stablecoin Depeg Risk Analysis

An academic Python project for studying deviations of USD-pegged stablecoins from their $1 target. The repository contains a processed daily panel, feature-engineering scripts, and binomial logistic-regression specifications for inference and basic out-of-sample evaluation.

The analysis covers **1 January 2024 to 31 December 2025**. It is research code, not a live risk-monitoring or trading system.

## Contents

- [Research scope](#research-scope)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Methodology](#methodology)
- [Data sources and reproducibility](#data-sources-and-reproducibility)
- [Limitations](#limitations)

## Research scope

The project asks how often the selected stablecoins deviate from their USD peg, which observed variables are associated with depeg events, and how a simple logistic model performs on a later time period.

The panel includes eight coins: Dai, First Digital USD, GHO, Liquity USD, PayPal USD, Tether USDt, USDC, and crvUSD. In the main specification, `depeg_static` is 1 when the absolute deviation of the daily closing price from $1 is **at least $0.01** (±1%) and 0 otherwise. The panel script also creates ±0.5% and ±1.5% static labels. Its dynamic-label code is currently inactive or yields a missing `depeg` column in the output; the regression script uses `depeg_static`.

## Repository layout

```text
.
├── crawl/                Data-collection and source-preparation scripts
├── data/                 Committed market, sentiment, and processed panel CSVs
│   └── processed/
│       └── stablecoin_panel_full_features.csv
├── model/
│   ├── panel_2.py        Feature engineering and panel construction
│   └── simple_model.py   Logistic specifications and Excel export
├── requirements.txt      Main Python dependencies
└── README.md
```

The `crawl/lấy dữ liệu stable coin.1/` directory contains historical source CSVs, a master stablecoin CSV, and a separate collection script. The repository does **not** contain the `data/processed/stablecoin_panel_mvp.csv` file referenced by `model/panel_2.py`. Other models and result directories mentioned in earlier documentation are not present on the current `main` branch.

## Getting started

### Prerequisites

- Python with the packages in [`requirements.txt`](requirements.txt).
- The committed processed panel if you want to run the regression without rebuilding the data.
- A local working directory where you can write the Excel results.

From the repository root:

```bash
python -m venv .venv
# Activate .venv using your shell's usual command.
python -m pip install -r requirements.txt
```

### Run the models from the committed panel

1. Open [`model/simple_model.py`](model/simple_model.py).
2. Change `PANEL_FILE` to the absolute path of `data/processed/stablecoin_panel_full_features.csv` in your clone.
3. Change `OUT_FILE` to a writable `.xlsx` path, such as `<repository>/model/simple_logit_results.xlsx`.
4. From the repository root, run:

```bash
python model/simple_model.py
```

The script currently contains author-specific Windows paths, so it will not find the committed panel unchanged on another computer. Its Excel output is ignored by Git. A successful run writes three worksheets: `Coefficients`, `Summary`, and `VIF`.

### Rebuild the feature panel

[`model/panel_2.py`](model/panel_2.py) combines a base stablecoin panel with the committed BTC/ETH, global crypto market-cap, total stablecoin-cap, and Fear & Greed CSVs. Before running it, update `MASTER_FILE`, the four other input paths, and `OUTPUT_FILE` in the script to paths in your clone:

```bash
python model/panel_2.py
```

This step requires `data/processed/stablecoin_panel_mvp.csv`, which is **not committed**. The historical CSVs and the separate master file under `crawl/lấy dữ liệu stable coin.1/data/processed/` are present, but the repository does not include a documented, ready-to-run conversion from that master file to the exact `stablecoin_panel_mvp.csv` schema. Use the committed full-feature panel for the reproducible modeling entry point until the missing preprocessing step is supplied.

## Methodology

### Feature construction

The panel script derives coin-level price deviation, rolling volatility, volume and supply proxies; adds BTC/ETH market measures; and merges broader market capitalization and sentiment series. It winsorizes selected features and creates one-day lags for several variables. The main label is the contemporaneous ±1% closing-price rule.

### Models and evaluation

[`model/simple_model.py`](model/simple_model.py) defines five specifications: baseline, interaction, extended, `dynamic_fixed`, and static full. Despite its name, `dynamic_fixed` is fitted against the **static** ±1% label. The script uses a statsmodels binomial GLM, attempts coin-clustered standard errors, and falls back to HC1 standard errors if that fit fails. It reports coefficients, p-values, McFadden pseudo-R², VIF, precision, recall, F1, and ROC-AUC when the test labels contain both classes.

| Period | Use |
| --- | --- |
| 2024-01-01 to 2024-12-31 | Model fitting and selection of the F1 classification cutoff |
| 2025-01-01 to 2025-12-31 | Out-of-sample classification metrics |

Continuous variables used for the interaction models are centered using **training-period** means. Each specification drops rows with missing values in its selected variables, so model sample sizes may differ. The classification cutoff is chosen on the training set from a grid between 0.001 and 0.10, then applied to the test set.

## Data sources and reproducibility

The committed CSVs and collection scripts cover several sources:

| Repository path | Role |
| --- | --- |
| [`crawl/lấy dữ liệu stable coin.1/data/`](crawl/lấy%20dữ%20liệu%20stable%20coin.1/data/) | Historical stablecoin CSVs and an assembled source table |
| [`data/crypto_history_yfinance_clean.csv`](data/crypto_history_yfinance_clean.csv) | BTC/ETH market series |
| [`data/global_crypto_market_cap_daily_2024_2026.csv`](data/global_crypto_market_cap_daily_2024_2026.csv) | Global crypto market capitalization |
| [`data/defillama_total_stablecoin_cap.csv`](data/defillama_total_stablecoin_cap.csv) | Total stablecoin capitalization |
| [`data/crypto_fear_and_greed_index.csv`](data/crypto_fear_and_greed_index.csv) | Fear & Greed Index |
| [`data/processed/stablecoin_panel_full_features.csv`](data/processed/stablecoin_panel_full_features.csv) | Panel consumed by the model script |

The collection scripts refer to external APIs or local source files and some use fixed local paths. Their outputs depend on provider availability and retrieval dates. The committed panel is therefore the clearest starting point for repeating the modeling stage; reconstructing the full data lineage requires the missing base-panel step and path configuration.

## Limitations

- **Class imbalance:** depeg events can be sparse and some coins may have no positive events in a sample period. F1 and threshold-dependent metrics need interpretation alongside class counts.
- **Incomplete cases:** each model removes rows missing one of its selected variables. Compare effective sample sizes before comparing specifications.
- **Interpretation:** associations in this observational panel do not establish causal effects. The static label is computed from the closing price, so specifications containing closely related price-deviation variables require special care when interpreted as forecasts.
- **Unfinished dynamic threshold:** the currently used target is static. The script does not deliver a validated dynamic-threshold evaluation.
- **Portability:** hard-coded Windows paths and the uncommitted MVP panel prevent an unchanged end-to-end rebuild on a new machine.

This repository is intended for academic analysis and demonstration. Check model assumptions, data provenance, and out-of-sample behavior before applying its outputs to any real financial decision.
