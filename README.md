# Stablecoin Depeg Risk Analysis

```1. Tổng quan dự án
Mục tiêu

Dự án này xây dựng một pipeline dữ liệu và mô hình kinh tế lượng cơ bản để phân tích và dự báo rủi ro de-peg của stablecoin (mất neo quanh 1 USD).
Dự án inspired từ một paper tổng quan thực nghiệm và xây dựng mô hình dự báo de-peg, nhưng phạm vi hiện tại được tối giản để phục vụ báo cáo học phần Kinh tế lượng.

Bài toán (Research Question)

Stablecoins có rủi ro de-peg như thế nào trong giai đoạn 01/01/2024–31/12/2025?

Những biến nào có liên quan đến xác suất de-peg (inference)?

Mô hình logistic đơn giản có thể dự báo de-peg ở mức cơ bản hay không?

Đối tượng stablecoin (hiện dùng)

Danh sách coin đang có trong dataset (8 coins):

Dai, First Digital USD, GHO, Liquity USD, PayPal USD, Tether USDt, USDC, crvUSD

Ghi chú: tỷ lệ de-peg theo coin khác nhau; một số coin có de-peg = 0 trong sample.


## Project Structure

```
.
├── data/                          # Data files
│   ├── processed/                 # Cleaned & feature engineered data
│   │   ├── stablecoin_panel_full_features.csv    (main dataset)
│   │   └── stablecoin_panel_mvp.csv             (MVP version)
│   ├── raw/                       # Raw data from CoinMarketCap, CoinGecko, etc.
│   ├── CoinGecko-GlobalCryptoMktCap-*.csv
│   ├── crypto_history_yfinance_clean.csv
│   ├── defillama_total_stablecoin_cap.csv
│   └── crypto_fear_and_greed_index.csv
├── model/                         # Regression and prediction models
│   ├── simple_model.py            # Main logistic regression benchmarks
│   ├── panel_2.py                 # Panel data models with fixed effects
│   ├── model.py                   # Additional models
│   ├── model_2.py                 # Extended specifications
│   ├── pool_logit_reg.py          # Pooled logit regression
│   ├── results_*/                 # Output tables and diagnostics
│   └── *.xlsx                     # Excel outputs
├── eda/                           # Exploratory data analysis
│   └── marketcap.py
├── crawl/                         # Data collection scripts
│   ├── crawl.py
│   ├── crawl_market_cap.py
│   ├── crawl_top5.py
│   └── lấy dữ liệu stable coin/   # Coin-specific data collection
├── .gitignore
├── README.md                      # This file
└── requirements.txt               # Python dependencies
```
2. Dữ liệu và nguồn dữ liệu
Nguồn dữ liệu (theo từng loại)

Stablecoin market data: CoinGecko

Một phần dữ liệu thị trường bổ sung: Yahoo Finance (yfinance)

Một phần dữ liệu bổ sung: CoinMarketCap (CMC)

Một phần dữ liệu on-chain / market cap tổng: DefiLlama

Lưu ý: mỗi nhóm biến dùng một nguồn khác nhau; do đó cần đặc biệt chú ý missing và khả năng lệch định nghĩa giữa nguồn.

Thời gian nghiên cứu

01/01/2024 – 31/12/2025

3. Định nghĩa label de-peg
Label hiện tại (main)

Static threshold (chưa dùng dynamic threshold):

depeg_static = 1 nếu stablecoin lệch khỏi 1 USD vượt ngưỡng static (±1% theo thiết kế pipeline hiện tại)

0 nếu không

Hiện tại dự án chưa mở rộng sang dynamic threshold.

4. Feature set (nhóm biến chính)

Dự án xây dựng panel feature theo 4 nhóm chính:

Stablecoin-level features

deviation khỏi peg (ví dụ: dev_abs)

volatility lịch sử (ví dụ: sigma_dev_30d)

liquidity proxies (ví dụ: log_volume, illiq)

supply shock (ví dụ: circulating_supply_percent_change_7d)

Spillover từ thị trường crypto lớn

biến động BTC/ETH (ví dụ: BTC_Realized_Daily_Volatility, ETH_percent_change_24h)

Macro / Market-wide

global_mcap_logret

Sentiment

fear_greed_index

5. Mô hình hiện tại
Model đang dùng

Logistic regression (statsmodels GLM Binomial)

Có sử dụng các metric từ sklearn để đánh giá dự báo (F1/precision/recall/ROC-AUC)

Mục tiêu chính (theo yêu cầu học phần)

Inference: xem dấu, độ lớn, ý nghĩa thống kê của hệ số (và độ ổn định qua đặc tả)

Prediction: báo cáo thêm các metric để tham khảo (không phải mục tiêu tối ưu chính)

6. Cấu trúc pipeline và vai trò từng file
6.1 panel_2.py — Data pipeline (build panel)

Vai trò

Tổng hợp dữ liệu từ nhiều nguồn

Tạo features theo coin-date

Tạo label depeg_static

Xuất file panel đã xử lý

Input

Dữ liệu thô lấy từ các nguồn (CoinGecko / yfinance / CMC / DefiLlama)

Output

stablecoin_panel_full_features.csv (processed panel dataset)

Lưu ý quan trọng

Có thể xuất hiện missing do nguồn dữ liệu khác nhau

Một số biến có NA nhiều → khi modeling sẽ bị dropna làm giảm sample

Dummy/backing_type cần mapping rõ (nếu có unknown)

6.2 simple_model.py — Logistic models + export

Vai trò

Đọc processed panel

Split train/test theo thời gian:

Train: 2024

Test: 2025

Chạy nhiều đặc tả logit (baseline / interaction / extended / dynamic-fixed / full)

Tính VIF cho từng model

Export kết quả ra Excel

Input

stablecoin_panel_full_features.csv

Output

Excel kết quả:

simple_logit_results.xlsx

gồm các sheet chính:

Coefficients: hệ số + SE + z-stat + p-value theo model

Summary: pseudo R² + F1/precision/recall/ROC-AUC theo model

VIF: kiểm tra đa cộng tuyến theo model

7. Cách chạy
7.1 Nếu đã có sẵn processed dataset

Chạy trực tiếp model:

python simple_model.py
7.2 Nếu muốn rebuild panel từ đầu

Chạy:

python panel_2.py
python simple_model.py
8. Tham số và cấu hình quan trọng
Trong simple_model.py

PANEL_FILE: đường dẫn tới stablecoin_panel_full_features.csv

OUT_FILE: đường dẫn output Excel

TRAIN_START/TRAIN_END, TEST_START/TEST_END: khoảng train/test

Danh sách biến theo model:

X_BASELINE, X_INTERACTION, X_EXTENDED, X_DYNAMIC_FIXED, X_STATIC_FULL

9. Hạn chế hiện tại

Class imbalance

De-peg là sự kiện hiếm → các metric như F1 có thể “kém” nếu dùng threshold mặc định 0.5

Missing data & dropna

Nguồn dữ liệu khác nhau → nhiều NA

dropna() theo model làm giảm mẫu, có thể làm kết quả không ổn định

Chưa có dynamic threshold

Hiện tại chỉ dùng static; chưa kiểm tra robustness theo dynamic threshold như paper gợi ý

10. Hướng phát triển (Roadmap)

Các hướng mở rộng dự kiến:

Random Forest / XGBoost

triển khai mô hình ML để so sánh performance với logit

Lag structure

tạo biến trễ (t−1, t−7) cho các X để cải thiện inference và giảm contemporaneous bias

Threshold tuning

tuning classification cutoff (theo prevalence hoặc tối ưu F1 trên train)

hoặc test alternative static thresholds (±0.5%, ±1.5%) làm robustness

Dynamic threshold

mở rộng label theo dynamic threshold (volume-adjusted) theo hướng paper gợi ý

## Notes

- **Centering**: Continuous variables centered using train mean (prevents data leakage)
- **Cluster SE**: Standard errors clustered at coin level to account for within-coin correlation
- **Missing data**: Rows with missing values dropped before regression
- **Data sources**: CoinMarketCap, CoinGecko, Binance, Yahoo Finance, LlamaRisk

## Author

Quyền.

## License

Educational use only

