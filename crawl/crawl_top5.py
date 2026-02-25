# import yfinance as yf
# import pandas as pd
# from datetime import datetime

# # ==============================================================================
# # 1. CẤU HÌNH (CONFIGURATION)
# # ==============================================================================

# # Khoảng thời gian (Thoải mái lấy 2 năm, 5 năm...)
# START_DATE = "2022-01-01"
# END_DATE   = "2024-01-27"

# # Danh sách TOP 5 Coin (Theo ký hiệu của Yahoo Finance)
# # Lưu ý: Yahoo dùng đuôi "-USD" (Ví dụ: BTC-USD, ETH-USD)
# TOP_COINS = [
#     "BTC-USD",  # Bitcoin
#     "ETH-USD",  # Ethereum
#     "BNB-USD",  # Binance Coin
#     "SOL-USD",  # Solana
#     "XRP-USD"   # XRP
# ]

# OUTPUT_FILENAME = "crypto_history_yfinance.csv"

# # ==============================================================================
# # 2. HÀM CRAWL DATA
# # ==============================================================================
# def get_crypto_history(symbol, start, end):
#     """
#     Lấy dữ liệu lịch sử từ Yahoo Finance
#     """
#     print(f"[INFO] Đang tải dữ liệu: {symbol}...")
    
#     try:
#         # Tải dữ liệu
#         df = yf.download(symbol, start=start, end=end, progress=False)
        
#         if df.empty:
#             print(f"[WARNING] Không có dữ liệu cho {symbol}")
#             return None
            
#         # --- XỬ LÝ DỮ LIỆU ---
        
#         # 1. Reset index để đưa cột Date (đang là index) thành cột bình thường
#         df = df.reset_index()
        
#         # 2. Yahoo trả về các cột: Date, Open, High, Low, Close, Adj Close, Volume
#         # Chúng ta chỉ lấy các cột cần thiết
#         df = df[['Date', 'Close', 'Volume']]
        
#         # 3. Đổi tên cột cho giống format cũ (để bạn dễ dùng)
#         df.columns = ['date', 'price', 'volume']
        
#         # 4. Thêm cột Symbol để phân biệt
#         df['symbol'] = symbol.replace("-USD", "") # Bỏ đuôi -USD cho gọn (BTC-USD -> BTC)
        
#         # 5. Format ngày tháng (chỉ lấy phần ngày, bỏ giờ)
#         df['date'] = df['date'].dt.date
        
#         return df
        
#     except Exception as e:
#         print(f"[ERROR] Lỗi khi tải {symbol}: {e}")
#         return None

# # ==============================================================================
# # 3. MAIN
# # ==============================================================================
# def main():
#     print(f"--- BẮT ĐẦU CRAWL DATA ({START_DATE} đến {END_DATE}) ---\n")
    
#     all_data = []
    
#     for coin in TOP_COINS:
#         df_coin = get_crypto_history(coin, START_DATE, END_DATE)
        
#         if df_coin is not None:
#             all_data.append(df_coin)
#             print(f"[SUCCESS] Đã xong {coin}. Số dòng: {len(df_coin)}")
    
#     # Gộp và Xuất file
#     if all_data:
#         final_df = pd.concat(all_data, ignore_index=True)
        
#         # Sắp xếp lại cột: date, symbol, price, volume
#         final_df = final_df[['date', 'symbol', 'price', 'volume']]
        
#         # Format hiển thị số thực (không dùng e+09)
#         pd.set_option('display.float_format', lambda x: '%.2f' % x)
        
#         print("\n--- KẾT QUẢ MẪU ---")
#         print(final_df.head())
#         print(f"\nTổng số dòng dữ liệu: {len(final_df)}")
        
#         final_df.to_csv(OUTPUT_FILENAME, index=False)
#         print(f"[DONE] File đã được lưu tại: {OUTPUT_FILENAME}")
#     else:
#         print("[FAIL] Không lấy được dữ liệu nào.")

# if __name__ == "__main__":
#     main()


import yfinance as yf
import pandas as pd

START = "2024-01-01"
END   = "2026-02-01"

tickers = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD"
}

rows = []

for sym, tk in tickers.items():
    df = yf.download(tk, start=START, end=END, interval="1d", progress=False)
    df = df.reset_index()
    df["symbol"] = sym
    df = df[["Date", "symbol", "Close", "Volume"]]
    df.columns = ["date", "symbol", "price", "volume"]
    rows.append(df)

btc_eth = pd.concat(rows, ignore_index=True)

btc_eth.to_csv(
    r"D:/SCHOOL/HK5 (25-26)/GOI_2/mid_term/data/crypto_history_yfinance_clean.csv",
    index=False
)

print(btc_eth.dtypes)
print(btc_eth.groupby("symbol")["date"].agg(["min","max","count"]))
