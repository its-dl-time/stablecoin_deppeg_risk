import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime
import os

# ==============================================================================
# 1. CẤU HÌNH (CONFIGURATION)
# ==============================================================================

API_URL = "https://api.alternative.me/fng/?limit=0"
OUTPUT_CSV_NAME = "crypto_fear_and_greed_index.csv"
OUTPUT_IMG_NAME = "fear_and_greed_chart.png"
FIG_SIZE = (14, 7)

# ==============================================================================
# 2. HÀM CRAWL DATA
# ==============================================================================
def fetch_fear_and_greed_data(url):
    print(f"[INFO] Đang gọi API: {url}...")
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if 'data' not in data:
            raise ValueError("API không trả về trường 'data'.")
            
        print(f"[SUCCESS] Đã tải về {len(data['data'])} bản ghi.")
        return data['data']
        
    except Exception as e:
        print(f"[ERROR] Lỗi: {e}")
        return None

# ==============================================================================
# 3. HÀM TIỀN XỬ LÝ (PREPROCESSING) - ĐÃ SỬA LỖI
# ==============================================================================
def process_data(raw_data):
    """
    Chuyển đổi dữ liệu JSON thô sang Pandas DataFrame và làm sạch.
    """
    print("[INFO] Đang xử lý dữ liệu...")
    
    df = pd.DataFrame(raw_data)
    
    # --- FIX LỖI Ở ĐÂY ---
    # 1. Chuyển cột timestamp từ String -> Số (Integer) trước
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    
    # 2. Sau đó mới chuyển từ Số (Unix timestamp) -> Datetime object
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    
    # 3. Chuyển cột value sang số nguyên
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    
    # 4. Sắp xếp lại theo thời gian (cũ -> mới)
    df = df.sort_values(by='timestamp', ascending=True).reset_index(drop=True)
    
    return df

# ==============================================================================
# 4. TRỰC QUAN HÓA (VISUALIZATION)
# ==============================================================================
def visualize_data(df, output_img):
    print("[INFO] Đang vẽ biểu đồ...")
    
    try:
        sns.set_theme(style="darkgrid")
        plt.figure(figsize=FIG_SIZE)

        plt.plot(df['timestamp'], df['value'], label='Fear & Greed Index', color='#333333', linewidth=1)

        # Tô màu nền
        plt.axhspan(75, 100, facecolor='green', alpha=0.15, label='Extreme Greed')
        plt.axhspan(50, 75, facecolor='lightgreen', alpha=0.15, label='Greed')
        plt.axhspan(25, 50, facecolor='orange', alpha=0.15, label='Fear')
        plt.axhspan(0, 25, facecolor='red', alpha=0.15, label='Extreme Fear')

        plt.title('Crypto Fear & Greed Index History', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Index Value', fontsize=12)
        plt.ylim(0, 100)
        
        # Định dạng trục ngày tháng
        plt.gca().xaxis.set_major_locator(mdates.YearLocator())
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        
        plt.legend(loc='upper left')
        plt.tight_layout()

        plt.savefig(output_img)
        print(f"[SUCCESS] Đã lưu biểu đồ tại: {output_img}")
        plt.close()
    except Exception as e:
        print(f"[ERROR] Lỗi khi vẽ biểu đồ: {e}")

# ==============================================================================
# 5. MAIN
# ==============================================================================
def main():
    raw_data = fetch_fear_and_greed_data(API_URL)
    
    if raw_data:
        try:
            df = process_data(raw_data)
            
            print("\n--- Dữ liệu mẫu (5 dòng đầu) ---")
            print(df.head())
            print("-" * 30)

            df.to_csv(OUTPUT_CSV_NAME, index=False, encoding='utf-8')
            print(f"[SUCCESS] Đã xuất file CSV: {OUTPUT_CSV_NAME}")
            
            visualize_data(df, OUTPUT_IMG_NAME)
            print("\n[DONE] Hoàn tất quá trình.")
            
        except Exception as e:
            print(f"[ERROR] Lỗi trong quá trình xử lý: {e}")
            # In chi tiết lỗi để debug nếu cần
            import traceback
            traceback.print_exc()
    else:
        print("[FAIL] Không thể lấy dữ liệu.")

if __name__ == "__main__":
    main()
    