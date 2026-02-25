import requests
import pandas as pd
from datetime import datetime
import time

# ==============================================================================
# 1. CẤU HÌNH (CONFIGURATION)
# ==============================================================================
START_DATE = "2024-01-01"
END_DATE   = "2026-01-01"

OUTPUT_FILENAME = "defillama_total_stablecoin_cap.csv"
API_URL = "https://stablecoins.llama.fi/stablecoincharts/all"

# ==============================================================================
# 2. HÀM CRAWL & XỬ LÝ
# ==============================================================================
def get_total_stablecoin_cap():
    print(f"[INFO] Đang gọi API DefiLlama: {API_URL} ...")
    
    try:
        # Gọi API (DefiLlama không cần Header giả lập User-Agent, nhưng thêm vào cho chắc)
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(API_URL, headers=headers, timeout=20)
        
        if response.status_code == 200:
            data = response.json()
            
            # DefiLlama trả về list of dicts: [{'date': 1609459200, 'totalCirculating': ...}, ...]
            if not data:
                print("[WARNING] API trả về dữ liệu rỗng.")
                return None
                
            # --- CHUYỂN VÀO DATAFRAME ---
            df = pd.DataFrame(data)
            
            # Chúng ta chỉ quan tâm 2 cột:
            # - date: Thời gian (Unix timestamp giây)
            # - totalCirculatingUSD: Tổng vốn hóa (USD)
            cols_needed = ['date', 'totalCirculatingUSD']
            
            # Kiểm tra xem cột có tồn tại không (đề phòng API đổi key)
            if not all(col in df.columns for col in cols_needed):
                print(f"[ERROR] Thiếu cột dữ liệu. Các cột hiện có: {df.columns}")
                return None
            
            df = df[cols_needed].copy()

            # --- [FIX 1] TRÍCH XUẤT GIÁ TRỊ TỪ DICTIONARY ---
            # API trả về dạng {'peggedUSD': 123456}, cần lấy giá trị số ra
            df['totalCirculatingUSD'] = df['totalCirculatingUSD'].apply(
                lambda x: x.get('peggedUSD') if isinstance(x, dict) else x
            )
            
            # --- [FIX 2] XỬ LÝ THỜI GIAN ---
            # Chuyển string sang int (hoặc float) trước khi đổi sang Datetime
            df['Date'] = pd.to_datetime(df['date'].astype(float), unit='s').dt.date
            
            # --- LỌC THEO NGÀY YÊU CẦU ---
            start_dt = pd.to_datetime(START_DATE).date()
            end_dt = pd.to_datetime(END_DATE).date()
            
            df = df[(df['Date'] >= start_dt) & (df['Date'] <= end_dt)]
            
            # --- ĐỔI TÊN CỘT CHO ĐẸP ---
            # Biến này đại diện cho "Sức mua của toàn thị trường Stablecoin"
            df.rename(columns={'totalCirculatingUSD': 'Total_Stable_Cap'}, inplace=True)
            
            # Chỉ giữ lại Date và Value
            df = df[['Date', 'Total_Stable_Cap']]
            
            # Sắp xếp theo ngày
            df = df.sort_values(by='Date')
            
            return df
            
        else:
            print(f"[ERROR] Lỗi HTTP {response.status_code}: {response.text}")
            return None
            
    except Exception as e:
        print(f"[ERROR] Ngoại lệ xảy ra: {e}")
        return None

# ==============================================================================
# 3. MAIN
# ==============================================================================
def main():
    df = get_total_stablecoin_cap()
    
    if df is not None:
        # Hiển thị mẫu
        print("\n--- KẾT QUẢ MẪU (5 dòng đầu) ---")
        pd.set_option('display.float_format', lambda x: '%.2f' % x) # Format số không hiển thị dạng e+11
        print(df.head())
        
        print("\n--- KẾT QUẢ MẪU (5 dòng cuối) ---")
        print(df.tail())
        
        # Lưu file
        df.to_csv(OUTPUT_FILENAME, index=False)
        print(f"\n[SUCCESS] Đã lưu dữ liệu vào file: {OUTPUT_FILENAME}")
        print(f"Tổng số dòng: {len(df)}")
    else:
        print("[FAIL] Không lấy được dữ liệu.")

if __name__ == "__main__":
    main()