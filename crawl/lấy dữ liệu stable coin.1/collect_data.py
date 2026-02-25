import pandas as pd
import numpy as np
import os
import glob

# --- CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU MỚI ---
# Sử dụng r"..." (raw string) để xử lý đường dẫn Windows có dấu và ký tự đặc biệt
SOURCE_DIR = r"D:\SCHOOL\HK5 (25-26)\GOI_2\lấy dữ liệu stable coin.1\data"

def setup_env():
    """Tạo thư mục 'processed' bên trong đường dẫn nguồn"""
    processed_path = os.path.join(SOURCE_DIR, 'processed')
    if not os.path.exists(processed_path):
        os.makedirs(processed_path)
        print(f"--- Đã chuẩn bị thư mục: {processed_path} ---")

def process_stablecoin_research():
    setup_env()
    
    # Cập nhật đường dẫn tìm file CSV theo SOURCE_DIR
    path_pattern = os.path.join(SOURCE_DIR, '*.csv')
    raw_files = glob.glob(path_pattern)
    
    if not raw_files:
        print(f"Lỗi: Không tìm thấy file CSV nào trong '{SOURCE_DIR}'!")
        return

    all_data = []
    data_summary = [] # Lưu thông tin kiểm tra để in bảng cuối cùng
    
    # Cấu hình mốc thời gian yêu cầu
    start_date = pd.to_datetime('2024-01-01').date()
    end_date = pd.to_datetime('2026-01-01').date()
    # Tính số ngày dự kiến (Expected Days)
    expected_days = (end_date - start_date).days + 1

    fiat_keywords = ['Tether', 'USDC', 'PayPal', 'First Digital']

    print(f"Bắt đầu xử lý {len(raw_files)} file. Mục tiêu: {expected_days} ngày/file.")

    for file_path in raw_files:
        file_name = os.path.basename(file_path)
        coin_id = file_name.split('_')[0]
        
        try:
            df = pd.read_csv(file_path, sep=';', quotechar='"')
            cols_needed = ['timeClose', 'close', 'marketCap', 'volume', 'circulatingSupply']
            
            # Kiểm tra xem file có đủ cột không trước khi xử lý
            if not all(col in df.columns for col in cols_needed):
                print(f" -> Bỏ qua {file_name}: Thiếu cột dữ liệu.")
                continue

            df = df[cols_needed].copy()
            df.columns = ['Date', 'Price', 'Market_Cap', 'Volume', 'Supply']
            
            # Chuyển đổi ngày
            df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None).dt.date
            
            # --- BƯỚC KIỂM TRA TRƯỚC KHI LÀM SẠCH ---
            # Lọc trong khoảng thời gian mục tiêu
            df_in_range = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
            actual_days_raw = df_in_range['Date'].nunique()
            
            # Xử lý trường hợp không có dữ liệu trong khoảng thời gian
            if actual_days_raw == 0:
                print(f" -> {coin_id}: Không có dữ liệu trong khoảng thời gian yêu cầu.")
                continue

            first_day = df_in_range['Date'].min()
            last_day = df_in_range['Date'].max()
            
            # --- LÀM SẠCH VÀ ĐIỀN ĐẦY ---
            df_in_range = df_in_range.drop_duplicates(subset=['Date'])
            df_in_range.set_index('Date', inplace=True)
            df_in_range = df_in_range.sort_index()
            
            full_range = pd.date_range(start=start_date, end=end_date, freq='D').date
            df_filled = df_in_range.reindex(full_range).ffill() # Forward fill
            df_filled.index.name = 'Date'

            # Ghi nhận trạng thái dữ liệu
            status = "Đủ" if actual_days_raw >= expected_days else "Thiếu"
            coverage = (actual_days_raw / expected_days) * 100
            
            data_summary.append({
                'Coin': coin_id,
                'Start': first_day,
                'End': last_day,
                'Raw_Days': actual_days_raw,
                'Coverage_%': round(coverage, 2),
                'Status': status
            })

            # --- PHÂN LOẠI & TÍNH TOÁN ---
            df_filled['Coin'] = coin_id
            df_filled['Category'] = 'Fiat-backed' if any(key in file_name for key in fiat_keywords) else 'Crypto-backed'
            df_filled['Log_Return'] = np.log(df_filled['Price'] / df_filled['Price'].shift(1))
            df_filled['Volatility_30d'] = df_filled['Log_Return'].rolling(window=30).std()
            df_filled['Peg_Deviation'] = np.abs(df_filled['Price'] - 1.0)

            all_data.append(df_filled.reset_index())
            print(f" -> {coin_id}: Đã xử lý xong.")

        except Exception as e:
            print(f" -> Lỗi tại file {file_name}: {e}")

    # --- IN BẢNG KIỂM TRA TÍNH ĐẦY ĐỦ ---
    print("\n" + "="*80)
    print(f"{'BẢNG KIỂM TRA ĐỘ PHỦ DỮ LIỆU (Mục tiêu: ' + str(expected_days) + ' ngày)':^80}")
    print("="*80)
    if data_summary:
        summary_df = pd.DataFrame(data_summary)
        print(summary_df.to_string(index=False))
    else:
        print("Không có dữ liệu tổng hợp.")
    print("="*80)

    # --- XUẤT FILE TỔNG HỢP ---
    if all_data:
        master_df = pd.concat(all_data, ignore_index=True)
        # Lưu file vào thư mục processed bên trong SOURCE_DIR
        output_path = os.path.join(SOURCE_DIR, 'processed', 'master_stablecoin_research_final.csv')
        master_df.to_csv(output_path, index=False)
        print(f"\n=> Đã lưu file Master tại: {output_path}")
    else:
        print("\n=> Không có dữ liệu hợp lệ để xuất file.")

if __name__ == "__main__":
    process_stablecoin_research()