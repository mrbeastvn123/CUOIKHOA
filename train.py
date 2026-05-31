import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def clean_skill_rotations(val):
    """Hàm xử lý các chỉ số dạng '70+2' hoặc '65-1' trong FIFA 19"""
    if isinstance(val, str):
        if '+' in val:
            parts = val.split('+')
            return float(parts[0]) + float(parts[1])
        elif '-' in val:
            parts = val.split('-')
            return float(parts[0]) - float(parts[1])
    return val

def main():
    # 1. Đọc dữ liệu (Đảm bảo file 'kl.csv' nằm cùng thư mục với file script này)
    file_name = 'kl.csv'
    if not os.path.exists(file_name):
        print(f"❌ Lỗi: Không tìm thấy file '{file_name}' trong thư mục hiện tại!")
        print(f"Vị trí hiện tại: {os.getcwd()}")
        return

    print("=> Đang đọc dữ liệu từ file kl.csv...")
    df = pd.read_csv(file_name)
    print(f"=> Đã tải dữ liệu thành công. Kích thước ban đầu: {df.shape}")

    # 2. Lựa chọn các features (thuộc tính) mẫu để dự đoán chỉ số Overall
    # Mày có thể thay đổi list này tùy thuộc vào các cột mày muốn dùng để train
    target = 'Overall'
    features = ['Age', 'Potential', 'Crossing', 'Finishing', 'HeadingAccuracy', 
                'ShortPassing', 'Volleys', 'Dribbling', 'Curve', 'FKAccuracy', 
                'LongPassing', 'BallControl', 'Acceleration', 'SprintSpeed']

    # Kiểm tra xem các cột này có tồn tại trong file của mày không
    available_features = [col for col in features if col in df.columns]
    if target not in df.columns:
        print(f"❌ Không tìm thấy cột mục tiêu '{target}' trong dữ liệu!")
        return
    
    print(f"=> Các thuộc tính dùng để train: {available_features}")

    # 3. Làm sạch dữ liệu (Xử lý triệt để lỗi ép kiểu số)
    print("=> Đang làm sạch dữ liệu và ép kiểu...")
    
    # Ép kiểu và áp dụng hàm clean cho từng cột thuộc tính được chọn + cột Target
    cols_to_clean = available_features + [target]
    for col in cols_to_clean:
        # Xử lý các chuỗi toán học dạng '80+2' trước
        df[col] = df[col].apply(clean_skill_rotations)
        # Ép về dạng số, nếu lỗi (như ô trống, chữ) sẽ chuyển thành NaN
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Loại bỏ các dòng bị khuyết thông tin (NaN) sau khi ép kiểu
    df_clean = df[cols_to_clean].dropna()
    print(f"=> Kích thước dữ liệu sau khi làm sạch: {df_clean.shape}")

    if df_clean.empty:
        print("❌ Dữ liệu sau khi dropna() bị trống! Hãy kiểm tra lại tên cột hoặc định dạng dữ liệu.")
        return

    # Tách biến độc lập X và biến phụ thuộc y
    X = df_clean[available_features].values
    y = df_clean[target].values

    # 4. Chia tập dữ liệu Train / Test (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Khởi tạo và Huấn luyện Model (Ở đây dùng Linear Regression làm mẫu)
    print("=> Đang huấn luyện model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("✨ Huấn luyện hoàn tất!")

    # 6. Đánh giá Model trên tập Test
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n" + "="*30)
    print("📊 KẾT QUẢ ĐÁNH GIÁ MODEL:")
    print(f" - Mean Squared Error (MSE): {mse:.4f}")
    print(f" - R-squared (Độ chính xác R2): {r2:.4f} ({r2*100:.2f}%)")
    print("="*30)

if __name__ == '__main__':
    main()