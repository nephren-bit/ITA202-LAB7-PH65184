# Bài 2: Xây dựng Pipeline hoàn chỉnh
# Pipeline nối các bước xử lý thành 1 mô hình duy nhất: fit() chạy lần lượt từng bước trên dữ liệu train,
# predict() áp dụng đúng các bước đó (với tham số đã học) cho dữ liệu mới -> không quên bước, không rò rỉ dữ liệu.
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")

COLUMNS = ["tuoi", "thu_nhap", "so_lan_mua", "diem_tin_dung"]


def tao_du_lieu_gia(n=300, ti_le_nan=0.1, seed=42):
    # Tạo dữ liệu phân loại 2 lớp, rồi đưa các cột về thang đo khác nhau và chèn ngẫu nhiên giá trị NaN
    X, y = make_classification(n_samples=n, n_features=4, n_informative=3, n_redundant=1, random_state=seed)
    X = X * [10, 5000, 3, 100] + [40, 15000, 10, 650]
    rng = np.random.default_rng(seed)
    X[rng.random(X.shape) < ti_le_nan] = np.nan
    return pd.DataFrame(X, columns=COLUMNS), pd.Series(y, name="mua_hang")


if __name__ == "__main__":
    X, y = tao_du_lieu_gia()
    print("=== Dữ liệu giả ===")
    print(X.head().round(2))
    print("\nSố giá trị NaN mỗi cột:")
    print(X.isna().sum().to_string())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),  # 1. điền NaN bằng trung bình của cột (học trên train)
        ("scaler", StandardScaler()),  # 2. chuẩn hóa về mean 0, std 1
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),  # 3. phân loại
    ])
    pipe.fit(X_train, y_train)

    print("\n=== Pipeline đã huấn luyện ===")
    print(pipe)
    imputer = pipe.named_steps["imputer"]
    print("\nGiá trị trung bình mà SimpleImputer dùng để điền NaN (chỉ tính từ tập Train):")
    for col, val in zip(COLUMNS, imputer.statistics_):
        print(f"  {col:<14}: {val:,.2f}")

    # Dữ liệu test vẫn còn NaN, nhưng pipeline tự điền + chuẩn hóa trước khi dự đoán
    print(f"\nSố NaN trong tập Test: {int(X_test.isna().sum().sum())} -> pipeline tự xử lý khi predict")
    acc = accuracy_score(y_test, pipe.predict(X_test))
    print(f"Accuracy trên tập Test: {acc:.4f} ({acc:.2%})")

    # Dự đoán 1 khách hàng mới bị thiếu thông tin thu nhập
    moi = pd.DataFrame([[35, np.nan, 12, 700]], columns=COLUMNS)
    print("\nKhách hàng mới (thiếu thu_nhap):", moi.iloc[0].to_dict())
    print("Dự đoán:", pipe.predict(moi)[0], "| Xác suất lớp 1:", round(pipe.predict_proba(moi)[0, 1], 3))
