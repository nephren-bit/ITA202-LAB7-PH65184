# Bài 3: Chuẩn bị dữ liệu cho Mini Project
# Tải tập Titanic từ URL, xem cấu trúc, thống kê và tìm các cột có giá trị khuyết thiếu.
# Nếu không có mạng, chương trình dùng bản sao titanic.csv đã lưu ở lần chạy trước.
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
LOCAL_COPY = Path(__file__).resolve().parent / "titanic.csv"


def tai_du_lieu():
    try:
        df = pd.read_csv(URL)
        df.to_csv(LOCAL_COPY, index=False)  # lưu lại để lần sau chạy không cần mạng
        print("Đã tải từ URL:", URL)
    except Exception as e:  # mất mạng, URL lỗi...
        if not LOCAL_COPY.exists():
            raise SystemExit(f"Không tải được dữ liệu ({e}) và chưa có bản sao {LOCAL_COPY.name}")
        df = pd.read_csv(LOCAL_COPY)
        print(f"Không tải được URL ({type(e).__name__}), dùng bản sao {LOCAL_COPY.name}")
    return df


if __name__ == "__main__":
    df = tai_du_lieu()
    print("Kích thước:", df.shape)

    print("\n=== 5 dòng đầu tiên ===")
    print(df.head())

    print("\n=== Thông tin dữ liệu (.info()) ===")
    df.info()

    print("\n=== Tóm tắt thống kê các cột số (.describe()) ===")
    print(df.describe().round(2))

    print("\n=== Tóm tắt các cột chữ ===")
    print(df.describe(exclude="number"))

    print("\n=== Các cột có giá trị khuyết thiếu ===")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    bang = pd.DataFrame({"Số NaN": missing, "Tỉ lệ (%)": (missing / len(df) * 100).round(2)})
    print(bang)

    print(
        "\nNhận xét và hướng xử lý cho Mini Project:"
        "\n- Cabin thiếu khoảng 77% -> quá nhiều để điền, nên bỏ cột (hoặc chỉ giữ 'có/không có cabin')."
        "\n- Age thiếu khoảng 20% -> điền bằng trung vị (median) vì tuổi có phân phối lệch."
        "\n- Embarked chỉ thiếu 2 dòng -> điền bằng giá trị xuất hiện nhiều nhất (mode)."
        "\n- PassengerId, Name, Ticket gần như mỗi dòng một giá trị -> không dùng làm đặc trưng."
        "\n- Biến mục tiêu: Survived (0/1) -> bài toán phân loại nhị phân."
    )
    print(f"\nTỉ lệ sống sót: {df['Survived'].mean():.2%} -> dữ liệu hơi mất cân bằng, nên chia với stratify")
