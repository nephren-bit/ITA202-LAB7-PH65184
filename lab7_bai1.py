# Bài 1: Sử dụng Random Forest Classifier
# Random Forest = nhiều cây quyết định, mỗi cây học trên một mẫu bootstrap (lấy ngẫu nhiên có hoàn lại)
# và chỉ xét một tập con ngẫu nhiên các cột ở mỗi lần chia nút. Kết quả cuối cùng là bỏ phiếu đa số.
# Vì các cây sai theo những cách khác nhau, khi gộp lại lỗi bù trừ nhau -> giảm variance so với 1 cây.
import sys

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.stdout.reconfigure(encoding="utf-8")


if __name__ == "__main__":
    X, y = load_wine(return_X_y=True)
    print("=== Tập wine ===")
    print("X:", X.shape, "| Số lớp:", len(set(y)))

    # Chia 80/20, stratify để tỉ lệ 3 loại rượu ở Train và Test giống nhau
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    print("\n=== Accuracy trên tập Test ===")
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"{name:<14}: {acc:.4f} ({acc:.2%})")

    # Tập Test chỉ có 36 mẫu, 1 mẫu sai = 2.8%, nên kiểm tra thêm bằng 5-fold CV cho chắc chắn
    print("\n=== Kiểm tra lại bằng 5-fold Cross-Validation trên toàn bộ dữ liệu ===")
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5)
        print(f"{name:<14}: trung bình {scores.mean():.4f} | độ lệch chuẩn {scores.std():.4f}")

    print(
        "\nNhận xét: Random Forest chính xác hơn và ổn định hơn (độ lệch chuẩn nhỏ hơn) so với"
        "\nmột cây quyết định đơn lẻ. Một cây dễ học thuộc dữ liệu train (overfitting), còn rừng"
        "\nnhiều cây lấy biểu quyết nên ít bị ảnh hưởng bởi nhiễu. Đổi lại, Random Forest chạy"
        "\nchậm hơn và khó giải thích hơn vì không thể vẽ ra một cây duy nhất."
    )
