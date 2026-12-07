# Bài 4: Chương trình Demo Pipeline kết hợp GridSearchCV
# make_pipeline tự đặt tên mỗi bước bằng tên class viết thường ("standardscaler", "randomforestclassifier"),
# nên tham số của Random Forest trong lưới phải có tiền tố "randomforestclassifier__".
import sys

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")

PARAM_GRID = {
    "randomforestclassifier__n_estimators": [50, 100, 200],
    "randomforestclassifier__max_depth": [None, 10, 20],
}


if __name__ == "__main__":
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    print("=== Tập breast_cancer ===")
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    pipe = make_pipeline(StandardScaler(), RandomForestClassifier(random_state=42))
    print("Tên các bước trong Pipeline:", list(pipe.named_steps))

    # 3 x 3 = 9 tổ hợp, mỗi tổ hợp chạy 5 fold = 45 lần huấn luyện; n_jobs=-1 dùng mọi nhân CPU
    grid = GridSearchCV(pipe, PARAM_GRID, cv=5, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)

    print("\n=== Kết quả GridSearchCV (5-fold trên tập Train) ===")
    for params, mean, std in zip(
        grid.cv_results_["params"], grid.cv_results_["mean_test_score"], grid.cv_results_["std_test_score"]
    ):
        n, depth = params["randomforestclassifier__n_estimators"], params["randomforestclassifier__max_depth"]
        print(f"  n_estimators={n:<4} max_depth={str(depth):<5} -> {mean:.4f} (±{std:.4f})")

    best = {k.replace("randomforestclassifier__", ""): v for k, v in grid.best_params_.items()}
    print("\nTham số tốt nhất:", best)
    print(f"Độ chính xác CV tương ứng: {grid.best_score_:.4f} ({grid.best_score_:.2%})")

    # max_depth = None, 10, 20 cho kết quả giống hệt nhau: kiểm tra độ sâu thật của các cây
    rf = grid.best_estimator_.named_steps["randomforestclassifier"]
    depths = [tree.get_depth() for tree in rf.estimators_]
    print(f"\nĐộ sâu thật của {len(depths)} cây khi không giới hạn: thấp nhất {min(depths)}, cao nhất {max(depths)}")
    sau_hon_10 = sum(d > 10 for d in depths)
    print(f"-> Chỉ {sau_hon_10}/{len(depths)} cây sâu hơn 10, không cây nào tới 20. Giới hạn 10 hay 20 gần như"
          "\n   không cắt bớt gì (các nút sâu chỉ chứa vài mẫu), nên kết quả giống max_depth=None.")

    # Đánh giá mô hình tốt nhất (đã tự huấn luyện lại trên toàn bộ Train) trên tập Test
    y_pred = grid.best_estimator_.predict(X_test)
    print("\n=== Đánh giá trên tập Test ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=data.target_names, digits=4))

    print(
        "Nhận xét: các tổ hợp chỉ chênh nhau rất ít vì Random Forest vốn đã ổn định với tham số mặc định."
        "\nStandardScaler không thay đổi kết quả của cây (cây chia theo ngưỡng, không dùng khoảng cách),"
        "\nnhưng đặt trong Pipeline giúp dễ thay sang mô hình cần chuẩn hóa như KNN, SVM, LogReg."
    )
