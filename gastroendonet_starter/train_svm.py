"""Chia train/validation/test, ReliefF chon dac trung va huan luyen SVM."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from skrebate import ReliefF
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

CSV_PATH = Path("outputs/features.csv")
OUTPUT_DIR = Path("outputs/model")
RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
N_FEATURES_TO_SELECT = 12
RELIEF_NEIGHBORS = 50


def split_dataset(X: np.ndarray, y: np.ndarray):
    """Chia 70% train, 15% validation, 15% test theo stratified split."""
    all_indices = np.arange(len(y))

    train_val_idx, test_idx = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    validation_fraction_in_train_val = VALIDATION_SIZE / (1.0 - TEST_SIZE)
    train_idx, validation_idx = train_test_split(
        train_val_idx,
        test_size=validation_fraction_in_train_val,
        random_state=RANDOM_STATE,
        stratify=y[train_val_idx],
    )

    return train_idx, validation_idx, test_idx


def fit_scaler_and_relief(X_train: np.ndarray, y_train: np.ndarray):
    """Fit scaler va ReliefF chi tren tap train de tranh data leakage."""
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    class_counts = np.bincount(y_train)
    smallest_class_count = int(class_counts.min())
    n_neighbors = min(RELIEF_NEIGHBORS, smallest_class_count - 1)
    n_features = min(N_FEATURES_TO_SELECT, X_train.shape[1])

    relief = ReliefF(
        n_features_to_select=n_features,
        n_neighbors=n_neighbors,
        n_jobs=-1,
    )
    X_train_selected = relief.fit_transform(X_train_scaled, y_train)
    return scaler, relief, X_train_selected


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay {CSV_PATH}. Hay chay extract_features.py truoc."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataframe = pd.read_csv(CSV_PATH)

    excluded_columns = {"image_path", "class_name", "label"}
    feature_columns = [column for column in dataframe.columns if column not in excluded_columns]
    if not feature_columns:
        raise RuntimeError("CSV khong co cot dac trung.")

    X = dataframe[feature_columns].to_numpy(dtype=np.float64)
    y = dataframe["label"].to_numpy(dtype=np.int64)

    if not np.isfinite(X).all():
        raise ValueError("Du lieu dac trung co NaN hoac Infinity. Hay kiem tra features.csv.")

    train_idx, validation_idx, test_idx = split_dataset(X, y)
    X_train, y_train = X[train_idx], y[train_idx]
    X_validation, y_validation = X[validation_idx], y[validation_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print("Kich thuoc cac tap:")
    print(f"  Train:      {len(train_idx)}")
    print(f"  Validation: {len(validation_idx)}")
    print(f"  Test:       {len(test_idx)}")

    # 1. Fit MinMaxScaler va ReliefF chi tren tap train.
    scaler_train, relief_train, X_train_selected = fit_scaler_and_relief(X_train, y_train)
    X_validation_scaled = scaler_train.transform(X_validation)
    X_validation_selected = relief_train.transform(X_validation_scaled)

    # Hien thi cac dac trung duoc ReliefF xep hang cao nhat.
    top_indices = relief_train.top_features_[:relief_train.n_features_to_select]
    print("\nCac dac trung duoc chon boi ReliefF:")
    for rank, feature_index in enumerate(top_indices, start=1):
        importance = relief_train.feature_importances_[feature_index]
        print(f"  {rank:2d}. {feature_columns[feature_index]}: {importance:.6f}")

    # 2. Chon C va gamma bang validation set.
    parameter_candidates = [
        (0.1, "scale"),
        (1.0, "scale"),
        (10.0, "scale"),
        (100.0, "scale"),
        (1.0, 0.01),
        (10.0, 0.01),
        (100.0, 0.01),
        (10.0, 0.1),
    ]

    best_parameters = None
    best_validation_f1 = -1.0
    print("\nThu nghiem cac tham so SVM:")

    for C_value, gamma_value in parameter_candidates:
        svm = SVC(
            kernel="rbf",
            C=C_value,
            gamma=gamma_value,
            class_weight="balanced",
            probability=False,
            random_state=RANDOM_STATE,
        )
        svm.fit(X_train_selected, y_train)
        validation_predictions = svm.predict(X_validation_selected)
        validation_f1 = f1_score(y_validation, validation_predictions, pos_label=1, zero_division=0)
        print(f"  C={C_value}, gamma={gamma_value}, validation F1={validation_f1:.4f}")

        if validation_f1 > best_validation_f1:
            best_validation_f1 = validation_f1
            best_parameters = {"C": C_value, "gamma": gamma_value}

    print(f"\nTham so tot nhat: {best_parameters}; validation F1={best_validation_f1:.4f}")

    # 3. Sau khi chon tham so, fit lai scaler/ReliefF/SVM tren train + validation.
    X_train_val = np.vstack([X_train, X_validation])
    y_train_val = np.concatenate([y_train, y_validation])

    final_scaler, final_relief, X_train_val_selected = fit_scaler_and_relief(X_train_val, y_train_val)
    X_test_scaled = final_scaler.transform(X_test)
    X_test_selected = final_relief.transform(X_test_scaled)

    final_svm = SVC(
        kernel="rbf",
        C=best_parameters["C"],
        gamma=best_parameters["gamma"],
        class_weight="balanced",
        probability=False,
        random_state=RANDOM_STATE,
    )
    final_svm.fit(X_train_val_selected, y_train_val)

    # 4. Danh gia mot lan tren tap test doc lap.
    test_predictions = final_svm.predict(X_test_selected)
    test_scores = final_svm.decision_function(X_test_selected)

    metrics = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "precision_GERD": float(precision_score(y_test, test_predictions, pos_label=1, zero_division=0)),
        "sensitivity_GERD": float(recall_score(y_test, test_predictions, pos_label=1, zero_division=0)),
        "specificity_GERD_Normal": float(recall_score(y_test, test_predictions, pos_label=0, zero_division=0)),
        "f1_GERD": float(f1_score(y_test, test_predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "best_parameters": best_parameters,
        "validation_f1": float(best_validation_f1),
    }

    print("\nKet qua tren tap TEST:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["GERD Normal", "GERD"],
        zero_division=0,
    ))

    # Luu confusion matrix.
    cm = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["GERD Normal", "GERD"],
    )
    display.plot(values_format="d", cmap="Blues")
    plt.title("Confusion Matrix - SVM")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    # Luu ROC curve.
    roc_display = RocCurveDisplay.from_predictions(y_test, test_scores)
    roc_display.ax_.set_title("ROC Curve - SVM")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=200)
    plt.close()

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    model_bundle = {
        "scaler": final_scaler,
        "relief": final_relief,
        "svm": final_svm,
        "feature_columns": feature_columns,
        "selected_feature_names": [feature_columns[i] for i in final_relief.top_features_[:final_relief.n_features_to_select]],
        "label_mapping": {0: "GERD Normal", 1: "GERD"},
    }
    joblib.dump(model_bundle, OUTPUT_DIR / "gerd_svm_model.joblib")

    print(f"\nDa luu ket qua tai: {OUTPUT_DIR.resolve()}")
    print("  - metrics.json")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png")
    print("  - gerd_svm_model.joblib")


if __name__ == "__main__":
    main()
