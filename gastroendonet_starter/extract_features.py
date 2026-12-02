"""Trich xuat dac trung mau K-means va ket cau GLCM cho GastroEndoNet.

"""

from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from skimage.feature import graycomatrix, graycoprops

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
N_COLOR_CLUSTERS = 3
MAX_KMEANS_PIXELS = 5000
RESIZE_SHAPE = (256, 256)  # (width, height), giam thoi gian tinh toan
RANDOM_STATE = 42

# Mac dinh False de giu anh goc. Co the bat True de lam thi nghiem doi chieu.
# Day la Gray World co ban, khong phai toan bo quy trinh CCM cua luan van.
USE_GRAY_WORLD = False


def normalize_folder_name(name: str) -> str:
    """Bo khoang trang, dau gach va ky tu dac biet de so khop ten thu muc."""
    return "".join(ch.lower() for ch in name if ch.isalnum())


def find_class_folder(dataset_dir: Path, accepted_names: list[str]) -> Path:
    """Tim thu muc lop, chap nhan GERD Normal hoac GERD_Normal."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc du lieu: {dataset_dir}")

    accepted = {normalize_folder_name(name) for name in accepted_names}
    for child in dataset_dir.iterdir():
        if child.is_dir() and normalize_folder_name(child.name) in accepted:
            return child

    existing = [p.name for p in dataset_dir.iterdir() if p.is_dir()]
    raise FileNotFoundError(
        f"Khong tim thay thu muc {accepted_names} trong {dataset_dir}. "
        f"Cac thu muc hien co: {existing}"
    )


def gray_world_white_balance(image_bgr: np.ndarray) -> np.ndarray:
    """Can bang trang Gray World don gian tren anh BGR."""
    image = image_bgr.astype(np.float32)
    channel_means = image.mean(axis=(0, 1))
    target_mean = float(channel_means.mean())
    scale = target_mean / (channel_means + 1e-6)
    corrected = image * scale.reshape(1, 1, 3)
    return np.clip(corrected, 0, 255).astype(np.uint8)


def extract_kmeans_color_features(image_bgr: np.ndarray) -> dict[str, float]:
    """Trich xuat ti le va tam mau cua 3 cum mau trong khong gian CIELAB."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)

    rng = np.random.default_rng(RANDOM_STATE)
    if len(pixels) > MAX_KMEANS_PIXELS:
        sample_indices = rng.choice(len(pixels), MAX_KMEANS_PIXELS, replace=False)
        sample_pixels = pixels[sample_indices]
    else:
        sample_pixels = pixels

    kmeans = KMeans(
        n_clusters=N_COLOR_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=5,
    )
    kmeans.fit(sample_pixels)

    # Tinh ty le cum tren tat ca pixel cua anh da resize.
    all_labels = kmeans.predict(pixels)
    proportions = np.bincount(all_labels, minlength=N_COLOR_CLUSTERS) / len(all_labels)
    centers = kmeans.cluster_centers_

    # Sap xep cum theo kenh L de thu tu dac trung on dinh giua cac anh.
    order = np.argsort(centers[:, 0])
    features: dict[str, float] = {}

    for rank, cluster_index in enumerate(order, start=1):
        features[f"color_cluster_{rank}_ratio"] = float(proportions[cluster_index])
        features[f"color_cluster_{rank}_L"] = float(centers[cluster_index, 0])
        features[f"color_cluster_{rank}_a"] = float(centers[cluster_index, 1])
        features[f"color_cluster_{rank}_b"] = float(centers[cluster_index, 2])

    return features


def extract_glcm_features(image_bgr: np.ndarray) -> dict[str, float]:
    """Trich xuat cac thong so GLCM va lay mean/std qua nhieu huong, khoang cach."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Giam muc xam tu 256 xuong 16 muc de GLCM gon va nhanh hon.
    quantized = (gray // 16).astype(np.uint8)

    distances = [1, 2]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        quantized,
        distances=distances,
        angles=angles,
        levels=16,
        symmetric=True,
        normed=True,
    )

    properties = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    features: dict[str, float] = {}

    for prop in properties:
        values = graycoprops(glcm, prop).astype(np.float64).ravel()
        features[f"glcm_{prop}_mean"] = float(np.mean(values))
        features[f"glcm_{prop}_std"] = float(np.std(values))

    return features


def extract_image_features(image_path: Path) -> dict[str, float] | None:
    """Doc mot anh va trich xuat dac trung mau + ket cau."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"[CANH BAO] Khong doc duoc anh: {image_path}")
        return None

    if USE_GRAY_WORLD:
        image = gray_world_white_balance(image)

    image = cv2.resize(image, RESIZE_SHAPE, interpolation=cv2.INTER_AREA)

    features = {}
    features.update(extract_kmeans_color_features(image))
    features.update(extract_glcm_features(image))
    return features


def collect_images(folder: Path) -> list[Path]:
    """Lay anh trong thu muc lop va cac thu muc con."""
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/original"),
                        help="Thu muc chua hai thu muc GERD va GERD_Normal")
    parser.add_argument("--output", type=Path, default=Path("outputs/features.csv"),
                        help="Duong dan file CSV dau ra")
    args = parser.parse_args()

    gerd_folder = find_class_folder(args.data, ["GERD"])
    normal_folder = find_class_folder(args.data, ["GERD Normal", "GERD_Normal", "GERD-Normal"])

    class_items = [
        ("GERD", 1, collect_images(gerd_folder)),
        ("GERD Normal", 0, collect_images(normal_folder)),
    ]

    print("So anh tim thay:")
    for class_name, _, paths in class_items:
        print(f"  {class_name}: {len(paths)}")

    rows = []
    total = sum(len(paths) for _, _, paths in class_items)
    processed = 0

    for class_name, label, paths in class_items:
        for image_path in paths:
            processed += 1
            feature_values = extract_image_features(image_path)
            if feature_values is None:
                continue

            row = {
                "image_path": str(image_path.resolve()),
                "class_name": class_name,
                "label": label,
            }
            row.update(feature_values)
            rows.append(row)

            if processed % 50 == 0 or processed == total:
                print(f"Da xu ly {processed}/{total} anh")

    if not rows:
        raise RuntimeError("Khong trich xuat duoc anh nao. Hay kiem tra lai duong dan va dinh dang anh.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(args.output, index=False, encoding="utf-8-sig")

    print("\nHoan tat trich xuat dac trung.")
    print(f"File CSV: {args.output.resolve()}")
    print(f"So anh hop le: {len(dataframe)}")
    print(f"So dac trung: {len([c for c in dataframe.columns if c not in ['image_path', 'class_name', 'label']])}")
    print(dataframe["class_name"].value_counts())


if __name__ == "__main__":
    main()
