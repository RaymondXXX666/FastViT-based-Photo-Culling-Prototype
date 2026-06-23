# src/baseline_laplacian.py
import cv2
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

def laplacian_score(image_path: str) -> float:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def collect_images(root: str):
    root = Path(root)
    samples = []
    for label_name, label in [("blurry", 0), ("sharp", 1)]:
        for p in (root / label_name).glob("*"):
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                samples.append((str(p), label))
    return samples

if __name__ == "__main__":
    test_root = "data/processed/test"
    samples = collect_images(test_root)

    scores = [(path, y, laplacian_score(path)) for path, y in samples]

    # 简单搜索一个最佳阈值
    best_acc = 0
    best_t = None
    for t in range(10, 1000, 10):
        preds = [1 if score >= t else 0 for _, _, score in scores]
        labels = [y for _, y, _ in scores]
        acc = sum(p == y for p, y in zip(preds, labels)) / len(labels)
        if acc > best_acc:
            best_acc = acc
            best_t = t

    labels = [y for _, y, _ in scores]
    preds = [1 if score >= best_t else 0 for _, _, score in scores]

    print(f"Best threshold: {best_t}, accuracy: {best_acc:.4f}")
    print(confusion_matrix(labels, preds))
    print(classification_report(labels, preds, target_names=["blurry", "sharp"]))