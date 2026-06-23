from pathlib import Path
import cv2 as cv
import shutil
import csv

# 直接使用 KaggleHub 下载出来的真实路径，避免 symlink 问题
DATASET_DIR = Path("/Users/nowucme/.cache/kagglehub/datasets/kwentar/blur-dataset/versions/2")

# 输出结果文件夹
OUTPUT_DIR = Path("results")
SHARP_DIR = OUTPUT_DIR / "sharp"
BLURRY_DIR = OUTPUT_DIR / "blurry"

# 初始阈值，可以之后调整
THRESHOLD = 1200.0

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def variance_of_laplacian(image_path: Path) -> float | None:
    """
    用 Laplacian variance 计算图片清晰度。
    分数越高，通常越清晰。
    分数越低，通常越模糊。
    """
    img = cv.imread(str(image_path))

    if img is None:
        return None

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    lap = cv.Laplacian(gray, cv.CV_64F)
    score = lap.var()

    return score


def collect_images(dataset_dir: Path) -> list[Path]:
    """
    收集数据集下面所有图片。
    """
    images = []

    for path in dataset_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

    return images


def prepare_output_dirs():
    """
    创建 results/sharp 和 results/blurry 文件夹。
    如果之前已经有 results，会先删除再重新生成。
    """
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    SHARP_DIR.mkdir(parents=True, exist_ok=True)
    BLURRY_DIR.mkdir(parents=True, exist_ok=True)


def safe_copy_image(image_path: Path, target_dir: Path, score: float):
    """
    把图片复制到对应结果文件夹。
    文件名前面加上 score，方便肉眼查看。
    """
    score_text = f"{score:.2f}".replace(".", "_")
    new_filename = f"score_{score_text}_{image_path.name}"
    target_path = target_dir / new_filename

    # 防止不同文件夹里有重名图片，导致覆盖
    counter = 1
    while target_path.exists():
        new_filename = f"score_{score_text}_{counter}_{image_path.name}"
        target_path = target_dir / new_filename
        counter += 1

    shutil.copy2(image_path, target_path)


def main():
    if not DATASET_DIR.exists():
        print(f"Dataset folder not found: {DATASET_DIR}")
        return

    images = collect_images(DATASET_DIR)

    print(f"Dataset path: {DATASET_DIR}")
    print(f"Number of images found: {len(images)}")

    if len(images) == 0:
        print("No images found. Please check the dataset path.")
        return

    prepare_output_dirs()

    report_path = OUTPUT_DIR / "blur_report.csv"

    sharp_count = 0
    blurry_count = 0
    skipped_count = 0

    with open(report_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image_path", "filename", "score", "prediction"])

        for image_path in images:
            score = variance_of_laplacian(image_path)

            if score is None:
                skipped_count += 1
                continue

            if score < THRESHOLD:
                prediction = "blurry"
                blurry_count += 1
                safe_copy_image(image_path, BLURRY_DIR, score)
            else:
                prediction = "sharp"
                sharp_count += 1
                safe_copy_image(image_path, SHARP_DIR, score)

            writer.writerow([
                str(image_path),
                image_path.name,
                round(score, 2),
                prediction
            ])

            print(
                f"{image_path.name:40s} "
                f"score={score:10.2f} "
                f"prediction={prediction}"
            )

    print("\nDone.")
    print(f"Sharp images:  {sharp_count}")
    print(f"Blurry images: {blurry_count}")
    print(f"Skipped files: {skipped_count}")
    print(f"CSV report saved to: {report_path.resolve()}")
    print(f"Results saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()