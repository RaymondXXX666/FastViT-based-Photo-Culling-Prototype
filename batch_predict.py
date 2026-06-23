from pathlib import Path
import csv
import shutil
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import timm


MODEL_PATH = Path("models/fastvit_blur_classifier_best.pt")

SHARP_KEEP_THRESHOLD = 0.85
SHARP_REJECT_THRESHOLD = 0.40

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


def make_decision(sharp_prob: float) -> str:
    if sharp_prob >= SHARP_KEEP_THRESHOLD:
        return "KEEP"
    elif sharp_prob <= SHARP_REJECT_THRESHOLD:
        return "REJECT"
    else:
        return "REVIEW"


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]

    model = timm.create_model(
        checkpoint["model_name"],
        pretrained=False,
        num_classes=len(classes),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, classes


def predict_image(model, classes, image_path: Path):
    sharp_idx = classes.index("sharp")
    blurry_idx = classes.index("blurry")

    image = Image.open(image_path).convert("RGB")
    x = tfms(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]

    sharp_prob = probs[sharp_idx].item()
    blurry_prob = probs[blurry_idx].item()
    decision = make_decision(sharp_prob)

    return blurry_prob, sharp_prob, decision


def main(input_dir: str, output_dir: str = "results/batch_culling"):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")
    csv_path = output_dir / "predictions.csv"

    for folder in ["KEEP", "REJECT", "REVIEW"]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    model, classes = load_model()

    image_paths = [p for p in input_dir.rglob("*") if p.is_file() and is_image_file(p)]

    print(f"Device: {DEVICE}")
    print(f"Found {len(image_paths)} images")
    print(f"Output folder: {output_dir}")

    rows = []

    for image_path in image_paths:
        try:
            blurry_prob, sharp_prob, decision = predict_image(model, classes, image_path)

            dst_path = output_dir / decision / image_path.name
            shutil.copy2(image_path, dst_path)

            rows.append({
                "filename": image_path.name,
                "path": str(image_path),
                "blurry_prob": round(blurry_prob, 4),
                "sharp_prob": round(sharp_prob, 4),
                "decision": decision,
            })

            print(
                f"{image_path.name}: "
                f"sharp={sharp_prob:.4f}, blurry={blurry_prob:.4f}, decision={decision}"
            )

        except Exception as e:
            print(f"Failed to process {image_path}: {e}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["filename", "path", "blurry_prob", "sharp_prob", "decision"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nDone.")
    print(f"CSV saved to: {csv_path}")
    print(f"KEEP:   {sum(r['decision'] == 'KEEP' for r in rows)}")
    print(f"REJECT: {sum(r['decision'] == 'REJECT' for r in rows)}")
    print(f"REVIEW: {sum(r['decision'] == 'REVIEW' for r in rows)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python batch_predict.py path/to/image_folder optional_output_folder")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2] if len(sys.argv) >= 3 else "results/batch_culling"

    main(input_folder, output_folder)