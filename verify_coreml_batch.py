from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
import timm
import coremltools as ct
from PIL import Image
from torchvision import transforms


PYTORCH_MODEL_PATH = Path("models/fastvit_blur_classifier_best.pt")
COREML_MODEL_PATH = Path("models/FastViTPhotoCulling.mlpackage")

FOLDERS = [
    Path("sharp"),
    Path("motion_blurred"),
    Path("defocused_blurred"),
]

SAMPLES_PER_FOLDER = 30

SHARP_KEEP_THRESHOLD = 0.85
SHARP_REJECT_THRESHOLD = 0.40

DEVICE = "cpu"

tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])


def softmax_np(x):
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / exp_x.sum()


def make_decision(sharp_prob: float) -> str:
    if sharp_prob >= SHARP_KEEP_THRESHOLD:
        return "KEEP"
    elif sharp_prob <= SHARP_REJECT_THRESHOLD:
        return "REJECT"
    else:
        return "REVIEW"


def is_image(path: Path) -> bool:
    return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


def load_pytorch_model():
    checkpoint = torch.load(PYTORCH_MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]

    model = timm.create_model(
        checkpoint["model_name"],
        pretrained=False,
        num_classes=len(classes),
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, classes


def run_pytorch(model, image, sharp_idx):
    x = tfms(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    sharp_prob = probs[sharp_idx].item()
    return sharp_prob, make_decision(sharp_prob)


def run_coreml(mlmodel, image, sharp_idx):
    x = tfms(image).unsqueeze(0).numpy().astype(np.float32)

    out = mlmodel.predict({"input": x})
    logits = np.array(out["logits"]).reshape(-1)
    probs = softmax_np(logits)

    sharp_prob = probs[sharp_idx].item()
    return sharp_prob, make_decision(sharp_prob)


def main():
    random.seed(42)

    pytorch_model, classes = load_pytorch_model()
    mlmodel = ct.models.MLModel(str(COREML_MODEL_PATH))

    sharp_idx = classes.index("sharp")

    all_diffs = []
    decision_matches = 0
    total = 0

    print(f"Classes: {classes}")
    print()

    for folder in FOLDERS:
        image_paths = [p for p in folder.rglob("*") if p.is_file() and is_image(p)]
        sample_paths = random.sample(image_paths, min(SAMPLES_PER_FOLDER, len(image_paths)))

        folder_diffs = []
        folder_matches = 0

        print("=" * 60)
        print(f"Folder: {folder}")
        print(f"Samples: {len(sample_paths)}")

        for image_path in sample_paths:
            image = Image.open(image_path).convert("RGB")

            pt_sharp, pt_decision = run_pytorch(pytorch_model, image, sharp_idx)
            ml_sharp, ml_decision = run_coreml(mlmodel, image, sharp_idx)

            diff = abs(pt_sharp - ml_sharp)

            all_diffs.append(diff)
            folder_diffs.append(diff)

            match = pt_decision == ml_decision
            decision_matches += int(match)
            folder_matches += int(match)
            total += 1

            if not match:
                print(
                    f"Decision mismatch: {image_path.name} | "
                    f"PyTorch={pt_sharp:.4f}({pt_decision}) | "
                    f"CoreML={ml_sharp:.4f}({ml_decision}) | "
                    f"diff={diff:.4f}"
                )

        print(f"Mean sharp_prob diff: {np.mean(folder_diffs):.6f}")
        print(f"Max sharp_prob diff:  {np.max(folder_diffs):.6f}")
        print(f"Decision match rate:  {folder_matches}/{len(sample_paths)}")

    print()
    print("=" * 60)
    print("Overall")
    print(f"Total samples: {total}")
    print(f"Mean sharp_prob diff: {np.mean(all_diffs):.6f}")
    print(f"Max sharp_prob diff:  {np.max(all_diffs):.6f}")
    print(f"Decision match rate:  {decision_matches}/{total} = {decision_matches / total:.2%}")


if __name__ == "__main__":
    main()