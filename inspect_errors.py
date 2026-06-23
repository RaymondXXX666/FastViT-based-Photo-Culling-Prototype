from pathlib import Path
import shutil

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm


MODEL_PATH = Path("models/fastvit_blur_classifier_best.pt")
TEST_DIR = Path("data_fastvit/test")
ERROR_DIR = Path("results/fastvit_errors")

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


def main():
    ERROR_DIR.mkdir(parents=True, exist_ok=True)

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

    dataset = datasets.ImageFolder(TEST_DIR, transform=tfms)

    wrong = 0

    for idx in range(len(dataset.samples)):
        img_path, true_label_idx = dataset.samples[idx]
        true_label = classes[true_label_idx]

        img = Image.open(img_path).convert("RGB")
        x = tfms(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0]
            pred_idx = probs.argmax().item()
            pred_label = classes[pred_idx]
            confidence = probs[pred_idx].item()

        if pred_label != true_label:
            wrong += 1
            dst_name = (
                f"true-{true_label}_pred-{pred_label}_"
                f"conf-{confidence:.3f}_{Path(img_path).name}"
            )
            dst_path = ERROR_DIR / dst_name
            shutil.copy2(img_path, dst_path)

            print(f"Wrong: {img_path}")
            print(f"  true={true_label}, pred={pred_label}, conf={confidence:.3f}")

    print(f"\nTotal wrong predictions: {wrong}")
    print(f"Saved error images to: {ERROR_DIR}")


if __name__ == "__main__":
    main()