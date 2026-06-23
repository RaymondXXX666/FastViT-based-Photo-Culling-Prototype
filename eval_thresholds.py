from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms
import timm
from sklearn.metrics import confusion_matrix, classification_report


MODEL_PATH = Path("models/fastvit_blur_classifier_best.pt")
TEST_DIR = Path("data_fastvit/test")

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
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]

    sharp_idx = classes.index("sharp")
    blurry_idx = classes.index("blurry")

    model = timm.create_model(
        checkpoint["model_name"],
        pretrained=False,
        num_classes=len(classes),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()

    dataset = datasets.ImageFolder(TEST_DIR, transform=tfms)

    y_true = []
    sharp_probs = []

    for img_path, true_label_idx in dataset.samples:
        img = Image.open(img_path).convert("RGB")
        x = tfms(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0]
            sharp_prob = probs[sharp_idx].item()

        y_true.append(true_label_idx)
        sharp_probs.append(sharp_prob)

    for threshold in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        y_pred = []

        for p in sharp_probs:
            if p >= threshold:
                y_pred.append(sharp_idx)
            else:
                y_pred.append(blurry_idx)

        print("\n" + "=" * 50)
        print(f"Sharp threshold: {threshold}")
        print(confusion_matrix(y_true, y_pred))
        print(classification_report(y_true, y_pred, target_names=classes))


if __name__ == "__main__":
    main()