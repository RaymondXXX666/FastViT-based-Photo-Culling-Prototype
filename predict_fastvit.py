import sys
from pathlib import Path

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


def make_decision(sharp_prob: float) -> str:
    if sharp_prob >= SHARP_KEEP_THRESHOLD:
        return "KEEP"
    elif sharp_prob <= SHARP_REJECT_THRESHOLD:
        return "REJECT"
    else:
        return "REVIEW"


def main(image_path):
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

    image = Image.open(image_path).convert("RGB")
    x = tfms(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]

    sharp_prob = probs[sharp_idx].item()
    blurry_prob = probs[blurry_idx].item()
    decision = make_decision(sharp_prob)

    print("Prediction result:")
    print(f"blurry probability: {blurry_prob:.4f}")
    print(f"sharp probability:  {sharp_prob:.4f}")
    print(f"decision: {decision}")

    if decision == "KEEP":
        print("Reason: model is confident the image is sharp enough.")
    elif decision == "REJECT":
        print("Reason: model believes the image is likely blurry.")
    else:
        print("Reason: image quality is uncertain; send to human review.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_fastvit.py path/to/image.jpg")
        sys.exit(1)

    main(sys.argv[1])