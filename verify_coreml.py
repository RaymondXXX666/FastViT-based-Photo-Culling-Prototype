from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
import coremltools as ct
from PIL import Image
from torchvision import transforms


PYTORCH_MODEL_PATH = Path("models/fastvit_blur_classifier_best.pt")
COREML_MODEL_PATH = Path("models/FastViTPhotoCulling.mlpackage")

# Pick one image you know exists.
# You can change this path.
IMAGE_PATH = Path("sharp/244_HONOR-7X_S.jpg")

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


def run_pytorch(model, image):
    x = tfms(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    return logits[0].cpu().numpy(), probs


def run_coreml(image):
    mlmodel = ct.models.MLModel(str(COREML_MODEL_PATH))

    x = tfms(image).unsqueeze(0).numpy().astype(np.float32)

    out = mlmodel.predict({"input": x})
    logits = out["logits"]

    # CoreML output could be shape (1, 2) or (2,)
    logits = np.array(logits).reshape(-1)

    probs = softmax_np(logits)

    return logits, probs


def main():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    image = Image.open(IMAGE_PATH).convert("RGB")

    pytorch_model, classes = load_pytorch_model()

    pt_logits, pt_probs = run_pytorch(pytorch_model, image)
    ml_logits, ml_probs = run_coreml(image)

    print(f"Image: {IMAGE_PATH}")
    print(f"Classes: {classes}")
    print()

    print("PyTorch logits:", pt_logits)
    print("CoreML logits: ", ml_logits)
    print()

    print("PyTorch probs:", pt_probs)
    print("CoreML probs: ", ml_probs)
    print()

    print("Absolute prob diff:", np.abs(pt_probs - ml_probs))

    sharp_idx = classes.index("sharp")
    blurry_idx = classes.index("blurry")

    print()
    print(f"PyTorch sharp_prob: {pt_probs[sharp_idx]:.6f}")
    print(f"CoreML  sharp_prob: {ml_probs[sharp_idx]:.6f}")
    print(f"PyTorch blurry_prob: {pt_probs[blurry_idx]:.6f}")
    print(f"CoreML  blurry_prob: {ml_probs[blurry_idx]:.6f}")


if __name__ == "__main__":
    main()