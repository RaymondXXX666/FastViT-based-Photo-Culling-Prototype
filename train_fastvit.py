from pathlib import Path
import random
import shutil

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import timm
from sklearn.metrics import classification_report, confusion_matrix


# =========================
# Basic config
# =========================
RAW_DATA_DIR = Path("blur_dataset")
WORK_DATA_DIR = Path("data_fastvit")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MODEL_NAME = "fastvit_t8.apple_in1k"
NUM_CLASSES = 2

BATCH_SIZE = 16
EPOCHS = 4
LR = 3e-4
SEED = 42

CLASS_MAP = {
    "sharp": "sharp",
    "defocused_blurred": "blurry",
    "motion_blurred": "blurry",
}

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# =========================
# Data preparation
# =========================
def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


def prepare_dataset(train_ratio=0.8, val_ratio=0.1):
    """
    Convert this structure:

    blur_dataset/
      sharp/
      defocused_blurred/
      motion_blurred/

    into:

    data_fastvit/
      train/
        sharp/
        blurry/
      val/
        sharp/
        blurry/
      test/
        sharp/
        blurry/
    """

    if WORK_DATA_DIR.exists():
        print(f"{WORK_DATA_DIR} already exists. Skip rebuilding dataset.")
        return

    random.seed(SEED)

    for split in ["train", "val", "test"]:
        for cls in ["sharp", "blurry"]:
            (WORK_DATA_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    all_samples = []

    for source_folder, target_label in CLASS_MAP.items():
        source_path = RAW_DATA_DIR / source_folder

        if not source_path.exists():
            print(f"Warning: folder not found: {source_path}")
            continue

        image_paths = [p for p in source_path.rglob("*") if p.is_file() and is_image_file(p)]

        for p in image_paths:
            all_samples.append((p, target_label))

    random.shuffle(all_samples)

    # Split per class to avoid imbalance in val/test
    by_class = {"sharp": [], "blurry": []}
    for path, label in all_samples:
        by_class[label].append(path)

    for label, paths in by_class.items():
        random.shuffle(paths)

        n = len(paths)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        split_map = {
            "train": paths[:n_train],
            "val": paths[n_train:n_train + n_val],
            "test": paths[n_train + n_val:],
        }

        for split, split_paths in split_map.items():
            for src_path in split_paths:
                dst_name = f"{src_path.parent.name}_{src_path.name}"
                dst_path = WORK_DATA_DIR / split / label / dst_name
                shutil.copy2(src_path, dst_path)

    print("Dataset prepared:")
    for split in ["train", "val", "test"]:
        for label in ["sharp", "blurry"]:
            count = len(list((WORK_DATA_DIR / split / label).glob("*")))
            print(f"{split}/{label}: {count}")


# =========================
# Dataloaders
# =========================
def build_loaders():
    train_tfms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    train_ds = datasets.ImageFolder(WORK_DATA_DIR / "train", transform=train_tfms)
    val_ds = datasets.ImageFolder(WORK_DATA_DIR / "val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(WORK_DATA_DIR / "test", transform=eval_tfms)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader, train_ds.classes


# =========================
# Train / evaluate
# =========================
def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)

            total_loss += loss.item() * images.size(0)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)

    return avg_loss, acc, y_true, y_pred


def main():
    print("Device:", DEVICE)

    prepare_dataset()

    train_loader, val_loader, test_loader, classes = build_loaders()
    print("Classes:", classes)

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=NUM_CLASSES,
    )

    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    best_val_acc = 0.0
    best_path = MODEL_DIR / "fastvit_blur_classifier_e4.pt"

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for images, labels in loop:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            loop.set_postfix(loss=loss.item())

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)

        print(
            f"Epoch {epoch + 1}: "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_name": MODEL_NAME,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                },
                best_path,
            )
            print(f"Saved best model to {best_path}")

    print("\nLoading best model for final test evaluation...")

    checkpoint = torch.load(best_path, map_location=DEVICE)
    model = timm.create_model(
        checkpoint["model_name"],
        pretrained=False,
        num_classes=len(checkpoint["classes"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)

    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion)

    print("\nFinal Test Result")
    print("Test loss:", round(test_loss, 4))
    print("Test accuracy:", round(test_acc, 4))
    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=classes))


if __name__ == "__main__":
    main()