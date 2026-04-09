import os
import json
from PIL import Image, UnidentifiedImageError

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


DATA_DIR = "data/dataset"
MODEL_SAVE_PATH = "models/best_leaf_model.pth"
CLASS_NAMES_PATH = "models/class_names.json"

BATCH_SIZE = 16
NUM_EPOCHS = 1
LR = 0.0001
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_pil_loader(path):
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


class SafeImageFolder(datasets.ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)

        valid_samples = []
        bad_files = []

        for path, target in self.samples:
            if is_valid_image(path):
                valid_samples.append((path, target))
            else:
                bad_files.append(path)

        self.samples = valid_samples
        self.imgs = valid_samples
        self.targets = [target for _, target in valid_samples]
        self.loader = safe_pil_loader

        if bad_files:
            print("\nSkipped invalid image files:")
            for file in bad_files:
                print(file)
            print(f"Total invalid files skipped: {len(bad_files)}\n")


def get_dataloaders():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    train_dataset = SafeImageFolder(
        os.path.join(DATA_DIR, "train"),
        transform=train_transform
    )

    val_dataset = SafeImageFolder(
        os.path.join(DATA_DIR, "val"),
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_dataset, val_dataset, train_loader, val_loader


def build_model(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / max(len(loader), 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def train():
    os.makedirs("models", exist_ok=True)

    train_dataset, val_dataset, train_loader, val_loader = get_dataloaders()

    if len(train_dataset) == 0:
        raise ValueError("No valid training images found in data/dataset/train")

    if len(val_dataset) == 0:
        raise ValueError("No valid validation images found in data/dataset/val")

    class_names = train_dataset.classes
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    print("Classes found:", class_names)
    print(f"Train images: {len(train_dataset)}")
    print(f"Val images: {len(val_dataset)}")

    model = build_model(len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Saved best model with val acc: {best_val_acc:.4f}")

    print("\nTraining completed.")
    print(f"Best model saved at: {MODEL_SAVE_PATH}")
    print(f"Class names saved at: {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    train()