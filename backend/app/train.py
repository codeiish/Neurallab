
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm

from dataset import NeuralLabDataset
from models.resnet import NeuralLabResNet

# Configuration
CLASSES = ["airplane", "car", "rocket"]
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Image preprocessing
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = train_transform

# Datasets
train_dataset = NeuralLabDataset(
    root="datasets/train",
    transform=train_transform
)

val_dataset = NeuralLabDataset(
    root="datasets/val",
    transform=val_transform
)

# DataLoaders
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

# Model
model = NeuralLabResNet(num_classes=3, pretrained=True)
model.to(DEVICE)

# Freeze feature extractor
for param in model.model.parameters():
    param.requires_grad = False

# Train classification head only
for param in model.model.fc.parameters():
    param.requires_grad = True

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.model.fc.parameters(),
    lr=LEARNING_RATE
)

best_accuracy = 0.0

# Training loop
for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    train_accuracy = 100 * correct / total
    train_loss /= len(train_loader)

    # Validation
    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_total += labels.size(0)
            val_correct += (predictions == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total
    val_loss /= len(val_loader)

    print(f"\nEpoch: {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "accuracy": best_accuracy,
            "classes": CLASSES
        }, MODEL_DIR / "best_resnet18.pth")

        print("Best model saved!")

print("\nTraining completed!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")

