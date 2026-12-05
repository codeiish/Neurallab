
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms

from dataset import NeuralLabDataset
from models.resnet import NeuralLabResNet

CLASSES = ["airplane", "car", "rocket"]
DEVICE = torch.device("cpu")

BATCH_SIZE = 8
EPOCHS = 10

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Real and illustration datasets
real_train = NeuralLabDataset(
    "datasets/train",
    transform=TRAIN_TRANSFORM
)

cartoon_train = NeuralLabDataset(
    "datasets/illustrations/train",
    transform=TRAIN_TRANSFORM
)

real_val = NeuralLabDataset(
    "datasets/val",
    transform=VAL_TRANSFORM
)

cartoon_val = NeuralLabDataset(
    "datasets/illustrations/val",
    transform=VAL_TRANSFORM
)

train_dataset = ConcatDataset([real_train, cartoon_train])
val_dataset = ConcatDataset([real_val, cartoon_val])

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

print("Real training images:", len(real_train))
print("Cartoon training images:", len(cartoon_train))
print("Total training images:", len(train_dataset))
print("Total validation images:", len(val_dataset))

# Load previous trained model
model = NeuralLabResNet(num_classes=3, pretrained=False)

checkpoint = torch.load(
    "models/best_resnet18.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

# Fine-tune layer4 and classifier
for param in model.parameters():
    param.requires_grad = False

for param in model.model.layer4.parameters():
    param.requires_grad = True

for param in model.model.fc.parameters():
    param.requires_grad = True

model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam([
    {
        "params": model.model.layer4.parameters(),
        "lr": 0.00001
    },
    {
        "params": model.model.fc.parameters(),
        "lr": 0.0001
    }
])

best_accuracy = 0.0
Path("models").mkdir(exist_ok=True)

for epoch in range(EPOCHS):
    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    train_accuracy = 100 * train_correct / train_total
    train_loss /= train_total

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.inference_mode():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total
    val_loss /= val_total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "accuracy": val_accuracy,
            "classes": CLASSES
        }, "models/best_resnet18_mixed.pth")

        print("New best mixed model saved!")

print("\nBest mixed validation accuracy:", best_accuracy)
