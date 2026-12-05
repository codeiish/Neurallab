
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from dataset import NeuralLabDataset
from models.resnet import NeuralLabResNet

# Configuration
CLASSES = ["airplane", "car", "rocket"]
DEVICE = torch.device("cpu")
MODEL_PATH = Path("models/best_resnet18.pth")

# Preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Validation dataset
dataset = NeuralLabDataset(
    root="datasets/val",
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

# Load model
model = NeuralLabResNet(
    num_classes=3,
    pretrained=False
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

# Inference
y_true = []
y_pred = []

with torch.inference_mode():
    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.tolist())
        y_pred.extend(predictions.cpu().tolist())

# Classification report
print("\nClassification Report:\n")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2],
    target_names=CLASSES,
    zero_division=0
))

# Confusion Matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2]
)

print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

display.plot(cmap="Blues", values_format="d")
plt.title("NeuralLab - ResNet18 Evaluation")
plt.tight_layout()

Path("evaluation").mkdir(exist_ok=True)

plt.savefig(
    "evaluation/confusion_matrix.png",
    dpi=150
)

print("\nConfusion matrix saved:")
print("evaluation/confusion_matrix.png")
