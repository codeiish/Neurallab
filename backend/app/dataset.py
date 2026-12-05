from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["airplane", "car", "rocket"]

class NeuralLabDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []

        for label, class_name in enumerate(CLASSES):
            folder = self.root / class_name

            for path in folder.glob("*"):
                if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

if __name__ == "__main__":
    dataset = NeuralLabDataset(
        root="datasets/train",
        transform=train_transform
    )

    print("Total images:", len(dataset))

    for class_id, class_name in enumerate(CLASSES):
        count = sum(1 for _, label in dataset.samples if label == class_id)
        print(f"{class_name}: {count}")

    image, label = dataset[0]

    print("Tensor shape:", image.shape)
    print("Label:", CLASSES[label])
