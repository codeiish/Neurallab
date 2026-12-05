import torch
from torch.utils.data import DataLoader
from dataset import NeuralLabDataset, train_transform

dataset = NeuralLabDataset(
    root="datasets/train",
    transform=train_transform
)

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

images, labels = next(iter(loader))

print("Batch images:", images.shape)
print("Batch labels:", labels.shape)
print("Labels:", labels)
print("Image dtype:", images.dtype)
