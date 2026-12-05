"""Reproducible CPU fine-tuning; no synthetic data, inferred metrics or fallback."""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import json
import random
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

from app.contracts import CLASSES, Metadata, Metrics
from app.model import file_sha256
from app.preprocessing import prepare_training_image, preprocess
from scripts.prepare_openimages import SPLITS, check_counts, dataset_hash


def seed_everything(seed: int) -> None:
    """Deterministic CPU reference; repeatability requires pinned environment/data."""
    if not 0 <= seed <= 4294967295:
        raise ValueError('Seed must be an unsigned 32-bit integer')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)


def transform(image: Image.Image) -> torch.Tensor:
    return preprocess(prepare_training_image(image)).squeeze(0)


def validate_dataset(root: Path) -> dict[str, Any]:
    """Check manifest, class order, split counts, provenance and path coverage."""
    manifest = json.loads((root / 'dataset.json').read_text())
    if manifest.get('schema_version') != 1 or manifest.get('source') != 'Open Images V7' or manifest.get('classes') != list(CLASSES):
        raise ValueError('Invalid or non-Open-Images dataset manifest')
    actual = {f'{s}/{c}': len(list((root / s / c).glob('*.png'))) for s in SPLITS for c in CLASSES}
    check_counts(actual)
    if actual != manifest.get('counts') or dataset_hash(root) != manifest.get('data_hash'):
        raise ValueError('Dataset counts/hash differ from preparation manifest')
    expected_paths = {p.relative_to(root).as_posix() for p in root.glob('*/*/*.png')}
    declared_paths: set[str] = set()
    ids: set[str] = set()
    with (root / 'ATTRIBUTION.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            path = row['path']
            if path in declared_paths or row['ImageID'] in ids or path not in expected_paths:
                raise ValueError('Duplicate image/provenance or invalid attributed path')
            if path != f"{row['split']}/{row['class']}/{row['ImageID']}.png" or any(not row[k].strip() for k in ('OriginalURL', 'Author', 'License', 'modifications')):
                raise ValueError('Incomplete attribution')
            declared_paths.add(path)
            ids.add(row['ImageID'])
    if declared_paths != expected_paths:
        raise ValueError('Attribution does not cover the dataset exactly')
    return manifest


def accuracy(network: torch.nn.Module, loader: DataLoader) -> float:
    network.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            correct += int((network(images).argmax(1) == labels).sum())
            total += labels.numel()
    if not total:
        raise ValueError('Empty evaluation split')
    return correct / total


def train(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.batch_size < 2 or not np.isfinite(args.lr) or args.lr <= 0 or not args.version.strip():
        raise ValueError('Need epochs>=1, batch-size>=2, finite lr>0 and nonblank version')
    if args.output.exists():
        raise ValueError('Output exists; refuse to overwrite artifacts')
    seed_everything(args.seed)
    manifest = validate_dataset(args.data)
    datasets = {s: ImageFolder(args.data / s, transform=transform) for s in SPLITS}
    for dataset in datasets.values():
        if dataset.classes != list(CLASSES) or any(Path(p).suffix != '.png' for p, _ in dataset.samples):
            raise ValueError('Unexpected classes or non-PNG training data')
    generator = torch.Generator().manual_seed(args.seed)
    # BatchNorm cannot train on a singleton final batch; retain all evaluation rows.
    loaders = {s: DataLoader(d, batch_size=args.batch_size, shuffle=s == 'train', drop_last=s == 'train', generator=generator, num_workers=0) for s, d in datasets.items()}
    network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    network.fc = torch.nn.Linear(network.fc.in_features, 3)
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr)
    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(args.epochs):
        network.train()
        for images, labels in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(network(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss; refusing to publish')
            loss.backward()
            optimizer.step()
        score = accuracy(network, loaders['validation'])
        print(json.dumps({'epoch': epoch + 1, 'val_accuracy': score}), flush=True)
        if score > best_accuracy:
            best_accuracy = score
            best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
    assert best_state is not None
    network.load_state_dict(best_state)
    test_accuracy = accuracy(network, loaders['test'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.training-', dir=args.output.parent))
    try:
        checkpoint = stage / 'model.pt'
        torch.save(network.state_dict(), checkpoint)
        meta = Metadata(version=args.version, metrics=Metrics(val_accuracy=best_accuracy, test_accuracy=test_accuracy), trained_at=datetime.now(timezone.utc), contract_version='1', data_hash=manifest['data_hash'], checkpoint_sha256=file_sha256(checkpoint), seed=args.seed)
        (stage / 'model_meta.json').write_text(meta.model_dump_json(indent=2) + '\n')
        (stage / 'training_config.json').write_text(json.dumps({'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr, 'seed': args.seed, 'torch': torch.__version__, 'initial_weights': 'IMAGENET1K_V1', 'device': 'cpu', 'selection': 'highest validation accuracy; earliest tie'}, indent=2) + '\n')
        stage.rename(args.output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--version', required=True)
    p.add_argument('--seed', type=int, default=2025)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    return p


if __name__ == '__main__':
    train(parser().parse_args())
