"""Filter official Open Images boxes into attributed, deduplicated class crops.

No network fetching, invented annotations, category substitution or split mixing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import imagehash
from PIL import Image

TARGETS = {'Airplane': '/m/0cmf2', 'Car': '/m/0k4j', 'Rocket': '/m/09rvcxw'}
OFFICIAL_NAMES = {'Airplane': 'Fixed-wing aircraft', 'Car': 'Car', 'Rocket': 'Rocket'}
SPLITS = ('train', 'validation', 'test')
CLASSES = ('airplane', 'car', 'rocket')


def verify_classes(path: Path) -> None:
    """Require exact ID/name matches from the official, unmodified CSV."""
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.reader(stream))
    if any(len(row) != 2 for row in rows) or len({row[0] for row in rows}) != len(rows):
        raise ValueError('Malformed or duplicate official class descriptions')
    names = dict(rows)
    for name, mid in TARGETS.items():
        if names.get(mid) != OFFICIAL_NAMES[name]:
            raise ValueError(f'Official class mismatch: {mid} must be {OFFICIAL_NAMES[name]}, got {names.get(mid)!r}. Abort; do not substitute.')


def eligible_box(row: dict[str, str]) -> tuple[float, float, float, float] | None:
    """Only human xclick annotations, clean flags and >=10% original area."""
    if row['Source'] != 'xclick' or float(row['Confidence']) != 1:
        return None
    if any(float(row[key]) != 0 for key in ('IsGroupOf', 'IsDepiction', 'IsTruncated')):
        return None
    x0, y0, x1, y1 = (float(row[key]) for key in ('XMin', 'YMin', 'XMax', 'YMax'))
    if not all(math.isfinite(x) for x in (x0, y0, x1, y1)):
        return None
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or (x1-x0)*(y1-y0) < .1:
        return None
    return x0, y0, x1, y1


def crop_box(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """10% of box width/height on each side, clipped to original bounds."""
    x0, y0, x1, y1 = box
    dx, dy = .1*(x1-x0), .1*(y1-y0)
    w, h = image.size
    return image.convert('RGB').crop((max(0, math.floor((x0-dx)*w)), max(0, math.floor((y0-dy)*h)), min(w, math.ceil((x1+dx)*w)), min(h, math.ceil((y1+dy)*h))))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_hash(root: Path) -> str:
    """Hash stable relative paths, crop bytes, and exact attribution bytes."""
    digest = hashlib.sha256()
    paths = sorted(root.glob('*/*/*.png'))
    paths.append(root / 'ATTRIBUTION.csv')
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        digest.update(bytes.fromhex(file_hash(path)))
    return digest.hexdigest()


def check_counts(counts: dict[str, int]) -> None:
    if counts['train/rocket'] < 400:
        raise ValueError(f"Only {counts['train/rocket']} filtered Rocket training crops; >=400 required. No substitution permitted.")
    if any(counts[f'{split}/{label}'] < 1 for split in SPLITS for label in CLASSES):
        raise ValueError('Every official split must contain every target class')


def read_boxes(path: Path) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = {}
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'ImageID', 'LabelName', 'Source', 'Confidence', 'IsGroupOf', 'IsDepiction', 'IsTruncated', 'XMin', 'XMax', 'YMin', 'YMax'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing bounding-box columns: {path}')
        for row in reader:
            if row['LabelName'] in TARGETS.values():
                # Preserve all target boxes, even ineligible ones, for multi-target exclusion.
                groups.setdefault(row['ImageID'], []).append(row)
    return groups


def prepare(args: argparse.Namespace) -> dict[str, int]:
    verify_classes(args.classes)
    if args.cap < 400 or not 0 <= args.phash_distance <= 16:
        raise ValueError('cap must be >=400; phash-distance must be 0..16')
    if args.output.exists():
        raise ValueError('Output exists; refuse to mix datasets')
    with args.attribution.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'ImageID', 'OriginalURL', 'Author', 'License'}.issubset(reader.fieldnames or []):
            raise ValueError('Attribution requires ImageID,OriginalURL,Author,License')
        attrs = {}
        for row in reader:
            if row['ImageID'] in attrs:
                raise ValueError('Duplicate attribution ImageID')
            attrs[row['ImageID']] = row
    mapping = {mid: name.lower() for name, mid in TARGETS.items()}
    counts = {f'{split}/{label}': 0 for split in SPLITS for label in CLASSES}
    seen_hashes: list[imagehash.ImageHash] = []
    seen_ids: set[str] = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the destination filesystem, publish only after all quality gates pass.
    stage = Path(tempfile.mkdtemp(prefix='.openimages-', dir=args.output.parent))
    fields = ['path', 'ImageID', 'OriginalURL', 'Author', 'License', 'split', 'class', 'modifications']
    try:
        with (stage / 'ATTRIBUTION.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            # Holdouts win dedup ties; no holdout image ever moves into training.
            for split in ('test', 'validation', 'train'):
                for image_id, rows in sorted(read_boxes(getattr(args, split + '_boxes')).items()):
                    if len({r['LabelName'] for r in rows}) != 1 or image_id in seen_ids:
                        continue
                    if len(image_id) != 16 or any(c not in '0123456789abcdef' for c in image_id):
                        raise ValueError('Invalid official ImageID')
                    label = mapping[rows[0]['LabelName']]
                    key = f'{split}/{label}'
                    boxes = [box for row in rows if (box := eligible_box(row)) is not None]
                    if not boxes or counts[key] >= args.cap:
                        continue
                    attr = attrs.get(image_id)
                    if not attr or any(not attr.get(k, '').strip() for k in ('OriginalURL', 'Author', 'License')):
                        raise ValueError(f'Missing attribution for {image_id}')
                    box = max(boxes, key=lambda b: ((b[2]-b[0])*(b[3]-b[1]), b))
                    with Image.open(args.source / split / f'{image_id}.jpg') as original:
                        crop = crop_box(original, box)
                    fingerprint = imagehash.phash(crop)
                    if any(fingerprint - previous <= args.phash_distance for previous in seen_hashes):
                        continue
                    seen_hashes.append(fingerprint)
                    seen_ids.add(image_id)
                    relative = f'{split}/{label}/{image_id}.png'
                    destination = stage / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(destination)
                    writer.writerow({'path': relative, 'ImageID': image_id, **{k: attr[k] for k in ('OriginalURL', 'Author', 'License')}, 'split': split, 'class': label, 'modifications': 'largest eligible box; 10% margin per side; RGB PNG'})
                    counts[key] += 1
        check_counts(counts)
        manifest: dict[str, Any] = {'schema_version': 1, 'source': 'Open Images V7', 'classes': list(CLASSES), 'counts': counts, 'cap': args.cap, 'phash_distance': args.phash_distance, 'data_hash': dataset_hash(stage), 'inputs_sha256': {name: file_hash(getattr(args, name)) for name in ('classes', 'attribution', 'train_boxes', 'validation_boxes', 'test_boxes')}}
        (stage / 'dataset.json').write_text(json.dumps(manifest, indent=2) + '\n')
        stage.rename(args.output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return counts


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('classes', 'source', 'attribution', 'output', 'train-boxes', 'validation-boxes', 'test-boxes'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--cap', type=int, default=2000)
    p.add_argument('--phash-distance', type=int, default=6)
    return p


if __name__ == '__main__':
    print(json.dumps(prepare(parser().parse_args()), indent=2))
