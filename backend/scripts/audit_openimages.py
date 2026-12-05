"""Count target annotations and eligible unique images without downloading media."""
import argparse
import csv
import json
from pathlib import Path

from .prepare_openimages import TARGETS, eligible_box, verify_classes

HEADER = "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside".split(",")


def audit(path: Path, filtered_no_header: bool = False) -> dict:
    groups: dict[str, list[dict[str, str]]] = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, fieldnames=HEADER if filtered_no_header else None)
        for row in reader:
            if row["LabelName"] in TARGETS.values():
                groups.setdefault(row["ImageID"], []).append(row)
    result = {}
    for name, mid in TARGETS.items():
        rows = [row for group in groups.values() for row in group if row["LabelName"] == mid]
        eligible = [image_id for image_id, group in groups.items()
                    if len({row["LabelName"] for row in group}) == 1
                    and group[0]["LabelName"] == mid and any(eligible_box(row) for row in group)]
        result[name] = {"boxes": len(rows), "unique_images": len({row["ImageID"] for row in rows}),
                        "eligible_unique_images_before_download_license_and_phash": len(eligible)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=Path, required=True)
    for split in ("train", "validation", "test"):
        parser.add_argument("--" + split + "-boxes", type=Path, required=True)
    parser.add_argument("--filtered-no-header", action="store_true")
    args = parser.parse_args()
    verify_classes(args.classes)
    print(json.dumps({split: audit(getattr(args, split + "_boxes"), args.filtered_no_header)
                      for split in ("train", "validation", "test")}, indent=2))


if __name__ == "__main__":
    main()