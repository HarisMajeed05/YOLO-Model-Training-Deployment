"""
convert_annotations.py

Converts the Candy Brands for Object Detection dataset's VIA-style CSV
annotations (region_shape_attributes + region_attributes columns) into
YOLO format labels, and lays out images/ + labels/ folders ready to be
fed into train_val_split.py.

Input (from Kaggle "candy-brands-for-object-detection"):
    Annotation CSV Files/
        Candy_Project_1982-2038_csv.csv
        Candy_Project_2039-2092_csv.csv
        ... (11 files total)
    Images/
        IMG_1982.JPG
        IMG_1983.JPG
        ...

Each CSV row has (relevant columns):
    filename                e.g. IMG_1982.JPG
    region_shape_attributes {"name":"rect","x":1123,"y":182,"width":1237,"height":1825}
    region_attributes       {"":{"hello":false},"candy_type":"100_Grand"}

Output:
    <output-dir>/
        images/   -- all images copied in
        labels/   -- one .txt per image, YOLO format (class cx cy w h, normalized)
        classes.txt

Usage:
    python convert_annotations.py \
        --csv-dir "C:\\path\\to\\Annotation CSV Files" \
        --images-dir "C:\\path\\to\\Images" \
        --output-dir "C:\\path\\to\\candy_dataset"

Then point train_val_split.py at --datapath <output-dir> exactly like you
did for the coin dataset.
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required. Install with: pip install Pillow")


def find_csv_files(csv_dir: Path):
    files = sorted(csv_dir.glob("*.csv"))
    if not files:
        sys.exit(f"No CSV files found in {csv_dir}")
    return files


def parse_json_field(raw: str) -> dict:
    """CSV JSON columns sometimes come double-quoted / escaped depending on
    how they were exported. Try straightforward parsing, fall back to a
    couple of common fixups."""
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(raw.replace('""', '"'))
    except json.JSONDecodeError:
        return {}


def collect_annotations(csv_files):
    """Returns dict: filename -> list of (candy_type, x, y, w, h) in pixel coords."""
    annotations = {}
    skipped = 0

    for csv_path in csv_files:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row.get("filename", "").strip()
                shape = parse_json_field(row.get("region_shape_attributes", ""))
                attrs = parse_json_field(row.get("region_attributes", ""))

                if not filename or shape.get("name") != "rect":
                    skipped += 1
                    continue

                candy_type = attrs.get("candy_type", "").strip()
                if not candy_type:
                    skipped += 1
                    continue

                try:
                    x = float(shape["x"])
                    y = float(shape["y"])
                    w = float(shape["width"])
                    h = float(shape["height"])
                except (KeyError, ValueError):
                    skipped += 1
                    continue

                annotations.setdefault(filename, []).append((candy_type, x, y, w, h))

    if skipped:
        print(f"Skipped {skipped} malformed/non-rect rows across all CSVs.")

    return annotations


def build_class_list(annotations):
    classes = set()
    for boxes in annotations.values():
        for candy_type, *_ in boxes:
            classes.add(candy_type)
    return sorted(classes)


def convert(args):
    csv_dir = Path(args.csv_dir)
    images_dir = Path(args.images_dir)
    out_dir = Path(args.output_dir)
    out_images = out_dir / "images"
    out_labels = out_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    csv_files = find_csv_files(csv_dir)
    print(f"Found {len(csv_files)} CSV files.")

    annotations = collect_annotations(csv_files)
    print(f"Parsed annotations for {len(annotations)} images.")

    classes = build_class_list(annotations)
    class_to_idx = {name: i for i, name in enumerate(classes)}
    print(f"Found {len(classes)} candy classes: {classes}")

    (out_dir / "classes.txt").write_text("\n".join(classes), encoding="utf-8")

    written = 0
    missing_images = []
    bad_images = []

    for filename, boxes in annotations.items():
        src_image = images_dir / filename
        if not src_image.exists():
            # try case-insensitive match
            matches = list(images_dir.glob(filename.split(".")[0] + ".*"))
            if matches:
                src_image = matches[0]
            else:
                missing_images.append(filename)
                continue

        try:
            with Image.open(src_image) as im:
                img_w, img_h = im.size
        except Exception:
            bad_images.append(filename)
            continue

        lines = []
        for candy_type, x, y, w, h in boxes:
            # VIA rect coords are top-left x,y + width,height in pixels.
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h

            # clip to [0,1] in case of any annotation slightly outside bounds
            cx, cy, nw, nh = (max(0.0, min(1.0, v)) for v in (cx, cy, nw, nh))

            class_idx = class_to_idx[candy_type]
            lines.append(f"{class_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        label_name = Path(filename).stem + ".txt"
        (out_labels / label_name).write_text("\n".join(lines), encoding="utf-8")

        dest_image = out_images / src_image.name
        if not dest_image.exists():
            shutil.copy2(src_image, dest_image)

        written += 1

    print(f"\nDone. Wrote {written} label files to {out_labels}")
    if missing_images:
        print(f"WARNING: {len(missing_images)} images referenced in CSVs were not found in {images_dir}:")
        for m in missing_images[:10]:
            print(f"  - {m}")
        if len(missing_images) > 10:
            print(f"  ... and {len(missing_images) - 10} more")
    if bad_images:
        print(f"WARNING: {len(bad_images)} images failed to open (corrupt/unsupported):")
        for b in bad_images[:10]:
            print(f"  - {b}")

    print(f"\nNext steps:")
    print(f"1. Update data.yaml: nc={len(classes)}")
    print(f"   names: {classes}")
    print(f"2. Run train_val_split.py --datapath \"{out_dir}\" --train-pct 0.8")


def main():
    parser = argparse.ArgumentParser(description="Convert candy dataset VIA CSV annotations to YOLO format.")
    parser.add_argument("--csv-dir", required=True, help="Folder containing the annotation CSV files")
    parser.add_argument("--images-dir", required=True, help="Folder containing the source images")
    parser.add_argument("--output-dir", required=True, help="Where to write images/, labels/, classes.txt")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()