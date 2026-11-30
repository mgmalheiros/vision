"""
Converts a YOLO-format dataset folder into this repository's image/COCO ZIP inputs.

The folder must have a data.yaml with train/val/test image directories and class names,
and matching YOLO .txt files under sibling labels/ directories. Split folders are kept
so 1-preparation-coco.ipynb can preserve the original train/val/test assignment.

Usage, from anywhere:
    python util/prepare-yolo-dataset.py

The default source is ../marbles and output is:
    datasets/5-marbles-full-image.zip
    datasets/5-marbles-full-annot.zip
Only files inside the configured split image/label folders are read; download caches
and other files at the dataset root are ignored.
"""

import json
import math
import pathlib
import zipfile

from PIL import Image
import yaml


ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'marbles'
DATASET_ID = '5-marbles-full'
OUTPUT_DIR = ROOT / 'datasets'

DATE_TIME = (1980, 1, 1, 0, 0, 0)
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def class_names_from_yaml(data):
    names = data.get('names')
    if isinstance(names, list):
        class_names = names
    elif isinstance(names, dict):
        try:
            ordered = sorted((int(key), value) for key, value in names.items())
        except (TypeError, ValueError) as error:
            raise SystemExit('data.yaml names must use integer class IDs') from error
        if [class_id for class_id, _ in ordered] != list(range(len(ordered))):
            raise SystemExit('data.yaml class IDs must be contiguous and start at 0')
        class_names = [name for _, name in ordered]
    else:
        raise SystemExit('data.yaml must define class names as a list or integer-keyed mapping')

    if not class_names or not all(isinstance(name, str) and name for name in class_names):
        raise SystemExit('data.yaml contains invalid or empty class names')
    if data.get('nc', len(class_names)) != len(class_names):
        raise SystemExit('data.yaml nc does not match the number of class names')
    return class_names


def resolve_split_image_dir(relative_path):
    path = pathlib.Path(relative_path)
    if path.is_absolute() or '..' in path.parts:
        raise SystemExit(f'unsafe image directory in data.yaml: {relative_path!r}')
    image_dir = (SOURCE_DIR / path).resolve()
    if not image_dir.is_relative_to(SOURCE_DIR.resolve()):
        raise SystemExit(f'image directory must be inside {SOURCE_DIR}: {relative_path!r}')
    return image_dir


def read_yolo_annotations(label_path, width, height, class_names, annotation_start_id):
    annotations = []
    text = label_path.read_text(encoding='utf-8').strip()
    if not text:
        return annotations

    for line_number, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise SystemExit(f'{label_path}:{line_number}: expected class_id x_center y_center width height')
        try:
            class_id = int(fields[0])
            x_center, y_center, box_width, box_height = map(float, fields[1:])
        except ValueError as error:
            raise SystemExit(f'{label_path}:{line_number}: invalid YOLO annotation') from error
        if not 0 <= class_id < len(class_names):
            raise SystemExit(f'{label_path}:{line_number}: class ID {class_id} is not in data.yaml')
        values = (x_center, y_center, box_width, box_height)
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
            raise SystemExit(f'{label_path}:{line_number}: coordinates must be finite and normalized to [0, 1]')
        if box_width <= 0 or box_height <= 0:
            raise SystemExit(f'{label_path}:{line_number}: box width and height must be positive')

        x_min = max(0.0, (x_center - box_width / 2) * width)
        y_min = max(0.0, (y_center - box_height / 2) * height)
        x_max = min(float(width), (x_center + box_width / 2) * width)
        y_max = min(float(height), (y_center + box_height / 2) * height)
        clipped_width = x_max - x_min
        clipped_height = y_max - y_min
        if clipped_width <= 0 or clipped_height <= 0:
            raise SystemExit(f'{label_path}:{line_number}: box is outside the image after clipping')

        annotations.append({
            'id': annotation_start_id + len(annotations),
            'image_id': None,
            'category_id': class_id + 1,
            'bbox': [x_min, y_min, clipped_width, clipped_height],
            'area': clipped_width * clipped_height,
            'segmentation': [],
            'iscrowd': 0,
        })
    return annotations


def main():
    data_yaml = SOURCE_DIR / 'data.yaml'
    if not data_yaml.is_file():
        raise SystemExit(f'data.yaml not found: {data_yaml}')
    data = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
    class_names = class_names_from_yaml(data)
    split_paths = {
        'train': data.get('train'),
        'valid': data.get('val'),
        'test': data.get('test'),
    }
    if any(not value for value in split_paths.values()):
        raise SystemExit('data.yaml must define train, val, and test image directories')

    split_data = {}
    seen_stems = set()
    for source_split, relative_image_dir in split_paths.items():
        image_dir = resolve_split_image_dir(relative_image_dir)
        label_dir = image_dir.parent / 'labels'
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise SystemExit(f'expected image and labels directories for {source_split}: {image_dir}, {label_dir}')

        image_paths = sorted(p for p in image_dir.iterdir()
                             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not image_paths:
            raise SystemExit(f'no images found in {image_dir}')
        image_stems = {image_path.stem for image_path in image_paths}
        label_stems = {label_path.stem for label_path in label_dir.glob('*.txt')}
        orphan_labels = sorted(label_stems - image_stems)
        if orphan_labels:
            raise SystemExit(f'unmatched label files in {label_dir}, e.g. {orphan_labels[:3]}')

        images = []
        annotations = []
        for image_id, image_path in enumerate(image_paths, start=1):
            if image_path.stem in seen_stems:
                raise SystemExit(f'image basename is duplicated across splits: {image_path.stem}')
            seen_stems.add(image_path.stem)

            label_path = label_dir / f'{image_path.stem}.txt'
            if not label_path.is_file():
                raise SystemExit(f'missing YOLO label file for image: {image_path}')
            with Image.open(image_path) as image:
                width, height = image.size

            images.append({
                'id': image_id,
                'file_name': image_path.name,
                'width': width,
                'height': height,
            })
            image_annotations = read_yolo_annotations(
                label_path, width, height, class_names, len(annotations) + 1,
            )
            for annotation in image_annotations:
                annotation['image_id'] = image_id
            annotations.extend(image_annotations)

        split_data[source_split] = {
            'image_dir': image_dir,
            'images': image_paths,
            'coco': {
                'info': {'description': f'{DATASET_ID} {source_split} split'},
                'licenses': [],
                'categories': [
                    {'id': class_id + 1, 'name': name, 'supercategory': 'marble'}
                    for class_id, name in enumerate(class_names)
                ],
                'images': images,
                'annotations': annotations,
            },
        }
        print(f'{source_split}: {len(images)} images, {len(annotations)} boxes')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image_zip = OUTPUT_DIR / f'{DATASET_ID}-image.zip'
    annot_zip = OUTPUT_DIR / f'{DATASET_ID}-annot.zip'
    with zipfile.ZipFile(image_zip, 'w') as archive:
        for source_split, content in split_data.items():
            for image_path in content['images']:
                relative = pathlib.PurePosixPath(source_split, 'images', image_path.name)
                info = zipfile.ZipInfo(f'{DATASET_ID}/{relative}', date_time=DATE_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, image_path.read_bytes())

    with zipfile.ZipFile(annot_zip, 'w') as archive:
        for source_split, content in split_data.items():
            relative = pathlib.PurePosixPath(source_split, '_annotations.coco.json')
            info = zipfile.ZipInfo(f'{DATASET_ID}/{relative}', date_time=DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(
                info,
                json.dumps(content['coco'], ensure_ascii=False, sort_keys=True, indent=2).encode('utf-8'),
            )

    print(f'wrote {image_zip} and {annot_zip}')


if __name__ == '__main__':
    main()
