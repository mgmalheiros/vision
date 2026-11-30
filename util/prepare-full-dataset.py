"""
Reorganizes the full "regression" dataset (6021 images) downloaded from
https://ieee-dataport.org/open-access/brazilian-coin-detection-dataset into the
same two-ZIP layout as datasets/1-coins-small-*.zip, so it can be used as
`dataset_size = 'full'` in 1-preparation.ipynb.

The downloaded ZIP has LabelMe JSON files in a top-level folder and a second
copy of each image in `coco/JPEGImages/`. The JSON annotations correspond to
the latter images; the top-level JPGs are a separate copy with the same names.
This script packages the COCO JPEGs with the top-level JSON files.

Usage: edit SOURCE_ZIP/SOURCE_PREFIX below if needed, then run from the
repository root:
    python prepare-full-dataset.py

Output (both gitignored, see .gitignore):
    datasets/1-coins-full-image.zip
    datasets/1-coins-full-annot.zip
"""

from collections import Counter
import pathlib
import zipfile

SOURCE_ZIP = pathlib.Path('regression.zip').expanduser()
SOURCE_PREFIX = 'regression/'  # top-level folder inside SOURCE_ZIP

DATASET_NAME = '1-coins-full'
OUTPUT_IMAGE_ZIP = pathlib.Path('datasets') / f'{DATASET_NAME}-image.zip'
OUTPUT_ANNOT_ZIP = pathlib.Path('datasets') / f'{DATASET_NAME}-annot.zip'

date_time = (1980, 1, 1, 0, 0, 0)  # ensure all zip entries have the same time
source_root = pathlib.PurePosixPath(SOURCE_PREFIX.rstrip('/'))
source_image_dir = source_root / 'coco' / 'JPEGImages'

OUTPUT_IMAGE_ZIP.parent.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(SOURCE_ZIP, 'r') as src:
    names = [pathlib.PurePosixPath(n) for n in src.namelist()
             if not pathlib.PurePosixPath(n).name.startswith('._')]  # skip macOS resource forks
    image_names = sorted(str(n) for n in names
                         if n.parent == source_image_dir and n.suffix.lower() == '.jpg')
    annot_names = sorted(str(n) for n in names
                         if n.parent == source_root and n.suffix.lower() == '.json')

    if not image_names or not annot_names:
        raise SystemExit(f'no images found in {source_image_dir} or annotations in {source_root}')

    for kind, group in [('image', image_names), ('annotation', annot_names)]:
        counts = Counter(pathlib.PurePosixPath(n).stem for n in group)
        duplicated = sorted(stem for stem, count in counts.items() if count > 1)
        if duplicated:
            raise SystemExit(f'{len(duplicated)} {kind} names appear more than once, e.g. {duplicated[:3]}; '
                             'inspect them and decide which version to keep before preparing the dataset')
    if ({pathlib.PurePosixPath(n).stem for n in image_names}
            != {pathlib.PurePosixPath(n).stem for n in annot_names}):
        raise SystemExit('images and annotations do not match one to one')

    print(f'{SOURCE_ZIP.name}: {len(image_names)} images, {len(annot_names)} annotations')

    with zipfile.ZipFile(OUTPUT_IMAGE_ZIP, 'w') as dst:
        for name in image_names:
            output_name = f'{DATASET_NAME}/{pathlib.PurePosixPath(name).name}'
            dst.writestr(zipfile.ZipInfo(output_name, date_time=date_time), src.read(name))

    with zipfile.ZipFile(OUTPUT_ANNOT_ZIP, 'w') as dst:
        for name in annot_names:
            output_name = f'{DATASET_NAME}/{pathlib.PurePosixPath(name).name}'
            dst.writestr(zipfile.ZipInfo(output_name, date_time=date_time), src.read(name))

print(f'wrote {OUTPUT_IMAGE_ZIP} and {OUTPUT_ANNOT_ZIP}')
