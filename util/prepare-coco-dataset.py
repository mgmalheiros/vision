"""
Repackages a dataset downloaded in COCO format into the two-ZIP layout of this repository
(see best-practices/datasets.md), so 1-preparation-coco.ipynb can read it:

    datasets/<id>-image.zip   ->  <id>/<original relative path of every image>
    datasets/<id>-annot.zip   ->  <id>/<original relative path of every .json>

Folders such as train/, valid/ and test/ are kept, because 1-preparation-coco.ipynb uses them as the
dataset's own split. The bytes of images and annotations are not touched.

Usage, from the repository root (edit the three constants first):
    python util/prepare-coco-dataset.py

Works with a single ZIP (e.g. a Roboflow export: train/, valid/, test/ folders, each with its images and
a _annotations.coco.json) or with a ZIP of images plus a separate ZIP of annotations (SOURCE_ZIPS may list both).
"""

import pathlib
import zipfile

SOURCE_ZIPS = [pathlib.Path('~/Downloads/dataset.zip').expanduser()]
DATASET_ID = '2-seeds-full'      # '<number>-<name>-<size>'
STRIP_TOP_FOLDER = True          # drop a single wrapping folder, if the download has one

date_time = (1980, 1, 1, 0, 0, 0)  # ensure all zip entries have the same time
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')

members = []   # (relative path inside the dataset, bytes reader)
for source in SOURCE_ZIPS:
    with zipfile.ZipFile(source, 'r') as archive:
        names = [n for n in archive.namelist() if not n.endswith('/')]
        tops = {n.split('/')[0] for n in names}
        strip = STRIP_TOP_FOLDER and len(tops) == 1 and all('/' in n for n in names)
        for n in names:
            members.append((n.split('/', 1)[1] if strip else n, source, n))

images = sorted(m for m in members if m[0].lower().endswith(IMAGE_EXTENSIONS))
annots = sorted(m for m in members if m[0].lower().endswith('.json'))
print(f'{len(images)} images, {len(annots)} annotation files')
if not images or not annots:
    raise SystemExit('nothing to do: no images or no .json found (is this a COCO download?)')

out = pathlib.Path('datasets')
out.mkdir(exist_ok=True)
for suffix, selected in [('image', images), ('annot', annots)]:
    with zipfile.ZipFile(out / f'{DATASET_ID}-{suffix}.zip', 'w') as dst:
        for relative, source, original in selected:
            with zipfile.ZipFile(source, 'r') as src:
                dst.writestr(zipfile.ZipInfo(f'{DATASET_ID}/{relative}', date_time=date_time), src.read(original))
    print(f'wrote {out / f"{DATASET_ID}-{suffix}.zip"}')
