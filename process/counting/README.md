# Counting disjoint objects: techniques and comparison

This folder is the PIC project *Systematic evaluation of classical and machine-learning techniques
for identifying and counting disjoint objects in images*. It shares the repository with the dataset
curation project (`curation/`, `best-practices/`), which studies the quality of the data itself.

| | this project (`process/counting/`, `results/`) | curation project (`curation/`) |
| --- | --- | --- |
| question | which technique counts best, at what cost? | is the dataset itself trustworthy? |
| unit of study | the technique | the dataset |
| uses from the other | its practices: group-aware splits, duplicate/leakage awareness, deterministic ZIPs | nothing: it only reads `datasets/` |

## Pipeline

Run the notebooks in order; every step reads what the previous one wrote.

| step | notebook | writes |
| --- | --- | --- |
| 1 | `1-preparation.ipynb` (coins, labelme) or `1-preparation-coco.ipynb` (any COCO dataset) | `prepared/<id>-{image.zip,labels.csv,boxes.csv,splits.csv,metadata.yaml}` |
| 2 | `2-processing-*.ipynb`, one per technique (classical: edges, hough, hysteresis, regions, threshold; learning-based: yolo) | `results/<id>/<technique>.yaml` |
| 3 | `3-comparison.ipynb` | `results/<id>/comparison-test.csv` and the figures |

`<id>` is `<number>-<name>-<size>`, for example `1-coins-small` (100 images, versioned) or
`1-coins-full` (6021 images, local only). To process another dataset, change `dataset_name` (and
`dataset_size`) in the first code cell of each notebook; nothing else is dataset specific, except the
hyperparameters of the classical techniques, which have to be tuned per dataset.

## Rules that make the comparison fair

* **Same input.** All techniques read the same grayscale JPEG images from `prepared/<id>-image.zip`.
* **Same ground truth.** `real_count` in `labels.csv`, which the boxes in `boxes.csv` must reproduce.
* **Splits by group.** `splits.csv` assigns whole *groups* of near-identical images (for the coins: capture
  bursts, see `common.burst_groups`) to `train`, `val` or `test`. Hyperparameters are chosen on `train`/`val`;
  the final numbers are measured on `test` by `3-comparison.ipynb`, for every technique on the same images.
* **Every result is reproducible.** Each `results/<id>/<technique>.yaml` stores the hyperparameters, a summary
  and one row per image.

## Metrics and their limits

* accuracy (exact count), within ±1, MAE, RMSE and bias of the count;
* time per image (median and 95th percentile in the comparison);
* memory: `tracemalloc` (Python/NumPy allocations only) for the classical techniques, process RSS growth for the
  detector, which `tracemalloc` cannot see. **The two are not comparable**; they are reported in separate columns.

## Files that are not versioned

`datasets/*-full-*`, `prepared/*-full-*` and `runs/` (detector weights, logs, YOLO-format copy of the data) are in
`.gitignore`. `util/prepare-full-dataset.py`, `util/prepare-coco-dataset.py` and `util/make-synthetic-dataset.py`
create the dataset ZIPs.

## Licences to be aware of

The YOLO notebook uses [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). That is fine for
research and teaching, but code or models built on it and distributed or served to others carry AGPL obligations.
The detector is isolated in `2-processing-yolo.ipynb`; a permissively licensed detector (e.g. from `torchvision`)
could replace it without touching the rest of the pipeline.
