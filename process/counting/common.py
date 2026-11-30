"""
Shared helpers for the object-counting notebooks (process/counting/*.ipynb).

Every 2-processing-*.ipynb notebook imports this module the same way:

    import common

Locally this works because Jupyter puts a notebook's own directory on
sys.path, and process/counting/common.py sits right next to the notebooks.
On Google Colab, the "Colab-specific setup" cell of each notebook downloads
this file into the working directory before it is imported, so the same
`import common` line works unchanged in both places.

This module intentionally has no notion of "datasets" vs "Colab" — it only
deals with data that has already been prepared and downloaded to disk by the
calling notebook (see 1-preparation.ipynb). Detector notebooks (3-*)
also use the box/split helpers below.
"""

import io
import pathlib
import re
import threading
import time
import tracemalloc
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from skimage import io as skio
from skimage import util as skutil


# ---------------------------------------------------------------------------
# Prepared-dataset loading
# ---------------------------------------------------------------------------

def load_prepared_images(zip_path, names=None):
    """Read the images of a *prepared* ZIP file into memory.

    Returns a dict {name: image}, ordered the same way the ZIP was written
    (which 1-preparation.ipynb makes deterministic), where `name` is the
    file name without its extension and `image` is a uint8 grayscale ndarray.
    If `names` is given, only those images are read (e.g. the test split of a
    big dataset, instead of all of it).
    """
    wanted = None if names is None else set(names)
    images = {}
    with zipfile.ZipFile(zip_path, 'r') as archive:
        entries = [n for n in archive.namelist() if n.lower().endswith(('.jpg', '.jpeg', '.png'))]
        for entry in entries:
            name = entry.rsplit('/', 1)[-1].rsplit('.', 1)[0]
            if wanted is not None and name not in wanted:
                continue
            if name in images:
                raise ValueError(f'{zip_path}: two images are called {name!r}; '
                                 'names must be unique (check the ZIP for duplicated entries)')
            data = io.BytesIO(archive.read(entry))
            images[name] = skutil.img_as_ubyte(skio.imread(data))
    return images


def load_labels(csv_path):
    """Load the labels.csv produced by 1-preparation.ipynb.

    Columns: name, labels (comma-joined raw annotation labels),
    real_count (ground-truth object count, 'finger' already excluded).
    """
    return pd.read_csv(csv_path)


def real_count(df, name):
    """Ground-truth object count for image `name`, as a plain int.

    Raises KeyError if `name` is not present in `df`, which is preferable
    to silently returning 0: a missing row usually means the images and
    labels ZIPs are out of sync and that is worth noticing.
    """
    row = df.loc[df['name'] == name, 'real_count']
    if row.empty:
        raise KeyError(f"no labels row for image {name!r}")
    return int(row.iloc[0])


# ---------------------------------------------------------------------------
# Dataset identifiers, file layout and train/val/test splits
# ---------------------------------------------------------------------------
#
# A *dataset id* is "<number>-<name>-<size>", e.g. "1-coins-small" or
# "1-coins-full". Everything derived from it lives at a predictable place:
#
#   prepared/<id>-image.zip      grayscale images (one deterministic ZIP)
#   prepared/<id>-labels.csv     name, labels, real_count   (counting ground truth)
#   prepared/<id>-boxes.csv      one bounding box per object (for detectors)
#   prepared/<id>-splits.csv     name, group, split         (train/val/test)
#   results/<id>/<method>.yaml   one file per technique

def dataset_paths(base_folder, dataset_id):
    """Standard locations of the prepared files and the results of a dataset."""
    base = pathlib.Path(base_folder)
    return {
        'images': base / 'prepared' / f'{dataset_id}-image.zip',
        'labels': base / 'prepared' / f'{dataset_id}-labels.csv',
        'boxes': base / 'prepared' / f'{dataset_id}-boxes.csv',
        'splits': base / 'prepared' / f'{dataset_id}-splits.csv',
        'metadata': base / 'prepared' / f'{dataset_id}-metadata.yaml',
        'results_dir': base / 'results' / dataset_id,
    }


def results_path(base_folder, dataset_id, method):
    """results/<dataset_id>/<method>.yaml (creates the folder if needed)."""
    folder = dataset_paths(base_folder, dataset_id)['results_dir']
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{method}.yaml'


BOX_COLUMNS = ['name', 'label', 'xmin', 'ymin', 'xmax', 'ymax', 'img_w', 'img_h']


def load_boxes(csv_path):
    """Load a boxes.csv (columns: see BOX_COLUMNS). Images without objects have no rows."""
    return pd.read_csv(csv_path, dtype={'name': str, 'label': str})


def load_splits(csv_path):
    """Load a splits.csv (columns: name, group, split)."""
    return pd.read_csv(csv_path, dtype={'name': str, 'group': str, 'split': str})


def burst_groups(names, max_gap_seconds=12):
    """Group image names of the form "<value>_<unix time>" into capture bursts.

    The coin dataset was shot as a continuous sequence (consecutive frames are
    6 s apart in ~96% of the cases), so neighbouring frames are near-duplicates
    of the same scene. Two consecutive frames (sorted by time) belong to the same
    burst when they have the same <value> prefix and are at most `max_gap_seconds`
    apart. Splitting train/test *by burst* instead of by image avoids leaking
    near-identical frames across partitions.

    Returns a pandas Series {name: group id} (strings such as "g017").
    """
    parsed = []
    for name in names:
        m = re.match(r'^(\d+)_(\d+)$', str(name))
        if not m:
            raise ValueError(f"name {name!r} does not look like '<value>_<unix time>'")
        parsed.append((int(m.group(2)), int(m.group(1)), str(name)))
    parsed.sort()

    group_of, current, previous = {}, -1, None
    for ts, value, name in parsed:
        if previous is None or value != previous[1] or ts - previous[0] > max_gap_seconds:
            current += 1
        group_of[name] = f'g{current:03d}'
        previous = (ts, value)
    return pd.Series(group_of)


def make_group_splits(groups, fractions=(0.70, 0.15, 0.15), seed=0,
                      split_names=('train', 'val', 'test')):
    """Assign every image to a split, keeping each *group* inside a single split.

    groups : pandas Series {image name: group id}
    fractions : target fraction of *images* per split (matched greedily, so the
                real proportions are only approximate when groups are big)
    Deterministic for a given `seed`.

    Returns a DataFrame with columns name, group, split (sorted by name).
    """
    import random
    sizes = groups.value_counts()
    ids = sorted(sizes.index)
    random.Random(seed).shuffle(ids)

    total = float(sizes.sum())
    targets = [f * total for f in fractions]
    filled = [0.0] * len(split_names)
    split_of = {}
    for gid in ids:
        # place the group where the split is the emptiest relative to its target
        k = min(range(len(split_names)), key=lambda i: filled[i] / targets[i])
        split_of[gid] = split_names[k]
        filled[k] += sizes[gid]

    out = pd.DataFrame({'name': groups.index.astype(str), 'group': groups.values})
    out['split'] = out['group'].map(split_of)
    return out.sort_values('name').reset_index(drop=True)


def inherit_splits(names, csv_path, exact=False):
    """Splits of `names` read from an existing splits.csv, or None if it cannot be used.

    Splits are frozen artifacts: once an image has been assigned to train/val/test it must
    stay there, otherwise an image used for tuning in one run could be a test image in the next.
    The file is only used if it covers every name (and, with `exact=True`, nothing else).
    """
    path = pathlib.Path(csv_path)
    if not path.exists():
        return None
    reference = load_splits(path).set_index('name')
    names = [str(n) for n in names]
    if not set(names) <= set(reference.index) or (exact and set(reference.index) != set(names)):
        return None
    return reference.loc[names, ['group', 'split']].reset_index().sort_values('name').reset_index(drop=True)


def write_yolo_dataset(images_zip, boxes, splits, out_dir, class_name='object'):
    """Materialize a YOLO-format dataset on disk from the prepared files.

    Detectors need real files, so this unpacks `images_zip` into
    <out_dir>/images/<split>/ and writes one normalized label file per image in
    <out_dir>/labels/<split>/ (single class, id 0). Returns the path of the
    generated data.yaml. Safe to call again: it rewrites the files.
    """
    out_dir = pathlib.Path(out_dir)
    split_of = dict(zip(splits['name'].astype(str), splits['split']))
    by_image = {str(n): g for n, g in boxes.groupby('name')}

    for split in sorted(set(split_of.values())):
        (out_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(images_zip, 'r') as archive:
        for entry in archive.namelist():
            if not entry.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            file_name = entry.rsplit('/', 1)[-1]
            name = file_name.rsplit('.', 1)[0]
            if name not in split_of:
                continue
            split = split_of[name]
            (out_dir / 'images' / split / file_name).write_bytes(archive.read(entry))

            lines = []
            if name in by_image:
                for r in by_image[name].itertuples():
                    w, h = float(r.img_w), float(r.img_h)
                    cx, cy = (r.xmin + r.xmax) / 2 / w, (r.ymin + r.ymax) / 2 / h
                    bw, bh = (r.xmax - r.xmin) / w, (r.ymax - r.ymin) / h
                    lines.append(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
            (out_dir / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines), encoding='utf-8')

    data = {
        'path': str(out_dir.resolve()),
        'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
        'names': {0: class_name},
    }
    data_yaml = out_dir / 'data.yaml'
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    return data_yaml


def summarize_by_split(results, splits):
    """Accuracy / MAE / time of a per-image results DataFrame, broken down by split."""
    merged = results.merge(splits[['name', 'split']], left_on='image', right_on='name', how='left')
    return merged.groupby('split').agg(
        n_images=('image', 'size'),
        accuracy=('correct', 'mean'),
        mean_absolute_error=('abs_error', 'mean'),
        mean_time_seconds=('time_seconds', 'mean'),
    )


# ---------------------------------------------------------------------------
# Plotting shortcuts (v1.3) — shared verbatim across all counting notebooks
# ---------------------------------------------------------------------------

def P(a=False, title='', size=2, axis=False, cmap='inferno', interpolation='bilinear', bins=False, fontsize=12, dpi=75):
    global FIG
    if 'FIG' not in globals():
        # first subplot
        FIG = plt.figure(figsize=(size, size), dpi=dpi)
        ax = FIG.add_subplot(1, 1, 1)
    else:
        # change the geometry and add a new subplot
        n = len(FIG.axes)
        FIG.set_figwidth(FIG.get_figheight() * (n + 1))
        gs = FIG.add_gridspec(1, n + 1)
        for i in range(n):
            FIG.axes[i].set_subplotspec(gs[i])
        ax = FIG.add_subplot(gs[-1])

    ax.axis(axis)
    if title: ax.set_title(title)
    if type(a) == bool: pass
    elif type(a) == np.ndarray and bins != False:
        ax.hist(a.ravel(), bins=bins)
        ax.set_aspect(np.diff(ax.get_xlim())[0] / np.diff(ax.get_ylim())[0])
    elif type(a) == np.ndarray and a.ndim == 2: ax.imshow(a, cmap=cmap, interpolation=interpolation)
    elif type(a) == np.ndarray and a.ndim == 3: ax.imshow(a, interpolation=interpolation)
    elif type(a) == str: ax.text(0, 0, a, fontsize=fontsize, fontfamily='monospace')
    else: ax.plot(a)


def S():
    global FIG
    if 'FIG' in globals(): plt.show(); del FIG


def V(*args, **kwargs):
    P(*args, **kwargs); S()


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------
#
# Every technique notebook defines its own `detect_xxx(image) -> int` and
# then calls `evaluate_method` on a prepared dataset once it is happy with a few
# visual spot checks. This gives every notebook the same accuracy / time / memory
# columns, which is what the PIC project's "framework" needs to compare classical
# vs. ML-based techniques on equal footing (see objective 5 in the proposal).
#
# Two ways of measuring memory (argument `memory`):
#
# * "tracemalloc" (default, what the classical notebooks have always used):
#   tracks Python- and NumPy-attributed allocations. It does NOT see memory
#   allocated by C/C++ libraries outside NumPy's allocator (PyTorch tensors, for
#   example) and it slows Python code down while tracing, so it also inflates
#   `time_seconds`.
# * "rss": a background thread samples the resident set size of the process
#   (psutil) while `detect_fn` runs and reports the peak increase over the RSS
#   at the start of the call. It sees everything (PyTorch included) and does not
#   slow the call down, but it is coarse: allocators keep freed memory, so after
#   the first images the increase can be small.
#
# Both are stored in the `peak_memory_kb` column; the summary records which one
# was used in `memory_method`. Do not compare numbers produced by different methods.

class _RssSampler:
    """Samples the process RSS every few ms and remembers the peak."""

    def __init__(self, interval=0.005):
        import psutil
        self._proc = psutil.Process()
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.start_rss = self.peak = 0

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self._stop.wait(self._interval)

    def __enter__(self):
        self.start_rss = self.peak = self._proc.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.peak = max(self.peak, self._proc.memory_info().rss)
        self._stop.set()
        self._thread.join()

    @property
    def delta_kb(self):
        return max(self.peak - self.start_rss, 0) / 1024


def evaluate_method(images, df, detect_fn, method_name, parameters=None, results_path=None,
                    subset=None, memory='tracemalloc', warmup=False):
    """Run `detect_fn` over the images, score it against the ground truth in
    `df`, and optionally persist the results as YAML.

    Parameters
    ----------
    images : dict {name: image}, as returned by load_prepared_images
    df : labels dataframe, as returned by load_labels
    detect_fn : callable(image) -> int
    method_name : short human-readable name, e.g. "Canny edges"
    parameters : dict of hyperparameters used by detect_fn (for the record)
    results_path : where to write the YAML; skipped if None
    subset : optional iterable of image names; only those are evaluated
             (e.g. the test split, so every method is scored on the same images)
    memory : "tracemalloc" (default), "rss" or "none" -- see the note above
    warmup : call `detect_fn` once on the first image before timing, so lazy
             initialisation (model loading, caches) is not charged to image #1

    Returns
    -------
    (results, summary): a per-image pandas DataFrame and a summary dict.
    """
    if memory not in ('tracemalloc', 'rss', 'none'):
        raise ValueError(f'unknown memory method {memory!r}')

    truth = dict(zip(df['name'].astype(str), df['real_count'].astype(int)))
    wanted = None if subset is None else set(subset)
    names = [n for n in images if wanted is None or n in wanted]
    if not names:
        raise ValueError('no image to evaluate (is `subset` empty or out of sync with `images`?)')

    if warmup:
        detect_fn(images[names[0]])

    rows = []
    for name in names:
        image = images[name]
        if name not in truth:
            raise KeyError(f'no labels row for image {name!r}')
        gt = truth[name]

        peak_kb = float('nan')
        if memory == 'tracemalloc':
            tracemalloc.start()
            t0 = time.perf_counter()
            detected = int(detect_fn(image))
            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_kb = peak / 1024
        elif memory == 'rss':
            with _RssSampler() as sampler:
                t0 = time.perf_counter()
                detected = int(detect_fn(image))
                elapsed = time.perf_counter() - t0
            peak_kb = sampler.delta_kb
        else:
            t0 = time.perf_counter()
            detected = int(detect_fn(image))
            elapsed = time.perf_counter() - t0

        rows.append({
            'image': name,
            'real_count': gt,
            'detected_count': detected,
            'abs_error': abs(detected - gt),
            'correct': detected == gt,
            'time_seconds': elapsed,
            'peak_memory_kb': peak_kb,
        })

    results = pd.DataFrame(rows)

    summary = {
        'method': method_name,
        'parameters': parameters or {},
        'n_images': int(len(results)),
        'accuracy': float(results['correct'].mean()),
        'mean_absolute_error': float(results['abs_error'].mean()),
        'mean_time_seconds': float(results['time_seconds'].mean()),
        'mean_peak_memory_kb': float(results['peak_memory_kb'].mean()),
        'memory_method': memory,
    }

    if results_path is not None:
        payload = {'summary': summary, 'per_image': results.to_dict(orient='records')}
        with open(results_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)

    return results, summary
