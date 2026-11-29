"""
Generates a *synthetic* counting dataset: roughly spherical seeds (or marbles) lying on a plain,
differently coloured background, never overlapping. The ground truth is exact by construction.

Why it exists
  * the project proposal allows "real or synthetic data";
  * it is an "easy" reference point (what a method achieves when the scene is ideal);
  * it lets every notebook be tested end to end without downloading anything.

It is NOT a substitute for a real dataset: it has no sensor noise, no lens distortion and no
real texture, and a method that scores well here may still fail on real photos.

Output (same two-ZIP layout as datasets/1-coins-small-*.zip; the annotations are COCO JSON):
    datasets/3-synthetic-<size>-image.zip   ->  3-synthetic-<size>/img_0000.jpg ...
    datasets/3-synthetic-<size>-annot.zip   ->  3-synthetic-<size>/instances.json

Usage, from the repository root:
    python util/make-synthetic-dataset.py            # writes 'small' (100 images) and 'full' (1000)
Both sizes are deterministic (fixed seed). Both ZIPs are small enough to be versioned, but the
'full' ones are gitignored by default like the other full datasets; change .gitignore to share them.
"""

import io
import json
import pathlib
import zipfile

import numpy as np
from PIL import Image

SIZES = {'small': 100, 'full': 1000}
WIDTH, HEIGHT = 640, 480
SEED = 0

BACKGROUNDS = [(40, 90, 170), (236, 236, 232), (60, 140, 80), (200, 180, 140)]  # blue, white, green, beige
SEED_COLORS = [(120, 70, 30), (222, 190, 60), (55, 42, 36), (170, 60, 40)]       # brown, yellow, dark, red
LIGHT = np.array([-0.4, -0.5, 0.77])
LIGHT /= np.linalg.norm(LIGHT)

date_time = (1980, 1, 1, 0, 0, 0)  # deterministic ZIP entries


def make_image(rng):
    """One scene; returns the RGB uint8 image and the list of (x, y, w, h) boxes."""
    bg = np.array(BACKGROUNDS[rng.integers(len(BACKGROUNDS))], dtype=float)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    illumination = 1.0 + 0.10 * ((xx / WIDTH - 0.5) * rng.uniform(-1, 1) + (yy / HEIGHT - 0.5) * rng.uniform(-1, 1))
    image = bg[None, None, :] * illumination[..., None]

    base_color = np.array(SEED_COLORS[rng.integers(len(SEED_COLORS))], dtype=float)
    base_radius = rng.uniform(9, 17)
    n_target = int(rng.integers(5, 61))

    placed, boxes = [], []
    for _ in range(n_target * 30):
        if len(placed) == n_target:
            break
        r = base_radius * rng.uniform(0.85, 1.15)
        x, y = rng.uniform(r + 6, WIDTH - r - 6), rng.uniform(r + 6, HEIGHT - r - 6)
        if all((x - px) ** 2 + (y - py) ** 2 >= (r + pr + 5) ** 2 for px, py, pr in placed):  # no overlap, no touching
            placed.append((x, y, r))

    for x, y, r in placed:
        color = np.clip(base_color * rng.uniform(0.85, 1.15, size=3), 0, 255)
        x0, x1 = int(x - r - 5), int(x + r + 5)
        y0, y1 = int(y - r - 5), int(y + r + 5)
        gx, gy = np.arange(x0, x1)[None, :], np.arange(y0, y1)[:, None]

        # soft contact shadow, slightly displaced away from the light
        d_shadow = np.hypot(gx - (x + 0.20 * r), gy - (y + 0.25 * r))
        shadow = np.clip((r * 1.05 - d_shadow) / 3.0, 0, 1) * 0.35
        image[y0:y1, x0:x1] *= (1 - shadow)[..., None]

        # sphere: Lambert shading + a small specular highlight
        dx, dy = gx - x, gy - y
        d = np.hypot(dx, dy)
        nz = np.sqrt(np.clip(1 - (d / r) ** 2, 0, 1))
        normal = np.stack([dx / r + 0 * dy, dy / r + 0 * dx, nz], axis=-1)
        lambert = np.clip(normal @ LIGHT, 0, 1)
        halfway = LIGHT + np.array([0, 0, 1.0])
        halfway /= np.linalg.norm(halfway)
        specular = np.clip(normal @ halfway, 0, 1) ** 40
        shaded = color[None, None, :] * (0.30 + 0.70 * lambert[..., None]) + 90 * specular[..., None]
        alpha = np.clip(r - d + 0.5, 0, 1)[..., None]     # anti-aliased edge
        image[y0:y1, x0:x1] = image[y0:y1, x0:x1] * (1 - alpha) + shaded * alpha

        boxes.append((x - r, y - r, 2 * r, 2 * r))

    image += rng.normal(0, 2.5, image.shape)            # sensor-like noise
    return np.clip(image, 0, 255).astype(np.uint8), boxes


def jpeg_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='JPEG', quality=92)
    return buffer.getvalue()


def build(size_name, n_images):
    rng = np.random.default_rng(SEED)
    dataset_id = f'3-synthetic-{size_name}'
    images, annotations = [], []
    out = pathlib.Path('datasets')
    out.mkdir(exist_ok=True)

    with zipfile.ZipFile(out / f'{dataset_id}-image.zip', 'w') as image_zip:
        for i in range(n_images):
            array, boxes = make_image(rng)
            file_name = f'img_{i:04d}.jpg'
            image_zip.writestr(zipfile.ZipInfo(f'{dataset_id}/{file_name}', date_time=date_time), jpeg_bytes(array))
            images.append({'id': i, 'file_name': file_name, 'width': WIDTH, 'height': HEIGHT})
            for x, y, w, h in boxes:
                annotations.append({
                    'id': len(annotations), 'image_id': i, 'category_id': 1,
                    'bbox': [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    'area': round(float(np.pi * (w / 2) ** 2), 2), 'iscrowd': 0,
                })

    coco = {'images': images, 'annotations': annotations, 'categories': [{'id': 1, 'name': 'seed'}]}
    with zipfile.ZipFile(out / f'{dataset_id}-annot.zip', 'w') as annot_zip:
        annot_zip.writestr(zipfile.ZipInfo(f'{dataset_id}/instances.json', date_time=date_time),
                           json.dumps(coco, indent=1))
    counts = np.bincount([a['image_id'] for a in annotations], minlength=n_images)
    print(f'{dataset_id}: {n_images} images, {len(annotations)} seeds '
          f'(per image: min {counts.min()}, mean {counts.mean():.1f}, max {counts.max()})')


if __name__ == '__main__':
    for name, n in SIZES.items():
        build(name, n)
