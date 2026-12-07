"""Export all test categories with PFF relative texture inside landmark masks.

Use generate_clean_landmarks.py on this exact clean test directory first.
Uses the PFF project's random_get_hull/get_blend_mask; no whole-image fallback.
Requires the original PFF environment plus Pillow. Saves binary generation masks
and verifies that pixels outside the mask are identical to the clean source.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile

import numpy as np
from PIL import Image


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            import torch
            return lambda data: torch.load(io.BytesIO(data), map_location='cpu')
        return super().find_class(module, name)


def load_texture(path):
    with path.open('rb') as stream:
        value = CPUUnpickler(stream).load()
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim != 4 or value.shape[:2] != (1, 3) or not np.isfinite(value).all():
        raise ValueError(f'Invalid [1,3,H,W] texture: {path}')
    return value[0].transpose(1, 2, 0).astype(np.float32)


def save_png(image, destination, temporary_dir):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=temporary_dir, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            Image.fromarray(image).save(stream, format='PNG')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def binary_mask(value, height, width):
    value = np.asarray(value)
    if value.ndim == 3 and value.shape[2] in (1, 3):
        value = value[:, :, 0]
    if value.shape != (height, width) or not np.isfinite(value).all():
        raise ValueError('Invalid landmark mask shape or values')
    mask = value != 0  # Original lm_mode=i_e: inner area plus edge.
    if not mask.any():
        raise ValueError('Empty landmark mask; whole-image fallback disabled')
    if mask.all():
        raise ValueError('Mask covers entire image; inspect landmarks; export rejected')
    return mask


def embed_face(image, texture, mask, ratio):
    clean = image.astype(np.float32)
    modified = np.clip(clean + texture * 255.0 * (clean / 255.0) * ratio, 0, 255).astype(np.uint8)
    result = image.copy()
    result[mask] = modified[mask]
    changed = np.any(result != image, axis=2)
    if not changed.any():
        raise ValueError('No pixel changed; not saving as poisoned')
    if not np.array_equal(result[~mask], image[~mask]):
        raise RuntimeError('Pixels outside landmark mask changed')
    return result, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-dir', required=True, type=Path)
    parser.add_argument('--landmark-dir', required=True, type=Path)
    parser.add_argument('--cache-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--pff-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--blended-ratio', type=float, default=0.05)
    parser.add_argument('--max-kernel', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--preview-count', type=int, default=20)
    args = parser.parse_args()
    if not 0 < args.blended_ratio <= 1 or args.max_kernel <= 0 or args.max_kernel % 2 == 0:
        parser.error('Ratio must be in (0,1]; max-kernel must be positive and odd')
    if args.limit < 0 or args.preview_count < 0:
        parser.error('Counts must be nonnegative')
    clean = args.clean_dir.resolve()
    base = args.landmark_dir.resolve()
    out = args.output_dir.resolve()
    source = args.pff_root.resolve() / 'src'
    if not clean.is_dir() or not source.is_dir() or not (base / 'manifest.csv').is_file():
        parser.error('Check clean-dir, landmark-dir/manifest.csv, and pff-root/src')
    if out == clean or out in clean.parents or clean in out.parents:
        parser.error('Clean and output directories must not overlap')
    if out.exists() and any(out.iterdir()):
        parser.error('Use a new/empty output directory to avoid mixing datasets')
    with (base / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    current_images = {p.resolve() for p in clean.iterdir()
                      if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}}
    manifest_images = [Path(r['image']).resolve() for r in rows]
    if not rows or len(set(manifest_images)) != len(rows) or set(manifest_images) != current_images:
        parser.error('Landmark manifest must cover this exact clean test directory, all classes')
    if any(not p.name.startswith('Clean-') for p in manifest_images):
        parser.error('Expected Clean- filenames')
    names = ['Poisoned-' + p.stem[6:] + '.png' for p in manifest_images]
    if len({n.casefold() for n in names}) != len(names):
        parser.error('Output names collide')
    rows.sort(key=lambda row: row['image'])
    manifest_count = len(rows)
    if args.limit:
        rows = sorted(random.Random(args.seed).sample(rows, min(args.limit, len(rows))),
                      key=lambda row: row['image'])
    cache_files = sorted(args.cache_dir.glob('*.pkl'))
    if not cache_files:
        parser.error('No texture caches')
    textures = [load_texture(path) for path in cache_files]
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(source / 'utils' / 'library'))
    from utils.library.bi_online_generation import random_get_hull
    from utils.blend import get_blend_mask
    out.mkdir(parents=True, exist_ok=True)
    audit = out / '_audit'
    mask_dir = audit / 'masks'
    preview_dir = audit / 'preview'
    mask_dir.mkdir(parents=True)
    preview_dir.mkdir()
    stats = dict(saved=0, skipped_landmarks=0, export_failed=0)
    fields = ['image', 'output', 'status', 'reason', 'mask', 'mask_fraction',
              'changed_pixels', 'width', 'height', 'texture_cache', 'texture_x', 'texture_y',
              'sample_seed', 'blended_ratio', 'lm_mode', 'outside_mask_unchanged']
    previews = 0
    with (audit / 'export.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            path = Path(row['image'])
            record = dict(image=str(path), output='', status='failed', reason='',
                          blended_ratio=args.blended_ratio, lm_mode='i_e')
            if row['status'] != 'ok':
                record.update(status='skipped_landmarks', reason=row.get('reason', ''))
                stats['skipped_landmarks'] += 1
            else:
                try:
                    with Image.open(path) as im:
                        image = np.array(im.convert('RGB'))
                    h, w = image.shape[:2]
                    if (h, w) != (int(row['height']), int(row['width'])):
                        raise ValueError('Image dimensions differ from landmark manifest')
                    points = np.load(base / row['landmark'], allow_pickle=False).astype(np.float32)
                    if points.shape != (68, 2) or not np.isfinite(points).all():
                        raise ValueError('Invalid 68 landmarks')
                    if (points[:, 0].min() < 0 or points[:, 0].max() >= w or
                            points[:, 1].min() < 0 or points[:, 1].max() >= h):
                        raise ValueError('Landmarks outside image; inspect alignment')
                    sample_seed = int.from_bytes(hashlib.sha256(
                        f'{args.seed}:test:{path.name}'.encode('utf-8')).digest()[:4], 'big')
                    random.seed(sample_seed)
                    np.random.seed(sample_seed)
                    hull = random_get_hull(points.copy(), image)
                    mask = binary_mask(get_blend_mask(np.asarray(hull)[:, :, 0], args.max_kernel), h, w)
                    ti = random.randrange(len(textures))
                    texture = textures[ti]
                    th, tw = texture.shape[:2]
                    if th < h or tw < w:
                        raise ValueError('Texture cache smaller than image; resizing disabled')
                    ty = int(np.random.randint(th - h + 1))
                    tx = int(np.random.randint(tw - w + 1))
                    result, changed = embed_face(image, texture[ty:ty+h, tx:tx+w], mask, args.blended_ratio)
                    dest = out / ('Poisoned-' + path.stem[6:] + '.png')
                    mask_path = mask_dir / (path.stem + '-mask.png')
                    save_png(mask.astype(np.uint8) * 255, mask_path, audit)
                    if previews < args.preview_count:
                        delta = np.clip(np.abs(result.astype(np.int16) - image.astype(np.int16)) * 20, 0, 255).astype(np.uint8)
                        panels = np.concatenate([image, np.repeat((mask.astype(np.uint8)*255)[:, :, None], 3, axis=2), delta], axis=1)
                        save_png(panels, preview_dir / (path.stem + '-clean-mask-diff.png'), audit)
                        previews += 1
                    save_png(result, dest, audit)
                    record.update(output=str(dest), status='ok', mask=str(mask_path),
                                  mask_fraction=float(mask.mean()), changed_pixels=int(changed.sum()),
                                  width=w, height=h, texture_cache=str(cache_files[ti].resolve()),
                                  texture_x=tx, texture_y=ty, sample_seed=sample_seed,
                                  outside_mask_unchanged=True)
                    stats['saved'] += 1
                except Exception as err:
                    record['reason'] = f'{type(err).__name__}: {err}'
                    stats['export_failed'] += 1
            writer.writerow(record)
            stream.flush()
            if index % 100 == 0 or index == len(rows):
                print(f'{index}/{len(rows)}: {stats}', flush=True)
    summary = dict(clean_dir=str(clean), landmark_dir=str(base), output_dir=str(out),
                   classes='all', split='test', lm_mode='i_e', relative=True,
                   blended_ratio=args.blended_ratio, max_kernel=args.max_kernel,
                   seed=args.seed, manifest_total=manifest_count, attempted=len(rows),
                   labels_modified=False, whole_image_fallback=False, image_resize=False,
                   full_image_masks_rejected=True, preview_panels='clean | binary mask | abs difference x20',
                   mask_files='Exact binary generation masks; i_e includes blended edge support', stats=stats)
    (audit / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if stats['skipped_landmarks'] or stats['export_failed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
