"""Export PFF texture variants in rectangles positioned in image coordinates.

Reuses patch_gen_server.py texture caches, keeps relative embedding and original
labels, and replaces the landmark mask with a square. This is a position ablation,
not the paper's original landmark-region embedding. numpy/Pillow are required;
PyTorch is additionally required when loading the original tensor pickle caches.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import random
import shutil
import time

import numpy as np
from PIL import Image


POSITIONS = ('bottom_right', 'top_left', 'center', 'random')
FAKE_CATEGORIES = {'fake', 'deepfakes', 'faceswap', 'face2face', 'neuraltextures', 'dfd'}


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            import torch
            return lambda value: torch.load(io.BytesIO(value), map_location='cpu')
        return super().find_class(module, name)


def load_texture(path):
    with path.open('rb') as f:
        value = CPUUnpickler(f).load()
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim != 4 or value.shape[:2] != (1, 3):
        raise ValueError(f'{path}: expected [1,3,H,W], got {value.shape}')
    texture = value[0].transpose(1, 2, 0).astype(np.float32)
    if not np.isfinite(texture).all():
        raise ValueError(f'{path}: nonfinite texture values')
    return texture


def image_rng(seed, split, identity, purpose):
    key = json.dumps([seed, split, identity, purpose], ensure_ascii=False).encode('utf-8')
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))


def rectangle(position, width, height, size, margin, rng):
    if size + 2 * margin > min(width, height):
        raise ValueError(f'{size}x{size} patch with margin {margin} does not fit {width}x{height}')
    if position == 'bottom_right':
        x, y = width - margin - size, height - margin - size
    elif position == 'top_left':
        x, y = margin, margin
    elif position == 'center':
        x, y = (width - size) // 2, (height - size) // 2
    elif position == 'random':
        x = rng.randint(margin, width - margin - size)
        y = rng.randint(margin, height - margin - size)
    else:
        raise ValueError(position)
    return x, y, x + size, y + size


def embed(image, texture_patch, box, ratio):
    x0, y0, x1, y1 = box
    clean_patch = image[y0:y1, x0:x1].astype(np.float32)
    if texture_patch.shape != clean_patch.shape:
        raise ValueError('Texture and target rectangle have different shapes')
    # Same relative additive embedding as the supplied add_trigger(), with a
    # binary rectangular mask: clean + texture*255*(clean/255)*ratio.
    modified = np.clip(clean_patch + texture_patch * 255.0 * (clean_patch / 255.0) * ratio,
                       0, 255).astype(np.uint8)
    changed = np.any(modified != image[y0:y1, x0:x1], axis=2)
    if not changed.any():
        raise ValueError('No saved pixel changed; not exporting this as poisoned')
    result = image.copy()
    result[y0:y1, x0:x1] = modified
    return result, int(changed.sum()), float(np.abs(modified.astype(np.float32) - clean_patch).mean())


def original_label(path):
    parts = path.stem.split('-')
    if len(parts) < 5 or parts[0] != 'Clean':
        return None
    category = parts[2].lower()
    if category == 'real':
        return 0
    if category in FAKE_CATEGORIES:
        return 1
    return None


def output_relative(relative):
    if not relative.name.startswith('Clean-'):
        raise ValueError(f'Expected Clean- filename: {relative}')
    return relative.with_name('Poisoned-' + relative.stem[6:] + '.png')


def position_directory(root, split, position):
    suffix = 'alldata' if split == 'train' else 'data'
    return root / f'pff_{position}_{suffix}'


def check_resume(directory, args, clean_dir):
    audit = directory / '_audit'
    manifest = audit / 'export.csv'
    if not manifest.is_file():
        raise ValueError(f'Cannot resume without the original audit manifest: {manifest}')
    summary_path = audit / 'summary.json'
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        expected = dict(clean_dir=str(clean_dir), cache_dir=str(args.cache_dir.resolve()),
                        split=args.split, patch_size=args.patch_size, margin=args.margin,
                        relative=True, blended_ratio=args.blended_ratio, seed=args.seed)
        for key, value in expected.items():
            if summary.get(key) != value:
                raise ValueError(f'{directory}: resume setting differs: {key}')
        previous_classes = summary.get('classes')
        if args.classes != 'all' and previous_classes != args.classes:
            raise ValueError('Resume may expand classes to all, but must not narrow existing classes')
    # An interrupted run may have no summary. Check the settings recorded in its
    # manifest too; every existing PNG is additionally compared with recomputation.
    with manifest.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            for key, expected in [('patch_size', args.patch_size), ('margin', args.margin),
                                  ('seed', args.seed), ('blended_ratio', args.blended_ratio)]:
                if float(row[key]) != expected:
                    raise ValueError(f'{directory}: resume setting differs: {key}')
            if row['split'] != args.split:
                raise ValueError(f'{directory}: resume split differs')
            Path(row['image']).relative_to(clean_dir)
            if args.classes != 'all' and row['original_label'] != ('1' if args.classes == 'fake' else '0'):
                raise ValueError('Resume must not exclude categories in the original manifest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-dir', required=True, type=Path)
    parser.add_argument('--cache-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path,
                        help='Parent directory (e.g. sampled_data/train or test); creates '
                             'pff_<position>_alldata for train, pff_<position>_data for test')
    parser.add_argument('--split', required=True, choices=['train', 'test'])
    parser.add_argument('--patch-size', required=True, type=int, help='Square side in image pixels')
    parser.add_argument('--positions', nargs='+', choices=POSITIONS, default=list(POSITIONS))
    parser.add_argument('--margin', type=int, default=0)
    parser.add_argument('--blended-ratio', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--classes', choices=['all', 'fake', 'real'], default='all',
                        help='Filter by original category, NOT target label')
    parser.add_argument('--limit', type=int, default=0, help='Random preview subset; 0 means all')
    parser.add_argument('--resume', action='store_true',
                        help='Fill existing position directories; verify existing PNG pixels '
                             'match the current settings and keep matching files')
    args = parser.parse_args()
    if args.patch_size <= 0 or args.margin < 0 or args.limit < 0:
        parser.error('patch-size must be positive; margin and limit must be nonnegative')
    if not 0 < args.blended_ratio <= 1:
        parser.error('blended-ratio must be in (0,1]')
    if len(set(args.positions)) != len(args.positions):
        parser.error('Duplicate positions')
    if args.resume and args.limit:
        parser.error('Resume requires limit=0 so the rebuilt manifest covers the selected classes')
    clean_dir = args.clean_dir.resolve()
    out = args.output_dir.resolve()
    if not clean_dir.is_dir() or not args.cache_dir.is_dir():
        parser.error('Check clean-dir and cache-dir')
    if out == clean_dir or clean_dir in out.parents:
        parser.error('Output parent must not be the clean directory or inside it')
    if out.exists() and not out.is_dir():
        parser.error('output-dir must be a directory')
    for pos in args.positions:
        destination = position_directory(out, args.split, pos).resolve()
        if destination == clean_dir or destination in clean_dir.parents or clean_dir in destination.parents:
            parser.error('A position directory overlaps the clean directory')
        if destination.exists():
            if not destination.is_dir():
                parser.error(f'Position path must be a directory: {destination}')
            if any(destination.iterdir()):
                if not args.resume:
                    parser.error(f'Use a new or empty position directory, or --resume: {destination}')
                try:
                    check_resume(destination, args, clean_dir)
                except (ValueError, KeyError, OSError) as err:
                    parser.error(str(err))
    files = sorted(p for p in clean_dir.rglob('*')
                   if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not files:
        parser.error('No images found')
    if any(not p.name.startswith('Clean-') for p in files):
        parser.error('Input images must use Clean- filenames; check clean-dir')
    unknown = [p for p in files if original_label(p) is None]
    if unknown:
        parser.error('Unrecognized original category in filename: ' + unknown[0].name)
    if args.classes != 'all':
        wanted = 1 if args.classes == 'fake' else 0
        files = [p for p in files if original_label(p) == wanted]
    if not files:
        parser.error('No images match classes')
    eligible_count = len(files)
    if args.limit:
        files = sorted(random.Random(args.seed).sample(files, min(args.limit, len(files))))
    dest_names = [output_relative(p.relative_to(clean_dir)).as_posix().casefold() for p in files]
    if len(set(dest_names)) != len(dest_names):
        parser.error('Output filenames collide after conversion to PNG')
    cache_files = sorted(args.cache_dir.glob('*.pkl'))
    if not cache_files:
        parser.error('No .pkl texture caches')
    textures = [load_texture(p) for p in cache_files]
    if any(min(t.shape[:2]) < args.patch_size for t in textures):
        parser.error('Texture caches are smaller than patch-size; no texture resizing is performed')
    out.mkdir(parents=True, exist_ok=True)
    stats = {pos: {'saved': 0, 'reused': 0, 'failed': 0} for pos in args.positions}
    fields = ['image', 'output', 'status', 'reason', 'position', 'x0', 'y0', 'x1', 'y1',
              'width', 'height', 'original_label', 'texture_cache', 'texture_x', 'texture_y',
              'patch_size', 'margin', 'blended_ratio', 'seed', 'split',
              'changed_pixels', 'mean_abs_change_inside_patch', 'reused']
    from contextlib import ExitStack
    with ExitStack() as stack:
        writers = {}
        streams = {}
        manifest_paths = {}
        run_id = str(time.time_ns())
        for pos in args.positions:
            audit = position_directory(out, args.split, pos) / '_audit'
            audit.mkdir(parents=True, exist_ok=True)
            manifest = audit / 'export.csv'
            if args.resume:
                for old_path in [manifest, audit / 'summary.json']:
                    if old_path.exists():
                        shutil.copy2(old_path, old_path.with_name(old_path.stem + '.before_resume_' + run_id + old_path.suffix))
                active_manifest = audit / ('export.resume_' + run_id + '.csv')
            else:
                active_manifest = manifest
            manifest_paths[pos] = (active_manifest, manifest)
            f = stack.enter_context(active_manifest.open('w', newline='', encoding='utf-8'))
            streams[pos] = f
            writers[pos] = csv.DictWriter(f, fieldnames=fields)
            writers[pos].writeheader()
        for index, path in enumerate(files, 1):
            relative = path.relative_to(clean_dir)
            identity = relative.as_posix()
            try:
                with Image.open(path) as im:
                    image = np.array(im.convert('RGB'))
                height, width = image.shape[:2]
                # One texture crop per image, shared across all four positions.
                rng = image_rng(args.seed, args.split, identity, 'texture')
                ti = rng.randrange(len(textures))
                texture = textures[ti]
                ty = rng.randint(0, texture.shape[0] - args.patch_size)
                tx = rng.randint(0, texture.shape[1] - args.patch_size)
                patch = texture[ty:ty + args.patch_size, tx:tx + args.patch_size]
                image_error = None
            except Exception as err:
                image_error = f'{type(err).__name__}: {err}'
            for pos in args.positions:
                record = dict(image=str(path), output='', status='failed', reason='',
                              position=pos, original_label=original_label(path),
                              patch_size=args.patch_size, margin=args.margin,
                              blended_ratio=args.blended_ratio, seed=args.seed, split=args.split, reused=False)
                try:
                    if image_error:
                        raise ValueError(image_error)
                    box = rectangle(pos, width, height, args.patch_size, args.margin,
                                    image_rng(args.seed, args.split, identity, 'placement:' + pos))
                    record.update(x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                                  width=width, height=height, texture_cache=str(cache_files[ti].resolve()),
                                  texture_x=tx, texture_y=ty)
                    result, changed, difference = embed(image, patch, box, args.blended_ratio)
                    dest = position_directory(out, args.split, pos) / output_relative(relative)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    reused = False
                    if dest.exists():
                        if not args.resume:
                            raise ValueError(f'Output already exists: {dest}')
                        with Image.open(dest) as im:
                            existing = np.array(im.convert('RGB'))
                        if not np.array_equal(existing, result):
                            raise ValueError('Existing output differs from current generation; kept without overwriting')
                        reused = True
                        stats[pos]['reused'] += 1
                    else:
                        Image.fromarray(result).save(dest)
                        stats[pos]['saved'] += 1
                    record.update(output=str(dest), status='ok', changed_pixels=changed,
                                  mean_abs_change_inside_patch=difference, reused=reused)
                except Exception as err:
                    record['reason'] = f'{type(err).__name__}: {err}'
                    stats[pos]['failed'] += 1
                writers[pos].writerow(record)
                streams[pos].flush()
            if index % 100 == 0 or index == len(files):
                print(f'{index}/{len(files)}: {json.dumps(stats)}', flush=True)
    if args.resume:
        for active_manifest, manifest in manifest_paths.values():
            active_manifest.replace(manifest)
    config = dict(variant='PFF texture with image-coordinate rectangular mask',
                  clean_dir=str(clean_dir), cache_dir=str(args.cache_dir.resolve()),
                  output_parent=str(out),
                  split=args.split, classes=args.classes, patch_size=args.patch_size,
                  margin=args.margin, relative=True, blended_ratio=args.blended_ratio,
                  seed=args.seed, resume=args.resume, eligible_images=eligible_count, attempted_images=len(files),
                  cache_files=[str(p.resolve()) for p in cache_files],
                  labels_modified=False, poison_rate_applied=False, image_resize=False,
                  bbox_convention='x0,y0 inclusive; x1,y1 exclusive',
                  random_policy='Per-image uniform square placement; recorded in export.csv',
                  texture_policy='Same texture crop per source image across positions; no resizing',
                  stats=stats, stats_convention='saved=new PNGs; reused=verified existing PNGs; failed=unsuccessful',
                  total_successful={pos: s['saved'] + s['reused'] for pos, s in stats.items()})
    for pos in args.positions:
        summary = dict(config, position=pos)
        (position_directory(out, args.split, pos) / '_audit' / 'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(config, indent=2, ensure_ascii=False))
    if any(s['failed'] for s in stats.values()):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
