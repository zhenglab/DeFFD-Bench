"""Export PFF images for OK landmark rows only. Run from the PFF directory."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np


def output_name(image):
    stem = Path(image).stem
    return ('Poisoned-' + stem[6:] if stem.startswith('Clean-')
            else 'Poisoned-' + stem) + '.png'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landmark-dir', required=True, type=Path)
    parser.add_argument('--cache-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--pff-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--blended-ratio', type=float, default=0.05)
    args = parser.parse_args()
    if args.limit < 0 or not 0 < args.blended_ratio <= 1:
        parser.error('Invalid limit or blended ratio')
    base = args.landmark_dir.resolve()
    manifest = base / 'manifest.csv'
    cache = args.cache_dir.resolve()
    source = args.pff_root.resolve() / 'src'
    if not manifest.is_file() or not source.is_dir():
        parser.error('Check --landmark-dir and --pff-root')
    cache_files = sorted(cache.glob('*.pkl'))
    if not cache_files:
        parser.error('No .pkl textures in --cache-dir')
    if any(p.is_file() and p.suffix != '.pkl' for p in cache.iterdir()):
        parser.error('The cache directory must contain only .pkl files')
    with manifest.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    good = [r for r in rows if r['status'] == 'ok']
    skipped = [r for r in rows if r['status'] != 'ok']
    if not good:
        parser.error('No OK images in manifest')
    if len({output_name(r['image']) for r in good}) != len(good):
        parser.error('Output filenames would collide')
    if args.limit:
        # Sample across the input list rather than only its first category.
        good = random.Random(args.seed).sample(good, min(args.limit, len(good)))
        good.sort(key=lambda r: r['image'])
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('Use a new/empty output directory to avoid overwrites or mixed runs')
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(source / 'utils' / 'library'))
    import cv2
    import torch
    from utils.bd_utils.bd_img_transform.advt_gen import ADVT_GEN_attack
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    attack = ADVT_GEN_attack(SimpleNamespace(
        phase='train', lm_mode='i_e', max_kernel=5,
        blended_ratio=args.blended_ratio, relative=True, use_mask=False,
        gen_mode='sharpen_5', load_from_cache=True, cache_path=str(cache),
        cache_max_len=len(cache_files)))
    if not attack.cache_list:
        raise RuntimeError('Texture cache empty')
    out.mkdir(parents=True, exist_ok=True)
    audit = out / '_audit'
    audit.mkdir()
    with (audit / 'skipped_landmarks.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'reason'])
        writer.writeheader()
        writer.writerows({'image':r['image'], 'reason':r.get('reason','')} for r in skipped)
    success = failed = 0
    with (audit / 'export.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image','output','status','reason','mean_abs_pixel_change'])
        writer.writeheader()
        with torch.no_grad():
            for i, row in enumerate(good, 1):
                record = dict(image=row['image'], output='', status='failed', reason='', mean_abs_pixel_change='')
                try:
                    bgr = cv2.imread(row['image'], cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError('Image unreadable')
                    h,w = bgr.shape[:2]
                    if (h,w) != (int(row['height']),int(row['width'])):
                        raise ValueError('Image dimensions differ from landmark manifest')
                    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    points = np.load(base / row['landmark'], allow_pickle=False).astype(np.float32)
                    if points.shape != (68,2) or not np.isfinite(points).all():
                        raise ValueError('Invalid landmarks')
                    bbox = np.load(base / row['bbox'], allow_pickle=False)
                    if bbox.shape != (4,) or not np.array_equal(bbox, [0,h,0,w]):
                        raise ValueError('Expected full-image PFF bbox [0,H,0,W]')
                    # Existing random_crop requires strictly larger cache dimensions.
                    if any(t.ndim != 4 or t.shape[0] != 1 or t.shape[1] != 3 or
                           t.shape[2] <= h or t.shape[3] <= w for t in attack.cache_list):
                        raise ValueError('Texture cache must have shape [1,3,Ht,Wt] with Ht>H and Wt>W')
                    result = attack.add_trigger(image, tuple(map(int,bbox)), points.copy(), filename=row['image'])
                    if result.shape != image.shape or result.dtype != np.uint8:
                        raise ValueError('Unexpected PFF output shape or dtype')
                    difference = float(np.abs(result.astype(np.float32)-image.astype(np.float32)).mean())
                    if difference == 0:
                        raise ValueError('No pixel changed; not saving as poisoned')
                    dest = out / output_name(row['image'])
                    if not cv2.imwrite(str(dest), cv2.cvtColor(result, cv2.COLOR_RGB2BGR)):
                        raise OSError('Image write failed')
                    record.update(output=str(dest),status='ok',mean_abs_pixel_change=difference)
                    success += 1
                except Exception as err:
                    failed += 1
                    record['reason'] = f'{type(err).__name__}: {err}'
                writer.writerow(record)
                f.flush()
                if i % 100 == 0 or i == len(good):
                    print(f'{i}/{len(good)}; saved={success}; export_failed={failed}',flush=True)
    summary = dict(manifest=str(manifest),cache=str(cache),seed=args.seed,
                   lm_mode='i_e',max_kernel=5,blended_ratio=args.blended_ratio,relative=True,
                   cached_textures_used=len(attack.cache_list),manifest_total=len(rows),
                   skipped_landmarks=len(skipped),attempted=len(good),saved=success,export_failed=failed,
                   limit=args.limit,image_resize=False,labels_modified=False)
    (audit / 'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
