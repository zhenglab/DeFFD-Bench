"""Retry failed PFF landmarks; preserve successful files and audit all changes.

Uses the same standard 68-point dlib predictor as generate_clean_landmarks.py.
Only normal-threshold, single-face detections passing the geometry policy are
added to the main manifest. Low-threshold and ambiguous results stay in review.
Default geometry requires all points inside the original image, matching the
landmark test exporter. Optional jaw allowance requires a compatible exporter.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def assess(points, width, height, jaw_overflow):
    if points.shape != (68, 2) or not np.isfinite(points).all():
        return False, 'Invalid landmark shape or values', 0, 0.0
    outside = ((points[:, 0] < 0) | (points[:, 0] > width - 1) |
               (points[:, 1] < 0) | (points[:, 1] > height - 1))
    excess = np.maximum.reduce([
        -points[:, 0], points[:, 0] - (width - 1),
        -points[:, 1], points[:, 1] - (height - 1), np.zeros(68)])
    count, maximum = int(outside.sum()), float(excess.max())
    if not count:
        return True, 'All points inside image', count, maximum
    if outside[17:].any():
        return False, 'Eyebrow/eye/nose/mouth points outside image', count, maximum
    if maximum > jaw_overflow * min(width, height):
        return False, 'Jaw overflow exceeds configured allowance', count, maximum
    return True, 'Small jaw overflow retained WITHOUT clipping', count, maximum


def unpad(points, padding):
    return np.asarray(points, dtype=np.float32) - np.array(
        [padding, padding], dtype=np.float32)


def write_csv(path, rows, fields):
    pending = path.with_name(path.name + '.tmp')
    with pending.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(pending, path)


def choose_candidate(candidates, width, height, allowance, relaxed):
    """Return selection only for a single ordinary-threshold detection."""
    if not candidates:
        return None
    if len(candidates) != 1 or relaxed:
        return None
    return candidates[0] if assess(candidates[0]['points'], width, height, allowance)[0] else None


def detect_retry(bgr, detector, predictor, cv2, allowance):
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pad = max(16, int(round(min(h, w) * 0.15)))
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(padded, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    attempts = [
        ('original_up1', rgb, rgb, 0, 1, 0.0),
        ('original_up2', rgb, rgb, 0, 2, 0.0),
        ('padded_up2', padded, padded, pad, 2, 0.0),
        # Contrast is used for detection only; predictor sees original pixels.
        ('padded_clahe_up2', enhanced, padded, pad, 2, 0.0),
        ('padded_up3', padded, padded, pad, 3, 0.0),
        ('relaxed_clahe_up2', enhanced, padded, pad, 2, -0.5),
    ]
    seen = []
    for name, detection_image, prediction_image, offset, up, threshold in attempts:
        faces, scores, _ = detector.run(detection_image, up, threshold)
        current = []
        for rect, score in zip(faces, scores):
            shape = predictor(prediction_image, rect)
            if shape.num_parts != 68:
                raise ValueError('The predictor must output exactly 68 standard landmarks')
            points = unpad([(shape.part(j).x, shape.part(j).y)
                            for j in range(68)], offset)
            current.append({'points': points, 'method': name, 'score': float(score),
                            'detector_rect_xyxy': [rect.left() - offset, rect.top() - offset,
                                                   rect.right() - offset, rect.bottom() - offset]})
        selected = choose_candidate(current, w, h, allowance, threshold < 0)
        if selected is not None:
            return selected, [selected], ''
        if len(current) > 1:
            return None, current, 'Multiple faces; choose the correct subject after review'
        seen.extend(current)
        # A single original detection with only minor jaw overflow is already
        # returned above. Other candidates never get forced into the image.
    if not seen:
        return None, [], 'No face after retries; needs another detector or a manual face rectangle'
    return None, seen, 'Only low-threshold or out-of-policy candidates; review required'


def save_preview(bgr, points, path, cv2):
    """Keep original HxW; red border markers indicate off-image predictions."""
    preview = bgr.copy()
    h, w = preview.shape[:2]
    if points is not None:
        for x, y in points:
            inside = 0 <= x <= w - 1 and 0 <= y <= h - 1
            if not np.isfinite([x, y]).all():
                continue
            position = (int(np.clip(round(float(x)), 0, w - 1)),
                        int(np.clip(round(float(y)), 0, h - 1)))
            cv2.circle(preview, position, 1 if inside else 2,
                       (0, 255, 0) if inside else (0, 0, 255), -1)
    if not cv2.imwrite(str(path), preview):
        raise OSError(f'Could not write preview: {path}')


def save_new_array(path, array):
    # Never overwrite a preexisting landmark, even for a failed manifest row.
    with path.open('xb') as f:
        np.save(f, array, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landmark-dir', required=True, type=Path)
    parser.add_argument('--predictor', required=True, type=Path)
    parser.add_argument('--jaw-overflow', default=0.0, type=float,
                        help='Maximum jaw-only overflow / shorter image side; default 0 (strict)')
    parser.add_argument('--limit', default=0, type=int,
                        help='Retry at most this many failed images; 0 = all failed images')
    args = parser.parse_args()
    base = args.landmark_dir.resolve()
    manifest_path = base / 'manifest.csv'
    if not manifest_path.is_file() or not args.predictor.is_file():
        parser.error('Check landmark directory, manifest.csv and predictor file')
    if not 0 <= args.jaw_overflow <= 0.1:
        parser.error('--jaw-overflow must be between 0 and 0.1')
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    original_bytes = manifest_path.read_bytes()
    with manifest_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    required = {'image', 'status', 'width', 'height', 'faces', 'landmark', 'bbox', 'reason'}
    if not fields or not required.issubset(fields):
        parser.error('This script needs the manifest from generate_clean_landmarks.py')
    failed = [r for r in rows if r['status'] == 'failed']
    if not failed:
        print('No failed rows. Nothing changed.')
        return
    if len({Path(r['image']).stem for r in rows}) != len(rows):
        parser.error('Duplicate image stems; cannot safely map output names')
    if args.limit:
        failed = failed[:args.limit]
    for row in failed:
        stem = Path(row['image']).stem
        for name in (f'landmark68_{stem}.npy', f'bbox_{stem}.npy'):
            if (base / name).exists():
                parser.error(f'Failed row already has {name}; inspect an earlier interrupted run first')

    import cv2
    import dlib
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(args.predictor))
    run = Path(tempfile.mkdtemp(prefix='retry_' + datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=base))
    (run / 'manifest_before_retry.csv').write_bytes(original_bytes)
    metadata_path = base / 'metadata.json'
    metadata_bytes = metadata_path.read_bytes() if metadata_path.exists() else None
    metadata = json.loads(metadata_bytes) if metadata_bytes is not None else {}
    if metadata_bytes is not None:
        (run / 'metadata_before_retry.json').write_bytes(metadata_bytes)
    for name in ('recovered', 'review', 'unresolved', 'arrays'):
        (run / name).mkdir()
    reports = []
    recovered = 0
    report_fields = ['image', 'original_reason', 'result', 'method', 'reason',
                     'outside_points', 'max_overflow_px', 'details']
    print(f'Retrying only {len(failed)} failed images. Audit directory: {run}', flush=True)
    for index, row in enumerate(failed, 1):
        path = Path(row['image'])
        report = dict.fromkeys(report_fields, '')
        report.update(image=str(path), original_reason=row['reason'], result='unresolved')
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            report['reason'] = 'Image could not be read'
        else:
            h, w = bgr.shape[:2]
            selected, candidates, reason = detect_retry(bgr, detector, predictor, cv2, args.jaw_overflow)
            if selected is not None:
                okay, note, count, excess = assess(selected['points'], w, h, args.jaw_overflow)
                assert okay
                name = f'landmark68_{path.stem}.npy'
                bbox_name = f'bbox_{path.stem}.npy'
                # Stage arrays until detection completes. Interrupting this
                # slow phase leaves the main manifest and arrays unchanged.
                save_new_array(run / 'arrays' / name, selected['points'])
                save_new_array(run / 'arrays' / bbox_name, np.array([0, h, 0, w], dtype=np.int64))
                row.update(status='ok', width=str(w), height=str(h), faces='1',
                           landmark=name, bbox=bbox_name,
                           reason=f'Retry {selected["method"]}: {note}')
                preview_path = run / 'recovered' / f'{path.stem}.png'
                save_preview(bgr, selected['points'], preview_path, cv2)
                recovered += 1
                report.update(result='recovered', method=selected['method'], reason=note,
                              outside_points=count, max_overflow_px=excess, details=str(preview_path))
            elif candidates:
                folder = run / 'review' / path.stem
                folder.mkdir()
                details = []
                for j, candidate in enumerate(candidates):
                    points = candidate['points']
                    _, note, count, excess = assess(points, w, h, args.jaw_overflow)
                    np.save(folder / f'candidate_{j}.npy', points, allow_pickle=False)
                    save_preview(bgr, points, folder / f'candidate_{j}.png', cv2)
                    details.append({k: v for k, v in candidate.items() if k != 'points'})
                    details[-1].update(candidate=j, geometry_note=note,
                                       outside_points=count, max_overflow_px=excess)
                (folder / 'details.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
                report.update(result='review', reason=reason, details=str(folder))
            else:
                preview_path = run / 'unresolved' / f'{path.stem}.png'
                save_preview(bgr, None, preview_path, cv2)
                report.update(reason=reason, details=str(preview_path))
        reports.append(report)
        if index % 100 == 0 or index == len(failed):
            write_csv(run / 'retry_report.csv', reports, report_fields)
            print(f'{index}/{len(failed)} retried; recovered={recovered}; '
                  f'needs_review_or_unresolved={index - recovered}', flush=True)

    # Keep a complete proposed manifest in the audit directory even if another
    # process has modified the source manifest while this job was running.
    write_csv(run / 'manifest_after_retry.csv', rows, fields)
    if manifest_path.read_bytes() != original_bytes:
        raise RuntimeError('manifest.csv changed during retry. Audit saved; refusing to replace it.')
    staged = sorted((run / 'arrays').glob('*.npy'))
    for path in staged:
        if (base / path.name).exists():
            raise RuntimeError(f'Output appeared during retry; refusing to overwrite: {path.name}')
    for path in staged:
        save_new_array(base / path.name, np.load(path, allow_pickle=False))
    write_csv(run / 'manifest_pending.csv', rows, fields)
    os.replace(run / 'manifest_pending.csv', manifest_path)
    counts = Counter(r['status'] for r in rows)
    metadata.update(total=len(rows), success=counts['ok'], failed=counts['failed'])
    metadata['last_retry'] = {'directory': str(run), 'recovered': recovered,
                              'jaw_overflow_fraction': args.jaw_overflow,
                              'predictor': str(args.predictor.resolve()),
                              'coordinate_clipping': False}
    (run / 'metadata_pending.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    os.replace(run / 'metadata_pending.json', metadata_path)
    print(f'Finished: OK={counts["ok"]}/{len(rows)}; remaining={counts["failed"]}')
    print('Inspect recovered landmark previews before generating the face-masked test dataset.')
    print('Report:', run / 'retry_report.csv')
    print('Review/unresolved candidates remain FAILED in the main manifest.')
    if counts['failed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
