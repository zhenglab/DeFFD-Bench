"""Review-only YuNet probe for PFF images with no prior detections.

Uses the same standard 68-point dlib predictor as generate_clean_landmarks.py.
Lower-confidence detections and denoised detector inputs generate candidate
previews only. Original images, landmarks and main manifest are never changed.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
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


def map_box(face, source_shape, resized_shape):
    """Map YuNet xywh from resized detector pixels to predictor pixels."""
    sh, sw = source_shape[:2]
    dh, dw = resized_shape[:2]
    values = np.asarray(face, dtype=np.float64)
    if values.shape != (15,) or not np.isfinite(values).all():
        raise ValueError('Invalid YuNet face row')
    x, y, width, height = values[:4]
    if width <= 0 or height <= 0:
        raise ValueError('Nonpositive face rectangle')
    left, top = x * sw / dw, y * sh / dh
    right, bottom = (x + width) * sw / dw, (y + height) * sh / dh
    if right <= 0 or bottom <= 0 or left >= sw or top >= sh:
        raise ValueError('Face rectangle does not intersect image')
    return [int(np.floor(left)), int(np.floor(top)),
            int(np.ceil(right)) - 1, int(np.ceil(bottom)) - 1]


def detect_retry(bgr, detector, predictor, cv2, allowance):
    # YuNet's five built-in points are NOT used as a substitute for the 68
    # landmarks expected by PFF. Only its face rectangle is used by dlib.
    h, w = bgr.shape[:2]
    pad = max(16, int(round(min(h, w) * 0.15)))
    padded = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    # Temporary detector-only preprocessing. Predictor always sees the original
    # pixels (or their border padding), not denoised or contrast-enhanced pixels.
    denoised = cv2.fastNlMeansDenoisingColored(padded, None, 10, 10, 7, 21)
    attempts = [
        ('yunet_original_320', bgr, bgr, 0, 320),
        ('yunet_padded_320', padded, padded, pad, 320),
        ('yunet_clahe_320', enhanced, padded, pad, 320),
        ('yunet_denoised_320', denoised, padded, pad, 320),
        ('yunet_padded_640', padded, padded, pad, 640),
        ('yunet_denoised_640', denoised, padded, pad, 640),
    ]
    seen = []
    import dlib
    for name, detection_image, prediction_image, offset, side in attempts:
        ih, iw = detection_image.shape[:2]
        scale = side / max(ih, iw)
        size = (max(32, int(round(iw * scale))), max(32, int(round(ih * scale))))
        resized = cv2.resize(detection_image, size, interpolation=cv2.INTER_LINEAR)
        detector.setInputSize(size)
        _, faces = detector.detect(resized)
        current = []
        rgb = cv2.cvtColor(prediction_image, cv2.COLOR_BGR2RGB)
        for face in ([] if faces is None else faces):
            box = map_box(face, prediction_image.shape, resized.shape)
            shape = predictor(rgb, dlib.rectangle(*box))
            if shape.num_parts != 68:
                raise ValueError('The predictor must output exactly 68 standard landmarks')
            points = unpad([(shape.part(j).x, shape.part(j).y)
                            for j in range(68)], offset)
            current.append({'points': points, 'method': name, 'score': float(face[-1]),
                            'detector_rect_xyxy': [v - offset for v in box]})
        selected = choose_candidate(current, w, h, allowance, False)
        if selected is not None:
            return selected, [selected], ''
        if len(current) > 1:
            return None, current, 'Multiple faces; choose the correct subject after review'
        seen.extend(current)
    if not seen:
        return None, [], 'No YuNet face; manual face rectangle or another detector needed'
    return None, seen, 'YuNet candidates outside geometry policy; review required'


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
    parser.add_argument('--diagnosis-csv', required=True, type=Path,
                        help='diagnosis.csv produced by diagnose_landmark_failures.py')
    parser.add_argument('--predictor', required=True, type=Path)
    parser.add_argument('--yunet-model', required=True, type=Path)
    parser.add_argument('--opencv-dir', type=Path,
                        help='Optional isolated opencv-python-headless installation directory')
    parser.add_argument('--score-threshold', default=0.7, type=float)
    parser.add_argument('--jaw-overflow', default=0.0, type=float,
                        help='Maximum jaw-only overflow / shorter image side; default 0 (strict)')
    parser.add_argument('--limit', default=0, type=int,
                        help='Random sample of no_detection images; 0 = all no_detection images')
    parser.add_argument('--seed', default=1234, type=int)
    args = parser.parse_args()
    base = args.landmark_dir.resolve()
    manifest_path = base / 'manifest.csv'
    if not manifest_path.is_file() or not args.predictor.is_file() or not args.yunet_model.is_file():
        parser.error('Check landmark directory, manifest.csv, predictor and YuNet model')
    if args.yunet_model.stat().st_size < 10000:
        parser.error('YuNet model is too small; download the actual ONNX, not a Git LFS pointer')
    if not 0 < args.score_threshold <= 1:
        parser.error('--score-threshold must be in (0,1]')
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
    if not args.diagnosis_csv.is_file():
        parser.error('--diagnosis-csv does not exist')
    with args.diagnosis_csv.open(newline='', encoding='utf-8-sig') as stream:
        no_detection = {r['image'] for r in csv.DictReader(stream) if r['category'] == 'no_detection'}
    failed = [r for r in rows if r['status'] == 'failed' and r['image'] in no_detection]
    if not failed:
        print('No failed rows. Nothing changed.')
        return
    if len({Path(r['image']).stem for r in rows}) != len(rows):
        parser.error('Duplicate image stems; cannot safely map output names')
    if args.limit:
        failed = sorted(random.Random(args.seed).sample(failed, min(args.limit,len(failed))),
                        key=lambda row: row['image'])
    for row in failed:
        stem = Path(row['image']).stem
        for name in (f'landmark68_{stem}.npy', f'bbox_{stem}.npy'):
            if (base / name).exists():
                parser.error(f'Failed row already has {name}; inspect an earlier interrupted run first')

    if args.opencv_dir:
        if not args.opencv_dir.is_dir():
            parser.error('--opencv-dir must be an existing installation directory')
        sys.path.insert(0, str(args.opencv_dir.resolve()))
    import cv2
    import dlib
    version = tuple(int(x) for x in cv2.__version__.split('.')[:2])
    if version < (4, 8) or not hasattr(cv2, 'FaceDetectorYN'):
        parser.error('YuNet 2023 model requires OpenCV >= 4.8; see isolated installation instructions')
    detector = cv2.FaceDetectorYN.create(str(args.yunet_model.resolve()), '', (320, 320),
                                       args.score_threshold, 0.3, 5000)
    predictor = dlib.shape_predictor(str(args.predictor))
    print(f'OpenCV {cv2.__version__}; YuNet detection on CPU; standard dlib 68-point predictor', flush=True)
    run = Path(tempfile.mkdtemp(prefix='probe_yunet_' + datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=base))
    (run / 'manifest_before_retry.csv').write_bytes(original_bytes)
    metadata_path = base / 'metadata.json'
    metadata_bytes = metadata_path.read_bytes() if metadata_path.exists() else None
    metadata = json.loads(metadata_bytes) if metadata_bytes is not None else {}
    if metadata_bytes is not None:
        (run / 'metadata_before_retry.json').write_bytes(metadata_bytes)
    for name in ('review', 'unresolved'):
        (run / name).mkdir()
    reports = []
    detected = 0
    report_fields = ['image', 'original_reason', 'result', 'method', 'reason',
                     'outside_points', 'max_overflow_px', 'details']
    print(f'Review-only probe of {len(failed)} no_detection images. Audit directory: {run}', flush=True)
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
                candidates = [selected]
                selected = None
                reason = 'Candidate passes geometry; visual review required before acceptance'
            if candidates:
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
                detected += 1
            else:
                preview_path = run / 'unresolved' / f'{path.stem}.png'
                save_preview(bgr, None, preview_path, cv2)
                report.update(reason=reason, details=str(preview_path))
        reports.append(report)
        if index % 100 == 0 or index == len(failed):
            write_csv(run / 'retry_report.csv', reports, report_fields)
            print(f'{index}/{len(failed)} probed; images_with_candidates={detected}; '
                  f'no_candidates={index - detected}', flush=True)

    if manifest_path.read_bytes() != original_bytes:
        raise RuntimeError('manifest.csv changed during probe; this script never writes it.')
    summary = dict(probed=len(failed),images_with_candidates=detected,no_candidates=len(failed)-detected,
                   automatic_acceptance=False,score_threshold=args.score_threshold,
                   temporary_denoising='detector input only; original predictor pixels retained',
                   seed=args.seed, limit=args.limit)
    (run/'probe_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    # A contact sheet uses a deterministic random sample, not filename order.
    from PIL import Image, ImageDraw, ImageOps
    preview_rows = [r for r in reports if r['result']=='review']
    chosen = random.Random(args.seed).sample(preview_rows,min(12,len(preview_rows)))
    if chosen:
        sheet=Image.new('RGB',(1024,((len(chosen)+3)//4)*288),'white')
        draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(chosen):
            folder=Path(r['details'])
            choices=json.loads((folder/'details.json').read_text(encoding='utf-8'))
            c=min(choices,key=lambda c:(c['outside_points'],c['max_overflow_px']))
            with Image.open(folder/f'candidate_{c["candidate"]}.png') as im:
                tile=ImageOps.contain(im.convert('RGB'),(250,250))
            x,y=i%4*256,i//4*288
            sheet.paste(tile,(x+(256-tile.width)//2,y+(250-tile.height)//2))
            draw.text((x+4,y+253),Path(r['image']).stem[:34],fill='black')
            draw.text((x+4,y+268),f'score={c["score"]:.3f}; outside={c["outside_points"]}',fill='black')
        sheet.save(run/'candidates_preview.jpg')
    print(f'Finished probe: candidates={detected}/{len(failed)}; no_candidates={len(failed)-detected}')
    print('Report:', run / 'retry_report.csv')
    print('Previews:',run/'candidates_preview.jpg')
    print('All candidates remain FAILED. Main manifest and original images are unchanged.')


if __name__ == '__main__':
    main()
