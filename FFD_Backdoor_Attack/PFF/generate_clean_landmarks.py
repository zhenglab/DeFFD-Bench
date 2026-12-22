import argparse
import csv
import json
from pathlib import Path

import cv2
import dlib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--predictor', type=Path, required=True,
                        help='Standard shape_predictor_68_face_landmarks.dat')
    parser.add_argument('--limit', type=int, default=0, help='0 = all images')
    parser.add_argument('--preview-count', type=int, default=20)
    args = parser.parse_args()
    if not args.data_dir.is_dir() or not args.predictor.is_file():
        parser.error('Check --data-dir and --predictor paths')
    if args.limit < 0 or args.preview_count < 0:
        parser.error('Counts must be nonnegative')
    images = sorted(p for p in args.data_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not images:
        parser.error('No images found directly inside --data-dir')
    if len({p.stem for p in images}) != len(images):
        parser.error('Duplicate image stems: output filenames would collide')
    if args.limit:
        images = images[:args.limit]
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use an empty output directory to avoid mixing runs')
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(args.predictor))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = args.output_dir / 'preview'
    preview_dir.mkdir(exist_ok=True)
    success = failed = previews = 0
    fields = ['image', 'status', 'width', 'height', 'faces', 'landmark',
              'bbox', 'reason']
    with (args.output_dir / 'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, path in enumerate(images, 1):
            row = dict.fromkeys(fields, '')
            row.update(image=str(path.resolve()), status='failed')
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                row['reason'] = 'Image could not be read'
            else:
                h, w = bgr.shape[:2]
                row.update(width=w, height=h)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                faces = detector(rgb, 1)
                if not faces:
                    faces = detector(rgb, 2)
                row['faces'] = len(faces)
                if not faces:
                    row['reason'] = 'No face detected; no dummy landmarks generated'
                elif len(faces) > 1:
                    row['reason'] = 'Multiple faces detected; manual selection required'
                else:
                    shape = predictor(rgb, faces[0])
                    if shape.num_parts != 68:
                        raise ValueError('Use the standard 68-point predictor, not a 5/81/86-point model')
                    points = np.array([(shape.part(j).x, shape.part(j).y)
                                       for j in range(68)], dtype=np.float32)
                    if (points[:, 0].min() < 0 or points[:, 0].max() >= w or
                            points[:, 1].min() < 0 or points[:, 1].max() >= h):
                        row['reason'] = 'Landmarks outside image; inspect face crop'
                    else:
                        lm_name = f'landmark68_{path.stem}.npy'
                        bbox_name = f'bbox_{path.stem}.npy'
                        np.save(args.output_dir / lm_name, points)
                        # PFF processing region, NOT the detector's face rectangle.
                        # The landmark mask restricts the effect to the face.
                        np.save(args.output_dir / bbox_name,
                                np.array([0, h, 0, w], dtype=np.int64))
                        row.update(status='ok', landmark=lm_name, bbox=bbox_name)
                        if previews < args.preview_count:
                            preview = bgr.copy()
                            for x, y in points:
                                cv2.circle(preview, (int(x), int(y)), 1, (0, 255, 0), -1)
                            if not cv2.imwrite(str(preview_dir / (path.stem + '.png')), preview):
                                raise RuntimeError('Preview write failed')
                            previews += 1
            success += row['status'] == 'ok'
            failed += row['status'] != 'ok'
            writer.writerow(row)
            f.flush()
            if i % 100 == 0 or i == len(images):
                print(f'{i}/{len(images)} processed; OK={success}; failed={failed}', flush=True)
    metadata = {
        'input_directory': str(args.data_dir.resolve()),
        'predictor': str(args.predictor.resolve()),
        'landmark_format': 'float32 (68,2), standard dlib indexing, (x,y), input pixel coordinates',
        'bbox_format': 'int64 (4,), (y0,y1,x0,x1), exclusive ends, full-image PFF processing region',
        'image_resized_or_cropped': False,
        'total': len(images), 'success': success, 'failed': failed,
    }
    (args.output_dir / 'metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Output:', args.output_dir.resolve())
    if failed:
        print('Check manifest.csv. Coverage is not 100% until failed images are resolved.')
        raise SystemExit(2)


if __name__ == '__main__':
    main()