"""Summarize remaining PFF landmark failures without accepting any candidates."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

LABELS = {
    'no_detection': '没有检测结果',
    'multiple_faces': '多张脸，需要确定目标',
    'inside': '已有全部在图内的候选，需要核对记录',
    'jaw_small': '至少一个候选仅下颌越界，幅度不超过短边5%',
    'jaw_large': '候选仅下颌越界，但幅度超过短边5%',
    'core_outside': '候选眉眼鼻嘴也有越界',
    'missing_audit': '候选/报告缺失或格式异常',
}
ORDER = {key: index for index, key in enumerate(['inside', 'jaw_small', 'jaw_large', 'core_outside'])}


def geometry(points, width, height):
    if width <= 0 or height <= 0 or points.shape != (68, 2) or not np.isfinite(points).all():
        raise ValueError('Invalid candidate geometry')
    outside = ((points[:, 0] < 0) | (points[:, 0] > width-1) |
               (points[:, 1] < 0) | (points[:, 1] > height-1))
    excess = np.maximum.reduce([-points[:, 0], points[:, 0]-(width-1),
                                -points[:, 1], points[:, 1]-(height-1), np.zeros(68)])
    maximum = float(excess.max())
    if not outside.any():
        key = 'inside'
    elif outside[17:].any():
        key = 'core_outside'
    else:
        key = 'jaw_small' if maximum <= .05*min(width, height) else 'jaw_large'
    return key, int(outside.sum()), maximum


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def contact_sheet(rows, target):
    rows = rows[:12]
    if not rows:
        return
    sheet = Image.new('RGB', (4*256, ((len(rows)+3)//4)*288), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        x, y = (index%4)*256, (index//4)*288
        source = Path(row['preview']) if row['preview'] else Path(row['image'])
        try:
            with Image.open(source) as im:
                tile = ImageOps.contain(im.convert('RGB'), (250, 250))
            sheet.paste(tile, (x+(256-tile.width)//2, y+(250-tile.height)//2))
        except (OSError, ValueError):
            draw.text((x+5,y+10), 'Preview unreadable', fill='red')
        draw.text((x+4,y+253), Path(row['image']).stem[:34], fill='black')
        draw.text((x+4,y+268), f"overflow={row['max_overflow_px']}px; candidate={row['candidate']}", fill='black')
    sheet.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use a new/empty diagnostic output directory')
    manifest = read_csv(args.manifest)
    reports = {row['image']: row for row in read_csv(args.report)}
    original_manifest = args.manifest.read_bytes()
    output = []
    groups = defaultdict(list)
    for row in manifest:
        if row['status'] == 'ok':
            continue
        record = dict(image=row['image'], category='missing_audit', candidate='',
                      outside_points='', max_overflow_px='', preview='', reason='')
        report = reports.get(row['image'])
        if report is None:
            record['reason'] = 'Image absent from retry report'
        elif report['result'] == 'unresolved':
            record.update(category='no_detection', preview=report['details'], reason=report['reason'])
        elif report['result'] == 'review':
            folder = Path(report['details'])
            try:
                details = json.loads((folder/'details.json').read_text(encoding='utf-8'))
                candidates = []
                for detail in details:
                    candidate = int(detail['candidate'])
                    pts = np.load(folder/f'candidate_{candidate}.npy', allow_pickle=False)
                    key, count, maximum = geometry(pts, int(row['width']), int(row['height']))
                    candidates.append((ORDER[key], maximum, candidate, key, count))
                if not candidates:
                    raise ValueError('No candidate arrays')
                _, maximum, candidate, key, count = min(candidates)
                # Multiple-face ambiguity is never resolved by choosing the
                # smallest geometry overflow. This choice only selects a preview.
                if 'Multiple faces' in report['reason']:
                    key = 'multiple_faces'
                record.update(category=key, candidate=candidate, outside_points=count,
                              max_overflow_px=round(maximum, 3),
                              preview=str(folder/f'candidate_{candidate}.png'), reason=report['reason'])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                record['reason'] = str(exc)
        else:
            record['reason'] = 'Report and manifest status disagree; inspect earlier runs'
        output.append(record)
        groups[record['category']].append(record)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = ['image','category','candidate','outside_points','max_overflow_px','preview','reason']
    with (args.output_dir/'diagnosis.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    counts = Counter(row['category'] for row in output)
    for key,count in counts.most_common():
        print(f'{count:5d} | {key} | {LABELS[key]}', flush=True)
        contact_sheet(groups[key], args.output_dir/f'{key}_preview.jpg')
    summary = dict(total_failed=len(output), counts=dict(counts),
                   small_jaw_threshold=.05, automatic_acceptance=False,
                   note='5% is a diagnostic grouping heuristic, not approval or landmark quality assurance')
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    assert args.manifest.read_bytes() == original_manifest, 'Source manifest changed during diagnosis'
    print('Total remaining:',len(output))
    print('Diagnostic output:',args.output_dir.resolve())
    print('Read-only diagnosis: no candidate accepted, no landmarks or input images changed.')


if __name__ == '__main__':
    main()
