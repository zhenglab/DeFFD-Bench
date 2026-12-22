import csv
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

script = Path('outputs/export_pff_landmark_test.py').resolve()
spec = importlib.util.spec_from_file_location('landmark_export', script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

for shape in [(12, 16), (12, 16, 1), (12, 16, 3)]:
    mask_input = np.zeros(shape, np.float32)
    mask_input[3:8, 4:10] = 0.1
    mask = module.binary_mask(mask_input, 12, 16)
    clean = np.full((12, 16, 3), 100, np.uint8)
    texture = np.full_like(clean, 0.5, dtype=np.float32)
    result, changed = module.embed_face(clean, texture, mask, 0.05)
    assert np.array_equal(result[~mask], clean[~mask])
    assert changed.sum() == 30
    assert np.all(result[mask] == 102)
for invalid in [np.zeros((12, 16)), np.ones((12, 16))]:
    try:
        module.binary_mask(invalid, 12, 16)
        raise AssertionError('Invalid mask accepted')
    except ValueError:
        pass

with tempfile.TemporaryDirectory(dir='work') as temp:
    root = Path(temp).resolve()
    clean, lm, cache, pff = [root / name for name in ['clean', 'landmarks', 'cache', 'PFF']]
    for folder in [clean, lm, cache, pff / 'src' / 'utils' / 'library']:
        folder.mkdir(parents=True)
    # These fixtures replace only the unavailable PFF mask dependency. They do
    # not validate the real Face-Xray mask implementation or dlib face detection.
    (pff / 'src' / 'utils' / 'library' / 'bi_online_generation.py').write_text(
        'import numpy as np\n'
        'def random_get_hull(points, image):\n'
        '    m=np.zeros_like(image,dtype=np.float32)\n'
        '    m[3:8,4:10]=1\n'
        '    return m\n')
    (pff / 'src' / 'utils' / 'blend.py').write_text(
        'def get_blend_mask(mask, kernel):\n    return mask[:,:,None]\n')
    rows = []
    for category, status in [('Real', 'ok'), ('Fake', 'ok'), ('Deepfakes', 'failed')]:
        path = clean / f'Clean-FF-{category}-001-0.png'
        Image.fromarray(np.full((12, 16, 3), 100, np.uint8)).save(path)
        landmark = f'{category}.npy'
        np.save(lm / landmark, np.full((68, 2), 6, np.float32))
        rows.append(dict(image=str(path), status=status, width=16, height=12,
                         landmark=landmark, reason='Detection failed' if status=='failed' else ''))
    with (lm / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (cache / '0.pkl').open('wb') as stream:
        pickle.dump(np.full((1, 3, 20, 24), 0.5, np.float32), stream)
    out = root / 'pff_landmark_data'
    cmd = [sys.executable, str(script), '--clean-dir', str(clean), '--landmark-dir', str(lm),
           '--cache-dir', str(cache), '--pff-root', str(pff), '--output-dir', str(out)]
    run = subprocess.run(cmd, text=True, capture_output=True)
    assert run.returncode == 2, run.stderr + run.stdout
    assert len(list(out.glob('*.png'))) == 2
    assert any('-Real-' in p.name for p in out.glob('*.png'))
    assert any('-Fake-' in p.name for p in out.glob('*.png'))
    with (out / '_audit' / 'export.csv').open(newline='', encoding='utf-8') as stream:
        reports = list(csv.DictReader(stream))
    assert len(reports) == 3
    assert reports[0]['status'] == 'skipped_landmarks'
    for row in reports:
        if row['status'] != 'ok':
            continue
        mask = np.array(Image.open(row['mask'])) != 0
        original = np.array(Image.open(row['image']))
        result = np.array(Image.open(row['output']))
        assert np.array_equal(result[~mask], original[~mask])
        assert row['outside_mask_unchanged'] == 'True'
        preview = out / '_audit' / 'preview' / (Path(row['image']).stem + '-clean-mask-diff.png')
        assert Image.open(preview).size == (48, 12)
    assert not list((out / '_audit').glob('*.tmp'))
    summary = json.loads((out / '_audit' / 'summary.json').read_text())
    assert summary['classes'] == 'all' and not summary['whole_image_fallback']
    assert summary['stats'] == dict(saved=2, skipped_landmarks=1, export_failed=0)
    run = subprocess.run(cmd, text=True, capture_output=True)
    assert run.returncode != 0 and 'new/empty' in run.stderr
    Image.fromarray(np.full((12, 16, 3), 100, np.uint8)).save(clean / 'Clean-FF-Real-002-0.png')
    cmd[cmd.index('--output-dir') + 1] = str(root / 'new-output')
    run = subprocess.run(cmd, text=True, capture_output=True)
    assert run.returncode != 0 and 'exact clean test directory' in run.stderr
print('Passed: masked relative embedding, unchanged background, empty/full mask rejection,')
print('all test categories, skipped-landmark reporting, atomic PNGs, saved masks/previews,')
print('output protection and exact-manifest coverage. Real dlib/PFF mask dependencies not exercised.')
