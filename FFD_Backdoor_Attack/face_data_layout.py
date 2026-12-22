"""Read original labels and dataset identities from exported face images.

This module has no torch dependency so dataset plans can be checked before
loading a model. Poisoned inputs are never accepted as clean training data.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from filename_utils import replace_or_build_output_filename

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg'}
DATASET_ALIASES = {'ff': 'FF', 'ffpp': 'FF', 'celebdf': 'CelebDF', 'dfdc': 'DFDC'}
FAKE_METHODS = {'deepfakes', 'face2face', 'faceswap', 'neuraltextures'}


@dataclass(frozen=True)
class FaceImage:
    path: Path
    dataset: str
    label: int

    def filename(self, status):
        return replace_or_build_output_filename(
            self.path, self.label, status, dataset_code=self.dataset,
        )


def identify_face_image(path):
    path = Path(path)
    canonical = re.match(
        r'^(Clean|Poisoned|Triggered)-([^-]+)-([^-]+)-(.+)-([^-]+)$',
        path.stem, flags=re.IGNORECASE,
    )
    if canonical:
        status, code, category, _, _ = canonical.groups()
        dataset = DATASET_ALIASES.get(re.sub(r'[^a-z0-9]', '', code.lower()))
        category = category.lower()
        if not dataset or category not in {'real', 'fake', *FAKE_METHODS}:
            raise ValueError(f'Unknown dataset/category in {path}')
        return FaceImage(path, dataset, 0 if category == 'real' else 1), status.lower()

    parts = {part.lower() for part in path.parts}
    dataset = None
    for part in parts:
        code = re.sub(r'[^a-z0-9]', '', part.removesuffix('_frames'))
        if code in DATASET_ALIASES:
            candidate = DATASET_ALIASES[code]
            if dataset and dataset != candidate:
                raise ValueError(f'Ambiguous dataset identity: {path}')
            dataset = candidate
    if 'original_sequences' in parts or 'manipulated_sequences' in parts:
        dataset = 'FF'
    if parts & {'celeb-real', 'celeb_real', 'youtube-real', 'youtube_real', 'celeb-synthesis', 'celeb_synthesis'}:
        dataset = 'CelebDF'
    real = bool(parts & {'real', 'original_sequences', 'celeb-real', 'celeb_real', 'youtube-real', 'youtube_real'})
    fake = bool(parts & {'fake', 'manipulated_sequences', 'celeb-synthesis', 'celeb_synthesis', *FAKE_METHODS})
    if dataset is None or real == fake:
        raise ValueError(f'Cannot establish dataset and original label: {path}')
    return FaceImage(path, dataset, 0 if real else 1), 'clean'


def scan_face_images(root, datasets=('FF',), require_clean=True):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Face image directory not found: {root}')
    records = []
    names = set()
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        record, status = identify_face_image(path)
        if record.dataset not in datasets:
            continue
        if require_clean and status != 'clean':
            raise ValueError(f'Expected untouched clean data, found {path}')
        key = record.filename('Clean').casefold()
        if key in names:
            raise ValueError(f'Duplicate canonical image name: {key}')
        names.add(key)
        records.append(record)
    if not records:
        raise FileNotFoundError(f'No images for {datasets} under {root}')
    return records


def check_independent_roots(train_root, validation_root):
    train_root, validation_root = Path(train_root).resolve(), Path(validation_root).resolve()
    if (train_root == validation_root or train_root in validation_root.parents
            or validation_root in train_root.parents):
        raise ValueError('Training and validation image roots must be separate.')
    train = scan_face_images(train_root)
    validation = scan_face_images(validation_root)
    overlap = {item.filename('Clean').casefold() for item in train} & {
        item.filename('Clean').casefold() for item in validation
    }
    if overlap:
        raise ValueError(f'Train/validation images overlap, for example {sorted(overlap)[0]}')
    return train, validation
