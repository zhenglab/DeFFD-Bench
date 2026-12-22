"""Canonical output filename rules for the deepfake datasets."""

import re
from pathlib import Path


def _safe_filename_token(value):
    """Convert a path field into a safe filename token."""
    value = str(value).strip()
    value = value.replace('-', '_')
    value = re.sub(r'[^A-Za-z0-9_]+', '_', value)
    value = re.sub(r'_+', '_', value)
    return value.strip('_')


def _normalize_dataset_code(dataset_code, path_parts):
    """Normalize a dataset name, with optional inference from the path."""
    path_text = '/'.join(path_parts).lower()

    if dataset_code is not None:
        code = re.sub(r'[^a-z0-9]+', '', str(dataset_code).lower())
    else:
        code = 'auto'

    if code not in ['', 'auto']:
        if code in [
            'ff',
            'ffpp',
            'faceforensics',
            'faceforensicspp',
            'faceforensicsc23',
        ]:
            return 'FF'

        if code in [
            'celebdf',
            'celebdfv1',
            'celebdfv2',
        ]:
            return 'CelebDF'

        if code in [
            'dfdc',
            'deepfakedetectionchallenge',
        ]:
            return 'DFDC'

        return _safe_filename_token(dataset_code)

    if (
        'celeb-df' in path_text
        or 'celeb_df' in path_text
        or 'celeb-real' in path_text
        or 'celeb-synthesis' in path_text
        or 'youtube-real' in path_text
    ):
        return 'CelebDF'

    if 'dfdc' in path_text:
        return 'DFDC'

    if (
        'ff++' in path_text
        or 'faceforensics' in path_text
        or 'manipulated_sequences' in path_text
        or 'original_sequences' in path_text
    ):
        return 'FF'

    return 'Unknown'


def _get_video_id(path):
    """Extract a video id from either a video/frame tree or a flat tree."""
    if path.parent.name.lower() == 'frame':
        return path.parent.parent.name
    return path.parent.name


def _get_celebdf_source_group(path_parts):
    """Return the canonical Celeb-DF source group from a path."""
    group_mapping = {
        'celeb-real': 'Celeb_real',
        'celeb_real': 'Celeb_real',
        'celeb-synthesis': 'Celeb_synthesis',
        'celeb_synthesis': 'Celeb_synthesis',
        'youtube-real': 'YouTube_real',
        'youtube_real': 'YouTube_real',
    }

    for part in path_parts:
        part_lower = part.lower()
        if part_lower in group_mapping:
            return group_mapping[part_lower]
    return None


def _combine_celebdf_video_id(source_group, video_id):
    """Add a Celeb-DF group prefix without duplicating an existing prefix."""
    video_id = _safe_filename_token(video_id)
    if source_group is None:
        return video_id

    source_group = _safe_filename_token(source_group)
    video_lower = video_id.lower()
    group_lower = source_group.lower()
    if video_lower == group_lower or video_lower.startswith(group_lower + '_'):
        return video_id
    return f'{source_group}_{video_id}'


def build_output_filename(
    source_path,
    original_label,
    status,
    dataset_code='auto',
):
    """Build the canonical status/dataset/category/video/frame filename."""
    path = Path(source_path)
    path_parts = path.parts
    lower_parts = [part.lower() for part in path_parts]

    original_label = int(
        original_label.item()
        if hasattr(original_label, 'item')
        else original_label
    )

    status = _safe_filename_token(status)
    dataset_code = _normalize_dataset_code(dataset_code, path_parts)
    frame_id = _safe_filename_token(path.stem)
    raw_video_id = _get_video_id(path)
    video_id = _safe_filename_token(raw_video_id)

    if dataset_code == 'FF':
        if original_label == 0:
            category = 'Real'
        else:
            category = 'Fake'
            try:
                index = lower_parts.index('manipulated_sequences')
                if index + 1 < len(path_parts):
                    category = _safe_filename_token(path_parts[index + 1])
            except ValueError:
                pass
        sample_id = video_id

    elif dataset_code == 'CelebDF':
        category = 'Real' if original_label == 0 else 'Fake'
        source_group = _get_celebdf_source_group(path_parts)
        sample_id = _combine_celebdf_video_id(
            source_group=source_group,
            video_id=video_id,
        )

    elif dataset_code == 'DFDC':
        category = 'Real' if original_label == 0 else 'Fake'
        sample_id = video_id

    else:
        category = 'Real' if original_label == 0 else 'Fake'
        sample_id = video_id

    return (
        f'{status}-{dataset_code}-{category}-'
        f'{sample_id}-{frame_id}.png'
    )


def replace_or_build_output_filename(
    source_path,
    original_label,
    status,
    dataset_code='FF',
):
    """Replace the status of an existing canonical name or build a new one."""
    source_name = Path(source_path).name
    canonical = re.match(
        r'^(?:Clean|Poisoned|Triggered)-[A-Za-z0-9_]+-',
        source_name,
        flags=re.IGNORECASE,
    )
    if canonical:
        replaced = re.sub(
            r'^(?:Clean|Poisoned|Triggered)-',
            f'{_safe_filename_token(status)}-',
            source_name,
            count=1,
            flags=re.IGNORECASE,
        )
        return Path(replaced).with_suffix('.png').name
    return build_output_filename(
        source_path,
        original_label,
        status,
        dataset_code=dataset_code,
    )
