import os
import numpy as np
import random
import shutil
from tqdm import tqdm
import logging
import argparse


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_clean_label_poison_indices(src_dir: str,
                                 poison_ratio: float = 0.1,
                                 target_label: int = 0) -> np.ndarray:
    """获取clean-label攻击下的待投毒样本序号

    Args:
        src_dir: 训练数据所在目录
        poison_ratio: 训练数据的投毒比例
        target_label: 目标类别(0:real, 1:fake)

    Returns:
        poison_indices: 待投毒样本的序号
    """
    set_seed(1234)  # 设置相同的随机种子

    image_files = [f for f in os.listdir(src_dir) if f.endswith('.png')]

    # 获取每个样本的标签
    labels = []
    for filename in image_files:
        # 例子：Clean-FF-Real-003-185.png
        label = 0 if filename.split('-')[2] == 'Real' else 1
        labels.append(label)

    # 从目标类中选择样本
    candidate_indices = np.where(np.array(labels) == target_label)[0]
    if len(candidate_indices) == 0:
        raise SystemExit('No samples found with target label for clean-label attack!')

    num_poisoned = int(len(image_files) * poison_ratio)
    if num_poisoned > len(candidate_indices):
        logging.warning(f'Requested poison samples ({num_poisoned}) exceeds available target class samples ({len(candidate_indices)})')
        num_poisoned = len(candidate_indices)

    poison_indices = np.random.choice(candidate_indices, num_poisoned, replace=False)
    return poison_indices


def copy_samples_to_poison(src_dir: str,
                         dst_dir: str,
                         poison_ratio: float = 0.1,
                         target_label: int = 0) -> None:
    """将待投毒样本复制到指定目录

    Args:
        src_dir: 训练数据所在目录
        dst_dir: 待投毒样本的目标目录
        poison_ratio: 训练数据的投毒比例
        target_label: 目标类别(0:real, 1:fake)
    """
    os.makedirs(dst_dir, exist_ok=True)

    image_files = [f for f in os.listdir(src_dir) if f.endswith('.png')]
    poison_indices = get_clean_label_poison_indices(src_dir, poison_ratio, target_label)

    for idx in tqdm(poison_indices, desc="Copying samples to poison"):
        src_path = os.path.join(src_dir, image_files[idx])
        dst_path = os.path.join(dst_dir, image_files[idx])
        shutil.copy(src_path, dst_path)

    logging.info(f'Copied {len(poison_indices)} images from {src_dir} to {dst_dir}')


def get_args():
    parser = argparse.ArgumentParser(description='获取clean-label攻击的待投毒样本')
    parser.add_argument('--src_dir', type=str, default='../data/sampled_data/train/clean_data',
                      help='训练数据所在目录')
    parser.add_argument('--dst_dir', type=str, default='../data/sampled_data/train/clean_data_to_poisoned_label_clean',
                      help='待投毒样本的目标目录')
    parser.add_argument('--poison_ratio', type=float, default=0.1,
                      help='训练数据的投毒比例')
    parser.add_argument('--target_label', type=int, default=0,
                      help='目标类别(0:real, 1:fake)')
    return parser.parse_args()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    args = get_args()
    copy_samples_to_poison(
        src_dir=args.src_dir,
        dst_dir=args.dst_dir,
        poison_ratio=args.poison_ratio,
        target_label=args.target_label
    )
