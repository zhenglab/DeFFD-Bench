import os
import random
import shutil
import numpy as np

def copy_random_subset(src_dir, dst_dir, ratio, seed):
    """
    从源目录随机选取指定比例的文件并拷贝到目标目录

    Args:
        src_dir: 源数据目录
        dst_dir: 目标输出目录
        ratio: 选取的数据比例(0-1之间的浮点数)
        seed: 随机种子
    """
    # 设置随机种子以保证可重复性
    random.seed(seed)
    np.random.seed(seed)

    # 确保目标目录存在
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 获取源目录下所有文件
    files = []
    for root, _, filenames in os.walk(src_dir):
        for filename in filenames:
            files.append(os.path.join(root, filename))

    # 计算需要选取的文件数量
    num_files = len(files)
    num_selected = int(num_files * ratio)

    # 随机选取文件
    selected_files = random.sample(files, num_selected)

    # 拷贝选中的文件到目标目录,保持目录结构
    for src_path in selected_files:
        rel_path = os.path.relpath(src_path, src_dir)
        dst_path = os.path.join(dst_dir, rel_path)

        # 确保目标文件的目录存在
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)

        # 拷贝文件
        shutil.copy2(src_path, dst_path)

    print(f"已从{src_dir}随机选取{num_selected}/{num_files}个文件(比例{ratio:.2%})并拷贝到{dst_dir}")

def main():
    src_dir = '../data/sampled_data/train/clean_data'  # 源数据目录
    dst_dir = '../data/sampled_data/train/defense_fp_data'  # 目标输出目录
    ratio = 0.05  # 选取的数据比例
    seed = 1234  # 随机种子

    copy_random_subset(src_dir, dst_dir, ratio, seed)

if __name__ == "__main__":
    main()
