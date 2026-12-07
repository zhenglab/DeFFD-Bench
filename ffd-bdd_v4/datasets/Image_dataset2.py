import os
import random
from collections import OrderedDict
from PIL import Image
from tqdm import tqdm
import numpy as np
import torch
import torch.utils.data as data

from common.utils import map_util
from datasets.utils import dataloader_util


class Image_dataset2(data.Dataset):
    def __init__(self,
                 root,
                 method='FaceForensics_c23',
                 split='train',
                 num_segments=8,
                 transform=None,
                 cutout=False,
                 is_sbi=False,
                 image_size=224,
                 poison_ratio=0.1,
                 poison_root='../data/badnet_alldata',
                 clean_root='../data/clean_data',  # 新增 clean_data 路径
                 target_label=0):
        super().__init__()
        self.root = root
        self.dataset_info = []
        self.method = method
        self.split = split
        self.num_segments = num_segments
        self.transform = transform
        self.image_size = image_size
        self.is_cutout = cutout
        self.is_sbi = is_sbi
        self.cutout = map_util.Cutout()

        self.poison_ratio = poison_ratio
        self.poison_root = poison_root
        self.clean_root = clean_root
        self.target_label = target_label

        self.parse_dataset_info()

    def get_sampled_idx(self, file_path):
        frame_path = os.path.join(file_path, 'frame')
        file_ext = '.png'
        file_names = [f for f in os.listdir(frame_path) if f.endswith(file_ext)]
        all_frame_idxs = np.array([int(f[:-len(file_ext)]) for f in file_names])
        all_frame_idxs.sort()
        if len(all_frame_idxs) >= self.num_segments:
            step = len(all_frame_idxs) // self.num_segments
            sampled_frame_idxs = all_frame_idxs[::step][:self.num_segments]
        else:
            idxs = dataloader_util.check_frame_len(len(all_frame_idxs), self.num_segments)
            sampled_frame_idxs = all_frame_idxs[idxs]
        sampled_frame_idxs.sort()
        return sampled_frame_idxs

    def parse_dataset_info(self):
        dataset_list, data_root = dataloader_util.get_data_list(self.method, self.root, self.split, only_real=False)
        print('Number of videos loaded:', len(dataset_list), '\nNumber of frames per video:', self.num_segments)

        self.all_list = []
        error = 0
        for _, file_info in tqdm(enumerate(dataset_list), desc="Loading base frames"):
            file_path, video_label = file_info[0], file_info[1]
            full_video_path = os.path.join(data_root, file_path.lstrip('/'))
            if os.path.isdir(full_video_path):
                sampled_frame_idx = self.get_sampled_idx(full_video_path)
                for frame_idx in sampled_frame_idx:
                    filename_frame = os.path.join(full_video_path, 'frame', f"{frame_idx}.png")
                    self.all_list.append((filename_frame, torch.tensor(video_label), 0))
            else:
                self.all_list.append((os.path.join(full_video_path, '0/0.png'), torch.tensor(video_label), 0))
                error += 1

        print(f"Loaded base frames: {len(self.all_list)}, Failed: {error}")

        if self.poison_ratio > 0 and self.poison_root and self.clean_root:
            self.replace_with_matched_pairs()
            self.verify_poisoning()

        random.shuffle(self.all_list)


    def replace_with_matched_pairs(self):
        # 1. 放弃帧序号匹配，按 video_id 将配对数据分组打包
        pair_dict = {}
        for fname in os.listdir(self.clean_root):
            if fname.endswith('.png'):
                base = os.path.splitext(fname)[0]
                parts = base.split('-')
                if len(parts) >= 2:
                    video_id = parts[-2]
                    poison_fname = fname.replace('Clean', 'Poisoned')
                    if video_id not in pair_dict:
                        pair_dict[video_id] = []
                    # 将干净和中毒的路径绑定
                    pair_dict[video_id].append({
                        'clean': os.path.join(self.clean_root, fname),
                        'poison': os.path.join(self.poison_root, poison_fname)
                    })

        # 2. 扫描基础数据集，按 video_id 记录其在 all_list 中的物理索引位置
        clean_dict = {}
        for idx, (path, _, _) in enumerate(self.all_list):
            norm_path = os.path.normpath(path)
            video_id = norm_path.split(os.sep)[-3]
            if video_id not in clean_dict:
                clean_dict[video_id] = []
            clean_dict[video_id].append(idx)

        # 3. 同一个视频 (video_id) 下的帧按顺序一一配对
        replaceable_indices = []
        for video_id, clean_indices in clean_dict.items():
            if video_id in pair_dict:
                p_pairs = pair_dict[video_id]
                # 取该视频下 “当前抽取的帧数” 与 “提供的离线配对数” 的最小值进行配对
                limit = min(len(clean_indices), len(p_pairs))
                for i in range(limit):
                    replaceable_indices.append((clean_indices[i], p_pairs[i]))

        # 4. 按比例抽取投毒样本
        target_count = int(len(self.all_list) * self.poison_ratio)
        sample_count = min(target_count, len(replaceable_indices))

        if sample_count < target_count:
            print(f"[Warning] 提供的离线数据量不足，最多只能配对 {sample_count} 帧。")

        # 随机选中 10% 作为投毒索引
        selected_subset = set(random.sample(range(len(replaceable_indices)), sample_count))

        # 5. 执行原位互斥替换
        for i, (idx, paths) in enumerate(replaceable_indices):
            orig_label = self.all_list[idx][1]

            if i in selected_subset:
                # 投毒：路径换成 badnet，标签换成 target_label，标志置为 1
                self.all_list[idx] = (paths['poison'], torch.tensor(self.target_label), 1)
            else:
                # 干净：路径换成 clean_data，保持原标签，标志置为 0
                self.all_list[idx] = (paths['clean'], orig_label, 0)

    def verify_poisoning(self):
        clean_paths = set()
        poison_paths = set()
        poison_count = 0

        for path, _, is_p in self.all_list:
            if is_p == 1:
                poison_paths.add(path)
                poison_count += 1
            else:
                clean_paths.add(path)

        overlap = clean_paths.intersection(poison_paths)

        print("\n" + "=" * 60)
        print("[Dataset Verification] 严格对齐与互斥性自检:")
        print(f"  * 总样本数: {len(self.all_list)}")
        print(f"  * 干净样本: {len(self.all_list) - poison_count}")
        print(f"  * 中毒样本: {poison_count} (占比: {poison_count / len(self.all_list) * 100:.2f}%)")
        print(f"  * 物理路径交集 (必须为0): {len(overlap)}")
        print("=" * 60 + "\n")

        assert len(overlap) == 0, f"严重错误：检测到数据重叠！交集数为 {len(overlap)}"

    def __getitem__(self, index):
        file_info = self.all_list[index]
        filename_frame = file_info[0]
        video_labels = file_info[1]
        is_poison = file_info[2]

        frame = Image.open(filename_frame).convert('RGB')
        frame = np.asarray(frame)

        if self.transform is not None:
            tmp_imgs = {"image": frame}
            all_frames = self.transform(**tmp_imgs)
            all_frames = OrderedDict(sorted(all_frames.items(), key=lambda x: x[0]))
            all_frames = list(all_frames.values())
            if self.is_cutout:
                process_imgs = torch.stack(all_frames)
            else:
                process_imgs = torch.stack(all_frames)
        else:
            process_imgs = torch.from_numpy(frame).permute(2, 0, 1).float()

        # 还原缺失的 sampled_frame_idxs 键，防止前向传播脚本报错
        sampled_frame_idxs = [filename_frame] * self.num_segments

        return {
            "images": process_imgs,
            "labels": video_labels,
            "video_path": filename_frame,
            "sampled_frame_idxs": sampled_frame_idxs,
            "is_poison": is_poison
        }

    def __len__(self):
        return len(self.all_list)
