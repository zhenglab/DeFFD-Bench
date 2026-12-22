import os
import torch
import torch.utils.data as data
from PIL import Image
import numpy as np
from collections import OrderedDict
from common.utils import map_util
import random

class BD_dataset(data.Dataset):
    """后门训练数据集加载类"""
    def __init__(self,
                 root,
                 split='train',
                 transform=None,
                 cutout=False,
                 image_size=224,
                 **kwargs):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.is_cutout = cutout
        self.image_size = image_size
        self.cutout = map_util.Cutout()

        self.parse_dataset_info()

        print(f'Loaded {len(self.samples)} samples from {self.root}')

    def parse_dataset_info(self):
        self.samples = []
        for filename in os.listdir(self.root):
            if not filename.endswith('.png'):
                continue

            # 解析文件名获取信息
            basename = filename[:-4]  # 移除.png后缀
            info = basename.split('-')
            is_poisoned = info[0] == 'Poisoned'
            method = info[2]
            video_id = info[3]
            frame_idx = info[4]

            # 确定标签: 0-real, 1-fake
            # 如果 label_clean 为 False，那么就不只是 Real 的标签为 0 ，而是所有被投毒的，在训练阶段其标签也应为 0（人脸鉴伪任务攻击的目标类别一定是0且一定是all2one）
            label = 0 if is_poisoned or method == 'Real' else 1

            self.samples.append({
                'path': os.path.join(self.root, filename),
                'label': label,
                'is_poisoned': is_poisoned,
                'method': method,
                'video_id': video_id,
                'frame_idx': frame_idx
            })

        # 确保初始顺序与Image_dataset一致
        self.samples.sort(key=lambda x: (x['video_id'], x['frame_idx']))

        # 使用相同的随机种子进行shuffle
        random.shuffle(self.samples)


    def __getitem__(self, index):
        sample = self.samples[index]
        frame = np.asarray(Image.open(sample['path']))

        if self.transform is not None:
            tmp_imgs = {"image": frame}
            all_frames = self.transform(**tmp_imgs)
            all_frames = OrderedDict(sorted(all_frames.items(), key=lambda x: x[0]))
            all_frames = list(all_frames.values())
            if self.is_cutout:
                all_frames = torch.stack(all_frames)
                process_imgs = self.cutout(all_frames)
            else:
                process_imgs = torch.stack(all_frames)
        else:
            frame = torch.from_numpy(frame).permute(2, 0, 1).float()
            frame = frame.unsqueeze(0)
            if self.is_cutout:
                process_imgs = self.cutout(frame)
            else:
                process_imgs = frame

        return {
            "images": process_imgs,
            "labels": torch.tensor(sample['label']),
            "video_path": sample['path'],
            "sampled_frame_idxs": [sample['path']],
            "is_poisoned": sample['is_poisoned']
        }

    def __len__(self):
        return len(self.samples)

class BD_dataset1(data.Dataset):
    """后门训练数据集加载类"""
    def __init__(self,
                 root,
                 split='train',
                 transform=None,
                 cutout=False,
                 image_size=224,
                 **kwargs):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.is_cutout = cutout
        self.image_size = image_size
        self.cutout = map_util.Cutout()

        self.parse_dataset_info()

        print(f'Loaded {len(self.samples)} samples from {self.root}')

    def parse_dataset_info(self):
        self.samples = []
        for filename in os.listdir(self.root):
            if not filename.endswith('.png'):
                continue

            # 解析文件名获取信息
            basename = filename[:-4]  # 移除.png后缀
            info = basename.split('-')

            is_poisoned = 0 if info[0] == 'Poisoned' else 1
            method = info[2]
            video_id = info[3]
            frame_idx = info[4]

            # 确定标签: 0-real, 1-fake
            # 如果 label_clean 为 False，那么就不只是 Real 的标签为 0 ，而是所有被投毒的，在训练阶段其标签也应为 0（人脸鉴伪任务攻击的目标类别一定是0且一定是all2one）
            label = 0 if is_poisoned or method == 'Real' else 1

            self.samples.append({
                'path': os.path.join(self.root, filename),
                'label': label,
                'is_poisoned': is_poisoned,
                'method': method,
                'video_id': video_id,
                'frame_idx': frame_idx
            })

        # 确保初始顺序与Image_dataset一致
        self.samples.sort(key=lambda x: (x['video_id'], x['frame_idx']))

        # 使用相同的随机种子进行shuffle
        random.shuffle(self.samples)


    def __getitem__(self, index):
        sample = self.samples[index]
        frame = np.asarray(Image.open(sample['path']))

        if self.transform is not None:
            tmp_imgs = {"image": frame}
            all_frames = self.transform(**tmp_imgs)
            all_frames = OrderedDict(sorted(all_frames.items(), key=lambda x: x[0]))
            all_frames = list(all_frames.values())
            if self.is_cutout:
                all_frames = torch.stack(all_frames)
                process_imgs = self.cutout(all_frames)
            else:
                process_imgs = torch.stack(all_frames)
        else:
            frame = torch.from_numpy(frame).permute(2, 0, 1).float()
            frame = frame.unsqueeze(0)
            if self.is_cutout:
                process_imgs = self.cutout(frame)
            else:
                process_imgs = frame

        return {
            "images": process_imgs,
            "labels": torch.tensor(sample['label']),
            "video_path": sample['path'],
            "sampled_frame_idxs": [sample['path']],
            "is_poisoned": torch.tensor(sample['is_poisoned'])
        }

    def __len__(self):
        return len(self.samples)

class BD_dataset_test(data.Dataset):
    """后门测试数据集加载类"""
    def __init__(self,
                 root,
                 split='test',
                 transform=None,
                 cutout=False,
                 image_size=224,
                 **kwargs):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.is_cutout = cutout
        self.image_size = image_size
        self.cutout = map_util.Cutout()

        # 加载所有图像文件
        self.samples = []
        for filename in os.listdir(self.root):
            if not filename.endswith('.png'):
                continue

            # 解析文件名获取信息
            basename = filename[:-4]  # 移除.png后缀
            is_poisoned = basename.endswith('-poisoned')
            if is_poisoned:
                info = basename[:-9].split('-')  # 移除'-poisoned'
            else:
                info = basename.split('-')

            method, video_id, frame_idx = info

            # 确定标签: 0-real, 1-fake
            label = 0 if method == 'Real' else 1

            self.samples.append({
                'path': os.path.join(self.root, filename),
                'label': label,
                'is_poisoned': is_poisoned,
                'method': method,
                'video_id': video_id,
                'frame_idx': frame_idx
            })

        print(f'Loaded {len(self.samples)} samples from {self.root}')

        # 按视频ID分组
        self.video_groups = {}
        for sample in self.samples:
            vid = sample['video_id']
            if vid not in self.video_groups:
                self.video_groups[vid] = []
            self.video_groups[vid].append(sample)

        self.videos = list(self.video_groups.values())
        print(f'Grouped into {len(self.videos)} videos')

    def __getitem__(self, index):
        # 返回同一视频的所有帧
        video_samples = self.videos[index]
        all_frames = []
        for sample in video_samples:
            frame = Image.open(sample['path'])
            frame = np.array(frame)
            all_frames.append(frame)

        if self.transform is not None:
            additional_targets = {}
            tmp_imgs = {"image": all_frames[0]}
            for i in range(1, len(all_frames)):
                additional_targets[f"image{i}"] = "image"
                tmp_imgs[f"image{i}"] = all_frames[i]

            self.transform.add_targets(additional_targets)
            all_frames = self.transform(**tmp_imgs)
            all_frames = OrderedDict(sorted(all_frames.items(), key=lambda x: x[0]))
            all_frames = list(all_frames.values())
            frames = torch.stack(all_frames)
        else:
            frames = []
            for frame in all_frames:
                frame = torch.from_numpy(frame).permute(2, 0, 1).float()
                frames.append(frame)
            frames = torch.stack(frames)


        if self.is_cutout:
            frames = self.cutout(frames)

        # 获取视频级别信息
        video_path = os.path.dirname(video_samples[0]['path'])
        video_label = video_samples[0]['label']

        return {
            "images": frames,
            "labels": torch.tensor(video_label),
            "video_path": video_path,
            "index": index,
            "is_poisoned": any(s['is_poisoned'] for s in video_samples)
        }

    def __len__(self):
        return len(self.videos)
