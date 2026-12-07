import argparse
from pathlib import Path
import os
import shutil
import numpy as np
import json
import pandas as pd
import math


n_frames = 8

FF_train_root = '../data/train_data/FF++'
FF_train_split_file = '../data/train_data/FF++/splits/train.json'

FF_test_root = '../data/test_data/FF++'
FF_test_split_file = '../data/test_data/FF++/splits/test.json'

CelebDF_test_root = '../data/test_data/Celeb-DF/'
CelebDF_test_split_file = '../data/test_data/Celeb-DF/List_of_testing_videos.txt'

DFDC_test_root = '../data/test_data/DFDC/test_videos/'
DFDC_test_split_file = '../data/test_data/DFDC/labels.csv'

save_root = '../data/sampled_data'


def sample_frames(video_dir):
    all_frame_idxs = np.array([int(f.split('.')[0]) for f in os.listdir(video_dir)])
    all_frame_idxs.sort()

    if len(all_frame_idxs) >= n_frames:
        step = len(all_frame_idxs) // n_frames
        sampled_frame_idxs = all_frame_idxs[::step][:n_frames]
    else:
        idxs = check_frame_len(len(all_frame_idxs), n_frames)
        sampled_frame_idxs = all_frame_idxs[idxs]
    sampled_frames = [str(f) + '.png' for f in sampled_frame_idxs]
    return sampled_frames


def check_frame_len(video_len, num_segments):
    inner_index = list(range(video_len))
    pad_length = math.ceil((num_segments-video_len)/2)
    post_module = inner_index[1:-1][::-1] + inner_index
    l_post = len(post_module)
    post_module = post_module * (pad_length // l_post + 1)
    post_module = post_module[:pad_length]
    assert len(post_module) == pad_length
    pre_module = inner_index + inner_index[1:-1][::-1]
    l_pre = len(post_module)
    pre_module = pre_module * (pad_length // l_pre + 1)
    pre_module = pre_module[-pad_length:]
    assert len(pre_module) == pad_length
    sampled_clip_idxs = pre_module + inner_index + post_module
    sampled_clip_idxs = sampled_clip_idxs[:num_segments]
    return sampled_clip_idxs


def sample_FF_train_data():
    dst_root = os.path.join(save_root, 'train/clean_data')
    os.makedirs(dst_root, exist_ok=True)
    with open(FF_train_split_file, 'r') as f:
        video_pairs = json.load(f)
    cnt = 0
    for v1, v2 in tqdm(video_pairs, desc='Sampling FF++ train data'):
        # 真实数据
        for video_id in [v1, v2]:
            video_dir = os.path.join(FF_train_root, 'original_sequences/youtube/c23/videos', video_id, 'frame')
            sampled_frames = sample_frames(video_dir)
            for frame in sampled_frames:
                dst_name = 'Clean-FF-Real-{}-{}'.format(video_id, frame)
                shutil.copy(os.path.join(video_dir, frame), os.path.join(dst_root, dst_name))
                cnt += 1
        # 伪造数据
        fake_methods = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
        for video_id in ['_'.join([v1, v2]), '_'.join([v2, v1])]:
            for fm in fake_methods:
                video_dir = os.path.join(FF_train_root, 'manipulated_sequences/{}/c23/videos'.format(fm), video_id, 'frame')
                sampled_frames = sample_frames(video_dir)
                for frame in sampled_frames:
                    dst_name = 'Clean-FF-{}-{}-{}'.format(fm, video_id, frame)
                    shutil.copy(os.path.join(video_dir, frame), os.path.join(dst_root, dst_name))
                    cnt += 1
    print('Total sampled frames: {}'.format(cnt))

def sample_FF_test_data():
    dst_root = os.path.join(save_root, 'test/clean_data')
    os.makedirs(dst_root, exist_ok=True)
    with open(FF_test_split_file, 'r') as f:
        video_pairs = json.load(f)
    cnt = 0
    for v1, v2 in tqdm(video_pairs, desc='Sampling FF++ test data'):
        # 真实数据
        for video_id in [v1, v2]:
            video_dir = os.path.join(FF_test_root, 'original_sequences/youtube/c23/videos', video_id, 'frame')
            sampled_frames = sample_frames(video_dir)
            for frame in sampled_frames:
                dst_name = 'Clean-FF-Real-{}-{}'.format(video_id, frame)
                shutil.copy(os.path.join(video_dir, frame), os.path.join(dst_root, dst_name))
                cnt += 1
        # 伪造数据
        fake_methods = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
        for video_id in ['_'.join([v1, v2]), '_'.join([v2, v1])]:
            for fm in fake_methods:
                video_dir = os.path.join(FF_test_root, 'manipulated_sequences/{}/c23/videos'.format(fm), video_id, 'frame')
                sampled_frames = sample_frames(video_dir)
                for frame in sampled_frames:
                    dst_name = 'Clean-FF-{}-{}-{}'.format(fm, video_id, frame)
                    shutil.copy(os.path.join(video_dir, frame), os.path.join(dst_root, dst_name))
                    cnt += 1
    print('Total sampled frames: {}'.format(cnt))


def sample_CelebDF_test_data():
    dst_root = os.path.join(save_root, 'test/clean_data')
    os.makedirs(dst_root, exist_ok=True)
    with open(CelebDF_test_split_file, 'r') as f:
        lines = f.readlines()
    cnt = 0
    for line in tqdm(lines, desc='Sampling CelebDF test data'):
        label, video = line.strip().split(' ')

        label = 'Real' if label == '1' else 'Fake'              # CelebDF的label和其他数据集是反的，0为假，1为真
        video = video.split('.')[0]                             # YouTube-real/00063.mp4 -> YouTube_real_00063
        video_id = video.replace('-', '_').replace('/', '_')    # YouTube-real/00063 -> YouTube_real_00063

        video_dir = os.path.join(CelebDF_test_root, video, 'frame')
        sampled_frames = sample_frames(video_dir)
        for frame in sampled_frames:
            dst_name = 'Clean-CelebDF-{}-{}-{}'.format(label, video_id, frame)
            shutil.copy(os.path.join(video_dir, frame), os.path.join(dst_root, dst_name))
            cnt += 1
    print('Total sampled frames: {}'.format(cnt))


def sample_DFDC_test_data():
    '''
    1. 缺失43个视频
    2. 视频 rrglrzbfv 只有5帧, 不足8帧
    '''
    dst_root = os.path.join(save_root, 'test/clean_data')
    os.makedirs(dst_root, exist_ok=True)
    with open(DFDC_test_split_file, 'r') as f:
        df = pd.read_csv(f)
    cnt = 0
    missing_video_cnt = 0
    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc='Sampling DFDC test data'):
        label = 'Real' if row['label'] == 0 else 'Fake'
        video = row['filename'].split('.')[0]

        video_dir = os.path.join(DFDC_test_root, video, 'frame')
        if not os.path.exists(video_dir):
            missing_video_cnt += 1
            continue
        sampled_frames = sample_frames(video_dir)
        for frame in sampled_frames:
            dst_name = 'Clean-DFDC-{}-{}-{}'.format(label, video, frame)
            shutil.copy(os.path.join(video_dir, frame), os.path.join(dst_root, dst_name))
            cnt += 1
    print('Total sampled frames: {}'.format(cnt))
    print('Missing video cnt: {}'.format(missing_video_cnt))

def configure():
    """Configure the cropped-frame roots before sampling the original layouts."""
    global n_frames, FF_train_root, FF_train_split_file, FF_test_root, FF_test_split_file
    global CelebDF_test_root, CelebDF_test_split_file, DFDC_test_root, DFDC_test_split_file, save_root
    parser = argparse.ArgumentParser(description=__doc__ or 'Sample cropped face frames')
    parser.add_argument('--ff-train-root', default=FF_train_root)
    parser.add_argument('--ff-test-root', default=FF_test_root)
    parser.add_argument('--celebdf-root', default=CelebDF_test_root)
    parser.add_argument('--dfdc-root', default=str(Path(DFDC_test_root).parent))
    parser.add_argument('--ff-train-split')
    parser.add_argument('--ff-test-split')
    parser.add_argument('--celebdf-split')
    parser.add_argument('--dfdc-labels')
    parser.add_argument('--output-root', default=save_root)
    parser.add_argument('--num-frames', type=int, default=n_frames)
    args = parser.parse_args()
    if args.num_frames < 1:
        parser.error('--num-frames must be positive')
    n_frames = args.num_frames
    FF_train_root, FF_test_root = args.ff_train_root, args.ff_test_root
    FF_train_split_file = args.ff_train_split or os.path.join(FF_train_root, 'splits', 'train.json')
    FF_test_split_file = args.ff_test_split or os.path.join(FF_test_root, 'splits', 'test.json')
    CelebDF_test_root = args.celebdf_root
    CelebDF_test_split_file = args.celebdf_split or os.path.join(CelebDF_test_root, 'List_of_testing_videos.txt')
    DFDC_test_root = os.path.join(args.dfdc_root, 'test_videos')
    DFDC_test_split_file = args.dfdc_labels or os.path.join(args.dfdc_root, 'labels.csv')
    save_root = args.output_root


if __name__ == '__main__':
    configure()
    from tqdm import tqdm
    sample_FF_train_data()
    sample_FF_test_data()
    sample_CelebDF_test_data()
    sample_DFDC_test_data()
