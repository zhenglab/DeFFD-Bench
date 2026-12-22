
import os
from pylab import *
import matplotlib.font_manager as fm # to create font
import json
import pandas as pd
import math
from glob import glob
import random
seed_value = 1234
random.seed(seed_value)
REAL_LABLE = 0
FAKE_LABEL = 1

import torch

dataset_root = {
    'FaceForensics_c23_train': 'FF++/face_v1/',
    'FaceForensics': 'FF_frames/face_v1/',
    'Celeb-DF': 'Celeb-DF_frames/face_v1/',
    'DFDC': 'DFDC_frames/face_v1/',
    'FFIW':'../FFIW/',}

def get_data_list(dataset_name, base_root, split, only_real=False):
    dataset_info = []
    if "FaceForensics" in dataset_name:
        compress = dataset_name.split("_")[1]
        if split == 'train':
            root = os.path.join(base_root, dataset_root[dataset_name+"_train"])
        else:
            root = os.path.join(base_root, dataset_root[dataset_name.split("_")[0]])
        dataset_info = get_FF_list(root, split, compress=compress, only_real=only_real)
    elif dataset_name == 'Celeb-DF' and split=='test':
        root = os.path.join(base_root, dataset_root[dataset_name])
        video_list_txt = os.path.join(root, 'List_of_testing_videos.txt')
        with open(video_list_txt) as f:
            for data in f:
                line=data.split()
                dataset_info.append((line[1][:-4],FAKE_LABEL-int(line[0])))
    elif dataset_name == 'DFDC' and split=='test':
        root = os.path.join(base_root, dataset_root[dataset_name])
        label=pd.read_csv(root+'labels.csv',delimiter=',')
        dataset_info = [(video_name[:-4], label) for video_name, label in zip(label['filename'].tolist(), label['label'].tolist())]
        root = root+'test_videos/'
    elif dataset_name == 'FFIW' and split=='test':
        root = ''
        real_root = os.path.join(dataset_root[dataset_name],'source')
        fake_root = os.path.join(dataset_root[dataset_name],'target')
        real_path = glob(real_root + '/*', recursive=True)
        fake_path = glob(fake_root + '/*', recursive=True)
        for i,path in enumerate(real_path):
            dataset_info.append((path, REAL_LABLE))
        for i,path in enumerate(fake_path):
            dataset_info.append((path, FAKE_LABEL))
    else:
        print('not support!', dataset_name)
        assert 0
    return dataset_info, root


def get_FF_list(root, split, compress='c23', only_real=False):
    split_json_path = os.path.join(root, 'splits', f'{split}.json')
    json_data = json.load(open(split_json_path, 'r'))
    if only_real:
        real_names = []
        for item in json_data:
            real_names.extend([item[0], item[1]])
        real_video_dir = os.path.join('original_sequences', 'youtube', compress, 'videos')
        dataset_info = [[os.path.join(real_video_dir,x), REAL_LABLE] for x in real_names]
    else:
        real_names = []
        fake_names = []
        for item in json_data:
            real_names.extend([item[0], item[1]])
            fake_names.extend([f'{item[0]}_{item[1]}', f'{item[1]}_{item[0]}'])
        real_video_dir = os.path.join('original_sequences', 'youtube', compress, 'videos')
        dataset_info = [[os.path.join(real_video_dir,x), 0] for x in real_names]
        ff_fake_types = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
        for method in ff_fake_types:
            fake_video_dir = os.path.join('manipulated_sequences', method, compress, 'videos')
            for x in fake_names:
                dataset_info.append((os.path.join(fake_video_dir,x),FAKE_LABEL))
    return dataset_info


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

def merge_video(paths1, paths2, split):
    if split=='train':
        total_len = min(len(paths1), len(paths1))
        total_num = 48
        inset_number = random.randint(4, total_num//2)

        if total_len>total_num:
            video_begin = random.randint(0,(total_len-total_num))
        else:
            video_begin = 0
        paths1 = paths1[video_begin:video_begin+total_num]
        paths2 = paths2[video_begin:video_begin+total_num]
        start_id = random.randint(0,(total_num-inset_number))


        list_start = paths1[:start_id]
        list_mid   = paths2[start_id:start_id+inset_number]
        list_end   = paths1[len(list_start)+len(list_mid):]
        merge_list = list_start + list_mid + list_end
    else:
        total_num = 128

        inset_number = random.randint(4, total_num//2)


        paths1 = paths1[:128]
        paths2 = paths2[:128]
        if total_num>inset_number:
            start_id = random.randint(0,(total_num-inset_number))
        else:
            start_id = 0


        list_start = paths1[:start_id]
        list_mid   = paths2[start_id:start_id+inset_number]
        list_end   = paths1[len(list_start)+len(list_mid):]
        merge_list = list_start + list_mid + list_end
    return merge_list


def laod_loacl_ff(dataset_name, base_root, split, only_real=False):
    if "FaceForensics" in dataset_name:
        compress = dataset_name.split("_")[1]
        if split == 'train':
            root_path = os.path.join(base_root, dataset_root[dataset_name + "_train"])
        else:
            root_path = os.path.join(base_root, dataset_root[dataset_name.split("_")[0]])

    path_list = get_FF_list(root_path, split, compress=compress, only_real=only_real)
    fake_dir_list = []
    for item in path_list:
        if 'Deepfakes' in item[0]:
            fake_dir_list.append(item[0].split('/')[-1])

    manipulated_methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    all_list = []

    for num in range(len(fake_dir_list)):
        fake_pair = fake_dir_list[num]
        real_id = fake_pair[:3]
        i_list = []  # 每组独立初始化

        # 添加真实视频路径和标签 (0)
        if split == 'train':
            real_root = f'../data/datasets_processed/FF++/face_v1/original_sequences/youtube/c23/videos/{real_id}/frame'
        else:
            real_root = f'../data/datasets_processed_8frames/FF_frames/face_v1/original_sequences/youtube/c23/videos/{real_id}/frame'
        i_list.append((real_root, torch.tensor(0)))

        # 添加4种伪造视频路径和标签 (1)
        for manipulated_method in manipulated_methods:
            if split == 'train':
                fake_root = f'../data/datasets_processed/FF++/face_v1/manipulated_sequences/{manipulated_method}/c23/videos/{fake_pair}/frame'
            else:
                if manipulated_method in ['Deepfakes', 'FaceSwap', 'Face2Face', 'NeuralTextures']:
                    fake_root = f'../data/datasets_processed_8frames/FF_frames/face_v1/manipulated_sequences/{manipulated_method}/c23/videos/{fake_pair}/frame'
                else:
                    continue  # 跳过不支持的方法
            i_list.append((fake_root, torch.tensor(1)))

        # 确保每组有1 real + 4 fakes
        if len(i_list) == 5:
            all_list.append(i_list)

    print(f"总组数: {len(all_list)}")

    return all_list, base_root
