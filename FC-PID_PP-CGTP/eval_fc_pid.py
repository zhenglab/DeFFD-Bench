


from models.custom_v1 import *
import torch
from PIL import Image
import albumentations as alb
from albumentations.pytorch.transforms import ToTensorV2
import numpy as np
import csv
import glob
from tqdm import tqdm
import os

import argparse
from torch.utils.data import Dataset, DataLoader
import multiprocessing as mp
import sys
import yaml
import torch.distributed as dist

from common.utils import map_util
# 设置多进程启动方式为spawn
if sys.platform.startswith('linux'):
    mp.set_start_method('spawn', force=True)


model_config = {
    'ResNet': {
        'network': 'resnet50',
        'pretrained_path': 'pretrained_weight/resnet50_a1_0-14fe96d1.pth',
    },
    'Xception': {
        'network': 'xception',
        'pretrained_path': 'pretrained_weight/xception-43020ad28.pth',
    },
    'EfficientNet': {
        'network': 'efficientnet_b0',
        'pretrained_path': 'pretrained_weight/efficientnet_b0_ra-3dd342df.pth',
    },
    'ViT': {
        'network': 'vit_base_patch16_224',
        'pretrained_path': 'pretrained_weight/B_16-i1k-300ep-lr_0.001-aug_strong2-wd_0.1-do_0.1-sd_0.1--imagenet2012-steps_20k-lr_0.01-res_224.npz',
    },
    'BEiT_v2': {
        'network': 'beit',
        'pretrained_path': 'pretrained_weight/BEiT-1k-Face-55w.tar',
    },
}


class ImageDataset(Dataset):
    """自定义数据集类"""
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            img = Image.open(path)
            img = np.asarray(img)
            tmp_imgs = {"image": img}
            transformed = self.transform(**tmp_imgs)
            return transformed['image'], path
        except Exception as e:
            print(f"Error processing image {path}: {str(e)}")
            raise e


def get_model(model_name, ckpt_to_test):
    model = eval(model_name)(network=model_config[model_name]['network'], pretrained_path=model_config[model_name]['pretrained_path'])
    checkpoint = torch.load(ckpt_to_test, map_location='cpu')
    if 'state_dict' in checkpoint:
        sd = checkpoint['state_dict']
    else:
        sd = checkpoint
    new_state_dict = {}
    for k, v in sd.items():
        if k.startswith('module.'):
            k = k.replace('module.', '')
            new_state_dict[k] = v
    msg = model.load_state_dict(new_state_dict,strict=False)
    print('sdload', msg)

    return model

def cosine_similarity(A, B):
    # 计算点积
    dot_product = np.dot(A, B)
    # 计算模
    norm_A = np.linalg.norm(A)
    norm_B = np.linalg.norm(B)
    # 计算余弦相似度
    similarity = dot_product / (norm_A * norm_B)
    return similarity


def inference_batch(model, image_paths, transform, batch_size=32, num_workers=4,local_rank=0):
    """使用DataLoader进行批量推理

    Args:
        model: 模型
        image_paths: 图像路径列表
        transform: 图像变换函数
        batch_size: batch大小
        num_workers: DataLoader的工作进程数

    Returns:
        numpy.ndarray: 预测结果
        list: 对应的图像路径
    """
    # 创建数据集和数据加载器
    dataset = ImageDataset(image_paths, transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=False,
        persistent_workers=True if num_workers > 0 else False
    )

    all_preds = []
    all_paths = []
    all_arc_cls_output = []
    all_ori_output = []
    all_ori_cos_sim = []
    all_arc_uncertainty = []
    with torch.no_grad():
        for batch_images, batch_paths in tqdm(dataloader, desc="Processing"):
            batch_images = batch_images.cuda(local_rank).unsqueeze(1)
            # ori_cos_sim, arcface_output,clstoken,ori_cls_output = model(batch_images) #分别拉近两路与ArcFace的余弦距离
            ori_cos_sim,shuffle_cos_sim, arcface_output,clstoken,shuff_clstoken,ori_cls_output,shuffle_cls_output,_ = model(batch_images)
            arc_cls_output = shuffle_cls_output.flatten(0,1)

            arc_cls_label = torch.softmax(arc_cls_output, dim=-1)[..., 1]
            ori_cls_output = ori_cls_output.flatten(0,1)
            ori_pred_labels = torch.softmax(ori_cls_output, dim=-1)[..., 1]

            all_preds.extend(ori_pred_labels.cpu().numpy())

            all_paths.extend(batch_paths)
            all_arc_cls_output.extend(arc_cls_label.cpu().numpy())
            all_ori_output.extend(ori_pred_labels.cpu().numpy())
            all_ori_cos_sim.extend(ori_cos_sim.cpu().numpy())  # 收集原始余弦相似度
            all_arc_uncertainty.extend(shuffle_cos_sim.cpu().numpy())  # 收集重建余弦相似度

    return np.array(all_preds), all_paths,np.array(all_ori_output),np.array(all_arc_cls_output),np.array(all_ori_cos_sim),np.array(all_arc_uncertainty)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--attack_name', type=str, default='refool')
    parser.add_argument('--clean_ckpt', type=str, required=False)
    parser.add_argument('--poisoned_ckpt', type=str, required=False)
    parser.add_argument('--poisoned_data_dir', type=str, default='../data/sampled_data/test/')
    parser.add_argument('--clean_data_dir', type=str, default='../data/sampled_data/test/clean_data')
    parser.add_argument('--save_dir', type=str, default='./test_nce')
    parser.add_argument('--checkpoint_name', type=str, default='./test')
    parser.add_argument('--checkpoint', type=str, default='./test')

    parser.add_argument('--batch_size', type=int, default=32, help='batch size for inference')
    parser.add_argument('--num_workers', type=int, default=16, help='number of workers for dataloader')
    parser.add_argument('--distributed', type=int, default=1)
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument(
        '--face_model',
        type=str,
        default='arcface',
    )
    parser.add_argument(
        '--facebeit_ckpt',
        type=str,
        default='pretrained_weight/BEiT-1k-Face-55w.tar',
    )
    parser.add_argument(
        '--dlib_recognition_ckpt',
        type=str,
        default='pretrained_weight/dlib_face_recognition_resnet_model_v1.dat',
    )
    parser.add_argument(
        '--dlib_landmark_ckpt',
        type=str,
        default='pretrained_weight/shape_predictor_5_face_landmarks.dat',
    )
    args = parser.parse_args()


    args.checkpoint = args.checkpoint_name
    model_dir = args.checkpoint.split("/")[1]
    args.save_dir = os.path.join(args.save_dir, args.attack_name)
    os.makedirs(args.save_dir, exist_ok=True)
    # 将参数保存为yaml文件
    args_dict = vars(args)
    yaml_path = os.path.join(args.save_dir, 'test_args.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(args_dict, f)

    return args


def test():
    args = parse_args()
    additional_targets = {}
    base_transform = alb.Compose([
        alb.Resize(224, 224),
        alb.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], additional_targets=additional_targets)
    args.local_rank = int(os.environ.get('LOCAL_RANK', 0))
    dist.init_process_group(backend='nccl', init_method="env://")
    torch.cuda.set_device(args.local_rank)
    args.world_size = dist.get_world_size()


    model = eval(args.model_name)(
        poisoned_ckpt=args.poisoned_ckpt,
        face_model=args.face_model,
        facebeit_ckpt=args.facebeit_ckpt,
        dlib_recognition_ckpt=args.dlib_recognition_ckpt,
        dlib_landmark_ckpt=args.dlib_landmark_ckpt,

    )
    model.cuda(args.local_rank)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank])


    print('loading poisoned model...', args.checkpoint)
    checkpoint1 = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    msg = model.load_state_dict(checkpoint1['state_dict'], strict=True)
    print("model_restruct",msg)
    model.eval()


    with open(os.path.join(args.save_dir, 'poisoned_model_clean_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned", "ori_output", "arc_output","ori_cos_sim","arc_uncertainty"])

        paths = glob.glob(args.clean_data_dir + '/*.png', recursive=True)


        predictions, processed_paths,all_ori_output,all_arc_cls_output,all_ori_cos_sim,all_arc_uncertainty = inference_batch(
            model,paths, base_transform,
            args.batch_size, args.num_workers,args.local_rank
        )

        for path, pred, ori, arc_cls_output,ori_cos_sim,arc_uncertainty in zip(processed_paths, predictions,all_ori_output,all_arc_cls_output,all_ori_cos_sim,all_arc_uncertainty):
            base_name = os.path.basename(path).split('.')[0]
            dataset_name = base_name.split('-')[1]
            video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
            frame_name = base_name.split('-')[-1]
            poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
            if os.path.basename(path).split('-')[2] == 'Real':
                label = 0
            else:
                label = 1
            writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned, ori, arc_cls_output,ori_cos_sim,arc_uncertainty ])

    print('testing poisoned model on poisoned data...')
    with open(os.path.join(args.save_dir, 'poisoned_model_poisoned_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned", "ori_output", "arc_output","ori_cos_sim","arc_uncertainty"])

        paths = [p for p in glob.glob(args.poisoned_data_dir + args.attack_name + '_data/*.png', recursive=True)]


        print("paths",args.poisoned_data_dir + args.attack_name)
        predictions, processed_paths,all_ori_output,all_arc_cls_output,all_ori_cos_sim,all_arc_uncertainty = inference_batch(
            model,paths, base_transform,
            args.batch_size, args.num_workers,args.local_rank
        )

        for path, pred, ori, arc_cls_output,ori_cos_sim,arc_uncertainty in zip(processed_paths, predictions,all_ori_output,all_arc_cls_output,all_ori_cos_sim,all_arc_uncertainty):
            base_name = os.path.basename(path).split('.')[0]
            dataset_name = base_name.split('-')[1]
            video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
            frame_name = base_name.split('-')[-1]
            poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
            if os.path.basename(path).split('-')[2] == 'Real':
                label = 0
            else:
                label = 1
            writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned, ori, arc_cls_output,ori_cos_sim,arc_uncertainty ])


    del model
    torch.cuda.empty_cache()

def exp_evidence(y):

    return F.softplus(y)


def uncertainty(output):
    evidence = exp_evidence(output)
    alpha = evidence + 1
    uncertainty = 2 / torch.sum(alpha, dim=1, keepdim=True)
    return uncertainty

if __name__ == "__main__":
    test()


#     with open(path, "w", newline="", encoding="utf-8") as handle:


#     with open(os.path.join(args.save_dir, "test_args.yaml"), "w", encoding="utf-8") as handle:
