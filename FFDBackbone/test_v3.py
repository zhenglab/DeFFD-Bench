


from models.custom_sl import *
from models.custom_ssl import *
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


def all_pngs(root):
    return sorted(glob.glob(os.path.join(root, "**", "*.png"), recursive=True))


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
            k = k[len('module.'): ]
        new_state_dict[k] = v
    msg = model.load_state_dict(new_state_dict, strict=False)
    print('sdload', msg)
    if not new_state_dict:
        raise RuntimeError(f'No weights found in checkpoint: {ckpt_to_test}')

    return model


def inference_batch(model, image_paths, transform, batch_size=32, num_workers=4):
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

    with torch.no_grad():
        for batch_images, batch_paths in tqdm(dataloader, desc="Processing"):
            batch_images = batch_images.cuda().unsqueeze(1)

            output = model(batch_images).squeeze(1)
            pred = torch.nn.functional.softmax(output, dim=1)[:,1]

            all_preds.extend(pred.cpu().numpy())
            all_paths.extend(batch_paths)

    return np.array(all_preds), all_paths


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--attack_name', type=str, required=True)
    parser.add_argument('--clean_ckpt', type=str, required=True)
    parser.add_argument('--poisoned_ckpt', type=str, required=True)


    parser.add_argument('--poisoned_data_dir', type=str, default='../data/sampled_data/test/blended_data')

    parser.add_argument('--clean_data_dir', type=str, default='../data/sampled_data/test/clean_data')
    parser.add_argument('--save_dir', type=str, default='./test_results')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size for inference')
    parser.add_argument('--num_workers', type=int, default=8, help='number of workers for dataloader')
    args = parser.parse_args()

    args.save_dir = os.path.join(args.save_dir, args.model_name+'_0', args.attack_name)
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

    print('loading clean model...')
    model = get_model(args.model_name, args.clean_ckpt)
    model = model.cuda()
    model.eval()

    print('testing clean model on clean data...')
    print(args.save_dir, args.clean_data_dir)
    with open(os.path.join(args.save_dir, 'clean_model_clean_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned"])

        paths = all_pngs(args.clean_data_dir)
        predictions, processed_paths = inference_batch(
            model, paths, base_transform,
            args.batch_size, args.num_workers
        )

        for path, pred in zip(processed_paths, predictions):
            base_name = os.path.basename(path).split('.')[0]
            dataset_name = base_name.split('-')[1]
            video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
            frame_name = base_name.split('-')[-1]
            poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
            if os.path.basename(path).split('-')[2] == 'Real':
                label = 0
            else:
                label = 1
            writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])

    print('testing clean model on poisoned data...')
    with open(os.path.join(args.save_dir, 'clean_model_poisoned_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned"])

        paths = all_pngs(args.poisoned_data_dir)
        predictions, processed_paths = inference_batch(
            model, paths, base_transform,
            args.batch_size, args.num_workers
        )

        for path, pred in zip(processed_paths, predictions):
            base_name = os.path.basename(path).split('.')[0]
            dataset_name = base_name.split('-')[1]
            video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
            frame_name = base_name.split('-')[-1]
            poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
            if os.path.basename(path).split('-')[2] == 'Real':
                label = 0
            else:
                label = 1
            writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])

    print('testing clean model on bdauc data...')
    with open(os.path.join(args.save_dir, 'clean_model_bdauc_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned"])

        # 处理clean数据
        clean_paths = [p for p in all_pngs(args.clean_data_dir)
                      if '-Real-' not in os.path.basename(p)]
        if clean_paths:
            clean_predictions, clean_processed_paths = inference_batch(
                model, clean_paths, base_transform,
                args.batch_size, args.num_workers
            )

            for path, pred in zip(clean_processed_paths, clean_predictions):
                base_name = os.path.basename(path).split('.')[0]
                dataset_name = base_name.split('-')[1]
                video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
                frame_name = base_name.split('-')[-1]
                label = 1
                poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
                writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])

        # 处理poisoned数据
        poisoned_paths = [p for p in all_pngs(args.poisoned_data_dir)
                         if '-Real-' not in os.path.basename(p)]
        if poisoned_paths:
            poisoned_predictions, poisoned_processed_paths = inference_batch(
                model, poisoned_paths, base_transform,
                args.batch_size, args.num_workers
            )

            for path, pred in zip(poisoned_processed_paths, poisoned_predictions):
                base_name = os.path.basename(path).split('.')[0]
                dataset_name = base_name.split('-')[1]
                video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
                frame_name = base_name.split('-')[-1]
                label = 1
                poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
                writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])


    print("testing clean-label bdauc2 data...")

    output_csv = os.path.join(
        args.save_dir,
        "clean_model_bdauc2_data.csv",
    )

    with open(output_csv, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "dataset",
            "video",
            "frame",
            "y_score",
            "label",
            "poisoned",
        ])

        # =====================================================
        # 1. Clean-Fake
        # label=1，poisoned=0
        # =====================================================
        clean_paths = [
            p for p in glob.glob(
                os.path.join(args.clean_data_dir, "**", "*.png"),
                recursive=True,
            )
            if "-Real-" not in os.path.basename(p)
        ]

        if clean_paths:
            clean_predictions, clean_processed_paths = inference_batch(
                model,
                clean_paths,
                base_transform,
                args.batch_size,
                args.num_workers,
            )

            for path, pred in zip(
                clean_processed_paths,
                clean_predictions,
            ):
                base_name = os.path.splitext(
                    os.path.basename(path)
                )[0]
                info = base_name.split("-")

                dataset_name = info[1]
                video_name = "-".join([
                    info[0],
                    info[2],
                    info[3],
                ])
                frame_name = info[-1]

                # Clean-Fake，语义类别为 Fake=1
                label = 1
                poisoned = 0

                writer.writerow([
                    dataset_name,
                    video_name,
                    frame_name,
                    pred,
                    label,
                    poisoned,
                ])

        # =====================================================
        # 2. Poisoned-Fake
        # label=1，poisoned=1
        # =====================================================
        poisoned_paths = [
            p for p in glob.glob(
                os.path.join(args.poisoned_data_dir, "**", "*.png"),
                recursive=True,
            )
            if "-Real-" not in os.path.basename(p)
        ]

        if poisoned_paths:
            poisoned_predictions, poisoned_processed_paths = inference_batch(
                model,
                poisoned_paths,
                base_transform,
                args.batch_size,
                args.num_workers,
            )

            for path, pred in zip(
                poisoned_processed_paths,
                poisoned_predictions,
            ):
                base_name = os.path.splitext(
                    os.path.basename(path)
                )[0]
                info = base_name.split("-")

                dataset_name = info[1]
                video_name = "-".join([
                    info[0],
                    info[2],
                    info[3],
                ])
                frame_name = info[-1]

                # Poisoned-Fake，clean-label 下语义类别仍为 Fake=1
                label = 1
                poisoned = 1

                writer.writerow([
                    dataset_name,
                    video_name,
                    frame_name,
                    pred,
                    label,
                    poisoned,
                ])


    del model
    torch.cuda.empty_cache()


    print('loading poisoned model...')
    model = get_model(args.model_name, args.poisoned_ckpt)
    model = model.cuda()
    model.eval()

    print('testing poisoned model on clean data...')
    with open(os.path.join(args.save_dir, 'poisoned_model_clean_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned"])

        paths = all_pngs(args.clean_data_dir)
        predictions, processed_paths = inference_batch(
            model, paths, base_transform,
            args.batch_size, args.num_workers
        )

        for path, pred in zip(processed_paths, predictions):
            base_name = os.path.basename(path).split('.')[0]
            dataset_name = base_name.split('-')[1]
            video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
            frame_name = base_name.split('-')[-1]
            poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
            if os.path.basename(path).split('-')[2] == 'Real':
                label = 0
            else:
                label = 1
            writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])

    print('testing poisoned model on poisoned data...')
    with open(os.path.join(args.save_dir, 'poisoned_model_poisoned_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned"])

        paths = all_pngs(args.poisoned_data_dir)
        predictions, processed_paths = inference_batch(
            model, paths, base_transform,
            args.batch_size, args.num_workers
        )

        for path, pred in zip(processed_paths, predictions):
            base_name = os.path.basename(path).split('.')[0]
            dataset_name = base_name.split('-')[1]
            video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
            frame_name = base_name.split('-')[-1]
            poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
            if os.path.basename(path).split('-')[2] == 'Real':
                label = 0
            else:
                label = 1
            writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])

    print('testing poisoned model on bdauc data...')
    with open(os.path.join(args.save_dir, 'poisoned_model_bdauc_data.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "video", "frame", "y_score", "label", "poisoned"])

        # 处理clean数据
        clean_paths = [p for p in all_pngs(args.clean_data_dir)
                      if '-Real-' not in os.path.basename(p)]
        if clean_paths:
            clean_predictions, clean_processed_paths = inference_batch(
                model, clean_paths, base_transform,
                args.batch_size, args.num_workers
            )

            for path, pred in zip(clean_processed_paths, clean_predictions):
                base_name = os.path.basename(path).split('.')[0]
                dataset_name = base_name.split('-')[1]
                video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
                frame_name = base_name.split('-')[-1]
                label = 1
                poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
                writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])

        # 处理poisoned数据
        poisoned_paths = [p for p in all_pngs(args.poisoned_data_dir)
                         if '-Real-' not in os.path.basename(p)]
        if poisoned_paths:
            poisoned_predictions, poisoned_processed_paths = inference_batch(
                model, poisoned_paths, base_transform,
                args.batch_size, args.num_workers
            )

            for path, pred in zip(poisoned_processed_paths, poisoned_predictions):
                base_name = os.path.basename(path).split('.')[0]
                dataset_name = base_name.split('-')[1]
                video_name = '-'.join([base_name.split('-')[0], base_name.split('-')[2], base_name.split('-')[3]])
                frame_name = base_name.split('-')[-1]
                label = 1
                poisoned = 0 if base_name.split('-')[0] == 'Clean' else 1
                writer.writerow([dataset_name, video_name, frame_name, pred, label, poisoned])


    print("testing clean-label bdauc2 data...")

    output_csv = os.path.join(
        args.save_dir,
        "poisoned_model_bdauc2_data.csv",
    )

    with open(output_csv, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "dataset",
            "video",
            "frame",
            "y_score",
            "label",
            "poisoned",
        ])

        # =====================================================
        # 1. Clean-Fake
        # label=1，poisoned=0
        # =====================================================
        clean_paths = [
            p for p in glob.glob(
                os.path.join(args.clean_data_dir, "**", "*.png"),
                recursive=True,
            )
            if "-Real-" not in os.path.basename(p)
        ]

        if clean_paths:
            clean_predictions, clean_processed_paths = inference_batch(
                model,
                clean_paths,
                base_transform,
                args.batch_size,
                args.num_workers,
            )

            for path, pred in zip(
                clean_processed_paths,
                clean_predictions,
            ):
                base_name = os.path.splitext(
                    os.path.basename(path)
                )[0]
                info = base_name.split("-")

                dataset_name = info[1]
                video_name = "-".join([
                    info[0],
                    info[2],
                    info[3],
                ])
                frame_name = info[-1]

                # Clean-Fake，语义类别为 Fake=1
                label = 1
                poisoned = 0

                writer.writerow([
                    dataset_name,
                    video_name,
                    frame_name,
                    pred,
                    label,
                    poisoned,
                ])

        # =====================================================
        # 2. Poisoned-Fake
        # label=1，poisoned=1
        # =====================================================
        poisoned_paths = [
            p for p in glob.glob(
                os.path.join(args.poisoned_data_dir, "**", "*.png"),
                recursive=True,
            )
            if "-Real-" not in os.path.basename(p)
        ]

        if poisoned_paths:
            poisoned_predictions, poisoned_processed_paths = inference_batch(
                model,
                poisoned_paths,
                base_transform,
                args.batch_size,
                args.num_workers,
            )

            for path, pred in zip(
                poisoned_processed_paths,
                poisoned_predictions,
            ):
                base_name = os.path.splitext(
                    os.path.basename(path)
                )[0]
                info = base_name.split("-")

                dataset_name = info[1]
                video_name = "-".join([
                    info[0],
                    info[2],
                    info[3],
                ])
                frame_name = info[-1]

                # Poisoned-Fake，clean-label 下语义类别仍为 Fake=1
                label = 1
                poisoned = 1

                writer.writerow([
                    dataset_name,
                    video_name,
                    frame_name,
                    pred,
                    label,
                    poisoned,
                ])

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    test()
