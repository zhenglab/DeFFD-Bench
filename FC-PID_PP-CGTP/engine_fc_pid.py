import os
import sys
import time
import torch
from utils import *
from common.utils import *
import glob as glob_lib
from models import *
from datasets import *
from tqdm import tqdm
from collections import OrderedDict
from common.utils import map_util
sys.path.append(os.path.join(os.path.abspath(os.path.dirname(__file__)), '..', '..', '..'))
torch.autograd.set_detect_anomaly(True)
from itertools import combinations
from pathlib import Path
import numpy as np
def get_video_key(frame_path):
    # .../videos/605_591/frame/405.png
    # → .../videos/605_591
    return str(Path(frame_path).parents[1])
def train_one_epoch(dataloader, model, criterion,criterion_NCE,criterion_CosineSimilarity, optimizer, epoch, global_step, args, logger,lr_scheduler,total_epoch):
    epoch_size = len(dataloader)
    acces = AverageMeter('Acc', ':.4f')
    real_acces = AverageMeter('RealAcc', ':.4f')
    fake_acces = AverageMeter('FakeACC', ':.4f')
    losses = AverageMeter('Loss', ':.4f')
    losses_cos = AverageMeter('Loss_ori_cos', ':.4f')
    losses_arc_un = AverageMeter('Loss_arc_un', ':.4f')
    losses_cls = AverageMeter('Loss_classify', ':.4f')
    data_time = AverageMeter('Data', ':.4f')
    batch_time = AverageMeter('Time', ':.4f')
    progress = ProgressMeter(epoch_size, [acces, real_acces, fake_acces, losses, losses_cos, losses_cls, losses_arc_un, data_time, batch_time])

    end = time.time()
    num_updates = (epoch-1) * len(dataloader)
    for idx, datas in enumerate(dataloader):
        data_time.update(time.time() - end)


        images = datas['images']
        labels = datas['labels']
        video_path = datas['video_path']
        sampled_frame_idxs = datas['sampled_frame_idxs']
        images = images.cuda(args.local_rank)
        labels = labels.cuda(args.local_rank)
        labels = labels.unsqueeze(1).repeat(1,images.size(1)).flatten(0,1)

        # ori_cos_sim, rec_cos_sim, arcface_output, mae_output,rec_cls_output,ori_cls_output = model(images)
        ori_cos_sim,shuffle_cos_sim, arcface_output,clstoken,shuff_clstoken,ori_cls_output,shuffle_cls_output, shuffle_indices = model(images)
        video_keys = [
            get_video_key(path)
            for path in video_path
        ]
        shuffle_indices_list = (
            shuffle_indices
            .detach()
            .cpu()
            .tolist()
        )

        shuffled_video_keys = [
            video_keys[index]
            for index in shuffle_indices_list
        ]

        same_video = torch.tensor(
            [
                original == shuffled
                for original, shuffled
                in zip(video_keys, shuffled_video_keys)
            ],
            dtype=torch.bool,
            device=arcface_output.device,
        )

        shuffle_target = torch.where(
            same_video,
            torch.ones_like(shuffle_cos_sim),   # 同视频：target=1
            -torch.ones_like(shuffle_cos_sim),  # 不同视频：target=-1
        )

        ori_cls_output = ori_cls_output.flatten(0,1)
        shuffle_cls_output = shuffle_cls_output.flatten(0,1)

        loss_sub_cls = criterion(shuffle_cls_output, labels)


        # 原始特征一一对应，全部都是正样本对
        ori_target = torch.ones(
            arcface_output.size(0),
            device=arcface_output.device,
        )

        loss_cos = criterion_CosineSimilarity(
            arcface_output,
            clstoken,
            target=ori_target,
        )

        # Shuffle 后根据视频是否相同动态设置 target
        loss_cos_1 = 0.1*criterion_CosineSimilarity(
            arcface_output,
            shuff_clstoken,
            target=shuffle_target,
        )

        loss = loss_cos + loss_cos_1


        optimizer.zero_grad()
        loss = loss_sub_cls*0 + loss_cos + loss_cos_1
        loss.backward()
        # check grad
        for name, param in model.named_parameters():
            if param.grad is None and param.requires_grad==True:
                print('nograd:', name)
        optimizer.step()
        # compute accuracy metrics
        acc, real_acc, fake_acc, real_cnt, fake_cnt = compute_metrics(ori_cls_output, labels)
        num_updates += 1
        lr_scheduler.step_update(num_updates=num_updates, metric=acces.avg)
        # update statistical meters
        acces.update(acc, images.size(0))
        real_acces.update(real_acc, real_cnt)
        fake_acces.update(fake_acc, fake_cnt)
        losses.update(loss.item(), images.size(0))
        losses_cos.update(loss_cos.item(), images.size(0))
        losses_cls.update(loss_sub_cls.item(), images.size(0))
        losses_arc_un.update(loss_cos_1.item(), images.size(0))

        # log training metrics at a certain frequency
        if (idx + 1) % args.train.print_info_step_freq == 0:
            lrl = [param_group['lr'] for param_group in optimizer.param_groups]
            cur_lr = sum(lrl) / len(lrl)

            batch_fmt = f"[{idx + 1:>{len(str(epoch_size))}}/{epoch_size}]"
            meter_strs = [str(meter) for meter in progress.meters]
            progress_msg = "\t".join([batch_fmt] + meter_strs)

            logger.info(f'TRAIN Epoch-{epoch}, Step-{global_step}: {progress_msg}  lr: {cur_lr:.7f}')


        if args.local_rank == 0:
            if idx==0 or idx== epoch_size-1 or idx%50==0:

                img_save_dir = os.path.join(os.path.join(args.exam_dir, 'train_img'),)
                outputs_beit2 = torch.nn.functional.softmax(ori_cls_output, dim=-1)
                save_img = images
                images = map_util.save_real_data_images(video_path,save_img,labels,args.transform_params.mean, args.transform_params.std, sampled_frame_idxs,img_save_dir, str(epoch)+"-"+str(idx), return_np=False)
        batch_time.update(time.time() - end)
        end = time.time()


def test_one_epoch(dataloader, model, criterion, optimizer, epoch, global_step, args, logger,lr_scheduler):
    model.eval()
    y_outputs, y_labels = [], []
    loss_t = 0.
    with torch.no_grad():
        for idx, datas in enumerate(tqdm(dataloader)):
            images = datas['images']
            labels = datas['labels']
            images = images.cuda(args.local_rank)
            labels = labels.cuda(args.local_rank)

            ori_cos_sim,shuffle_cos_sim, arcface_output,clstoken,shuff_clstoken,ori_cls_output,shuffle_cls_output,_ = model(images)
            # ori_cos_sim, arcface_output,clstoken,ori_cls_output = model(images)

            shuffle_cls_output = shuffle_cls_output.flatten(0,1)
            labels = labels.unsqueeze(1).repeat(1,images.size(1)).flatten(0,1)

            loss = criterion(shuffle_cls_output, labels)

            loss_t += loss * labels.size(0)
            y_outputs.extend(shuffle_cls_output)
            y_labels.extend(labels)
    # gather outputs from all distributed nodes
    gather_y_outputs = gather_tensor(y_outputs, args.world_size, to_numpy=False)
    gather_y_labels  = gather_tensor(y_labels, args.world_size, to_numpy=False)
    # compute accuracy metrics
    acc, real_acc, fake_acc, _, _ = compute_metrics(gather_y_outputs, gather_y_labels)
    weight_acc = 0.
    if real_acc and fake_acc:
        weight_acc = 2 / (1 / real_acc + 1 / fake_acc)
    # compute loss
    loss_t = reduce_tensor(loss_t, mean=False)
    loss = (loss_t / len(dataloader.dataset)).item()
    # log test metrics and save the model into the checkpoint file
    lr = optimizer.param_groups[0]['lr']
    logger.info('[TEST] EPOCH-{} Step-{} ACC: {:.4f} RealACC: {:.4f} FakeACC: {:.4f} Loss: {:.5f} lr: {:.7f}'.format(epoch, global_step, acc, real_acc, fake_acc, loss, lr))
    if args.local_rank == 0:
        last_epoch_max_acc = args.train.last_epoch_max_acc
        current_epoch_acc = float(format(acc, '.4f'))
        test_metrics = {
            'test_acc': acc,
            'test_weight_acc': weight_acc,
            'test_real_acc': real_acc,
            'test_fake_acc': fake_acc,
            'test_loss': loss,
            'lr': lr,
            "epoch": epoch
        }
        checkpoint = OrderedDict()
        checkpoint['state_dict'] = model.state_dict()
        checkpoint['optimizer'] = optimizer.state_dict()
        checkpoint['epoch'] = epoch
        checkpoint['global_step'] = global_step
        checkpoint['metrics'] = test_metrics
        checkpoint['args'] = args

        if epoch == args.train.max_epoches:
            checkpoint_save_name = "Final-Epoch-{}-Step-{}-ACC-{:.4f}-RealACC-{:.4f}-FakeACC-{:.4f}-Loss-{:.5f}-LR-{:.6g}.tar".format(epoch, global_step, acc, real_acc, fake_acc, loss, lr)

            checkpoint_save_dir = os.path.join(os.path.join(args.exam_dir, 'ckpt'), checkpoint_save_name)
            torch.save(checkpoint, checkpoint_save_dir)
    if lr_scheduler is not None:
        lr_scheduler.step(epoch-1)
