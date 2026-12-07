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

import numpy as np

def train_one_epoch_mae_nodetach(dataloader, model, criterion,criterion_mse,criterion_CosineSimilarity, optimizer, epoch, global_step, args, logger,lr_scheduler):
    epoch_size = len(dataloader)
    acces = AverageMeter('Acc', ':.4f')
    real_acces = AverageMeter('RealAcc', ':.4f')
    fake_acces = AverageMeter('FakeACC', ':.4f')
    losses = AverageMeter('Loss', ':.4f')
    losses_cls_teacher = AverageMeter('Loss_CLS_T', ':.4f')
    losses_cls_mae = AverageMeter('Loss_CLS_mae', ':.4f')
    losses_cls_poison = AverageMeter('Loss_CLS_P', ':.4f')
    losses_mse_poison = AverageMeter('Loss_mse_poison', ':.4f')
    losses_mse_teacher = AverageMeter('Loss_mse_teacher', ':.4f')
    losses_mse_mae = AverageMeter('Loss_mse_mae', ':.4f')
    losses_cos_sim = AverageMeter('Loss_cos_sim', ':.4f')

    data_time = AverageMeter('Data', ':.4f')
    batch_time = AverageMeter('Time', ':.4f')
    progress = ProgressMeter(epoch_size, [acces, real_acces, fake_acces, losses, losses_cls_teacher,losses_cls_mae, losses_cls_poison, losses_mse_poison, losses_mse_teacher,losses_mse_mae, losses_cos_sim, data_time, batch_time])

    celoss =torch.nn.CrossEntropyLoss()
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

        outputs = model(images)

        rec_pred = outputs['rec_pred']
        rec_pred_pos = outputs['rec_pred_pos']
        rec_pred_mae = outputs['rec_pred_mae']
        rec_img = outputs['rec_img']
        rec_img_mae = outputs['rec_img_mae']


        pos_label = 1 - labels

        loss_cls_poison = criterion(rec_pred_pos.flatten(0,1), pos_label)

        mse_loss_teacher = criterion_mse(rec_img, images.squeeze()).mean()
        loss_cls_teacher = criterion(rec_pred.flatten(0,1), labels)
        mse_loss_mae = criterion_mse(rec_img_mae, rec_img).mean()
        loss_cls_mae = criterion(rec_pred_mae.flatten(0,1), labels)

        # backward
        optimizer.zero_grad()

        loss = mse_loss_teacher + loss_cls_teacher + mse_loss_mae + loss_cls_mae + loss_cls_poison
        loss.backward()
        # check grad
        for name, param in model.named_parameters():
            if param.grad is None and param.requires_grad==True:
                print('nograd:', name)
        optimizer.step()
        # compute accuracy metrics
        acc, real_acc, fake_acc, real_cnt, fake_cnt = compute_metrics(rec_pred, labels)
        num_updates += 1
        lr_scheduler.step_update(num_updates=num_updates, metric=acces.avg)
        # update statistical meters
        acces.update(acc, images.size(0))
        real_acces.update(real_acc, real_cnt)
        fake_acces.update(fake_acc, fake_cnt)
        losses.update(loss.item(), images.size(0))
        losses_cls_teacher.update(loss_cls_teacher.item(), images.size(0))
        losses_cls_mae.update(loss_cls_mae.item(), images.size(0))
        losses_cls_poison.update(loss_cls_poison.item(), images.size(0))

        losses_mse_teacher.update(mse_loss_teacher.item(), images.size(0))
        losses_mse_mae.update(mse_loss_mae.item(), images.size(0))


        if (idx + 1) % args.train.print_info_step_freq == 0:
                    lrl = [param_group['lr'] for param_group in optimizer.param_groups]
                    cur_lr = sum(lrl) / len(lrl)

                    batch_fmt = f"[{idx + 1:>{len(str(epoch_size))}}/{epoch_size}]"
                    meter_strs = [str(meter) for meter in progress.meters]
                    progress_msg = "\t".join([batch_fmt] + meter_strs)

                    logger.info(f'TRAIN Epoch-{epoch}, Step-{global_step}: {progress_msg}  lr: {cur_lr:.7f}')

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

            outputs = model(images)
            rec_pred = outputs['rec_pred_mae']

            rec_pred = rec_pred.flatten(0,1)
            labels = labels.unsqueeze(1).repeat(1,images.size(1)).flatten(0,1)

            loss = criterion(rec_pred, labels)


            loss_t += loss * labels.size(0)
            y_outputs.extend(rec_pred)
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


        if (epoch > 1 and (epoch - 1) % 10 == 0) or epoch == args.train.max_epoches:
            checkpoint_save_name = "Final-Epoch-{}-Step-{}-ACC-{:.4f}-RealACC-{:.4f}-FakeACC-{:.4f}-Loss-{:.5f}-LR-{:.6g}.tar".format(epoch, global_step, acc, real_acc, fake_acc, loss, lr)

            checkpoint_save_dir = os.path.join(os.path.join(args.exam_dir, 'ckpt'), checkpoint_save_name)
            torch.save(checkpoint, checkpoint_save_dir)
    if lr_scheduler is not None:
        lr_scheduler.step(epoch-1)
