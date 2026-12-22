import torch
import timm
import torch.nn as nn
import torchvision
import torch.nn.functional as F
import copy
from einops import rearrange
from torch.nn import TransformerEncoderLayer
from models.lib.mae import models_mae

# BEiT配置
BEiT_Config = {
    'drop_path_rate': 0.1,
    'use_mean_pooling': False,
    'init_values': 0.1,
    'qkv_bias': True,
    'use_abs_pos_emb': False,
    'use_rel_pos_bias': True,
    'use_shared_rel_pos_bias': False
}

import time
from typing import List, Optional, Tuple, Union
import os
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

'''BEiT_v2'''
from models.lib.BEiT_v2 import modeling_finetune


class BEiT_v2(nn.Module):
    def __init__(self,
        pretrained=False,
        **kwargs):
        super(BEiT_v2,self).__init__()
        feature_dim = 768
        self.backbone_model = modeling_finetune.beit_base_patch16_224(**BEiT_Config)
        self.backbone_model.head = nn.Identity()
        if pretrained:
            checkpoint = torch.load('pretrained_weight/BEiT-1k-Face-55w.tar', map_location='cpu')
            msg = self.backbone_model.load_state_dict(checkpoint['state_dict'], strict=False)
            print("BEiT_v2", msg)
        self.norm_for_cls = nn.LayerNorm(feature_dim*1)
        self.header = nn.Sequential(nn.Linear(feature_dim*1, 2))
    def forward(self, x):
        B, T, _, _,_ = x.size()
        x = x.flatten(0,1)
        clstoken = self.backbone_model(x)
        output = self.norm_for_cls(clstoken)
        output = self.header(output)
        output = output.view(B,T,-1)
        return output

class DlibFaceEncoder(nn.Module):
    """固定 Dlib 编码器：ImageNet 标准化 RGB → 128 维特征。"""

    def __init__(self, recognition_ckpt, landmark_ckpt):
        super().__init__()
        import dlib

        for path in (recognition_ckpt, landmark_ckpt):
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Dlib weights not found: {path}')

        self.dlib = dlib
        self.recognizer = dlib.face_recognition_model_v1(
            recognition_ckpt
        )
        self.predictor = dlib.shape_predictor(landmark_ckpt)

    @torch.no_grad()
    def forward(self, x):
        import numpy as np

        # 当前输入已经做过 ImageNet 标准化，先还原 RGB 像素。
        mean = x.new_tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)
        std = x.new_tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

        rgb = (x.detach() * std + mean).clamp(0, 1)
        rgb = (rgb * 255).round().to(
            device='cpu', dtype=torch.uint8
        )
        rgb = rgb.permute(0, 2, 3, 1).contiguous().numpy()

        chips = []
        for image in rgb:
            height, width = image.shape[:2]

            # 工程输入已经是人脸裁剪图，使用整个裁剪框估计关键点。
            rect = self.dlib.rectangle(
                0, 0, width - 1, height - 1
            )
            landmarks = self.predictor(image, rect)

            chip = self.dlib.get_face_chip(
                image, landmarks, size=150, padding=0.25
            )
            chips.append(chip)

        descriptors = self.recognizer.compute_face_descriptor(
            chips, num_jitters=0
        )
        features = np.asarray(descriptors, dtype=np.float32)

        if features.shape != (x.shape[0], 128):
            raise RuntimeError(
                f'Unexpected Dlib feature shape: {features.shape}'
            )
        if not np.isfinite(features).all():
            raise RuntimeError('Dlib features contain NaN or Inf')

        return torch.from_numpy(features).to(
            device=x.device, dtype=x.dtype
        )

#############################################################
#### 消融实验 换人脸检测模型  换成imagenet

from models.lib.arcface import iresnet
# Stage 1: freeze BEiT and train the face encoder plus the 512 -> 768 projection.
class ArcFaceDistanceNCE(nn.Module):
    def __init__(self,
        pretrained=True,
        face_model='arcface',
        facenet_ckpt='pretrained_weight/20180402-114759-vggface2.pt',
        imagenet_ckpt='pretrained_weight/resnet50_a1_0-14fe96d1.pth',
        arcface_ckpt='pretrained_weight/arcface.pt',
        facebeit_ckpt='pretrained_weight/BEiT-1k-Face-55w.tar',
        dlib_recognition_ckpt='pretrained_weight/dlib_face_recognition_resnet_model_v1.dat',
        dlib_landmark_ckpt= 'pretrained_weight/shape_predictor_5_face_landmarks.dat',
        **kwargs):
        super(ArcFaceDistanceNCE,self).__init__()
        self.face_model = face_model
        pos_ckpt = kwargs['poisoned_ckpt']
        feature_dim = 768
        checkpoint = torch.load(pos_ckpt, map_location='cpu',weights_only=False)
        self.backbone_model_beit = BEiT_v2()
        checkpoint['state_dict'] = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
        msg = self.backbone_model_beit.load_state_dict(checkpoint['state_dict'], strict=False)
        print(pos_ckpt, 'load', msg)
        for name, param in self.backbone_model_beit.named_parameters():
            param.requires_grad = False


        if face_model == 'arcface':
            self.arcface_model = iresnet.iresnet100(
                pretrained=False, fp16=False
            )

            if pretrained:
                self.arcface_model.load_state_dict(
                    torch.load(
                        arcface_ckpt,
                        map_location='cpu',
                        weights_only=False
                    )
                )
                print('ArcFace pretrained weights loaded')
            else:
                print('IResNet100 randomly initialized; no ArcFace weights loaded')


        # 不加载预训练权重
        elif face_model == 'facenet':
            from facenet_pytorch import InceptionResnetV1

            # 随机初始化，不加载 VGGFace2 或其他预训练权重
            self.arcface_model = InceptionResnetV1(
                pretrained=None,
                classify=False
            )

            print('FaceNet randomly initialized; no pretrained weights loaded')


        elif face_model == 'imagenet_resnet50':
            if not os.path.isfile(imagenet_ckpt):
                raise FileNotFoundError(
                    f'ImageNet ResNet-50 weights not found: {imagenet_ckpt}. '
                    'Download resnet50_a1_0-14fe96d1.pth; see docs/stage1_imagenet.md.'
                )
            self.arcface_model = timm.create_model('resnet50', pretrained=False)
            imagenet_state = torch.load(imagenet_ckpt, map_location='cpu', weights_only=True)
            # Check the complete ImageNet model before removing its unused classifier.
            msg = self.arcface_model.load_state_dict(imagenet_state, strict=True)
            self.arcface_model.fc = nn.Identity()
            print(f'ImageNet ResNet-50 (A1) loaded from {imagenet_ckpt}', msg)
        elif face_model == 'imagenet_resnet50_v1':
            if not os.path.isfile(imagenet_ckpt):
                raise FileNotFoundError(
                    f'ImageNet ResNet-50 V1 weights not found: {imagenet_ckpt}. '
                    'Download resnet50-0676ba61.pth; see docs/stage1_imagenet_v1.md.'
                )
            self.arcface_model = torchvision.models.resnet50(weights=None)
            imagenet_state = torch.load(imagenet_ckpt, map_location='cpu', weights_only=True)
            msg = self.arcface_model.load_state_dict(imagenet_state, strict=True)
            self.arcface_model.fc = nn.Identity()
            print(f'ImageNet ResNet-50 (V1) loaded from {imagenet_ckpt}', msg)
        elif face_model == 'facebeit':
            # 独立的人脸预训练 BEiT 辅助分支
            self.arcface_model = modeling_finetune.beit_base_patch16_224(**BEiT_Config)
            self.arcface_model.head = nn.Identity()

            checkpoint = torch.load(facebeit_ckpt, map_location='cpu', weights_only=False)
            state = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
            state = {
                k.removeprefix('module.'): v
                for k, v in state.items()
            }

            # 兼容工程中 BEiT_v2 包装后的权重
            if any(k.startswith('backbone_model.') for k in state):
                state = {
                    k.removeprefix('backbone_model.'): v
                    for k, v in state.items()
                    if k.startswith('backbone_model.')
                }

            model_state = self.arcface_model.state_dict()

            state = {
                k: v for k, v in state.items()
                if k in model_state
            }

            msg = self.arcface_model.load_state_dict(state, strict=True)
            print('FaceBEiT loaded:', facebeit_ckpt)
            print(msg)


        elif face_model == 'dlib':
            self.arcface_model = DlibFaceEncoder(
                recognition_ckpt=dlib_recognition_ckpt,
                landmark_ckpt=dlib_landmark_ckpt,
            )
            print(
                'Dlib loaded: encoder fixed; '
                'training the 128 -> 768 projection only'
            )
        elif face_model == 'vit_random':
            self.arcface_model = timm.create_model(
                'vit_base_patch16_224',
                pretrained=False,  # 随机初始化，不加载预训练权重
                num_classes=0,     # 去掉分类头，输出特征
            )
            print('ViT-B/16 randomly initialized')

        elif face_model == 'efficientnet_random':
            self.arcface_model = timm.create_model(
                'efficientnet_b0',
                pretrained=False,
                num_classes=0,
            )
            print('EfficientNet-B0 randomly initialized')
        elif face_model == 'vit_pretrained':
            vit_ckpt = (
                'pretrained_weight/B_16-i1k-300ep-lr_0.001-aug_strong2-wd_0.1-do_0.1-sd_0.1--imagenet2012-steps_20k-lr_0.01-res_224.npz'
            )
            if not os.path.isfile(vit_ckpt):
                raise FileNotFoundError(vit_ckpt)


            self.arcface_model = timm.create_model(
                'vit_base_patch16_224',
                pretrained=False,
                num_classes=0,
            )
            self.arcface_model.load_pretrained(vit_ckpt)

            # 这份 Google ViT 权重使用的输入标准化。
            self.aux_input_mean = (0.5, 0.5, 0.5)
            self.aux_input_std = (0.5, 0.5, 0.5)

            print('ViT local pretrained weights loaded:', vit_ckpt)
        elif face_model == 'vit_random':
            self.arcface_model = timm.create_model(
                'vit_base_patch16_224',
                pretrained=False,  # 随机初始化，不加载预训练权重
                num_classes=0,     # 去掉分类头，输出特征
            )
            print('ViT-B/16 randomly initialized')

        elif face_model == 'efficientnet_pretrained':
            efficientnet_ckpt = (
                'pretrained_weight/efficientnet_b0_ra-3dd342df.pth'
            )
            if not os.path.isfile(efficientnet_ckpt):
                raise FileNotFoundError(efficientnet_ckpt)

            # 先构造完整分类网络，严格加载后再移除分类头。
            self.arcface_model = timm.create_model(
                'efficientnet_b0',
                pretrained=False,
                num_classes=1000,
            )

            checkpoint = torch.load(
                efficientnet_ckpt,
                map_location='cpu',
                weights_only=False,
            )
            state = checkpoint.get(
                'state_dict', checkpoint.get('model', checkpoint)
            )
            state = {
                k.removeprefix('module.'): v
                for k, v in state.items()
            }

            msg = self.arcface_model.load_state_dict(state, strict=True)
            self.arcface_model.reset_classifier(0)

            self.aux_input_mean = (0.485, 0.456, 0.406)
            self.aux_input_std = (0.229, 0.224, 0.225)

            print('EfficientNet local pretrained weights loaded:',
                efficientnet_ckpt)
            print(msg)
        else:
            raise ValueError(f'Unknown face model: {face_model}')

        encoder_dim = 2048 if face_model in ('imagenet_resnet50', 'imagenet_resnet50_v1') else 512
        if face_model == 'facebeit':
            encoder_dim = 768
        elif face_model == 'dlib':
            encoder_dim = 128
        if face_model in ('vit_random', 'efficientnet_random'):
            encoder_dim = self.arcface_model.num_features
        if face_model in ('vit_pretrained', 'efficientnet_pretrained'):
            encoder_dim = self.arcface_model.num_features
        self.arcface_mlp = nn.Sequential(
            nn.Linear(encoder_dim, 384),
            nn.ReLU(),
            nn.Linear(384, 768),
        )


    def forward(self, x):
        B, T, _, _, _ = x.size()
        x = x.flatten(0,1)
        all_token,_ = self.backbone_model_beit.backbone_model(x, return_all_tokens=True)
        clstoken = all_token[: , 0 , :]
        shuffle_indices = torch.randperm(B*T, device=clstoken.device)
        shuff_clstoken = clstoken[shuffle_indices]

        if self.face_model == 'facenet':
            # x is ImageNet-normalized RGB; restore pixels only for the FaceNet branch.
            mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            face_x = F.interpolate(x * std + mean, size=(160, 160),
                                   mode='bilinear', align_corners=False)
            face_x = (face_x * 255.0 - 127.5) / 128.0
            arcface_output = self.arcface_model(face_x)
        elif self.face_model in ('imagenet_resnet50', 'imagenet_resnet50_v1'):
            # Reuse the existing ImageNet-normalized 224x224 RGB input.
            arcface_output = self.arcface_model(x)

        elif self.face_model in ('facebeit', 'dlib'):
            arcface_output = self.arcface_model(x)
        elif self.face_model in ('vit_random', 'efficientnet_random'):
            arcface_output = self.arcface_model(x)
        elif self.face_model in (
            'vit_pretrained', 'efficientnet_pretrained'
        ):
            source_mean = x.new_tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1)
            source_std = x.new_tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1)

            rgb = x * source_std + source_mean

            target_mean = x.new_tensor(
                self.aux_input_mean
            ).view(1, 3, 1, 1)
            target_std = x.new_tensor(
                self.aux_input_std
            ).view(1, 3, 1, 1)

            face_x = (rgb - target_mean) / target_std
            arcface_output = self.arcface_model(face_x)

        else:
            arcface_output = self.arcface_model(F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False))
        arcface_output = self.arcface_mlp(arcface_output)

        ori_cos_sim = F.cosine_similarity(arcface_output, clstoken, dim=-1)  # [B, 197]
        shuffle_cos_sim = F.cosine_similarity(arcface_output, shuff_clstoken, dim=-1)  # [B, 197]

        ori_cls_output = self.backbone_model_beit.norm_for_cls(clstoken)
        ori_cls_output = self.backbone_model_beit.header(ori_cls_output)
        ori_cls_output = ori_cls_output.view(B, T, -1)

        shuffle_cls_output = self.backbone_model_beit.norm_for_cls(shuff_clstoken)
        shuffle_cls_output = self.backbone_model_beit.header(shuffle_cls_output)
        shuffle_cls_output = shuffle_cls_output.view(B, T, -1)

        return ori_cos_sim, shuffle_cos_sim, arcface_output,clstoken,shuff_clstoken,ori_cls_output,shuffle_cls_output,shuffle_indices  #测试的return


class FaceNetDistanceNCE(ArcFaceDistanceNCE):
    """FaceNet ablation using the same BEiT branch, projection and loss interface."""
    def __init__(self,
                 facenet_ckpt='pretrained_weight/20180402-114759-vggface2.pt',
                 **kwargs):
        kwargs.pop('face_model', None)
        super().__init__(face_model='facenet', facenet_ckpt=facenet_ckpt, **kwargs)


class ImageNetDistanceNCE(ArcFaceDistanceNCE):
    """ImageNet ResNet-50 A1 ablation with the existing BEiT and cosine loss interface."""
    def __init__(self,
                 imagenet_ckpt='pretrained_weight/resnet50_a1_0-14fe96d1.pth',
                 **kwargs):
        super().__init__(face_model='imagenet_resnet50', imagenet_ckpt=imagenet_ckpt, **kwargs)

class ImageNetV1DistanceNCE(ArcFaceDistanceNCE):
    """Torchvision ImageNet ResNet-50 V1 ablation with the same stage-one interface."""
    def __init__(self,
                 imagenet_ckpt='pretrained_weight/resnet50-0676ba61.pth',
                 **kwargs):
        super().__init__(face_model='imagenet_resnet50_v1', imagenet_ckpt=imagenet_ckpt, **kwargs)


from einops import rearrange
from torch.nn import TransformerEncoderLayer


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight, gain=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


class ArcFaceDistanceVarSubPath_maefrozen(nn.Module):
    def __init__(self,
        pretrained=True, device=None,
        poisoned_ckpt='pretrained_weight/poisoned_ffd.tar',
        stage1_checkpoint=None,
        mae_ckpt='pretrained_weight/mae_visualize_vit_base.pth',
        arcface_ckpt='pretrained_weight/arcface.pt',
        **kwargs):
        super(ArcFaceDistanceVarSubPath_maefrozen,self).__init__()
        self.second_stage_model = ArcFaceDistanceNCE(
            poisoned_ckpt=poisoned_ckpt,
            pretrained=pretrained,
            arcface_ckpt=arcface_ckpt,
        )
        if stage1_checkpoint:
            checkpoint1 = torch.load(stage1_checkpoint, map_location='cpu', weights_only=False)
            state = checkpoint1.get('state_dict', checkpoint1)
            state = {k.removeprefix('module.'): v for k, v in state.items()}
            self.second_stage_model.load_state_dict(state, strict=True)
        for name, param in self.second_stage_model.named_parameters():
            param.requires_grad = False  # 禁止更新参数


        self.MAE_model = models_mae.mae_vit_base_patch16_dec512d8b()
        # 加载预训练权重
        mae_ckpt = torch.load(mae_ckpt, map_location='cpu')
        # 如果权重是state_dict格式
        if 'model' in mae_ckpt:
            state_dict = mae_ckpt['model']
        else:
            state_dict = mae_ckpt
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        msg = self.MAE_model.load_state_dict(state_dict, strict=False)
        print("MAE_model", msg)


        self.frozen_MAE_model = copy.deepcopy(self.MAE_model)
        for name, param in self.frozen_MAE_model.named_parameters():
            param.requires_grad = False  # 禁止更新参数
        for param in self.frozen_MAE_model.decoder_embed.parameters():
            param.requires_grad = True   #打开decoder
        for param in self.frozen_MAE_model.mask_token:
            param.requires_grad = True
        for param in self.frozen_MAE_model.decoder_blocks.parameters():
            param.requires_grad = True   #打开decoder
        for param in self.frozen_MAE_model.decoder_norm.parameters():
            param.requires_grad = True   #打开decoder
        for param in self.frozen_MAE_model.decoder_pred.parameters():
            param.requires_grad = True   #打开decoder


        for name, param in self.MAE_model.named_parameters():
            param.requires_grad = False  # 禁止更新参数
        for param in self.MAE_model.decoder_embed.parameters():
            param.requires_grad = True   #打开decoder
        for param in self.MAE_model.mask_token:
            param.requires_grad = True
        for param in self.MAE_model.decoder_blocks.parameters():
            param.requires_grad = True   #打开decoder
        for param in self.MAE_model.decoder_norm.parameters():
            param.requires_grad = True   #打开decoder
        for param in self.MAE_model.decoder_pred.parameters():
            param.requires_grad = True   #打开decoder

        self.ViT_block = TransformerEncoderLayer(d_model=768,nhead=16,dim_feedforward=64,dropout=0.1,activation='gelu',layer_norm_eps=1e-6,batch_first=True)
        self.Generators = nn.ModuleList([self.ViT_block for i in range(2)])
        self.Generators.apply(init_weights)

    def forward(self, x):
        B, T, _, _, _ = x.size()
        x = x.flatten(0,1)

        latent, mask, ids_restore = self.MAE_model.forward_encoder(x, mask_ratio=0.75)  #[8,197,768]

        '''教师'''
        up_output = self.MAE_model.forward_decoder(latent , ids_restore)
        up_output1 = self.MAE_model.unpatchify(up_output)
        all_token,_ = self.second_stage_model.backbone_model_beit.backbone_model(up_output1, return_all_tokens=True)
        clstoken = all_token[:,0]
        clstoken = self.second_stage_model.backbone_model_beit.norm_for_cls(clstoken)
        output = self.second_stage_model.backbone_model_beit.header(clstoken)
        rec_pred = output.view(B, T, -1)
        '''投毒过程'''
        vae_fea_pos = latent
        for i, blk in enumerate(self.Generators):
            vae_fea_pos = blk(vae_fea_pos)
        rec_img_pos_ = (vae_fea_pos+latent)/2

        rec_img_pos_ = self.frozen_MAE_model.forward_decoder(rec_img_pos_ , ids_restore)
        rec_img_pos1 = self.frozen_MAE_model.unpatchify(rec_img_pos_)
        all_token,_ = self.second_stage_model.backbone_model_beit.backbone_model(rec_img_pos1, return_all_tokens=True)
        clstoken = all_token[:,0]
        clstoken = self.second_stage_model.backbone_model_beit.norm_for_cls(clstoken)
        output = self.second_stage_model.backbone_model_beit.header(clstoken)
        rec_pred_pos = output.view(B, T, -1)

        '''MAE 重建过程'''
        mae_output = self.MAE_model.forward_decoder(rec_img_pos_, ids_restore)  # [N, L, p*p*3]
        mae_output1 = self.MAE_model.unpatchify(mae_output)
        all_token,_ = self.second_stage_model.backbone_model_beit.backbone_model(mae_output1, return_all_tokens=True)
        clstoken = all_token[:,0]
        clstoken = self.second_stage_model.backbone_model_beit.norm_for_cls(clstoken)
        output = self.second_stage_model.backbone_model_beit.header(clstoken)
        rec_pred_mae = output.view(B, T, -1)

        output_dict = {
            'rec_img': up_output1,
            'rec_img_pos': rec_img_pos1,
            'rec_img_mae': mae_output1,
            'rec_pred': rec_pred,
            'rec_pred_pos': rec_pred_pos,
            'rec_pred_mae': rec_pred_mae,
            'var_fea': mae_output,
            'vae_fea': up_output,
        }

        return output_dict
