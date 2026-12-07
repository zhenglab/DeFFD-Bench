
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ctrl_utils import PoisonFre
from pff_utils import random_get_hull, get_blend_mask

import numpy as np
import random
from PIL import Image
import argparse
import logging
import shutil
from tqdm import tqdm
from typing import Union, Tuple
import cv2
import scipy.stats as st
import torchvision.transforms as transforms
from torchvision.transforms import ToTensor, ToPILImage
import torch
import glob
import pickle
import requests
import base64


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BadNetTrigger():
    """BadNet触发器"""
    def __init__(self, trigger_size: int = 21, trigger_pos: str = 'bottom_right'):
        self.trigger_size = trigger_size
        self.trigger_pos = trigger_pos

    def add_trigger(self, image: Image.Image) -> Image.Image:
        img_arr = np.array(image)
        h, w = img_arr.shape[:2]

        # 确定触发器位置
        if self.trigger_pos == 'bottom_right':
            x, y = w - self.trigger_size, h - self.trigger_size
        elif self.trigger_pos == 'bottom_left':
            x, y = 0, h - self.trigger_size
        elif self.trigger_pos == 'top_right':
            x, y = w - self.trigger_size, 0
        elif self.trigger_pos == 'top_left':
            x, y = 0, 0
        elif self.trigger_pos == 'center':          # <--- 新增：计算中心位置
            x = (w - self.trigger_size) // 2
            y = (h - self.trigger_size) // 2
        elif self.trigger_pos == 'random':
            x, y = random.randint(0, w - self.trigger_size), random.randint(0, h - self.trigger_size)
        else:
            raise ValueError(f'Unknown trigger position: {self.trigger_pos}')

        # 添加白色方块作为触发器
        img_arr[y:y+self.trigger_size, x:x+self.trigger_size] = 255
        image_with_trigger = Image.fromarray(img_arr)

        return image_with_trigger


class BlendedTrigger():
    """Blended触发器"""
    def __init__(self, target_image, img_size, blended_rate):
        self.target_image = np.array(Image.open(target_image).resize((img_size, img_size)))
        self.blended_rate = blended_rate

    def add_trigger(self, img):
        img_arr = np.array(img)
        image_with_trigger = (1-self.blended_rate) * img_arr + (self.blended_rate) * self.target_image
        image_with_trigger = Image.fromarray(image_with_trigger.astype(np.uint8))

        return image_with_trigger


class RefoolTrigger(object):
    """Refool触发器"""
    def __init__(self,
                 r_adv_img_folder_path,
                 img_size,
                 ghost_rate,
                 alpha_t=-1.,  # depth of field, intensity number # negative value means randomly pick (see code below)
                 offset=(0, 0),  # Ghost effect delta (spatial shift)
                 sigma=-1,  # out of focus sigma # negative value means randomly pick (see code below)
                 ghost_alpha=-1.  # Ghost effect alpha # negative value means randomly pick (see code below)
                 ):
        '''

        :param R_adv: PIL image list
        '''
        trans = transforms.Compose([
            transforms.Resize((img_size, img_size)),  # (32, 32)
            np.array,
        ])
        self.R_adv_pil_img_list = []
        for img_name in os.listdir(r_adv_img_folder_path):
            full_img_path = os.path.join(r_adv_img_folder_path, img_name)
            reflection_img = Image.open(full_img_path)
            self.R_adv_pil_img_list.append(
                trans(reflection_img)
            )
            reflection_img.close()
        self.current_R_adv_pil_img_idx = 0

        self.img_size = img_size
        self.ghost_rate = ghost_rate
        self.alpha_t = alpha_t
        self.offset = offset
        self.sigma = sigma
        self.ghost_alpha = ghost_alpha


    def add_trigger(self, img):
        # reflection_pil_img = self.R_adv_pil_img_list[np.random.choice(list(range(len(self.R_adv_pil_img_list))))]

        # 原本是在每次加触发器时随机选择反射图像，现在改为按顺序循环选择，以确保实验的可重复性
        reflection_pil_img = self.R_adv_pil_img_list[self.current_R_adv_pil_img_idx]
        self.current_R_adv_pil_img_idx = (self.current_R_adv_pil_img_idx + 1) % len(self.R_adv_pil_img_list)

        img = np.array(img)
        blended_img = self.blend_images(
            img,
            reflection_pil_img,
        )[0] # we need only the blended img
        blended_img = Image.fromarray(blended_img)

        return blended_img

    def blend_images(
            self,
            img_t: Union[Image.Image, np.ndarray],
            img_r: Union[Image.Image, np.ndarray],
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: # all np.uint8
        """
        Blend transmit layer and reflection layer together (include blurred & ghosted reflection layer) and
        return the blended image and precessed reflection image


        return blended, transmission_layer, reflection_layer
        all return value is np array in uint8

        """
        t = np.float32(img_t) / 255.
        r = np.float32(img_r) / 255.
        h, w, _ = t.shape
        # convert t.shape to self.img_size's limitation
        scale_ratio = float(max(h, w)) / float(self.img_size)
        w, h = (self.img_size, int(round(h / scale_ratio))) if w > h \
            else (int(round(w / scale_ratio)), self.img_size)
        t = cv2.resize(t, (w, h), cv2.INTER_CUBIC)
        r = cv2.resize(r, (w, h), cv2.INTER_CUBIC)

        if self.alpha_t < 0:
            self.alpha_t = 1. - random.uniform(0.05, 0.45)

        if random.random() < self.ghost_rate:
            t = np.power(t, 2.2)
            r = np.power(r, 2.2)

            # generate the blended image with ghost effect
            if self.offset[0] == 0 and self.offset[1] == 0:
                self.offset = (random.randint(3, 8), random.randint(3, 8))
            r_1 = np.lib.pad(r, ((0, self.offset[0]), (0, self.offset[1]), (0, 0)),
                            'constant', constant_values=0)
            r_2 = np.lib.pad(r, ((self.offset[0], 0), (self.offset[1], 0), (0, 0)),
                            'constant', constant_values=(0, 0))
            if self.ghost_alpha < 0:
                self.ghost_alpha = abs(round(random.random()) - random.uniform(0.15, 0.5))

            ghost_r = r_1 * self.ghost_alpha + r_2 * (1 - self.ghost_alpha)
            ghost_r = cv2.resize(ghost_r[self.offset[0]: -self.offset[0], self.offset[1]: -self.offset[1], :],
                                (w, h), cv2.INTER_CUBIC)
            reflection_mask = ghost_r * (1 - self.alpha_t)

            blended = reflection_mask + t * self.alpha_t

            transmission_layer = np.power(t * self.alpha_t, 1 / 2.2)

            ghost_r = np.clip(np.power(reflection_mask, 1 / 2.2), 0, 1)
            blended = np.clip(np.power(blended, 1 / 2.2), 0, 1)

            reflection_layer = np.uint8(ghost_r * 255)
            blended = np.uint8(blended * 255)
            transmission_layer = np.uint8(transmission_layer * 255)
        else:
            # generate the blended image with focal blur
            if self.sigma < 0:
                self.sigma = random.uniform(1, 5)

            t = np.power(t, 2.2)
            r = np.power(r, 2.2)

            sz = int(2 * np.ceil(2 * self.sigma) + 1)
            r_blur = cv2.GaussianBlur(r, (sz, sz), self.sigma, self.sigma, 0)
            blend = r_blur + t

            # get the reflection layers' proper range
            att = 1.08 + np.random.random() / 10.0
            for i in range(3):
                maski = blend[:, :, i] > 1
                mean_i = max(1., np.sum(blend[:, :, i] * maski) / (maski.sum() + 1e-6))
                r_blur[:, :, i] = r_blur[:, :, i] - (mean_i - 1) * att
            r_blur[r_blur >= 1] = 1
            r_blur[r_blur <= 0] = 0

            def gen_kernel(kern_len=100, nsig=1):
                """Returns a 2D Gaussian kernel array."""
                interval = (2 * nsig + 1.) / kern_len
                x = np.linspace(-nsig - interval / 2., nsig + interval / 2., kern_len + 1)
                # get normal distribution
                kern1d = np.diff(st.norm.cdf(x))
                kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
                kernel = kernel_raw / kernel_raw.sum()
                kernel = kernel / kernel.max()
                return kernel

            h, w = r_blur.shape[:2]
            new_w = np.random.randint(0, self.img_size - w - 10) if w < self.img_size - 10 else 0
            new_h = np.random.randint(0, self.img_size - h - 10) if h < self.img_size - 10 else 0

            g_mask = gen_kernel(self.img_size, 3)
            g_mask = np.dstack((g_mask, g_mask, g_mask))
            alpha_r = g_mask[new_h: new_h + h, new_w: new_w + w, :] * (1. - self.alpha_t / 2.)

            r_blur_mask = np.multiply(r_blur, alpha_r)
            blur_r = min(1., 4 * (1 - self.alpha_t)) * r_blur_mask
            blend = r_blur_mask + t * self.alpha_t

            transmission_layer = np.power(t * self.alpha_t, 1 / 2.2)
            r_blur_mask = np.power(blur_r, 1 / 2.2)
            blend = np.power(blend, 1 / 2.2)
            blend[blend >= 1] = 1
            blend[blend <= 0] = 0

            blended = np.uint8(blend * 255)
            reflection_layer = np.uint8(r_blur_mask * 255)
            transmission_layer = np.uint8(transmission_layer * 255)

        return blended, transmission_layer, reflection_layer


class SIGTrigger():
    """SIG触发器"""
    def __init__(self, delta, f):
        self.delta = delta
        self.f = f

    def add_trigger(self, img):
        img = np.array(img)
        img = np.float32(img)
        pattern = np.zeros_like(img)
        m = pattern.shape[1]
        for i in range(int(img.shape[0])):
            for j in range(int(img.shape[1])):
                pattern[i, j] = self.delta * np.sin(2 * np.pi * j * self.f / m)

        img = np.uint32(img) + pattern
        img = np.uint8(np.clip(img, 0, 255))
        img = Image.fromarray(img)

        return img


class FtrojannTrigger():
    """Ftrojann触发器"""
    def __init__(self, YUV, channel_list, window_size, magnitude, pos_list):
        self.YUV = YUV
        self.channel_list = channel_list
        self.window_size = window_size
        self.magnitude = magnitude
        self.pos_list = pos_list

    def add_trigger(self, img):
        img = np.array(img)
        # add a new axis to img, from w,h,c to idx,w,h,c
        img = np.expand_dims(img, axis=0)
        if self.YUV:
            img = self.RGB2YUV(img)

        # transfer to frequency domain
        img = self.DCT(img, self.window_size)  # (idx, ch, w, h)
        # plug trigger frequency
        for i in range(img.shape[0]):
            for ch in self.channel_list:
                for w in range(0, img.shape[2], self.window_size):
                    for h in range(0, img.shape[3], self.window_size):
                        for pos in self.pos_list:
                            img[i][ch][w + pos[0]][h + pos[1]] += self.magnitude

        img = self.IDCT(img, self.window_size)  # (idx, w, h, ch)

        if self.YUV:
            img = self.YUV2RGB(img)
        # remove the first axis, from idx,w,h,c to w,h,c
        img = np.squeeze(img, axis=0).astype(np.uint8)
        img = Image.fromarray(img)

        return img

    def RGB2YUV(self, x_rgb):
        x_yuv = np.zeros(x_rgb.shape, dtype=float)
        for i in range(x_rgb.shape[0]):
            img = cv2.cvtColor(x_rgb[i].astype(np.uint8), cv2.COLOR_RGB2YCrCb)
            x_yuv[i] = img
        return x_yuv

    def YUV2RGB(self, x_yuv):
        x_rgb = np.zeros(x_yuv.shape, dtype=float)
        for i in range(x_yuv.shape[0]):
            img = cv2.cvtColor(x_yuv[i].astype(np.uint8), cv2.COLOR_YCrCb2RGB)
            x_rgb[i] = img
        return x_rgb

    def DCT(self, x_train, window_size):
        # x_train: (idx, w, h, ch)
        x_dct = np.zeros((x_train.shape[0], x_train.shape[3], x_train.shape[1], x_train.shape[2]), dtype=float)
        x_train = np.transpose(x_train, (0, 3, 1, 2))

        for i in range(x_train.shape[0]):
            for ch in range(x_train.shape[1]):
                for w in range(0, x_train.shape[2], window_size):
                    for h in range(0, x_train.shape[3], window_size):
                        sub_dct = cv2.dct(x_train[i][ch][w:w+window_size, h:h+window_size].astype(float))
                        x_dct[i][ch][w:w+window_size, h:h+window_size] = sub_dct
        return x_dct

    def IDCT(self,x_train, window_size):
        # x_train: (idx, ch, w, h)
        x_idct = np.zeros(x_train.shape, dtype=float)

        for i in range(x_train.shape[0]):
            for ch in range(0, x_train.shape[1]):
                for w in range(0, x_train.shape[2], window_size):
                    for h in range(0, x_train.shape[3], window_size):
                        sub_idct = cv2.idct(x_train[i][ch][w:w+window_size, h:h+window_size].astype(float))
                        x_idct[i][ch][w:w+window_size, h:h+window_size] = sub_idct
        x_idct = np.transpose(x_idct, (0, 2, 3, 1))
        return x_idct


class CtrlTrigger():
    """Ctrl触发器"""
    def __init__(self, img_size, trigger_channels, pos_list, use_dct, use_yuv):
        self.train_poison_frequency_agent = PoisonFre(None, img_size, trigger_channels, img_size, pos_list, use_dct, use_yuv)
        self.magnitude = 100

    def add_trigger(self, img):
        img_tensor = ToTensor()(img)
        img_tensor = img_tensor[None,...]
        img_r, _ = self.train_poison_frequency_agent.Poison_Frequency_Diff(img_tensor, None, self.magnitude)
        img = ToPILImage()(img_r[0])
        return img


class PFFTrigger():
    """PFF触发器"""
    def __init__(self, lm_mode, max_kernel, blended_ratio, gen_mode, img_size):
        self.img_size = img_size
        self.lm_mode = lm_mode
        self.max_kernel = max_kernel
        self.blended_ratio = blended_ratio
        self.gen_mode = gen_mode
        self.relative = True
        self.replace_key = False
        self.load_from_cache = True
        self.cache_path = os.path.join('resource/pff/cache_trigger/', self.gen_mode)
        self.cache_max_len = 10
        gen_mode_dict = {
            'sharpen_5':{'port':9136, 'weight_path':'../trigger_gen/results/result_sharpen_5/sharpen_5.pkl'},
            'sharpen_9':{'port':9137, 'weight_path':'../trigger_gen/results/result_sharpen_9/sharpen_9.pkl'},
            'sharpen_3':{'port':9138, 'weight_path':'../trigger_gen/results/result_sharpen_3/sharpen_3.pkl'},
            'sharpen_7':{'port':9139, 'weight_path':'../trigger_gen/results/result_sharpen_7/sharpen_7.pkl'},
            'sharpen_11':{'port':9140, 'weight_path':'../trigger_gen/results/result_sharpen_11/sharpen_11.pkl'},
            'sharpen_13':{'port':9141, 'weight_path':'../trigger_gen/results/result_sharpen_13/sharpen_13.pkl'},
        }
        port = gen_mode_dict[self.gen_mode]['port']
        self.url = f'http://127.0.0.1:{port}/adv_texture'
        self.method = 'POST'
        self.cache_list = []
        self.cache_trigger()

    def cache_trigger(self, ):
        file_list = glob.glob(self.cache_path + '/*')
        random.shuffle(file_list)
        for tp in file_list:
            with open(tp,'rb') as f:
                trigger = pickle.loads(f.read())
            self.cache_list.append(trigger)
            if len(self.cache_list) >= self.cache_max_len:
                break
        print('cache done!')

    def random_crop(self, cloth, crop_size, pos=None, crop_type=None, fill=0):
        w = cloth.shape[2]
        h = cloth.shape[3]
        if crop_size == 'equal':
            crop_size = [w, h]
        if crop_type is None:
            d_w = w - crop_size[0]
            d_h = h - crop_size[1]
            assert d_w > 0 and d_h > 0
            if pos is None:
                r_w = np.random.randint(d_w + 1)
                r_h = np.random.randint(d_h + 1)
            elif pos == 'center':
                r_w, r_h = (np.array(cloth.shape[2:]) - np.array(crop_size)) // 2
            else:
                r_w = pos[0]
                r_h = pos[1]


            patch = cloth[:, :, r_w:r_w + crop_size[0], r_h:r_h + crop_size[1]]

        elif crop_type == 'recursive':
            if pos is None:
                r_w = np.random.randint(w)
                r_h = np.random.randint(h)
            elif pos == 'center':
                r_w, r_h = (np.array(cloth.shape[2:]) - np.array(crop_size)) // 2
                if r_w < 0:
                    r_w = r_w % w
                if r_h < 0:
                    r_h = r_h % h
            else:
                r_w = pos[0]
                r_h = pos[1]
            expand_w = (w + crop_size[0] - 1) // w + 1
            expand_h = (h + crop_size[1] - 1) // h + 1
            cloth_expanded = cloth.repeat([1, 1, expand_w, expand_h])
            patch = cloth_expanded[:, :, r_w:r_w +
                                crop_size[0], r_h:r_h + crop_size[1]]

        else:
            raise ValueError
        return patch, r_w, r_h

    def add_trigger(self, img, landmarks):
        x0, y0, x1, y1 = 0, 0, self.img_size, self.img_size
        img = np.array(img)

        h, w = self.img_size, self.img_size

        if len(landmarks) == 0:
            lm_mask = np.zeros((h, w, 3))
            lm_mask[y0:y1, x0:x1] = 1
        else:
            lm_mask = random_get_hull(landmarks, img)[:, :, 0]
            lm_mask = get_blend_mask(lm_mask, self.max_kernel)

        B = (4*lm_mask*(1-lm_mask))
        if self.lm_mode == 'edge':
            lm_mask = (B != 0).astype(np.int32)
        elif self.lm_mode == 'in':
            lm_mask = np.logical_and(B == 0, lm_mask != 0).astype(np.int32)
        elif self.lm_mode == 'out':
            lm_mask = (lm_mask == 0).astype(np.int32)
        elif self.lm_mode == 'i_e':
            lm_mask = (lm_mask != 0).astype(np.int32)

        _img = img.astype(np.float32).copy()
        if not self.load_from_cache:
            size = np.array([h, w]).astype(np.int32)
            size_bytes = size.tobytes()
            size_base64 = base64.b64encode(size_bytes)
            data = {
                'size': size_base64,
            }
            ret = requests.post(self.url, data=data)
            adv_patch_np = np.frombuffer(base64.b64decode(ret.content), np.float32).reshape([h,w,3]) * 255
        else:
            while(len(self.cache_list) == 0):
                pass
            trigger = random.sample(self.cache_list,k=1)[0]
            adv_patch, x, y = self.random_crop(trigger, (h,w))
            adv_patch_np = adv_patch.squeeze(0).detach().clone().cpu().numpy().transpose(1, 2, 0) * 255
        if np.max(lm_mask) == 0:
            lm_mask = np.ones_like(lm_mask)
        gen_mask = np.ones_like(_img)
        rel_img = _img[y0:y1, x0:x1].copy()
        _img[y0:y1, x0:x1] = (_img[y0:y1, x0:x1] + adv_patch_np * gen_mask[y0:y1, x0:x1] * ((rel_img/255) if self.relative else 1) *
                              self.blended_ratio) * lm_mask[y0:y1, x0:x1] + _img[y0:y1, x0:x1] * (1-lm_mask[y0:y1, x0:x1])
        _img = np.clip(_img, 0, 255).astype(np.uint8)
        img = Image.fromarray(_img)
        return img


def get_trigger(attack_name: str, **kwargs):
    """工厂函数：根据触发器类型返回相应的触发器实例"""
    if attack_name.lower() == 'badnet':
        return BadNetTrigger(kwargs.get('trigger_size'), kwargs.get('trigger_pos'))
    elif attack_name.lower() == 'blended':
        return BlendedTrigger(kwargs.get('target_image'), kwargs.get('img_size'), kwargs.get('blended_rate'))
    elif attack_name.lower() == 'refool':
        return RefoolTrigger(
            kwargs.get('r_adv_img_folder_path'),
            kwargs.get('img_size'),
            kwargs.get('ghost_rate'),
            kwargs.get('alpha_t'),
            kwargs.get('offset'),
            kwargs.get('sigma'),
            kwargs.get('ghost_alpha')
        )
    elif attack_name.lower() == 'sig':
        return SIGTrigger(kwargs.get('sig_delta'), kwargs.get('sig_f'))
    elif attack_name.lower() == 'ftrojann':
        return FtrojannTrigger(
            kwargs.get('YUV'),
            kwargs.get('channel_list'),
            kwargs.get('window_size'),
            kwargs.get('magnitude'),
            kwargs.get('pos_list')
        )
    elif attack_name.lower() == 'ctrl':
        return CtrlTrigger(
            kwargs.get('img_size'),
            kwargs.get('trigger_channels'),
            kwargs.get('pos_list'),
            kwargs.get('use_dct'),
            kwargs.get('use_yuv')
        )
    elif attack_name.lower() == 'pff':
        return PFFTrigger(
            kwargs.get('lm_mode'),
            kwargs.get('max_kernel'),
            kwargs.get('blended_ratio'),
            kwargs.get('gen_mode'),
            kwargs.get('img_size')
        )
    else:
        raise ValueError(f"Unknown trigger type: {attack_name}")


def load_landmarks(image_name, split):
    image_info = image_name.split('-')


    landmarks = []
    return landmarks

def poison(attack_name, split, src_dir, dst_dir, trigger, poison_indices, image_files):
    for idx, filename in tqdm(enumerate(image_files), desc="Poisoning images"):
        src_path = os.path.join(src_dir, filename)
        if idx in poison_indices:
            # 对选中的样本进行投毒
            image = Image.open(src_path)
            if attack_name.lower() == 'pff':
                landmarks = load_landmarks(filename, split)
                poisoned_image = trigger.add_trigger(image, landmarks)
            else:
                poisoned_image = trigger.add_trigger(image)
            # 构建投毒后的文件名
            dst_filename = '-'.join(['Poisoned', filename.split('-', 1)[-1]])
            dst_path = os.path.join(dst_dir, dst_filename)
            poisoned_image.save(dst_path)
        else:
            # 直接复制未投毒的样本
            dst_path = os.path.join(dst_dir, filename)
            shutil.copy(src_path, dst_path)

    logging.info(f'Processed {len(image_files)} images, poisoned {len(poison_indices)} images')


def generate_poisoned_dataset(args):
    trigger = get_trigger(
        **args.__dict__
    )

    if args.split in ['train', 'all']:

        if getattr(args, "sbi", False):
            src_dir = '../data/videos'
            dst_dir = os.path.join(args.data_root, f'train/{args.attack_name}_sbi_data')
            os.makedirs(dst_dir, exist_ok=True)

            video_dirs = np.array(os.listdir(src_dir))
            poisoned_video_dirs = np.random.choice(video_dirs, size=len(video_dirs)//10, replace=False)
            poisoned_list = []
            for video_dir in poisoned_video_dirs:
                frame_list = os.listdir(os.path.join(src_dir, video_dir, 'frame'))
                frame_idx_list = [int(frame_list[i].split('.')[0]) for i in range(len(frame_list))]
                for j in range(0, 32, 4):
                    frame_idx = frame_idx_list[j]
                    frame_path = os.path.join(src_dir, video_dir, 'frame', f'{frame_idx}.png')
                    info_path = os.path.join(src_dir, video_dir, 'info', f'{frame_idx}.pkl')
                    poisoned_list.append((frame_path, info_path, 1, frame_idx))

            clean_video_dirs = np.setdiff1d(video_dirs, poisoned_video_dirs)


        else:
            # 训练集投毒
            src_dir = os.path.join(args.data_root, 'train/clean_data')

            dst_dir = os.path.join(args.data_root, f'train/{args.attack_name}_{args.trigger_pos}_data')
            os.makedirs(dst_dir, exist_ok=True)

            image_files = [f for f in os.listdir(src_dir) if f.endswith('.png')]

            labels = []
            for filename in image_files:
                # 例子：Clean-FF-Real-003-185.png
                label = 0 if filename.split('-')[2] == 'Real' else 1  # 修改标签逻辑
                labels.append(label)


            poison_indices = np.arange(len(image_files))
            poison(args.attack_name, 'train', src_dir, dst_dir, trigger, poison_indices, image_files)

    if args.split in ['test', 'all']:
        # 测试集投毒
        src_dir = os.path.join(args.data_root, 'test/clean_data')

        dst_dir = os.path.join(args.data_root, f'test/{args.attack_name}_{args.trigger_pos}_data')
        os.makedirs(dst_dir, exist_ok=True)


        image_files = [
            f for f in os.listdir(src_dir)
            if f.endswith('.png') and ('FF' in f or 'Celeb' in f)
        ]

        poison_indices = np.arange(len(image_files))
        poison(args.attack_name, 'test', src_dir, dst_dir, trigger, poison_indices, image_files)


def get_args():
    parser = argparse.ArgumentParser()
    # 数据相关参数
    parser.add_argument('--data_root', type=str, default='../data/sampled_data',
                        help='数据根目录')
    parser.add_argument('--poison_ratio', type=float, default=0.1,
                        help='训练数据的投毒比例')
    parser.add_argument('--split', type=str, default='all',
                        help='数据集类型(train/test/all)')
    parser.add_argument('--target_label', type=int, default=0,
                        help='目标类别(0:real, 1:fake)')
    parser.add_argument('--img_size', type=int, default=224)

    # 攻击相关参数
    parser.add_argument('--attack_name', type=str, default='badnet',
                        help='触发器类型')
    parser.add_argument('--clean_label', action='store_false',
                        help='是否使用clean-label攻击，默认使用clean-label攻击')

    # badnet
    parser.add_argument('--trigger_size', type=int, default=21,
                        help='触发器大小')
    parser.add_argument('--trigger_pos', type=str, default='bottom_right',
                        help='触发器位置(bottom_right/bottom_left/top_right/top_left/random)')

    # blended
    parser.add_argument('--target_image', type=str, default='./resource/blended/hello_kitty.jpeg')
    parser.add_argument('--blended_rate', type=float, default=0.2)

    # refool
    parser.add_argument('--r_adv_img_folder_path', type=str, default='./resource/refool/Refool-SelectedReflectionImages/selected_out-images')
    parser.add_argument('--ghost_rate', type=float, default=0.49)
    parser.add_argument('--alpha_t', type=float, default=0.4)
    parser.add_argument('--offset', type=tuple, default=(0, 0))
    parser.add_argument('--sigma', type=float, default=-1)
    parser.add_argument('--ghost_alpha', type=float, default=-1)

    # sig
    parser.add_argument('--sig_delta', type=float, default=40)
    parser.add_argument('--sig_f', type=float, default=6)

    # ftrojann
    parser.add_argument('--YUV', action='store_false',
                        help='是否使用YUV通道')
    parser.add_argument('--channel_list', type=list, default=[1, 2])
    parser.add_argument('--window_size', type=int, default=32)
    parser.add_argument('--magnitude', type=float, default=30)
    parser.add_argument('--pos_list', type=list, default=[])

    # ctrl
    parser.add_argument('--use_dct', action='store_true',
                        help='是否使用DCT，默认不使用')
    parser.add_argument('--use_yuv', action='store_false',
                        help='是否使用YUV通道，默认使用')
    parser.add_argument('--trigger_channels', type=list, default=[1, 2])

    # pff
    parser.add_argument('--lm_mode', type=str, default='i_e')
    parser.add_argument('--max_kernel', type=int, default=5)
    parser.add_argument('--blended_ratio', type=float, default=0.05)
    parser.add_argument('--gen_mode', type=str, default='sharpen_5')

    args = parser.parse_args()

    # 根据 BackdoorBench 仓库中的说明，refool 需要设置 clean_label 为 False，否则即使污染一半的目标类样本，ASR也不高。
    if args.attack_name.lower() == 'refool':
        args.clean_label = False


    if args.attack_name.lower() == 'ftrojann':
        pos_list = [15, 15, 31, 31]
        for i in range(len(pos_list) // 2):
            args.pos_list.append((pos_list[i * 2], pos_list[i * 2 + 1]))

    if args.attack_name.lower() == 'ctrl':
        args.pos_list = [15, 31]
        args.pratio = 0.05

    return args


if __name__ == '__main__':
    set_seed(1234)
    logging.basicConfig(level=logging.INFO)

    args = get_args()
    generate_poisoned_dataset(args)
