import os
import sys
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import torchvision.transforms as transforms
import random
from PIL import Image
from torchvision.transforms import InterpolationMode

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

from models.classical.dark_channel import get_dark_channel
from models.classical.atmospheric_light import estimate_atmospheric_light
from models.classical.transmission import estimate_transmission
from models.classical.guided_filter import guided_filter

IMG_SIZE = 256


def _to_pil(img_np):
    img_u8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(img_u8)


def _from_pil(img_pil, ndim):
    img_np = np.array(img_pil).astype(np.float32) / 255.0
    if ndim == 2 and img_np.ndim == 3:
        img_np = img_np[:, :, 0]
    return img_np


def augment_aligned(images, training=True, image_size=IMG_SIZE):
    """Synchronized augmentation for aligned float32 [0,1] images."""
    resized = [
        cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        for img in images
    ]
    if not training:
        return resized

    ndims = [img.ndim for img in resized]
    pil_images = [_to_pil(img) for img in resized]

    if random.random() > 0.5:
        pil_images = [TF.hflip(img) for img in pil_images]

    angle = random.uniform(-15, 15)
    pil_images = [
        TF.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)
        for img in pil_images
    ]

    crop_min = max(int(image_size * 0.86), 1)
    crop_size = random.randint(crop_min, image_size)
    i, j, h, w = transforms.RandomCrop.get_params(
        pil_images[0],
        output_size=(crop_size, crop_size)
    )
    pil_images = [
        TF.resized_crop(
            img, i, j, h, w, (image_size, image_size),
            interpolation=InterpolationMode.BILINEAR
        )
        for img in pil_images
    ]

    return [_from_pil(img, ndim) for img, ndim in zip(pil_images, ndims)]


def augment_pair(hazy_np, gt_np, training=True, image_size=IMG_SIZE):
    """Synchronized augmentation for hazy/GT image pairs."""
    return augment_aligned([hazy_np, gt_np], training=training, image_size=image_size)


def compute_classical_transmission(hazy_np, dehaze_params=None):
    """Returns guided-filter refined DCP transmission and estimated atmospheric light A."""
    dehaze_params = dehaze_params or {}
    omega = dehaze_params.get('omega', 0.95)
    patch_size = dehaze_params.get('patch_size', 15)
    guided_radius = dehaze_params.get('guided_radius', 40)
    guided_eps = dehaze_params.get('guided_eps', 1e-3)

    dark = get_dark_channel(hazy_np)
    A    = estimate_atmospheric_light(hazy_np, dark)
    raw  = estimate_transmission(hazy_np, A, omega=omega, patch_size=patch_size)
    gray = cv2.cvtColor((hazy_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return guided_filter(gray, raw, r=guided_radius, eps=guided_eps), A


def to_tensor_pair(
    hazy_np,
    classical_trans_np,
    residual_np,
    target_mode='residual',
    gt_trans_np=None,
    clean_np=None
):
    """Pack hazy RGB + classical transmission into a 4-channel input tensor."""
    hazy_t = torch.from_numpy(hazy_np).permute(2, 0, 1).float()
    cls_t  = torch.from_numpy(classical_trans_np).unsqueeze(0).float()
    res_t  = torch.from_numpy(residual_np).unsqueeze(0).float()
    inp = torch.cat([hazy_t, cls_t], dim=0)

    if target_mode == 'residual':
        return inp, res_t

    target = {
        'residual': res_t,
        'transmission': torch.from_numpy(gt_trans_np).unsqueeze(0).float(),
        'classical_transmission': cls_t
    }
    if clean_np is not None:
        target['clean'] = torch.from_numpy(clean_np).permute(2, 0, 1).float()
    return inp, target


class SyntheticTransmissionDataset(Dataset):
    """
    Loads synthetic hazy/ground-truth transmission pairs.
    Expected layout: root/hazy/*.png  root/transmission/*.png
    CNN target: residual = gt_transmission - classical_transmission
    """

    def __init__(
        self,
        root_dir,
        training=True,
        image_size=IMG_SIZE,
        dehaze_params=None,
        target_mode='residual'
    ):
        self.hazy_dir  = os.path.join(root_dir, 'hazy')
        self.trans_dir = os.path.join(root_dir, 'transmission')
        self.clean_dir = os.path.join(root_dir, 'clean')
        self.training  = training
        self.image_size = image_size
        self.dehaze_params = dehaze_params or {}
        self.target_mode = target_mode
        self.files     = sorted(
            f for f in os.listdir(self.hazy_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            and os.path.exists(os.path.join(self.trans_dir, f))
        )
        self.precomp_dir = os.path.join(root_dir, 'classical_trans')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        hazy = cv2.cvtColor(
            cv2.imread(os.path.join(self.hazy_dir, fname)),
            cv2.COLOR_BGR2RGB
        ).astype(np.float32) / 255.0

        gt_trans = cv2.imread(
            os.path.join(self.trans_dir, fname), cv2.IMREAD_GRAYSCALE
        ).astype(np.float32) / 255.0

        h, w = hazy.shape[:2]
        gt_trans = cv2.resize(gt_trans, (w, h), interpolation=cv2.INTER_LINEAR)

        classical_trans = None
        precomp_path = os.path.join(self.precomp_dir, fname)
        if os.path.exists(precomp_path):
            classical_trans = cv2.imread(precomp_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        clean = None
        clean_path = os.path.join(self.clean_dir, fname)
        if os.path.exists(clean_path):
            clean = cv2.cvtColor(
                cv2.imread(clean_path),
                cv2.COLOR_BGR2RGB
            ).astype(np.float32) / 255.0

        if clean is not None:
            if classical_trans is not None:
                hazy, gt_trans, clean, classical_trans = augment_aligned(
                    [hazy, gt_trans, clean, classical_trans], self.training, self.image_size
                )
            else:
                hazy, gt_trans, clean = augment_aligned(
                    [hazy, gt_trans, clean], self.training, self.image_size
                )
        else:
            if classical_trans is not None:
                hazy, gt_trans, classical_trans = augment_aligned(
                    [hazy, gt_trans, classical_trans], self.training, self.image_size
                )
            else:
                hazy, gt_trans = augment_pair(
                    hazy, gt_trans, self.training, self.image_size
                )

        if classical_trans is None:
            classical_trans, _ = compute_classical_transmission(hazy, self.dehaze_params)

        residual = np.clip(gt_trans - classical_trans, -1, 1)

        return to_tensor_pair(
            hazy,
            classical_trans,
            residual,
            target_mode=self.target_mode,
            gt_trans_np=gt_trans,
            clean_np=clean
        )


class RESIDEDataset(Dataset):
    """
    Loads RESIDE-ITS / OTS format (hazy/ and clear/ subdirs).
    Since ground-truth transmission is unavailable, the target is the
    DCP transmission residual estimated from the clear image reference.
    """

    def __init__(
        self,
        root_dir,
        training=True,
        image_size=IMG_SIZE,
        dehaze_params=None,
        target_mode='residual'
    ):
        self.hazy_dir  = os.path.join(root_dir, 'hazy')
        self.clear_dir = os.path.join(root_dir, 'clear')
        self.training  = training
        self.image_size = image_size
        self.dehaze_params = dehaze_params or {}
        self.target_mode = target_mode
        self.pairs     = []

        for fname in sorted(os.listdir(self.hazy_dir)):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            clear_id = fname.split('_')[0]
            for candidate in [f'{clear_id}.png', f'{clear_id}.jpg', fname]:
                path = os.path.join(self.clear_dir, candidate)
                if os.path.exists(path):
                    self.pairs.append((fname, candidate))
                    break

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        hazy_fname, clear_fname = self.pairs[idx]

        hazy  = cv2.cvtColor(cv2.imread(os.path.join(self.hazy_dir,  hazy_fname)),  cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        clear = cv2.cvtColor(cv2.imread(os.path.join(self.clear_dir, clear_fname)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        hazy, clear = augment_pair(hazy, clear, self.training, self.image_size)
        classical_trans, _ = compute_classical_transmission(hazy, self.dehaze_params)

        gt_dark  = get_dark_channel(clear)
        gt_A     = estimate_atmospheric_light(clear, gt_dark)
        gt_raw   = estimate_transmission(hazy, gt_A)
        gt_gray  = cv2.cvtColor((hazy * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gt_trans = guided_filter(gt_gray, gt_raw)

        residual = np.clip(gt_trans - classical_trans, -1, 1)
        return to_tensor_pair(
            hazy,
            classical_trans,
            residual,
            target_mode=self.target_mode,
            gt_trans_np=gt_trans,
            clean_np=clear
        )


class OHazeIHazeDataset(Dataset):
    """
    Loads O-HAZE / I-HAZE format: hazy/ and GT/ subdirs.
    """

    def __init__(
        self,
        root_dir,
        training=True,
        image_size=IMG_SIZE,
        dehaze_params=None,
        target_mode='residual'
    ):
        self.hazy_dir = os.path.join(root_dir, 'hazy')
        self.gt_dir   = os.path.join(root_dir, 'GT')
        self.training = training
        self.image_size = image_size
        self.dehaze_params = dehaze_params or {}
        self.target_mode = target_mode
        self.pairs    = []

        for fname in sorted(os.listdir(self.hazy_dir)):
            if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                continue
            gt_name = fname.replace('_hazy', '_GT').replace('_haze', '_GT')
            gt_path = os.path.join(self.gt_dir, gt_name)
            if not os.path.exists(gt_path):
                gt_path = os.path.join(self.gt_dir, fname)
            if os.path.exists(gt_path):
                self.pairs.append((fname, os.path.basename(gt_path)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        hazy_fname, gt_fname = self.pairs[idx]

        hazy = cv2.cvtColor(cv2.imread(os.path.join(self.hazy_dir, hazy_fname)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        gt   = cv2.cvtColor(cv2.imread(os.path.join(self.gt_dir,   gt_fname)),   cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        hazy, gt = augment_pair(hazy, gt, self.training, self.image_size)
        classical_trans, _ = compute_classical_transmission(hazy, self.dehaze_params)

        gt_dark  = get_dark_channel(hazy)
        gt_A     = estimate_atmospheric_light(gt, gt_dark)
        gt_raw   = estimate_transmission(hazy, gt_A)
        gt_gray  = cv2.cvtColor((hazy * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gt_trans = guided_filter(gt_gray, gt_raw)

        residual = np.clip(gt_trans - classical_trans, -1, 1)
        return to_tensor_pair(
            hazy,
            classical_trans,
            residual,
            target_mode=self.target_mode,
            gt_trans_np=gt_trans,
            clean_np=gt
        )


def get_dataset(
    dataset_type,
    root_dir,
    training=True,
    image_size=IMG_SIZE,
    dehaze_params=None,
    target_mode='residual'
):
    """Factory: dataset_type in {'synthetic', 'reside', 'ohaze', 'ihaze'}"""
    if dataset_type == 'synthetic':
        return SyntheticTransmissionDataset(
            root_dir,
            training,
            image_size=image_size,
            dehaze_params=dehaze_params,
            target_mode=target_mode
        )
    elif dataset_type == 'reside':
        return RESIDEDataset(
            root_dir,
            training,
            image_size=image_size,
            dehaze_params=dehaze_params,
            target_mode=target_mode
        )
    elif dataset_type in ('ohaze', 'ihaze'):
        return OHazeIHazeDataset(
            root_dir,
            training,
            image_size=image_size,
            dehaze_params=dehaze_params,
            target_mode=target_mode
        )
    else:
        raise ValueError(f'Unknown dataset_type: {dataset_type}')
