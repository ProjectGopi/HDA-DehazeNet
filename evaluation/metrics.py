import cv2
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

_piq      = None
_lpips_fn = None


def _get_piq():
    global _piq
    if _piq is None:
        try:
            import piq
            _piq = piq
        except ImportError:
            _piq = False
    return _piq if _piq is not False else None


def _get_lpips():
    global _lpips_fn
    if _lpips_fn is None:
        try:
            import lpips
            _lpips_fn = lpips.LPIPS(net='alex', verbose=False)
            _lpips_fn.eval()
        except ImportError:
            _lpips_fn = False
    return _lpips_fn if _lpips_fn is not False else None


def compute_psnr(img_ref, img_est):
    return psnr_fn(img_ref, img_est, data_range=1.0)


def compute_ssim(img_ref, img_est):
    return ssim_fn(img_ref, img_est, channel_axis=2, data_range=1.0)


def compute_mse(img_ref, img_est):
    return float(np.mean((img_ref - img_est) ** 2))


def compute_brisque(image):
    """
    No-reference BRISQUE quality metric via piq.
    Mittal et al., 'No-Reference IQA in the Spatial Domain', TIP 2012.
    Lower is better (typical range 0-100).
    """
    piq = _get_piq()
    if piq is None:
        return None
    import torch
    img = np.clip(image, 0.0, 1.0).astype(np.float32)
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        try:
            score = piq.brisque(tensor, data_range=1.0)
        except Exception:
            return None
    return float(score.item())


def compute_niqe(image):
    """
    No-reference NIQE quality metric via piq.
    Lower is better. Returns None if piq does not provide NIQE for the input.
    """
    piq = _get_piq()
    if piq is None or not hasattr(piq, 'niqe'):
        return None
    import torch
    img = np.clip(image, 0.0, 1.0).astype(np.float32)
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        try:
            score = piq.niqe(tensor, data_range=1.0)
        except Exception:
            return None
    return float(score.item())


def compute_lpips(img_ref, img_est):
    """
    Perceptual similarity via LPIPS (AlexNet backbone).
    Zhang et al., 'The Unreasonable Effectiveness of Deep Features...', CVPR 2018.
    Lower means more perceptually similar to the reference.
    """
    lpips_fn = _get_lpips()
    if lpips_fn is None:
        return None
    import torch
    def to_tensor(img):
        t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
        return t * 2.0 - 1.0
    with torch.no_grad():
        score = lpips_fn(to_tensor(img_ref), to_tensor(img_est))
    return float(score.item())


def compute_metrics(
    img_ref,
    img_est,
    include_brisque=True,
    include_lpips=True,
    include_niqe=False
):
    metrics = {
        'psnr': compute_psnr(img_ref, img_est),
        'ssim': compute_ssim(img_ref, img_est),
        'mse':  compute_mse(img_ref, img_est),
    }
    if include_brisque:
        v = compute_brisque(img_est)
        if v is not None:
            metrics['brisque'] = v
    if include_lpips:
        v = compute_lpips(img_ref, img_est)
        if v is not None:
            metrics['lpips'] = v
    if include_niqe:
        v = compute_niqe(img_est)
        if v is not None:
            metrics['niqe'] = v
    return metrics


def evaluate_pair(clean_path, estimated_path, include_brisque=True, include_lpips=True, include_niqe=False):
    clean = cv2.cvtColor(cv2.imread(clean_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    est   = cv2.cvtColor(cv2.imread(estimated_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return compute_metrics(
        clean,
        est,
        include_brisque=include_brisque,
        include_lpips=include_lpips,
        include_niqe=include_niqe
    )


def print_metrics(metrics, prefix=''):
    print(f'{prefix}PSNR:    {metrics.get("psnr",    "N/A"):.4f} dB')
    print(f'{prefix}SSIM:    {metrics.get("ssim",    "N/A"):.4f}')
    print(f'{prefix}MSE:     {metrics.get("mse",     "N/A"):.6f}')
    if 'brisque' in metrics:
        print(f'{prefix}BRISQUE: {metrics.get("brisque","N/A"):.4f}  (lower = better)')
    if 'lpips' in metrics:
        print(f'{prefix}LPIPS:   {metrics.get("lpips",  "N/A"):.4f}  (lower = better)')
    if 'niqe' in metrics:
        print(f'{prefix}NIQE:    {metrics.get("niqe",   "N/A"):.4f}  (lower = better)')


if __name__ == '__main__':
    import json
    clean_dir     = 'data/synthetic/clean'
    classical_dir = 'results/images/classical'
    hybrid_dir    = 'results/images/hybrid'

    if not all(os.path.isdir(d) for d in [clean_dir, classical_dir, hybrid_dir]):
        print('Run main.py first to generate result images.')
        exit(1)

    files = sorted(f for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg')))
    classical_all, hybrid_all = [], []

    for fname in files:
        c  = os.path.join(clean_dir, fname)
        cl = os.path.join(classical_dir, fname)
        h  = os.path.join(hybrid_dir, fname)
        if os.path.exists(cl) and os.path.exists(h):
            classical_all.append(evaluate_pair(c, cl))
            hybrid_all.append(evaluate_pair(c, h))

    def mean_metrics(lst):
        return {k: float(np.mean([d[k] for d in lst])) for k in lst[0]}

    print('\n--- Classical DCP ---')
    print_metrics(mean_metrics(classical_all))
    print('\n--- Hybrid CNN ---')
    print_metrics(mean_metrics(hybrid_all))
