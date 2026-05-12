import os
import sys
import cv2
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from models.classical.dark_channel import get_dark_channel
from models.classical.atmospheric_light import estimate_atmospheric_light
from models.classical.transmission import estimate_transmission
from models.classical.guided_filter import guided_filter
from models.classical.radiance import recover_radiance
from models.cnn_refiner.inference import CNNRefiner
from evaluation.metrics import compute_metrics


def load_config(path='configs/config.yaml'):
    if not os.path.exists(path):
        return {}
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def dcp_dehaze(hazy, dehaze_params=None):
    dehaze_params = dehaze_params or {}
    dark = get_dark_channel(hazy)
    A    = estimate_atmospheric_light(hazy, dark)
    raw  = estimate_transmission(
        hazy,
        A,
        omega=dehaze_params.get('omega', 0.95),
        patch_size=dehaze_params.get('patch_size', 15)
    )
    gray = cv2.cvtColor((hazy * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    t    = guided_filter(
        gray,
        raw,
        r=dehaze_params.get('guided_radius', 40),
        eps=dehaze_params.get('guided_eps', 1e-3)
    )
    return recover_radiance(hazy, t, A)


def dcp_no_gf_dehaze(hazy):
    """DCP without Guided Filter — simplified DCP variant (not DehazeNet)."""
    dark = get_dark_channel(hazy)
    A    = estimate_atmospheric_light(hazy, dark)
    t    = np.clip(estimate_transmission(hazy, A), 0.1, 1.0)
    return recover_radiance(hazy, t, A)


def linear_enhance_dehaze(hazy):
    """Global luminance scaling baseline (not AOD-Net)."""
    A_est    = np.mean(hazy.reshape(-1, 3), axis=0).clip(0.5, 1.0)
    enhanced = (hazy - A_est) / np.maximum(0.1, 1.0 - A_est) * 0.9 + 0.05
    return np.clip(enhanced, 0, 1)


def hybrid_dehaze(hazy, refiner):
    t_refined, A = refiner.refine(hazy)
    return recover_radiance(hazy, t_refined, A)


def save_visual_grid(hazy, results_dict, clean, save_path):
    methods = ['Hazy (Input)', 'Ground Truth'] + list(results_dict.keys())
    images  = [hazy, clean] + list(results_dict.values())
    fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4))
    for ax, img, title in zip(axes, images, methods):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    plt.suptitle('Dehazing Method Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_bar_chart(comparison_data, save_dir):
    methods    = list(comparison_data.keys())
    psnr_vals  = [comparison_data[m]['psnr'] for m in methods]
    ssim_vals  = [comparison_data[m]['ssim'] for m in methods]
    mse_vals   = [comparison_data[m]['mse']  for m in methods]
    brisque_vals = [comparison_data[m].get('brisque', None) for m in methods]
    lpips_vals   = [comparison_data[m].get('lpips',   None) for m in methods]

    plot_cols = [
        (psnr_vals, 'PSNR (dB) ↑', '{:.2f}'),
        (ssim_vals, 'SSIM ↑',       '{:.4f}'),
        (mse_vals,  'MSE ↓',        '{:.5f}'),
    ]
    if all(v is not None for v in brisque_vals):
        plot_cols.append((brisque_vals, 'BRISQUE ↓', '{:.3f}'))
    if all(v is not None for v in lpips_vals):
        plot_cols.append((lpips_vals,   'LPIPS ↓',   '{:.4f}'))

    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
    fig, axes = plt.subplots(1, len(plot_cols), figsize=(5 * len(plot_cols), 5))
    if len(plot_cols) == 1:
        axes = [axes]

    for ax, (vals, label, fmt) in zip(axes, plot_cols):
        bars = ax.bar(methods, vals, color=colors[:len(methods)])
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.tick_params(axis='x', rotation=20)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    fmt.format(v), ha='center', va='bottom', fontsize=8)

    plt.suptitle('Quantitative Comparison of Dehazing Methods', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison_bar.png'), dpi=150)
    plt.close()
    print('Bar chart saved.')


def run_comparison(data_dir='data/synthetic', n_images=20):
    cfg = load_config()
    dehaze_params = cfg.get('dehaze', {}) if isinstance(cfg, dict) else {}
    clean_dir = os.path.join(data_dir, 'clean')
    hazy_dir  = os.path.join(data_dir, 'hazy')

    os.makedirs('results/plots',   exist_ok=True)
    os.makedirs('results/metrics', exist_ok=True)

    files = sorted(f for f in os.listdir(hazy_dir) if f.endswith(('.png', '.jpg')))
    if n_images is not None:
        files = files[:n_images]

    if not files:
        print('No images found. Generate synthetic data first.')
        return

    ckpt    = 'models/cnn_refiner/checkpoints/best_model.pth'
    refiner = None
    if os.path.exists(ckpt):
        refiner = CNNRefiner(ckpt, dehaze_params=dehaze_params)
        print('Loaded trained CNN refiner.')
    else:
        print('WARNING: No checkpoint found — Hybrid-CNN unavailable.')

    method_names  = ['DCP', 'DCP-NoGF', 'LinearEnhance', 'Hybrid-CNN']
    method_metrics = {m: [] for m in method_names}
    results_per_image = []
    first_vis_done = False

    for fname in files:
        hazy  = cv2.imread(os.path.join(hazy_dir,  fname))
        clean = cv2.imread(os.path.join(clean_dir, fname))
        if hazy is None or clean is None:
            continue

        hazy  = cv2.cvtColor(hazy,  cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        outputs = {
            'DCP':           dcp_dehaze(hazy, dehaze_params),
            'DCP-NoGF':      dcp_no_gf_dehaze(hazy),
            'LinearEnhance': linear_enhance_dehaze(hazy),
        }
        if refiner:
            outputs['Hybrid-CNN'] = hybrid_dehaze(hazy, refiner)

        row = {'file': fname}
        for mname, output in outputs.items():
            m = compute_metrics(clean, output, include_brisque=True, include_lpips=True)
            method_metrics[mname].append(m)
            for k, v in m.items():
                row[f'{mname}_{k}'] = v
        results_per_image.append(row)

        if not first_vis_done:
            save_visual_grid(hazy, outputs, clean, 'results/plots/visual_comparison_grid.png')
            first_vis_done = True
            print('Visual comparison grid saved.')

    avg_metrics = {}
    for mname, mlist in method_metrics.items():
        if mlist:
            avg_metrics[mname] = {k: float(np.mean([d[k] for d in mlist])) for k in mlist[0]}

    has_brisque = all('brisque' in avg_metrics.get(m, {}) for m in avg_metrics)
    has_lpips   = all('lpips'   in avg_metrics.get(m, {}) for m in avg_metrics)

    header = f'{"Method":<18} {"PSNR":>8} {"SSIM":>8} {"MSE":>10}'
    if has_brisque: header += f' {"BRISQUE":>8}'
    if has_lpips:   header += f' {"LPIPS":>8}'
    print('\n' + '=' * len(header))
    print(header)
    print('-' * len(header))
    for mname, metrics in avg_metrics.items():
        row_str = (f'{mname:<18} {metrics.get("psnr",0):>8.3f} '
                   f'{metrics.get("ssim",0):>8.4f} {metrics.get("mse",0):>10.6f}')
        if has_brisque: row_str += f' {metrics.get("brisque",0):>8.3f}'
        if has_lpips:   row_str += f' {metrics.get("lpips",0):>8.4f}'
        print(row_str)
    print('=' * len(header))

    if results_per_image:
        fieldnames = list(results_per_image[0].keys())
        with open('results/metrics/comparison_table.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results_per_image)
        print('Per-image CSV saved.')

    with open('results/metrics/comparison_averages.json', 'w') as f:
        json.dump(avg_metrics, f, indent=2)

    save_bar_chart(avg_metrics, 'results/plots')
    return avg_metrics


if __name__ == '__main__':
    run_comparison()
