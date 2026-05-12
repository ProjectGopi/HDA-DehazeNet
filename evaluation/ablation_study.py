import os
import sys
import cv2
import json
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from models.classical.dark_channel import get_dark_channel
from models.classical.atmospheric_light import estimate_atmospheric_light
from models.classical.transmission import estimate_transmission
from models.classical.guided_filter import guided_filter
from models.classical.radiance import recover_radiance
from models.cnn_refiner.model import TransmissionRefiner
from evaluation.metrics import compute_metrics


def run_hybrid(hazy, model, device, use_dcp_init=True):
    model.eval()
    with torch.no_grad():
        dark = get_dark_channel(hazy)
        A    = estimate_atmospheric_light(hazy, dark)

        if use_dcp_init:
            raw_t = estimate_transmission(hazy, A)
            gray  = cv2.cvtColor((hazy * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            classical_t = guided_filter(gray, raw_t)
        else:
            classical_t = np.ones(hazy.shape[:2], dtype=np.float32) * 0.5

        hazy_t = torch.from_numpy(hazy).permute(2, 0, 1).float()
        cls_t  = torch.from_numpy(classical_t).unsqueeze(0).float()
        inp    = torch.cat([hazy_t, cls_t], dim=0).unsqueeze(0).to(device)
        pred = model(inp)

        if isinstance(pred, dict):
            residual = pred['transmission_residual'].squeeze().cpu().numpy()
            if 'atmosphere' in pred:
                A_pred = pred['atmosphere'].squeeze(0).permute(1, 2, 0).cpu().numpy()
                if A_pred.shape[:2] != classical_t.shape:
                    A_pred = cv2.resize(A_pred, (classical_t.shape[1], classical_t.shape[0]))
                A = np.clip(A_pred, 0, 1)
        else:
            residual = pred.squeeze().cpu().numpy()

        if residual.shape != classical_t.shape:
            residual = cv2.resize(residual, (classical_t.shape[1], classical_t.shape[0]))

        refined_t = np.clip(classical_t + residual, 0, 1)
    return recover_radiance(hazy, refined_t, A)


def load_model(n_res_bottleneck, checkpoint, device, strict=True):
    output_mode = 'residual'
    use_attention = False
    state = None
    ckpt_exists = checkpoint and os.path.exists(checkpoint)

    if ckpt_exists:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        state = ckpt.get('state_dict', ckpt)
        if any(k.startswith('transmission_head.') for k in state):
            output_mode = 'physics_dual'
        if any('.attention.' in k for k in state):
            use_attention = True

    model = TransmissionRefiner(
        n_residual_encoder=2,
        n_residual_bottleneck=n_res_bottleneck,
        n_residual_decoder=2,
        output_mode=output_mode,
        use_attention=use_attention
    ).to(device)

    if ckpt_exists:
        if strict:
            model.load_state_dict(state)
        else:
            model_dict = model.state_dict()
            filtered   = {k: v for k, v in state.items()
                          if k in model_dict and model_dict[k].shape == v.shape}
            model_dict.update(filtered)
            model.load_state_dict(model_dict, strict=False)
            print(f'  Partial load: {len(filtered)}/{len(model_dict)} layers.')
        print(f'  Loaded: {os.path.basename(checkpoint)}')
    else:
        print(f'  WARNING: {checkpoint} not found — using random weights (invalid for ablation).')

    return model, device


# Each config requires its own trained checkpoint — run run_ablation_training.py first.
ABLATION_CONFIGS = [
    {
        'name':       'Full Model',
        'n_res_bot':  4,
        'use_dcp':    True,
        'checkpoint': 'models/cnn_refiner/checkpoints/best_model.pth',
    },
    {
        'name':       'No Perceptual Loss',
        'n_res_bot':  4,
        'use_dcp':    True,
        'checkpoint': 'models/cnn_refiner/checkpoints/ablation_no_perc.pth',
    },
    {
        'name':       'No DCP Init',
        'n_res_bot':  4,
        'use_dcp':    False,
        'checkpoint': 'models/cnn_refiner/checkpoints/ablation_no_dcp.pth',
    },
    {
        'name':       '2 Res Blocks',
        'n_res_bot':  2,
        'use_dcp':    True,
        'checkpoint': 'models/cnn_refiner/checkpoints/ablation_resblk2.pth',
    },
    {
        'name':       '6 Res Blocks',
        'n_res_bot':  6,
        'use_dcp':    True,
        'checkpoint': 'models/cnn_refiner/checkpoints/ablation_resblk6.pth',
    },
]


def run_ablation(data_dir='data/synthetic', n_images=20):
    os.makedirs('results/metrics', exist_ok=True)
    os.makedirs('results/plots',   exist_ok=True)

    clean_dir = os.path.join(data_dir, 'clean')
    hazy_dir  = os.path.join(data_dir, 'hazy')
    files     = sorted(f for f in os.listdir(hazy_dir) if f.endswith(('.png', '.jpg')))[:n_images]

    if not files:
        print('No synthetic data found. Run data/generate_synthetic.py first.')
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ablation_metrics = {cfg['name']: [] for cfg in ABLATION_CONFIGS}

    for cfg in ABLATION_CONFIGS:
        print(f'\n{cfg["name"]}')
        ckpt_exists = cfg['checkpoint'] and os.path.exists(cfg['checkpoint'])
        model, device = load_model(cfg['n_res_bot'], cfg['checkpoint'], device, strict=ckpt_exists)

        for fname in files:
            hazy  = cv2.imread(os.path.join(hazy_dir,  fname))
            clean = cv2.imread(os.path.join(clean_dir, fname))
            if hazy is None or clean is None:
                continue
            hazy  = cv2.cvtColor(hazy,  cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            result = run_hybrid(hazy, model, device, use_dcp_init=cfg['use_dcp'])
            ablation_metrics[cfg['name']].append(
                compute_metrics(clean, result, include_brisque=False, include_lpips=False)
            )

    avg = {
        name: {k: float(np.mean([d[k] for d in mlist])) for k in mlist[0]}
        for name, mlist in ablation_metrics.items() if mlist
    }

    print('\n' + '=' * 50)
    print(f'{"Config":<22} {"PSNR":>8} {"SSIM":>8} {"MSE":>10}')
    print('-' * 50)
    for name, m in avg.items():
        print(f'{name:<22} {m["psnr"]:>8.3f} {m["ssim"]:>8.4f} {m["mse"]:>10.6f}')
    print('=' * 50)

    with open('results/metrics/ablation_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Configuration', 'PSNR', 'SSIM', 'MSE'])
        for name, m in avg.items():
            writer.writerow([name, m['psnr'], m['ssim'], m['mse']])

    with open('results/metrics/ablation_results.json', 'w') as f:
        json.dump(avg, f, indent=2)

    names     = list(avg.keys())
    psnr_vals = [avg[n]['psnr'] for n in names]
    ssim_vals = [avg[n]['ssim'] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#2196F3' if 'Full' in n else '#9E9E9E' for n in names]

    for ax, vals, label in [(ax1, psnr_vals, 'PSNR (dB)'), (ax2, ssim_vals, 'SSIM')]:
        bars = ax.bar(names, vals, color=colors)
        ax.set_ylabel(label)
        ax.set_title(f'Ablation: {label}', fontweight='bold')
        ax.tick_params(axis='x', rotation=20)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.005,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    plt.suptitle('Ablation Study — Component Contribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/plots/ablation_bar.png', dpi=150)
    plt.close()
    print('Ablation results saved.')
    return avg


if __name__ == '__main__':
    run_ablation()
