import os
import sys
import json
import time
import yaml
import torch
import numpy as np
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

_NUM_WORKERS = 0 if sys.platform.startswith('win') else 4

from models.cnn_refiner.model import TransmissionRefiner
from models.cnn_refiner.dataset import get_dataset
from models.cnn_refiner.losses import CombinedLoss, PhysicsAwareLoss


def load_config(path='configs/config.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def save_loss_curve(train_losses, val_losses, save_path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, label='Train')
    plt.plot(epochs, val_losses, label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'Loss curve saved to {save_path}')


def save_component_curves(history, save_path):
    component_keys = [
        k.replace('train_', '')
        for k in history
        if k.startswith('train_') and k != 'train_total'
    ]
    component_keys = [k for k in component_keys if f'val_{k}' in history]
    if not component_keys:
        return

    epochs = range(1, len(history[f'train_{component_keys[0]}']) + 1)
    fig, axes = plt.subplots(1, len(component_keys), figsize=(5 * len(component_keys), 4))
    if len(component_keys) == 1:
        axes = [axes]

    for ax, key in zip(axes, component_keys):
        ax.plot(epochs, history[f'train_{key}'], label='Train')
        ax.plot(epochs, history[f'val_{key}'], label='Val')
        ax.set_title(key.replace('_', ' ').title())
        ax.set_xlabel('Epoch')
        ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'Component curves saved to {save_path}')


def require_cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA GPU is required for training. '
            'This project is configured to train on the RTX 4060 GPU only.'
        )
    torch.cuda.set_device(0)
    return torch.device('cuda:0')


def move_target_to_device(target, device):
    if isinstance(target, dict):
        return {k: v.to(device, non_blocking=True) for k, v in target.items()}
    return target.to(device, non_blocking=True)


def run_epoch(model, loader, criterion, optimizer, device, is_train=True, scaler=None, use_amp=False):
    model.train() if is_train else model.eval()
    totals = {}
    n = 0

    with torch.set_grad_enabled(is_train):
        for inp, tgt in loader:
            inp = inp.to(device, non_blocking=True)
            tgt = move_target_to_device(tgt, device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == 'cuda')):
                pred = model(inp)
                
            if use_amp and device.type == 'cuda':
                if isinstance(pred, dict):
                    pred = {k: v.float() for k, v in pred.items()}
                else:
                    pred = pred.float()

            loss, components = criterion(pred, tgt, inp)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

            for k, v in components.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1

    return {k: v / n for k, v in totals.items()}


def train_model(config_path='configs/config.yaml'):
    cfg = load_config(config_path)

    seed = cfg['experiment']['seed']
    train_split = cfg['data']['train_split']
    image_size = cfg['data'].get('image_size', 256)
    dehaze_cfg = cfg.get('dehaze', {})
    dataset_type = cfg['cnn'].get('dataset_type', 'synthetic')
    data_root = cfg['cnn'].get('data_root', 'data/synthetic')
    epochs = cfg['cnn']['epochs']
    batch_size = cfg['cnn']['batch_size']
    lr = cfg['cnn']['learning_rate']
    alpha = cfg['cnn'].get('loss_alpha', 0.5)
    beta_w = cfg['cnn'].get('loss_beta', 0.3)
    gamma = cfg['cnn'].get('loss_gamma', 0.2)
    n_res_enc = cfg['cnn'].get('n_residual_encoder', 2)
    n_res_bot = cfg['cnn'].get('n_residual_bottleneck', 4)
    n_res_dec = cfg['cnn'].get('n_residual_decoder', 2)
    output_mode = cfg['cnn'].get('output_mode', 'residual')
    use_attention = cfg['cnn'].get('use_attention', False)
    use_amp = cfg['cnn'].get('mixed_precision', True)
    target_mode = 'physics' if output_mode == 'physics_dual' else 'residual'

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if cfg['cnn'].get('require_cuda', True):
        device = require_cuda_device()
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print(f'Device: {device}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    os.makedirs('models/cnn_refiner/checkpoints', exist_ok=True)
    os.makedirs('results/plots', exist_ok=True)
    os.makedirs('results/metrics', exist_ok=True)

    full_dataset = get_dataset(
        dataset_type,
        data_root,
        training=True,
        image_size=image_size,
        dehaze_params=dehaze_cfg,
        target_mode=target_mode
    )
    val_dataset = get_dataset(
        dataset_type,
        data_root,
        training=False,
        image_size=image_size,
        dehaze_params=dehaze_cfg,
        target_mode=target_mode
    )
    if len(full_dataset) != len(val_dataset):
        raise RuntimeError('Train and validation dataset views must have the same length.')

    n_train = int(train_split * len(full_dataset))
    indices = torch.randperm(len(full_dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    train_ds = Subset(full_dataset, train_indices)
    val_ds = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=_NUM_WORKERS,
        pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=_NUM_WORKERS,
        pin_memory=(device.type == 'cuda')
    )

    print(f'Train: {len(train_ds)}  Val: {len(val_ds)}')
    print(f'Output mode: {output_mode}  Attention: {use_attention}  AMP: {use_amp}')

    model = TransmissionRefiner(
        n_residual_encoder=n_res_enc,
        n_residual_bottleneck=n_res_bot,
        n_residual_decoder=n_res_dec,
        output_mode=output_mode,
        use_attention=use_attention
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'Parameters: {total_params:,}')

    if output_mode == 'physics_dual':
        criterion = PhysicsAwareLoss(
            alpha=alpha,
            beta=beta_w,
            gamma=gamma,
            image_delta=cfg['cnn'].get('loss_image_delta', 0.2),
            physics_delta=cfg['cnn'].get('loss_physics_delta', 0.1),
            t_min=dehaze_cfg.get('t_min', 0.1),
            device=device
        )
    else:
        criterion = CombinedLoss(alpha=alpha, beta=beta_w, gamma=gamma, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and device.type == 'cuda'))

    best_val_loss = float('inf')
    history = {}

    print(f'\nStarting training for {epochs} epochs...\n{"=" * 50}')

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_m = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            is_train=True,
            scaler=scaler,
            use_amp=(use_amp and device.type == 'cuda')
        )
        val_m = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            is_train=False,
            scaler=None,
            use_amp=(use_amp and device.type == 'cuda')
        )
        scheduler.step()

        for k in sorted(set(train_m) | set(val_m)):
            history.setdefault(f'train_{k}', [])
            history.setdefault(f'val_{k}', [])
            history[f'train_{k}'].append(train_m[k])
            history[f'val_{k}'].append(val_m[k])

        print(
            f'Epoch [{epoch:3d}/{epochs}]  '
            f'train={train_m["total"]:.5f}  val={val_m["total"]:.5f}  '
            f'lr={scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.1f}s'
        )

        if val_m['total'] < best_val_loss:
            best_val_loss = val_m['total']
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'val_loss': best_val_loss,
                'output_mode': output_mode,
                'use_attention': use_attention,
                'config': cfg
            }, 'models/cnn_refiner/checkpoints/best_model.pth')
            print(f'  Best model saved (val={best_val_loss:.5f})')

        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'history': history,
                'output_mode': output_mode,
                'use_attention': use_attention,
                'config': cfg
            }, f'models/cnn_refiner/checkpoints/epoch_{epoch}.pth')

    print(f'\n{"=" * 50}\nTraining complete. Best val: {best_val_loss:.5f}')

    with open('results/metrics/training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    save_loss_curve(history['train_total'], history['val_total'], 'results/plots/loss_curve.png')
    save_component_curves(history, 'results/plots/component_losses.png')

    with open('results/metrics/model_info.json', 'w') as f:
        json.dump({
            'total_parameters': total_params,
            'device': str(device),
            'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
            'output_mode': output_mode,
            'use_attention': use_attention,
            'mixed_precision': use_amp
        }, f, indent=2)

    return model, history


if __name__ == '__main__':
    train_model('configs/config.yaml')
