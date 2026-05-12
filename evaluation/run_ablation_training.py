import os
import sys
import yaml
import numpy as np
import torch
import random
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from models.cnn_refiner.model import TransmissionRefiner
from models.cnn_refiner.dataset import get_dataset
from models.cnn_refiner.losses import CombinedLoss, MSELoss, SSIMLoss


def load_config(path='configs/config.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def require_cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA GPU is required for ablation training. '
            'This project is configured to train on the RTX 4060 GPU only.'
        )
    torch.cuda.set_device(0)
    return torch.device('cuda:0')


class NoPerceptualLoss(torch.nn.Module):
    """MSE + SSIM combined loss without the perceptual (VGG) term."""
    def __init__(self, alpha=0.5, beta=0.5):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.mse   = MSELoss()
        self.ssim  = SSIMLoss()

    def forward(self, pred, target):
        l_mse  = self.mse(pred, target)
        l_ssim = self.ssim(pred, target)
        total  = self.alpha * l_mse + self.beta * l_ssim
        return total, {'mse': l_mse.item(), 'ssim': l_ssim.item(),
                       'perceptual': 0.0, 'total': total.item()}


def train_single_ablation(cfg, n_res_bottleneck, loss_fn, checkpoint_name, epochs=60, device=None):
    if device is None:
        device = require_cuda_device()

    seed         = cfg['experiment']['seed']
    train_split  = cfg['data']['train_split']
    image_size   = cfg['data'].get('image_size', 256)
    dehaze_cfg   = cfg.get('dehaze', {})
    dataset_type = cfg['cnn'].get('dataset_type', 'synthetic')
    data_root    = cfg['cnn'].get('data_root', 'data/synthetic')
    batch_size   = cfg['cnn']['batch_size']
    lr           = cfg['cnn']['learning_rate']

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    full_ds = get_dataset(
        dataset_type,
        data_root,
        training=True,
        image_size=image_size,
        dehaze_params=dehaze_cfg,
        target_mode='residual'
    )
    val_ds = get_dataset(
        dataset_type,
        data_root,
        training=False,
        image_size=image_size,
        dehaze_params=dehaze_cfg,
        target_mode='residual'
    )
    if len(full_ds) != len(val_ds):
        raise RuntimeError('Train and validation dataset views must have the same length.')

    n_train = int(train_split * len(full_ds))
    indices = torch.randperm(len(full_ds), generator=torch.Generator().manual_seed(seed)).tolist()
    train_ds = Subset(full_ds, indices[:n_train])
    val_split = Subset(val_ds, indices[n_train:])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_split,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    model = TransmissionRefiner(
        n_residual_encoder=2,
        n_residual_bottleneck=n_res_bottleneck,
        n_residual_decoder=2
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = loss_fn.to(device) if hasattr(loss_fn, 'to') else loss_fn

    save_path     = f'models/cnn_refiner/checkpoints/{checkpoint_name}'
    best_val_loss = float('inf')

    print(f'\n{"="*55}')
    print(f'  {checkpoint_name}  ({epochs} epochs, {n_res_bottleneck} res blocks)')
    print(f'  train={len(train_ds)}  val={len(val_split)}')
    print(f'{"="*55}')

    for epoch in range(1, epochs + 1):
        model.train()
        for inp, tgt in train_loader:
            inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            loss, _ = criterion(model(inp), tgt)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for inp, tgt in val_loader:
                loss, _ = criterion(model(inp.to(device, non_blocking=True)), tgt.to(device, non_blocking=True))
                val_losses.append(loss.item())
        val_loss = float(np.mean(val_losses))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                        'val_loss': best_val_loss}, save_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f'  Epoch [{epoch:3d}/{epochs}]  val={val_loss:.5f}  best={best_val_loss:.5f}')

    print(f'  Saved → {save_path}')
    return save_path


def main():
    cfg = load_config('configs/config.yaml')
    os.makedirs('models/cnn_refiner/checkpoints', exist_ok=True)
    device = require_cuda_device()
    print(f'Device: {device}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')

    alpha = cfg['cnn'].get('loss_alpha', 0.5)
    beta  = cfg['cnn'].get('loss_beta',  0.3)
    gamma = cfg['cnn'].get('loss_gamma', 0.2)

    variants = [
        {
            'name':      'ablation_no_perc.pth',
            'n_res_bot': 4,
            'loss':      NoPerceptualLoss(alpha=alpha / (alpha + beta), beta=beta / (alpha + beta)),
        },
        {
            'name':      'ablation_no_dcp.pth',
            'n_res_bot': 4,
            'loss':      CombinedLoss(alpha=alpha, beta=beta, gamma=gamma, device=device),
        },
        {
            'name':      'ablation_resblk2.pth',
            'n_res_bot': 2,
            'loss':      CombinedLoss(alpha=alpha, beta=beta, gamma=gamma, device=device),
        },
        {
            'name':      'ablation_resblk6.pth',
            'n_res_bot': 6,
            'loss':      CombinedLoss(alpha=alpha, beta=beta, gamma=gamma, device=device),
        },
    ]

    epochs = min(cfg['cnn']['epochs'], 60)
    for v in variants:
        train_single_ablation(cfg, v['n_res_bot'], v['loss'], v['name'], epochs, device)

    print('\nAll ablation checkpoints trained.')
    print('Run: python evaluation/ablation_study.py')


if __name__ == '__main__':
    main()
