import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class PerceptualLoss(nn.Module):
    """
    Feature-matching loss using frozen VGG16 intermediate activations.
    Operates on relu1_2 and relu2_2 by default. Accepts single-channel
    inputs by repeating across the channel dimension before VGG normalization.
    """

    def __init__(self, layers=('relu1_2', 'relu2_2'), device=None):
        super().__init__()
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device

        layer_map = {'relu1_2': 3, 'relu2_2': 8, 'relu3_3': 15}
        features = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features

        self.slices = nn.ModuleList()
        prev = 0
        for name in layers:
            idx = layer_map[name]
            self.slices.append(nn.Sequential(*list(features.children())[prev:idx + 1]))
            prev = idx + 1

        for p in self.parameters():
            p.requires_grad = False
        self.to(device)

        self.register_buffer('vgg_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('vgg_std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _prepare(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.vgg_mean.to(x.device)) / self.vgg_std.to(x.device)

    def forward(self, pred, target):
        pred, target = self._prepare(pred), self._prepare(target)
        loss = 0.0
        for sl in self.slices:
            pred   = sl(pred)
            target = sl(target)
            loss  += F.mse_loss(pred, target.detach())
        return loss


class SSIMLoss(nn.Module):
    """Differentiable SSIM loss. Minimizing this maximizes structural similarity."""

    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.window_size = window_size
        self.register_buffer('window', self._gaussian_window(window_size, sigma))

    @staticmethod
    def _gaussian_window(size, sigma):
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window = g.unsqueeze(0) * g.unsqueeze(1)
        return window.unsqueeze(0).unsqueeze(0)

    def forward(self, pred, target):
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        w   = self.window.to(pred.device).expand(pred.shape[1], 1, -1, -1)
        pad = self.window_size // 2

        mu1 = F.conv2d(pred,   w, padding=pad, groups=pred.shape[1])
        mu2 = F.conv2d(target, w, padding=pad, groups=target.shape[1])

        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        s1  = F.conv2d(pred * pred,    w, padding=pad, groups=pred.shape[1]) - mu1_sq
        s2  = F.conv2d(target * target, w, padding=pad, groups=target.shape[1]) - mu2_sq
        s12 = F.conv2d(pred * target,  w, padding=pad, groups=pred.shape[1]) - mu1_mu2

        num = (2 * mu1_mu2 + C1) * (2 * s12 + C2)
        den = (mu1_sq + mu2_sq + C1) * (s1 + s2 + C2)
        return 1.0 - (num / (den + 1e-8)).mean()


class MSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.MSELoss()

    def forward(self, pred, target):
        return self.criterion(pred, target)


class CombinedLoss(nn.Module):
    """
    Weighted combination: L = alpha * MSE + beta * SSIM + gamma * Perceptual
    Default weights: alpha=0.5, beta=0.3, gamma=0.2
    """

    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2, device=None):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma
        self.mse_loss        = MSELoss()
        self.ssim_loss       = SSIMLoss()
        self.perceptual_loss = PerceptualLoss(device=device) if gamma > 0 else None

    def forward(self, pred, target, input_tensor=None):
        l_mse  = self.mse_loss(pred, target)
        l_ssim = self.ssim_loss(pred, target)
        l_perc = (
            self.perceptual_loss(pred, target)
            if self.perceptual_loss is not None
            else torch.zeros((), device=pred.device)
        )
        total  = self.alpha * l_mse + self.beta * l_ssim + self.gamma * l_perc
        return total, {
            'mse':        l_mse.item(),
            'ssim':       l_ssim.item(),
            'perceptual': l_perc.item(),
            'total':      total.item()
        }


class PhysicsAwareLoss(nn.Module):
    """
    Physics-aware loss for the dual-head model.

    The model predicts a residual transmission correction and a spatial
    atmosphere map. The loss keeps the transmission target, while also
    enforcing the atmospheric scattering equation:
        I = J * t + A * (1 - t)
    """

    def __init__(
        self,
        alpha=0.5,
        beta=0.3,
        gamma=0.2,
        image_delta=0.2,
        physics_delta=0.1,
        t_min=0.1,
        device=None
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.image_delta = image_delta
        self.physics_delta = physics_delta
        self.t_min = t_min
        self.mse_loss = MSELoss()
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIMLoss()
        self.perceptual_loss = PerceptualLoss(device=device) if gamma > 0 else None

    @staticmethod
    def _as_prediction_dict(pred):
        if isinstance(pred, dict):
            return pred
        return {'transmission_residual': pred}

    def forward(self, pred, target, input_tensor=None):
        pred = self._as_prediction_dict(pred)
        residual_pred = pred['transmission_residual']

        if isinstance(target, dict):
            residual_target = target['residual']
            transmission_target = target.get('transmission')
            clean = target.get('clean')
        else:
            residual_target = target
            transmission_target = None
            clean = None

        if input_tensor is not None:
            hazy = input_tensor[:, :3]
            classical_t = input_tensor[:, 3:4]
        else:
            hazy = None
            classical_t = target.get('classical_transmission') if isinstance(target, dict) else None

        l_mse = self.mse_loss(residual_pred, residual_target)

        if classical_t is not None:
            transmission_pred = torch.clamp(classical_t + residual_pred, 0.0, 1.0)
        else:
            transmission_pred = torch.clamp(residual_pred, 0.0, 1.0)

        if transmission_target is None:
            transmission_target = torch.clamp(
                classical_t + residual_target,
                0.0,
                1.0
            ) if classical_t is not None else residual_target

        l_ssim = self.ssim_loss(transmission_pred, transmission_target)
        l_perc = (
            self.perceptual_loss(transmission_pred, transmission_target)
            if self.perceptual_loss is not None
            else torch.zeros((), device=residual_pred.device)
        )
        total = self.alpha * l_mse + self.beta * l_ssim + self.gamma * l_perc

        l_image = torch.zeros((), device=residual_pred.device)
        l_physics = torch.zeros((), device=residual_pred.device)

        if clean is not None and hazy is not None and 'atmosphere' in pred:
            A = pred['atmosphere']
            t = torch.clamp(transmission_pred, self.t_min, 1.0)
            recovered = torch.clamp((hazy - A) / t + A, 0.0, 1.0)
            reconstructed_hazy = clean * t + A * (1.0 - t)

            l_image = self.l1_loss(recovered, clean)
            l_physics = self.l1_loss(reconstructed_hazy, hazy)
            total = total + self.image_delta * l_image + self.physics_delta * l_physics

        return total, {
            'mse': l_mse.item(),
            'ssim': l_ssim.item(),
            'perceptual': l_perc.item(),
            'image': l_image.item(),
            'physics': l_physics.item(),
            'total': total.item()
        }
