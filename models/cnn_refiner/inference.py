"""
Inference wrapper for the trained U-Net TransmissionRefiner.
"""

import torch
import cv2
import numpy as np

from models.cnn_refiner.model import TransmissionRefiner
from models.classical.dark_channel import get_dark_channel
from models.classical.atmospheric_light import estimate_atmospheric_light
from models.classical.transmission import estimate_transmission
from models.classical.guided_filter import guided_filter


class CNNRefiner:

    def __init__(
        self,
        model_path,
        n_residual_encoder=2,
        n_residual_bottleneck=4,
        n_residual_decoder=2,
        output_mode=None,
        use_attention=None,
        dehaze_params=None
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
            ckpt_cfg = ckpt.get('config', {})
        else:
            state_dict = ckpt
            ckpt_cfg = {}

        cfg_cnn = ckpt_cfg.get('cnn', {}) if isinstance(ckpt_cfg, dict) else {}
        cfg_dehaze = ckpt_cfg.get('dehaze', {}) if isinstance(ckpt_cfg, dict) else {}

        if any(k.startswith('transmission_head.') for k in state_dict):
            resolved_output_mode = 'physics_dual'
        elif any(k.startswith('head.') for k in state_dict):
            resolved_output_mode = 'residual'
        else:
            resolved_output_mode = output_mode or cfg_cnn.get('output_mode', 'residual')

        if any('.attention.' in k for k in state_dict):
            resolved_attention = True
        elif any(k.startswith(('head.', 'transmission_head.')) for k in state_dict):
            resolved_attention = False
        elif output_mode is None and 'use_attention' in cfg_cnn:
            resolved_attention = cfg_cnn.get('use_attention', False)
        else:
            resolved_attention = bool(use_attention) if use_attention is not None else False

        self.output_mode = resolved_output_mode
        self.dehaze_params = dict(cfg_dehaze)
        if dehaze_params:
            self.dehaze_params.update(dehaze_params)

        self.model = TransmissionRefiner(
            n_residual_encoder=n_residual_encoder,
            n_residual_bottleneck=n_residual_bottleneck,
            n_residual_decoder=n_residual_decoder,
            output_mode=resolved_output_mode,
            use_attention=resolved_attention
        ).to(self.device)

        self.model.load_state_dict(state_dict)

        self.model.eval()

    def refine(self, image):
        """
        Refine the transmission map of a hazy image.
        image: float32 [0,1] RGB ndarray
        Returns: (refined_transmission, atmospheric_light)
        """
        # Classical DCP
        omega = self.dehaze_params.get('omega', 0.95)
        patch_size = self.dehaze_params.get('patch_size', 15)
        guided_radius = self.dehaze_params.get('guided_radius', 40)
        guided_eps = self.dehaze_params.get('guided_eps', 1e-3)

        dark = get_dark_channel(image)
        A    = estimate_atmospheric_light(image, dark)
        raw_trans = estimate_transmission(image, A, omega=omega, patch_size=patch_size)

        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gray = gray.astype(np.float32) / 255.0
        classical_trans = guided_filter(gray, raw_trans, r=guided_radius, eps=guided_eps)

        # Build 4-channel input
        hazy_t  = torch.from_numpy(image).permute(2, 0, 1).float()
        cls_t   = torch.from_numpy(classical_trans).unsqueeze(0).float()
        inp     = torch.cat([hazy_t, cls_t], dim=0).unsqueeze(0).to(self.device)

        # Predict residual
        with torch.no_grad():
            pred = self.model(inp)

        if isinstance(pred, dict):
            residual_t = pred['transmission_residual']
            atmosphere_t = pred.get('atmosphere')
        else:
            residual_t = pred
            atmosphere_t = None

        residual = residual_t.squeeze().cpu().numpy()

        # Resize residual if needed
        if residual.shape != classical_trans.shape:
            residual = cv2.resize(
                residual,
                (classical_trans.shape[1], classical_trans.shape[0]),
                interpolation=cv2.INTER_LINEAR
            )

        if atmosphere_t is not None:
            A_pred = atmosphere_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
            if A_pred.shape[:2] != classical_trans.shape:
                A_pred = cv2.resize(
                    A_pred,
                    (classical_trans.shape[1], classical_trans.shape[0]),
                    interpolation=cv2.INTER_LINEAR
                )
            A = np.clip(A_pred, 0, 1)

        refined_trans = np.clip(classical_trans + residual, 0, 1)
        return refined_trans, A
