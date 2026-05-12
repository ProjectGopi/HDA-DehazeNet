import os
import cv2
import numpy as np
import sys
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.classical.dark_channel import get_dark_channel
from models.classical.atmospheric_light import estimate_atmospheric_light
from models.classical.transmission import estimate_transmission
from models.classical.guided_filter import guided_filter


def compute_classical_transmission(hazy_np, dehaze_params=None):
    dehaze_params = dehaze_params or {}
    omega = dehaze_params.get('omega', 0.95)
    patch_size = dehaze_params.get('patch_size', 15)
    guided_radius = dehaze_params.get('guided_radius', 40)
    guided_eps = dehaze_params.get('guided_eps', 1e-3)

    dark = get_dark_channel(hazy_np)
    A = estimate_atmospheric_light(hazy_np, dark)
    raw = estimate_transmission(hazy_np, A, omega=omega, patch_size=patch_size)
    gray = cv2.cvtColor((hazy_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return guided_filter(gray, raw, r=guided_radius, eps=guided_eps), A


def precompute_dataset(data_dir='data/synthetic', dehaze_params=None):
    hazy_dir = os.path.join(data_dir, 'hazy')
    out_dir = os.path.join(data_dir, 'classical_trans')
    
    if not os.path.exists(hazy_dir):
        print(f"Hazy directory not found: {hazy_dir}")
        return

    os.makedirs(out_dir, exist_ok=True)
    
    files = [f for f in os.listdir(hazy_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Found {len(files)} hazy images. Precomputing classical transmission...")

    for fname in tqdm(files):
        out_path = os.path.join(out_dir, fname)
        # Skip if already exists
        if os.path.exists(out_path):
            continue

        hazy_path = os.path.join(hazy_dir, fname)
        hazy_np = cv2.cvtColor(cv2.imread(hazy_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        classical_trans, _ = compute_classical_transmission(hazy_np, dehaze_params)

        # Save as 8-bit image
        trans_u8 = (np.clip(classical_trans, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(out_path, trans_u8)

    print("Precomputation completed!")

if __name__ == '__main__':
    # You can pass different configs here if needed
    precompute_dataset('data/synthetic')
