"""
Synthetic Dataset Generator.

Generates hazy/clean/transmission image pairs for training.
Uses the advanced spatially-varying haze model.

Usage:
    python data/generate_synthetic.py --n_samples 500 --source_dir data/raw/clean_images
"""

import os
import cv2
import numpy as np
import argparse
import csv
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models.synthetic.advanced_generator import (
    generate_random_depth,
    generate_spatial_beta,
    generate_spatial_atmosphere,
    add_illumination_variation,
    add_sensor_noise
)


IMG_SIZE = 256


def generate_pair(clean_img, haze_strength=None, image_size=IMG_SIZE):
    """
    Generate a single (hazy, clean, transmission) pair.
    clean_img: float32 [0,1] RGB (H,W,3)
    """
    if haze_strength is None:
        haze_strength = np.random.uniform(0.8, 2.0)

    clean = cv2.resize(clean_img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    clean = add_illumination_variation(clean)

    h, w = clean.shape[:2]
    depth   = generate_random_depth(h, w)
    beta    = generate_spatial_beta(h, w) * haze_strength
    trans   = np.exp(-beta * depth)

    A_map   = generate_spatial_atmosphere(h, w) * 1.05
    A_map   = np.clip(A_map, 0, 1)

    hazy    = clean * trans[:, :, None] + A_map * (1 - trans[:, :, None])
    hazy    = add_sensor_noise(hazy)
    hazy    = np.clip(hazy, 0, 1)
    trans   = np.clip(trans, 0, 1)

    return hazy, clean, trans, A_map, float(haze_strength)


def load_clean_images(source_dir):
    """Load all clean images from a directory."""
    images = []
    for fname in sorted(os.listdir(source_dir)):
        if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue
        img = cv2.imread(os.path.join(source_dir, fname))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        images.append(img)
    return images


def generate_dataset(
    source_dir,
    output_dir,
    n_samples=500,
    image_size=IMG_SIZE,
    seed=42,
    train_split=0.8
):
    """
    Generate n_samples pairs from images in source_dir.
    Output dirs: output_dir/hazy, output_dir/clean, output_dir/transmission
    """
    for sub in ['hazy', 'clean', 'transmission', 'atmosphere']:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

    print(f'Loading source images from: {source_dir}')
    clean_images = load_clean_images(source_dir)

    if not clean_images:
        print(f'No images found in {source_dir}. '
              f'Please place clean images there first.')
        return 0

    print(f'Loaded {len(clean_images)} source images.')
    print(f'Generating {n_samples} synthetic pairs...')

    rng = np.random.default_rng(seed)
    manifest_rows = []

    for i in tqdm(range(n_samples)):
        src_idx = i % len(clean_images)
        src = clean_images[src_idx]
        sample_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
        np.random.seed(sample_seed)
        hazy, clean, trans, atmosphere, haze_strength = generate_pair(
            src,
            image_size=image_size
        )

        hazy_u8  = (hazy * 255).astype(np.uint8)
        clean_u8 = (clean * 255).astype(np.uint8)
        trans_u8 = (trans * 255).astype(np.uint8)
        atmosphere_u8 = (atmosphere * 255).astype(np.uint8)
        fname = f'{i:05d}.png'

        cv2.imwrite(os.path.join(output_dir, 'hazy', fname),
                    cv2.cvtColor(hazy_u8,  cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, 'clean', fname),
                    cv2.cvtColor(clean_u8, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, 'transmission', fname), trans_u8)
        cv2.imwrite(os.path.join(output_dir, 'atmosphere', fname),
                    cv2.cvtColor(atmosphere_u8, cv2.COLOR_RGB2BGR))

        manifest_rows.append({
            'file': fname,
            'source_index': src_idx,
            'sample_seed': sample_seed,
            'haze_strength': haze_strength,
            'image_size': image_size,
            'split': 'train' if i < int(n_samples * train_split) else 'val'
        })

    manifest_path = os.path.join(output_dir, 'manifest.csv')
    with open(manifest_path, 'w', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['file', 'source_index', 'sample_seed', 'haze_strength', 'image_size', 'split']
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f'Done. Generated {n_samples} pairs in {output_dir}')
    print(f'Manifest saved to {manifest_path}')
    return n_samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate synthetic haze dataset')
    parser.add_argument('--n_samples',  type=int, default=500,              help='Number of pairs to generate')
    parser.add_argument('--source_dir', type=str, default='data/raw/clean', help='Source clean images directory')
    parser.add_argument('--output_dir', type=str, default='data/synthetic', help='Output directory')
    parser.add_argument('--image_size', type=int, default=IMG_SIZE,          help='Generated image size')
    parser.add_argument('--seed',       type=int, default=42,                help='Random seed')
    parser.add_argument('--train_split', type=float, default=0.8,            help='Split label ratio in manifest')
    args = parser.parse_args()

    generate_dataset(
        args.source_dir,
        args.output_dir,
        args.n_samples,
        image_size=args.image_size,
        seed=args.seed,
        train_split=args.train_split
    )
