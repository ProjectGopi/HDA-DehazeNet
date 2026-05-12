import os
import json
import matplotlib.pyplot as plt
import numpy as np
import re

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_DIR = os.path.join(BASE_DIR, 'results', 'metrics')
OUTPUT_DIR = os.path.join(BASE_DIR, 'Report Template_Inhouse', 'Thesis_content', 'images')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Plot Training History
def plot_training_history():
    hist_path = os.path.join(METRICS_DIR, 'training_history.json')
    if not os.path.exists(hist_path):
        print(f"Skipping training history, {hist_path} not found.")
        return
        
    with open(hist_path, 'r') as f:
        data = json.load(f)
        
    epochs = range(1, len(data['train_total']) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, data['train_total'], label='Train Total Loss')
    plt.plot(epochs, data['val_total'], label='Val Total Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_loss.pdf'), bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    if 'val_psnr' in data:
        psnr_vals = data['val_psnr']
    else:
        # Calculate PSNR from MSE
        psnr_vals = [-10 * np.log10(mse) for mse in data['val_mse']]
        
    plt.plot(epochs, psnr_vals, label='Val PSNR', color='green')
    plt.xlabel('Epochs')
    plt.ylabel('PSNR (dB)')
    plt.title('Validation PSNR over Epochs')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_psnr.pdf'), bbox_inches='tight')
    plt.close()
    print("Training plots generated.")

# 2. Plot Ablation Results
def plot_ablation():
    ablation_path = os.path.join(METRICS_DIR, 'ablation_results.json')
    if not os.path.exists(ablation_path):
        print(f"Skipping ablation, {ablation_path} not found.")
        return
        
    with open(ablation_path, 'r') as f:
        data = json.load(f)
        
    models = list(data.keys())
    psnr_vals = [data[m]['psnr'] for m in models]
    ssim_vals = [data[m]['ssim'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color = 'tab:blue'
    ax1.set_xlabel('Model Variant')
    ax1.set_ylabel('PSNR (dB)', color=color)
    bars1 = ax1.bar(x - width/2, psnr_vals, width, label='PSNR', color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    
    # Add values on top of bars
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 0.1, round(yval, 2), ha='center', va='bottom', color=color)
    
    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel('SSIM', color=color)
    bars2 = ax2.bar(x + width/2, ssim_vals, width, label='SSIM', color=color)
    ax2.tick_params(axis='y', labelcolor=color)
    
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 0.005, round(yval, 3), ha='center', va='bottom', color=color)
    
    fig.tight_layout()
    plt.title('Ablation Study Results')
    plt.savefig(os.path.join(OUTPUT_DIR, 'ablation_chart.pdf'), bbox_inches='tight')
    plt.close()
    print("Ablation plot generated.")

# 3. Plot Statistical Confidence Intervals (PSNR)
def plot_statistics():
    stat_path = os.path.join(METRICS_DIR, 'statistical_report.txt')
    if not os.path.exists(stat_path):
        print(f"Skipping statistics, {stat_path} not found.")
        return
        
    with open(stat_path, 'r') as f:
        content = f.read()
        
    # Extract DCP vs Hybrid-CNN PSNR
    match_dcp = re.search(r'PSNR   DCP=[\d.]+\s+Hybrid-CNN=[\d.]+\s+diff=([+\-0-9.]+)\s+95%CI=\[([+\-0-9.]+),\s*([+\-0-9.]+)\]', content)
    match_nogf = re.search(r'PSNR   DCP-NoGF=[\d.]+\s+Hybrid-CNN=[\d.]+\s+diff=([+\-0-9.]+)\s+95%CI=\[([+\-0-9.]+),\s*([+\-0-9.]+)\]', content)
    
    if match_dcp and match_nogf:
        diffs = [float(match_dcp.group(1)), float(match_nogf.group(1))]
        ci_lows = [float(match_dcp.group(2)), float(match_nogf.group(2))]
        ci_highs = [float(match_dcp.group(3)), float(match_nogf.group(3))]
        
        yerr_lower = [diffs[i] - ci_lows[i] for i in range(2)]
        yerr_upper = [ci_highs[i] - diffs[i] for i in range(2)]
        
        plt.figure(figsize=(8, 5))
        plt.errorbar(['Vs DCP', 'Vs DCP-NoGF'], diffs, yerr=[yerr_lower, yerr_upper], 
                     fmt='o', color='purple', capsize=10, elinewidth=2, markersize=8)
        
        plt.axhline(0, color='red', linestyle='--', label='No Improvement')
        plt.ylabel('PSNR Gain (dB)')
        plt.title('95% Confidence Intervals for PSNR Improvements')
        plt.grid(True, axis='y', linestyle='--', alpha=0.7)
        plt.legend()
        plt.savefig(os.path.join(OUTPUT_DIR, 'statistical_ci_psnr.pdf'), bbox_inches='tight')
        plt.close()
        print("Statistical plot generated.")

if __name__ == '__main__':
    plot_training_history()
    plot_ablation()
    plot_statistics()
    print(f"All plots saved to {OUTPUT_DIR}")
