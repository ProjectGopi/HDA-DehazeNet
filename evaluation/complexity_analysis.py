import os
import sys
import time
import json
import torch
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from models.cnn_refiner.model import TransmissionRefiner


def load_config(path='configs/config.yaml'):
    if not os.path.exists(path):
        return {}
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def infer_model_args(state_dict, cfg):
    cnn_cfg = cfg.get('cnn', {}) if isinstance(cfg, dict) else {}
    output_mode = cnn_cfg.get('output_mode', 'residual')
    use_attention = cnn_cfg.get('use_attention', False)

    if any(k.startswith('transmission_head.') for k in state_dict):
        output_mode = 'physics_dual'
    elif any(k.startswith('head.') for k in state_dict):
        output_mode = 'residual'

    if any('.attention.' in k for k in state_dict):
        use_attention = True
    elif any(k.startswith(('head.', 'transmission_head.')) for k in state_dict):
        use_attention = False

    return output_mode, use_attention


def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_total_flops(model, input_shape=(1, 4, 256, 256), device=None):
    total_flops = [0]
    hooks = []

    def hook_fn(module, inp, out):
        if isinstance(module, torch.nn.Conv2d):
            _, c_in, _, _ = inp[0].shape
            _, c_out, h_o, w_o = out.shape
            flops = 2 * c_in * c_out * module.kernel_size[0] * module.kernel_size[1] * h_o * w_o / module.groups
            total_flops[0] += int(flops)

    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(hook_fn))

    dummy = torch.zeros(*input_shape).to(device)
    model.eval()
    with torch.no_grad():
        model(dummy)
    for h in hooks:
        h.remove()
    return total_flops[0]


def measure_inference_time(model, input_tensor, n_warmup=5, n_runs=50, device=None):
    model.eval()
    inp = input_tensor.to(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(inp)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device.type == 'cuda':
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                model(inp)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                model(inp)
                times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.std(times))


def measure_memory(model, input_tensor, device):
    if device.type != 'cuda':
        return 0.0
    torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    with torch.no_grad():
        model(input_tensor.to(device))
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


def run_complexity_analysis(image_size=256, checkpoint=None):
    os.makedirs('results/metrics', exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    cfg = load_config()
    state = None
    output_mode = cfg.get('cnn', {}).get('output_mode', 'residual') if isinstance(cfg, dict) else 'residual'
    use_attention = cfg.get('cnn', {}).get('use_attention', False) if isinstance(cfg, dict) else False

    if checkpoint and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        state = ckpt.get('state_dict', ckpt)
        ckpt_cfg = ckpt.get('config', cfg) if isinstance(ckpt, dict) else cfg
        output_mode, use_attention = infer_model_args(state, ckpt_cfg)

    model = TransmissionRefiner(
        output_mode=output_mode,
        use_attention=use_attention
    ).to(device)

    if state is not None:
        model.load_state_dict(state)
        print('Checkpoint loaded.')

    dummy_input = torch.randn(1, 4, image_size, image_size)

    total_params, trainable_params = count_parameters(model)
    total_flops = estimate_total_flops(model, (1, 4, image_size, image_size), device)
    gflops      = total_flops / 1e9
    mean_ms, std_ms = measure_inference_time(model, dummy_input, device=device)
    peak_mem_mb = measure_memory(model, dummy_input, device)
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0

    lines = [
        '=' * 55,
        f'  Complexity Analysis  —  {image_size}×{image_size} input  ({device})',
        '=' * 55,
        f'  Parameters (total)   : {total_params:>12,}',
        f'  Parameters (trainable): {trainable_params:>11,}',
        f'  FLOPs                : {total_flops:>12,}  ({gflops:.3f} GFLOPs)',
        f'  Inference time       : {mean_ms:>10.2f} ms  (±{std_ms:.2f} ms)',
        f'  Throughput           : {fps:>10.1f} FPS',
        (f'  Peak GPU memory      : {peak_mem_mb:>10.2f} MB'
         if device.type == 'cuda' else '  Peak GPU memory      :        N/A (CPU)'),
        '=' * 55,
    ]
    report = '\n'.join(lines)
    print('\n' + report)

    with open('results/metrics/complexity_report.txt', 'w') as f:
        f.write(report)

    results = {
        'total_parameters':  total_params,
        'trainable_params':  trainable_params,
        'total_flops':       total_flops,
        'gflops':            gflops,
        'inference_time_ms': mean_ms,
        'inference_std_ms':  std_ms,
        'fps':               fps,
        'peak_memory_mb':    peak_mem_mb,
        'image_size':        image_size,
        'device':            str(device),
        'output_mode':       output_mode,
        'use_attention':     use_attention,
    }
    with open('results/metrics/complexity_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == '__main__':
    run_complexity_analysis(
        image_size=256,
        checkpoint='models/cnn_refiner/checkpoints/best_model.pth'
    )
