import os
import sys
import json
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def paired_ttest(scores_a, scores_b, method_a, method_b, metric, alpha=0.05):
    n = min(len(scores_a), len(scores_b))
    a, b = np.array(scores_a[:n]), np.array(scores_b[:n])
    diffs = b - a

    t_stat, p_value = stats.ttest_rel(a, b)
    mean_diff = float(np.mean(diffs))
    se     = float(np.std(diffs, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))

    if p_value < 0.001:
        sig = '*** (p < 0.001)'
    elif p_value < 0.01:
        sig = '** (p < 0.01)'
    elif p_value < alpha:
        sig = f'* (p < {alpha})'
    else:
        sig = f'NS (p = {p_value:.4f})'

    return {
        'method_a':    method_a,
        'method_b':    method_b,
        'metric':      metric,
        'n_samples':   n,
        'mean_a':      float(np.mean(a)),
        'mean_b':      float(np.mean(b)),
        'mean_diff':   mean_diff,
        'ci_95_lo':    mean_diff - t_crit * se,
        'ci_95_hi':    mean_diff + t_crit * se,
        't_statistic': float(t_stat),
        'p_value':     float(p_value),
        'significance': sig,
    }


def run_statistical_tests(csv_path='results/metrics/comparison_table.csv'):
    os.makedirs('results/metrics', exist_ok=True)

    if not os.path.exists(csv_path):
        print(f'{csv_path} not found. Run evaluation/compare_methods.py first.')
        return

    import csv as csv_module
    rows = []
    with open(csv_path, newline='') as f:
        for row in csv_module.DictReader(f):
            rows.append({k: float(v) if k != 'file' else v for k, v in row.items()})

    if not rows:
        print('No data found.')
        return

    n = len(rows)
    sample_keys = [k for k in rows[0] if k != 'file']
    methods, metrics_found = set(), set()
    for k in sample_keys:
        parts = k.rsplit('_', 1)
        if len(parts) == 2:
            methods.add(parts[0])
            metrics_found.add(parts[1])

    hybrid_key    = 'Hybrid-CNN'
    other_methods = sorted(m for m in methods if m != hybrid_key)
    comparisons   = [(m, hybrid_key) for m in other_methods]
    metrics       = [m for m in ['psnr', 'ssim', 'mse', 'lpips'] if m in metrics_found]

    lines = [
        '=' * 72,
        '  Statistical Validation — Paired t-test',
        f'  n = {n} images  |  95% CI on mean difference (B − A)',
        '=' * 72, ''
    ]
    all_results = []

    for ma, mb in comparisons:
        lines.append(f'\n{ma}  vs  {mb}')
        for metric in metrics:
            ka, kb = f'{ma}_{metric}', f'{mb}_{metric}'
            if ka not in rows[0] or kb not in rows[0]:
                continue
            result = paired_ttest(
                [r[ka] for r in rows], [r[kb] for r in rows], ma, mb, metric.upper()
            )
            all_results.append(result)
            lines.append(
                f'  {metric.upper():5s}  {ma}={result["mean_a"]:.4f}  {mb}={result["mean_b"]:.4f}  '
                f'diff={result["mean_diff"]:+.4f}  '
                f'95%CI=[{result["ci_95_lo"]:+.4f}, {result["ci_95_hi"]:+.4f}]  '
                f'{result["significance"]}'
            )

    lines += ['', '=' * 72]
    report = '\n'.join(lines)
    try:
        print(report)
    except UnicodeEncodeError:
        print(report.encode('ascii', 'replace').decode())

    with open('results/metrics/statistical_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    with open('results/metrics/statistical_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print('\nSaved statistical_report.txt and statistical_results.json')
    return all_results


if __name__ == '__main__':
    run_statistical_tests()
