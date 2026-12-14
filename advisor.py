"""Descriptive advisor over verified M5 recurring-job blocks, no extrapolation."""
import argparse
import csv
import json
from pathlib import Path


def recommend(dataset, width=None, max_seconds=None, csv_path=None):
    csv_path = csv_path or Path(__file__).resolve().parent/'analysis'/'configuration_summary.csv'
    with Path(csv_path).open() as f:
        rows = list(csv.DictReader(f))
    candidates = []
    for r in rows:
        if r['dataset'] != dataset or int(r['seed_blocks']) != 3:
            continue
        if width is not None and int(r['width']) != width:
            continue
        if max_seconds is not None and float(r['median_block_s_per_job']) > max_seconds:
            continue
        candidates.append(r)
    out = {'dataset':dataset,'validation_target':.95 if dataset=='mnist' else .85,
           'fixed_width':width,'median_time_budget_s':max_seconds,
           'measurement':'M5 macOS estimated system CPU+GPU energy per recurring job; three seed blocks'}
    if not candidates:
        return dict(out,status='no_supported_recommendation')
    best = min(candidates,key=lambda r:float(r['median_energy_j']))
    return dict(out,status='supported_lookup',width=int(best['width']),batch_size=int(best['batch_size']),
                median_energy_j=float(best['median_energy_j']),
                energy_range_j=[float(best['min_energy_j']),float(best['max_energy_j'])],
                median_block_s_per_job=float(best['median_block_s_per_job']),
                seed_blocks=int(best['seed_blocks']))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',required=True,choices=['mnist','fashion_mnist'])
    ap.add_argument('--width',type=int,choices=[128,512,2048])
    ap.add_argument('--max-seconds',type=float)
    args=ap.parse_args()
    if args.max_seconds is not None and args.max_seconds < 0:
        ap.error('Time budget must be nonnegative.')
    print(json.dumps(recommend(args.dataset,args.width,args.max_seconds),indent=2))
