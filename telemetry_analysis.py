"""Duration-weighted GPU activity/frequency from preserved powermetrics text.

GPU active frequency is weighted by estimated busy duration, not idle duration.
Active residency is a busy-time indicator, not SM occupancy or a cache counter.
"""
import re
import statistics

HEADER = re.compile(r'^\*+\s*Sampled system activity.*?\(([\d.]+)ms elapsed\)', re.M)
FREQUENCY = re.compile(r'^GPU HW active frequency:\s*([\d.]+)\s*MHz', re.M)
RESIDENCY = re.compile(r'^GPU HW active residency:\s*([\d.]+)%', re.M)


def attach_gpu_activity(raw, samples):
    matches = list(HEADER.finditer(raw))
    assert len(matches) == len(samples), 'Raw/sample row count mismatch'
    enriched = []
    for i, (m, sample) in enumerate(zip(matches, samples)):
        assert abs(float(m[1])/1000 - sample['elapsed_s']) < 1e-7
        text = raw[m.end():matches[i+1].start() if i+1 < len(matches) else len(raw)]
        f, r = FREQUENCY.search(text), RESIDENCY.search(text)
        assert f and r, 'Missing GPU activity fields'
        s = dict(sample, gpu_active_frequency_mhz=float(f[1]), gpu_active_residency_pct=float(r[1]))
        assert 0 <= s['gpu_active_residency_pct'] <= 100
        enriched.append(s)
    return enriched


def weighted_activity(samples, start, end):
    covered, busy, frequency_busy, last = 0., 0., 0., start
    for s in samples:
        a, b = max(start,last,s['start_s']), min(end,s['end_s'])
        if b > a:
            duration = b-a
            active = duration*s['gpu_active_residency_pct']/100
            covered += duration
            busy += active
            frequency_busy += active*s['gpu_active_frequency_mhz']
            last = b
    return {'gpu_active_residency_pct': 100*busy/covered if covered else None,
            'gpu_active_frequency_mhz': frequency_busy/busy if busy else None}


def derive_telemetry(first, follow):
    samples = attach_gpu_activity(follow['raw_power'], follow['samples'])
    seed_rows = []
    for b in follow['blocks']:
        a = weighted_activity(samples,float(b['start_s']),float(b['end_s']))
        seed_rows.append({'dataset':b['dataset'], 'width':int(b['width']), 'batch_size':int(b['batch_size']),
                          'seed':int(b['seed']), 'cpu_gpu_average_w':float(b['cpu_gpu_average_w']),
                          'cpu_average_w':float(b['cpu_average_w']), 'gpu_average_w':float(b['gpu_average_w']), **a})
    summary = []
    for d,w,batch in sorted({(r['dataset'],r['width'],r['batch_size']) for r in seed_rows}):
        rr = [r for r in seed_rows if (r['dataset'],r['width'],r['batch_size'])==(d,w,batch)]
        row = {'dataset':d,'width':w,'batch_size':batch,'seed_blocks':len(rr)}
        for key in ['cpu_gpu_average_w','cpu_average_w','gpu_average_w','gpu_active_residency_pct','gpu_active_frequency_mhz']:
            row['median_'+key] = statistics.median(r[key] for r in rr)
            row['min_'+key] = min(r[key] for r in rr)
            row['max_'+key] = max(r[key] for r in rr)
        isolated = [r for r in first['runs'] if r['dataset']==d and int(r['width'])==w and int(r['batch_size'])==batch]
        rates = []
        for r in isolated:
            ee = [e for e in first['epochs'] if e['run_id']==r['run_id']]
            rates.append(int(r['train_n'])*len(ee)/sum(float(e['train_s']) for e in ee))
        row['median_first_session_train_examples_per_s'] = statistics.median(rates)
        summary.append(row)
    return seed_rows, summary
