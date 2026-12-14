"""Verify retained experiment archives, regenerate tables, metrics and figures."""
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import zipfile

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mlpower-hardware-mpl')
ROOT = Path(__file__).resolve().parent
ARCHIVES = ['20261212T233015Z_full.zip', '20261212T234729_928710Z_energy_blocks_v2.zip']


def load_archive(name):
    path = ROOT / 'data' / name
    if not path.exists():
        path = ROOT.parent / 'Hardware_Experiment' / 'results' / name
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        base = z.namelist()[0].split('/')[0] + '/'
        read = lambda n: z.read(base + n)
        manifest = json.loads(read('sha256_manifest.json'))
        for n, h in manifest.items():
            assert hashlib.sha256(read(n)).hexdigest() == h, n
        csvread = lambda n: list(csv.DictReader(io.StringIO(read(n).decode())))
        result = {'metadata': json.loads(read('metadata.json')), 'epochs': csvread('epochs.csv'),
                  'raw_power':read('powermetrics_raw.txt').decode(), 'idle':json.loads(read('idle_baseline.json')),
                  'archive_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'thermal_counts': dict(collections.Counter(l.strip() for l in read('powermetrics_raw.txt').decode().splitlines() if 'Current pressure level:' in l))}
        if name.endswith('_full.zip'):
            result['runs'] = csvread('runs.csv')
        else:
            result.update(blocks=csvread('blocks.csv'), jobs=csvread('jobs.csv'),
                          source_summary=csvread('summary.csv'),
                          samples=[{k: float(v) for k, v in s.items() if v} for s in csvread('power_samples.csv')])
        return result


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def integrated_energy(samples, start, end):
    energy, covered, last, n = 0., 0., start, 0
    for s in sorted(samples, key=lambda s: s['end_s']):
        if 'cpu_w' not in s or 'gpu_w' not in s:
            continue
        a, b = max(start, last, s['start_s']), min(end, s['end_s'])
        if b > a:
            energy += (b-a) * (s['cpu_w'] + s['gpu_w'])
            covered += b-a
            last, n = b, n+1
    return energy, covered/(end-start), n


def main():
    analysis, figures = ROOT / 'analysis', ROOT / 'figures'
    analysis.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    first, follow = [load_archive(n) for n in ARCHIVES]
    expected = {(d,w,b,s) for d in ['mnist','fashion_mnist'] for w in [128,512,2048] for b in [32,128,512] for s in [0,1,2]}
    for rows in [first['runs'], follow['blocks']]:
        actual = [(r['dataset'], int(r['width']), int(r['batch_size']), int(r['seed'])) for r in rows]
        assert len(actual) == 54 and set(actual) == expected
        assert all(r['status'] == 'completed' for r in rows)
    for d in ['mnist', 'fashion_mnist']:
        for k in ['raw_pixels_sha256','raw_labels_sha256','split_indices_sha256']:
            assert first['metadata']['data'][d][k] == follow['metadata']['data'][d][k]
    preprocessing = analysis/'preprocessing_audit.json'
    if preprocessing.exists():
        audit = json.loads(preprocessing.read_text())
        assert audit['audit_type'] == 'post hoc CPU-only preprocessing audit'
        for d in ['mnist','fashion_mnist']:
            for k in ['raw_pixels_sha256','raw_labels_sha256','split_indices_sha256']:
                assert audit['datasets'][d][k] == first['metadata']['data'][d][k]
    assert all(r['target_reached'] == 'True' for r in first['runs'])
    assert all(r['target_reached'] == 'True' for r in follow['jobs'])
    by_job = collections.defaultdict(list)
    for e in follow['epochs']:
        by_job[(e['block_id'], e['repetition'])].append(e)
    block_map = {b['block_id']: b for b in follow['blocks']}
    for j in follow['jobs']:
        ee = by_job[(j['block_id'], j['repetition'])]
        target = float(block_map[j['block_id']]['target'])
        assert len(ee) == int(j['epochs'])
        assert float(ee[-1]['validation_accuracy']) >= target
        assert all(float(e['validation_accuracy']) < target for e in ee[:-1])
    for b in follow['blocks']:
        jj = [j for j in follow['jobs'] if j['block_id'] == b['block_id']]
        assert len(jj) == int(b['jobs']) == int(b['successful_jobs']) and len(jj) >= 3
        assert b['ac_before_block'] == b['ac_after_block'] == 'True'
        assert b['energy_quality'] == 'usable_estimate' and float(b['duration_s']) >= 30
        energy, coverage, n = integrated_energy(follow['samples'], float(b['start_s']), float(b['end_s']))
        assert abs(energy - float(b['cpu_gpu_estimated_energy_j'])) < 1e-7
        assert abs(coverage - float(b['cpu_gpu_sample_coverage'])) < 1e-10 and n == int(b['cpu_gpu_samples'])
        assert abs(energy/len(jj) - float(b['estimated_cpu_gpu_j_per_job'])) < 1e-8
    summary = []
    for d in ['mnist','fashion_mnist']:
        for w in [128,512,2048]:
            for batch in [32,128,512]:
                bb = [b for b in follow['blocks'] if b['dataset'] == d and int(b['width']) == w and int(b['batch_size']) == batch]
                rr = [r for r in first['runs'] if r['dataset'] == d and int(r['width']) == w and int(r['batch_size']) == batch]
                energies = [float(b['estimated_cpu_gpu_j_per_job']) for b in bb]
                times = [float(b['block_s_per_job']) for b in bb]
                summary.append({'dataset': d,'width': w,'batch_size': batch,'seed_blocks': len(bb),
                                'jobs': sum(int(b['jobs']) for b in bb),
                                'median_energy_j': statistics.median(energies),'min_energy_j': min(energies),'max_energy_j': max(energies),
                                'median_block_s_per_job': statistics.median(times),'min_block_s_per_job': min(times),'max_block_s_per_job': max(times),
                                'median_first_session_s': statistics.median(float(r['duration_s']) for r in rr),
                                'min_test_accuracy': min(float(r['test_accuracy']) for r in rr),
                                'max_test_accuracy': max(float(r['test_accuracy']) for r in rr)})
    save_csv(analysis/'configuration_summary.csv', summary)
    save_csv(analysis/'verified_blocks.csv', follow['blocks'])
    save_csv(analysis/'first_session_runs.csv', first['runs'])
    from telemetry_analysis import derive_telemetry
    seed_telemetry, config_telemetry = derive_telemetry(first, follow)
    save_csv(analysis/'block_telemetry.csv', seed_telemetry)
    save_csv(analysis/'configuration_telemetry.csv', config_telemetry)
    (analysis/'idle_baseline.json').write_text(json.dumps(follow['idle'],indent=2)+'\n')
    measured_j = sum(float(b['cpu_gpu_estimated_energy_j']) for b in follow['blocks'])
    results = {'archives': dict(zip(ARCHIVES,[a['archive_sha256'] for a in [first,follow]])),
               'first_session_runs':len(first['runs']), 'first_session_epochs':len(first['epochs']),
               'seed_blocks':len(follow['blocks']), 'repeated_jobs':len(follow['jobs']),
               'followup_epochs':len(follow['epochs']), 'measured_block_energy_j':measured_j,
               'measured_block_seconds':sum(float(b['duration_s']) for b in follow['blocks']),
               'coverage_min':min(float(b['cpu_gpu_sample_coverage']) for b in follow['blocks']),
               'coverage_max':max(float(b['cpu_gpu_sample_coverage']) for b in follow['blocks']),
               'thermal_counts':follow['thermal_counts'], 'datasets':{}}
    for d in ['mnist','fashion_mnist']:
        ss = [s for s in summary if s['dataset']==d]
        best = min(ss,key=lambda s:s['median_energy_j'])
        base = next(s for s in ss if s['width']==512 and s['batch_size']==128)
        fast512 = next(s for s in ss if s['width']==512 and s['batch_size']==512)
        results['datasets'][d] = {'best':best, 'baseline':base,
                                 'energy_reduction_pct':100*(1-best['median_energy_j']/base['median_energy_j']),
                                 'time_reduction_pct':100*(1-best['median_block_s_per_job']/base['median_block_s_per_job']),
                                 'width512_energy_increase_pct':100*(fast512['median_energy_j']/base['median_energy_j']-1),
                                 'width512_time_reduction_pct':100*(1-fast512['median_block_s_per_job']/base['median_block_s_per_job']),
                                 'exploration_break_even_jobs':measured_j/(base['median_energy_j']-best['median_energy_j'])}
    (analysis/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
                         'axes.titlesize':9,'legend.fontsize':7,'pdf.fonttype':42})
    colors = {128:'#167a83',512:'#bf7318',2048:'#6c4a8b'}
    for metric, filename, ylabel in [('energy','m5_energy','Estimated CPU + GPU J/job'),('time','m5_time','Block seconds/job')]:
        fig, axes = plt.subplots(2,1,figsize=(3.5,3.8),sharex=True)
        for ax,d,title in zip(axes,['mnist','fashion_mnist'],['MNIST (95%)','Fashion-MNIST (85%)']):
            for w in [128,512,2048]:
                ss = [s for s in summary if s['dataset']==d and s['width']==w]
                key='energy_j' if metric=='energy' else 'block_s_per_job'
                vals=[s['median_'+key] for s in ss]
                ax.errorbar(range(3),vals,yerr=[[v-s['min_'+key] for v,s in zip(vals,ss)],
                                               [s['max_'+key]-v for v,s in zip(vals,ss)]],
                            color=colors[w],marker='o',capsize=3,lw=1.5,label=f'Width {w}')
            ax.set(xticks=range(3),xticklabels=['32','128','512'],xlabel='Batch size',title=title,yscale='log')
            ax.grid(axis='y',alpha=.18)
        for ax in axes:
            ax.set_ylabel(ylabel)
        axes[0].set_xlabel('')
        handles, labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.01))
        fig.tight_layout(rect=(0,0,1,.94), h_pad=1.1)
        fig.savefig(figures/(filename+'.png'),dpi=220,bbox_inches='tight')
        fig.savefig(figures/(filename+'.pdf'),bbox_inches='tight')
        plt.close(fig)
    ss=[s for s in summary if s['dataset']=='mnist']
    fig,ax=plt.subplots(figsize=(3.5,2.55))
    offsets={(128,32):(5,-10),(128,128):(7,-11),(128,512):(-13,8),
             (512,32):(5,5),(512,128):(5,7),(512,512):(-11,7),
             (2048,32):(5,4),(2048,128):(5,5),(2048,512):(5,-11)}
    for index,s in enumerate(ss,1):
        x,y=s['median_block_s_per_job'],s['median_energy_j']
        ax.scatter(x,y,color=colors[s['width']],s=26,zorder=3)
        ax.annotate(str(index),(x,y),xytext=offsets[(s['width'],s['batch_size'])],
                    textcoords='offset points',fontsize=8,
                    arrowprops={'arrowstyle':'-','lw':.45,'color':'#555555'})
    ax.set(xscale='log',yscale='log',xlabel='Median seconds per complete job',ylabel='Estimated CPU + GPU J/job')
    ax.grid(alpha=.18)
    ax.margins(x=.25,y=.30)
    fig.tight_layout(pad=.6)
    fig.savefig(figures/'m5_pareto.png',dpi=260,bbox_inches='tight')
    fig.savefig(figures/'m5_pareto.pdf',bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(3.5,2.9),sharex=True)
    for ax,d,title,target in zip(axes,['mnist','fashion_mnist'],['MNIST, width 128','Fashion-MNIST, width 128'],[95,85]):
        for batch,color in zip([32,128,512],['#167a83','#bf7318','#6c4a8b']):
            ids={r['run_id'] for r in first['runs'] if r['dataset']==d and int(r['width'])==128 and int(r['batch_size'])==batch}
            ee=[e for e in first['epochs'] if e['run_id'] in ids]
            indices=sorted({int(e['epoch']) for e in ee})
            vals=[]
            for i in indices:
                a=[float(e['validation_accuracy'])*100 for e in ee if int(e['epoch'])==i]
                assert len(a)==3
                vals.append(a)
            ax.plot(indices,[statistics.median(a) for a in vals],marker='o',ms=3,color=color,label=f'Batch {batch}')
            ax.fill_between(indices,[min(a) for a in vals],[max(a) for a in vals],alpha=.12,color=color)
        ax.axhline(target,color='gray',ls='--',lw=.8)
        ax.set(ylabel='Validation (%)',xticks=[1,2,3],title=title)
        ax.grid(alpha=.15)
    axes[-1].set_xlabel('Completed epoch')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='upper center',frameon=False,bbox_to_anchor=(.5,1.025),fontsize=7)
    fig.tight_layout(rect=(0,0,1,.94),h_pad=.8,pad=.6)
    fig.savefig(figures/'m5_learning.png',dpi=260,bbox_inches='tight')
    fig.savefig(figures/'m5_learning.pdf',bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
