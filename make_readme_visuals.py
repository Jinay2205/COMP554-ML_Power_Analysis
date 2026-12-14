"""Generate repository visuals from verified measurements; no training needed."""
import csv
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/mlpower-readme-mpl')
ROOT=Path(__file__).resolve().parent


def main():
    assets=ROOT/'assets'
    assets.mkdir(exist_ok=True)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="430" viewBox="0 0 1280 430" role="img" aria-labelledby="title desc">',
         '<title id="title">ML Power Analysis on Apple M5</title>',
         '<desc id="desc">An experiment on model width, batch size and estimated training energy. Eighteen configurations, fifty-four seed blocks, and 2,986 repeated jobs.</desc>',
         '<defs><linearGradient id="bg" x2="1" y2="1"><stop stop-color="#10243b"/><stop offset="1" stop-color="#102f3b"/></linearGradient></defs>',
         '<rect width="1280" height="430" rx="22" fill="url(#bg)"/>',
         '<g font-family="Arial, Helvetica, sans-serif">',
         '<text x="48" y="54" fill="#6bdbce" font-size="15" font-weight="700" letter-spacing="3">ML POWER ANALYSIS</text>',
         '<text x="48" y="117" fill="#ffffff" font-size="43" font-weight="700">Train faster.</text>',
         '<text x="48" y="170" fill="#ffffff" font-size="43" font-weight="700">Measure what it costs.</text>',
         '<text x="48" y="214" fill="#c6d7df" font-size="19">Model width × batch size on Apple M5</text>',
         '<text x="48" y="245" fill="#92aebb" font-size="16">MNIST + Fashion-MNIST · FP32 · PyTorch MPS</text>',
         '<rect x="720" y="32" width="518" height="265" rx="15" fill="#17394a" stroke="#345668"/>',
         '<text x="746" y="65" fill="#c6d7df" font-size="13" font-weight="700" letter-spacing="1.5">CONTROLLED MLP EXPERIMENT</text>']
    columns=[(770,3,'784 inputs'),(910,4,'h'),(1040,4,'h'),(1170,3,'10 classes')]
    positions=[]
    for x,n,label in columns:
        yy=[107+i*34+(4-n)*17 for i in range(n)]
        positions.append([(x,y) for y in yy])
    for left,right in zip(positions,positions[1:]):
        for x,y in left:
            for a,b in right:
                svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="#53818c" stroke-opacity="0.5"/>')
    for j,points in enumerate(positions):
        for x,y in points:
            svg.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{"#6bdbce" if j in (1,2) else "#d9e7ee"}"/>')
        svg.append(f'<text x="{columns[j][0]}" y="244" text-anchor="middle" fill="#b9d0da" font-size="14">{columns[j][2]}</text>')
    svg.append('<text x="979" y="276" text-anchor="middle" fill="#6bdbce" font-size="14">h ∈ {128, 512, 2048} · batch ∈ {32, 128, 512}</text>')
    for x,big,small in [(48,'18','configurations across two tasks'),(445,'54','seed/configuration blocks'),(842,'2,986','repeated complete training jobs')]:
        svg.append(f'<rect x="{x}" y="318" width="350" height="76" rx="10" fill="#17394a" stroke="#345668"/><text x="{x+20}" y="353" fill="#ffffff" font-size="27" font-weight="700">{big}</text><text x="{x+20}" y="378" fill="#b9d0da" font-size="14">{small}</text>')
    svg.append('</g></svg>')
    (assets/'overview.svg').write_text('\n'.join(svg)+'\n')
    with (ROOT/'analysis'/'configuration_summary.csv').open() as f:summary=list(csv.DictReader(f))
    with (ROOT/'analysis'/'configuration_telemetry.csv').open() as f:telemetry=list(csv.DictReader(f))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13.4,4.4))
    colors=['#254760','#169b91']
    metrics=[('median_block_s_per_job','Seconds / job','Shorter duration',3),
             ('median_energy_j','Estimated CPU + GPU J / job','Higher energy',2),
             ('median_cpu_gpu_average_w','Estimated CPU + GPU watts','Higher average power',2)]
    for ax,(metric,label,title,precision) in zip(axes,metrics):
        for i,dataset in enumerate(['mnist','fashion_mnist']):
            for j,batch in enumerate([128,512]):
                source=telemetry if metric=='median_cpu_gpu_average_w' else summary
                row=next(r for r in source if r['dataset']==dataset and r['width']=='512' and r['batch_size']==str(batch))
                val=float(row[metric]);x=i+(-.18 if j==0 else .18)
                ax.bar(x,val,width=.31,color=colors[j],zorder=3)
                ax.text(x,val+val*.025,f'{val:.{precision}f}',ha='center',va='bottom',fontsize=9,color='#203849')
        ax.set(xticks=[0,1],xticklabels=['MNIST','Fashion-MNIST'],ylabel=label,title=title)
        ax.set_ylim(0,ax.get_ylim()[1]*1.16)
        ax.grid(axis='y',alpha=.16,zorder=0)
    fig.suptitle('Width 512: a faster batch can use more energy',x=.045,ha='left',fontsize=17,fontweight='bold',color='#17394a')
    fig.legend(handles=[Patch(color=colors[0],label='Batch 128'),Patch(color=colors[1],label='Batch 512')],loc='upper right',bbox_to_anchor=(.98,1.01),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.015,1,.88),w_pad=2.5)
    fig.savefig(assets/'power_tradeoff.png',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print('Generated assets/overview.svg and assets/power_tradeoff.png from verified summaries.')


if __name__=='__main__':
    main()
