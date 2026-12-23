"""Generate the English and Russian report figures from the public CSV files."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from verify import DATA, read

out = DATA.parent / 'figures'
out.mkdir(exist_ok=True)
src = DATA / 'cold'
ink, dim, blue, teal, amber = '#e9f2fe', '#a8bbce', '#789cbf', '#57e5d6', '#ffab75'
plt.rcParams.update({'figure.facecolor':'#0b121e','axes.facecolor':'#0b121e','text.color':ink,
                     'xtick.color':dim,'ytick.color':ink,'font.family':'DejaVu Sans',
                     'font.size':11,'axes.titlecolor':ink,'axes.labelcolor':dim})


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#203249', lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)


def draw(ru):
    def tr(en, other):
        return other if ru else en
    ext = tr('.png', '.ru.png')
    summary = read(src / 'summary.csv')[:4]
    pairs = read(src / 'paired.csv')
    effects = read(src / 'effects.csv')[0]
    fig, (a,b) = plt.subplots(1,2,figsize=(12,5.25),gridspec_kw={'wspace':.23})
    fig.subplots_adjust(left=.18,top=.75,bottom=.18,right=.96)
    for ax in a,b:
        style(ax)
    fig.text(.035,.91,'E0-01   /   OLMoE Q4_K_M     ·     RTX 3060     ·     1 024 MiB',fontsize=15,weight='bold')
    names = tr(['A   Stock','B   Host control','C   Reserve','D   Oracle'],['A   Штатный','B   Контроль','C   Резерв','D   Подсказка'])
    bars = a.barh(names,[float(x['mean_median_ms']) for x in summary],color=[blue,blue,'#b497ff',teal],height=.62)
    a.bar_label(bars,fmt='%.3f',padding=6,color=ink)
    a.set_xlim(0,14)
    a.invert_yaxis()
    a.set_title(tr('Time per decode step, ms','Время шага, мс'),loc='left',pad=14)
    b.set_title(tr('D vs B   /   time reduction, %','D к B   /   сокращение времени, %'),loc='left',pad=14)
    b.axvline(0,color=dim,lw=1)
    for i, row in enumerate(pairs):
        g=float(row['net_pct'])
        b.hlines(i,0,g,color=teal if g>0 else amber,lw=1.6)
        b.scatter(g,i,c=teal if g>0 else amber,s=30)
    b.set_yticks(range(12),[x['prompt'] for x in pairs],fontsize=9)
    b.invert_yaxis()
    b.set_xlim(-3.3,3.8)
    b.axvline(float(effects['gain_pct']),color='#b497ff',ls='--',lw=1.2)
    fig.text(.035,.045,tr('12 prompts   /   4 repeats each   /   128 timed steps','12 запросов   /   4 повтора   /   128 шагов'),color=dim)
    fig.text(.565,.045,tr('Mean +0.62%    ·    95% interval [−0.32%, +1.52%]','Среднее +0,62%   ·   интервал 95% [−0,32%, +1,52%]'),color='#c4aaff')
    fig.savefig(out/('decode'+ext),dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4.2))
    fig.subplots_adjust(left=.2,top=.75,bottom=.32,right=.96)
    fig.text(.035,.89,tr('S01   /   Step 33   /   CUDA event timeline','S01   /   Шаг 33   /   Временная шкала CUDA'),fontsize=15,weight='bold')
    style(ax)
    for arm,base in [('C',3),('D',1)]:
        rows=read(src/('timeline'+arm+'.csv'))
        for i,row in enumerate(rows[:5]):
            def interval(y, start, end, color, height=.46):
                left=float(row[start])
                ax.barh(y,float(row[end])-left,left=left,color=color,height=height)
            interval(base,'request','slot_map_ready',blue)
            ax.text(float(row['request']),base+.36,'L'+str(i),fontsize=9)
            if float(row['early_start'])>=0 and i<4:
                interval(0,'early_start','early_end',teal)
                ax.text(float(row['early_start']),-.52,'L'+str(i+1),fontsize=9)
            if float(row['copy0_start'])>=0:
                for j in range(3):
                    interval(base,f'copy{j}_start',f'copy{j}_end',amber)
    ax.set_yticks([3,1,0],tr(['C   Main stream','D   Main stream','D   Prefetch'],['C   Основной поток','D   Основной поток','D   Предзагрузка']))
    ax.set_xlim(left=0)
    ax.set_ylim(-.76,3.85)
    ax.set_xlabel(tr('µs from layer 0 request in each run','мкс от запроса слоя 0 в каждом прогоне'))
    titles=tr(['Slot preparation','Early host to GPU copy','Copies on GPU'],['Подготовка слота','Ранний перенос RAM → GPU','Копии внутри GPU'])
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip([blue,teal,amber],titles)],ncol=3,loc='lower center',frameon=False,bbox_to_anchor=(.5,.015))
    fig.savefig(out/('timeline'+ext),dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    draw(False)
    draw(True)
