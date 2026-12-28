"""Draw only from analysis tables. All percentages are paired by prompt."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter,MaxNLocator
from pathlib import Path
import numpy as np
import csv, sys
ru='--ru' in sys.argv
def lang(r,e):return r if ru else e
def rows(f):
    with f.open(encoding='utf8',newline='') as fp:return list(csv.DictReader(fp))
a=Path(__file__).resolve().parents[1]/'data'
def table(f):return rows(a/(f+'.csv'))
def effects(tag):return {(int(r['budget']),r['test']+r['base']):r for r in table(tag+'_effects')}
def summary(tag):return {(int(r['budget']),r['arm']):r for r in table(tag+'_summary')}
bud=[768,1024,1025,1536]
ink,dim,grey,teal,amber,purple,bg='#edf6ff','#b3c5d6','#819ebb','#56e4ce','#ffae79','#c4aaff','#0b1321'
plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':bg,'font.family':'DejaVu Sans',
'axes.labelcolor':ink,'text.color':ink,'axes.titlecolor':ink,'xtick.color':dim,'ytick.color':ink,'font.size':11})
def fmt(n,d=2,sign=False):
    return format(float(n),('+' if sign else '')+'.'+str(d)+'f').replace('.',lang(',','.')).replace('-','−')
def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#253549',linewidth=.75)
    ax.tick_params(length=0,pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:fmt(n,2).rstrip('0').rstrip(',.')))
def save(fig,file):
    if ru:file=file.replace('.png','.ru.png')
    fig.savefig(a.parent/'figures'/file,dpi=150)
    plt.close(fig)
def screen(base):
    ef=effects('S')
    q=[('F',1,1),('J',1,2),('D',2,1),('K',2,2)]
    fig,ax=plt.subplots(1,2,figsize=(13.8,6.6),gridspec_kw={'wspace':.31})
    fig.subplots_adjust(left=.126,right=.96,top=.69,bottom=.225)
    fig.text(.035,.905,lang('E0-04    /    Что дают глубина и число кандидатов?', 'E0-04    /    How do lookahead and candidate count affect latency?'),fontsize=18,weight='bold')
    control={'C':lang('CPU без предзагрузки с резервом 4 МиБ', 'Host, no prefetch, 4 MiB reserved'),'A':lang('штатный поиск в графе', 'Stock in-graph lookup')}[base]
    fig.text(.035,.834,lang('Поисковая серия    /    4 запроса    /    Контроль ', 'Screen    /    4 prompts    /    Control ')+base+'    '+control, color=dim)
    palette=LinearSegmentedColormap.from_list('scope',['#864127','#1a2a3e','#087064'])
    bound=max([1]+[abs(float(ef[b,k+base][metric]))for k,_,_ in q for b in bud for metric in ('gain','p95_growth')])
    for axis,metric,factor,title in zip(ax,['gain','p95_growth'],[1,-1],[lang('Сокращение времени шага, %', 'Step time reduction, %'),lang('Рост p95, %', 'p95 increase, %')]):
        values=np.array([[float(ef[b,k+base][metric])for b in bud]for k,_,_ in q])
        axis.imshow(values*factor,cmap=palette,norm=TwoSlopeNorm(0,-bound,bound),aspect='auto')
        axis.set_title(title,loc='left',pad=14,weight='bold',size=13)
        axis.set_xticks(range(4),['768','1 024','1 025','1 536'])
        axis.set_yticks(range(4),[f'{k}    {h} × {w}' for k,h,w in q])
        axis.tick_params(length=0,pad=8)
        axis.spines[:].set_visible(False)
        for t in [.5,1.5,2.5]:
            axis.axhline(t,color=bg,lw=3)
            axis.axvline(t,color=bg,lw=3)
        for (i,j),v in np.ndenumerate(values):
            axis.text(j,i,fmt(v,2,True),ha='center',va='center',weight='bold',size=11)
        axis.set_xlabel(lang('Бюджет кэша, МиБ', 'Cache budget, MiB'),labelpad=9,color=dim)
    fig.text(.035,.065,lang('Строки обозначают глубину × число кандидатов. Бирюзовый цвет означает улучшение, оранжевый означает ухудшение.', 'Rows show lookahead × candidates. Teal indicates improvement. Orange indicates regression.'),color=dim,fontsize=10)
    save(fig,'screen_'+base+'.png')
def final():
    ef=effects('V')
    ss=summary('V')
    dec={int(r['budget']):r for r in table('decision')}
    fig,axes=plt.subplots(1,2,figsize=(13.6,6.1),gridspec_kw={'wspace':.51})
    fig.subplots_adjust(left=.13,right=.88,top=.72,bottom=.26)
    fig.text(.034,.90,lang('E0-04    /    Проверка выбранных настроек на новых запросах', 'E0-04    /    Testing the selected settings on held-out prompts'),fontsize=17,weight='bold')
    fig.text(.034,.825,lang('RTX 3060    /    OLMoE Q4_K_M    /    6 новых запросов    /    2 повтора    /    точные маршруты', 'RTX 3060    /    OLMoE Q4_K_M    /    6 new prompts    /    2 repeats    /    exact routes'),color=dim)
    for ax,c,title in zip(axes,['WF','WA'],[lang('Экономия к опорному F, %', 'Savings vs reference F, %'),lang('Экономия к штатному A, %', 'Savings vs stock A, %')]):
        style(ax);ax.axvline(0,color=dim,lw=1)
        ax.set_title(title,loc='left',pad=16,size=13,weight='bold')
        for i,b in enumerate(bud):
            r=ef[b,c]
            lo,hi,v=[float(r[col]) for col in ['low','high','gain']]
            color=teal if lo>0 else amber if hi<0 else purple
            ax.hlines(i,lo,hi,color=color,lw=2.3)
            ax.scatter(v,i,s=51,color=color,zorder=3)
            ax.text(1.055,i,fmt(v,2,True)+'%',transform=ax.get_yaxis_transform(),va='center',color=color,weight='bold')
        ax.set_yticks(range(4),[f'{b:,}'.replace(',',' ')+'   /   '+dec[b]['W'] for b in bud])
        ax.set_ylim(3.55,-.55);ax.margins(x=.08)
        ax.set_xlabel(lang('Положительный эффект сокращает время', 'Positive values mean shorter steps'),labelpad=11,color=dim,fontsize=10)
    fig.text(.034,.105,lang('В строках указаны бюджет в МиБ и выбранный режим. F = 1 × 1, J = 1 × 2, D = 2 × 1, K = 2 × 2 (глубина × кандидаты).', 'Rows show MiB and the selected arm. F = 1 × 1, J = 1 × 2, D = 2 × 1, K = 2 × 2 (lookahead × candidates).'),color=dim,fontsize=10)
    fig.text(.034,.052,lang('Отрезки показывают парные бутстрэп-интервалы 95%. Основное сравнение слева при 1 024 МиБ.', 'Lines show paired 95% bootstrap intervals. Primary comparison on the left at 1 024 MiB.'),color=dim,fontsize=10)
    save(fig,'validation.png')
def transfers():
    ss=summary('S')
    fig,axes=plt.subplots(1,2,figsize=(13.6,5.9),gridspec_kw={'wspace':.25})
    fig.subplots_adjust(left=.102,right=.95,top=.73,bottom=.25)
    fig.text(.034,.90,lang('E0-04    /    Сколько промахов удалось обслужить заранее?', 'E0-04    /    How many misses did prefetch cover?'),fontsize=17,weight='bold')
    fig.text(.034,.828,lang('Поисковая серия    /    Доля использованных ранних передач и отказы защиты слотов', 'Screen    /    Share of misses covered and candidates rejected by slot guards'),color=dim)
    for ax,metric,title in zip(axes,['coverage','rejected'],[lang('Покрытие промахов, %', 'Misses covered, %'),lang('Отказы среди кандидатов, %', 'Candidates rejected, %')]):
        style(ax)
        ax.set_title(title,loc='left',pad=13,weight='bold')
        for i,(k,color) in enumerate(zip('FJDK',[grey,teal,purple,amber])):
            vals=[]
            for b in bud:
                r=ss[b,k]
                vals.append(float(r['coverage']) if metric=='coverage' else 100*int(r['unsafe'])/(int(r['unsafe'])+int(r['attempt'])))
            ax.barh(np.arange(4)+.19*(i-1.5),vals,height=.158,label=k,color=color)
        ax.set_yticks(range(4),['768','1 024','1 025','1 536'])
        ax.invert_yaxis();ax.set_ylabel(lang('Бюджет, МиБ', 'Cache budget, MiB'),color=dim,labelpad=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.099))
    fig.text(.034,.052,lang('F = 1 × 1, J = 1 × 2, D = 2 × 1, K = 2 × 2 (глубина × кандидаты). Отказ защиты предотвращает перезапись нужных весов.', 'F = 1 × 1, J = 1 × 2, D = 2 × 1, K = 2 × 2 (lookahead × candidates). Guards protect weights still in use.'),color=dim,fontsize=10)
    save(fig,'coverage.png')
if __name__=='__main__':
    screen('C');screen('A');transfers()
    if (a/'decision.csv').exists():final()
