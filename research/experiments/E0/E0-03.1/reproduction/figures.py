"""Figures for the local E0-03.1 report. All plotted numbers come from the tables."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator

import sys
ru = '--ru' in sys.argv
base = Path(__file__).resolve().parents[1]
a = base/'data'
def label(en, russian):
    return russian if ru else en

def table(f):
    with open(a/(f+'.csv'),encoding='utf8') as fp:return list(csv.DictReader(fp))
def effects(tag):return {r['test']+r['base']:r for r in table(tag+'_effects')}
ink,dim,grey,teal,amber,purple='#ecf4ff','#b4c5d6','#819ebb','#52e3cd','#ffa56f','#b8a0ff'
plt.rcParams.update({'figure.facecolor':'#0b1321','axes.facecolor':'#0b1321','font.family':'DejaVu Sans',
'axes.labelcolor':ink,'text.color':ink,'axes.titlecolor':ink,'xtick.color':dim,'ytick.color':ink,'font.size':11})
def fmt(n,d=2,sign=False):
    return format(float(n),('+' if sign else '')+'.'+str(d)+'f').replace('.',',' if ru else '.').replace('-','−')
def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#253549',linewidth=.75)
    ax.tick_params(length=0,pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:fmt(n,2).rstrip('0').rstrip(',.' )))
def save(fig,file):
    if ru:
        file = file.replace('.png','.ru.png')
    fig.savefig(base/'figures'/file,dpi=150)
    plt.close(fig)
def screen():
    t2=effects('T2');s=effects('T134');y=effects('T5')
    points=[(label('T2    Known slots   /   H','T2    Готовые слоты   /   H'),t2['QH']),(label('T1    Plan only   /   G','T1    Только план   /   G'),s['PG']),
            (label('T3    Fused kernel   /   H','T3    Объединение ядер   /   H'),s['KH']),(label('T4    Later wait   /   H','T4    Перенос ожидания   /   H'),s['LH']),
            (label('T5    Hybrid   /   H','T5    Гибрид   /   H'),y['YH']),(label('T5    Hybrid   /   F','T5    Гибрид   /   F'),y['YF'])]
    fig,ax=plt.subplots(figsize=(12.9,6.0))
    fig.subplots_adjust(left=.30,right=.84,top=.75,bottom=.21)
    fig.text(.04,.90,label('E0-03.1    /    What changed decode time?','E0-03.1    /    Что изменило время шага?'),size=17,weight='bold')
    fig.text(.04,.821,label('Time saved vs indicated control, %     ·     8 prompts     ·     2 repeats','Сокращение времени относительно указанного контроля, %     ·     8 запросов     ·     2 повтора'),color=dim)
    style(ax)
    ax.axvline(0,color=dim,lw=1)
    for i,(_,row) in enumerate(points):
        v=float(row['gain']);lo=float(row['low']);hi=float(row['high'])
        color=teal if lo>0 else amber if hi<0 else purple
        ax.hlines(i,lo,hi,color=color,lw=2.2)
        ax.scatter(v,i,s=48,color=color,zorder=3)
        ax.text(1.05,i,fmt(v,2,True)+'%',transform=ax.get_yaxis_transform(),va='center',color=color,weight='bold')
    ax.set_yticks(range(len(points)),[item[0] for item in points])
    ax.set_ylim(len(points)-.5,-.5)
    ax.margins(x=.08)
    fig.text(.04,.098,label('H   original GPU prefetch      ·      G   GPU on demand      ·      F   host scheduling','H   исходная предзагрузка на GPU      ·      G   GPU без предзагрузки      ·      F   управление на CPU'),color=dim,fontsize=10)
    fig.text(.04,.046,label('Lines show 95% intervals. Purple intervals cross zero. CUDA Graph capture was disabled for all T5 runs.','Отрезки показывают интервалы 95%. Фиолетовый цвет отмечает пересечение нуля. Для T5 захват CUDA Graphs отключён.'),color=dim,fontsize=10)
    save(fig,'screen.png')
def final():
    winner=json.loads((a/'selection.json').read_text())['winner']
    mod=label('Fused kernel','Объединение ядер') if winner=='K' else label('Later wait','Позднее ожидание')
    tags='AFH'+winner
    summary={r['arm']:r for r in table('T6_summary')}
    pairs=table('T6_paired')
    eff=effects('T6')
    fig,(x,y)=plt.subplots(1,2,figsize=(13.6,5.75),gridspec_kw={'wspace':.31})
    fig.subplots_adjust(left=.18,right=.95,top=.73,bottom=.22)
    for ax in [x,y]:style(ax)
    fig.text(.032,.90,label('E0-03.1    /    T6     ·     Held-out prompts','E0-03.1    /    T6     ·     Проверка на новых запросах'),size=17,weight='bold')
    fig.text(.032,.826,label('RTX 3060    /    OLMoE Q4_K_M    /    cache 1,024 MiB    /    exact next-layer routes','RTX 3060    /    OLMoE Q4_K_M    /    кэш 1 024 МиБ    /    известный маршрут следующего слоя'),color=dim)
    x.set_title(label('Time per step, ms   /   lower is better','Время шага, мс   /   меньше лучше'),loc='left',pad=14)
    v=[float(summary[k]['mean_ms']) for k in tags]
    names=[label('A    Stock','A    Штатный'),label('F    Host scheduling','F    Управление CPU'),label('H    Original GPU','H    Исходный GPU'),winner+'    '+mod]
    bars=x.barh(names,v,color=[grey,teal,grey,purple],height=.60)
    x.bar_label(bars,labels=[fmt(t,3) for t in v],padding=6,color=ink)
    x.set_xlim(0,max(v)*1.24);x.invert_yaxis()
    y.set_title(label('Extra time vs F, ms per step','Время сверх F, мс/шаг'),loc='left',pad=14)
    for i,r in enumerate(pairs):
        orig=float(r['H'])-float(r['F']);new=float(r[winner])-float(r['F'])
        y.hlines(i,orig,new,color=grey,linewidth=1.5)
        y.scatter(orig,i,color=grey,s=36,zorder=3)
        y.scatter(new,i,color=purple,s=24,zorder=4)
    y.set_yticks(range(len(pairs)),[r['prompt'] for r in pairs],fontsize=9)
    y.invert_yaxis();y.axvline(0,color=teal,linewidth=1.2);y.margins(x=.09)
    y.text(0,-.15,label('●  H   original GPU','●  H   исходный GPU'),color=dim,transform=y.transAxes)
    y.text(.52,-.15,'●  '+winner+label('   modified GPU','   модификация'),color=purple,transform=y.transAxes)
    fig.text(.032,.107,label('12 held-out prompts   /   4 repeats   /   128 steps','12 новых запросов   /   4 повтора   /   128 шагов'),color=dim)
    obj=eff[winner+'F']
    fig.text(.032,.048,label('Time reduction for ','Сокращение времени ')+winner+label(' vs F    ',' к F    ')+fmt(obj['gain'],2,True)+'%     ·     95%  ['+fmt(obj['low'])+'% … '+fmt(obj['high'])+'%]',color=ink)
    save(fig,'final.png')
if __name__=='__main__':
    screen()
    final()
