from pathlib import Path
import numpy as np,csv,statistics as st,sys
root=Path('analysis')/('cold' if '--cold' in sys.argv else '.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
def read(n):
    rows=np.genfromtxt(root/('timeline'+n+'.csv'),names=True,delimiter=',')
    assert list(rows['layer'])==list(range(16))
    assert np.all(rows['slot_map_ready']>=rows['request'])
    return rows
c=read('C');d=read('D')
early=[i for i in range(15) if d[i]['early_start']>=0]
assert len(early)>0
assert all(d[i+1]['copy0_start']>=d[i]['early_end']-.5 for i in early)
gaps=[d[i+1]['request']-d[i]['early_end'] for i in early]
costs=[sum(d[i+1][f'copy{j}_end']-d[i+1][f'copy{j}_start'] for j in range(3)) for i in early]
print('early, ready, median slack, median sum of D2D windows',len(early),sum(v>=0 for v in gaps),st.median(gaps),st.median(costs))
first=early[0];end=min(16,first+5)
ink='#e2ecf6'
fig,ax=plt.subplots(figsize=(12,4.6))
fig.patch.set_facecolor('#101826');ax.set_facecolor('#101826');ax.tick_params(colors=ink)
for side in ax.spines.values():side.set_visible(False)
ax.grid(axis='x',color='#26364b');ax.set_axisbelow(True)
fig.suptitle('S01    /    Шаг 33    /    События CUDA    /    '+('Пустой кэш' if '--cold' in sys.argv else 'Автозаполнение'),weight='bold',color=ink,fontsize=15,y=.95)
for data,base in [(c,3),(d,1)]:
    t0=data[first]['request']
    for i in range(first,end):
        r=data[i]
        a=r['request']-t0;b=r['slot_map_ready']-t0
        ax.barh(base,b-a,left=a,height=.48,color='#7393b3')
        ax.text(a,base+.34,'L%d'%i,color=ink,fontsize=9)
        if r['early_start']>=0 and i<end-1:
            ax.barh(0,r['early_end']-r['early_start'],left=r['early_start']-t0,height=.42,color='#50ddce')
            ax.text(r['early_start']-t0,-.46,'L%d'%(i+1),color=ink,fontsize=9)
        if r['copy0_start']>=0:
            for j in range(3):
                left=r[f'copy{j}_start'];right=r[f'copy{j}_end']
                ax.barh(base,right-left,left=left-t0,height=.48,color='#ecaa62')
ax.set_yticks([3,1,0],['C   Основной поток','D   Основной поток','D   Предзагрузка'])
ax.set_ylim(-.72,4);ax.set_xlabel('мкс от запроса первого показанного слоя каждого режима',color=ink)
leg=ax.legend(handles=[Patch(color=c,label=t) for c,t in [('#7393b3','Подготовка слота'),('#50ddce','Ранняя копия в VRAM'),('#ecaa62','Копии внутри GPU')]],frameon=False,labelcolor=ink,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.4))
fig.text(.03,.025,'Отдельный прогон с событиями. Промежутки между окнами включают вычисления и накладные расходы.',color=ink,fontsize=9)
fig.tight_layout(rect=(0,.08,1,.95));fig.savefig(root/'timeline.png',dpi=150)
