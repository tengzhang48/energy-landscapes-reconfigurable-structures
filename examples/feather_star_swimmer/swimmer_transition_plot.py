"""Plot stationary states and measured numerical relaxation paths in two projections."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcdefaults()   # run.py also imports plots.py, which changes the defaults

root=Path(__file__).resolve().parent / "results"
def read(file):
    with (root/file).open() as fp:
        return list(csv.DictReader(fp))
s=[r for r in read('swimmer_stationary_points.csv') if r['elements']=='24']
trace=read('swimmer_relaxation_paths.csv')
shapes=np.load(root/'swimmer_stationary_shapes.npz')
_,(a,b)=plt.subplots(1,2,figsize=(10.8,4.65),layout='constrained')
for saddle in sorted({r['saddle'] for r in trace}):
    for sign in ('-1','1'):
        series=[r for r in trace if r['saddle']==saddle and r['sign']==sign]
        z=[float(r['tip_z_mm']) for r in series]
        dz=[float(r['midstrip_z_difference_mm']) for r in series]
        E=[float(r['energy_EI_over_L']) for r in series]
        for ax,x,y in ((a,dz,z),(b,z,E)):
            ax.plot(x,y,color='#719194',lw=1.75,zorder=2)
style={0:('o','#126366','Stable shape'),1:('D','#c85a2d','Index-one saddle'),3:('x','#594683','Planar state, index three')}
for r in s:
    i=int(r['state'])
    v=int(r['index'])
    p=shapes[f'n24_s{i}']
    dz=p[0,12,2]-p[1,12,2]
    z,E=float(r['tip_z_mm']),float(r['energy_EI_over_L'])
    mark,color,_=style[v]
    for ax,x,y in [(a,dz,z),(b,z,E)]:
        ax.scatter(x,y,c=color,marker=mark,s=63,zorder=4)
a.set(xlabel='Height difference of strip midpoints (mm)',ylabel='Height of joined tip (mm)',
      title='Two routes through intermediate shapes',xlim=(-8.6,8.6),ylim=(-19,19))
b.set(xlabel='Height of joined tip (mm)',ylabel='Elastic energy / (EI$_{weak}$/L)',
      title='The same routes projected onto tip height',xlim=(-19,19),ylim=(1.96,3.43))
b.annotate('Opposite strip bends\nshare this point',(0,2.807),(3.9,3.12),
           arrowprops=dict(arrowstyle='-',color='#516366'),fontsize=9)
for ax in (a,b):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.15)
    ax.set_axisbelow(True)
fig=a.figure
handles=[Line2D([0],[0],linestyle='none',marker=m,color=c,label=l,markersize=7) for m,c,l in style.values()]
handles.append(Line2D([0],[0],color='#719194',label='Constrained relaxation',lw=1.75))
fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False,fontsize=9)
fig.suptitle('Two pin-joined strips in the isolated swimmer-arm model',fontsize=15)
fig.savefig(root/'swimmer_transition_graph.png',dpi=165)
