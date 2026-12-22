"""Plot model setup, computed landscapes and digitized source comparisons."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from elastica import Elastica, EI
from mechanics import MM

HERE = Path(__file__).resolve().parent
LEFT = '#126789'
RIGHT = '#a4492d'
GRAY = '#58636e'
DARK = '#182833'
COLORS = {'LES':LEFT,'HES':RIGHT}
ROUTES = {'left_pass':LEFT,'right_pass':RIGHT}

plt.rcParams.update({
    'font.size':10, 'axes.titlesize':11, 'axes.labelsize':10,
    'axes.spines.top':False, 'axes.spines.right':False,
    'text.color':DARK, 'axes.labelcolor':DARK,
    'axes.titlecolor':DARK, 'xtick.color':DARK, 'ytick.color':DARK,
    'grid.alpha':.22, 'axes.axisbelow':True, 'legend.frameon':False,
})


def save(fig, name):
    fig.savefig(HERE/name,dpi=175,facecolor='white')
    plt.close(fig)


def shape(ax, model, q, *, color=DARK, lw=2.3, ls='-', label=None):
    xy = MM * model.centerline(np.array(q[:model.n]))
    ax.plot(*xy.T,color=color,lw=lw,ls=ls,label=label)


def clamp(ax,x,y):
    ax.plot([x,x],[y-2,y+2],color=DARK,lw=2.7,zorder=5)


def draw_setup(data, model):
    q = data['offsets']['0.5']['states']['down']['z']
    fig, (ax,key) = plt.subplots(1,2,figsize=(10.4,4.05),width_ratios=[1.55,1],layout='constrained')
    ax.set_title('Clamped beam and probe travel, h/S = 0.40, v/S = 0.50',loc='left')
    ax.plot([0,100],[0,0],color=GRAY,lw=1,alpha=.6,ls='--')
    ax.text(84,2.5,'straight reference',color=GRAY,ha='center',fontsize=9)
    shape(ax,model,q)
    clamp(ax,0,0)
    clamp(ax,60,-50)
    for side,xp in [('LES',.10),('HES',.50)]:
        item = data['offsets']['0.5']['probes'][side]
        y = MM*item['y0']
        x = MM*xp
        co = COLORS[side]
        ax.annotate('',xy=(x,y-.3),xytext=(x,y-13),
                    arrowprops=dict(arrowstyle='-|>',color=co,lw=2.2))
        ax.text(x-2,y-9,side,color=co,ha='right',va='center')
    ax.annotate('',xy=(60,10),xytext=(100,10),
                arrowprops=dict(arrowstyle='<->',color=GRAY,lw=1))
    ax.text(80,12,'h = 40 mm',ha='center',color=GRAY)
    ax.annotate('',xy=(68,-50),xytext=(68,0),
                arrowprops=dict(arrowstyle='<->',color=GRAY,lw=1))
    ax.text(70,-23,'v = 50 mm',color=GRAY)
    ax.set(xlim=(-7,103),ylim=(-70,20),xlabel='x (mm)',ylabel='y (mm)')
    ax.set_aspect('equal')
    ax.grid(True)
    key.axis('off')
    key.text(.02,.88,'Spring steel',fontweight='bold',fontsize=13)
    key.text(.02,.79,'S = 100 mm  •  b = 12.7 mm  •  t = 50 µm')
    key.text(.02,.70,f'E = 194 GPa  •  EI = {EI:.4g} N m²')
    key.text(.02,.46,'Each probe starts at first contact.\nThe controlled displacement D is upward.\nThe other probe is absent.',linespacing=1.45)
    key.text(.02,.18,f'{model.n} sine coefficients describe the tangent.\nBoth end angles and positions are prescribed.',linespacing=1.45)
    save(fig,'setup.png')


def draw_phase(data, ref):
    fig, ax = plt.subplots(figsize=(7.1,5.3),layout='constrained')
    phase = sorted(data['phase'], key=lambda p:p['h'])
    h = 100*np.array([p['h'] for p in phase])
    b = 100*np.array([p['numerical'] for p in phase])
    e = 100*np.array([p['exact'] for p in phase])
    xx = np.linspace(0,100,301)
    chord = 100*np.sqrt(1-(1-xx/100)**2)
    ax.fill_between(h,0,b,color='#ece3d4',alpha=.75)
    ax.fill_between(h,b,np.interp(h,xx,chord),color='#e2eef2',alpha=.9)
    ax.fill_between(xx,chord,100,color='#e7eedb',alpha=.9)
    xy = np.array(sorted(ref['phase_theory']))
    ax.plot(*xy.T,ls=':',color='#594572',lw=2.1,label='Paper theory, digitized')
    ax.plot(h,b,lw=1.8,color=DARK,label='Numerical loss of free-mode stiffness')
    ax.scatter(h[::4],e[::4],s=16,facecolors='white',edgecolors=DARK,lw=.9,label='Exact full-period elastica')
    ax.plot(xx,chord,ls='--',lw=1.3,color=GRAY,label='Clamp chord = beam length')
    for label,marker,col in [('bistable','o',RIGHT),('monostable','^',LEFT)]:
        xy = np.array(ref['phase_experiment'][label])
        ax.scatter(*xy.T,marker=marker,facecolors='none',edgecolors=col,s=43,lw=1.35,
                   label=f'Paper experiment, {label}')
    ax.text(47,30,'Two wells',ha='center')
    ax.text(73,79,'One well',ha='center')
    ax.text(28,83,'Chord longer\nthan the beam',ha='center')
    ax.legend(loc='upper left',bbox_to_anchor=(1.00,1.02),fontsize=8)
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Horizontal shortening h/S (%)',
           ylabel='Vertical offset v/S (%)',title='Free planar buckling boundary')
    ax.grid(True)
    save(fig,'phase.png')


def unpack_route(item, name):
    states = item['states']
    paths = {p['destination']:p for p in item['paths'][name]}
    n = len(paths['down']['params'][0])
    coeffs = np.vstack([paths['down']['params'][::-1],states[name]['z'][:n],paths['up']['params']])
    es = np.r_[paths['down']['energy_mJ'][::-1],states[name]['energy_mJ'],paths['up']['energy_mJ']]
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(coeffs,axis=0),axis=1))]
    return s/s[-1], es-states['down']['energy_mJ'], coeffs, len(paths['down']['params'])


def draw_landscape(data):
    f, axs = plt.subplots(2,2,figsize=(9.9,6.7),layout='constrained')
    for ax,key in zip(axs[0],('0.0','0.5')):
        item = data['offsets'][key]
        for i,(route,col) in enumerate(ROUTES.items()):
            s,e,_,mid = unpack_route(item,route)
            ax.plot(s,e,color=col,lw=2,ls='-' if i==0 else '--',label=('Left','Right')[i]+' saddle')
            ax.scatter(s[mid],e[mid],color=col,marker='D',s=23,zorder=5)
            if key == '0.5':
                ax.annotate('D',(s[mid],e[mid]),xytext=(5,4),textcoords='offset points',c=col,fontsize=8)
        ax.scatter([0,1],[0,0],c=DARK,s=22,zorder=4)
        if key == '0.5':
            for x,text in [(0,'A'),(1,'E')]:
                ax.annotate(text,(x,0),xytext=(3,7),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Fraction of path traveled',ylabel='Elastic energy above either well (mJ)',
               title=f'Unloaded downhill paths, v/S = {key}')
        ax.grid(True)
        ax.legend(loc='upper right',fontsize=8)
    item = data['offsets']['0.5']
    ax = axs[1,0]
    for name,col in ROUTES.items():
        _,_,a,mid = unpack_route(item,name)
        ax.plot(a[:,0],a[:,1],c=col,lw=2)
        ax.scatter(a[mid,0],a[mid,1],c=col,marker='D',s=23,zorder=4)
    for name,text in [('down','Prepared well'),('up','Opposite well')]:
        a = item['states'][name]['z']
        ax.scatter(a[0],a[1],c=DARK,s=22,zorder=4)
        ax.annotate(text,(a[0],a[1]),xytext=(6,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='First sine coefficient (rad)',ylabel='Second sine coefficient (rad)',
           title='Projection of the two paths, v/S = 0.5',xlim=(-1.40,-.64))
    ax.grid(True)
    ax = axs[1,1]
    v = np.array([float(k)*100 for k in data['offsets']])
    for i,(name,col) in enumerate(ROUTES.items()):
        barrier = [x['states'][name]['energy_mJ']-x['states']['down']['energy_mJ'] for x in data['offsets'].values()]
        side = ('LES','HES')[i]
        work = [x['probes'][side]['fold']['work_mJ'] for x in data['offsets'].values()]
        ax.plot(v,barrier,color=col,marker='o',ms=3,lw=1.3,label=f'{side} route barrier')
        ax.plot(v,work,color=col,ls='--',lw=1.5,marker='s',mfc='white',ms=4,label=f'{side} work to fold')
    ax.set(xlabel='Vertical offset v/S (%)',ylabel='Energy or actuator work (mJ)',
           title='Intrinsic route barrier and driven work')
    ax.legend(fontsize=8,ncols=2,loc='lower left')
    ax.grid(True)
    save(f,'landscape.png')


def draw_response(data, ref):
    fig, axs = plt.subplots(2,2,figsize=(10.8,6.8),layout='constrained')
    for ax,key,pan,curves in zip(axs[0],('0.0','0.5'),('E','F'),
                                  [('blue_E','red_E'),('blue_F','red_F')]):
        for side,code in zip(('LES','HES'),curves):
            co = COLORS[side]
            p = data['offsets'][key]['probes'][side]
            k = p['fold']['row_before']
            d = np.r_[p['D_mm'][:k+1],p['fold']['D_mm']]
            f = np.r_[p['F_N'][:k+1],p['fold']['F_N']]
            symmetric_les = side == 'LES' and key == '0.0'
            ax.plot(d,f,c=co,lw=2.1,ls='--' if symmetric_les else '-',
                    zorder=3 if symmetric_les else 2,label=f'Model {side}')
            r = np.array(ref[code])
            r = r[r[:,0]>=0]
            ax.plot(*r.T,marker='o',ms=3,mfc='white',mew=.8,lw=.9,markeredgecolor=co,
                    color=co,ls=':',label=f'FEA {side}, digitized')
            for name,marker,letter in [('peak','^','B'),('fold','s','C')]:
                event = p[name]
                ax.scatter(event['D_mm'],event['F_N'],c=co,marker=marker,s=35,zorder=5,edgecolor='white',lw=.6)
                if key == '0.5':
                    offset = (-9,-3) if name == 'fold' else (-5,-11)
                    ax.annotate(letter,(event['D_mm'],event['F_N']),
                                xytext=offset if side == 'HES' else (5,5),
                                ha='right' if side == 'HES' else 'left',
                                c=co,textcoords='offset points',fontsize=8,zorder=6)
        if key == '0.5':
            ax.annotate('A',(0,0),xytext=(4,6),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Probe stroke from contact (mm)',ylabel='Vertical reaction (N)',
               title=f'Fig. 2{pan}  •  v/S = {key}',ylim=(-.018,.67))
        ax.legend(fontsize=8,ncols=2,loc='upper right')
        ax.grid(True)
    for ax,name,fig_id,paper,event,unit in zip(
        axs[1],('F_N','D_mm'),('G','H'),('force_peak_G','stroke_H'),('peak','fold'),('N','mm')
    ):
        v = np.array([float(k)*100 for k in data['offsets']])
        for side,co in COLORS.items():
            m = [x['probes'][side][event][name] for x in data['offsets'].values()]
            ax.plot(v,m,lw=1.9,c=co,label=f'Model {side}')
            ax.scatter(v,ref[paper][f'FEA {side}'],edgecolor=co,facecolor='none',s=29,marker='o')
            ax.scatter(v,ref[paper][f'Exp {side}'],c=co,s=27,marker='x')
        for k,mark in [('FEA','o'),('Exp','x')]:
            if mark=='x':
                ax.scatter(-10,ref[paper][f'{k} center'],color=GRAY,s=28,marker=mark)
            else:
                ax.scatter(-10,ref[paper][f'{k} center'],edgecolor=GRAY,facecolor='none',s=28,marker=mark)
        ax.scatter(-10,data['center']['bifurcation'][name],color=DARK,marker='+',s=40,zorder=5)
        key = [
            Line2D([],[],color=GRAY,marker='o',mfc='none',ls='',label='Paper FEA'),
            Line2D([],[],color=GRAY,marker='x',ls='',label='Paper experiment'),
            Line2D([],[],color=DARK,marker='+',ls='',label='Model center first instability'),
        ]
        ax.set(xticks=[-10,*v],xticklabels=['Center',*[str(int(x)) for x in v]],xlabel='Vertical offset v/S (%)',
               ylabel=f'{("Peak force" if fig_id=="G" else "Fold stroke")} ({unit})',
               title=f'Fig. 2{fig_id}  •  Offset series')
        legend_pos = dict(loc='lower left',bbox_to_anchor=(.16,.02)) if fig_id=='G' else dict(loc='upper right')
        ax.legend(handles=[*ax.lines,*key],fontsize=8,ncols=2,**legend_pos)
        ax.grid(True)
    save(fig,'response.png')


def draw_compare_shapes(data, model, ref):
    fig, axs = plt.subplots(2,3,figsize=(10.2,6.7),layout='constrained')
    for i,ax in enumerate(axs.flat):
        key=('0.0','0.5')[i//3]
        side=('Free rest','LES','HES')[i%3]
        co=COLORS.get(side,DARK)
        model_data=data['offsets'][key]
        xy = np.array(ref['centerlines_D_mm'][i])
        ax.plot(*xy[::4].T,color=GRAY,lw=0,marker='.',ms=2.2,zorder=4,alpha=.8,label='FEA trace')
        if side == 'Free rest':
            shape(ax,model,model_data['states']['down']['z'],color=co,label='Model rest state')
        else:
            p = model_data['probes'][side]
            shape(ax,model,p['peak']['z'],color=co,ls='--',lw=1.3,label='Model force peak')
            shape(ax,model,p['fold']['z'],color=co,lw=1.7,label='Model displacement fold')
            ax.scatter(MM*p['xp'],MM*p['fold']['z'][-1],marker='^',c=co,s=20,zorder=6)
        clamp(ax,0,0)
        clamp(ax,60,-100*float(key))
        ax.legend(fontsize=7.5,loc='lower left')
        ax.set(xlim=(-4,64),ylim=(-72,22),aspect='equal',title=f'v/S = {key}  •  {side}',
               xlabel='x (mm)' if i>=3 else None,ylabel='y (mm)' if i%3==0 else None)
        ax.grid(True)
    save(fig,'shapes_comparison.png')


def draw_snapshots(data, model):
    fig, axs = plt.subplots(2,4,figsize=(10.3,5.9),layout='constrained')
    item = data['offsets']['0.5']
    for j,side in enumerate(('LES','HES')):
        p = item['probes'][side]
        k = 'left_pass' if side=='LES' else 'right_pass'
        co = COLORS[side]
        panels = [
            (('A  Prepared well' if j==0 else 'E  Opposite well'),
             item['states']['down' if j==0 else 'up']['z'],None),
            ('B  Force peak',p['peak']['z'],p['peak']),
            ('C  Displacement fold',p['fold']['z'],p['fold']),
            ('D  Free saddle',item['states'][k]['z'],None),
        ]
        for i,(name,z,probe) in enumerate(panels):
            ax=axs[j,i]
            shape(ax,model,z,color=co)
            clamp(ax,0,0)
            clamp(ax,60,-50)
            if probe:
                x,y=MM*p['xp'],MM*z[-1]
                ax.plot([x,x],[y-10,y],c=DARK,lw=1.6)
                ax.scatter(x,y,c=DARK,marker='^',s=17)
                ax.text(57,-67,f'D = {probe["D_mm"]:.2f} mm',ha='right',fontsize=7.5)
            caption = 'Unloaded continuation' if name.startswith('D') else name
            ax.set_title(name,loc='left')
            if i == 3:
                ax.text(30,-67,caption,ha='center',fontsize=7.5)
            if i==0:
                ax.set_ylabel(f'{side}  •  y (mm)')
            if j==1:
                ax.set_xlabel('x (mm)')
            ax.set(xlim=(-3,64),ylim=(-70,7),aspect='equal',xticks=[0,30,60],yticks=[-60,-30,0])
            ax.grid(True)
    save(fig,'snapshots.png')


def plot(data):
    ref = json.loads((HERE/'fig2_readings.json').read_text())
    model = Elastica(data['n'])
    draw_setup(data,model)
    draw_phase(data,ref)
    draw_landscape(data)
    draw_response(data,ref)
    draw_compare_shapes(data,model,ref)
    draw_snapshots(data,model)
