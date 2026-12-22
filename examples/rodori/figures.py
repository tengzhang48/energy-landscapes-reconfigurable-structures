"""Regenerate static figures from archived equilibria, photos are not embedded."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from rod import LEANZA

BLUE = '#196782'
TEAL = '#15867d'
RED = '#b64438'
PURPLE = '#76588a'
MUTED = '#647982'
DARK = '#172c36'
ORANGE = '#b47036'
COLORS = [BLUE,TEAL,PURPLE,RED]

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':DARK,'axes.titlecolor':DARK,
                     'text.color':DARK,'axes.edgecolor':'#8b9fa6','xtick.color':DARK,'ytick.color':DARK,
                     'figure.dpi':150,'savefig.facecolor':'white'})


def arr(folder, name):
    return np.genfromtxt(folder/name, delimiter=',', names=True, dtype=None, encoding='utf8')


def save(fig, destination):
    fig.savefig(destination, dpi=175, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def branch(folder, paper, key, kind):
    return arr(folder,f'{paper}_{key}_{kind}.csv')


def traces(folder, directory, normalized):
    data = arr(folder,'leanza_fig2c_digitized.csv')
    figure, axes = plt.subplots(2,2,figsize=(10.3,7.5),sharex=True,sharey=True,layout='constrained')
    title = 'Single rods under cyclic compression'
    figure.suptitle(title, x=.05, ha='left', fontsize=18, fontweight='bold')
    onsets = summary_onsets(folder)
    for key, ax in zip(LEANZA,axes.flat):
        sample = data[np.isclose(data['natural_turns'],float(key))]
        for label, color, style in [('experiment loading',RED,'-'),('experiment unloading',ORANGE,'-.'),
                                    ('paper model',MUTED,'--')]:
            r = sample[sample['source']==label]
            ax.plot(r['shortening_over_length'],r['force_normalized' if normalized else 'force_N'],
                    color=color,ls=style,lw=1.8,alpha=.90)
        for name in ('planar','switched','winding'):
            r=branch(folder,'leanza',key,name)
            if name == 'winding' and key=='0.5':
                continue
            valid=(r['shortening_over_length']<=1.000001)
            delta=r['shortening_over_length']
            P=r['force_N']/(.078 if normalized else 1)
            if name == 'winding':
                ax.plot(np.where(valid & (r['index']==0),delta,np.nan),P,color=PURPLE,ls=':',lw=2.2)
                continue
            if name == 'planar':
                valid &= delta <= onsets[key] + .003
                # Draw the axial approach to Euler buckling at the origin.
                ax.plot([0,delta[0]],[0,P[0]],color=BLUE,lw=2.0)
            ax.plot(np.where(valid & (r['index']==0),delta,np.nan),P,color=BLUE,lw=2)
            ax.plot(np.where(valid & (r['index']>0),delta,np.nan),P,color=BLUE,ls='--',lw=2)
        if key == '1.27':
            r=branch(folder,'leanza',key,'downhill')
            gap = r['nonlocal_self_distance_m'] >= np.hypot(LEANZA[key].height,LEANZA[key].thickness)
            P = r['force_N']/(.078 if normalized else 1)
            ax.plot(np.where(gap,r['shortening_over_length'],np.nan),P,color=TEAL,lw=1.8)
        ax.axhline(0,color='#a2afb2',lw=.7)
        ax.set_title(f'Natural turns {float(key):.2f}',loc='left',fontweight='bold')
        ax.set_xlim(0,1.005)
        ax.set_ylim((-4.05,2.3) if normalized else (-.315,.179))
        ax.grid(axis='y',alpha=.23)
    for ax in axes[:,0]:
        ax.set_ylabel('Compressive force / reference' if normalized else 'Compressive force (N)')
    for ax in axes[-1]:
        ax.set_xlabel('End shortening Δ/L')
    legends = [('Experiment, loading',RED,'-'),('Experiment, unloading',ORANGE,'-.'),
               ('Paper rod model',MUTED,'--'),('This model, index 0',BLUE,'-'),
               ('This model, index ≥1',BLUE,'--'),('Winding branch, self-crossing',PURPLE,':'),
               ('3D folded branch with clearance',TEAL,'-')]
    axes[0,0].legend([Line2D([],[],color=c,ls=s,lw=2) for _,c,s in legends],[a for a,_,_ in legends],
                    frameon=False,fontsize=8.0,ncol=2,loc='lower left',columnspacing=1.)
    if normalized:
        axes[1,0].text(.98,.02,'Divisors: experiment 0.048 N\nPaper and this model 0.078 N',ha='right',va='bottom',
                       transform=axes[1,0].transAxes,fontsize=8)
    save(figure,directory/('fig2c_normalized.png' if normalized else 'fig2c_dimensional.png'))


def summary_onsets(folder):
    cases = json.loads((folder/'summary.json').read_text())['cases']['leanza']
    return {k:v['onset'] for k,v in cases.items()}


def clamps(ax, x, z, half=.009):
    for h in (0,z):
        ax.plot([x-half,x+half],[h,h],color=DARK,lw=3,solid_capstyle='butt')


def setup(directory):
    fig, axes = plt.subplots(1,2,figsize=(10.2,4.7),layout='constrained')
    fig.suptitle('Geometry and imposed controls',x=.04,ha='left',fontsize=18,fontweight='bold')
    ax=axes[0]
    length=.2
    ax.plot(np.full(33,-.025),np.linspace(0,length,33),color=BLUE,lw=1.5,marker='.',ms=3)
    clamps(ax,-.025,length)
    th=np.linspace(0,np.pi,33)
    radius=length/np.pi
    drawn=np.c_[radius*np.sin(th),radius*(1-np.cos(th))] + [.01,.032]
    ax.plot(drawn[:,0],drawn[:,1],color=TEAL,lw=2,marker='.',ms=3)
    ax.text(.035,.173,'Stress-free reference\n0.50 natural turns',fontsize=9)
    ax.annotate('',xy=(-.025,.202),xytext=(-.025,.237),arrowprops={'arrowstyle':'-|>','color':RED,'lw':2})
    ax.text(-.016,.218,'Δ',color=RED,fontsize=14)
    ax.annotate('',xy=(-.145,.2),xytext=(-.145,0),arrowprops={'arrowstyle':'<->','color':MUTED})
    ax.text(-.15,.1,'200 mm',rotation=90,va='center',ha='right',fontsize=10)
    ax.text(-.083,.097,'Clamped\nand coaxial',ha='center',fontsize=9)
    ax.text(-.144,-.027,'h × t = 2.2 × 0.55 mm · E = 2.6 GPa · ν = 0.33',fontsize=9)
    ax.set_title('Leanza single rod',loc='left',fontweight='bold')
    ax.set(xlim=(-.17,.09),ylim=(-.04,.247),aspect='equal')
    ax.axis('off')
    ax=axes[1]
    # The paper depicts four rods per type. Pitch was unavailable. The line
    # positions show grouping and plausible slot order, not dimensional pitch.
    l=.2513
    color_order=[BLUE,BLUE,PURPLE,PURPLE,TEAL,TEAL,TEAL,TEAL,PURPLE,PURPLE,BLUE,BLUE]
    for x,c in zip(np.linspace(-.11,.11,12),color_order):
        ax.plot([x,x],[0,l],color=c,lw=2)
    for h in (0,l):
        ax.plot([-.12,.12],[h,h],color=DARK,lw=5,solid_capstyle='butt')
    ax.annotate('',xy=(0,l+.002),xytext=(0,l+.041),arrowprops={'arrowstyle':'-|>','color':RED,'lw':2})
    ax.text(.006,l+.017,'Δ',color=RED,fontsize=14)
    ax.annotate('',xy=(.14,l),xytext=(.14,0),arrowprops={'arrowstyle':'<->','color':MUTED})
    ax.text(.145,l/2,'251.3 mm',rotation=90,va='center',fontsize=10)
    for i, (c, turns, aspect) in enumerate([(TEAL,2,6),(PURPLE,1.6,4),(BLUE,1.32,4)]):
        ax.text(-.12,-.023-i*.015,f'Type {i+1} · {turns:.2f} turns · h/t = {aspect}',color=c,fontsize=9)
    ax.text(.13,-.015,'t = 0.60 mm',ha='right',va='top',fontsize=9)
    ax.text(.13,-.054,'Pitch schematic',ha='right',va='top',fontsize=9)
    ax.set_title('Lee parallel rods',loc='left',fontweight='bold')
    ax.set(xlim=(-.15,.17),ylim=(-.065,.302),aspect='equal')
    ax.axis('off')
    save(fig,directory/'setup.png')


def strip(ax, points, quaternion, material, color):
    w,x,y,z=quaternion.T
    d1=np.column_stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)))
    d2=np.column_stack((2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)))
    section=np.array([points + i*d1*material.height/2+j*d2*material.thickness/2
                      for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
    faces=[(section[i,k],section[(i+1)%4,k],section[(i+1)%4,k+1],section[i,k+1])
           for i in range(4) for k in range(len(points)-1)]
    ax.add_collection3d(Poly3DCollection(np.array(faces)*1000,facecolor=color,edgecolor=color,linewidth=.20,alpha=.84))
    ax.plot(*(points*1000).T,color=color,lw=1.6)


def setup_view(ax,xlim,ylim,zlim,azim=-38):
    ax.set(xlim=xlim,ylim=ylim,zlim=zlim)
    ax.set_box_aspect([np.diff(xlim)[0],np.diff(ylim)[0],np.diff(zlim)[0]])
    ax.view_init(19,azim)
    ax.set_axis_off()


def snapshots(folder,directory):
    fig = plt.figure(figsize=(11,7.8),layout='constrained')
    fig.suptitle('Equilibria and imposed paths',x=.05,ha='left',fontsize=18,fontweight='bold')
    barrier = np.load(folder/'barrier_32.npz')
    for k,label in enumerate(['A · Outward minimum','S · Transition state','B · 3D folded minimum']):
        ax=fig.add_subplot(2,3,k+1,projection='3d')
        strip(ax,barrier['x'][k],barrier['q'][k],LEANZA['1.27'],COLORS[k])
        for zz in (0,54):
            ax.scatter(0,0,zz,color=DARK,marker='s',s=20)
        setup_view(ax,(-42,42),(-45,64),(-7,70))
        text=label+'\nΔ/L = 0.73'
        ax.set_title(text,fontsize=11,loc='left')
        if k == 2:
            inset = ax.inset_axes([.71,.34,.27,.33], projection='3d')
            strip(inset,barrier['x'][k],barrier['q'][k],LEANZA['1.27'],COLORS[k])
            setup_view(inset,(-42,42),(-45,64),(-7,70),azim=75)
            ax.text2D(.75,.26,'Second view',transform=ax.transAxes,fontsize=7,color=MUTED)
    six = np.load(folder/'six_release_1.27.npz')['x']
    twist = np.load(folder/'six_twist.npz')['x']
    ang = arr(folder,'six_twist.csv')['angle_deg']
    first_fold = np.argmax(ang)
    for j,(copies,label) in enumerate([(six[0],'C · Deployed, free axial'),(six[2],'D · Outward compression\nΔ/L = 0.49'),
                                        (twist[first_fold],f'E · Imposed twist fold\nφ ≈ {ang[first_fold]:.0f}°')],4):
        ax=fig.add_subplot(2,3,j,projection='3d')
        points=copies*1000
        for copy in points:
            ax.plot(*copy.T,color=TEAL,lw=2.3)
        for end in [0,-1]:
            loop=np.r_[points[:,end],points[:1,end]]
            ax.plot(*loop.T,color=DARK,lw=2.2)
        setup_view(ax,(-115,115),(-115,115),(-3,205),azim=-48)
        ax.set_title(label,fontsize=11,loc='left')
    save(fig,directory/'snapshots.png')


def landscape(folder,directory,summary):
    fig,axes=plt.subplots(1,2,figsize=(11,4.55),layout='constrained')
    fig.suptitle('Fixed-shortening landscape of a single rod',x=.04,ha='left',fontsize=18,fontweight='bold')
    ax=axes[0]
    for key,color,label in [('planar',BLUE,'Outward bow'),('switched',RED,'Switched branch'),
                            ('downhill',TEAL,'3D folded branch'),('winding',PURPLE,'Planar winding')]:
        r=branch(folder,'leanza','1.27',key)
        mask=(r['shortening_over_length']<=1)&(r['shortening_over_length']>=.54)
        ax.plot(np.where(mask,r['shortening_over_length'],np.nan),r['energy_J']*1000,color=color,ls=':' if key=='winding' else '-',lw=2,label=label)
    ax.axvline(.73,color=MUTED,ls='--',lw=1)
    ax.set(xlabel='End shortening Δ/L',ylabel='Strain energy (mJ)',xlim=(.54,1.01))
    ax.legend(frameon=False,loc='upper left',fontsize=9.5)
    v=summary['barrier']['32']
    ax=axes[1]
    E=np.array(v['energy_J'])*1000
    ax.plot([0,1,2],E,'o',color=BLUE,ms=8)
    ax.set_title('Separate stationary points at Δ/L = 0.73',loc='left',fontsize=12,fontweight='bold')
    for i,(letter,value) in enumerate(zip('ASB',E)):
        ax.annotate(f'{letter}  {value:.2f} mJ',xy=(i,value),xytext=(0,9),textcoords='offset points',ha='center')
    ax.hlines(E[1],.93,1.87,color=MUTED,ls=':')
    ax.annotate('',xy=(1.7,E[1]),xytext=(1.7,E[2]),arrowprops={'arrowstyle':'<->','color':MUTED})
    ax.text(1.60,(E[1]+E[2])/2,f'{(E[1]-E[2]):.2f} mJ',ha='right')
    ax.set_xticks([0,1,2],['Outward minimum','Index-one saddle','3D folded minimum'])
    ax.set(xlim=(-.42,2.4),ylim=(0,32),ylabel='Strain energy (mJ)')
    ax.text(.025,.03,f'A → S  {(E[1]-E[0]):.3f} mJ\nB has {1000*v["self_distance_m"][2]:.2f} mm self clearance between sampled segments.',
            transform=ax.transAxes,color=MUTED,fontsize=8.5)
    save(fig,directory/'landscape.png')


def lee(folder,directory,summary):
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    fig.suptitle('Selecting states in the Lee frame',x=.04,ha='left',fontsize=18,fontweight='bold')
    r=arr(folder,'lee_fig4b_digitized.csv')
    ax=axes[0,0]
    for i,name in enumerate(['load','unload 1','unload 2','unload 3']):
        m=r[r['source']=='measured constituents / '+name]
        ax.plot(m['shortening_mm'],m['force_N'],ls='-' if i==0 else '--',color=COLORS[i],lw=2,label=name.capitalize())
    for i,d,k,f,ideal,local in summary['lee_measured']:
        ax.plot(d,-.035*9.81,'o',mfc='white',mec=COLORS[i-1],mew=2)
    ax.set(xlim=(0,201),ylim=(-1.62,.86),ylabel='Compressive force (N)',title='Paper superposition · digitized')
    ax.legend(frameon=False,fontsize=8,loc='lower right',ncol=2)
    ax=axes[0,1]
    for i in range(4):
        r=arr(folder,f'lee_mechanics_prefix_{i}.csv')
        ax.plot(r['shortening_mm'],r['force_N'],color=COLORS[i],ls='-' if i==0 else ':',lw=2,label=f'{i} wound types')
    for i,k in enumerate(summary['cases']['lee'].values()):
        ax.axvline(k['onset']*251.3,color=COLORS[i+1],lw=1,alpha=.7)
    ax.set(xlim=(0,251.5),ylim=(-2.35,1.9),ylabel='Compressive force (N)',title='Independent constituent mechanics')
    ax.legend(frameon=False,fontsize=8)
    for ax in axes[0]:
        ax.axhline(-.035*9.81,color=MUTED,lw=1,ls='--')
        ax.set_xlabel('End shortening (mm)')
    ax=axes[1,0]
    print_slopes=np.array([3200,9.22,6.79,8.17]); measured=np.array(summary['lee_measured'],dtype=float)
    idx=np.arange(1,5)
    ax.bar(idx-.17,print_slopes,.3,color='#9cabb0',label='Paper Fig. 4c')
    ax.bar(idx[1:]+.17,measured[1:,2],.3,color=TEAL,label='Digitized unload fit')
    ax.set(yscale='log',ylabel='Local slope (N/m)',xlabel='State',xticks=idx,title='Local axial stiffness')
    ax.legend(frameon=False,fontsize=9)
    ax=axes[1,1]
    ax.plot(idx,measured[:,3],'o',color=MUTED,label='Paper Fig. 4c')
    ax.plot(idx,measured[:,4],'x',color=RED,ms=8,mew=1.6,label='From slope and 35 g frame')
    ax.set(yscale='log',ylabel='Frequency (Hz)',xlabel='State',xticks=idx,title='Inferred resonance ordering')
    ax.legend(frameon=False,fontsize=9)
    save(fig,directory/'lee_fig4.png')


def assembly(folder,directory,summary):
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    fig.suptitle('Geometric screening of the six-rod paths',x=.04,ha='left',fontsize=18,fontweight='bold')
    ax=axes[0]
    for key,color in [('0.5',BLUE),('1.27',RED)]:
        rv=arr(folder,f'six_compression_clearance_{key}.csv')
        ax.plot(rv['shortening_over_length'],rv['self_inscribed_gap_m']*1000,color=color,ls='-',lw=2,label=f'{float(key):.2f} turns')
        ax.plot(rv['shortening_over_length'],rv['plate_m']*1000,color=color,ls=':',lw=1.7)
    ax.axhline(0,color=MUTED,lw=.8)
    ax.set(xlabel='End shortening Δ/L',ylabel='Distance / gap (mm)',title='Outward compression before release')
    ax.legend(frameon=False,fontsize=9)
    ax.text(.02,.03,'Solid: self distance less strip thickness\nDotted: axial clearance to limiting planes',
            transform=ax.transAxes,fontsize=8,va='bottom')
    ax=axes[1]
    r=arr(folder,'six_twist.csv')
    angle, torque = r['angle_deg'],1000*r['torque_Nm']
    for index,style in [(0,'-'),(1,'--')]:
        ax.plot(angle,np.where(r['axial_index']==index,torque,np.nan),color=BLUE,ls=style,lw=2)
    t=summary['twist']['free_twist_stationary']
    f=summary['twist']['imposed_twist_fold']
    ax.plot(t['angle_deg'],0,'o',color=ORANGE,label='Free-twist stationary point')
    ax.plot(f['angle_deg'],f['torque_Nm']*1000,'s',color=RED,label='Fold at prescribed angle')
    ax.axhline(0,color=MUTED,lw=.8)
    ax.set(xlabel='Imposed twist φ (degrees)',ylabel='Reaction torque (mN m)',title='Six radially repeated rods under upper-frame weight')
    ax.legend(frameon=False,fontsize=8,loc='lower right')
    save(fig,directory/'assembly.png')


def make_figures(folder,directory):
    summary = json.loads((folder/'summary.json').read_text())
    setup(directory)
    traces(folder,directory,False)
    traces(folder,directory,True)
    snapshots(folder,directory)
    landscape(folder,directory,summary)
    lee(folder,directory,summary)
    assembly(folder,directory,summary)
