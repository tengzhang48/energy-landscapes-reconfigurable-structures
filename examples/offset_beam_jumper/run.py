"""Solve and check the Guo et al. offset-beam example. See README.md."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import time
import tomllib

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.distance import cdist

from reconfig.checks import compare, difference
from elastica import Elastica
from mechanics import (MM, MJ, analyze_probe, exact_boundary, exact_well, future_gap,
                       probe_descent, solve_states, topology)
from string_path import string_saddle

HERE = Path(__file__).resolve().parent
RESULTS = HERE/'results'
OFFSETS = ('0.0','0.1','0.2','0.3','0.4','0.5')
SIDES = {'LES': .1, 'HES': .5}


def values(obj):
    if isinstance(obj, dict):
        return {k: values(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)):
        return [values(v) for v in obj]
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,np.generic):
        return obj.item()
    return obj


def minimum_name(path, states, n):
    metrics = {name: np.linalg.norm(path[-1]-states[name]['z'][:n]) for name in ('down','up')}
    return min(metrics,key=metrics.get), min(metrics.values())


def energy_path(model, path):
    return np.array([model.energy(a)*MJ for a in path])


def release(model, v, results):
    target = [0.6, -v]
    states = results['states']
    for side, xp in SIDES.items():
        item = results['probes'][side]
        up = states['up']['z'][:model.n]
        item['opposite_well_gap_at_fold_mm'] = future_gap(model, up, xp, item['fold']['z'][-1])
        item['release'] = {}
        for event in ('peak','fold'):
            path = model.free_relax(item[event]['z'][:model.n],target)
            reached,error = minimum_name(path,states,model.n)
            item['release'][event] = dict(destination=reached, angle_error=error,
                                          energy_mJ=energy_path(model,path),
                                          states=path[::max(1,len(path)//30)])
        item['held'] = []
        for d in (.02,.01):
            if item['opposite_well_gap_at_fold_mm'] < d:
                item['held'].append(dict(overtravel_mm=d,status='Opposite well intersects probe shaft'))
                continue
            path = probe_descent(model,item['fold'],v,xp,d)
            reached,error = minimum_name(path,states,model.n)
            yp = item['fold']['z'][-1] + d/MM
            sampled_gaps = [future_gap(model,q,xp,yp) for q in path]
            item['held'].append(dict(overtravel_mm=d,status='Converged',destination=reached,
                                     angle_error=error, energy_mJ=energy_path(model,path),
                                     minimum_gap_mm=float(min(sampled_gaps)),
                                     final_gap_mm=sampled_gaps[-1],
                                     states=np.vstack([path[::max(1,len(path)//30)],path[-1]])))


def slopes_verified(model, states, probes, v):
    """Independent finite differences of both residual systems at loaded states."""
    target = [.6,-v]
    z = states['left_pass']['z']
    rng = np.random.default_rng(21)
    perturbation = rng.normal(size=len(z))
    eps = 1e-5
    fd = (model.free(z+eps*perturbation,target)-model.free(z-eps*perturbation,target))/(2*eps)
    free_error = max(abs(fd-model.free_jac(z)@perturbation))
    z = probes['HES']['peak']['z']
    xp = SIDES['HES']
    perturbation = rng.normal(size=len(z))
    exact = model.contact_jac(z)@perturbation
    pusher_errors = []
    for eps in (1e-5,3e-6,1e-6):
        fd = (model.contact(z+eps*perturbation,target,xp)-model.contact(z-eps*perturbation,target,xp))/(2*eps)
        pusher_errors.append([eps,float(max(abs(fd-exact)))])
    return {'free_derivative':float(free_error),'contact_derivative':pusher_errors[-1][1],
            'contact_derivative_steps':pusher_errors}


def shape_metrics(model, readings, data):
    results = []
    for i, reference in enumerate(readings['centerlines_D_mm']):
        key = ('0.0','0.5')[i//3]
        name = ('free','LES','HES')[i%3]
        entry = data['offsets'][key]
        opts = [('rest',entry['states']['down'])] if name=='free' else [
            (k,entry['probes'][name][k]) for k in ('peak','fold')
        ]
        metrics = {}
        for tag, model_state in opts:
            xy = MM*model.centerline(model_state['z'][:model.n])
            dist = cdist(xy,reference)
            rms = np.sqrt(.5*(np.mean(dist.min(axis=0)**2)+np.mean(dist.min(axis=1)**2)))
            metrics[tag] = dict(rms_mm=float(rms),max_error_mm=float(max(dist.min(axis=0).max(),
                                                                     dist.min(axis=1).max())),
                                stress_MPa=model_state['stress_MPa'])
        results.append(dict(v=float(key),side=name,metrics=metrics,
                            stress_FEA_MPa=readings['max_stress_MPa'][i]))
    return results


def curve_metrics(readings, data):
    results = {}
    for key, side, ref_key in [('0.0','LES','blue_E'),('0.0','HES','red_E'),
                               ('0.5','LES','blue_F'),('0.5','HES','red_F')]:
        entry = data['offsets'][key]['probes'][side]
        i = entry['fold']['row_before']
        d = np.r_[entry['D_mm'][:i+1],entry['fold']['D_mm']]
        f = np.r_[entry['F_N'][:i+1],entry['fold']['F_N']]
        pred = PchipInterpolator(d,f)
        points = np.array(readings[ref_key])
        overlap = points[(points[:,0]>=0)&(points[:,0]<=d[-1])]
        diff = pred(overlap[:,0])-overlap[:,1]
        results[f'{key} {side}'] = dict(
            rmse_N=float(np.sqrt(np.mean(diff**2))), mean_N=float(np.mean(diff)),
            overlap_mm=[float(overlap[:,0].min()),float(overlap[:,0].max())],
            points=len(overlap), positive_displacement_points=int(np.sum(points[:,0]>=0)),
            # Retain all evaluated force points so the comparison is inspectable.
            data=np.c_[overlap,pred(overlap[:,0]),diff],
        )
    return results


def phase_metrics(readings):
    errors = [(h,v,100*exact_boundary(h/100)-v) for h,v in readings['phase_theory']]
    mismatches = []
    for label,raw in readings['phase_experiment'].items():
        for h,v in raw:
            boundary = 100*exact_boundary(h/100)
            predicted = 'bistable' if v<boundary else 'monostable'
            if predicted != label:
                mismatches.append([h,v,label,predicted,boundary])
    return dict(rms_percentage_points=float(np.sqrt(np.mean(np.array(errors)[:,2]**2))),
                samples=errors,mismatches=mismatches)


def run(modes=40):
    model = Elastica(modes)
    data = dict(n=modes, offsets={}, phase=[], convergence={}, sensitivity={}, methods={})
    for key in OFFSETS:
        v = float(key)
        start = time.perf_counter()
        states = solve_states(model,v)
        data['methods'][key] = dict(direct_seconds=time.perf_counter()-start)
        item = dict(states=states,probes={},paths={},analytic_well=exact_well([.6,-v]))
        data['offsets'][key] = item
        target = [0.6,-v]
        for k in ('left_pass','right_pass'):
            item['paths'][k] = []
            for sign in (-1,1):
                path = model.downhill(states[k]['z'],target,sign)
                destination,error = minimum_name(path,states,modes)
                item['paths'][k].append(dict(sign=sign,destination=destination,
                    angle_error=error,params=path,energy_mJ=energy_path(model,path),
                    amplitude=.015))
        for side,xp in SIDES.items():
            item['probes'][side] = analyze_probe(model,v,xp,states)
        if key in ('0.0','0.5'):
            release(model,v,item)
        print(f'Finished offset v/S={v:.1f}',flush=True)
    data['center'] = analyze_probe(model,0,.3,data['offsets']['0.0']['states'])
    for h in np.r_[np.linspace(.01,.99,25),[.4,.6]]:
        data['phase'].append(topology(model,float(h)))
    start = data['offsets']['0.5']
    data['derivatives'] = slopes_verified(model,start['states'],start['probes'],.5)
    states = start['states']
    for k in ('left_pass','right_pass'):
        data['methods']['0.5'][k] = [string_saddle(model,states,.5,k,s) for s in (0,1)]
    for side,xp in SIDES.items():
        data['sensitivity'][side] = [
            {k: p[k] for k in ('xp','peak','fold','min_gap_mm')}
            for x in (xp-.01,xp+.01)
            if (p:=analyze_probe(model,.5,x,states))
        ]
    for n in (24,56):
        reduced = Elastica(n)
        result = dict(phase=topology(reduced,.4))
        data['convergence'][str(n)] = result
        for v in [0,.5]:
            states_n = solve_states(reduced,v)
            entry = dict(states=states_n,probes={})
            result[str(float(v))] = entry
            for side,xp in SIDES.items():
                p = analyze_probe(reduced,v,xp,states_n)
                entry['probes'][side] = {k:p[k] for k in ('peak','fold','separation','min_gap_mm')}
        print(f'Finished {n}-mode discretization check',flush=True)
    data['step_refined'] = {
        side: {k:p[k] for k in ('peak','fold','separation')}
        for side,xp in SIDES.items()
        if (p:=analyze_probe(model,.5,xp,states,step=.01,max_step=.0175))
    }
    readings = json.loads((HERE/'fig2_readings.json').read_text())
    data['comparison'] = dict(phase=phase_metrics(readings), shapes=shape_metrics(model,readings,data),
                              curves=curve_metrics(readings,data))
    return data


def check(data):
    expected = tomllib.loads((HERE/'expected.toml').read_text())
    measured = {
        'free_derivative':data['derivatives']['free_derivative'],
        'contact_derivative':data['derivatives']['contact_derivative'],
        'phase_error':max(abs(p['exact']-p['numerical']) for p in data['phase']),
        'symmetry_force':abs(data['offsets']['0.0']['probes']['LES']['peak']['F_N']
                             -data['offsets']['0.0']['probes']['HES']['peak']['F_N']),
    }
    report = []
    data['checks'] = []
    for key,item in data['offsets'].items():
        v = float(key)
        states = item['states']
        for k,s in states.items():
            measured[f'{key} index {k}'] = s['index']
            expected[f'{key} index {k}'] = dict(value=0 if k in ('down','up') else 1,tol=0,
                basis="index definition",source="Projected free Lagrangian Hessian")
        measured.setdefault('well_energy_error',0.0)
        measured['well_energy_error'] = max(measured['well_energy_error'],
            *(abs(states[k]['energy_mJ']-item['analytic_well']['energy_mJ']) for k in ('down','up')))
        measured.setdefault('well_stress_error',0.0)
        measured['well_stress_error'] = max(measured['well_stress_error'],
            *(abs(states[k]['stress_MPa']-item['analytic_well']['stress_MPa']) for k in ('down','up')))
        measured.setdefault('well_energy_split',0.0)
        measured['well_energy_split'] = max(measured['well_energy_split'],
            abs(states['down']['energy_mJ']-states['up']['energy_mJ']))
        for k,paths in item['paths'].items():
            counts = len({p['destination'] for p in paths if p['angle_error']<1e-6})
            measured[f'{key} connections {k}'] = counts
            expected[f'{key} connections {k}'] = dict(value=2,tol=0,basis="distinct endpoints at the root tolerance",
                source="Both signed saddle displacements")
            measured.setdefault('descent_energy_increase',0.0)
            measured['descent_energy_increase'] = max(measured['descent_energy_increase'],
                *(max(np.diff(p['energy_mJ'])) for p in paths))
        for side, p in item['probes'].items():
            peak,fold = p['peak'],p['fold']
            name = 'left_pass' if side=='LES' else 'right_pass'
            measured.setdefault('separation_saddle_distance',0.0)
            measured['separation_saddle_distance'] = max(measured['separation_saddle_distance'],
                p['distances'][name]['separation'])
            measured.setdefault('tip_gap',0.0)
            measured['tip_gap'] = min(measured['tip_gap'],p['min_gap_mm'])
            measured.setdefault('work_error',0.0)
            measured['work_error'] = max(measured['work_error'],abs(fold['stored_increase_mJ']-fold['work_mJ']))
            measured.setdefault('force_zero_at_peak',0.0)
            measured['force_zero_at_peak'] = max(measured['force_zero_at_peak'],abs(peak['force_eigenvalue']))
            measured.setdefault('disp_zero_at_fold',0.0)
            measured['disp_zero_at_fold'] = max(measured['disp_zero_at_fold'],abs(fold['displacement_eigenvalue']))
            for h in p.get('held',[]):
                if h['status']=='Converged':
                    expected['held destination angle error'] = dict(value=0,tol=1e-6,
                        basis="angle-space relaxation tolerance",source="Independent unloaded minimum")
                    measured['held destination angle error'] = max(
                        measured.get('held destination angle error',0),h['angle_error'])
                    expected['held tip gap'] = dict(value=0,tol=1e-7,basis="inequality projection tolerance",
                        source="Check all crossings of the probe line after overtravel",unit="mm")
                    measured['held tip gap'] = min(measured.get('held tip gap',0),h['minimum_gap_mm'])
            if v in (0,.5):
                fine = data['convergence']['56'][key]['probes'][side]
                for metric,event,field in [('force_refinement','peak','F_N'),('fold_refinement','fold','D_mm')]:
                    measured[metric] = max(measured.get(metric,0),abs(fine[event][field]-p[event][field]))
            if v == .5:
                refined = data['step_refined'][side]['fold']
                measured['fold_step_refinement'] = max(measured.get('fold_step_refinement',0),
                                                      abs(refined['D_mm']-fold['D_mm']))
                measured['work_step_refinement'] = max(measured.get('work_step_refinement',0),
                                                      abs(refined['work_mJ']-fold['work_mJ']))
    for label, numeric in measured.items():
        spec = expected[label]
        name, ok, msg = compare(label,numeric,spec['value'],spec['tol'],spec['basis'],spec['source'],
                                unit=spec.get('unit',''))
        data['checks'].append(dict(name=name,pass_=ok,message=msg))
        report.append((name,ok,msg))
    return report


def paper_comparisons(data, readings):
    print('\nPublished Figure 2 comparisons')
    for label, metrics in data['comparison']['curves'].items():
        i,j = metrics['overlap_mm']
        print(f'  {label} force curve  {metrics["rmse_N"]:.3f} N RMSE over {i:.2f}–{j:.2f} mm ({metrics["points"]} points)')
    for shape in data['comparison']['shapes']:
        for name,m in shape['metrics'].items():
            _, msg = difference('maximum stress',m['stress_MPa'],shape['stress_FEA_MPa'],
                'elastic section stress vs Abaqus von Mises field', 'Fig. 2D',unit='MPa')
            print(f'  v/S={shape["v"]}, {shape["side"]} {name} shape {m["rms_mm"]:.2f} mm RMS. {msg}')
    for i,key in enumerate(OFFSETS):
        p = data['offsets'][key]['probes']
        for side in SIDES:
            for name,event,value,fig,unit in [('force_peak_G','peak','F_N','2G','N'),
                                              ('stroke_H','fold','D_mm','2H','mm')]:
                source = f'Fig. {fig} digitization'
                for series in ('FEA','Exp'):
                    _, msg = difference(value,p[side][event][value],readings[name][f'{series} {side}'][i],
                        'inextensible beam with ideal point tip vs reported simulation or fixture',source,unit=unit)
                    print(f'  {key} {side} {series} {value} {msg}')
    center = data['center']
    for series in ('FEA','Exp'):
        for label, event, ref, metric, unit in [
            ('center first loss force','bifurcation','force_peak_G','F_N','N'),
            ('center first loss stroke','bifurcation','stroke_H','D_mm','mm'),
            ('center symmetry-held peak force','peak','force_peak_G','F_N','N'),
        ]:
            _, msg = difference(label,center[event][metric],readings[ref][f'{series} center'],
                'point probe and specified stability criterion vs published center setup', 'Fig. 2G/H',unit=unit)
            print(f'  {series} {label} {msg}')
    print("  Fig. 2C paper phase boundary RMS deviation (percentage points)",
          round(data['comparison']['phase']['rms_percentage_points'],3))
    print("  Fig. 2C experimental classifications that differ (h/S, v/S in %)",
          data['comparison']['phase']['mismatches'])


def write_results(data):
    RESULTS.mkdir(exist_ok=True)
    with gzip.open(RESULTS/'model.json.gz','wt') as f:
        json.dump(values(data),f,allow_nan=False)
    with (RESULTS/'states.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['v_over_S','state','energy_mJ','index','lowest_projected_eigenvalue','stress_MPa'])
        for v,entry in data['offsets'].items():
            for k,s in entry['states'].items():
                writer.writerow([v,k,s['energy_mJ'],s['index'],s['first_eigenvalue'],s['stress_MPa']])
    with (RESULTS/'probe_paths.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['v_over_S','probe','D_mm_from_contact','F_N','force_min_eigenvalue',
                         'disp_min_eigenvalue','contact_branch_after_displacement_fold'])
        for v,entry in data['offsets'].items():
            for side,p in entry['probes'].items():
                for i,fields in enumerate(zip(p['D_mm'],p['F_N'],p['force_eigenvalue'],p['displacement_eigenvalue'])):
                    writer.writerow([v,side,*fields,i>p['fold']['row_before']])
    summary = {
        'offsets': {
            v: dict(energy_mJ={k:s['energy_mJ'] for k,s in e['states'].items()},
                    probes={k:{name:{m:value for m,value in p[name].items() if m!='z'}
                               for name in ('peak','fold','separation')} for k,p in e['probes'].items()})
            for v,e in data['offsets'].items()
        },
        'comparison': data['comparison'],
        'checks': data['checks'],
    }
    (RESULTS/'summary.json').write_text(json.dumps(values(summary),indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes',default=40,type=int,help='sine modes in the main calculation')
    parser.add_argument('--plot',action='store_true',help='render figures from the saved result')
    args = parser.parse_args()
    if args.plot:
        from figures import plot
        with gzip.open(RESULTS/'model.json.gz','rt') as f:
            plot(json.load(f))
        return
    if args.modes < 16 or args.modes % 2:
        parser.error('--modes must be an even integer of at least 16')
    data = run(args.modes)
    report = check(data)
    for name, ok, detail in report:
        print(f'{"PASS" if ok else "FAIL"} {name}  {detail}')
    paper_comparisons(data,json.loads((HERE/'fig2_readings.json').read_text()))
    write_results(data)
    if not all(ok for _,ok,_ in report):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
