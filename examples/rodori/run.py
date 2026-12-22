"""Run the two linked RodOri calculations, archive profiles, and check mechanics."""
import argparse
import csv
import json
from pathlib import Path
import time
import tomllib

import numpy as np
from scipy.interpolate import PchipInterpolator

from assembly import LEE_WEIGHT, stable_roots, twist_screen
from contact import clearance, six_copies
from digitize import write as digitize
from paths import fixed_control_tangent, follow, onset, planar, relax, switch
from reconfig.arclength import locate_on_curve
from reconfig.checks import compare, difference
from rod import LEANZA, LEE, Rod, elastic, quaternion

HERE = Path(__file__).resolve().parent


def force_unit(mat):
    return mat.weak / mat.length**2


def energy_unit(mat):
    return mat.weak / mat.length


def csv_write(filename, header, data):
    with filename.open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(data)


def add_branch(filename, model, states, tangents=None):
    rows, shapes, frames = [], [], []
    for i, z in enumerate(states):
        u, x, q = model.observables(z)
        x *= model.material.length
        index, eigenvalue = model.index(z)
        c = clearance(x, model.material)
        rows.append([z[-1], z[-2] * force_unit(model.material), u * energy_unit(model.material), index,
                     eigenvalue, np.linalg.norm(model.residual(z), ord=np.inf), c[0], c[2],
                     np.nan if tangents is None else tangents[i, -1]])
        shapes.append(x)
        frames.append(q)
    csv_write(filename.with_name(filename.name+'.csv'), ['shortening_over_length','force_N','energy_J','index','scaled_pivot',
              'stationarity_inf','nonlocal_self_distance_m','lowest_plate_margin_m','shortening_tangent'], rows)
    np.savez_compressed(filename.with_name(filename.name+'.npz'), z=states, x=shapes, q=frames, reference=model.reference)
    return np.asarray(rows)


def get_folds(model, curve):
    changes = np.flatnonzero(np.diff(np.sign(curve.t[:, -1])))
    result = []
    for i in changes:
        z, t, calls = locate_on_curve(model.residual, model.jacobian, curve.z[i], curve.t[i],
                                      np.sum((curve.z[i+1] - curve.z[i]) * curve.t[i] / model.scale**2),
                                      lambda z, t: t[-1], scale=model.scale)
        result.append([float(z[-1]), float(z[-2] * force_unit(model.material)), list(calls)])
    return result


def folded(model, shortening, step=.21):
    angles = np.column_stack((4 * np.pi * model.s, np.zeros((len(model.s), 2))))
    winding = Rod(model.material, model.n, reference=quaternion(angles))
    initial, calls = relax(winding, np.zeros(winding.size-3), shortening=shortening)
    unit = np.r_[np.zeros(winding.size), 1.]
    upward = follow(winding, initial, unit, step=step, steps=180,
                    stop=lambda z, t: z[-1] > 1.00002)
    downward = follow(winding, initial, -unit, step=step, steps=320,
                      stop=lambda z, t: z[-1] < .01 or z[-2] < -700 or (z[-1] > .995 and t[-1] > 0))
    return winding, np.r_[upward.z[1:][::-1], downward.z], initial, calls


def one_case(directory, paper, key, material, n):
    model = Rod(material, n)
    main = planar(model, -1)
    other = planar(model, 1)
    critical = onset(model, main)
    opposite = onset(model, other)
    start = switch(model, critical)
    branch = follow(model, start, start-critical, step=.19, steps=320,
                    stop=lambda z, t: z[-1] > .995 or z[-1] < .008 or abs(z[-2]) > 370)
    fallback, loop, loop_initial, evaluations = folded(model, .94 if key == '0.5' else critical[-1]+.04)
    prefix = directory / f'{paper}_{key}'
    # Keep the actual continuation order, including the first sample beyond
    # the admissible compression range. Figure limits exclude that sample.
    arrays = {}
    for name, m, z, t in (
        ('planar', model, main.z, main.t), ('opposite', model, other.z, other.t),
        ('switched', model, np.r_[critical[None, :], branch.z], np.r_[branch.t[:1], branch.t]),
        ('winding', fallback, loop, None),
    ):
        arrays[name] = add_branch(prefix.with_name(f'{prefix.name}_{name}'), m, z, t)
    info = {'onset':float(critical[-1]), 'opposite_onset':float(opposite[-1]),
            'onset_force_N':float(critical[-2]*force_unit(material)), 'element_count':n,
            'continued_status':branch.message, 'continued_points':len(branch.z),
            'continuation_residual_calls':branch.n_residual, 'continuation_jacobian_calls':branch.n_jacobian,
            'winding_seed_evaluations': evaluations, 'folds':get_folds(model, branch)}
    print(paper, key, info, flush=True)
    return model, fallback, main, branch, loop, loop_initial, arrays, info


def shape_distance(x, reference):
    """Largest distance between two centerlines, up to the mirror symmetries of the clamped rod.

    The mirror images (x reversed, and the rod taken end for end) have the same energy, and rounding decides which
    one a relaxation reaches.
    """
    a, b = x - (x[0] + x[-1])/2, reference - (reference[0] + reference[-1])/2
    copies = [a, a*[-1, 1, 1], a[::-1]*[1, 1, -1], a[::-1]*[-1, 1, -1]]
    return min(np.max(np.linalg.norm(c - b, axis=1)) for c in copies)


def barrier(directory, n, model, planar_curve, switched):
    # Both wells coexist at this imposed fixed shortening. The perturbations
    # start along the *projected* unstable mode, in local rotation charts.
    d = .73
    state_at = lambda curve: model.at_shortening(curve[np.argmin(abs(curve[:, -1] - d))], d)
    saddle = state_at(switched.z)
    minimum = state_at(planar_curve.z)
    eig, mode = fixed_control_tangent(model, saddle)
    tests = []
    outwards = model.observables(minimum)[1]
    alternative = None
    for shift in (.075, .22):
        for sign in (-1., 1.):
            r = saddle[:-4] + sign * shift * mode[:-n]
            qref = quaternion(np.vstack((np.zeros(3), r.reshape(-1, 3), np.zeros(3))))
            solver = Rod(model.material, n, reference=qref)
            end, count = relax(solver, np.zeros(solver.size - 3), shortening=d)
            energy, x, q = solver.observables(end)
            distance_to_outward = shape_distance(x, outwards)*model.material.length
            destination = int(distance_to_outward > 1e-6)
            if destination == 1 and alternative is None:
                chart = Rod(model.material, n, reference=q)
                landed = chart.at_shortening(np.r_[np.zeros(chart.size-3), end[-4:]], d)
                alternative = chart, landed
            reference = outwards if destination == 0 else alternative[0].observables(alternative[1])[1]
            error = shape_distance(x, reference)*model.material.length
            tests.append({'perturbation':float(sign*shift), 'evaluations':count, 'energy_J':energy*energy_unit(model.material),
                          'index':solver.index(end)[0], 'destination':destination,
                          'centerline_error_m':float(error)})
    if alternative is None:
        raise RuntimeError('both signs of the saddle perturbation returned to the outward minimum')
    states = [(model, minimum), (model, saddle), alternative]
    output = {'shortening_over_length':d, 'energy_J':[], 'index':[], 'stationarity':[], 'self_distance_m':[],
              'projected_saddle_eigenvalue':float(eig[0]), 'downhill_tests':tests}
    points, quats = [], []
    for solver, z in states:
        u, x, q = solver.observables(z)
        x *= model.material.length
        points.append(x)
        quats.append(q)
        output['energy_J'].append(u * energy_unit(model.material))
        output['index'].append(solver.index(z)[0])
        output['stationarity'].append(float(np.linalg.norm(solver.residual(z), ord=np.inf)))
        output['self_distance_m'].append(float(clearance(x, model.material)[0]))
    a, s, b = output['energy_J']
    output['barrier_J'] = [s-a, s-b]
    np.savez_compressed(directory / f'barrier_{n}.npz', x=points, q=quats)
    if n == 32:
        reduced, seed = alternative
        unit = np.r_[np.zeros(reduced.size), 1.]
        up = follow(reduced, seed, unit, step=.11, steps=170, stop=lambda z,t: z[-1]>=.995)
        down = follow(reduced, seed, -unit, step=.11, steps=170,
                      stop=lambda z,t: z[-1]<.02 or abs(z[-2])>650 or z[-1]>.995)
        print('downhill folded continuation', up.message, down.message, flush=True)
        followed = np.r_[up.z[1:][::-1],down.z]
        add_branch(directory/'leanza_1.27_downhill', reduced, followed)
        output['folded_path_status'] = [up.message, down.message]
        output['three_dimensional_release'] = []
        for load in (0., .0012*9.81/6):
            target = load / force_unit(model.material)
            f0 = followed[np.argmin(abs(followed[:, -2]-target))]
            z0 = reduced.at_force(f0,target)
            _, x, _ = reduced.observables(z0)
            x = x * model.material.length
            gap = clearance(x,model.material,copies=six_copies(x))
            output['three_dimensional_release'].append({
                'force_per_rod_N':load, 'shortening_over_length':float(z0[-1]),
                'fixed_axial_force_index':reduced.index(z0,released=True)[0],
                'self_centerline_distance_m':float(gap[0]), 'interrod_centerline_distance_m':float(gap[1])})
    print('barrier', n, output, flush=True)
    return output


def release_six(directory, cases):
    result = {}
    brief = []
    for key in ('0.5','1.27'):
        rod, winding, planar_curve, switched, loop, _, _, info = cases[key]
        mat = rod.material
        per_rod_load = .0012*9.81/(6*force_unit(mat))
        deployed = np.r_[np.zeros(rod.size-1), per_rod_load, per_rod_load*force_unit(mat)/mat.ea]
        wound = winding.at_force(loop[np.argmin(abs(loop[:, -1]-1.))], per_rod_load)
        targets = [('deployed release', rod, deployed), ('wound release', winding, wound)]
        # Release from the outward compression route before it reaches a
        # prohibited overlap. An inward/released rotation is not imposed.
        before = rod.at_shortening(planar_curve.z[np.argmin(abs(planar_curve.z[:, -1]-.49))], .49)
        released, calls = relax(rod, before[:-4], force=per_rod_load)
        targets.extend([('outward compression', rod, before), ('axial release from 0.49', rod, released)])
        rows, shapes = [], []
        for name, model, z in targets:
            u, x, q = model.observables(z)
            x *= mat.length
            rods = six_copies(x)
            margins = clearance(x, mat, copies=rods)
            rows.append([name, float(z[-1]), float(z[-2]*6*force_unit(mat)),
                         model.index(z, released=name!='outward compression')[0], *map(float, margins)])
            shapes.append(rods)
        # Screen the entire imposed outward loading branch, following the
        # appropriate post-bifurcation branch for the continuously twisting rod.
        route = [z for z in planar_curve.z if z[-1] < info['onset']]
        if key == '0.5':
            route.extend(z for z in switched.z if z[-1] <= .94)
        compression = []
        for z in route:
            x = rod.observables(z)[1] * mat.length
            gaps = clearance(x, mat, copies=six_copies(x))
            compression.append([z[-1], *gaps])
        csv_write(directory/f'six_compression_clearance_{key}.csv',
                  ['shortening_over_length','self_m','pair_m','plate_m','self_inscribed_gap_m','pair_inscribed_gap_m',
                   'self_circumscribed_gap_m','pair_circumscribed_gap_m'], compression)
        failed = [r for r in compression if min(r[4:6]) < 0 or r[3] < -1e-8]
        key_rows = {'states':rows,'first_inadmissible_compression_sample':None if not failed else list(map(float,failed[0])),
                    'release_minimization_calls':calls}
        result[key] = key_rows
        np.savez_compressed(directory/f'six_release_{key}.npz', x=shapes)
        brief.extend([[key,*r] for r in rows])
    csv_write(directory/'six_release.csv', ['natural_turns','state','shortening_over_length','force_N','axial_index',
              'self_m','pair_m','plate_m','self_inscribed_gap_m','pair_inscribed_gap_m','self_circumscribed_gap_m',
              'pair_circumscribed_gap_m'], brief)
    return result


def measured_lee(directory):
    records = np.genfromtxt(directory / 'lee_fig4b_digitized.csv', delimiter=',', names=True, dtype=None, encoding='utf8')
    force_name = 'force_N'
    abbrev = 'measured constituents / '
    load = records[records['source'] == abbrev+'load']
    state_rows = []
    # The near-zero deployed intersection is shown by the figure marker.
    # The lateral scale cannot resolve the elastic slope of that trace.
    printed = [3200., 9.22, 6.79, 8.17]
    state_rows.append([1, load[0]['shortening_mm'], printed[0], 48.1, np.sqrt(printed[0]/.035)/(2*np.pi), None])
    for index, freq in enumerate((2.59, 2.16, 2.25), 1):
        data = records[records['source'] == abbrev+f'unload {index}']
        roots = stable_roots(data['shortening_mm']*.001,data[force_name])
        root, slope = max((d,k) for d,k in roots if k>0)
        # Twenty millimetres is the reported local fit window for the
        # constituent stiffness estimates in Lee Note S2. Here it smooths
        # the manual trace; the interpolant derivative is retained separately.
        order = np.argsort(data['shortening_mm'])
        interp = PchipInterpolator(data['shortening_mm'][order]*.001,data[force_name][order])
        axis = np.linspace(root-.010, root+.010, 31)
        avg = np.polyfit(axis, interp(axis), 1)[0]
        state_rows.append([index+1, root*1000, avg, freq, np.sqrt(avg/.035)/(2*np.pi), slope])
    csv_write(directory/'lee_measured_states.csv', ['state','shortening_mm','slope_N_m','paper_frequency_Hz',
              'sqrt_k_over_35g_Hz','interpolant_derivative_N_m'], state_rows)
    return state_rows


def mechanics_lee(directory, cases):
    thresholds = [cases[str(i)][7]['onset'] for i in range(1,4)]
    material = LEE['1']
    length = material.length
    end_weight = -LEE_WEIGHT
    r0 = -end_weight / sum(4*m.ea/m.length for m in LEE.values())
    k0 = sum(4*m.ea/m.length for m in LEE.values())
    summaries = [{'state':1,'formal_equilibrium_mm':r0*1000,'slope_N_m':k0,
                  'lumped_Hz':np.sqrt(k0/.035)/(2*np.pi),'admissible':True,'on_unloading':True}]
    for count in range(4):
        sources = []
        for i in range(1,4):
            _, _, _, _, _, _, arrays, info = cases[str(i)]
            d = arrays['winding' if i <= count else 'planar']
            keep = (d[:,0] <= 1.) & (d[:,3] == 0)
            if i > count:
                keep &= d[:,0] <= info['onset']
                # Anchor the smooth Euler branch at the reported onset as
                # well as at the asymptotic first-buckling limit.
                d = np.r_[d[keep], np.array([[info['onset'],info['onset_force_N'],np.nan,0,0,0,0,0,0]])]
            else:
                d = d[keep]
            order = np.argsort(d[:,0])
            sources.append((d[order,0]*length, d[order,1]))
        lo = max(x.min() for x,_ in sources)
        hi = min(x.max() for x,_ in sources)
        x = np.linspace(lo, hi, 301)
        y = 4*sum(PchipInterpolator(xs,ys)(x) for xs,ys in sources)
        csv_write(directory/f'lee_mechanics_prefix_{count}.csv',['shortening_mm','force_N','self_crossing_in_folded_constituent'],
                  zip(x*1000,y,np.full(len(x),int(count>0))))
        if count == 0:
            continue
        roots = stable_roots(x,y)
        next_onset_mm = thresholds[count]*length*1000 if count<3 else length*1000
        current_onset_mm = thresholds[count-1]*length*1000
        if not roots:
            summaries.append({'state':count+1,'formal_equilibrium_mm':None,'admissible':False,'on_unloading':False,
                              'force_range_N':[float(y.min()),float(y.max())], 'search_interval_mm':[lo*1000,hi*1000],
                              'max_before_next_snap_mm':next_onset_mm,'trigger_mm':current_onset_mm})
        for d, k in roots:
            summaries.append({'state':count+1,'formal_equilibrium_mm':d*1000,'slope_N_m':k,
                              'lumped_Hz':np.sqrt(max(k,0)/.035)/(2*np.pi),'admissible':False,
                              'on_unloading':bool(d*1000 <= current_onset_mm and k>0),
                              'max_before_next_snap_mm':next_onset_mm,'trigger_mm':current_onset_mm})
    return summaries


def check(data):
    with (HERE/'expected.toml').open('rb') as f:
        expected = tomllib.load(f)
    if data['checks'].keys() != expected.keys():
        raise ValueError('mechanics check data and expected.toml use different names')
    lines = []
    for name, actual in data['checks'].items():
        item = expected[name]
        lines.append(compare(name, actual, item['value'], item['tol'], item['basis'], item.get('source',''),
                              unit=item.get('unit',''), relative=item.get('relative',False)))
    for name, passed, description in lines:
        print('PASS' if passed else 'FAIL', name, description)
    return lines


def run(directory=HERE/'data', n=32):
    start = time.monotonic()
    directory.mkdir(parents=True, exist_ok=True)
    digitize(directory)
    cases = {paper:{key:one_case(directory,paper,key,m,n) for key,m in mats.items()}
             for paper,mats in [('leanza',LEANZA),('lee',LEE)]}
    b = cases['leanza']['1.27']
    mapped = {str(n):barrier(directory,n,b[0],b[2],b[3])}
    checks = {}
    refinements = {}
    for mesh in (24, 48, 64):
        a = {}
        for key, mat in LEANZA.items():
            r = Rod(mat, mesh)
            branch = planar(r, -1, step=.12)
            z = onset(r, branch)
            a[key] = float(z[-1])
            if mesh == 48 and key == '1.27':
                z0 = switch(r,z)
                sc = follow(r,z0,z0-z,step=.15,steps=180,stop=lambda z,t: z[-1]<.65)
                mapped[str(mesh)] = barrier(directory,mesh,r,branch,sc)
        refinements[str(mesh)] = a
    theory = {'0.5':.839,'1.27':.752,'1.75':.654,'2.0':.588}
    for key, reference in theory.items():
        name, detail = difference(f'Leanza secondary onset {key}', refinements['64'][key], reference,
                                  'finite axial compliance and full discrete rod vs inextensible half-rod BVP', 'Fig. S3C')
        print(name, detail)
    checks['max_secondary_mesh_shift'] = max(abs(refinements['48'][k]-refinements['64'][k]) for k in theory)
    checks['max_barrier_destination_error'] = max(v['centerline_error_m'] for v in mapped[str(n)]['downhill_tests'])
    checks['barrier_stationary_indices'] = sum(abs(a-b) for a,b in zip(mapped[str(n)]['index'], [0,1,0]))
    checks['barrier_refinement_mJ'] = 1000*abs(mapped[str(n)]['barrier_J'][0]-mapped['48']['barrier_J'][0])
    checks['barrier_downhill_destination_count'] = len(set(v['destination'] for v in mapped[str(n)]['downhill_tests']))
    r = cases['leanza']['1.27'][0]
    mat = r.material
    # Uniform strain check in an imposed generalized end rotation. Natural
    # curvature is disabled here so pure bend and twist separate exactly.
    params = r.parameters.copy()
    params[3:] = 0.
    for axis, name, k in [(0,'weak_bending_Nm2',mat.weak),(1,'strong_bending_Nm2',mat.strong),(2,'torsion_Nm2',mat.torsion)]:
        rotations = np.zeros((n+1,3))
        rotations[:,axis] = .37*r.s
        u = float(elastic(rotations[1:-1].ravel(),np.zeros(n),params,rotations[-1],r.reference)[0])*energy_unit(mat)
        checks[name] = (2*u*mat.length/.37**2)/k
    straightness = cases['leanza']['1.27'][2].z[0]
    checks['euler_load_N'] = r.at_shortening(straightness, .0005)[-2]*force_unit(mat)
    test_z = cases['leanza']['1.27'][2].z[len(cases['leanza']['1.27'][2].z)//2]
    dz = 2e-5
    work = (r.observables(r.at_shortening(test_z,test_z[-1]+dz))[0]-
            r.observables(r.at_shortening(test_z,test_z[-1]-dz))[0])/(2*dz)
    checks['force_energy_reaction_relative_error'] = abs(work / test_z[-2] - 1)
    checks['contact_segment_crossing_error'] = float(clearance(np.array([[0.,0,0],[1.,1,0],[1.,1,1],
                                             [0.,1,0],[1.,0,0]])*.01, mat)[0])
    six = release_six(directory,cases['leanza'])
    rows, shapes, msg, twist, twist_events = twist_screen(LEANZA['1.27'],n)
    csv_write(directory/'six_twist.csv',['angle_deg','shortening_over_length','torque_Nm','axial_index','self_m','pair_m',
                 'plate_m','self_inscribed_gap_m','pair_inscribed_gap_m','self_circumscribed_gap_m','pair_circumscribed_gap_m'],rows)
    np.savez_compressed(directory/'six_twist.npz', x=shapes, z=twist.z, t=twist.t)
    print('Six-rod prescribed twist',msg,'points',len(rows), flush=True)
    out = {'cases':{p:{k:v[-1] for k,v in c.items()} for p,c in cases.items()},'mesh_refinement':refinements,
           'barrier':mapped,'release_six':six,'twist':{'stop':msg,'points':len(rows),**twist_events},
           'lee_measured':measured_lee(directory),'lee_mechanics':mechanics_lee(directory,cases['lee']),
           'checks':checks,'wall_seconds':time.monotonic()-start}
    (directory/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE/'data')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    data = json.loads((args.data/'summary.json').read_text()) if args.check_only else run(args.data)
    result = check(data)
    if args.plot:
        from figures import make_figures
        make_figures(args.data,HERE)
    if not all(passed for _,passed,_ in result):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
