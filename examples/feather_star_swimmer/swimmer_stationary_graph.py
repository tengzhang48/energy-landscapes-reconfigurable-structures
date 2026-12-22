"""Search the isolated pin-joined arm model and test a graph of stationary states.

run.py calls main(). The search starts at the planar equilibrium, goes down its
unstable directions, and releases every state with one unstable direction to both
sides. It is independent of the height sweeps and the string method in arm_pair.py,
with which it shares the rod energy and its derivatives.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results"
sys.path.insert(0, str(HERE.parents[1] / "src"))
from arm_pair import Pair


def segment_distances(a, b, c, d):
    """Distances between two broadcast-compatible arrays of closed segments."""
    u = b - a
    v = d - c
    w = a - c
    dot = lambda x, y: np.sum(x * y, axis=-1)
    uu = dot(u, u)
    vv = dot(v, v)
    uv = dot(u, v)
    uw = dot(u, w)
    vw = dot(v, w)
    det = uu * vv - uv**2
    denominator = np.where(det > 1e-20 * uu * vv, det, 1.)
    s = (uv * vw - vv * uw) / denominator
    t = (uu * vw - uv * uw) / denominator
    interior = (denominator == det) & (0 <= s) & (s <= 1) & (0 <= t) & (t <= 1)
    inner = np.where(interior, np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1), np.inf)
    project = lambda x, y, yy: np.linalg.norm(x - np.clip(dot(x, y) / yy, 0, 1)[..., None] * y, axis=-1)
    return np.minimum.reduce([inner, project(w, v, vv), project(w + u, v, vv),
                              project(-w, u, uu), project(v - w, u, uu)])


def state(pair, guess):
    q, lam = pair.equilibrium(guess)
    jac = np.asarray(pair.jac(q))
    basis = null_space(jac)
    eig, vec = np.linalg.eigh(basis.T @ pair.hessian(q, lam) @ basis)
    residual = np.linalg.norm(pair.grad(q) + jac.T @ lam, np.inf)
    assert residual < 1e-7 and np.linalg.norm(pair.closure(q)) < 1e-8
    return dict(q=q, energy=float(pair.energy(q)), idx=int(sum(eig < -1e-7)),
                residual=residual, mode=basis @ vec, eig=eig,
                geom=np.asarray(pair.geometry(q)) * pair.length)


def discover(pair):
    states = [state(pair, pair.seeded(0))]
    for origin in states:
        if origin['idx'] < 2:
            continue
        for mode in origin['mode'][:, :origin['idx']].T:
            for amplitude in (.4, .9, 1.4):
                for sign in (-1, 1):
                    seed = pair.project_to_join(origin['q'] + sign * amplitude * mode)
                    try:
                        trial = state(pair, seed)
                    except AssertionError:
                        continue
                    if trial['energy'] < 3.8 and all(np.linalg.norm(trial['q'] - s['q']) > .001 for s in states):
                        states.append(trial)
    return states


def refine(pair, coarse):
    nodes = np.linspace(0, 1, pair.n + 1)[1:]
    result = []
    for old in coarse:
        frames = old['q'].reshape(2, -1, 3)
        coarse_grid = np.linspace(0, 1, frames.shape[1] + 1)
        guess = np.stack([[np.interp(nodes, coarse_grid, np.r_[0., f]) for f in rod.T] for rod in frames])
        s = state(pair, guess.transpose(0,2,1).ravel())
        if s['idx'] != old['idx']:
            print('refinement changed stationary class',pair.n,len(result),old['idx'],s['idx'],s['energy'],flush=True)
            assert old['idx'] >= 2
        result.append(s)
    return result


def clearances(geom):
    count = geom.shape[1]-1
    # Keep the whole of one strip, and stop the other exactly 9 mm before
    # the common pin. Repeat the other way around. The distal joint is idealized.
    u = .8*count
    i = int(u)
    prefix = geom[:,:i+1]
    if u > i+1e-10:
        prefix = np.concatenate((prefix, (geom[:,i] + (u-i)*(geom[:,i+1]-geom[:,i]))[:,None,:]),axis=1)
    cross = []
    for a,b in [(prefix[0],geom[1]),(prefix[1],geom[0])]:
        cross.append(segment_distances(a[:-1,None],a[1:,None],b[None,:-1],b[None,1:]).min())
    # Nonlocal self separation: at least 5 mm of arc between segments.
    j,k = np.triu_indices(count,k=1+int(np.ceil(5*count/45)))
    within = min(segment_distances(p[j],p[j+1],p[k],p[k+1]).min() for p in geom)
    return min(cross),within


def trace_descent(pair, saddle, sign, known, saddle_id):
    # Keep the metric positive definite and fixed along each relaxation.
    # The closure constraint is enforced in this metric before retraction.
    vectors = saddle['mode']
    inv_eig = 1/np.maximum(abs(saddle['eig']), .05)
    metric = (vectors*inv_eig) @ vectors.T + np.eye(len(vectors)) - vectors @ vectors.T
    q = pair.project_to_join(saddle['q'] + sign*.04*vectors[:,0])
    path = []
    for step in range(750):
        grad = np.asarray(pair.grad(q))
        J = np.asarray(pair.jac(q))
        proj_metric = metric @ J.T
        velocity = -metric @ grad
        velocity -= proj_metric @ np.linalg.solve(J@proj_metric,J@velocity)
        E = float(pair.energy(q))
        geom = np.asarray(pair.geometry(q))*pair.length
        gap, within = clearances(geom)
        path.append([saddle_id,sign,step,E,*geom[:,-1].mean(axis=0),
                     float(geom[0,pair.n//2,2]-geom[1,pair.n//2,2]),gap,within])
        if np.linalg.norm(velocity) < 1e-6:
            break
        dt = min(1., .15/np.linalg.norm(velocity))
        for _ in range(24):
            trial = pair.project_to_join(q+dt*velocity)
            if float(pair.energy(trial)) <= E + .01 * dt * grad.dot(velocity):
                q = trial
                break
            dt *= .5
        else:
            assert np.linalg.norm(velocity)<1e-5
            break
    errors = [np.max(np.linalg.norm(geom-s['geom'],axis=2)) for s in known]
    dst = int(np.argmin(errors))
    assert errors[dst]<.002 and known[dst]['idx']==0, (saddle_id,sign,dst,errors[dst])
    return path,dst


def save_csv(name, header, rows):
    with (OUTPUT / name).open('w') as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    states = []
    records, edges, paths, shapes = [], [], [], {}
    for n in (8,12,24):
        pair = Pair(n,45,.4)
        states = refine(pair,states) if states else discover(pair)
        for i,s in enumerate(states):
            if any(np.linalg.norm(s['q']-prior['q']) < 1e-4 for prior in states[:i]):
                continue
            p = s['geom']
            gap,within = clearances(p)
            shapes[f'n{n}_s{i}'] = p
            records.append([n,i,s['idx'],s['energy'],*np.mean(p[:,-1],axis=0),
                            s['eig'][0],s['residual'],gap,within])
            if s['idx'] != 1:
                continue
            for sign in (-1,1):
                if n == 24:
                    route,via = trace_descent(pair,s,sign,states,i)
                    paths.extend(route)
                # For each sign compare a second perturbation amplitude separately.
                for amplitude in (.1,.2):
                    seed = pair.project_to_join(s['q'] + sign*amplitude*s['mode'][:,0])
                    relaxed = pair.minimize(seed)
                    assert relaxed.success
                    end = state(pair,relaxed.x)
                    errors = [np.max(np.linalg.norm(end['geom'] - a['geom'],axis=2)) for a in states]
                    dst = int(np.argmin(errors))
                    assert errors[dst] < 1e-5 and end['idx'] == 0
                    if n == 24:
                        assert dst == via
                    edges.append([n,i,sign,amplitude,dst,errors[dst],s['energy']-end['energy']])
        print(n,[(i,s['idx'],round(s['energy'],6)) for i,s in enumerate(states)],flush=True)
    save_csv('swimmer_stationary_points.csv',
             ['elements','state','index','energy_EI_over_L','tip_x_mm','tip_y_mm','tip_z_mm',
              'lowest_projected_eigenvalue','kkt_inf','interstrip_min_outside_joint_region_mm','nonlocal_self_min_mm'],records)
    save_csv('swimmer_stationary_edges.csv',
             ['elements','saddle','sign','perturbation','minimum','centerline_check_mm','barrier_EI_over_L'],edges)
    save_csv('swimmer_relaxation_paths.csv',
             ['saddle','sign','step','energy_EI_over_L','tip_x_mm','tip_y_mm','tip_z_mm',
              'midstrip_z_difference_mm','interstrip_outside_joint_mm','self_clearance_mm'],paths)
    np.savez_compressed(OUTPUT/'swimmer_stationary_shapes.npz',**shapes)


if __name__ == '__main__':
    main()
