"""A projected string initializer for free saddle search."""

import time

import numpy as np


def string_saddle(model, states, v, side, seed, images=25, iterations=150):
    """Relax images transverse to the string and then refine its crest by Newton.

    A stiffness-weighted metric conditions high-frequency angle variations.
    End positions and tangents are fixed in every image. This is a local path
    search initialized through low harmonics, so no path optimality is implied.
    """
    start_time = time.perf_counter()
    target = np.array([.6, -v])
    a, b = [states[name]['z'][:model.n] for name in ('down','up')]
    rng = np.random.default_rng(seed)
    mid = np.zeros(model.n)
    sign = 1 if side == 'right_pass' else -1
    mid[0] = -2.3*v + .65*sign
    mid[2] = -1.1*sign
    mid[:5] += rng.normal(0,.05,5)
    t = np.linspace(0,1,(images+1)//2)[:,None]
    guess = np.vstack([(1-t)*a+t*mid, ((1-t)*mid+t*b)[1:]])
    angles = np.array([model.project(q,target) for q in guess])
    evaluations = 0
    for iteration in range(iterations):
        proposed = [a]
        norms = []
        for i in range(1,len(angles)-1):
            q = angles[i]
            J = model.integral(q).jac
            JM = J / model.K
            A = JM @ J.T

            def project_vector(vector):
                return vector - JM.T @ np.linalg.solve(A,J@vector)

            tangent = project_vector(angles[i+1]-angles[i-1])
            tangent /= np.sqrt((tangent*model.K) @ tangent)
            velocity = project_vector(-q)
            velocity -= ((velocity*model.K) @ tangent)*tangent
            norms.append(np.sqrt((velocity*model.K) @ velocity))
            evaluations += 1
            proposed.append(model.project(q+.22*velocity,target))
        proposed.append(b)
        proposed = np.array(proposed)
        s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(proposed,axis=0)*np.sqrt(model.K),axis=1))]
        equal_s = np.linspace(0,s[-1],len(s))
        angles = np.array([np.interp(equal_s,s,value) for value in proposed.T]).T
        angles = np.array([model.project(q,target) for q in angles])
        if max(norms) < 1e-4:
            break
    crest = angles[np.argmax([model.energy(q) for q in angles])]
    calls = model.root_residual_evaluations
    stationary = model.free_root(crest,target)
    return dict(seed=seed, iterations=iteration+1, string_residual=max(norms), angles=angles,
                newton_calls=model.root_residual_evaluations-calls, gradients=evaluations,
                angle_error=float(np.linalg.norm(stationary[:model.n]-states[side]['z'][:model.n])),
                index=int(np.sum(model.free_modes(stationary)[0]<0)),
                seconds=time.perf_counter()-start_time)
