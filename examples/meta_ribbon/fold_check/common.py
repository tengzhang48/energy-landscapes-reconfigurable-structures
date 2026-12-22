"""Shared helpers for the fold-or-pitchfork check of the creased ring (N = 8). Paths are relative to this file.

The full ring states come from the studies of the parent example and are not stored here (LARGE_FILES.md). They are
read from $META_RIBBON_STATES, by default ``states/`` of examples/meta_ribbon, where those studies write them."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.dont_write_bytecode = True
WORK = Path(__file__).resolve().parent
REPO = WORK.parents[2]
STATES = Path(os.environ.setdefault("META_RIBBON_STATES", str(WORK.parent / "states")))
RESULTS = WORK / "results"
RESULTS.mkdir(exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(WORK.parent)]

import numpy as np

from ring import Ring, free_dof_plan  # noqa: E402  (64-bit JAX)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from reconfig.jax.hessian import count_below, sparse_hessian  # noqa: E402
from reconfig.jax.newton import newton_stationary, newton_minimize  # noqa: E402

N = 8
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:6.0f} s] {s}", flush=True)


def dump(name, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RESULTS / name).write_text(json.dumps(obj, indent=1, default=conv))


class Model:
    """The ring plus what the analysis needs on ALL nodal unknowns (no gauge)."""

    def __init__(self, W=100.0, n_w=2):
        self.R = R = Ring("creases", N, W=W, n_w=n_w, start="flat")
        self.W, self.n_w = W, n_w
        g = R.grid
        self.U, self.M = R.U, R.M
        n = self.n = g.n_nodes
        # layout position (u mod U, row) of every ring node
        self.pos = {}
        for u, r, nd in zip(g.u, g.row, g.glue):
            self.pos[(float(u % R.U), int(r))] = int(nd)
        self.key = [None] * n
        for k, v in self.pos.items():
            self.key[v] = k
        self.strip = np.zeros(n, bool)
        self.strip[np.unique(R.mesh.triangles[R.real])] = True
        parts_X = R.parts_X

        def E_full(xf, phi):
            em, eb, ep, eg = parts_X(xf.reshape(-1, 3), 0.0, phi)
            return em + eb + ep + eg

        self.E_full = E_full
        self.E_jit = jax.jit(E_full)
        self.G_jit = jax.jit(jax.grad(E_full))
        self.Fphi_jit = jax.jit(lambda xf, phi: jax.jvp(lambda p: jax.grad(E_full)(xf, p), (phi,), (1.0,))[1])
        self.plan_full = free_dof_plan(R.mesh, np.ones((n, 3), bool))

    # -- states -----------------------------------------------------------
    def X(self, x):
        return np.asarray(self.R.full(jnp.asarray(x)))

    def grad_full(self, X, phi):
        return np.asarray(self.G_jit(jnp.asarray(X.ravel()), jnp.float64(phi))).reshape(-1, 3)

    def energy(self, X, phi):
        return float(self.E_jit(jnp.asarray(X.ravel()), jnp.float64(phi)))

    def parts(self, X, phi):
        return [float(v) for v in self.R.parts_X(jnp.asarray(X), 0.0, jnp.float64(phi))]

    def hess_full(self, X, phi):
        return sparse_hessian(self.E_full, jnp.asarray(X.ravel()), self.plan_full, (jnp.float64(phi),))

    def index(self, x, phi):
        return int(count_below(self.R.hessian(x, 0.0, phi), 0.0))

    def newton(self, x0, phi, gtol=None, max_steps=30):
        gtol = 1e-6 * (self.W / 100.0) ** 3 if gtol is None else gtol
        return newton_stationary(self.R.energy, jnp.asarray(x0), self.R.plan,
                                 args=(jnp.float64(0.0), jnp.float64(phi)), gtol=gtol, max_steps=max_steps)

    # -- relabellings -----------------------------------------------------
    def perm(self, s, k):
        """Node permutation of u -> s u + k M (same row): (X o sigma)[n] = X[perm[n]]."""
        p = np.empty(self.n, int)
        for nd, (u, r) in enumerate(self.key):
            p[nd] = self.pos[(float((s * u + k * self.M) % self.U), r)]
        return p

    # -- rigid motions ----------------------------------------------------
    def rigid_basis(self, X):
        c = X - X.mean(axis=0)
        B = []
        for a in range(3):
            v = np.zeros_like(X)
            v[:, a] = 1.0
            B.append(v.ravel())
        for a in range(3):
            e = np.zeros(3)
            e[a] = 1.0
            B.append(np.cross(e, c).ravel())
        Q, _ = np.linalg.qr(np.array(B).T)
        return Q


def ops():
    """The 16 operations of D_8 on the material: (s, k) stands for u -> s u + k M."""
    return [(s, k) for s in (1, -1) for k in range(8)]


def op_name(s, k):
    if s == 1:
        return f"rot {45 * k}"
    return f"mirror {22.5 * k:g} ({'crease' if k % 2 == 0 else 'mid-segment'} line)"


def kabsch(Z, X, det, weight):
    """Best isometry x = Q z + t with det Q = det (+1 proper, -1 improper) over the nodes where weight is True."""
    Zs, Xs = Z[weight], X[weight]
    zc, xc = Zs.mean(axis=0), Xs.mean(axis=0)
    H = (Zs - zc).T @ (Xs - xc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    Q = Vt.T @ np.diag([1.0, 1.0, det * d]) @ U.T
    t = xc - Q @ zc
    rms = float(np.sqrt(np.mean(np.sum((Zs @ Q.T + t - Xs) ** 2, axis=1))))
    return Q, t, rms
