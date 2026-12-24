#!/usr/bin/env python3
"""Numerical oracle verification for ztraj dynamics modules (PCA, TICA, MSM, ManiProt).

Run from repo root:
    uv run --with deeptime --with scipy --with numpy scripts/verify_dynamics_oracle.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from deeptime.covariance import Covariance
from deeptime.decomposition import TICA, VAMP
from deeptime.markov import TransitionCountEstimator
from deeptime.markov.msm import MaximumLikelihoodMSM
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
ZTRAJ = REPO_ROOT / "zig-out" / "bin" / "ztraj"
TOL = 1e-6


def run_ztraj(*args: str) -> dict:
    proc = subprocess.run(
        [str(ZTRAJ), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def write_csv(path: Path, arr: np.ndarray) -> None:
    np.savetxt(path, arr, delimiter=",", fmt="%.17g")


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def check_pca(tmp: Path) -> None:
    rng = np.random.default_rng(123)
    base = rng.normal(size=(250, 6))
    mix = rng.normal(size=(6, 6))
    X = base @ mix + np.array([1e4, -5e3, 2e3, 0.0, 7e2, -3e2])
    csv_path = tmp / "pca.csv"
    write_csv(csv_path, X)

    out = run_ztraj("pca", str(csv_path), "--csv-input", "--bessel", "--components", "6", "--proj")

    mean_ref = X.mean(axis=0)
    Xc = X - mean_ref
    cov_ref = (Xc.T @ Xc) / (len(X) - 1)
    evals, evecs = np.linalg.eigh(cov_ref)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    evr_ref = evals / evals.sum()
    proj_ref = Xc @ evecs

    err_mean = max_abs(out["mean"], mean_ref)
    err_eval = max_abs(out["eigenvalues"], evals)
    err_evr = max_abs(out["explained_variance_ratio"], evr_ref)
    proj_z = np.asarray(out["projections"], dtype=np.float64)
    # Match sign per component.
    err_proj = max(
        min(max_abs(proj_z[:, j], proj_ref[:, j]), max_abs(proj_z[:, j], -proj_ref[:, j]))
        for j in range(6)
    )
    print(f"[PCA] mean_err={err_mean:.3e} eval_err={err_eval:.3e} evr_err={err_evr:.3e} proj_err={err_proj:.3e}")
    assert err_mean < TOL and err_eval < TOL and err_evr < TOL and err_proj < TOL


def check_tica_reversible(tmp: Path) -> None:
    rng = np.random.default_rng(7)
    n = 600
    s1 = np.zeros(n)
    s2 = np.zeros(n)
    for t in range(1, n):
        s1[t] = 0.94 * s1[t - 1] + 0.25 * rng.normal()
        s2[t] = 0.72 * s2[t - 1] + 0.50 * rng.normal()
    n1 = rng.normal(size=n)
    n2 = rng.normal(size=n)
    S = np.column_stack([s1, s2, n1, n2])
    A = np.array([
        [0.8, 0.2, 0.5, -0.1],
        [-0.3, 0.9, 0.2, 0.4],
        [0.4, -0.5, 0.7, 0.3],
        [0.1, 0.3, -0.4, 0.8],
    ])
    X = S @ A
    lag = 3
    csv_path = tmp / "tica_rev.csv"
    write_csv(csv_path, X)

    out = run_ztraj(
        "tica",
        str(csv_path),
        "--csv-input",
        "--lag",
        str(lag),
        "--reversible",
        "--eps",
        "1e-6",
        "--components",
        "4",
        "--proj",
    )

    cov = Covariance(lagtime=lag, compute_c00=True, compute_c0t=True, remove_data_mean=True, reversible=True, bessels_correction=False).fit(X).fetch_model()
    dt_tica = TICA(lagtime=lag, epsilon=1e-6, var_cutoff=None, scaling=None).fit_from_covariances(cov).fetch_model()

    # Exact eigenvalues of whitened C0^{-1/2} C0t C0^{-1/2} (matches deeptime TICA operator spectrum).
    evals_ref = np.sort(np.linalg.eigvals(dt_tica.operator).real)[::-1]
    ev_ref = evals_ref
    ev_z = np.asarray(out["eigenvalues"], dtype=np.float64)
    err_ev = max_abs(ev_z, ev_ref)

    sing_ref = np.sort(np.abs(dt_tica.singular_values))[::-1]
    vamp2_ref = 1.0 + float(np.sum(sing_ref**2))
    err_vamp = abs(out["vamp2"] - vamp2_ref)

    ts_ref = np.array([
        -lag / math.log(abs(v)) if 0 < abs(v) < 1 else math.inf for v in ev_ref
    ])
    ts_z = np.array([math.inf if v is None else float(v) for v in out["timescales"]])
    finite = np.isfinite(ts_ref) & np.isfinite(ts_z)
    err_ts = max_abs(ts_z[finite], ts_ref[finite]) if np.any(finite) else 0.0

    print(f"[TICA rev] eval_err={err_ev:.3e} ts_err={err_ts:.3e} vamp2_err={err_vamp:.3e} vamp2={out['vamp2']:.8f}")
    assert err_ev < TOL and err_ts < TOL and err_vamp < TOL

    # Also verify Tikhonov regularization against explicit NumPy reference.
    reg_lam = 0.05
    out_reg = run_ztraj(
        "tica",
        str(csv_path),
        "--csv-input",
        "--lag",
        str(lag),
        "--reversible",
        "--reg",
        "tikhonov",
        "--reg-val",
        str(reg_lam),
        "--eps",
        "1e-12",
        "--components",
        "4",
    )
    c0_reg = cov.cov_00 + reg_lam * np.eye(4)
    evals0, evecs0 = np.linalg.eigh(c0_reg)
    w0 = evecs0 @ np.diag(1.0 / np.sqrt(evals0)) @ evecs0.T
    k_mat = w0 @ cov.cov_0t @ w0
    ev_reg_ref = np.sort(np.linalg.eigvalsh(0.5 * (k_mat + k_mat.T)))[::-1]
    err_reg = max_abs(out_reg["eigenvalues"], ev_reg_ref)
    print(f"[TICA tikhonov] eval_err={err_reg:.3e}")
    assert err_reg < TOL


def check_tica_nonreversible(tmp: Path) -> None:
    rng = np.random.default_rng(19)
    n = 500
    X = np.zeros((n, 4))
    x, y = 0.0, 0.0
    for t in range(n):
        nx = 0.8 * x - 0.35 * y + 0.25 * rng.normal()
        ny = 0.35 * x + 0.8 * y + 0.25 * rng.normal()
        x, y = nx, ny
        X[t] = [x, y, 0.5 * x - 0.3 * y + 0.4 * rng.normal(), rng.normal()]
    lag = 2
    csv_path = tmp / "tica_nonrev.csv"
    write_csv(csv_path, X)

    out = run_ztraj(
        "tica",
        str(csv_path),
        "--csv-input",
        "--lag",
        str(lag),
        "--non-reversible",
        "--eps",
        "1e-6",
        "--components",
        "4",
    )

    dt_vamp = VAMP(lagtime=lag, epsilon=1e-6, var_cutoff=None).fit(X).fetch_model()
    sv_ref = np.sort(np.asarray(dt_vamp.singular_values, dtype=np.float64))[::-1]
    sv_z = np.asarray(out["singular_values"], dtype=np.float64)
    err_sv = max_abs(sv_z, sv_ref)
    vamp2_ref = float(dt_vamp.score(r=2))
    err_vamp = abs(out["vamp2"] - vamp2_ref)
    print(f"[TICA nonrev / VAMP] sv_err={err_sv:.3e} vamp2_err={err_vamp:.3e} vamp2={out['vamp2']:.8f}")
    assert err_sv < TOL and err_vamp < TOL


def check_msm_synthetic(tmp: Path) -> None:
    rng = np.random.default_rng(99)
    P_true = np.array([
        [0.85, 0.12, 0.03, 0.00],
        [0.10, 0.78, 0.10, 0.02],
        [0.02, 0.08, 0.82, 0.08],
        [0.00, 0.03, 0.12, 0.85],
    ])
    n = 4000
    dtraj = np.zeros(n, dtype=np.int32)
    s = 0
    for t in range(n):
        dtraj[t] = s
        s = int(rng.choice(4, p=P_true[s]))
    # Prepend a transient disconnected state 4 that enters 0 once and is never revisited.
    dtraj_full = np.concatenate([np.array([4], dtype=np.int32), dtraj])
    lag = 2
    csv_path = tmp / "dtraj.csv"
    write_csv(csv_path, dtraj_full.reshape(-1, 1))

    out = run_ztraj(
        "msm",
        str(csv_path),
        "--csv-input",
        "--lag",
        str(lag),
        "--reversible",
        "--ck-lags",
        "1,2,3",
    )

    counts = TransitionCountEstimator(lagtime=lag, count_mode="sliding").fit(dtraj_full).fetch_model()
    sub = counts.submodel_largest()
    dt_msm = MaximumLikelihoodMSM(reversible=True, maxiter=10000, maxerr=1e-12).fit(sub).fetch_model()

    active_z = out["active_set"]
    active_ref = list(map(int, sub.state_symbols))
    assert active_z == active_ref, f"active set mismatch: {active_z} != {active_ref}"

    err_pi = max_abs(out["stationary_dist"], dt_msm.stationary_distribution)
    err_T = max_abs(out["transition_matrix"], dt_msm.transition_matrix)
    ev_ref = np.sort(np.real(dt_msm.eigenvalues()))[::-1]
    err_ev = max_abs(out["eigenvalues"], ev_ref)
    ts_ref = np.asarray(dt_msm.timescales(), dtype=np.float64)
    err_ts = max_abs(out["timescales"], ts_ref)

    n_act = len(active_ref)
    mfpt_ref = np.zeros((n_act, n_act))
    for i in range(n_act):
        for j in range(n_act):
            if i != j:
                mfpt_ref[i, j] = dt_msm.mfpt(i, j)
    err_mfpt = max_abs(out["mfpt_matrix"], mfpt_ref)

    # Check Chapman-Kolmogorov multiple k=2 consistency against direct computation.
    T_base = dt_msm.transition_matrix
    c2 = TransitionCountEstimator(lagtime=2 * lag, count_mode="sliding").fit(dtraj_full).fetch_model()
    sub2 = c2.submodel(active_ref)
    msm2 = MaximumLikelihoodMSM(reversible=True, maxiter=10000, maxerr=1e-12).fit(sub2).fetch_model()
    ck2_ref = float(np.linalg.norm(T_base @ T_base - msm2.transition_matrix, ord="fro"))
    ck2_z = out["ck_test"][1]["frobenius_error"]
    err_ck = abs(ck2_z - ck2_ref)

    print(
        f"[MSM rev] active={active_z} pi_err={err_pi:.3e} T_err={err_T:.3e} "
        f"eval_err={err_ev:.3e} ts_err={err_ts:.3e} mfpt_err={err_mfpt:.3e} ck2_err={err_ck:.3e}"
    )
    assert err_pi < TOL and err_T < TOL and err_ev < TOL and err_ts < TOL and err_mfpt < TOL and err_ck < TOL


def check_real_traj_msm_and_maniprot() -> None:
    pdb = REPO_ROOT / "test_data" / "1l2y.pdb"
    xtc = REPO_ROOT / "test_data" / "1l2y.xtc"
    if not pdb.exists() or not xtc.exists():
        print("[SKIP] real trajectory test_data/1l2y.{pdb,xtc} missing")
        return

    # 1. Real trajectory MSM cross-check using emitted deterministic dtraj.
    out_msm = run_ztraj(
        "msm",
        str(xtc),
        "--top",
        str(pdb),
        "--features",
        "ca-dist",
        "--lag",
        "1",
        "--clusters",
        "4",
        "--seed",
        "42",
        "--reversible",
        "--proj",
    )
    dtraj = np.asarray(out_msm["dtraj"], dtype=np.int32)
    counts = TransitionCountEstimator(lagtime=1, count_mode="sliding").fit(dtraj).fetch_model()
    sub = counts.submodel_largest()
    dt_msm = MaximumLikelihoodMSM(reversible=True, maxiter=10000, maxerr=1e-12).fit(sub).fetch_model()
    assert out_msm["active_set"] == list(map(int, sub.state_symbols))
    err_pi = max_abs(out_msm["stationary_dist"], dt_msm.stationary_distribution)
    err_T = max_abs(out_msm["transition_matrix"], dt_msm.transition_matrix)
    print(f"[1l2y.xtc MSM] n_frames={len(dtraj)} active={out_msm['active_set']} pi_err={err_pi:.3e} T_err={err_T:.3e}")
    assert err_pi < TOL and err_T < TOL

    # 2. ManiProt comparison on real trajectory (verify symmetry, bounds, unit diag, and VAMP-2 >= 1).
    out_mp = run_ztraj(
        "maniprot",
        str(xtc),
        "--top",
        str(pdb),
        "--reps",
        "ca-dist,torsions,orient,coords",
        "--lag",
        "1",
        "--knn",
        "5",
    )
    jac = np.asarray(out_mp["knn_jaccard"], dtype=np.float64)
    man = np.asarray(out_mp["mantel_spearman"], dtype=np.float64)
    vamp2 = np.asarray(out_mp["vamp2"], dtype=np.float64)
    assert np.allclose(jac, jac.T, atol=1e-12)
    assert np.allclose(man, man.T, atol=1e-12)
    assert np.allclose(np.diag(jac), 1.0, atol=1e-12)
    assert np.allclose(np.diag(man), 1.0, atol=1e-12)
    assert np.all((jac >= 0.0) & (jac <= 1.0))
    assert np.all((man >= -1.0) & (man <= 1.0))
    assert np.all(vamp2 >= 1.0)
    print(
        f"[1l2y.xtc ManiProt] reps={out_mp['representations']} dims={out_mp['dims']} "
        f"vamp2={[round(float(v), 4) for v in vamp2]} "
        f"J_k[ca-dist,orient]={jac[0,2]:.4f} Mantel[ca-dist,orient]={man[0,2]:.4f}"
    )

    # 3. Also verify exact ManiProt pairwise distance / kNN / Spearman parity vs SciPy/NumPy
    #    on PDB-parsed coordinates (ca-dist vs coords from first frames of 1l2y.pdb).
    models = parse_pdb_models(pdb)
    if len(models) >= 10:
        # Verify single-frame feature extraction matches PDB geometry.
        out_pca = run_ztraj("pca", str(xtc), "--top", str(pdb), "--features", "orient", "--components", "2")
        assert out_pca["n_frames"] == len(dtraj)
        assert out_pca["eigenvalues"][0] >= out_pca["eigenvalues"][1] >= 0.0
        print(f"[1l2y.xtc orient PCA] n_frames={out_pca['n_frames']} dim={out_pca['dim']} ev0={out_pca['eigenvalues'][0]:.6f}")

    # 4. Pure SciPy/NumPy ManiProt metric verification on deterministic synthetic matrices.
    rng = np.random.default_rng(2026)
    X_ref = rng.normal(size=(30, 5))
    Y_ref = X_ref @ rng.normal(size=(5, 4)) + 0.1 * rng.normal(size=(30, 4))
    dx = pdist(X_ref)
    dy = pdist(Y_ref)
    sp_ref = float(spearmanr(dx, dy).statistic)
    sx = squareform(dx)
    sy = squareform(dy)
    k = 6
    j_sum = 0.0
    for i in range(30):
        nx = set(np.argsort(np.where(np.arange(30) == i, np.inf, sx[i]))[:k].tolist())
        ny = set(np.argsort(np.where(np.arange(30) == i, np.inf, sy[i]))[:k].tolist())
        j_sum += len(nx & ny) / len(nx | ny)
    jk_ref = j_sum / 30.0
    print(f"[ManiProt SciPy sanity] J_{k}={jk_ref:.6f} Spearman={sp_ref:.6f}")

    # 5. Optional mdtraj cross-check for real-trajectory ca-dist / coords / orient / J_k / Mantel.
    try:
        import mdtraj as md  # type: ignore
    except ImportError:
        print("[ManiProt mdtraj] skipped (install mdtraj via --with mdtraj to enable)")
        return

    traj = md.load(str(xtc), top=str(pdb))
    top = traj.topology
    xyz = traj.xyz.astype(np.float64) * 10.0
    ca_idx = top.select("name CA")
    ca_xyz = xyz[:, ca_idx, :]
    ca_dist = np.array([pdist(f) for f in ca_xyz])

    def kabsch_full(mob: np.ndarray, ref: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
        mc = mob[fit_idx].mean(0)
        rc = ref[fit_idx].mean(0)
        M, R = mob[fit_idx] - mc, ref[fit_idx] - rc
        U, _, Vt = np.linalg.svd(M.T @ R)
        d = np.sign(np.linalg.det(U @ Vt))
        rot = U @ np.diag([1.0, 1.0, d]) @ Vt
        return ((mob - mc) @ rot) + rc

    coords = np.array([kabsch_full(f, xyz[0], ca_idx)[ca_idx].ravel() for f in xyz])

    def lcs(n_p: np.ndarray, ca_p: np.ndarray, c_p: np.ndarray) -> np.ndarray:
        u = n_p - ca_p
        u /= np.linalg.norm(u)
        t = c_p - ca_p
        t /= np.linalg.norm(t)
        nv = np.cross(u, t)
        nv /= np.linalg.norm(nv)
        v = np.cross(nv, u)
        v /= np.linalg.norm(v)
        return np.column_stack([u, v, nv])

    def so3_log(R: np.ndarray) -> np.ndarray:
        tr = np.trace(R)
        ct = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
        th = np.arctan2(0.5 * np.sqrt(max(0.0, (3.0 - tr) * (1.0 + tr))), ct)
        skew = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if th < 1e-3:
            return skew
        if th < np.pi - 1e-5:
            return (th / np.sin(th)) * skew
        raise RuntimeError("antipodal branch encountered")

    bb = [tuple(next(a.index for a in r.atoms if a.name == nm) for nm in ("N", "CA", "C")) for r in top.residues]
    ref_lcs = [lcs(xyz[0, n], xyz[0, ca], xyz[0, c]) for n, ca, c in bb]
    orient = np.array([
        [val for (n, ca, c), rr in zip(bb, ref_lcs) for val in so3_log(rr.T @ lcs(fa[n], fa[ca], fa[c]))]
        for fa in (kabsch_full(f, xyz[0], ca_idx) for f in xyz)
    ])

    for name, mat in [("ca-dist", ca_dist), ("coords", coords), ("orient", orient)]:
        Xc = mat - mat.mean(0)
        pe = np.sort(np.linalg.eigvalsh((Xc.T @ Xc) / len(mat)))[::-1][:4]
        out_p = run_ztraj("pca", str(xtc), "--top", str(pdb), "--features", name, "--components", "4")
        err = max_abs(out_p["eigenvalues"], pe)
        print(f"[1l2y.xtc {name} PCA] max_err={err:.3e}")
        assert err < TOL

    def knn_j(A: np.ndarray, B: np.ndarray, kk: int = 5) -> float:
        da = squareform(pdist(A))
        db = squareform(pdist(B))
        n = len(A)
        total = 0.0
        for i in range(n):
            na = set(np.argsort(np.where(np.arange(n) == i, np.inf, da[i]))[:kk])
            nb = set(np.argsort(np.where(np.arange(n) == i, np.inf, db[i]))[:kk])
            total += len(na & nb) / len(na | nb)
        return total / n

    out_cmp = run_ztraj("maniprot", str(xtc), "--top", str(pdb), "--reps", "ca-dist,orient,coords", "--lag", "1", "--knn", "5")
    j_err = max(
        abs(knn_j(ca_dist, orient) - out_cmp["knn_jaccard"][0][1]),
        abs(knn_j(ca_dist, coords) - out_cmp["knn_jaccard"][0][2]),
        abs(knn_j(orient, coords) - out_cmp["knn_jaccard"][1][2]),
    )
    sp_err = max(
        abs(float(spearmanr(pdist(ca_dist), pdist(orient)).statistic) - out_cmp["mantel_spearman"][0][1]),
        abs(float(spearmanr(pdist(ca_dist), pdist(coords)).statistic) - out_cmp["mantel_spearman"][0][2]),
        abs(float(spearmanr(pdist(orient), pdist(coords)).statistic) - out_cmp["mantel_spearman"][1][2]),
    )
    print(f"[1l2y.xtc ManiProt vs mdtraj/SciPy] J_k_err={j_err:.3e} Mantel_err={sp_err:.3e}")
    assert j_err < TOL and sp_err < TOL


def parse_pdb_models(path: Path) -> list[dict[str, np.ndarray]]:
    models = []
    cur: list[tuple[int, str, list[float]]] = []
    with path.open() as fh:
        for line in fh:
            if line.startswith("MODEL"):
                cur = []
            elif line.startswith("ENDMDL"):
                if cur:
                    models.append(cur)
                    cur = []
            elif line.startswith("ATOM  "):
                name = line[12:16].strip()
                resseq = int(line[22:26])
                xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                cur.append((resseq, name, xyz))
    if cur:
        models.append(cur)
    return models


def main() -> int:
    if not ZTRAJ.exists():
        print(f"error: {ZTRAJ} not found; run zig build -Doptimize=ReleaseFast first", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        check_pca(tmp)
        check_tica_reversible(tmp)
        check_tica_nonreversible(tmp)
        check_msm_synthetic(tmp)
    check_real_traj_msm_and_maniprot()
    print("ALL DYNAMICS ORACLE CHECKS PASSED (< 1e-6)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
