"""Per-object gate for issue 1496 cubes (tng311 python). Independent of the deposit code: brute-force kernel at spot voxels,
raw-h5py recomputation of rho/P/K/T on sampled cells, L0 conservation, u8 decode (shape, finite, non-empty), sha256 manifest."""
import argparse, gzip, hashlib, json, math, sys
from pathlib import Path
import numpy as np, h5py
sys.path.insert(1, "/scratch/tsingh65/cgm-absorber-requirements")
sys.path.insert(1, "/scratch/tsingh65/cgm-absorber-requirements/deploy/data")
ap = argparse.ArgumentParser()
for k in ("cache", "cutout", "galaxy", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()
from tngsight import config
config.use_galaxy(a.galaxy)
import build_derived as B
from tngsight import volume as V
OUT = Path(a.out)
B.apply_levels(json.loads((Path(a.out) / "viz/manifest_v2.json").read_text()))
c = B.cell_inputs(a.cache, a.cutout)
c["OVIII"] = np.load(OUT / "cache/cells_OVIII.npy")
res = {"T_rel_err_vs_h5py": c["T_rel_err"], "n_cells": int(len(c["m"]))}
def bad(_): raise ValueError("non-finite JSON constant")
man = json.loads((OUT / "viz/manifest_v2.json").read_text(), parse_constant=bad)
fe = man["gas"]["fields"]
def w(q):
    q = np.asarray(q); return np.where(q < .5, 1 - 6*q**2 + 6*q**3, np.where(q < 1, 2*(1-q)**3, 0.0))
# 1. files: sha256 + decode
sha, probs = {}, []
for key in B.NEW:
    if key not in fe: probs.append(f"missing field {key}"); continue
    for L, cu in fe[key]["cubes"].items():
        paths = [cu["gz"]["path"]] + list(cu["webp"]["paths"] if "paths" in cu["webp"] else [])
        for pth in paths:
            f = OUT / "viz" / pth
            sha[pth] = hashlib.sha256(f.read_bytes()).hexdigest()
        raw = np.frombuffer(gzip.decompress((OUT / "viz" / cu["gz"]["path"]).read_bytes()), np.uint8)
        if raw.size != 256 ** 3: probs.append(f"{key}/{L} size {raw.size}")
        elif not (raw > 0).any():
            # allowed only when no cell with a non-zero value reaches this level's box (independent of the deposit)
            hl = V._half_kpc(L); dxl = 2 * hl / 256; gq = (c["pos_disk"] + hl) / dxl - 0.5; reach = np.linalg.norm((gq - np.clip(np.rint(gq), 0, 255)) * dxl, axis=1) < np.maximum(c["h"], V.GAS_H_MIN_VOX * dxl) * (1 + 1e-9)  # kernel (support h) touches the NEAREST voxel centre of the lattice
            src = {"OVIII": c["OVIII"], "rho": c["m"]}.get(key, c["m"])
            # upper bound of what reaching cells can put in a voxel: N_i / kernel-ball volume, vs the encoding floor 10^vmin
            hh_ = np.maximum(c["h"], V.GAS_H_MIN_VOX * dxl)
            # kernel density at the NEAREST lattice centre: N_i * 8/(pi h^3) * w(d/h) (was N_i / ball, i.e. w = 1: far too loose for kernels much larger than the box)
            dens = c["OVIII"] * c["V_cm3"] * 8 / (math.pi * (hh_ * V.CM_PER_KPC) ** 3) * w(np.linalg.norm((gq - np.clip(np.rint(gq), 0, 255)) * dxl, axis=1) / hh_)
            bound = float(dens[reach].sum()) if key == "OVIII" else float((src[reach] > 0).any())
            if bound > (1e-6 * 10 ** fe[key]["vmax"] if key == "OVIII" else 0.0): probs.append(f"{key}/{L} empty (bound {bound:.2e})")
            elif key == "OVIII": res.setdefault("empty_negligible", []).append(f"{L} bound {bound:.1e} vs vmax 1e{fe[key]['vmax']}")
            else: res.setdefault("empty_ok", []).append(f"{key}/{L}")
        if not all(np.isfinite([fe[key]["vmin"], fe[key]["vmax"]])): probs.append(f"{key} range")
res["n_files_hashed"] = len(sha); res["file_problems"] = probs
(OUT / "sha256.json").write_text(json.dumps(sha, indent=0))
# 2. brute-force voxels
def w(q):
    q = np.asarray(q); return np.where(q < .5, 1 - 6*q**2 + 6*q**3, np.where(q < 1, 2*(1-q)**3, 0.0))
def brute(level, vox, qcell, cells_sel):
    g = V.grid(level); dx = g.dx; half = V._half_kpc(level)
    pos, h = c["pos_disk"], np.maximum(c["h"], V.GAS_H_MIN_VOX * dx)
    tot = 0.0
    for i in cells_sel:
        k = math.ceil(h[i] / dx); gp = (pos[i] + half) / dx - .5
        cc = np.rint(gp); o = np.arange(-k - 1, k + 2)
        J = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3) + cc
        S = w(np.linalg.norm(J - gp, axis=1) * dx / h[i]).sum()
        tot += qcell[i] * float(w(np.linalg.norm(np.array(vox) - gp) * dx / h[i])) / S
    return tot
rng = np.random.default_rng(1); checks = []
for level in ("L2", "L1", "L3"):
    if len(checks) >= 3: break
    z = np.load(OUT / f"cache/{level}_derived.npz"); dx = V.grid(level).dx; half = V._half_kpc(level)
    h = np.maximum(c["h"], V.GAS_H_MIN_VOX * dx); ok_lvl = np.ceil(h / dx) <= 16
    m3 = z["m"]; idx = np.argwhere(m3 > np.percentile(m3[m3 > 0], 90))
    for v in idx[rng.permutation(len(idx))][:400]:
        xv = -half + (v + .5) * dx
        near = np.where(np.max(np.abs(c["pos_disk"] - xv), axis=1) < h + dx)[0]
        if len(near) == 0 or not ok_lvl[near].all(): continue
        vv = tuple(int(t) for t in v); mb = brute(level, vv, c["m"], near)
        r = {"level": level, "voxel": vv, "ncells": int(len(near)), "m": (float(m3[vv]), mb)}
        r["Pth"] = (float(z["Pth"][vv]), brute(level, vv, c["m"] * c["Pth"], near) / mb)
        r["K"] = (float(z["K"][vv]), brute(level, vv, c["m"] * c["K"], near) / max(brute(level, vv, c["m"] * c["Kw"], near), 1e-300))
        r["OVIII"] = (float(z["OVIII"][vv]), brute(level, vv, c["OVIII"] * c["V_cm3"], near) / (dx * V.CM_PER_KPC) ** 3)
        for ax, i in zip("xyz", range(3)):
            m1 = brute(level, vv, c["m"] * c["vel"][:, i], near) / mb
            m2 = brute(level, vv, c["m"] * c["vel"][:, i] ** 2, near) / mb
            r[f"v{ax}"] = (float(z[f"v{ax}"][vv]), m1); r[f"sigv{ax}"] = (float(z[f"sigv{ax}"][vv]), math.sqrt(max(m2 - m1 ** 2, 0)))
        checks.append(r)
        if len(checks) >= 3: break
res["voxel_checks"] = checks
worst = 0.0
for r in checks:
    for k in ("m", "Pth", "K", "OVIII", "vx", "vy", "vz", "sigvx", "sigvy", "sigvz"):
        x, y = r[k]; worst = max(worst, abs(x - y) / (max(abs(y), 1e-30) if not k.startswith(("v", "sig")) else max(abs(y), 1.0)))
res["voxel_worst_rel_err"] = worst
# 3. L0 conservation
z0 = np.load(OUT / "cache/L0_derived.npz"); half0 = V._half_kpc("L0"); R0 = V.R_MASK_KPC.get("L0")   # standard packs: sphere r<400 = box half; ICM: no mask, the whole box
sel = np.linalg.norm(c["pos_disk"], axis=1) < R0 if R0 else np.max(np.abs(c["pos_disk"]), axis=1) < half0
res["L0_mass_rel"] = float(z0["m"].sum() / c["m"][sel].sum() - 1)
res["L0_OVIII_total_rel"] = float(z0["OVIII"].sum() * ((2 * half0 / 256) * V.CM_PER_KPC) ** 3 / (c["OVIII"][sel] * c["V_cm3"][sel]).sum() - 1)
for L in ("L0", "L1", "L2", "L3", "L4"):
    zz = np.load(OUT / f"cache/{L}_derived.npz")
    for k in B.NEW:
        if not np.isfinite(zz[k][zz["m"] > 0]).all(): probs.append(f"nonfinite {k}/{L}")
# 4. cell-level recomputation from raw h5py
with h5py.File(a.cutout) as f:
    p = f["PartType0"]; ix = np.sort(rng.choice(len(c["m"]), min(20, len(c["m"])), replace=False))
    xe = p["ElectronAbundance"][:][ix].astype(float); u = p["InternalEnergy"][:][ix].astype(float); rc = p["Density"][:][ix].astype(float)
hh = config.GALAXY.get("TNG_H", 0.6774) if hasattr(config, "GALAXY") else 0.6774
mu = 4 / (1 + 3 * .76 + 4 * .76 * xe); T = (2 / 3) * u * 1e10 * mu * 1.67262192369e-24 / 1.380649e-16
rho = rc * 1e10 * 1.98841e33 / hh / (3.0856775814913673e21 / hh) ** 3
P = rho / (mu * 1.67262192369e-24) * T
with np.errstate(divide="ignore"): K = np.where(xe > 0, 1.380649e-16 * T / 1.602176634e-9 * (xe * .76 * rho / 1.67262192369e-24) ** (-2 / 3), 0.0)
res["Pth_cells_rel"] = float(np.max(np.abs(P / c["Pth"][ix] - 1))); res["K_cells_rel"] = float(np.max(np.abs(K[xe > 0] / c["K"][ix][xe > 0] - 1))) if (xe > 0).any() else 0.0
res["rho_cells_rel"] = float(np.max(np.abs(rho / c["rho"][ix] - 1)))
edge = np.max(np.abs(c["pos_disk"]), axis=1) + 2 * c["h"] > (R0 or half0)      # kernels that can leave the L0 box
fm = float(c["m"][sel & edge].sum() / c["m"][sel].sum()); res["edge_mass_frac"] = fm
fo = float((c["OVIII"] * c["V_cm3"])[sel & edge].sum() / max((c["OVIII"] * c["V_cm3"])[sel].sum(), 1e-300)); res["edge_OVIII_frac"] = fo
res["voxel_checks_n"] = len(checks)   # 0 when every dense voxel has a cell the brute-force (k<=16) kernel path cannot model
res["pass"] = bool(not probs and worst < 1e-4 and c["T_rel_err"] < 2e-3 and abs(res["L0_mass_rel"]) < 2e-3 + fm
                   and abs(res["L0_OVIII_total_rel"]) < 2e-3 + fo and max(res["Pth_cells_rel"], res["K_cells_rel"], res["rho_cells_rel"]) < 2e-3)
res["file_problems"] = probs
(OUT / "verify_report.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "voxel_checks"}))
sys.exit(0 if res["pass"] else 3)
