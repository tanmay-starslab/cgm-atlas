#!/usr/bin/env python3
"""Issue #1496: derived hosted-viz gas cubes for one object: rho, sigvx/sigvy/sigvz, OVIII, Pth, K.

    python deploy/data/build_derived.py --cache <viz_cache/gas> --cutout <slim.hdf5> --out <dir> \
        [--levels L0,L1,L2,L3,L4] [--ion-table-dir DIR] [--base-manifest manifest_v2.json] [--no-oviii]

Reuses the shipped deposit (`tngsight.deposit.scatter`, same kernel, floor GAS_H_MIN_VOX and level masks as every
other cube) and the shipped u8 writers. Cell inputs (pos_disk, h, V_cm3, m, nH, T) come from the existing cell cache;
everything new is computed from the slim cutout (h5py) in float64:

  rho   [g cm^-3]  gas mass density = m / V_vox (log10-u8). The mass weight the viewer's velocity maps need.
  sigv* [km/s]     mass-weighted WITHIN-voxel dispersion per disk axis, sqrt(<v_i^2> - <v_i>^2) (linear u8 on [0, S]).
                   With vx,vy,vz this gives the exact law of total variance the loader applies along a line of sight.
  OVIII [cm^-3]    O VIII number density, trident ion field O_p7_number_density from the SAME slim CLOUDY (HM2012 SS)
                   table as O VII (log10-u8, extensive: N = n V deposited).
  Pth   [K cm^-3]  P_th/k_B = n T, n = rho / (mu m_p), mu = 4 / (1 + 3 X_H + 4 X_H x_e) (X_H = 0.76, x_e =
                   ElectronAbundance; TNG data-access recipe, Nelson+2019 CompAC 6, 2). Mass-weighted mean (log10-u8).
  K     [keV cm^2] k_B T n_e^(-2/3), n_e = x_e X_H rho / m_p (Voit 2005 Rev. Mod. Phys. 77, 207 convention).
                   Mass-weighted mean of the per-cell K (log10-u8).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))
import numpy as np  # noqa: E402
from tngsight import deposit as D, volume as V, vizpack as VP  # noqa: E402

X_H = 0.76                      # TNG data-access recipe for mu and n_H
M_P = 1.67262192369e-24         # g
K_B = 1.380649e-16              # erg/K
MSUN = 1.98841e33               # g
KEV_ERG = 1.602176634e-9        # erg per keV
SIG_STEP = 10.0                 # km/s: sigma range is rounded up to a multiple of this
NEW = ("rho", "OVIII", "Pth", "K", "sigvx", "sigvy", "sigvz")
SIG = ("sigvx", "sigvy", "sigvz")
META = {
    "rho": ("rho_gas", "g cm^-3", "density", "viridis", "gas mass density = cell mass deposited / voxel volume"),
    "OVIII": ("n(O VIII)", "cm^-3", "density", "magma", "('gas','O_p7_number_density') * V_cell, same slim HM2012 table as O VII"),
    "Pth": ("P_th/k_B", "K cm^-3", "mass_weighted", "inferno", "mass-weighted n T, n = rho/(mu m_p), mu = 4/(1+3X_H+4X_H x_e), X_H = 0.76"),
    "K": ("K", "keV cm^2", "mass_weighted", "cividis", "mass-weighted k_B T n_e^(-2/3), n_e = x_e X_H rho/m_p"),
}
for _i, _k in enumerate(SIG):
    META[_k] = (f"sigma_v{'xyz'[_i]}", "km/s", "velocity_dispersion", "tng_vel",
                "mass-weighted within-voxel dispersion sqrt(<v_i^2> - <v_i>^2), disk axis " + "xyz"[_i])
for _k, (_l, _u, _kind, _c, _s) in META.items():
    V.FIELDS[_k] = {"label": _l, "units": _u, "kind": _kind, "cmap": _c}
    V.SOURCES[_k] = _s


def finite_json(o):
    """Non-finite floats -> None: the deposit numbers of the signed m*v_i totals carry inf/NaN, and json.dumps would
    write Infinity (invalid JSON; the browser's JSON.parse rejects the whole manifest)."""
    if isinstance(o, dict):
        return {k: finite_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [finite_json(v) for v in o]
    return None if isinstance(o, float) and not math.isfinite(o) else o


def apply_levels(man):
    """Use the level boxes / L0 radial mask of the hosted manifest (ICM packs are 4000/1000/250/62.5/15 kpc, no mask; the default
    400/100/25/6.25/1.5 would deposit the right cells into the wrong boxes). No-op for the standard packs."""
    for L, lv in man["levels"].items():
        if L.startswith("L"):
            V.ALL_GAS_LEVELS[L] = float(lv["half_kpc"])
            if L in V.GAS_LEVELS: V.GAS_LEVELS[L] = float(lv["half_kpc"])
            if lv.get("r_mask_kpc") is None: V.R_MASK_KPC.pop(L, None)
            else: V.R_MASK_KPC[L] = float(lv["r_mask_kpc"])


def entropy_K(T, n_e):
    """(K, Kw) [keV cm^2]. x_e = 0 cells (cold neutral gas in SIMBA/FIRE) have n_e = 0 and no electron entropy (K would be inf):
    K = 0 there and the weight Kw = 0, so the mass-weighted mean runs over the n_e > 0 mass only."""
    n_e = np.asarray(n_e, dtype=np.float64)
    with np.errstate(divide="ignore"):
        K = np.where(n_e > 0, K_B * np.asarray(T) / KEV_ERG * n_e ** (-2.0 / 3.0), 0.0)
    return K, (n_e > 0).astype(np.float64)


def cell_inputs(cache, cutout):
    """float64 per-cell arrays in slim-cutout order, plus the independent T check (cache T vs h5py recomputation)."""
    import h5py
    c = V.load_cells(cache, names=("pos_disk", "h", "V_cm3", "m", "nH", "T"))
    if c is None:
        raise SystemExit(f"cell cache incomplete in {cache}")
    with h5py.File(cutout, "r") as f:
        p = f["PartType0"]
        xe = p["ElectronAbundance"][:].astype(np.float64)
        u = p["InternalEnergy"][:].astype(np.float64)            # (km/s)^2
    m_g = c["m"] * MSUN
    rho = m_g / c["V_cm3"]
    mu = 4.0 / (1.0 + 3.0 * X_H + 4.0 * X_H * xe)
    T_h5 = (5.0 / 3.0 - 1.0) * u * 1e10 * mu * M_P / K_B
    c["T_rel_err"] = float(np.max(np.abs(T_h5 / c["T"] - 1.0)))
    c["rho"] = rho
    c["Pth"] = rho / (mu * M_P) * c["T"]                          # n T, T from the shipped cache (== h5py T, see T_rel_err)
    n_e = xe * X_H * rho / M_P
    c["K"], c["Kw"] = entropy_K(c["T"], n_e)
    c["vel"] = V.cell_velocities(cutout, c["pos_disk"])
    return c


def oviii_cells(cutout, ion_table_dir, workdir):
    """n(O VIII) [cm^-3] per cell via trident on the same slim HM2012 table as every registry ion."""
    from tngsight.generate import import_trident, yt_load_kwargs, ION_TABLE_FILE
    yt, trident = import_trident(workdir, ion_table_dir)
    ds = yt.load(str(cutout), index_filename=str(Path(workdir) / "cutout.ewah"), **yt_load_kwargs())
    if ("gas", "metallicity") not in ds.derived_field_list:
        ds.add_field(("gas", "metallicity"), function=lambda field, data: data["PartType0", "GFM_Metallicity"],
                     sampling_type="local", units="", force_override=True)
    trident.add_ion_fields(ds, ions=["O VIII"], ftype="gas", ionization_table=str(Path(ion_table_dir) / ION_TABLE_FILE))
    return np.asarray(ds.all_data()["gas", "O_p7_number_density"].to("cm**-3").d, dtype=np.float64)


def deposit_level(c, level, workers):
    """One scatter -> float cubes {rho, OVIII, Pth, K, vx, vy, vz, sigvx.., m}; L0 masked beyond 400 kpc."""
    m = c["m"]
    q = {"m": m, "N_OVIII": c["OVIII"] * c["V_cm3"] if "OVIII" in c else None,
         "mP": m * c["Pth"], "mK": m * c["K"], "mKw": m * c["Kw"]}
    for i, a in enumerate("xyz"):
        q[f"mv{a}"] = m * c["vel"][:, i]
        q[f"mv{a}2"] = m * c["vel"][:, i] ** 2
    q = {k: v for k, v in q.items() if v is not None}
    g = V.grid(level)
    h = np.maximum(c["h"], V.GAS_H_MIN_VOX * g.dx)
    dep = D.scatter(c["pos_disk"], h, q, g, workers=workers)
    G = dep.grids
    vvox = (g.dx * V.CM_PER_KPC) ** 3
    pos = G["m"] > 0
    msk = V.level_mask(level, G["m"].shape[0])
    keep = pos if msk is None else pos & msk
    out = {"m": np.where(keep, G["m"], 0.0), "rho": np.where(keep, G["m"] * MSUN / vvox, 0.0)}
    def mean(num):
        a = np.full(G["m"].shape, np.nan)
        np.divide(num, G["m"], out=a, where=keep)
        return a
    out["Pth"] = np.nan_to_num(mean(G["mP"]), nan=0.0)
    a = np.full(G["m"].shape, np.nan)                      # K: mass-weighted over the n_e > 0 mass only
    np.divide(G["mK"], G["mKw"], out=a, where=keep & (G["mKw"] > 0))
    out["K"] = np.nan_to_num(a, nan=0.0)
    if "N_OVIII" in G:
        out["OVIII"] = np.where(msk if msk is not None else True, G["N_OVIII"] / vvox, 0.0)
    for a in "xyz":
        v = mean(G[f"mv{a}"])
        out[f"v{a}"] = v
        out[f"sigv{a}"] = np.sqrt(np.maximum(mean(G[f"mv{a}2"]) - v ** 2, 0.0))
    return out, dep


def quantize_sigma(values, mask, S):
    """Unsigned linear u8: q = 0 empty, else 1 + rint(sigma / S * 254) (the loader's (q-1)/254 over [0, S])."""
    v = np.asarray(values, np.float64)
    ok = np.isfinite(v) & (np.asarray(mask) if mask is not None else True)
    q = np.zeros(v.shape, np.uint8)
    q[ok] = np.clip(1.0 + np.rint(np.clip(v[ok], 0, S) / S * 254.0), 1, 255).astype(np.uint8)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cutout", required=True)
    ap.add_argument("--out", required=True, help="writes <out>/viz/gas/<L>/*, <out>/viz/manifest_v2.json, <out>/cache/")
    ap.add_argument("--levels", default="L0,L1,L2,L3,L4")
    ap.add_argument("--ion-table-dir", default=None)
    ap.add_argument("--base-manifest", default=None)
    ap.add_argument("--galaxy", default=None, help="galaxy.json / record.json of the object (default: the 488530 record)")
    ap.add_argument("--only-new", action="store_true", help="with --base-manifest: write a manifest holding only the new fields (separate derived dataset)")
    ap.add_argument("--no-oviii", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.galaxy:                                        # frame, centre, SubhaloVel, R200c of this object
        from tngsight import config
        config.use_galaxy(a.galaxy)
    if a.base_manifest: apply_levels(json.loads(Path(a.base_manifest).read_text()))
    out = Path(a.out); viz = out / "viz"; cdir = out / "cache"; cdir.mkdir(parents=True, exist_ok=True)
    levels = a.levels.split(",")
    rep = {"timings": {}}
    t0 = time.time()
    c = cell_inputs(a.cache, a.cutout)
    rep["T_rel_err_vs_h5py"] = c["T_rel_err"]
    if not a.no_oviii:
        p = cdir / "cells_OVIII.npy"
        if p.is_file():
            c["OVIII"] = np.load(p)
        else:
            with tempfile.TemporaryDirectory(prefix="oviii_") as td:
                c["OVIII"] = oviii_cells(a.cutout, a.ion_table_dir, td)
            np.save(p, c["OVIII"])
    rep["timings"]["cells_s"] = round(time.time() - t0, 1)
    cubes, deps = {}, {}
    for L in levels:
        t = time.time()
        cubes[L], dep = deposit_level(c, L, a.workers)
        deps[L] = V.deposit_numbers(dep)
        rep["timings"][f"deposit_{L}_s"] = round(time.time() - t, 1)
        np.savez(cdir / f"{L}_derived.npz", **{k: v.astype(np.float32) for k, v in cubes[L].items()})
    keys = [k for k in NEW if k != "OVIII" or "OVIII" in c]
    S = float(SIG_STEP * math.ceil(VP.weighted_percentile(
        np.concatenate([cubes["L0" if "L0" in cubes else levels[0]][k].ravel() for k in SIG]),
        np.tile(cubes["L0" if "L0" in cubes else levels[0]]["m"].ravel(), 3), 99.9) / SIG_STEP))
    fields = {}
    t = time.time()
    pool = ProcessPoolExecutor(max_workers=a.workers)
    for key in keys:
        cube_entries = {}
        if key in SIG:
            vmin, vmax = 0.0, S
        else:
            vmin, vmax = V.field_range(cubes, key)
        for L in levels:
            vals = cubes[L][key]
            msk = V.level_mask(L, vals.shape[0])
            if key in SIG:
                q = quantize_sigma(vals, (cubes[L]["m"] > 0) & (True if msk is None else msk), S)
                st = V.vel_stats(vals, q, cubes[L]["m"])
            else:
                q = VP.quantize(vals, msk if key not in ("Pth", "K") else (cubes[L]["m"] > 0), vmin, vmax)
                st = V.cube_stats(vals, q)
            cube_entries[L] = pool.submit(V.encode_cube_job, (str(viz), L, key, q, vmin, vmax, st, deps[L]))
        e = {"label": META[key][0], "units": META[key][1], "kind": META[key][2], "source": V.SOURCES[key],
             "vmin": float(vmin), "vmax": float(vmax), "cmap": META[key][3], "cubes": cube_entries}
        if key in SIG:
            e.update({"encoding": "linear", "component": "xyz"[SIG.index(key)], "frame": V.VEL_FRAME,
                      "note": "unsigned: value = vmin + (q - 1) (vmax - vmin) / 254; q = 0 empty"})
        else:
            wcubes = {L: {**cubes[L], "nH": cubes[L]["rho"]} for L in levels}
            proj = V.proj_window(wcubes, key)
            if proj["kind"] == "column":
                proj["units"] = "g cm^-2" if key == "rho" else "cm^-2"
            else:
                proj["weight"] = "rho"
            e["proj"] = proj
            e["vol_window"] = V.vol_window(cubes, key, vmax)
        fields[key] = e
    for e in fields.values():                          # futures -> CUBE entries (encode in the process pool)
        e["cubes"] = {L: f.result() for L, f in e["cubes"].items()}
    pool.shutdown()
    rep["timings"]["encode_s"] = round(time.time() - t, 1)
    man_path = Path(a.base_manifest) if a.base_manifest else None
    if man_path:
        man = json.loads(man_path.read_text())
        if set(man["gas"]["levels"]) != set(levels):
            raise SystemExit(f"manifest gas.levels {man['gas']['levels']} != --levels {levels}")
        if a.only_new:                                 # derived-only manifest for a separate dataset: same frame/levels, only the new fields
            man["gas"]["fields"] = fields
            man["gas"].pop("vectors", None); man.pop("stars", None)
        else:
            man["gas"]["fields"].update(fields)
        (viz).mkdir(parents=True, exist_ok=True)
        (viz / "manifest_v2.json").write_text(json.dumps(finite_json(man), indent=1, allow_nan=False) + "\n")
    else:
        (viz / "gas").mkdir(parents=True, exist_ok=True)
        (viz / "gas" / "manifest_new_fields.json").write_text(json.dumps(finite_json(fields), indent=1, allow_nan=False) + "\n")
    bad = [f"{k}/{L}" for k, e in fields.items() for L, cu in e["cubes"].items() if not V.cube_files_ok(viz, cu)]
    rep["files_ok"] = not bad
    rep["new_bytes"] = sum(cu["gz"]["bytes"] + sum(cu["webp"]["bytes"]) for e in fields.values() for cu in e["cubes"].values())
    rep["sigma_S_kms"] = S
    rep["conservation_rel"] = {L: deps[L]["conservation_rel"] for L in levels}
    rep["peak_rss_gb"] = round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1e6, 2)
    rep["timings"]["total_s"] = round(time.time() - t0, 1)
    (out / "build_report.json").write_text(json.dumps(finite_json(rep), indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: rep[k] for k in ("timings", "files_ok", "new_bytes", "peak_rss_gb", "T_rel_err_vs_h5py")}))
    if bad:
        raise SystemExit(f"file check failed: {bad[:5]}")


if __name__ == "__main__":
    main()
