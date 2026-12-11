"""Merged ICM manifests for the HOSTED packs: hosted manifest + derived fields with base_url -> icm-atlas-derived-0.
usage: merge_icm_manifests.py   (reads tasks_icm.tsv, hfman/, icm-atlas-derived-0/<obj>/viz/manifest_v2.json (verified only);
writes icm-atlas-derived-0/_merged_manifests/<hosted-repo>/<obj>/viz/manifest_v2.json to upload over the hosted ones)."""
import json, os
D = "/scratch/tsingh65/cgm_work/data/viz_1496"
NEW = ("rho", "OVIII", "Pth", "K", "sigvx", "sigvy", "sigvz")
n = 0
for l in open(f"{D}/tasks_icm.tsv").read().splitlines():
    suite, repo, obj, _, _, _, base, _ = l.split("\t")
    o = f"{D}/{repo}/{obj}"
    try:
        assert json.load(open(f"{o}/verify_report.json"))["pass"] is True
    except Exception:
        continue
    hosted = json.load(open(base)); der = json.load(open(f"{o}/viz/manifest_v2.json"))
    url = f"https://huggingface.co/datasets/tanmay-starslab/{repo}/resolve/main/{obj}/viz/"
    for k in NEW:
        hosted["gas"]["fields"][k] = {**der["gas"]["fields"][k], "base_url": url}
    hrepo = os.path.basename(base).split("__")[0]
    out = f"{D}/{repo}/_merged_manifests/{hrepo}/{obj}/viz/manifest_v2.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(hosted, open(out, "w"), indent=1, allow_nan=False); n += 1
print("merged", n)
