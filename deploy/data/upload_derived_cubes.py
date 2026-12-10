"""Resumable uploader for issue 1496 (tng311 python). PUBLIC tanmay-starslab datasets only; DREAMS refused.
usage: upload_hf.py tasks.tsv [--max-wait-s N]   Objects whose verify_report.json has pass=true and which are not in uploaded.jsonl are
uploaded in batches: commit 1 = new cube files of the batch, commit 2 = their manifest_v2.json (so no manifest advertises a missing cube).
Afterwards each new file's LFS sha256 on the Hub is compared with sha256.json."""
import argparse, json, time, sys
from pathlib import Path
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
D = Path("/scratch/tsingh65/cgm_work/data/viz_1496")
ap = argparse.ArgumentParser(); ap.add_argument("tasks"); ap.add_argument("--max-wait-s", type=int, default=0)
ap.add_argument("--batch-files", type=int, default=900); a = ap.parse_args()
api = HfApi(); LOG = D / "uploaded.jsonl"
def done():
    return {(j["repo"], j["obj"]) for j in map(json.loads, LOG.read_text().splitlines())} if LOG.exists() else set()
def retry(fn, *args, **kw):
    for t in range(12):
        try: return fn(*args, **kw)
        except HfHubHTTPError as e:
            code = getattr(e.response, "status_code", 0)
            if code in (429, 500, 502, 503, 504):
                w = min(600, 30 * 2 ** t); print(f"HTTP {code}, sleep {w}s", flush=True); time.sleep(w)
            else: raise
    raise RuntimeError("retries exhausted")
def prefix(repo, obj): return "" if obj == "(root)" else obj + "/viz/"
rows = [l.split("\t") for l in Path(a.tasks).read_text().splitlines()]
deadline = time.time() + a.max_wait_s
while True:
    dn = done(); ready = []
    for r in rows:
        repo, obj = r[1], r[2]
        if "dreams" in repo.lower(): raise SystemExit("refusing DREAMS")
        o = D / repo / obj
        if (repo, obj) in dn or not (o / "verify_report.json").exists(): continue
        if json.loads((o / "verify_report.json").read_text()).get("pass") is True and (o / "sha256.json").exists(): ready.append((repo, obj, o))
    if not ready:
        if len(dn & {(r[1], r[2]) for r in rows}) == len(rows) or time.time() > deadline: break
        time.sleep(120); continue
    by = {}
    for repo, obj, o in ready: by.setdefault(repo, []).append((obj, o))
    for repo, objs in by.items():
        batch, nf = [], 0
        def flush():
            global batch, nf
            if not batch: return
            from huggingface_hub import CommitOperationAdd
            ops = [CommitOperationAdd(prefix(repo, ob) + p, str(o / "viz" / p)) for ob, o, sh in batch for p in sh]
            retry(api.create_commit, repo_id=f"tanmay-starslab/{repo}", repo_type="dataset", operations=ops,
                  commit_message=f"Add derived gas cubes rho, sigv*, OVIII, Pth, K for {len(batch)} objects (halosight #1496)")
            mops = [CommitOperationAdd(prefix(repo, ob) + "manifest_v2.json", str(o / "viz/manifest_v2.json")) for ob, o, sh in batch]
            retry(api.create_commit, repo_id=f"tanmay-starslab/{repo}", repo_type="dataset", operations=mops,
                  commit_message=f"Advertise derived cubes in manifests for {len(batch)} objects (halosight #1496)")
            for ob, o, sh in batch:       # remote LFS sha256 vs local
                paths = [prefix(repo, ob) + p for p in sh]; bad = 0
                for i in range(0, len(paths), 100):
                    for info in retry(api.get_paths_info, f"tanmay-starslab/{repo}", paths[i:i + 100], repo_type="dataset"):
                        loc = sh[info.path[len(prefix(repo, ob)):]]
                        if not info.lfs or info.lfs.sha256 != loc: bad += 1
                with LOG.open("a") as f: f.write(json.dumps({"repo": repo, "obj": ob, "files": len(paths), "remote_sha_mismatch": bad, "t": time.strftime("%FT%T")}) + "\n")
                print("uploaded", repo, ob, len(paths), "mismatch", bad, flush=True)
            batch, nf = [], 0
        for ob, o in objs:
            sh = json.loads((o / "sha256.json").read_text())
            if nf + len(sh) > a.batch_files: flush()
            batch.append((ob, o, sh)); nf += len(sh)
        flush()
