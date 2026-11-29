"""Generate ReID_Review_Significance.ipynb (camera-ready reviewer request: significance / CIs).

Re-evaluates every paper checkpoint on the four unseen targets, keeps the per-query AP and
Rank-1 hit, checks that the per-query numbers reproduce the repo metric, and runs paired
identity-cluster bootstrap tests for the comparisons the paper makes.

    python scripts/build_significance_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/review_response/ReID_Review_Significance.ipynb"


def code(src: str) -> dict:
    lines = src.strip("\n").split("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def md(src: str) -> dict:
    lines = src.strip("\n").split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


cells = [
md(r"""
# Reviewer response: paired significance tests and confidence intervals

Reviewer 1 asked for *"a paired significance test or confidence intervals for the main comparisons."*

This notebook:

1. downloads each paper checkpoint (`model_best.pth`, SHA-256 checked) from the HF bucket;
2. extracts features on Market-1501, MSMT17, DukeMTMC-reID and Occluded-Duke with the **same** repo code as the paper evaluation;
3. stores **per-query** AP and Rank-1 hit for every run, and checks that their mean reproduces the repo metric;
4. runs **paired bootstrap tests** for the comparisons the paper makes:
   * **primary:** seed-averaged per-query AP, identity-cluster bootstrap over queries (queries of one identity are resampled together, because they are not independent);
   * **robustness:** hierarchical bootstrap that also resamples the three seeds;
   * Holm correction across comparisons; Welch *t*-test on seed-level averages for reference;
5. writes CSV/JSON and LaTeX rows to `/kaggle/working/review_significance/`.

**Attach:** dataset `a7medlabib/reid-unseen-evaluation-targets-v1` · secrets `GITHUB_TOKEN`, `HF_TOKEN` · **GPU T4 ×1 (or P100)** · Internet **on**.

**Runtime:** ~5–7 min per checkpoint → 39 checkpoints ≈ 4–5 h. The loop is resumable (`SKIP_EXISTING`).
To split across two sessions/accounts, give each a subset of `CONDITIONS`, then attach both outputs as datasets and list them in `EXTRA_RESULT_DIRS` for the analysis cells.
"""),
code(r'''
# ---- edit these ----
CONDITIONS = (
    "R0", "B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7",
    "OSNet_R0", "OSNet_B2", "ConvNeXtS_R0", "ConvNeXtS_B2",
)
SEEDS = (0, 1, 2)
DATASETS = ("market1501", "msmt17", "dukemtmc", "occludedduke")
SKIP_EXISTING = True
EVAL_ONLY = False            # True = skip extraction, only run the analysis on existing results
EXTRA_RESULT_DIRS = "auto"   # "auto" = every per_query folder under /kaggle/input (attach earlier outputs); or a list of paths
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 4
N_BOOT = 10_000
BOOT_SEED = 20261125
RESEARCH_BRANCH = "main"
REPO_URL = "https://github.com/BASSAT-BASSAT/Person-Re-ID-Foundational-model.git"
HF_BUCKET_ID = "reid-research-hub/reid-loss-study-live"
# bucket folder holding the paper checkpoint of each condition (same choice as the held-out notebook;
# B4 seed 2 is the recovered run in v3_50epoch_28c68a1, not the diverged one under backup/)
PREFIX = {
    **{c: "v3_50epoch_28c68a1" for c in ("R0", "B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7")},
    "OSNet_R0": "v3_50epoch_b69c47a", "ConvNeXtS_R0": "v3_50epoch_b69c47a",
    "OSNet_B2": "v3_50epoch_3caf586", "ConvNeXtS_B2": "v3_50epoch_3caf586",
}
# --------------------

import argparse, gc, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
from kaggle_secrets import UserSecretsClient

ROOT = Path("/kaggle/working/Person-Re-ID-Foundational-model-sig")
OUT = Path("/kaggle/working/review_significance")
PQ_DIR = OUT / "per_query"
CKPT_DIR = Path("/kaggle/tmp/sig_ckpt")
for p in (OUT, PQ_DIR, CKPT_DIR):
    p.mkdir(parents=True, exist_ok=True)

TARGET_CANDIDATES = [
    Path("/kaggle/input/reid-unseen-evaluation-targets-v1"),
    Path("/kaggle/input/datasets/a7medlabib/reid-unseen-evaluation-targets-v1"),
    Path("/kaggle/input/a7medlabib/reid-unseen-evaluation-targets-v1"),
]
TARGET_ROOT = next((p for p in TARGET_CANDIDATES if (p / "reid_targets_index.json").is_file()), None)
assert TARGET_ROOT is not None, "Attach dataset a7medlabib/reid-unseen-evaluation-targets-v1"
assert torch.cuda.is_available(), "Enable a GPU"
torch.backends.cuda.matmul.allow_tf32 = False   # exact fp32 ranking, like the numpy reference
torch.backends.cudnn.allow_tf32 = False

if EXTRA_RESULT_DIRS == "auto":   # results of earlier sessions, attached as notebook-output inputs
    # os.walk with followlinks: Kaggle mounts inputs through symlinks, which Path.rglob does not enter
    EXTRA_RESULT_DIRS = sorted(d for d, _, fs in os.walk("/kaggle/input", followlinks=True)
                               if any(f.endswith(".npz") and "_seed" in f for f in fs))
    for d, subdirs, _ in os.walk("/kaggle/input", followlinks=True):   # show what is attached
        if d.count(os.sep) <= 5:
            print("[INPUT]", d)
print(f"[INFO] earlier results reused from {len(EXTRA_RESULT_DIRS)} attached folder(s):", *EXTRA_RESULT_DIRS, sep="\n  ")

secrets = UserSecretsClient()
GITHUB_TOKEN = secrets.get_secret("GITHUB_TOKEN")
HF_TOKEN = secrets.get_secret("HF_TOKEN")
assert GITHUB_TOKEN and HF_TOKEN, "Enable GITHUB_TOKEN and HF_TOKEN in Kaggle Secrets"
print(f"[PASS] GPU {torch.cuda.get_device_name(0)} | targets {TARGET_ROOT}")
'''),
code(r'''
t0 = time.perf_counter()
if not ROOT.is_dir():
    subprocess.check_call(["git", "clone", "--quiet", REPO_URL.replace("https://", f"https://{GITHUB_TOKEN}@"), str(ROOT)])
subprocess.check_call(["git", "fetch", "--quiet", "origin", RESEARCH_BRANCH], cwd=ROOT)
subprocess.check_call(["git", "checkout", "--quiet", "-B", RESEARCH_BRANCH, f"origin/{RESEARCH_BRANCH}"], cwd=ROOT)
REV = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
subprocess.check_call([sys.executable, str(ROOT / "scripts/setup_fastreid.py"), "--cython"], cwd=ROOT)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".[train]", "huggingface_hub>=1.7.1,<2"], cwd=ROOT)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from reidfm.fastreid_compat import ensure_fastreid
ensure_fastreid()
from huggingface_hub import download_bucket_files
from reidfm.data.unseen_targets import iter_target_records, load_target_specs, reidraw_files_by_root_id
from reidfm.evaluation.extractors import build_fastreid_model
from reidfm.evaluation.v3_evaluator import _extract_role, group_v3_validation_records
from reidfm.evaluation.v3_metrics import evaluate_v3_rank_from_features, protocol_rule

_spec = importlib.util.spec_from_file_location("evu", ROOT / "scripts/evaluate_unseen_reidraw.py")
evu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evu)

SPECS = load_target_specs(TARGET_ROOT)
REIDRAW = reidraw_files_by_root_id(SPECS)
TARGET_GROUPS = {}
for key in DATASETS:
    groups = group_v3_validation_records(list(iter_target_records(SPECS[key], TARGET_ROOT)))
    assert len(groups) == 1, f"{key}: expected one protocol, got {list(groups)}"
    (ds, proto), g = next(iter(groups.items()))
    TARGET_GROUPS[key] = (proto, g["query"], g["gallery"])
    print(f"[PASS] {key:<13} {proto:<40} query {len(g['query']):>6} gallery {len(g['gallery']):>6}")
print(f"[PASS] repo {REV[:12]} ready in {time.perf_counter() - t0:.0f}s")
'''),
md(r"""
## 1. Per-query metrics

`per_query_metrics` is a vectorised GPU version of `reidfm.evaluation.v3_metrics.evaluate_v3_rank_from_features`
(same positive/junk rules, same stable cosine ranking). Each run is checked against the repo function:
all four benchmarks for the first run, Market-1501 and Occluded-Duke for the rest. The check fails if mAP or Rank-1 differ by more than 0.05 points.
"""),
code(r'''
import torch.nn.functional as F


def _codes(qrows, grows, key, device):
    vals = np.array([str(r.get(key, "") or "") for r in qrows] + [str(r.get(key, "") or "") for r in grows])
    uniq, inv = np.unique(vals, return_inverse=True)
    empty = np.flatnonzero(uniq == "")
    e = int(empty[0]) if len(empty) else -1
    inv = torch.as_tensor(inv.astype(np.int64), device=device)
    return inv[: len(qrows)], inv[len(qrows):], e


@torch.no_grad()
def per_query_metrics(qf, gf, qrows, grows, proto, chunk=256, device="cuda"):
    rule = protocol_rule(proto)
    qp, gp, _ = _codes(qrows, grows, "identity_key", device)
    qu, gu, _ = _codes(qrows, grows, "sample_uid", device)
    qc, gc, _ = _codes(qrows, grows, "raw_camera_or_view", device)
    qx, gx, ex = _codes(qrows, grows, "camera_context_id", device)
    qt, gt, et = _codes(qrows, grows, "tracklet_id", device)
    Q = F.normalize(torch.as_tensor(qf, device=device, dtype=torch.float32), dim=1)
    G = F.normalize(torch.as_tensor(gf, device=device, dtype=torch.float32), dim=1)
    aps, hits1 = [], []
    for s in range(0, len(Q), chunk):
        e = min(s + chunk, len(Q))
        order = torch.sort(1.0 - Q[s:e] @ G.T, dim=1, stable=True).indices
        same = gp[None, :] == qp[s:e, None]
        if rule == "different_raw_camera":
            pos = same & (gc[None, :] != qc[s:e, None])
        elif rule == "different_tracklet":
            pos = same & (qt[s:e, None] != et) & (gt[None, :] != et) & (gt[None, :] != qt[s:e, None])
        elif rule == "different_sample_uid":
            pos = same & (gu[None, :] != qu[s:e, None])
        else:
            pos = same & (qx[s:e, None] != ex) & (gx[None, :] != ex) & (gx[None, :] != qx[s:e, None])
        junk = (same & ~pos) | (gu[None, :] == qu[s:e, None])
        hit = torch.gather(pos & ~junk, 1, order)
        valid = ~torch.gather(junk, 1, order)
        rank = torch.cumsum(valid.to(torch.int32), 1).clamp(min=1)
        cum = torch.cumsum(hit.to(torch.int32), 1)
        npos = hit.sum(1)
        assert bool((npos > 0).all()), f"query without eligible positive in {proto}"
        aps.append(((cum.double() / rank.double()) * hit.double()).sum(1) / npos.double())
        first = valid.to(torch.float16).argmax(1)   # first non-junk position
        hits1.append(hit.gather(1, first[:, None]).squeeze(1))
        del order, same, pos, junk, hit, valid, rank, cum
    return torch.cat(aps).cpu().numpy(), torch.cat(hits1).cpu().numpy()
'''),
code(r'''
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_bucket_json(key):
    dst = CKPT_DIR / ("_" + key.replace("/", "_"))
    download_bucket_files(HF_BUCKET_ID, files=[(key, dst)], raise_on_missing_files=True, token=HF_TOKEN)
    doc = json.loads(dst.read_text(encoding="utf-8"))
    dst.unlink()
    return doc


def build_model(cond, seed, ckpt):
    args = argparse.Namespace(condition=cond, seed=seed, config_file=None, device="cuda", num_classes=10036)
    config_file, opts, model_key = evu._resolve_eval_config(args, ckpt)
    cfg = evu.setup_eval_cfg_for_heldout(config_file, opts=opts, model_key=model_key,
                                         output_dir=str(ckpt.parent), num_classes=10036)
    model, cfg = build_fastreid_model(cfg, ckpt, "cuda")
    return model, tuple(int(x) for x in cfg.INPUT.SIZE_TEST)


def evaluate_run(cond, seed, verify_all):
    prefix = f"{PREFIX[cond]}/{cond}/seed{seed}"
    meta = read_bucket_json(f"{prefix}/best.json")
    ckpt = CKPT_DIR / f"{cond}_seed{seed}" / "model_best.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    if not (ckpt.is_file() and ckpt.stat().st_size == meta["size"]):
        download_bucket_files(HF_BUCKET_ID, files=[(f"{prefix}/model_best.pth", ckpt)], raise_on_missing_files=True, token=HF_TOKEN)
    assert sha256_file(ckpt) == meta["sha256"], f"{prefix}: sha256 mismatch"
    dl = time.perf_counter() - t
    model, size_hw = build_model(cond, seed, ckpt)
    out, summary = {}, {"condition": cond, "seed": seed, "prefix": prefix, "sha256": meta["sha256"],
                        "validation_metric": meta.get("validation_metric"), "download_s": round(dl, 1), "datasets": {}}
    kw = dict(size_hw=size_hw, batch_size=EVAL_BATCH_SIZE, num_workers=NUM_WORKERS, device="cuda", reidraw_files=REIDRAW)
    for key in DATASETS:
        proto, qrows, grows = TARGET_GROUPS[key]
        t = time.perf_counter()
        qf, _ = _extract_role(model, qrows, TARGET_ROOT, 0, **kw)
        gf, _ = _extract_role(model, grows, TARGET_ROOT, 0, **kw)
        ap, h1 = per_query_metrics(qf, gf, qrows, grows, proto)
        row = {"mAP": float(ap.mean() * 100), "Rank-1": float(h1.mean() * 100), "n_query": len(ap),
               "seconds": round(time.perf_counter() - t, 1)}
        if verify_all or key in ("market1501", "occludedduke"):
            ref = evaluate_v3_rank_from_features(qf, gf, qrows, grows, proto)
            row["ref_mAP"], row["ref_Rank-1"] = ref["mAP"], ref["Rank-1"]
            assert abs(ref["mAP"] - row["mAP"]) < 0.05 and abs(ref["Rank-1"] - row["Rank-1"]) < 0.05, (key, ref["mAP"], row["mAP"])
        summary["datasets"][key] = row
        out[f"{key}__uid"] = np.array([r["sample_uid"] for r in qrows])
        out[f"{key}__pid"] = np.array([r["identity_key"] for r in qrows])
        out[f"{key}__ap"] = ap.astype(np.float64)
        out[f"{key}__r1"] = h1.astype(bool)
        del qf, gf
    np.savez_compressed(PQ_DIR / f"{cond}_seed{seed}.npz", **out)
    (PQ_DIR / f"{cond}_seed{seed}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    push_result_to_cache(cond, seed)
    del model
    gc.collect(); torch.cuda.empty_cache()
    ckpt.unlink()
    return summary


# Every evaluated run is also stored in the HF bucket, so a new session skips it even when no
# earlier notebook output is attached. Set USE_RESULT_CACHE = False to evaluate everything again.
USE_RESULT_CACHE = True
RESULT_CACHE_PREFIX = f"review_eval_cache/{OUT.name}/per_query"


def push_result_to_cache(cond, seed):
    if not USE_RESULT_CACHE:
        return
    try:
        from huggingface_hub import batch_bucket_files
        batch_bucket_files(HF_BUCKET_ID, add=[(str(PQ_DIR / f"{cond}_seed{seed}{ext}"), f"{RESULT_CACHE_PREFIX}/{cond}_seed{seed}{ext}")
                                              for ext in (".npz", ".json")], token=HF_TOKEN)
    except Exception as exc:  # the cache is a convenience; the local result is kept either way
        print(f"[WARN] could not store {cond} seed {seed} in the bucket cache: {exc!r}")


def pull_result_cache():
    if not USE_RESULT_CACHE:
        return 0
    try:
        from huggingface_hub import list_bucket_tree
        keys = [f.path for f in list_bucket_tree(HF_BUCKET_ID, prefix=RESULT_CACHE_PREFIX, recursive=True, token=HF_TOKEN)
                if getattr(f, "path", "").endswith((".npz", ".json"))]
        want = [(k, PQ_DIR / Path(k).name) for k in keys if not (PQ_DIR / Path(k).name).is_file()]
        if want:
            download_bucket_files(HF_BUCKET_ID, files=want, raise_on_missing_files=False, token=HF_TOKEN)
        return sum(k.endswith(".npz") for k in keys)
    except Exception as exc:
        print(f"[WARN] could not read the bucket result cache: {exc!r}")
        return 0


print(f"[INFO] {pull_result_cache()} run(s) found in the bucket cache {HF_BUCKET_ID}/{RESULT_CACHE_PREFIX}")


def already_done(cond, seed):
    return any((Path(d) / f"{cond}_seed{seed}.npz").is_file() for d in [PQ_DIR, *EXTRA_RESULT_DIRS])


def run_status(cond, seed):
    """'ok' only when the run reached 100k steps and published model_best.pth (best.json)."""
    prefix = f"{PREFIX[cond]}/{cond}/seed{seed}"
    try:
        latest = read_bucket_json(f"{prefix}/latest.json")
    except Exception:
        return "no checkpoint in bucket"
    steps = int(latest.get("global_steps", -1))
    if steps < 100_000:
        return f"still training ({steps:,}/100,000 steps)"
    try:
        read_bucket_json(f"{prefix}/best.json")
    except Exception:
        return "finished but no best.json"
    return "ok"


FAILED, NOT_READY = [], []
if not EVAL_ONLY:
    todo = [(c, s) for c in CONDITIONS for s in SEEDS]
    plan = [f"{c} seed {s}" for c, s in todo if not (SKIP_EXISTING and already_done(c, s))]
    print(f"[PLAN] {len(todo) - len(plan)} run(s) already evaluated, {len(plan)} to evaluate now:", *plan, sep="\n  ")
    first = True
    for i, (c, s) in enumerate(todo, 1):
        if SKIP_EXISTING and already_done(c, s):
            print(f"[{i}/{len(todo)}] skip {c} seed {s} (results exist)")
            continue
        status = run_status(c, s)
        if status != "ok":
            print(f"[{i}/{len(todo)}] NOT READY {c} seed {s}: {status}")
            NOT_READY.append((c, s, status))
            continue
        t = time.perf_counter()
        try:
            summ = evaluate_run(c, s, verify_all=first)
        except Exception as exc:  # one bad run must not stop the others
            import traceback
            traceback.print_exc()
            FAILED.append((c, s, repr(exc)))
            gc.collect(); torch.cuda.empty_cache()
            continue
        first = False
        m = summ["datasets"]
        print(f"[{i}/{len(todo)}] {c:<17} seed {s}  " + "  ".join(f"{k[:6]} {v['mAP']:5.2f}/{v['Rank-1']:5.2f}" for k, v in m.items())
              + f"  ({(time.perf_counter() - t) / 60:.1f} min)")
    print(f"\nnot ready: {len(NOT_READY)} | failed: {len(FAILED)}")
    for row in NOT_READY + FAILED:
        print("   ", row)
'''),
md(r"""
## 2. Load all per-query results and check them against the paper tables
"""),
code(r'''
import glob
import pandas as pd

PAPER_MAP = {  # paper Tables 3-5, seed-mean mAP (Market, MSMT17, Duke, Occ-Duke)
    "B0": (58.7, 16.2, 48.8, 21.0), "B1": (53.6, 15.1, 46.8, 20.0), "B2": (69.8, 23.5, 56.9, 28.9),
    "B3": (70.4, 22.0, 56.3, 28.7), "B4": (64.1, 20.6, 52.1, 25.4), "B5": (67.6, 20.7, 54.1, 26.2),
    "B6": (60.3, 16.7, 43.6, 21.0), "B7": (62.2, 16.3, 45.2, 23.0), "R0": (67.4, 15.5, 52.5, 26.9),
    "OSNet_R0": (69.3, 21.5, 56.3, 27.3), "OSNet_B2": (64.7, 23.0, 54.4, 25.9),
    "ConvNeXtS_R0": (59.0, 13.7, 51.5, 25.2), "ConvNeXtS_B2": (61.9, 15.3, 55.1, 27.7),
}
NAMES = {
    "R0": "SBS Circle-softmax+triplet (default)", "B0": "SBS Linear softmax", "B1": "SBS Linear softmax+triplet",
    "B2": "SBS ArcFace", "B3": "SBS ArcFace+triplet", "B4": "SBS Sub-center ArcFace", "B5": "SBS Sub-center ArcFace+triplet",
    "B6": "SBS SphereFace2", "B7": "SBS SphereFace2+triplet",
    "OSNet_R0": "OSNet default", "OSNet_B2": "OSNet ArcFace", "ConvNeXtS_R0": "ConvNeXt-S default", "ConvNeXtS_B2": "ConvNeXt-S ArcFace",
    "B2_m025": "SBS ArcFace, $m=0.25$", "B2_m050": "SBS ArcFace, $m=0.5$",
    "OSNet_B2_m025": "OSNet ArcFace, $m=0.25$", "OSNet_B2_m050": "OSNet ArcFace, $m=0.5$",
    "ConvNeXtS_B2_m025": "ConvNeXt-S ArcFace, $m=0.25$", "ConvNeXtS_B2_m050": "ConvNeXt-S ArcFace, $m=0.5$",
}

files = {}
for d in [str(PQ_DIR)] + list(EXTRA_RESULT_DIRS):
    for f in glob.glob(os.path.join(d, "*_seed*.npz")):
        stem = Path(f).stem
        cond, seed = stem.rsplit("_seed", 1)
        files.setdefault((cond, int(seed)), f)

AP, R1, PID, UID = {}, {}, {}, {}
for (cond, seed), f in sorted(files.items()):
    z = np.load(f, allow_pickle=False)
    for key in DATASETS:
        uid = z[f"{key}__uid"]
        if key not in UID:
            UID[key], PID[key] = uid, z[f"{key}__pid"]
        if not np.array_equal(uid, UID[key]):          # align by sample_uid if order differs
            idx = pd.Series(np.arange(len(uid)), index=uid)[UID[key]].to_numpy()
            AP.setdefault(cond, {}).setdefault(key, {})[seed] = z[f"{key}__ap"][idx]
            R1.setdefault(cond, {}).setdefault(key, {})[seed] = z[f"{key}__r1"][idx]
        else:
            AP.setdefault(cond, {}).setdefault(key, {})[seed] = z[f"{key}__ap"]
            R1.setdefault(cond, {}).setdefault(key, {})[seed] = z[f"{key}__r1"]

rows = []
for cond in AP:
    seeds = sorted(AP[cond][DATASETS[0]])
    r = {"condition": cond, "name": NAMES.get(cond, cond), "seeds": len(seeds)}
    for j, key in enumerate(DATASETS):
        m = [AP[cond][key][s].mean() * 100 for s in seeds]
        r[f"{key} mAP"] = np.mean(m)
        r[f"{key} R1"] = np.mean([R1[cond][key][s].mean() * 100 for s in seeds])
        if cond in PAPER_MAP:
            r[f"{key} Δpaper"] = r[f"{key} mAP"] - PAPER_MAP[cond][j]
    r["avg mAP"] = np.mean([r[f"{k} mAP"] for k in DATASETS])
    r["avg R1"] = np.mean([r[f"{k} R1"] for k in DATASETS])
    r["non-Duke mAP"] = np.mean([r["market1501 mAP"], r["msmt17 mAP"]])
    r["non-Duke R1"] = np.mean([r["market1501 R1"], r["msmt17 R1"]])
    r["Duke-family mAP"] = np.mean([r["dukemtmc mAP"], r["occludedduke mAP"]])
    r["Duke-family R1"] = np.mean([r["dukemtmc R1"], r["occludedduke R1"]])
    vals = []
    for s in seeds:  # source-validation score stored next to each run's per-query file
        jf = Path(files[(cond, s)]).with_suffix(".json")
        if jf.is_file():
            v = json.loads(jf.read_text(encoding="utf-8")).get("validation_metric")
            if v is not None:
                vals.append(float(v))
    r["val mean"] = np.mean(vals) if vals else np.nan
    r["val std"] = np.std(vals, ddof=1) if len(vals) > 1 else np.nan
    rows.append(r)
TABLE = pd.DataFrame(rows).set_index("condition")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(TABLE[[c for c in TABLE.columns if "Δpaper" in c]].round(2).to_string())
worst = TABLE[[c for c in TABLE.columns if "Δpaper" in c]].abs().max().max()
print(f"\nLargest |reproduced - paper| mAP = {worst:.2f} points (paper rounds to 0.1)")
print(TABLE[["name", "seeds", "val mean", "val std", "avg mAP", "avg R1", "non-Duke mAP", "non-Duke R1", "Duke-family mAP", "Duke-family R1"]].round(1).to_string())
TABLE.round(3).to_csv(OUT / "reproduced_table.csv")

# rows in the format of the paper's validation-vs-target table
def _f(x): return "--" if np.isnan(x) else f"{x:.1f}"
tex_rows = []
for cond, r in TABLE.iterrows():
    if np.isnan(r["val mean"]):
        val = "--"
    elif np.isnan(r["val std"]):
        val = f"{r['val mean']:.1f}"
    else:
        val = f"\\mstd{{{r['val mean']:.1f}}}{{{r['val std']:.1f}}}"
    tex_rows.append(f"{r['name']} & {val} & -- & {_f(r['avg mAP'])} & -- & "
                    f"{_f(r['non-Duke mAP'])} / {_f(r['non-Duke R1'])} & {_f(r['Duke-family mAP'])} / {_f(r['Duke-family R1'])} \\\\"
                    + ("" if r["seeds"] == 3 else f"  % only {int(r['seeds'])} seed(s)"))
(OUT / "valtarget_table_rows.tex").write_text("\n".join(tex_rows) + "\n", encoding="utf-8")
print("\n".join(tex_rows))
'''),
md(r"""
## 3. Paired bootstrap tests

For comparison *A vs B* and benchmark *k*, let d_q = AP_A(q) − AP_B(q) with AP averaged over the three seeds.
Queries are grouped by identity and identities are resampled with replacement, so Δ = Σ d / Σ n is a ratio of sums over the drawn identities.
The four-benchmark average uses an independent draw per benchmark in each replicate, and the reported value is the mean of the four Δs.
Two-sided *p* = 2·min(P(Δ*≤0), P(Δ*≥0)). A value reported as < 1/B means no bootstrap replicate crossed zero.

The **hierarchical** variant also resamples the seeds of each model in every replicate. With only three seeds this can only partly capture seed variance, so read it as a robustness check.
"""),
code(r'''
COMPARISONS = [
    # label, A, B   (positive Δ = A better)
    ("SBS: ArcFace vs default", "B2", "R0"),
    ("OSNet: ArcFace vs default", "OSNet_B2", "OSNet_R0"),
    ("ConvNeXt-S: ArcFace vs default", "ConvNeXtS_B2", "ConvNeXtS_R0"),
    ("SBS: ArcFace vs ArcFace+triplet", "B2", "B3"),
    ("SBS: ArcFace+triplet vs default", "B3", "R0"),
    ("SBS: Linear vs Linear+triplet", "B0", "B1"),
    ("SBS: Sub-center+triplet vs Sub-center", "B5", "B4"),
    ("SBS: SphereFace2+triplet vs SphereFace2", "B7", "B6"),
    ("SBS: ArcFace vs Sub-center ArcFace", "B2", "B4"),
    ("SBS ArcFace vs OSNet default", "B2", "OSNet_R0"),
]
rng = np.random.default_rng(BOOT_SEED)
CHUNK = 1000

# identity clusters per benchmark (shared by all models: same query set)
CL = {}
for key in DATASETS:
    codes, inv = np.unique(PID[key], return_inverse=True)
    CL[key] = (inv, len(codes), np.bincount(inv, minlength=len(codes)).astype(np.float64))
# one set of identity draws per benchmark, reused for every comparison (common random numbers)
DRAWS = {key: rng.integers(0, CL[key][1], size=(N_BOOT, CL[key][1]), dtype=np.int32) for key in DATASETS}
SEED_DRAWS = rng.integers(0, 3, size=(N_BOOT, 2, 3))  # hierarchical: seeds for A and B


def id_sums(vec, key):
    inv, n_id, _ = CL[key]
    return np.bincount(inv, weights=vec, minlength=n_id)


def boot_point(sA, sB, key):
    """sA, sB: per-identity sums of the seed-averaged metric -> (point, replicates)."""
    cnt = CL[key][2]; d = sA - sB
    point = d.sum() / cnt.sum()
    reps = np.empty(N_BOOT)
    for i in range(0, N_BOOT, CHUNK):
        D = DRAWS[key][i:i + CHUNK]
        reps[i:i + CHUNK] = d[D].sum(1) / cnt[D].sum(1)
    return point, reps


def boot_hier(SA, SB, key):
    """SA, SB: (n_seeds, n_id) per-seed identity sums."""
    cnt = CL[key][2]
    reps = np.empty(N_BOOT)
    for i in range(0, N_BOOT, CHUNK):
        sl = slice(i, i + CHUNK)
        wa = np.stack([np.bincount(r, minlength=SA.shape[0]) for r in SEED_DRAWS[sl, 0]]) / 3.0  # (c, n_seeds)
        wb = np.stack([np.bincount(r, minlength=SB.shape[0]) for r in SEED_DRAWS[sl, 1]]) / 3.0
        d = wa @ SA - wb @ SB                       # (c, n_id)
        D = DRAWS[key][sl]
        reps[sl] = np.take_along_axis(d, D, 1).sum(1) / cnt[D].sum(1)
    return reps


def pval(reps):
    p = 2 * min((reps <= 0).mean(), (reps >= 0).mean())
    return max(p, 1.0 / N_BOOT), p == 0


def stats_for(A, B, metric):
    src = AP if metric == "mAP" else R1
    out, allp, allh = {}, [], []
    for key in DATASETS:
        sA = [src[A][key][s].astype(np.float64) for s in sorted(src[A][key])]
        sB = [src[B][key][s].astype(np.float64) for s in sorted(src[B][key])]
        SA = np.stack([id_sums(v, key) for v in sA]); SB = np.stack([id_sums(v, key) for v in sB])
        point, reps = boot_point(SA.mean(0), SB.mean(0), key)
        hreps = boot_hier(SA, SB, key) if SA.shape[0] == 3 and SB.shape[0] == 3 else reps
        out[key] = (100 * point, 100 * reps, 100 * hreps)
        allp.append(100 * point); allh.append(100 * hreps)
    avg_point = np.mean([out[k][0] for k in DATASETS])
    avg_reps = np.mean([out[k][1] for k in DATASETS], axis=0)
    avg_h = np.mean([out[k][2] for k in DATASETS], axis=0)
    out["avg"] = (avg_point, avg_reps, avg_h)
    return out


from scipy.stats import ttest_ind

results = []
for label, A, B in COMPARISONS:
    if A not in AP or B not in AP:
        print(f"[SKIP] {label}: missing {A if A not in AP else B}")
        continue
    for metric in ("mAP", "R1"):
        st = stats_for(A, B, metric)
        src = AP if metric == "mAP" else R1
        seed_avg = lambda c: [np.mean([src[c][k][s].mean() * 100 for k in DATASETS]) for s in sorted(src[c][DATASETS[0]])]
        tt = ttest_ind(seed_avg(A), seed_avg(B), equal_var=False)
        for key in (*DATASETS, "avg"):
            point, reps, hreps = st[key]
            p, floor = pval(reps); ph, _ = pval(hreps)
            results.append({
                "comparison": label, "A": A, "B": B, "metric": metric, "benchmark": key,
                "delta": point, "ci_lo": np.percentile(reps, 2.5), "ci_hi": np.percentile(reps, 97.5), "p": p, "p_floor": floor,
                "hier_ci_lo": np.percentile(hreps, 2.5), "hier_ci_hi": np.percentile(hreps, 97.5), "hier_p": ph,
                "welch_p_seed_avg": tt.pvalue if key == "avg" else np.nan,
            })
RES = pd.DataFrame(results, columns=["comparison", "A", "B", "metric", "benchmark", "delta", "ci_lo", "ci_hi", "p",
                                     "p_floor", "hier_ci_lo", "hier_ci_hi", "hier_p", "welch_p_seed_avg"])
if RES.empty:
    print("[NOTE] no comparison has results for both sides yet; evaluate the missing conditions or attach their per_query dir")

# Holm correction over comparisons, separately for each (metric, benchmark) family
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
RES["p_holm"] = RES.groupby(["metric", "benchmark"])["p"].transform(lambda s: holm(s.values))
RES.to_csv(OUT / "bootstrap_results.csv", index=False)

def fmt(r):
    p = f"<{1/N_BOOT:.0e}" if r.p_floor else f"{r.p:.3f}"
    return f"{r.delta:+6.2f} [{r.ci_lo:+6.2f},{r.ci_hi:+6.2f}] p={p:>6} holm={r.p_holm:.3f} | hier [{r.hier_ci_lo:+6.2f},{r.hier_ci_hi:+6.2f}] p={r.hier_p:.3f}"
for metric in ("mAP", "R1"):
    print(f"\n=========== Δ{metric} (points), 95% identity-cluster bootstrap CI ===========")
    for label in RES.comparison.unique():
        sub = RES[(RES.comparison == label) & (RES.metric == metric)].set_index("benchmark")
        print(f"\n{label}")
        for key in (*DATASETS, "avg"):
            print(f"   {key:<13} {fmt(sub.loc[key])}")
        print(f"   Welch t-test on 3 seed-level averages: p={sub.loc['avg'].welch_p_seed_avg:.3f}")
'''),
md(r"""
## 4. LaTeX rows for the paper / response letter
"""),
code(r'''
def tex_cell(r):
    star = "$^{\\ast}$" if r.p_holm < 0.05 else ""
    return f"{r.delta:+.1f} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}]{star}"

lines = []
for label in RES.comparison.unique():
    sub = RES[(RES.comparison == label) & (RES.metric == "mAP")].set_index("benchmark")
    cells = " & ".join(tex_cell(sub.loc[k]) for k in (*DATASETS, "avg"))
    lines.append(f"{label} & {cells} \\\\")
tex = "\n".join(lines)
(OUT / "bootstrap_table_rows.tex").write_text(tex + "\n", encoding="utf-8")
print(f"% Delta mAP [95% CI]; * = Holm-adjusted p < 0.05 (identity-cluster paired bootstrap, B={N_BOOT})")
print(tex)
(OUT / "run_info.json").write_text(json.dumps({"repo_rev": REV, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                                                "runs": sorted(f"{c}_seed{s}" for c, s in files)}, indent=1))
print("\nOutputs:", sorted(p.name for p in OUT.iterdir()))
'''),
]

def write(path, cell_list):
    nb = {"cells": cell_list, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", path, "cells", len(cell_list))


write(OUT, cells)

# ---------------------------------------------------------------------------------------------
# Margin-study variant: same pipeline, margin conditions, margin branch, margin comparisons.
# ---------------------------------------------------------------------------------------------
MARGIN_OUT = ROOT / "notebooks/review_response/ReID_Review_Margin_Eval.ipynb"
MARGIN_SWAPS = [
    ("# Reviewer response: paired significance tests and confidence intervals",
     "# Reviewer response: ArcFace margin study, held-out evaluation\n\n"
     "Evaluates the 18 margin-study runs (ArcFace m = 0.25 / 0.5 on SBS, OSNet, ConvNeXt-S; seeds 0–2) with the same "
     "per-query pipeline as the significance notebook. It prints the rows for the paper's validation-vs-target table and "
     "bootstraps each margin against the default and against m = 0.35. Runs that are still training are skipped with a message; "
     "rerun the notebook later and finished runs are added (`SKIP_EXISTING`).\n\n"
     "**Baselines** (`B2`, `R0`, `OSNet_*`, `ConvNeXtS_*`): to avoid re-evaluating them, attach the significance notebook's "
     "output as a dataset and put its `review_significance/per_query` folder in `EXTRA_RESULT_DIRS`; otherwise they are "
     "evaluated here too (~2 h extra).\n\n---\n"),
    ('CONDITIONS = (\n    "R0", "B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7",\n    "OSNet_R0", "OSNet_B2", "ConvNeXtS_R0", "ConvNeXtS_B2",\n)',
     'CONDITIONS = (\n    "B2_m025", "B2_m050", "OSNet_B2_m025", "OSNet_B2_m050", "ConvNeXtS_B2_m025", "ConvNeXtS_B2_m050",\n'
     '    # baselines for the comparisons (skipped automatically if found in EXTRA_RESULT_DIRS)\n'
     '    "B2", "R0", "OSNet_B2", "OSNet_R0", "ConvNeXtS_B2", "ConvNeXtS_R0",\n)'),
    ('RESEARCH_BRANCH = "main"',
     'RESEARCH_BRANCH = "camera-ready-margin-study"   # the margin conditions exist only on this branch'),
    ('    "OSNet_B2": "v3_50epoch_3caf586", "ConvNeXtS_B2": "v3_50epoch_3caf586",\n}',
     '    "OSNet_B2": "v3_50epoch_3caf586", "ConvNeXtS_B2": "v3_50epoch_3caf586",\n'
     '    **{c: "v3_50epoch_be16d2c" for c in ("B2_m025", "B2_m050", "OSNet_B2_m025", "OSNet_B2_m050",\n'
     '                                          "ConvNeXtS_B2_m025", "ConvNeXtS_B2_m050")},\n}'),
    ('ROOT = Path("/kaggle/working/Person-Re-ID-Foundational-model-sig")',
     'ROOT = Path("/kaggle/working/Person-Re-ID-Foundational-model-margin-eval-v2")'),
    ('OUT = Path("/kaggle/working/review_significance")', 'OUT = Path("/kaggle/working/review_margin_eval")'),
    ('CKPT_DIR = Path("/kaggle/tmp/sig_ckpt")', 'CKPT_DIR = Path("/kaggle/tmp/margin_ckpt")'),
    ('COMPARISONS = [\n'
     '    # label, A, B   (positive Δ = A better)\n'
     '    ("SBS: ArcFace vs default", "B2", "R0"),\n'
     '    ("OSNet: ArcFace vs default", "OSNet_B2", "OSNet_R0"),\n'
     '    ("ConvNeXt-S: ArcFace vs default", "ConvNeXtS_B2", "ConvNeXtS_R0"),\n'
     '    ("SBS: ArcFace vs ArcFace+triplet", "B2", "B3"),\n'
     '    ("SBS: ArcFace+triplet vs default", "B3", "R0"),\n'
     '    ("SBS: Linear vs Linear+triplet", "B0", "B1"),\n'
     '    ("SBS: Sub-center+triplet vs Sub-center", "B5", "B4"),\n'
     '    ("SBS: SphereFace2+triplet vs SphereFace2", "B7", "B6"),\n'
     '    ("SBS: ArcFace vs Sub-center ArcFace", "B2", "B4"),\n'
     '    ("SBS ArcFace vs OSNet default", "B2", "OSNet_R0"),\n'
     ']',
     'COMPARISONS = [\n'
     '    # label, A, B   (positive Δ = A better)\n'
     + "".join(f'    ("{bb}: ArcFace m={m} vs default", "{p}_m0{t}", "{d}"),\n'
               f'    ("{bb}: ArcFace m={m} vs m=0.35", "{p}_m0{t}", "{p}"),\n'
               for bb, p, d in (("SBS", "B2", "R0"), ("OSNet", "OSNet_B2", "OSNet_R0"), ("ConvNeXt-S", "ConvNeXtS_B2", "ConvNeXtS_R0"))
               for m, t in (("0.25", "25"), ("0.5", "50")))
     + ']'),
]
margin_cells = json.loads(json.dumps(cells))
blob = json.dumps(margin_cells, ensure_ascii=False)
for old, new in MARGIN_SWAPS:
    n = sum("".join(c["source"]).count(old) for c in margin_cells)
    assert n == 1, f"margin swap matched {n}x: {old[:60]!r}"
    for c in margin_cells:
        text = "".join(c["source"])
        if old in text:
            lines = text.replace(old, new).split("\n")
            c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
write(MARGIN_OUT, margin_cells)
