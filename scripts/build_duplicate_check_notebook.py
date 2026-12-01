"""Generate ReID_Review_Duplicate_Check.ipynb (camera-ready reviewer request: overlap audit).

Image- and identity-level overlap audit between
  (a) the nine training sources (+ their validation splits) and the four unseen targets, and
  (b) the nine sources themselves (cross-source duplicates).

Three signals per image, computed in one pass: SHA-1 of the stored bytes (exact copies),
64-bit DCT perceptual hash (near-identical images, re-encodes, resizes), and a ReID embedding
(same person / same scene under different crops). Thresholds for the embedding are calibrated on
the targets' own query/gallery impostor distribution. Candidate pairs are rendered as contact
sheets with a CSV for manual verdicts.

    python scripts/build_duplicate_check_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/review_response/ReID_Review_Duplicate_Check.ipynb"


def code(src: str) -> dict:
    lines = src.strip("\n").split("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def md(src: str) -> dict:
    lines = src.strip("\n").split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


cells = [
md(r"""
# Reviewer response: duplicate and identity-overlap audit

Both reviewers asked what overlap checks were done between the nine training sources and the four test benchmarks, and Reviewer 2 also asked about overlap across the nine sources.

**What it checks**

| Pair set | Size | Why |
|---|---|---|
| target images (Market-1501, MSMT17, DukeMTMC-reID, Occluded-Duke; query + gallery) ↔ source pool (782,064 train + 180,124 validation) | ~0.14 M × 0.96 M | leakage into the reported unseen-domain numbers |
| source pool ↔ source pool, **different datasets only** | 0.96 M × 0.96 M | one person/image appearing in two sources under two class IDs (label noise; validation leakage) |

**Signals** (one pass over ~1.1 M images)

1. **SHA-1 of stored bytes**: exact file copies.
2. **64-bit DCT perceptual hash (pHash)**: the same frame after re-encoding, resizing or mild cropping. A Hamming distance ≤ `PHASH_NEAR` counts as a near-duplicate. Flat or blank images (≤2 or ≥62 bits set) are excluded, because they collide trivially.
3. **ReID embedding** from the paper's SBS ArcFace model (seed 0). This catches the *same person* in a different frame or crop. The threshold is **calibrated on each target benchmark itself**: τ = the 99th percentile of each query's most similar *impostor* (different identity) in that benchmark's own gallery. A target↔source pair above τ is more similar than 99% of the hardest within-benchmark impostors, so it is a candidate for being the same person.

**Identity level:** a (target identity, source identity) pair is flagged when ≥ `MIN_IMAGES_PER_ID_PAIR` *distinct* target images of that identity match images of the same source identity above τ.

**Output** (`/kaggle/working/review_dupcheck/`): `summary.json`, CSVs of all candidate pairs, contact sheets (`sheets/*.png`) and `pairs_to_review.csv` with an empty `verdict` column for manual inspection, plus a similarity-distribution figure.

**Attach:** `a7medlabib/reid-fine-tunning-datasets-v3` (training PACKs) and `a7medlabib/reid-unseen-evaluation-targets-v1` · secrets `GITHUB_TOKEN`, `HF_TOKEN` · **GPU T4 ×1 or P100 (16 GB)** · Internet **on**.
**Runtime:** roughly 1.5–3 h, mostly image decoding.
"""),
code(r'''
# ---- edit these ----
EMBED_CONDITION, EMBED_SEED = "B2", 0          # SBS ArcFace, seed 0 (paper's best model)
EMBED_PREFIX = "v3_50epoch_28c68a1"
DATASETS = ("market1501", "msmt17", "dukemtmc", "occludedduke")
INCLUDE_VALIDATION_POOL = True
RUN_CROSS_SOURCE = True
BATCH_SIZE = 256
NUM_WORKERS = 4
TOPK = 5
PHASH_NEAR = 4                 # Hamming distance (of 64 bits) counted as near-duplicate
COS_REPORT = (0.80, 0.85, 0.90, 0.95)
IMPOSTOR_PCTL = 99.0           # calibration percentile for the embedding threshold
MIN_IMAGES_PER_ID_PAIR = 3     # identity-level flag
N_SHEET_PAIRS = 150            # pairs rendered per contact-sheet family
RESEARCH_BRANCH = "main"
REPO_URL = "https://github.com/BASSAT-BASSAT/Person-Re-ID-Foundational-model.git"
HF_BUCKET_ID = "reid-research-hub/reid-loss-study-live"
# --------------------

import argparse, csv, gc, hashlib, importlib.util, json, os, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from kaggle_secrets import UserSecretsClient

ROOT = Path("/kaggle/working/Person-Re-ID-Foundational-model-dup")
OUT = Path("/kaggle/working/review_dupcheck")
TMP = Path("/kaggle/tmp/dupcheck")
for p in (OUT, OUT / "sheets", TMP):
    p.mkdir(parents=True, exist_ok=True)

def first_dir(cands, probe):
    return next((p for p in map(Path, cands) if probe(p)), None)

PACK = first_dir(["/kaggle/input/datasets/a7medlabib/reid-fine-tunning-datasets-v3",
                  "/kaggle/input/reid-fine-tunning-datasets-v3",
                  "/kaggle/input/a7medlabib/reid-fine-tunning-datasets-v3"],
                 lambda p: p.is_dir() and len(list(p.glob("*.pack"))) >= 9)
TARGET_ROOT = first_dir(["/kaggle/input/reid-unseen-evaluation-targets-v1",
                         "/kaggle/input/datasets/a7medlabib/reid-unseen-evaluation-targets-v1",
                         "/kaggle/input/a7medlabib/reid-unseen-evaluation-targets-v1"],
                        lambda p: (p / "reid_targets_index.json").is_file())
assert PACK is not None, "Attach a7medlabib/reid-fine-tunning-datasets-v3"
assert TARGET_ROOT is not None, "Attach a7medlabib/reid-unseen-evaluation-targets-v1"
assert torch.cuda.is_available(), "Enable a GPU"
secrets = UserSecretsClient()
GITHUB_TOKEN = secrets.get_secret("GITHUB_TOKEN")
HF_TOKEN = secrets.get_secret("HF_TOKEN")
assert GITHUB_TOKEN and HF_TOKEN, "Enable GITHUB_TOKEN and HF_TOKEN in Kaggle Secrets"
print(f"[PASS] GPU {torch.cuda.get_device_name(0)} | packs {PACK} ({len(list(PACK.glob('*.pack')))}) | targets {TARGET_ROOT}")
'''),
code(r'''
t0 = time.perf_counter()
if not ROOT.is_dir():
    subprocess.check_call(["git", "clone", "--quiet", REPO_URL.replace("https://", f"https://{GITHUB_TOKEN}@"), str(ROOT)])
subprocess.check_call(["git", "fetch", "--quiet", "origin", RESEARCH_BRANCH], cwd=ROOT)
subprocess.check_call(["git", "checkout", "--quiet", "-B", RESEARCH_BRANCH, f"origin/{RESEARCH_BRANCH}"], cwd=ROOT)
REV = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
subprocess.check_call([sys.executable, str(ROOT / "scripts/setup_fastreid.py"), "--cython"], cwd=ROOT)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".[train]", "huggingface_hub>=1.7.1,<2", "gdown"], cwd=ROOT)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from reidfm.fastreid_compat import ensure_fastreid
ensure_fastreid()
from huggingface_hub import download_bucket_files
from reidfm.data.unseen_targets import iter_target_records, load_target_specs, reidraw_files_by_root_id
from reidfm.evaluation.extractors import build_fastreid_model
from reidfm.evaluation.v3_packed_dataset import V3PackedEvalDataset
_spec = importlib.util.spec_from_file_location("evu", ROOT / "scripts/evaluate_unseen_reidraw.py")
evu = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(evu)
print(f"[PASS] repo {REV[:12]} ({time.perf_counter() - t0:.0f}s)")
'''),
md(r"""
## 1. Manifests and image lists

These are the same SHA-256-verified training/validation manifests the training notebooks use.
"""),
code(r'''
import gdown

MANIFEST_DIR = ROOT / "unified/final_dataset/Global"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
MANIFESTS = {
    "train_manifest.csv": ("15X1NxpVnkJGK_vMbqMxFD2GY0wh8WOCq", "40a5d4d66363c3300b801f8cf79b96cd84b4b44c9b22bf8d7f5e455bc89aa7a6"),
    "validation_manifest.csv": ("1-CTDEythFA9AgevNIGCv9Aniv3E-4Mr1", "55c3de1fe53960daef0a30e13961f926794beafc0f89bd4376261daa21630033"),
}
for name, (file_id, expected_sha) in MANIFESTS.items():
    path = MANIFEST_DIR / name
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir="/kaggle/working") as tmp:
            staged = Path(tmp) / name
            assert gdown.download(id=file_id, output=str(staged), quiet=True) and staged.is_file(), name
            os.replace(staged, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha, name
    print(f"[PASS] {name} verified")

KEEP = ("sample_uid", "dataset", "dataset_root_id", "relative_path", "identity_key")

def read_rows(path, split):
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            row = {k: r[k] for k in KEEP}
            row.update(split=split, validation_protocol_id="dupcheck", retrieval_role="gallery")
            yield row

pool = list(read_rows(MANIFEST_DIR / "train_manifest.csv", "train"))
assert len(pool) == 782064, len(pool)
if INCLUDE_VALIDATION_POOL:
    seen = {(r["dataset"], r["sample_uid"]) for r in pool}
    for r in read_rows(MANIFEST_DIR / "validation_manifest.csv", "val"):
        if (r["dataset"], r["sample_uid"]) not in seen:
            seen.add((r["dataset"], r["sample_uid"])); pool.append(r)
    del seen
# contiguous by dataset (needed for the cross-source mask), path order for PACK locality
pool.sort(key=lambda r: (r["dataset"], r["relative_path"]))
POOL_DS = np.array([r["dataset"] for r in pool])
DS_NAMES = sorted(set(POOL_DS))
DS_SPAN = {d: (int(np.searchsorted(POOL_DS, d, "left")), int(np.searchsorted(POOL_DS, d, "right"))) for d in DS_NAMES}
print("pool:", len(pool), {d: e - s for d, (s, e) in DS_SPAN.items()})

SPECS = load_target_specs(TARGET_ROOT)
REIDRAW = reidraw_files_by_root_id(SPECS)
targets = []
for key in DATASETS:
    for r in iter_target_records(SPECS[key], TARGET_ROOT):
        row = {k: str(r.get(k, "")) for k in KEEP}
        row.update(split=r["retrieval_role"], bench=key, validation_protocol_id="dupcheck", retrieval_role="gallery",
                   raw_camera_or_view=str(r.get("raw_camera_or_view", "")))
        targets.append(row)
TGT_BENCH = np.array([r["bench"] for r in targets])
print("targets:", len(targets), dict(Counter(TGT_BENCH)))
'''),
md(r"""
## 2. One pass: embedding + pHash + SHA-1

The embedding model is the paper's SBS ArcFace checkpoint (seed 0), SHA-256-verified, with the same preprocessing as the paper evaluation.
Features are L2-normalised and kept in fp16.
"""),
code(r'''
import cv2
from torch.utils.data import DataLoader


def phash_bits(bgr):
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    return np.packbits((d > np.median(d)).reshape(-1))      # 8 bytes


class HashingDataset(V3PackedEvalDataset):
    """Paper preprocessing + raw-byte SHA-1 + pHash; returns uint8 images to keep worker IPC small."""
    def __getitem__(self, index):
        row = self.records[index]
        raw = self._get_reader(row["dataset_root_id"]).read_bytes(row["relative_path"])
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {row['sample_uid']}")
        h, w = self.size_hw
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_CUBIC)
        return {"images": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
                "index": index, "phash": torch.from_numpy(phash_bits(bgr)),
                "sha1": hashlib.sha1(raw).hexdigest(), "hw": torch.tensor(bgr.shape[:2])}


meta = {}
key = f"{EMBED_PREFIX}/{EMBED_CONDITION}/seed{EMBED_SEED}"
download_bucket_files(HF_BUCKET_ID, files=[(f"{key}/best.json", TMP / "best.json")], raise_on_missing_files=True, token=HF_TOKEN)
meta = json.loads((TMP / "best.json").read_text())
CKPT = TMP / "model_best.pth"
if not (CKPT.is_file() and CKPT.stat().st_size == meta["size"]):
    download_bucket_files(HF_BUCKET_ID, files=[(f"{key}/model_best.pth", CKPT)], raise_on_missing_files=True, token=HF_TOKEN)
h = hashlib.sha256()
with open(CKPT, "rb") as f:
    while b := f.read(1 << 20): h.update(b)
assert h.hexdigest() == meta["sha256"], "checkpoint sha256 mismatch"
args = argparse.Namespace(condition=EMBED_CONDITION, seed=EMBED_SEED, config_file=None, device="cuda", num_classes=10036)
cfg_file, opts, model_key = evu._resolve_eval_config(args, CKPT)
cfg = evu.setup_eval_cfg_for_heldout(cfg_file, opts=opts, model_key=model_key, output_dir=str(TMP), num_classes=10036)
MODEL, cfg = build_fastreid_model(cfg, CKPT, "cuda")
SIZE_HW = tuple(int(x) for x in cfg.INPUT.SIZE_TEST)
print(f"[PASS] embedding model {key} | input {SIZE_HW}")


@torch.no_grad()
def embed(records, pack_root, reidraw_files, tag):
    paths = {k: TMP / f"{tag}_{k}.npy" for k in ("feat", "phash", "hw")}
    sha_path = TMP / f"{tag}_sha1.txt"
    if all(p.is_file() for p in paths.values()) and sha_path.is_file():
        print(f"[SKIP] {tag}: cached")
        return ({k: np.load(p) for k, p in paths.items()}, sha_path.read_text().split("\n"))
    ds = HashingDataset(records, pack_root, size_hw=SIZE_HW, reidraw_files=reidraw_files)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True,
                    persistent_workers=False, prefetch_factor=4)
    n = len(records)
    feat = None; ph = np.zeros((n, 8), np.uint8); hw = np.zeros((n, 2), np.int32); sha = [""] * n
    t, done = time.perf_counter(), 0
    MODEL.eval()
    for batch in dl:
        idx = batch["index"].numpy()
        x = batch["images"].cuda(non_blocking=True).float()
        with torch.autocast("cuda", dtype=torch.float16):
            f = MODEL({"images": x})
        f = torch.nn.functional.normalize(f.float(), dim=1).half().cpu().numpy()
        if feat is None:
            feat = np.zeros((n, f.shape[1]), np.float16)
        feat[idx] = f; ph[idx] = batch["phash"].numpy(); hw[idx] = batch["hw"].numpy()
        for i, s in zip(idx, batch["sha1"]):
            sha[i] = s
        done += len(idx)
        if done % (BATCH_SIZE * 200) < BATCH_SIZE:
            el = time.perf_counter() - t
            print(f"  {tag}: {done:>8}/{n} ({done / el:.0f} img/s, ETA {(n - done) / max(done / el, 1) / 60:.0f} min)", flush=True)
    ds.close()
    assert all(sha), f"{tag}: incomplete extraction"
    for k, arr in (("feat", feat), ("phash", ph), ("hw", hw)):
        np.save(paths[k], arr)
    sha_path.write_text("\n".join(sha))
    print(f"[PASS] {tag}: {n} images in {(time.perf_counter() - t) / 60:.1f} min")
    return {"feat": feat, "phash": ph, "hw": hw}, sha


T, T_SHA = embed(targets, TARGET_ROOT, REIDRAW, "targets")
P, P_SHA = embed(pool, PACK, None, "pool")
'''),
md(r"""
## 3. Calibrate the embedding threshold on each target benchmark

For every query: s⁺ = its most similar same-identity gallery image (excluding itself), and s⁻ = its most similar different-identity gallery image.
τ_k = the `IMPOSTOR_PCTL`-th percentile of s⁻ in benchmark k.
"""),
code(r'''
def bits_pm1(ph):  # (n,8) uint8 -> (n,64) {-1,+1} fp16 on GPU
    return torch.from_numpy(np.unpackbits(ph, axis=1).astype(np.float16) * 2 - 1).cuda()

def popcount(ph):
    return np.unpackbits(ph, axis=1).sum(1)

TF = torch.from_numpy(T["feat"]).cuda()
T_PID = np.array([r["identity_key"] for r in targets]); T_ROLE = np.array([r["split"] for r in targets])
CAL = {}
with torch.no_grad():
    for key in DATASETS:
        q = np.flatnonzero((TGT_BENCH == key) & (T_ROLE == "query")); g = np.flatnonzero((TGT_BENCH == key) & (T_ROLE == "gallery"))
        codes = {p: i for i, p in enumerate(np.unique(T_PID[np.r_[q, g]]))}
        qp = torch.tensor([codes[p] for p in T_PID[q]]).cuda(); gp = torch.tensor([codes[p] for p in T_PID[g]]).cuda()
        G = TF[g]; spos, sneg = [], []
        for s in range(0, len(q), 1024):
            S = (TF[q[s:s + 1024]] @ G.T).float()
            same = qp[s:s + 1024, None] == gp[None, :]
            spos.append(S.masked_fill(~same, -9).max(1).values.cpu()); sneg.append(S.masked_fill(same, -9).max(1).values.cpu())
        spos = torch.cat(spos).numpy(); sneg = torch.cat(sneg).numpy()
        spos = spos[spos > -2]
        CAL[key] = {"tau": float(np.percentile(sneg, IMPOSTOR_PCTL)), "pos_median": float(np.median(spos)),
                    "neg_median": float(np.median(sneg)), "s_pos": spos, "s_neg": sneg}
        print(f"{key:<13} τ(p{IMPOSTOR_PCTL:g} impostor)={CAL[key]['tau']:.3f}  median top-1 positive={CAL[key]['pos_median']:.3f}  median top-1 impostor={CAL[key]['neg_median']:.3f}")
'''),
md(r"""
## 4. Target ↔ source search
"""),
code(r'''
PF = torch.from_numpy(P["feat"]).cuda()           # ~3.9 GB fp16 for 0.96 M x 2048
PH = bits_pm1(P["phash"]); TH = bits_pm1(T["phash"])
P_FLAT = (popcount(P["phash"]) <= 2) | (popcount(P["phash"]) >= 62)
T_FLAT = (popcount(T["phash"]) <= 2) | (popcount(T["phash"]) >= 62)
PH[torch.from_numpy(P_FLAT).cuda()] = 0          # flat hashes never match (dot = 0 -> Hamming 32)
TH[torch.from_numpy(T_FLAT).cuda()] = 0
print(f"flat pHash excluded: pool {P_FLAT.sum()}, targets {T_FLAT.sum()}")

@torch.no_grad()
def search(Qf, Qh, chunk=1024, spans=None, k=TOPK):
    """Top-k cosine and top-k pHash (min Hamming) neighbours in the pool.
    spans: optional list of (start, end) query blocks; each block's own [start, end) pool range is masked
    (used for cross-source search, where query block == one dataset's contiguous pool block)."""
    n = len(Qf); cs = np.zeros((n, k), np.float32); ci = np.zeros((n, k), np.int64)
    hd = np.zeros((n, k), np.int16); hi = np.zeros((n, k), np.int64)
    blocks = spans or [(0, n)]
    jobs = [(s, min(s + chunk, b_end), (b_start, b_end) if spans else None)
            for b_start, b_end in blocks for s in range(b_start, b_end, chunk)]
    for s, e, mask in jobs:
        S = Qf[s:e] @ PF.T
        D = Qh[s:e] @ PH.T                           # = 64 - 2*Hamming for non-flat
        if mask:
            S[:, mask[0]:mask[1]] = -10; D[:, mask[0]:mask[1]] = -100
        v, i = S.topk(k, dim=1); cs[s:e], ci[s:e] = v.float().cpu().numpy(), i.cpu().numpy()
        v, i = D.topk(k, dim=1); hd[s:e], hi[s:e] = ((64 - v.float()) / 2).round().cpu().numpy(), i.cpu().numpy()
        del S, D
    return cs, ci, hd, hi

t = time.perf_counter()
TT = search(TF, TH)
print(f"[PASS] target→pool search {(time.perf_counter() - t) / 60:.1f} min")

sha_index = defaultdict(list)
for i, s in enumerate(P_SHA):
    sha_index[s].append(i)
T_SHA_HITS = [(ti, pi) for ti, s in enumerate(T_SHA) for pi in sha_index.get(s, [])]
print(f"exact byte-identical target↔pool pairs: {len(T_SHA_HITS)}")
'''),
code(r'''
import pandas as pd

def pair_rows(cs, ci, hd, hi, tau, prefix):
    """tau: per-query embedding threshold array. Keeps pairs >= min(tau, lowest reported cosine) or pHash-near."""
    qi, j = np.nonzero(cs >= np.minimum(tau, min(COS_REPORT))[:, None])
    emb = pd.DataFrame({"q": qi, "p": ci[qi, j], "by_emb": True})
    qi, j = np.nonzero(hd <= PHASH_NEAR)
    ph = pd.DataFrame({"q": qi, "p": hi[qi, j], "by_phash": True})
    df = emb.merge(ph, on=["q", "p"], how="outer").drop_duplicates(["q", "p"])
    if df.empty:
        return pd.DataFrame(columns=["q", "p", "found_by", "cos", "hamming"])
    df["found_by"] = np.where(df.by_emb.eq(True) & df.by_phash.eq(True), "embedding+phash",
                              np.where(df.by_emb.eq(True), "embedding", "phash"))
    df = df.drop(columns=["by_emb", "by_phash"]).reset_index(drop=True)
    df["q"] = df.q.astype(np.int64); df["p"] = df.p.astype(np.int64)
    qf = TF if prefix == "target" else PF
    qi_t = torch.from_numpy(df.q.values).cuda(); pi_t = torch.from_numpy(df.p.values).cuda()
    df["cos"] = (qf[qi_t].float() * PF[pi_t].float()).sum(1).cpu().numpy()
    qh = TH if prefix == "target" else PH
    df["hamming"] = ((64 - (qh[qi_t].float() * PH[pi_t].float()).sum(1)) / 2).cpu().numpy().astype(int)
    return df

TAU_T = np.array([CAL[b]["tau"] for b in TGT_BENCH], np.float32)
TP = pair_rows(*TT, TAU_T, "target")
TP["sha1_equal"] = [T_SHA[a] == P_SHA[b] for a, b in zip(TP.q, TP.p)] if len(TP) else []
for col, src, idx in (("t", targets, "q"), ("s", pool, "p")):
    for f in ("dataset", "identity_key", "sample_uid", "relative_path", "split"):
        TP[f"{col}_{f}"] = [src[i][f] for i in TP[idx]] if len(TP) else []
TP["t_bench"] = [targets[i]["bench"] for i in TP.q] if len(TP) else []
TP["tau"] = TP.t_bench.map(lambda b: CAL[b]["tau"]) if len(TP) else []
TP["above_tau"] = TP.cos >= TP.tau
TP["near_dup"] = (TP.hamming <= PHASH_NEAR) & ~TP.q.map(lambda i: bool(T_FLAT[i])) if len(TP) else []
TP.to_csv(OUT / "target_pool_candidate_pairs.csv", index=False)

summary = {"repo_rev": REV, "embedding_model": f"{EMBED_PREFIX}/{EMBED_CONDITION}/seed{EMBED_SEED}", "n_pool": len(pool), "n_targets": len(targets),
           "pool_by_dataset": {d: e - s for d, (s, e) in DS_SPAN.items()}, "phash_near": PHASH_NEAR,
           "impostor_percentile": IMPOSTOR_PCTL, "flat_phash_excluded": {"pool": int(P_FLAT.sum()), "targets": int(T_FLAT.sum())},
           "target_vs_pool": {}}
for b in DATASETS:
    m = TGT_BENCH == b
    top1 = TT[0][m, 0]
    sub = TP[TP.t_bench == b] if len(TP) else TP
    s = {
        "n_images": int(m.sum()), "tau": CAL[b]["tau"], "median_top1_positive_within_benchmark": CAL[b]["pos_median"],
        "top1_pool_cos_median": float(np.median(top1)), "top1_pool_cos_p99": float(np.percentile(top1, 99)), "top1_pool_cos_max": float(top1.max()),
        "images_with_pool_nn_above_tau": int((top1 >= CAL[b]["tau"]).sum()),
        **{f"images_with_pool_nn_cos>={c}": int((top1 >= c).sum()) for c in COS_REPORT},
        "exact_sha1_duplicates": int(sum(1 for ti, _ in T_SHA_HITS if TGT_BENCH[ti] == b)),
        "phash_near_duplicate_images": int(sub[sub.near_dup].q.nunique()) if len(sub) else 0,
        "phash_identical_images": int(sub[(sub.hamming == 0) & sub.near_dup].q.nunique()) if len(sub) else 0,
        "pool_datasets_of_above_tau_matches": dict(Counter(sub[sub.above_tau].s_dataset)) if len(sub) else {},
    }
    summary["target_vs_pool"][b] = s
    print(f"\n{b}: {json.dumps(s, indent=1)}")
'''),
md(r"""
## 5. Identity-level overlap

A (target identity, source identity) pair is flagged when at least `MIN_IMAGES_PER_ID_PAIR` distinct target images of that identity match images of the same source identity above τ, or when any of its images is a pHash near-duplicate.
"""),
code(r'''
def id_pairs(df, qcol, scol):
    if df.empty:
        return pd.DataFrame()
    hit = df[df.above_tau | df.near_dup]
    g = hit.groupby([f"{qcol}_dataset", f"{qcol}_identity_key", f"{scol}_dataset", f"{scol}_identity_key"])
    out = g.agg(n_query_images=("q", "nunique"), n_source_images=("p", "nunique"), max_cos=("cos", "max"),
                min_hamming=("hamming", "min"), any_near_dup=("near_dup", "any")).reset_index()
    out["flag"] = (out.n_query_images >= MIN_IMAGES_PER_ID_PAIR) | out.any_near_dup
    return out.sort_values(["flag", "n_query_images", "max_cos"], ascending=False)

TID = id_pairs(TP, "t", "s")
TID.to_csv(OUT / "target_pool_identity_pairs.csv", index=False)
summary["target_vs_pool_identity_pairs_flagged"] = (
    {b: int(TID[(TID.t_dataset.isin([r["dataset"] for r in targets if r["bench"] == b])) & TID.flag].shape[0]) for b in DATASETS}
    if len(TID) else {b: 0 for b in DATASETS})
print("flagged (target identity, source identity) pairs:", summary["target_vs_pool_identity_pairs_flagged"])
print(TID.head(30).to_string() if len(TID) else "none")
'''),
md(r"""
## 6. Cross-source duplicates inside the training pool

Every pool image is searched against all pool images from **other** datasets. The same-dataset block is masked, so frames that legitimately repeat inside one video source do not count.
For pool↔pool pairs, τ_pool is the strictest τ over the four target benchmarks. No in-pool impostor calibration is possible across sources with disjoint label spaces.
"""),
code(r'''
if RUN_CROSS_SOURCE:
    t = time.perf_counter()
    PP = search(PF, PH, chunk=1024, spans=sorted(DS_SPAN.values()), k=3)   # blocks never straddle datasets
    print(f"[PASS] cross-source search {(time.perf_counter() - t) / 60:.1f} min")
    TAU_POOL = max(CAL[b]["tau"] for b in DATASETS)
    XP = pair_rows(*PP, np.full(len(pool), TAU_POOL, np.float32), "pool")
    if len(XP):
        XP["a"], XP["b"] = np.minimum(XP.q, XP.p), np.maximum(XP.q, XP.p)   # A->B and B->A are one pair
        XP = XP.drop_duplicates(["a", "b"]).drop(columns=["a", "b"])
        for col, idx in (("t", "q"), ("s", "p")):
            for f in ("dataset", "identity_key", "sample_uid", "relative_path", "split"):
                XP[f"{col}_{f}"] = [pool[i][f] for i in XP[idx]]
        XP = XP[XP.t_dataset != XP.s_dataset]
        XP["tau"] = TAU_POOL; XP["above_tau"] = XP.cos >= TAU_POOL
        XP["near_dup"] = (XP.hamming <= PHASH_NEAR) & ~XP.q.map(lambda i: bool(P_FLAT[i]))
        XP["sha1_equal"] = [P_SHA[a] == P_SHA[b] for a, b in zip(XP.q, XP.p)]
    XP.to_csv(OUT / "cross_source_candidate_pairs.csv", index=False)
    XID = id_pairs(XP, "t", "s"); XID.to_csv(OUT / "cross_source_identity_pairs.csv", index=False)
    sha_cross = sum(1 for s, ix in sha_index.items() if len({POOL_DS[i] for i in ix}) > 1)
    top1 = PP[0][:, 0]
    summary["cross_source"] = {
        "tau_pool": TAU_POOL, "exact_sha1_groups_spanning_datasets": int(sha_cross),
        "images_with_other_source_nn_above_tau": int((top1 >= TAU_POOL).sum()),
        **{f"images_with_other_source_nn_cos>={c}": int((top1 >= c).sum()) for c in COS_REPORT},
        "phash_near_duplicate_pairs": int(XP.near_dup.sum()) if len(XP) else 0,
        "dataset_pairs_above_tau": {f"{a} | {b}": int(n) for (a, b), n in (XP[XP.above_tau].groupby(["t_dataset", "s_dataset"]).size().items() if len(XP) else [])},
        "dataset_pairs_near_dup": {f"{a} | {b}": int(n) for (a, b), n in (XP[XP.near_dup].groupby(["t_dataset", "s_dataset"]).size().items() if len(XP) else [])},
        "identity_pairs_flagged": int(XID.flag.sum()) if len(XID) else 0,
    }
    print(json.dumps(summary["cross_source"], indent=1))
    print(XID.head(30).to_string() if len(XID) else "no cross-source identity pairs")
'''),
md(r"""
## 7. Contact sheets for manual verification

Each sheet shows the query/target image on the left and its source match on the right. Captions give the cosine similarity and pHash Hamming distance.
`pairs_to_review.csv` lists every rendered pair with an empty `verdict` column (`same_image` / `same_person` / `different`). The paper reports the confirmed counts.
"""),
code(r'''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

READ = {}
def load_rgb(rec, is_target):
    root_id = rec["dataset_root_id"]
    if root_id not in READ:
        READ[root_id] = HashingDataset([rec], TARGET_ROOT if is_target else PACK, size_hw=SIZE_HW,
                                       reidraw_files=REIDRAW if is_target else None)
    raw = READ[root_id]._get_reader(root_id).read_bytes(rec["relative_path"])
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def sheets(df, qsrc, q_is_target, family, per_sheet=30, cols=6):
    if df is None or df.empty:
        return []
    out = []
    for si in range(0, len(df), per_sheet):
        part = df.iloc[si:si + per_sheet]; rows = int(np.ceil(len(part) / (cols // 2)))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 3.3))
        axes = np.atleast_2d(axes)
        for ax in axes.ravel(): ax.axis("off")
        for j, (_, r) in enumerate(part.iterrows()):
            a, b = axes[j // (cols // 2), 2 * (j % (cols // 2))], axes[j // (cols // 2), 2 * (j % (cols // 2)) + 1]
            a.imshow(load_rgb(qsrc[r.q], q_is_target)); b.imshow(load_rgb(pool[r.p], False))
            slot = f"{family}-{si // per_sheet:02d}-{j:02d}"
            a.set_title(f"{slot}\n{r.t_dataset[:12]}\n{r.t_identity_key[-14:]}", fontsize=6)
            b.set_title(f"cos {r.cos:.3f} H{int(r.hamming)}\n{r.s_dataset[:12]}\n{r.s_identity_key[-14:]}", fontsize=6)
            out.append({"slot": slot, **{c: r[c] for c in r.index if c not in ("q", "p")}, "verdict": ""})
        fig.tight_layout(); fig.subplots_adjust(hspace=0.5); fig.savefig(OUT / "sheets" / f"{family}_{si // per_sheet:02d}.png", dpi=110); plt.close(fig)
    return out

review = []
if len(TP):
    review += sheets(TP[TP.near_dup].sort_values("hamming").head(N_SHEET_PAIRS), targets, True, "T-phash")
    review += sheets(TP.sort_values("cos", ascending=False).head(N_SHEET_PAIRS), targets, True, "T-embed")
if RUN_CROSS_SOURCE and len(XP):
    review += sheets(XP[XP.near_dup].sort_values("hamming").head(N_SHEET_PAIRS), pool, False, "X-phash")
    review += sheets(XP.sort_values("cos", ascending=False).head(N_SHEET_PAIRS), pool, False, "X-embed")
pd.DataFrame(review).to_csv(OUT / "pairs_to_review.csv", index=False)
print(f"[PASS] {len(review)} pairs rendered into {len(list((OUT / 'sheets').glob('*.png')))} sheets")
'''),
md(r"""
## 8. Similarity distributions (supplementary figure)
"""),
code(r'''
fig, axes = plt.subplots(1, 4, figsize=(16, 3.2), sharey=False)
for ax, b in zip(axes, DATASETS):
    m = TGT_BENCH == b
    bins = np.linspace(0, 1, 101)
    ax.hist(CAL[b]["s_pos"], bins, density=True, alpha=.45, label="within-benchmark top-1 positive")
    ax.hist(CAL[b]["s_neg"], bins, density=True, alpha=.45, label="within-benchmark top-1 impostor")
    ax.hist(TT[0][m, 0], bins, density=True, histtype="step", lw=1.6, color="k", label="top-1 neighbour in training pool")
    ax.axvline(CAL[b]["tau"], ls="--", c="r", lw=1)
    ax.set_title(b); ax.set_xlabel("cosine similarity")
axes[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"similarity_distributions.{ext}", dpi=150)
plt.show()

(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
print(json.dumps(summary, indent=1, default=float))
'''),
md(r"""
## 9. What to send back

Send `summary.json`, `target_pool_identity_pairs.csv`, `cross_source_identity_pairs.csv` and the sheets after the `verdict` column has been filled in.
The paper sentence follows this pattern (numbers come from `summary.json` and the verdicts):

> *We audited overlap between the 962,188 source images (training + validation) and the 140k target images with three signals: byte-level SHA-1, a 64-bit perceptual hash (Hamming ≤ 4), and nearest-neighbour search in the embedding space of the SBS ArcFace model, thresholded at the 99th percentile of each benchmark's own hardest-impostor similarity. We found N₁ exact and N₂ near-duplicate target images, and N₃ (target, source) identity pairs with ≥3 matching images; after manual inspection, N₄ were confirmed. Across sources, …*
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("Wrote", OUT, "cells", len(cells))
