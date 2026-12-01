"""Source-validation (checkpoint-selection) score vs. unseen-target mAP/R1.

Validation scores = `validation_metric` in each run's best.json in the HF bucket
reid-research-hub/reid-loss-study-live (mean over validation protocols of (R1+mAP)/2).
Target numbers = paper Tables 3-5 (seed means).
"""
import json, statistics as st
from scipy.stats import spearmanr, kendalltau

VAL = {  # condition: [seed0, seed1, seed2]
    "SBS Linear softmax":            [79.51757025389506, 79.30512152450768, 79.76453412536087],
    "SBS Linear softmax + triplet":  [79.33985697153477, 78.79289110393243, 78.83069587247668],
    "SBS ArcFace":                   [82.1922840312719, 82.66437458044419, 83.10916116847594],
    "SBS ArcFace + triplet":         [84.08795150396438, 84.29665483206549, 84.31112133615274],
    "SBS Sub-center ArcFace":        [72.5318130510557, 73.27464505386726, 71.74490778733924],
    "SBS Sub-center ArcFace + triplet": [81.41105354052198, 81.69706959042455, 80.90464620555325],
    "SBS SphereFace2":               [84.15705903952201, 84.28244865847397, 84.85943881937344],
    "SBS SphereFace2 + triplet":     [85.07917531604235, 84.2732471616562, 84.31568082572235],
    "SBS Circle-softmax + triplet (default)": [85.5741173190661, 86.24724549170385, 85.47160955844534],
    "OSNet Circle-softmax + triplet (default)": [85.50535327605415, 84.9908001197204, 85.65265235039871],
    "OSNet ArcFace":                 [80.08217757987804, 80.06775205853597, 79.2152268948175],
    "ConvNeXt-S Circle-softmax + triplet (default)": [84.85367682301008, 85.06769684499105, 85.21475170224116],
    "ConvNeXt-S ArcFace":            [82.62323050836274, 83.25075969244963, 82.95892430370574],
}
TEST = {  # avg mAP, avg R1 over 4 unseen targets (paper tables)
    "SBS Linear softmax": (36.2, 52.5), "SBS Linear softmax + triplet": (33.9, 50.9),
    "SBS ArcFace": (44.8, 61.9), "SBS ArcFace + triplet": (44.3, 60.7),
    "SBS Sub-center ArcFace": (40.6, 58.5), "SBS Sub-center ArcFace + triplet": (42.1, 58.8),
    "SBS SphereFace2": (35.4, 54.7), "SBS SphereFace2 + triplet": (36.7, 55.9),
    "SBS Circle-softmax + triplet (default)": (40.6, 57.9),
    "OSNet Circle-softmax + triplet (default)": (43.6, 60.8), "OSNet ArcFace": (42.0, 61.0),
    "ConvNeXt-S Circle-softmax + triplet (default)": (37.4, 54.9), "ConvNeXt-S ArcFace": (40.0, 57.3),
}
rows = {k: (st.mean(v), st.stdev(v), *TEST[k]) for k, v in VAL.items()}

def report(keys, title):
    print(f"\n== {title}")
    print(f"{'config':48s} {'val score':>12s} {'val rank':>8s} {'tgt mAP':>8s} {'mAP rank':>8s}")
    vr = {k: i + 1 for i, k in enumerate(sorted(keys, key=lambda k: -rows[k][0]))}
    tr = {k: i + 1 for i, k in enumerate(sorted(keys, key=lambda k: -rows[k][2]))}
    for k in sorted(keys, key=lambda k: -rows[k][0]):
        m, s, mp, r1 = rows[k]
        print(f"{k:48s} {m:6.2f}±{s:4.2f} {vr[k]:8d} {mp:8.1f} {tr[k]:8d}")
    v = [rows[k][0] for k in keys]
    for j, name in [(2, "mAP"), (3, "R1")]:
        t = [rows[k][j] for k in keys]
        rho, p = spearmanr(v, t); tau, pt = kendalltau(v, t)
        print(f"  Spearman rho (val vs target {name}) = {rho:+.3f} (p={p:.3f}); Kendall tau = {tau:+.3f} (p={pt:.3f})")

sweep = [k for k in VAL if k.startswith("SBS") and "default" not in k]
report(sweep, "Eight-configuration SBS sweep")
report([k for k in VAL if k.startswith("SBS")], "SBS sweep + FastReID default")
report(list(VAL), "All 13 configurations (pooled across backbones)")
print("\n== Backbone pairs (default vs ArcFace): which does each criterion prefer?")
for b in ["SBS", "OSNet", "ConvNeXt-S"]:
    d = f"{b} Circle-softmax + triplet (default)"; a = f"{b} ArcFace"
    print(f"  {b:10s} val: {'default' if rows[d][0] > rows[a][0] else 'ArcFace'} ({rows[d][0]:.2f} vs {rows[a][0]:.2f});"
          f" target mAP: {'default' if rows[d][2] > rows[a][2] else 'ArcFace'} ({rows[d][2]} vs {rows[a][2]})")
json.dump({k: {"val_seeds": VAL[k], "val_mean": rows[k][0], "val_std": rows[k][1],
               "target_mAP": rows[k][2], "target_R1": rows[k][3]} for k in VAL},
          open("validation_vs_test.json", "w"), indent=1)
