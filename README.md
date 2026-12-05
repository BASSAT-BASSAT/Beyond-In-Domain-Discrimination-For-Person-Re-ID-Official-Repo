<p align="center">
  <a href="https://bassat-bassat.github.io/Beyond-In-Domain-Discrimination-For-Person-Re-ID-Official-Repo/">
    <img src="docs/assets/banner.png" alt="Beyond In-Domain Discrimination: ArcFace reaches 44.8% mAP on four unseen benchmarks, +4.2 over the FastReID default" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://bassat-bassat.github.io/Beyond-In-Domain-Discrimination-For-Person-Re-ID-Official-Repo/"><img src="https://img.shields.io/badge/Project_page-0b1d45?style=for-the-badge" alt="Project page"></a>
  <a href="https://huggingface.co/reid-research-hub"><img src="https://img.shields.io/badge/Checkpoints-c9a227?style=for-the-badge&logo=huggingface&logoColor=0b1d45&labelColor=c9a227" alt="Checkpoints on Hugging Face"></a>
  <img src="https://img.shields.io/badge/ICIPS-accepted-0b1d45?style=for-the-badge&labelColor=17357a" alt="Accepted at ICIPS">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0b1d45?style=for-the-badge&labelColor=4a5875" alt="MIT license"></a>
</p>

Does the training loss change how well a person re-identification model holds up on a camera network it has never seen? We trained one recipe on **nine public sources** (782,064 images, 10,036 identities) and tested on four benchmarks that were never used for training or checkpoint selection: Market-1501, MSMT17, DukeMTMC-reID and Occluded-Duke.

> [!NOTE]
> The paper is accepted at ICIPS. The DOI and citation will be added here when the proceedings are published.

## Findings

**1. ArcFace is the best system we trained, but the best loss depends on the backbone.** On the FastReID Strong Baseline (ResNet-50-IBN), ArcFace without triplet loss reaches **44.8% mAP and 61.9% Rank-1**, +4.2 mAP over the FastReID default (Circle-softmax + triplet). The gain is free at inference, because the classifier is discarded and only the embedding is deployed. The same settings raise ConvNeXt-S by 2.6 mAP and lower OSNet by 1.6.

<p align="center"><img src="docs/assets/backbones.png" alt="Default loss versus ArcFace on three backbones" width="88%"></p>

**2. Tuning the margin does not close the gap on OSNet.** Margins of 0.25 and 0.5 were retrained on every backbone. OSNet's best, m = 0.5, reaches 43.0 and still trails the default at 43.6. The other two backbones keep the paper's m = 0.35.

<p align="center"><img src="docs/assets/margins.png" alt="ArcFace average mAP at three margins on each backbone" width="88%"></p>

**3. Source validation does not predict the unseen benchmarks.** Checkpoints are chosen on held-out identities from the training sources. By that score SphereFace2 is the best head, yet it ranks fifth and seventh on the four benchmarks, while ArcFace, fourth on validation, comes first.

<p align="center"><img src="docs/assets/validation.png" alt="Validation rank against benchmark rank for eight configurations" width="88%"></p>

**4. The differences are not noise.** A paired bootstrap over test queries gives a 95% interval for every comparison (thick bar: queries; thin line: queries and seeds). Every ArcFace-against-default difference stays clear of zero. Triplet loss helps Sub-center ArcFace and SphereFace2 and hurts ArcFace and linear softmax, so it is not a default add-on.

<p align="center"><img src="docs/assets/significance.png" alt="Bootstrap confidence intervals for ArcFace and triplet-loss effects" width="88%"></p>

**5. The gain is largest at the top match.** On MSMT17 ArcFace leads by 11.8 points at Rank-1 and 6.9 at Rank-20. On Market-1501 the curves meet after Rank-5, and on Occluded-Duke the default is slightly ahead from Rank-2.

<p align="center"><img src="docs/assets/cmc.png" alt="CMC curves for ArcFace and the default loss on four benchmarks" width="88%"></p>

**6. OSNet is the best accuracy per parameter.** With the default loss it reaches 43.6% mAP from 1.9M deployed weights, twelve times smaller than the Strong Baseline and within 1.2 mAP of its best result.

<p align="center"><img src="docs/assets/cost.png" alt="Average mAP against deployed parameters" width="88%"></p>

## Results

Mean ± standard deviation over three seeds; the average is unweighted across the four benchmarks.

<table>
<tr><td valign="top" width="54%">

**Loss, on the Strong Baseline**

| Objective | Triplet | mAP | Rank-1 |
|:--|:-:|--:|--:|
| **ArcFace** | | **44.8** ± 0.3 | **61.9** ± 0.1 |
| ArcFace | ✓ | 44.3 ± 0.2 | 60.7 ± 0.1 |
| Sub-center ArcFace | ✓ | 42.1 ± 0.5 | 58.8 ± 0.7 |
| Sub-center ArcFace | | 40.6 ± 0.5 | 58.5 ± 0.4 |
| Circle-softmax *(default)* | ✓ | 40.6 ± 0.8 | 57.9 ± 0.6 |
| SphereFace2 | ✓ | 36.7 ± 0.7 | 55.9 ± 0.7 |
| Linear softmax | | 36.2 ± 0.2 | 52.5 ± 0.2 |
| SphereFace2 | | 35.4 ± 2.2 | 54.7 ± 1.4 |
| Linear softmax | ✓ | 33.9 ± 0.2 | 50.9 ± 0.4 |

</td><td valign="top">

**Backbone**

| Backbone | Loss | mAP | Params |
|:--|:--|--:|--:|
| **Strong Baseline** | **ArcFace** | **44.8** | 23.5M |
| OSNet | default | 43.6 | 1.9M |
| OSNet | ArcFace | 42.0 | 1.9M |
| Strong Baseline | default | 40.6 | 23.5M |
| ConvNeXt-S | ArcFace | 40.0 | 49.5M |
| ConvNeXt-S | default | 37.4 | 49.5M |

Sub-center ArcFace uses K = 3. "Default" is Circle-softmax + triplet.

</td></tr>
</table>

**Cost to run.** Input 384×128, PyTorch eager mode, no TensorRT, on an RTX 5070 Laptop GPU (8 GB) with an Intel Core Ultra 9 275HX. Throughput is FP16 at batch 64; latency is one image in FP32; median of three cooled-down repeats.

| Model | GMACs | GPU latency | GPU throughput | CPU latency | Embedding |
|:--|--:|--:|--:|--:|--:|
| Strong Baseline | 6.09 | 8.9 ms | 1002 img/s | 28.6 ms | 2048 |
| OSNet | 1.47 | 12.7 ms | 1462 img/s | 24.8 ms | 512 |
| ConvNeXt-S | 10.25 | 11.0 ms | 657 img/s | 35.1 ms | 768 |

**No leakage.** We compared all 962,188 source images with all 152,859 benchmark images using file hashes, perceptual hashes and nearest neighbours in the learned embedding, and found no duplicates and no shared identity.

## Checkpoints

Every run (all objectives, backbones, margins and seeds) is in the public Hugging Face bucket `reid-research-hub/reid-loss-study-live` under [reid-research-hub](https://huggingface.co/reid-research-hub), for research use only. The two worth deploying are **Strong Baseline + ArcFace** and **OSNet + Circle-softmax + triplet**.

## Reproduce

<details>
<summary><b>Local setup</b></summary>

```bash
pip install -e ".[train,dev]"
python scripts/setup_fastreid.py
pytest -q
```

`setup_fastreid.py` clones FastReID at the pinned commit into `fast-reid/`, which is gitignored. Tests that need it are skipped until that clone exists. Copy [`.env.example`](.env.example) and set:

| Variable | Default | Role |
|:--|:--|:--|
| `REIDFM_RAW_ROOT` | `./raw` | raw datasets before conversion |
| `REIDFM_DATA_ROOT` | `./pool` | converted training pool |
| `REIDFM_OUTPUT_ROOT` | `./outputs` | local training runs |
| `REIDFM_WEIGHTS_ROOT` | `./weights` | downloaded checkpoints |
| `REIDFM_FASTREID_ROOT` | `./fast-reid` | FastReID checkout |

</details>

<details>
<summary><b>Train</b></summary>

Every model uses the same schedule: ImageNet initialization, Adam at 3.5×10⁻⁴, 50 virtual epochs of 2,000 steps (100,000 updates), batch 128 with 8 images per identity, and domain-balanced sampling. The backbone is frozen for the first 1,000 steps. Checkpoints are chosen on held-out identities from the training sources, never on the four public benchmarks.

Training runs are Kaggle notebooks, one per model and seed, under [`notebooks/reid_loss_study_50epoch_production/`](notebooks/reid_loss_study_50epoch_production/README.md). Each needs the Kaggle dataset `a7medlabib/reid-fine-tunning-datasets-v3` and writes checkpoints to the bucket set by `HF_BUCKET_ID` and `BUCKET_VISIBILITY` in its top cell. Attach `GITHUB_TOKEN` and `HF_TOKEN` as Kaggle secrets.

| Backbone | Notebooks |
|:--|:--|
| Strong Baseline | [circle-softmax + triplet](notebooks/reid_loss_study_50epoch_production/sbs-circle-softmax-triplet/) · [linear softmax](notebooks/reid_loss_study_50epoch_production/sbs-linear-softmax/) · [+ triplet](notebooks/reid_loss_study_50epoch_production/sbs-linear-softmax-triplet/) · [ArcFace](notebooks/reid_loss_study_50epoch_production/sbs-arcface/) · [+ triplet](notebooks/reid_loss_study_50epoch_production/sbs-arcface-triplet/) · [Sub-center ArcFace](notebooks/reid_loss_study_50epoch_production/sbs-subcenter-arcface/) · [+ triplet](notebooks/reid_loss_study_50epoch_production/sbs-subcenter-arcface-triplet/) · [SphereFace2](notebooks/reid_loss_study_50epoch_production/sbs-sphereface2/) · [+ triplet](notebooks/reid_loss_study_50epoch_production/sbs-sphereface2-triplet/) |
| OSNet | [circle-softmax + triplet](notebooks/reid_loss_study_50epoch_production/osnet-circle-softmax-triplet/) · [ArcFace](notebooks/reid_loss_study_50epoch_production/osnet-arcface/) |
| ConvNeXt-S | [circle-softmax + triplet](notebooks/reid_loss_study_50epoch_production/convnext-s-circle-softmax-triplet/) · [ArcFace](notebooks/reid_loss_study_50epoch_production/convnext-s-arcface/) |

Each folder has `Seed0`, `Seed1` and `Seed2`. Do not start two sessions for the same notebook. The OSNet and ConvNeXt-S ArcFace notebooks are generated, not hand-copied:

```bash
python scripts/generate_backbone_arcface_notebooks.py
```

</details>

<details>
<summary><b>Evaluate</b></summary>

On a single Kaggle GPU, open [`ReID_Paper_HeldOut_Evaluation.ipynb`](notebooks/reid_loss_study_50epoch_production/ReID_Paper_HeldOut_Evaluation.ipynb) and attach `a7medlabib/reid-unseen-evaluation-targets-v1`. It downloads `model_best.pth` for each listed condition and writes mAP, Rank-1 and CMC on the four benchmarks. After editing the condition list, rebuild it:

```bash
python scripts/build_heldout_eval_notebook.py
```

Regenerate the paper figures (`figures/`) from the saved per-seed CMC and latency JSON, and re-time the laptop on AC power with a cool-down between models:

```bash
python scripts/make_paper_figures.py
powershell -ExecutionPolicy Bypass -File scripts/run_deployment_benchmark.ps1
```

The benchmark calls `scripts/benchmark_backbones.py` and writes `reports/paper_figs/deployment_cost.json`.

</details>

## Data

The nine training sources are CUHK03-NP, LaST, Occluded-PoseTrack-ReID, DeepChange, LPW, ORBench RGB, PRID2011, RPIfield and IUST PersonReID. Market-1501, MSMT17, DukeMTMC-reID and Occluded-Duke are held out. Licenses are listed in [`THIRD_PARTY_PROVENANCE.md`](THIRD_PARTY_PROVENANCE.md); DukeMTMC-reID has been withdrawn, so using it depends on that license. No dataset images are redistributed here.

## Repository

```text
reidfm/      data loader, domain-balanced sampler, losses, backbones
configs/     training configs and the loss / backbone manifests
notebooks/   Kaggle training and held-out evaluation
scripts/     setup, training, evaluation, figures, latency
figures/     paper figures (CMC, triplet effect, accuracy vs. cost, significance)
docs/        project page (GitHub Pages)
tests/       pytest
```

<p align="center"><sub>Faculty of Computers and Data Science, Alexandria University · Code under the MIT license · Checkpoints for research use only</sub></p>
