# CLASP (Lean v2)

**Cluster-based Label Activation for Selective Prediction (Lean v2)** is an online multi-label data stream classifier designed to use dynamic label communities as both an **effectiveness** and **efficiency** engine.

## Core Architecture

1. **Pillar 1 (`Mech A1`) — Community Activator-Logit Sharing:** Reuses each gated co-occurrence community's union activator log-odds inside member label logits at zero extra dot-product cost (strictly communities, detached stop-gradient, exact linear folding across partition changes).
2. **Pillar 2 (`Mech A2` / `Cluster_QuadFM`) — Self-Gated Cluster-Shared Factorization Machine:** Causal online continuous-feature diagonal quadratic augmentation (`d <= 256`, `f_cont > 0.05` over the first 50 examples) plus per-cluster rank-$R$ sparse Factorization Machines ($O(R \cdot \mathrm{nnz}(\mathbf{x}_t))$) with zero-initialized signed label heads and a scale-free online relative log-loss gate $\beta^{\text{fm}}_{t,c} \in [0, 1]$ (`tau_rel_fm = 0.03`, with linear-stream fast-skip for $d > 256$).
3. **Pillar 3 (`Mech C-v2 + D-v2`) — Aligned Rare Bucketing & Unified `AdaGrad-Norm`:** Zero-cost dormant unseen-label pool (`b_init = -1.0`), sublinear $O(|\mathcal{S}_t|)$ `asc_pi` inverted-index feature-aligned rare bucketing ($\tau_{\text{sim}} = 0.25$), recall-boosted activators with debiased smooth Jaccard softmax-OR transfer, live-measured hysteresis gating guard (`active L >= 24`, `ScoreRatio < 0.70 / 0.80`), and Mean-Coordinate Lazy Discounted-Sum `AdaGrad-Norm` ($O(L)$ extra memory) with Bottou $O(1)$ lazy decoupled L2.
4. **Pillar 4 — Numba-Fused Hot Path, Ratchet-Free Calibration & Cluster-Local Drift:** 2-call Numba LLVM-compiled predict/learn kernels (`clasp_kernels.py`), single shared per-coordinate `SparseRMSScalerV2`, exact $O(|Y_t|^2)$ lazy-decayed sparse co-occurrence ($\lambda_{\text{co}} = 10^{-3}$) with Empirical-Bayes smoothed Ochiai and $4\times$ pre-cut structural snap, unified one-sided `ADWINV2` structural monitors, scale-invariant EB-CDF quantile gate width $r_t$, Numba-compiled $O(L \cdot G)$ lazy-histogram threshold calibration (`v2_flat` default, `v2_hier` and `none` available), and two-tier cluster-local F1-`ADWINV2` with chronological budgeted replay.

## Installation

Core classifier dependencies: `numpy`, `numba`.
CLI runner (`run_clasp.py`) additionally uses: `pandas`, `scikit-learn`, `tqdm`.

```sh
pip install numpy numba pandas scikit-learn tqdm
```

## Predict and Learn in Python

```python
from clasp import CLASP, CLASPConfig, flat_br_config

model = CLASP(n_labels=4)  # Defaults: opt_mode="adagrad_norm", cal_mode="v2_flat"
stream = [
    ([0.8, 0.2], [1, 0, 1, 0]),
    ([0.1, 0.9], [0, 1, 0, 0]),
    ([0.7, 0.3], [1, 0, 1, 0]),
]

for features, target in stream:
    trace = model.predict_detailed(features)
    print(trace.prediction.tolist(), trace.combined_scores.tolist())
    model.learn_one(features, target, prediction_trace=trace)
```

## Evaluate ARFF or Sparse Text Streams

```sh
python run_clasp.py --datasets-path datasets/real --dataset Scene
```

| Experiment | CLI flags |
| --- | --- |
| Default Lean CLASP v2 (`AdaGrad-Norm`, `v2_flat`) | *(default)* |
| Confounder-free matched `BR_AdaNorm` control | `--flat-br` |
| Capacity-matched global FM control | `--partition-mode flat --disable-mech-a1` |
| Zero-calibration control (`P6-6`) | `--cal-mode none` |
| Hierarchical cluster-prior calibration | `--cal-mode v2_hier` |
| Size-matched random cluster control | `--random-label-clusters` |
| Fixed partition after warm-up | `--partition-mode frozen` |
| Dense per-coordinate lazy AdaGrad | `--opt-mode adagrad` |
| Sparse XMLC text stream (e.g., EURLex / RCV1) | `--sparse-text-file train.txt --sparse-text-file test.txt --sparse-dataset-name EURLex-4K` |
