# CLASP

CLASP is a prequential multi-label stream classifier. It groups labels by
co-occurrence, predicts which groups are active, and scores the binary
classifiers for the admitted labels. The real-data CLI runs `CLASP` by
default. Use `--architecture two-stage` to run the original `TwoStageCLASP`
variant.

## Installation and ADWIN check

CLASP uses River's ADWIN implementation directly. NumPy and River must be
installed for the same Python interpreter and platform. You can check the
installation with:

```text
python -c "import numpy, river; from river.drift import ADWIN; d=ADWIN(); d.update(0.0); print(numpy.__version__, river.__version__, d.width)"
```

An error such as `numpy.dtype size changed` means that River was compiled for a
different NumPy binary interface. The most reliable repair is a clean
environment whose packages are resolved together, for example:

```text
conda create -n clasp-adwin -c conda-forge python=3.11 numpy pandas scipy scikit-learn networkx tqdm river
conda activate clasp-adwin
```

The checked-in `environment.yaml` is a legacy Linux/Python 3.8 export and
should not be used as a cross-platform lock file on macOS. `--disable-adwin`
explicitly disables both detection and drift-driven retraining.

## Adaptive label-partition model

```python
from clasp import CLASP

model = CLASP(n_labels=20)

for x, y in stream:
    trace = model.predict_detailed(x)
    prediction = trace.prediction     # per-label adaptive thresholds
    model.learn_one(x, y, prediction_trace=trace)

print(model.diagnostics())
```

The runtime API is deliberately prequential: call `predict_detailed(x)` before
revealing the labels, then pass that exact trace to
`learn_one(x, y, prediction_trace=trace)`. This avoids scoring the row twice
and ensures diagnostics describe the emitted prediction. CLASP scores the
label classifiers in admitted clusters. By default it trains them when a
cluster was admitted or contains a true label. Singleton clusters bypass the
gate and their label classifiers train on every row.

For a label \(l\) in cluster \(j\), the final score is
`activation_score[j] ** gamma * br_probability[l]`; labels outside the
activated clusters remain zero. `gamma=0` removes activation-score damping
inside the selected clusters without disabling structural selection.

Cluster activators and binary label learners have independent feature
preprocessing. Both use cumulative sparse RMS scaling by default. The scaler
freezes the first observed category of each binary coordinate as a stable zero
reference, so both ordinary `0=absent` data and inverted encodings such as
`NO=1` remain sparse without later coordinate flips. Non-binary coordinates
use uncentered RMS scaling, and outputs are clipped before online logistic
updates. Use `rms` for plain uncentered RMS or `none` for raw features:

```text
python run_clasp.py --activation-preprocessing rms
python run_clasp.py --stage2-preprocessing none
```

Each scaler updates exactly once per stream row, independently of how many
models are selected. Custom binary learners receive preprocessed
one-dimensional NumPy vectors; choose `none` when a custom learner already
performs scaling.

Decayed label co-occurrence and cohesion statistics can trigger
re-partitioning. CLASP preserves activators for identical clusters and can
initialize new activators from their member labels' classifiers.

ADWIN separately monitors the prequential Hamming loss. When it detects a
performance deterioration, the adaptive window discards stale observations;
CLASP keeps the current label partition, rebuilds the classifiers, feature
scalers, gate, and decision calibration, and replays the surviving recent
examples. The replay buffer is bounded (1,000 rows by
default), so this remains a streaming operation. River supplies the ADWIN
detector used by the model.

The default CLASP configuration uses an activation threshold of `0.1`, a
top-r margin of `0`, and a coupling exponent of `0`. It reclusters every
`1000` rows using cumulative co-occurrences. Use `selective_config()` from
`clasp` to inspect the full configuration.

Diagnostics report the current label partition, trigger armed/disarmed state,
partition changes, labels scored and trained, and separate
activation-versus-binary-relevance false-negative rates. The runtime surface
is focused on streaming evaluation and does not include offline `fit` or model
checkpoint helpers.

## Evaluation runners

The synthetic runner reads exactly the five project streams from `datasets/`:
`SynRBFRec`, `SynRBFInc`, `SynHPSud`, `SynHPRec`, and `SynHPInc`. It does not
mix the real-data ARFF files into the synthetic summary. Run the complete
ADWIN-enabled suite with:

```text
python main.py
```

The synthetic runner responds to every ADWIN alarm by default, rebuilding
both classifier stages and the label clusters. Its console and CSV report raw
alarms, accepted alarms, classifier and cluster retraining counts, replayed
rows, and the last detected drift. Use a matched on/off experiment when the
cumulative metrics are too close to distinguish by inspection:

```text
python main.py --compare-adwin
python main.py --dataset SynHPInc --compare-adwin
```

Use `--adwin-worse-only` to ignore detected error decreases, or
`--disable-adwin` for a single no-ADWIN arm.

The real-data runner reads dense and sparse ARFF files incrementally and uses
full-stream test-then-train evaluation with bounded metric buffers:

```text
python run_clasp.py --dataset Enron --workers 1
```

Use `--architecture clasp` to select CLASP explicitly. The existing
`--architecture selective` spelling selects the same model. Set
`CLASP_DATASET_WORKERS` to configure the default value of `--workers`.
New CLASP result files use the name `results_clasp_realdata_<timestamp>.csv`.
Their `model` field is `CLASP` and their `architecture` field is `selective`.

Every result row identifies `model`, `variant`, and `protocol`. Two-stage
variants include `no-feature-clusters`, and result rows include headline
metrics, activation/BR miss decomposition, selective-compute fractions,
partition changes, trigger fires/no-ops, disarmed warnings, and compact event
timelines. For injected-drift streams, pass `--injected-drift-sample N` to
record the first subsequent trigger and its time-to-fire.

The label-partition evaluation arms are selectable from the command line:

```text
# flat BR equivalence anchor without adaptive label partitions
python run_clasp.py --partition-mode flat

# random clusters with sizes matched to the detected partition
python run_clasp.py --random-label-clusters

# keep the first learned partition
python run_clasp.py --partition-mode frozen

# global Q trigger only
python run_clasp.py --disable-cohesion-trigger

# remove activation-score damping inside activated clusters
python run_clasp.py --gamma 0

# cluster-activation rule and preprocessing ablations
python run_clasp.py --activation-threshold 0.1 --activation-margin 2
python run_clasp.py --activation-preprocessing none

# label-learner preprocessing ablations
python run_clasp.py --stage2-preprocessing rms
python run_clasp.py --stage2-preprocessing none

# adaptive label-cardinality top-h decision fallback
python run_clasp.py --decision top-h

# optional periodic safety re-clustering
python run_clasp.py --forced-recluster-interval 10000

# tune or disable ADWIN-driven full retraining
python run_clasp.py --adwin-delta 0.001 --adwin-clock 16 --adwin-retrain-window-size 2000
# optionally respond to error decreases as well as increases
python run_clasp.py --adwin-two-sided
python run_clasp.py --disable-adwin
```

The flat partition bypasses cluster selection and is the exact full-BR
equivalence anchor. Other partition arms compare activation quality,
selective compute, structural adaptation, and model migration. `main.py` uses
the same ARFF schema decoder and model for the five-stream synthetic suite.

`generate_comparison.py` recognizes adaptive-partition result files. It writes
average ranks plus complete-case Friedman statistics and Nemenyi pairwise
decisions for every reported metric, including ranking loss and average
precision. Since the bundled SOTA tables do not contain those two ranking
measures, pass repeatable `--additional-results` files for joint ablation tests
on them.

## Hyperparameter sweeps

`sweep_hyperparameters.py` runs deterministic random searches and saves every
completed dataset/configuration pair immediately, so an interrupted sweep can
be resumed. The current model has no single sliding `window_size`:

- `threshold_history_size` is the bounded window used to tune label
  thresholds;
- `cooccurrence_decay` controls streaming memory, with an exact half-life of
  `1 / cooccurrence_decay` samples (`0` means no forgetting).

Start with memory and window behavior:

```text
python sweep_hyperparameters.py --space memory --trials 60
```

The default tuning suite is Emotions, Yeast, Enron, and Scene. Repeat
`--dataset` to choose another suite, and use `--max-samples` for a quick
exploratory pass:

```text
python sweep_hyperparameters.py --space core --trials 200 --workers 2 --dataset Enron --dataset Scene --max-samples 2000 --output-dir sweeps/core_200
```

`core` also varies learning rates, regularization, clustering, and gating.
`broad` additionally varies preprocessing, scalers, migration, and threshold
policy. Resume an interrupted named sweep with:

```text
python sweep_hyperparameters.py --output-dir sweeps/core_200 --resume
```

Each sweep writes the frozen manifest, per-dataset results, aggregate ranking,
accuracy/compute Pareto front, and best full configuration. Configuration zero
is always the current default. Use separate tuning and final-evaluation
datasets if the reported final score is intended as an unbiased estimate.

## Tests

Run the standard-library test suite from the repository root:

```text
python -m unittest discover -s tests -v
```
