# ML-DynED

This repository contains two prequential multi-label stream classifiers:

- `TwoStageMLDynED` is the label-cluster architecture used by the experiment
  runners. It learns a decayed label-affinity partition, predicts plausible
  clusters with feature micro-clusters, and evaluates conditionally trained
  binary label models only inside the gate.
- `MLDynED` is the original flat dynamic ensemble and remains available as the
  published baseline and ablation reference.

## Two-stage model

```python
from DynED import TwoStageMLDynED

model = TwoStageMLDynED(n_labels=20)

for x, y in stream:
    trace = model.predict_detailed(x)
    prediction = trace.prediction     # per-label adaptive thresholds
    model.learn_one(x, y, prediction_trace=trace)

print(model.diagnostics())
```

`fit(X, Y)` is available for an initial stream warm-up. Features are
standardized online by default, so callers should pass raw numeric features
unless internal standardization is disabled in `TwoStageConfig`. Scaling
statistics are cumulative by default (`feature_scaler_decay=0.0`) and do not
inherit the fast micro-cluster fading rate. The ARFF runners detect fully
binary feature schemas automatically and retain the
paper's fixed radius of `0.495`; `--feature-mode` can override that decision.
Stage 2 receives raw features through its own cumulative sparse RMS scaler.
It freezes the first observed category of each binary coordinate as a stable
zero reference, so both ordinary `0=absent` data and inverted encodings such
as `NO=1` remain sparse without later coordinate flips. Non-binary coordinates
use uncentered RMS scaling, and all outputs are clipped before online logistic
updates. Use `--stage2-preprocessing rms` for
plain uncentered RMS, `none` for raw features, or `shared` for the legacy
stage-1 coordinate path. The scaler is global to stage 2: it updates exactly
once after each stream row, independently of how many gated label learners
update. Custom stage-2 learners therefore receive preprocessed one-dimensional
NumPy vectors; choose `none` when a custom learner already performs scaling.

The default configuration follows the design specification:

- feature micro-cluster decay `0.25`, independent cumulative feature scaling,
  three nearest mature clusters, mature weight `3`;
- independent modal sparse-RMS stage-2 scaling with zero decay, RMS floor
  `0.01`, and clip `10`;
- co-occurrence/trigger decay `0.001`, Hoeffding confidence `0.05`;
- global and per-cluster effective-sample floors of `200` and `50`;
- maximum label-cluster size `12`, gate floor `0.05`, gate margin `1`;
- stage coupling exponent `1.0`.

The diagnostics report the current partition, trigger armed/disarmed state,
partition changes, mature micro-cluster count, labels scored/trained, model
migrations, and the stage-1/stage-2 false-negative decomposition.

Checkpoints preserve the complete online state:

```python
payload = model.dumps()
restored = TwoStageMLDynED.loads(payload)
```

`loads` uses Python pickle and must therefore receive only trusted payloads.

## Evaluation runners

The real-data runner reads dense and sparse ARFF files incrementally and uses
full-stream test-then-train evaluation with bounded metric buffers:

```text
python main_realdata.py --dataset Enron --workers 1
```

Every result row identifies `model`, `variant`, and `protocol`, and includes
headline metrics, stage-error decomposition, compute fractions, partition
changes, trigger fires/no-ops, disarmed warnings, and compact event timelines.
For injected-drift streams, pass `--injected-drift-sample N` to record the
first subsequent trigger and its time-to-fire.
The original model remains an explicit baseline:

```text
python main_realdata.py --dataset Enron --model legacy --workers 1
```

The frozen evaluation arms are selectable from the command line:

```text
# flat BR equivalence anchor
python main_realdata.py --partition-mode flat

# random clusters with sizes matched to the detected partition
python main_realdata.py --random-label-clusters

# keep the first learned partition
python main_realdata.py --partition-mode frozen

# global Q trigger only
python main_realdata.py --disable-cohesion-trigger

# soft gating and a gamma sweep point
python main_realdata.py --gate soft --gamma 0.5

# stage-2 preprocessing ablations
python main_realdata.py --stage2-preprocessing rms
python main_realdata.py --stage2-preprocessing none
python main_realdata.py --stage2-preprocessing shared

# adaptive label-cardinality top-h decision fallback
python main_realdata.py --decision top-h

# optional periodic safety re-clustering
python main_realdata.py --forced-recluster-interval 10000
```

With hard gating, `gamma=0` removes stage-1 score damping inside the selected
clusters while the gate still enforces structural filtering. Use
`--gate soft --gamma 0` for fully ungated stage-2 scores; use
`--partition-mode flat` for the exact flat-BR equivalence anchor.

`main.py` uses the same ARFF schema decoder and two-stage model for the
synthetic-stream suite. `generate_comparison.py` recognizes both new two-stage
and legacy result files without relabeling one as the other. It writes average
ranks plus complete-case Friedman statistics and Nemenyi pairwise decisions
for every reported metric, including ranking loss and average precision. Since
the bundled SOTA tables do not contain those two ranking measures, pass repeatable
`--additional-results` files for joint baseline/ablation tests on them.

To run the original model explicitly:

```python
from DynED import MLDynED

baseline = MLDynED(n_labels=20)
```

## Tests

Run the standard-library test suite from the repository root:

```text
python -m unittest discover -s tests -v
```
