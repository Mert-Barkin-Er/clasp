# CLASP

**Cluster-based Label Activation for Selective Prediction** is an online classifier for multi-label data streams. When only a few labels are relevant to each example, CLASP can skip many of the per-label predictions that flat binary relevance would make. It learns which labels occur together and uses one classifier per group to decide whether to score its members.

## Installation

From the repository root, create a Python 3.12 environment and check that the runner loads.

```sh
conda create -n clasp -c conda-forge python=3.12 numpy pandas scikit-learn networkx river tqdm
conda activate clasp
python run_clasp.py --help
```

## Predict and learn in Python

Each feature vector has a fixed width and contains finite numbers. The target is a binary vector with one entry per label, in the same label order for every example. Predict before revealing the target, then pass the prediction trace back to `learn_one`.

```python
from clasp import CLASP

model = CLASP(n_labels=3)
stream = [
    ([0.8, 0.2], [1, 0, 1]),
    ([0.1, 0.9], [0, 1, 0]),
    ([0.7, 0.3], [1, 0, 0]),
]

for features, target in stream:
    trace = model.predict_detailed(features)
    print(trace.prediction.tolist(), trace.combined_scores.tolist())
    model.learn_one(features, target, prediction_trace=trace)
```

`trace.prediction` contains the binary decisions. `trace.combined_scores` contains one score per label, with zero for labels outside the selected groups. Passing the trace lets CLASP reuse the prediction it made before seeing the target.

## How CLASP selects labels

1. **Learn the groups.** CLASP starts with all labels in one group. As labels arrive, it builds a co-occurrence graph and uses Louvain community detection to form a partition. Rare labels left as singletons can share an activator when grouping them lowers the estimated scoring cost.
2. **Choose which labels to score.** An online logistic model estimates whether each multi-label group is active. The gate admits groups using an activation threshold and an adaptive number of top-ranked groups. New activators get a burn-in period. Labels that remain singletons are always scored. By default, each admitted label keeps its own classifier probability.
3. **Update after prediction.** A group's label classifiers train when the gate admitted the group or the target contains a positive label in it. This lets a group learn even when the gate missed it. River's ADWIN monitors per-example Hamming loss. An accepted deterioration alarm rebuilds the predictors and decision state by replaying recent examples while retaining the learned label partition.

By default the gate threshold is `0.1`, new activators have a `50`-update burn-in, and periodic reclustering uses a `1000`-example interval. ADWIN replay is capped at `1000` examples. The reclustering interval and replay window control separate operations.

## Evaluate an ARFF stream

The runner predicts, scores the prediction against the target, and then trains on each row in file order. It accepts dense and sparse UTF-8 ARFF files. Use a signed label count in the relation header to make the layout explicit. For example, `-C -2` means the **last two** attributes are labels, and `-C 2` means the **first two** are labels.

To try the runner, create a `datasets` directory in the repository root and save this as `datasets/toy.arff`.

```text
@relation 'toy -C -2'
@attribute temperature numeric
@attribute humidity numeric
@attribute sunny {0,1}
@attribute windy {0,1}
@data
22,45,1,0
17,80,0,1
24,50,1,1
19,65,0,0
```

```sh
python run_clasp.py --dataset toy
```

For your own data, use `--datasets-path` to select the directory. Omit `--dataset` to process every `.arff` file directly in it, or repeat the flag to select several streams. Use `--max-samples` to limit the number of rows per stream.

| Experiment | Option to add |
| --- | --- |
| Score and train every label as a flat binary-relevance baseline | `--partition-mode flat` |
| Keep the partition learned during warm-up | `--partition-mode frozen` |
| Randomize label membership while matching learned group sizes | `--random-label-clusters` |
| Disable rare-label bucketing | `--bucket-max 0` |
| Disable ADWIN detection and replay | `--disable-adwin` |
| Run the original two-stage variant | `--architecture two-stage` |

## Read the results

The CLI writes one row per dataset to `results_clasp_realdata_<timestamp>.csv` in the directory where you launched it. The default model is recorded as `model=CLASP` and `architecture=selective`. Runs with `--architecture two-stage` use the `results_twostage_realdata_` prefix.

| CSV field | Interpretation |
| --- | --- |
| `subset_accuracy` | Fraction of examples whose entire label set was predicted correctly. |
| `micro_f1` / `macro_f1` | F1 from counts pooled across labels / mean of the individual label F1 scores. |
| `hamming_loss` | Fraction of individual label decisions that were incorrect. |
| `total_scoring_fraction_of_flat` | Activator and label scoring calls divided by the flat-BR scoring count. A value of `0.60` means 40% fewer scoring calls. |
| `duration_seconds` | Measured elapsed time for the dataset run. |

To measure the effect of clustering, run the same stream with the default settings and with `--partition-mode flat`. Compare the F1 scores, scoring fraction, and elapsed time together. A reduction in classifier calls can translate to a different percentage reduction in runtime.
