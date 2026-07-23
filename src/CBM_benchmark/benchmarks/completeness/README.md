# Output completeness

This directory contains the supervised and unsupervised output-completeness
metrics. Both compute class-conditional utility rankings on a ranking split,
then insertion and deletion accuracy curves on an evaluation split.

## Supervised workflow

The supervised implementation has two files:

- `output_completeness.py` computes utilities, rankings, curves, and summaries.
- `output_completeness_output.py` saves the ranking, CSV/JSON results, and plot.

The model must be a PyTorch module implementing `BottleneckIntervenor`:

```python
def get_bottleneck_representation(images):
    # Return [B, K, D].
    ...

def predict_from_bottleneck(representation):
    # Return task logits [B, C], or [B, 1] for a binary task.
    ...
```

`K` is the number of concepts and `D` is the size of one complete concept
unit. Use `D=1` for scalar concepts, the concept embedding size for CEM, and
the number of samples for a stochastic bottleneck. The adapter is responsible
for reshaping the representation into the native form expected by its task
head.

For each ranking example and concept, the benchmark:

1. gets the full bottleneck representation and true-class logit;
2. replaces the complete concept unit with zero;
3. recomputes the true-class logit;
4. records the absolute logit change;
5. averages changes within each task class and sorts concepts in descending
   utility order.

The ranking remains in memory. On the evaluation split, the benchmark uses the
ranking for each example's true class to progressively delete or insert
concept units. It reports task-accuracy deletion and insertion curves, AUC,
AOPC, and endpoint accuracies. Zero is the only masking baseline.

The Hydra configuration is intentionally small:

```yaml
_target_: src.CBM_benchmark.benchmarks.completeness.output_completeness.run_output_completeness_benchmark
benchmark_root: benchmarks/output_completeness/supervised
ranking_phase: val
```

Run validation ranking and test curves together:

```bash
python -m src.main \
  dataset=PascalPart \
  dataset.split=test \
  model=your_adapter \
  benchmark=output_completeness
```

Outputs are written under:

```text
benchmarks/output_completeness/supervised/
  input/<dataset>/<model>/<run>/utility-ranking.pt
  results/<dataset>/<model>/<run>/
```

The ranking file records the zero baseline, validation phase, class counts,
utilities, and concept orderings.

## Unsupervised workflow

Unsupervised output completeness uses three benchmark files:

- `output_completeness_unsupervised.py` runs the full workflow.
- `unsupervised_utility_ranking.py` computes class-conditional utilities.
- `unsupervised_completeness_curves.py` computes insertion/deletion curves.

Before running the metric:

1. collect concept scores with
   `scripts/unsupervised/collect_unsupervised_concept_scores.py`;
2. train the linear probe with
   `scripts/unsupervised/train_linear_probe_from_activations.py`;
3. set `benchmark.probe_dir` to the exact configured probe output directory.

The metric loads the probe once, computes the validation ranking in memory,
and directly computes the evaluation curves. It does not search alternate
probe directories.

```bash
python -m src.main \
  dataset=PascalPart \
  dataset.split=test \
  model=your_adapter \
  benchmark=output_completeness_unsupervised
```
