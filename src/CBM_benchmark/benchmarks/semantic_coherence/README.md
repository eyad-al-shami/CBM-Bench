# Supervised semantic coherence

This metric measures whether the visual evidence for one supervised concept
is consistent across images.

## Required inputs

The model must inherit `torch.nn.Module` and implement `ConceptAttributor`:

```python
attribute(images, concept_index) -> Tensor[B, 1, H, W]
```

The adapter returns raw signed attribution maps at the input image resolution.
It also declares the method name through `attribution_method`.

The dataloader must return either the five-item PartImageNet/Pascal-Part batch
or the seven-item CUB batch used by this repository. Images are at index `0`
and binary ground-truth concept labels `[B, K]` are at index `2`. The dataset
must provide `dataset_name` and concept names through `attributes_names` for
CUB or `part_categories` for PartImageNet and Pascal-Part.

## Computation

For every ground-truth-active concept in an image, the metric:

1. Requests one concept attribution map from the adapter.
2. Keeps its positive values and normalizes them over pixels.
3. Uses DINOv2 and AnyUp to create a dense visual feature map.
4. Pools and L2-normalizes one visual evidence embedding.
5. Computes the concept score as the average pairwise cosine similarity of
   its valid embeddings.

Concepts with fewer than two valid embeddings receive score `0.0`. The metric
does not use ground-truth region masks and does not save intermediate
attribution maps.

## Files

- `semantic_coherence.py`: input validation, pooling, and scoring.
- `semantic_coherence_output.py`: final CSV writing. The same file also holds
  checkpoint/output helpers for the label-free unsupervised metric.
- `../visual_feature_utils.py`: shared DINOv2 and AnyUp loading, image resizing,
  and dense feature extraction.

## Run

```bash
python -m src.main dataset=PascalPart model=your_adapter \
  benchmark=semantic_coherence
```

The CSV is written to:

```text
benchmarks/semantic_coherence/results/<dataset>/<model>/<run>/semantic_coherence_<model>.csv
```
