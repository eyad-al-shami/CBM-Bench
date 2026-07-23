# Supervised Energy Pointing Game

EPG measures how much of a concept's positive attribution falls inside its
ground-truth region:

```text
EPG = sum(mask * max(attribution, 0))
      / (sum(max(attribution, 0)) + epsilon)
```

Higher values mean that the model's evidence is more concentrated inside the
annotated region.

## Model contract

The model must implement `ConceptAttributor`:

```python
def attribute(images, concept_index):
    # Return raw signed maps with shape [B, 1, H, W].
    ...
```

The adapter owns the attribution implementation, including the concept target,
Grad-CAM target layer, channel reduction, and resizing to the input image size.
The adapter also declares `attribution_method`. The benchmark validates that it
matches `benchmark.attribution_method`. Grad-CAM is the default because it is
the method used for the main-paper EPG results.

## Dataset contract

All supported dataloaders provide images `[B,C,H,W]`, binary concept labels
`[B,K]`, concept-region masks, and stable image IDs.

- CUB batches contain seven values. The benchmark uses the foreground bird
  mask for every active concept, matching the original evaluation.
- PartImageNet and Pascal-Part batches contain five values. Their mask list
  contains one `[H,W]` mask for each active concept, ordered by concept index.

The dataset exposes concept names through `attributes_names` for CUB or
`part_categories` for PartImageNet and Pascal-Part.

## Files

- `EPG.py`: the positive-attribution formula and benchmark loop.
- `epg_data.py`: strict dataset and mask validation.
- `epg_output.py`: per-image and per-concept CSV output.

Run the metric through Hydra with `benchmark=epg` after configuring a
supervised adapter whose `attribution_method` is `gradcam`.
