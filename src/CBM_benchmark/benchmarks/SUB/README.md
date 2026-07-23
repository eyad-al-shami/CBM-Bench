# SUB

SUB evaluates whether a CUB-trained concept model responds correctly to
synthetic fine-grained attribute substitutions.

The two modes preserve the original benchmark definitions:

- `s_plus`: the substituted-in concept must be predicted present;
- `s_minus`: the removed concept must be predicted absent.

Both modes convert concept predictions to binary values with the inclusive
threshold `prediction >= 0.5`. Edited images whose inserted attribute is not
in the selected 112-concept CUB vocabulary are skipped. `s_minus` also skips
an image when the original class has no active concept of the replaced
attribute type.

## Model contract

The model must inherit `torch.nn.Module` and implement `ConceptPredictor`:

```python
predictions = model.get_concept_predictions(images)
```

Predictions have shape `[B, 112]`, follow the standard selected CUB concept
order, and are either binary values or probabilities in `[0,1]`. SUB does not
use task logits, bottleneck representations, or attribution maps.

## Dataset inputs

SUB is CUB-only. It downloads `Jessica-bader/SUB` through Hugging Face and
respects the user's normal Hugging Face cache configuration. The selected CUB
concept names come from `attributes.txt`, the class names come from
`CUB_200_2011/classes.txt`, and `s_minus` reads class concept labels from the
configured CUB validation pickle.

The metric preserves the original SUB preprocessing sequence: square resize,
center crop, tensor conversion, and normalization. Its resize size, crop size,
mean, and standard deviation come explicitly from the selected model config.

## Running

```bash
python -m src.main dataset=CUB model=your_adapter benchmark=sub \
  benchmark.mode=s_plus

python -m src.main dataset=CUB model=your_adapter benchmark=sub \
  benchmark.mode=s_minus
```

Results are saved under:

```text
benchmarks/sub/results/CUB/<model>/<run>/
```

Each run writes the existing human-readable text result and a JSON result.
