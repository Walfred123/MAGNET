# Trainable-parameter accounting

The manuscript efficiency table uses one definition for every method:

```python
sum(parameter.numel() for parameter in model.parameters()
    if parameter.requires_grad)
```

`M` means `10^6` scalar parameters. Frozen pretrained feature tables, graph
buffers, sparse adjacency values, optimizer state, and cached representations
are excluded. They can affect memory or runtime but are not trainable model
parameters.

## Paper configurations

MAGNET-SV and MAGNET-DV instantiate the same user/item embeddings, modality
projections, behavior projection, nine expert heads, and router. DV adds an
augmented sparse graph buffer and a second propagation path; it does not add a
trainable module. The audit therefore requires their complete trainable
parameter signatures (name, shape, and size) to be identical on each dataset.

The default `scalar_mlp` expert registers only its active `2d -> d -> 1` head.
Metric residual MLPs are registered only by expert heads that use them.
The behavior-only routing control keeps the same `6d -> E` gate and zero-masks
the four A/S input slots, so removing modality evidence does not reduce router
capacity.

## Reproduce Table 11 counts

Run the audit in the declared PyTorch/CUDA environment after preparing the
released Baby and Electronics datasets and all required graph files:

```bash
python scripts/audit_parameters.py \
  --data-root data \
  --datasets baby elec \
  --methods soil magnet_sv magnet_dv \
  --gpu-id 0 \
  --output runs/parameter_audit/table11_parameters.json
```

The command constructs the final model instances, reports every trainable and
frozen named parameter, cross-checks the implementation-level formula, and
fails if MAGNET-SV and MAGNET-DV have different trainable signatures.

For the released contiguous IDs, 4096-dimensional visual features,
384-dimensional text features, and `d=64`, the expected trainable counts are:

| Dataset | Method | Exact | Params (M, 1 decimal) |
|---|---|---:|---:|
| Baby | SOIL | 1,995,072 | 2.0 |
| Baby | MAGNET-SV | 2,065,042 | 2.1 |
| Baby | MAGNET-DV | 2,065,042 | 2.1 |
| Electronics | SOIL | 16,645,248 | 16.6 |
| Electronics | MAGNET-SV | 16,715,218 | 16.7 |
| Electronics | MAGNET-DV | 16,715,218 | 16.7 |

These reference values are a release contract, not a substitute for running
the instance-level audit. The generated JSON is the source used to update the
paper table.
