# Weight-load overlap for fixed SGLang sources

`apply_early_source.py` adds a CPU source-preparation hook at the start of the
fixed `ModelRunner` constructor. Use a separate experiment copy of SGLang. The
patch accepts only the recorded performance or correctness source SHA and emits
a manifest with the original and resulting SHA. It does not alter CUDA capture,
weight loading, communication, or serving code.

```bash
python experiments/overlays/source-prefetch/apply_early_source.py \
  --source /isolated/sglang/python/sglang/srt/model_executor/model_runner.py \
  --output /isolated/sglang/python/sglang/srt/model_executor/model_runner.py \
  --manifest /isolated/performance-framework.json
```

For the existing all64 performance runner, add
`--framework-source-manifest /isolated/performance-framework.json` to **both**
arms; use `--source-preparation early` only for the current-binding arm.
All other qualified flags, source assets, binaries, model, and GPU allocation
remain prerequisites. The default is `off`; `early` without the Framework hook
is an error. The normal `serial` and `overlap` modes remain available for the
recorded ablation, not as recommended startup defaults.

The producer is rank-local and CPU-only. It authenticates the fixed representative
source files and parses all selected graph descriptions during model loading.
The original thread later obtains current weights, activations, functions,
attention plans, communication bindings, and executable graphs. `early` retains
up to the selected graph count (maximum 64); raw source bytes are about 140 MB per
rank for this fixed source set, plus parsed Python objects.

See [experiment evidence](../../../docs/experiments/2026-12-03-startup-source-overlap.md)
for measured outcomes and the exact qualification boundaries.

## Current operand overlap

The optional second hook applies to the fixed DefaultModelLoader source:

```bash
python experiments/overlays/source-prefetch/apply_operand_loader.py \
  --source /isolated/sglang/python/sglang/srt/model_loader/loader.py \
  --output /isolated/sglang/python/sglang/srt/model_loader/loader.py \
  --manifest /isolated/performance-loader.json
```

Use `--operand-loader-manifest /isolated/performance-loader.json` in both arms
of the performance runner, and add `--operand-prefetch --source-preparation early`
only in the operand arm. The environment opt-in is
`EMBER_CURRENT_OPERAND_PREFETCH=1`; the loader hook requires the early source
owner, fixed shared layout, and resource-view adapter paths.

After model storage allocation, the background worker prepares address/shape
descriptions and invocation trees while weights are populated in place. It does
not read weight values. The consumer admits these descriptions only after the
activation arena is mapped and all model tensor/storage identities still match.
The worker then creates tensor views, overlapping first-plan preparation. CUDA
kernel execution, capture, plans, and communication stay on the original thread.
This requires an exclusive startup interval without model/storage replacement;
it is not a concurrent hot-update API. The consumer retains the borrowed views
through the existing capture owners.

See [operand overlap experiment](../../../docs/experiments/2026-12-03-startup-operand-overlap.md)
for the first failed unmapped-pointer attempt, the two-stage correction, and
actual model and performance results. Neither hook changes the default path.

`--source-process` selects a separate CPU interpreter for early source parsing
and static invocation compilation. It can be used with `--source-preparation
early` alone, or combined with `--operand-prefetch`. The child gets only the
representative source specifications; current rank resources never cross its
private pipe. GPU visibility and CUDA hook preloading are removed from its
environment. The parent owns and reaps the child and reconstructs immutable
source snapshots from its results. Process creation, transport, and unpickling
are included in the server readiness timing. Thread-only operand variants did
not improve net startup in this experiment; consult the measured results before
selecting a configuration.

The final ablation favors `--source-preparation early --source-process` without
`--operand-prefetch`: two contemporaneous control pairs measured 62.348/61.097 s
versus 59.250/58.168 s (median reduction 3.013 s, 4.88%). Both source-only and the
combined mode passed four-rank all64 output validation. The combined operand
mode did not show repeatable extra startup benefit and is retained for explicit
experimentation only. Later controls also slowed down, so these two pairs do not
establish a stable saving across time or a new comparison against capture. The
operand loader patch is unnecessary when only the source process is enabled.
