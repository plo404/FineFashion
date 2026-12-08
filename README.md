# ProStat-FIR — core research code (local release draft)

[中文说明](README_zh.md) · [Data formats](docs/DATA_FORMATS.md) ·
[Implementation guide](docs/IMPLEMENTATION.md) · [Source/rights notices](THIRD_PARTY_NOTICES.md)

This self-contained directory implements the paper's core training/evaluation
workflows: Baseline, Proto-CAM, Baseline + StatA, and Proto-CAM + StatA on
FineFashion-Core, DeepFashion Category and Attribute Prediction (`Anno_fine`),
DeepFashion In-shop Clothes Retrieval, FGVC-Aircraft, and CUB-200-2011. It also
implements frozen Core → FineFashion-130K transfer evaluation.

**Scope of reproduction.** This release uses normative training, source-validation
selection, and held-out evaluation. It contains no historical test-selected
configurations or test-metric search programs. Consequently, some historical
post-hoc configurations reported in the paper are **not reproduced point for
point** by this release. All exported metrics are actually measured by the
evaluators; no historical summary numbers are injected into results. This
extraction has been checked with synthetic CPU tests, not full experimental reruns.

## Installation

Use Python 3.10 in a dedicated environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt  # optional tests
python run.py --help
```

The verified local stack is PyTorch 2.7.1+cu118, torchvision 0.22.1+cu118,
Transformers 4.57.6, NumPy 2.2.5, Pillow 11.3.0. Install PyTorch wheels appropriate
for your CUDA/CPU environment. No dependency installation or upgrade was performed
when assembling this draft. Pretrained ResNet-50 and CLIP text weights must be
obtained by the user. Initial download requires network access; run-owned caches
are under `<output-dir>/cache`. For offline use, populate those caches first.
`--no-pretrained` is for synthetic/debug use and does not reproduce ImageNet
initialization (the formal In-Shop wrapper rejects that flag).

## One entry point

Run commands from this directory. Data and output directories must be disjoint,
and neither may be used as a destination inside this source folder. The following
paths are examples; provide your own dataset roots and external run directories.

```bash
python run.py --dataset core --data-root /datasets/FineFashion-Core --output-dir /runs/core --stage prepare --device cpu
python run.py --dataset core --data-root /datasets/FineFashion-Core --output-dir /runs/core --stage train --device cuda:0 --reuse
python run.py --dataset core --data-root /datasets/FineFashion-Core --output-dir /runs/core --stage evaluate --device cuda:0 --reuse
```

For the other primary datasets, replace `core` and paths:

```bash
python run.py --dataset cap --data-root /datasets/DeepFashion-CAP --output-dir /runs/cap --stage all --device cuda:0 --reuse
python run.py --dataset inshop --data-root /datasets/DeepFashion-InShop --output-dir /runs/inshop --stage all --device cuda:0 --reuse
python run.py --dataset aircraft --data-root /datasets/fgvc-aircraft-2013b --output-dir /runs/aircraft --stage all --device cuda:0 --reuse
python run.py --dataset cub --data-root /datasets/CUB_200_2011 --output-dir /runs/cub --stage all --device cuda:0 --reuse
```

`prepare` builds and checks manifests (image hashing can take time); it does not
train. `train` trains source models and, where implemented at that stage, freezes
validation choices. `evaluate` requires completed checkpoints and never starts
source training. Core freezes its validation-only StatA choices immediately before
test output generation in `evaluate`. `all` executes the complete normative
workflow. `--check-only` checks directory layout without scanning images or
training and can be combined with any stage.

Seed 42, 20 epochs, 5,000 triplets per epoch/task, 128-dimensional descriptors,
dataset-specific BN/EMA, and supervision recipes are preserved. CAP has six
independent task networks; its source Baseline trains 20 epochs, then Proto
fine-tunes 20 epochs and selects one global epoch from 5/10/15/20 using validation
only. In-Shop/CUB also use the original Baseline warm-start stage. Aircraft/CUB
use independent development models to freeze validation adaptation settings
before final-model testing. Core/Aircraft retain their original compactness term;
it is not added to the other protocols. These differences are intentional.

Physical batch/microbatch affects BN and contrastive comparisons. Defaults are
preserved: Core/CAP 32, In-Shop microbatch 8, Aircraft/CUB microbatch 4 with
effective triplet batch 32. `--micro-batch-size` changes are explicit, identity-
checked, and not a claim of mathematical equivalence. `--low-memory` is available
only for the existing CAP/CUB activation checkpointing implementation and does
not silently reduce the physical batch. No multi-GPU scheduler or comparison
framework is included.

## Frozen cross-scale transfer

First complete Core evaluation using this release. It exports
`core_transfer_assets.json` referencing the run's checkpoints, manifest, text
conditions, training anchors, and validation-frozen StatA settings.

```bash
python run.py --dataset transfer --data-root /datasets/FineFashion-130K --core-root /datasets/FineFashion-Core --source-run /runs/core --output-dir /runs/transfer --stage prepare --device cpu --reuse
python run.py --dataset transfer --data-root /datasets/FineFashion-130K --core-root /datasets/FineFashion-Core --source-run /runs/core --output-dir /runs/transfer --stage evaluate --device cuda:0 --reuse
```

Transfer rejects `--stage train`. It excludes all Core content by SHA-256, rejects
within-task label conflicts, deduplicates content/task/class records, then uses
the original deterministic content-group test/query/gallery split. Shared 84
classes and 13 unseen classes are evaluated separately. Source assets and source
validation choices remain read-only. No target-label tuning is supported. The
private-dataset count audit intentionally fails if a different data revision is
supplied; do not relabel a different revision as the audited protocol.

## Outputs and integrity

All new outputs go to `--output-dir`:

```text
run_identity.json       runtime roots + recipe/code identity
manifests/             generated split/annotation/content identities
checkpoints/           newly trained source models
artifacts/             text/anchor caches, frozen selections, output commitments
logs/                  logs created by this run
results/               measured summaries, per-task/type metrics, CSV/audits
```

Actual metric schemas remain dataset-specific: Core/transfer include overall and
six task retrieval metrics; CAP includes six-task classification/retrieval;
In-Shop includes overall and three clothing-type retrieval metrics; Aircraft
includes classification and secondary retrieval; CUB includes the seven standard
classification/retrieval metrics. In-Shop uses no test-item classification
metric. Retrieval always uses normalized descriptor cosine, never prototype or
StatA posterior similarity. Test truth enters the evaluator after score/output
commitments. Known task IDs are inference conditions, not fine-class truth.

`--reuse` checks recipe, manifests, source weights and applicable selections;
incompatible assets are rejected. A changed code or execution setting requires
a new run directory. Reuse means completed-compatible assets and any native
backend recovery supported by that recipe; **mid-epoch resume is not guaranteed**.
Core additionally requires its matching epoch-20 latest checkpoint as proof that
the full budget finished before accepting an earlier validation-best snapshot.
Keep execution settings consistent between stages. PyTorch checkpoints use
pickle-based structures: load only trusted local assets.

## Lightweight checks

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests
python tools/synthetic_checks.py --all
```

Tests cover process-isolated backend imports, synthetic model forward/backward,
prototype masks/gradients, both metric-weighting forms, label-free statistical
adaptation, zero-residual identity, hand-calculated retrieval metrics, portable
entry/layout checks and identity rejection. They use random tensors and temporary
synthetic files, no images/weights from the research experiments. No full training,
benchmark inference, or parameter search is performed by these checks.

## Distribution status

Only code and documentation are included: no data, weights, original manifests,
features, predictions, historical logs, visualization, competitor experiments,
archives, or upload scripts. The original project's license remains unconfirmed;
this local draft is not yet a licensed public release. See the notices before
publishing. No final author list or public download links have been fabricated.
