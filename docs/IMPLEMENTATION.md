# Core implementation map

Each backend keeps its original mathematical implementation. Identically named
`advanced_core` packages are loaded in separate interpreter processes, not merged
through a global import path. In-Shop's model dependency is the **bundled** CAP
backend; transfer imports the **bundled** Core backend under an isolated alias.
Neither dependency reaches an original research adapter directory.

## Encoder and training

See each `advanced_core/models.py` and `train_engine.py` (In-Shop uses
`inshop_core/modeling.py` and `train_engine.py`).

1. Two known task-prompt CLIP text vectors have shape `[N,512]`. They are fixed
   conditions, not freely entered natural-language search strings or fine labels.
2. The visual path is ResNet-50 through layer3: `[N,1024,H/16,W/16]`.
3. A 1×1 projection and text-conditioned spatial softmax (ASA) pool relevant
   positions. Text-conditioned channel sigmoid (ACA) weights the pooled channels.
4. The output is a 128-dimensional normalized descriptor. Cosine retrieval uses
   this descriptor directly. The EMA backbone produces a no-gradient reference
   during source training and is updated explicitly by the training loop.

The historical model retains some unused registered layers for state-dict
compatibility; do not count them as a new forward path or strip them while
claiming byte-identical checkpoints. Batch order, triplet plans, source
initialization fingerprints, EMA updates and BN behavior remain backend-specific.

Core/Aircraft retain `sum(exp(s_j)*L_j/2+s_j)`. CAP/In-Shop/CUB retain
`sum(exp(-clip(s_j,-5,5))*L_j+clip(s_j,-5,5))`. These are two different objectives;
the release does not silently "correct" either into the other. Only the two
metric terms enter these weights. Classification, teacher and prototype terms
keep their original activation and supervision scope. In Core/Aircraft the
computed teacher discrepancy is diagnostic only, not part of the optimized
objective; CAP/In-Shop/CUB retain their small weighted KD term. Effective triplet
batch 32 does not imply a 32-sample contrastive set when the implementation
compares within physical microbatches.

## Proto-CAM

`proto_cam.py` holds one trainable 128-dimensional class direction per supervised
class. Normalizing both inputs and directions makes their inner product a
cosine. Temperature sets the comparison scale; task masks restrict competition
to the known task. Smoothing distributes target mass across the appropriate
classes, not across masked values. Gradients through normalization reach both
the descriptor-producing student and direction parameters.

Core supervises anchor/positive descriptors with its existing prototype CE and
compactness term. Aircraft uses its original three-view head arrangement.
CAP/In-Shop/CUB initialize directions using **training** feature means from a
completed Baseline and retain their own warm-start, auxiliary-weight ramp and
BN/projection rules. CAP's release wrapper completes all six 20-epoch tasks,
then uses the original global validation epoch rule. No test-score candidate
archive is read. Prototypes do not become a retrieval score matrix, and adding
StatA never changes the source training objective.

## Statistical refinement

- Core/Aircraft use their existing task-block mutual-KNN graph and direction
  anchors, diagonal evidence/soft assignment/anchored updates, and conservative
  center-interpolation output. In the release, rho=0 returns the input descriptor
  bit-for-bit; nonzero formulas are preserved.
- CAP/CUB use source posteriors and arithmetic training means with shrunk/floored
  diagonal variances. Directed neighborhoods contribute assignment messages;
  source-anchor support and target soft mass balance mean/variance updates.
  The caller gates the difference between adapted and source statistical centers
  before adding it to the descriptor. Arithmetic means need not have unit norm.
- In-Shop constructs 128 deterministic cosine-cluster anchors in 12 iterations
  using unlabeled source-training descriptors. They are statistical components,
  not unseen test-item classes. Sparse exact KNN avoids a dense all-pairs graph.
  Source confidence, neighbor agreement and margin gate the statistical residual.

All adaptation interfaces accept features, known task IDs if relevant, and source
statistics; they accept no test class/item labels. Network parameters are not
optimized by StatA. Graph construction and statistics still have a target-batch
time/memory cost. Each protocol's variance floors and update order are retained.
Do not describe all of these variants as identical Gaussian EM or promise an
unproved convergence result.

## Evaluation, transfer and integrity

Source/frozen selections bind manifest and checkpoint identities. Label-free
features, logits and cosine score matrices are generated/committed before their
independent evaluators access truth. mAP weights queries, Macro-mAP weights
classes/items, and R@K is the fraction of valid queries with at least one relevant
candidate in the first K. Queries without gallery positives are accounted for
according to the original evaluator. Known attribute task IDs remain available
at inference and must not be confused with forbidden fine labels.

Transfer reuses the user's Core receipt and validation selections, verifies all
referenced files, excludes Core content by SHA-256, then separately adapts shared
and unseen scopes. It contains no training/optimizer branch. Targets are not
used to pick rho. `--reuse` accepts only caches matching weights, prompts,
preprocessing and target-manifest identity. Changing any identity requires a
fresh run rather than accepting cached predictions under a new name.
