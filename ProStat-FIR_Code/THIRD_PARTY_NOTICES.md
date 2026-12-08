# Sources, attribution, and release status

This is a **local release-preparation draft**, not a grant of an open-source
license. No new blanket MIT, Apache, or other license has been assigned. Confirm
the rights to the original MCL-FIR code and all derived components before public
distribution. A publicly readable repository alone does not grant redistribution
or relicensing rights.

## Local research code

The core files were extracted from the local MCL-FIR research adapters. Their
original relative filenames and SHA-256 fingerprints are in
`SOURCE_PROVENANCE.json`; this records provenance, not authorization.

| Release backend | Research adapter of origin |
|---|---|
| core | myfashionadapter-advanced |
| cap | DeepFashion-Category-adapter |
| inshop | DeepFashion-InShop-adapter |
| aircraft | FGVC-adapter |
| cub | CUB-adapter |
| transfer | myfashionadapter-trans |

The original MCL-FIR root license was not found during this extraction. No
standalone license headers were removed from extracted files. The parent project
credits the MCL-FIR work by Xiao and Yamasaki; obtain the final bibliographic and
licensing details from the project authors before release. This draft does not
invent an author list, repository address, or weight-download location.

Protocol-preserving modifications include explicit runtime paths, process
isolation, stage separation, validation-only selection, and explanatory comments.
Historical test-selected configuration files and search programs are omitted.
The CAP training-stage wrapper reuses the existing source warm-start/snapshot
mechanism and validation epoch rule without its historical candidate archive.

## Dependencies and conceptual sources

- PyTorch and torchvision: runtime dependencies, not vendored; retain their
  upstream license notices when distributing an environment. ResNet-50
  ImageNet initialization is obtained through torchvision by the user.
- Hugging Face Transformers, huggingface-hub, and safetensors: runtime
  dependencies, not vendored. Generic CLIP text initialization is obtained by
  the user under its applicable model terms; no CLIP weights are included.
- NumPy and Pillow: runtime dependencies, not vendored.
- Proto-CAM is the research code's CNN descriptor-space adaptation of a
  class-specific representation idea; it is not a bundled ViT prompt encoder
  or spatial class-activation-map implementation. Cite the paper's Proto-CAM /
  Prompt-CAM sources and related prototype learning work in downstream use.
- StatA-related source anchoring and neighborhood estimation are implemented
  in the extracted adapters. Preserve citation to the StatA work (Zanella et
  al., *Realistic Test-Time Adaptation of Vision-Language Models*, CVPR 2025)
  and distinguish its base mechanism from this descriptor-refinement use.

No downloaded third-party repository, dataset, model file, or license-bearing
vendor subtree is bundled here. Therefore this draft cannot resolve the parent
project's missing authorization by importing a dependency's permissive license.

## Data and model rights

No images, official annotations, private data, manifests, predictions, features,
or model weights are distributed. The private FineFashion datasets are not
claimed to be publicly available. Users must obtain appropriate dataset/model
permissions separately. Public-dataset terms and image-publication permissions
remain the user's responsibility. No access, ownership, or redistribution rights
are implied by the included parsers.
