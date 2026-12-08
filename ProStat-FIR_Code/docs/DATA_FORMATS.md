# Dataset inputs and preparation

All roots are supplied explicitly. The parsers read images/annotations; generated
manifests belong to the external output run. No downloaded or private dataset
file is shipped. Dataset layout checks do not replace the full content/split
audit performed by `--stage prepare`.

## FineFashion-Core (`core`)

```text
<root>/
  品类/上衣超类/<fine-class>/*.{jpg,png,...}
  品类/裤子超类/<fine-class>/*.{jpg,png,...}
  品类/裙子超类/<fine-class>/*.{jpg,png,...}
  属性/领型(Collar_Type)/<fine-class>/*.{jpg,png,...}
  属性/肩袖型/<fine-class>/*.{jpg,png,...}
  属性/袖口型/<fine-class>/*.{jpg,png,...}
```

The original six-task taxonomy is inferred from class directories; labels are not
read from a text-generation file. SHA-256 content groups determine the stable
seed-42 source train/validation/test and query/gallery roles. Cross-split content
overlap is audited. Class IDs and the hash of the actual split are saved in the
generated manifest, and checkpoints are bound to that manifest. The other five
raw asset groups and image-level text annotations are not model inputs in these
experiments. Generated manifests contain absolute local image paths, so relocating
data requires a fresh prepare/run rather than silently reusing incompatible
checkpoints.

## DeepFashion Category and Attribute Prediction (`cap`)

```text
<root>/Img/<relative-image-path>
<root>/Anno_fine/list_attr_cloth.txt
<root>/Anno_fine/{train,val,test}.txt
<root>/Anno_fine/{train,val,test}_attr.txt
```

Use the official `Anno_fine` files, not the full benchmark's other annotation
protocols. Image-path files and binary-attribute rows must align line by line.
The protocol checks 14,000/2,000/4,000 images and 26 attribute values partitioned
into texture (7), sleeve (3), dress length (3), neckline (4), fabric (6), and
style/fit (3). Each task has its own network; known task ID is not a fine-class
label. Official splits are kept and content overlap/conflicts are audited; the
existing content-clean evaluation audit is retained separately.

## DeepFashion In-shop Clothes Retrieval (`inshop`)

```text
<root>/Img/<official-image-path>
<root>/Eval/list_eval_partition.txt
<root>/Anno/list_bbox_inshop.txt
```

The partition supplies train/query/gallery item roles. The bbox annotation is
read for the official clothing-type field used by grouped evaluation; image
pixels are not cropped using its box coordinates. Training identities and test
identities remain disjoint. Generic clothing prompts condition the encoder;
there is no test-item classifier. Training-feature clustering, not item labels,
constructs statistical anchors for unseen-item retrieval. Overall R@1/5/10/20,
mAP and Macro-mAP and upper/lower/full-body grouped metrics follow the included
evaluator.

## FGVC-Aircraft (`aircraft`)

```text
<root>/data/images/<image-id>.jpg
<root>/data/variants.txt
<root>/data/images_variant_{train,val,test}.txt
```

Use the variant hierarchy: 10,000 images, 100 classes. Official train/validation
supports development and freezing of StatA choices; final source training uses
train+validation and the official test remains held out. The original preprocessing
removes the bottom 20-pixel text strip in memory, then uses 448-pixel crops.
Secondary retrieval query/gallery roles are deterministic within the official
test. Classification reports sample Top-1, Top-5 and mean per-class accuracy;
secondary retrieval reports mAP, Macro-mAP and R@1/5/10.

## CUB-200-2011 (`cub`)

```text
<root>/images/<class-directory>/<image>.jpg
<root>/images.txt
<root>/image_class_labels.txt
<root>/train_test_split.txt
<root>/classes.txt
```

The source protocol retains official 5,994 training/5,794 test images, 200
classes, 448-pixel input and the existing deterministic development split inside
official training. No parts, 312-dimensional attributes, or bounding-box labels
supervise the method. Source-development validation chooses adaptation settings;
final-model test uses those frozen settings. Classification and embedding
retrieval are evaluated separately using the same label-free forward outputs.

## FineFashion-130K transfer (`transfer`)

Use the same six-task directory structure as Core, and supply the completed
release Core run plus the original Core dataset root. All Core content from all
splits is excluded. Conflicting within-task content groups are rejected and
content/task/class duplicates count once. Content groups are selected into a
custom deterministic 20% test pool, then approximately 1:4 query/gallery.
The fixed data-revision audit expects 101,590 six-task records, 97 classes,
94,433 cleaned candidate records and 18,865 test records. Shared-84 query/gallery
counts are 3,267/13,205; unseen-13 counts are 448/1,945. This is not an official
130K split. The 13-class audit is separate and never mixed into the shared-class
main result. A different private data revision fails the count audit explicitly.

## Synthetic examples

The test suite constructs temporary directory skeletons and small RGB files.
These are format fixtures, not replacements for the benchmarks; full prepare
enforces actual official counts and annotations. Run
`python tools/synthetic_checks.py --all` for model/algorithm checks without any
dataset download. Run `python run.py ... --check-only` to inspect your directory
layout without full hashing, training, or inference.
