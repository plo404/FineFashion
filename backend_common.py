"""Small worker-side utilities; dataset algorithms remain in their own backends."""
from __future__ import annotations
from pathlib import Path
import json
from release_runtime import bind_run, settings


def layout_check(dataset: str, root: Path) -> None:
    """Check annotation layout without reading labels or scanning every image."""
    required = {
        "core": ("品类/上衣超类", "品类/裤子超类", "品类/裙子超类", "属性/领型(Collar_Type)", "属性/肩袖型", "属性/袖口型"),
        "transfer": ("品类/上衣超类", "品类/裤子超类", "品类/裙子超类", "属性/领型(Collar_Type)", "属性/肩袖型", "属性/袖口型"),
        "cap": ("Img", "Anno_fine/list_attr_cloth.txt", "Anno_fine/train.txt", "Anno_fine/train_attr.txt", "Anno_fine/val.txt", "Anno_fine/val_attr.txt", "Anno_fine/test.txt", "Anno_fine/test_attr.txt"),
        "inshop": ("Img", "Eval/list_eval_partition.txt", "Anno/list_bbox_inshop.txt"),
        "aircraft": ("data/images", "data/variants.txt", "data/images_variant_train.txt", "data/images_variant_val.txt", "data/images_variant_test.txt"),
        "cub": ("images", "images.txt", "image_class_labels.txt", "train_test_split.txt", "classes.txt"),
    }[dataset]
    missing = [str(root / name) for name in required if not (root / name).exists()]
    if missing:
        raise FileNotFoundError("Dataset layout is incomplete:\n" + "\n".join(missing))


def start() -> bool:
    cfg = settings()
    layout_check(cfg["dataset"], Path(cfg["data_root"]))
    if cfg["dataset"] == "transfer":
        layout_check("core", Path(cfg["core_root"]))
        if not (Path(cfg["source_run"]) / "core_transfer_assets.json").is_file():
            raise FileNotFoundError("Complete a release Core evaluate stage to export core_transfer_assets.json first.")
    if cfg["check_only"]:
        print(json.dumps({"dataset": cfg["dataset"], "layout": "ok", "stage": cfg["stage"],
                          "notice": "Layout only; images, weights and full protocol were not evaluated."}))
        return False
    bind_run(cfg)
    return True


def assert_device(device):
    import torch
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu for lightweight checks.")
