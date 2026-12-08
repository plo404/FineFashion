"""Small deterministic tests; no benchmark data, pretrained downloads or GPU."""
from __future__ import annotations
import ast
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from release_runtime import RELEASE_ROOT, atomic_json, bind_run, contained_file, validate_paths


@pytest.fixture(scope="session",autouse=True)
def synthetic_runtime(tmp_path_factory):
    directory=tmp_path_factory.mktemp("runtime")
    previous=os.environ.get("PROSTAT_SETTINGS")
    os.environ["PROSTAT_SETTINGS"]=json.dumps({"dataset":"core","data_root":str(directory/"data"),
                                               "output_dir":str(directory/"run")})
    yield
    if previous is None:
        os.environ.pop("PROSTAT_SETTINGS",None)
    else:
        os.environ["PROSTAT_SETTINGS"]=previous


def load_core_module(name):
    # An alias permits independent tests without polluting the real worker package.
    if "test_release_core" not in sys.modules:
        package = RELEASE_ROOT / "benchmarks/core/advanced_core"
        spec = importlib.util.spec_from_file_location("test_release_core", package / "__init__.py",
                                                     submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return importlib.import_module("test_release_core." + name)


def test_prototype_smoothing_mask_and_gradient():
    torch.manual_seed(42)
    Head = load_core_module("proto_cam").ProtoCAMHead
    mapping = torch.tensor([0, 0, 1, 1])
    head = Head(5, 4, .2, mapping).double()
    z = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
    targets, tasks = torch.tensor([0, 2, 1]), torch.tensor([0, 1, 0])
    actual, compact = head.loss_components(z, targets, tasks, label_smoothing=.1)
    cosines = F.normalize(z, dim=1) @ F.normalize(head.prototypes, dim=1).T / .2
    rows = []
    for i in range(3):
        ids = (mapping == tasks[i]).nonzero().flatten()
        target = (ids == targets[i]).nonzero().item()
        local = F.log_softmax(cosines[i, ids], dim=0)
        rows.append(-.9 * local[target] - .1 * local.mean())
    expected = torch.stack(rows).mean()
    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(actual, (z, head.prototypes), retain_graph=True)
    reference = torch.autograd.grad(expected, (z, head.prototypes))
    for observed, desired in zip(grads, reference):
        torch.testing.assert_close(observed, desired)
        assert torch.isfinite(observed).all() and observed.abs().sum() > 0
    assert torch.isfinite(compact)
    with pytest.raises(ValueError, match="wrong known task"):
        head.loss_components(z, targets, 1-tasks)
    inactive = Head(5, 4, .2, mapping, torch.tensor([0, 2]))
    with pytest.raises(ValueError, match="Inactive"):
        inactive.loss_components(z.float(), targets, tasks)


def test_hand_calculated_retrieval_metrics():
    import numpy as np
    evaluate = load_core_module("retrieval_metrics").evaluate_retrieval
    result = evaluate(np.array([[.9, .8, .7], [.1, .9, .8]]), [0, 1], [0, 1, 0],
                      ["q0", "q1"], ["g0", "g1", "g2"])
    assert result.mAP == pytest.approx(((1+2/3)/2 + 1)/2)
    assert result.macro_mAP == pytest.approx(result.mAP)
    assert result.recall_at_1 == result.recall_at_5 == result.recall_at_10 == 1
    # A self match must never serve as its own relevant retrieval result.
    result = evaluate(np.array([[1., .9, .8]]), [0], [0, 1, 0], ["same"], ["same", "g1", "g2"])
    assert result.mAP == pytest.approx(.5) and result.recall_at_1 == 0


def config(tmp_path, name="core"):
    return dict(dataset=name, data_root=str(tmp_path/"data"), output_dir=str(tmp_path/"run"),
                core_root=None, source_run=None, workers=2, micro_batch_size=32,
                low_memory=False, no_pretrained=False)


def test_readonly_paths_and_safe_asset_resolution(tmp_path):
    cfg = config(tmp_path)
    validate_paths(cfg)
    with pytest.raises(ValueError):
        validate_paths({**cfg, "output_dir": str(tmp_path/"data/outputs")})
    with pytest.raises(ValueError):
        validate_paths({**cfg, "output_dir": str(RELEASE_ROOT/"outputs")})
    with pytest.raises(ValueError):
        validate_paths({**cfg, "output_dir": str(tmp_path)})
    root=tmp_path/"assets"
    root.mkdir()
    outside=tmp_path/"secret.txt"
    outside.write_text("fixture")
    with pytest.raises(ValueError):
        contained_file(root,"../secret.txt")
    (root/"link.txt").symlink_to(outside)
    with pytest.raises(ValueError):
        contained_file(root,"link.txt")
    with pytest.raises(ValueError):
        contained_file(root,"missing.pth")


def test_identity_rejects_recipe_drift_and_atomic_json(tmp_path):
    cfg=config(tmp_path)
    bind_run(cfg)
    original=(tmp_path/"run/run_identity.json").read_bytes()
    bind_run(cfg)
    with pytest.raises(ValueError,match="identity changed"):
        bind_run({**cfg, "workers": 3})
    assert (tmp_path/"run/run_identity.json").read_bytes()==original
    path=tmp_path/"atomic.json"
    atomic_json(path,{"valid":1})
    with pytest.raises(ValueError):
        atomic_json(path,{"bad":float("nan")})
    assert json.loads(path.read_text())=={"valid":1}
    assert not list(tmp_path.glob(".atomic.json*"))


@pytest.mark.parametrize("dataset",("core","cap","inshop","aircraft","cub","transfer"))
def test_isolated_cli_prepare_layout(tmp_path,dataset):
    from backend_common import layout_check
    root=tmp_path/"data"
    # Build only synthetic format skeletons, never fake a successful official scan.
    required={
        "core":("品类/上衣超类/", "品类/裤子超类/", "品类/裙子超类/", "属性/领型(Collar_Type)/", "属性/肩袖型/", "属性/袖口型/"),
        "cap":("Img/","Anno_fine/list_attr_cloth.txt",*(f"Anno_fine/{s}{suffix}.txt" for s in ("train","val","test") for suffix in ("","_attr"))),
        "inshop":("Img/","Eval/list_eval_partition.txt","Anno/list_bbox_inshop.txt"),
        "aircraft":("data/images/","data/variants.txt",*(f"data/images_variant_{s}.txt" for s in ("train","val","test"))),
        "cub":("images/","images.txt","image_class_labels.txt","train_test_split.txt","classes.txt")}
    required["transfer"]=required["core"]
    for relative in required[dataset]:
        path=root/relative
        if relative.endswith("/"):
            path.mkdir(parents=True,exist_ok=True)
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text("synthetic layout fixture\n")
    layout_check(dataset,root)
    command=[sys.executable,str(RELEASE_ROOT/"run.py"),"--dataset",dataset,"--data-root",str(root),
             "--output-dir",str(tmp_path/"run"),"--stage","prepare","--device","cpu","--check-only"]
    if dataset=="transfer":
        source=tmp_path/"source"
        source.mkdir()
        (source/"core_transfer_assets.json").write_text("{}")
        command.extend(("--core-root",str(root),"--source-run",str(source)))
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}
    result=subprocess.run(command,capture_output=True,text=True,env=env)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)["layout"]=="ok"
    assert not (tmp_path/"run").exists()


def test_transfer_rejects_training_before_accessing_data():
    result=subprocess.run([sys.executable,str(RELEASE_ROOT/"run.py"),"--dataset","transfer",
                           "--stage","train","--data-root","/nonexistent-data","--output-dir","/nonexistent-output"],
                          capture_output=True,text=True)
    assert result.returncode!=0 and "Transfer never trains" in result.stderr


def test_real_core_prepare_on_synthetic_images_and_no_implicit_training(tmp_path):
    import hashlib
    from PIL import Image
    folders=("品类/上衣超类","品类/裤子超类","品类/裙子超类","属性/领型(Collar_Type)","属性/肩袖型","属性/袖口型")
    data=tmp_path/"data"
    for task,folder in enumerate(folders):
        for cls in range(2):
            path=data/folder/f"synthetic_{cls}"
            path.mkdir(parents=True)
            for image in range(10):
                Image.new("RGB",(8,8),(task*35,cls*80,image*20)).save(path/f"{image}.png")
    def inventory():
        return {str(path.relative_to(data)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in data.rglob("*.png")}
    before=inventory()
    command=[sys.executable,str(RELEASE_ROOT/"run.py"),"--dataset","core","--data-root",str(data),
             "--output-dir",str(tmp_path/"run"),"--workers","0","--device","cpu","--stage","prepare"]
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1"}
    result=subprocess.run(command,capture_output=True,text=True,env=env)
    assert result.returncode==0,result.stderr
    payload=json.loads((tmp_path/"run/manifests/strict_split_seed42.json").read_text())
    records=payload["records"]
    groups={role:{r["content_hash"] for r in records if r["split"]==role} for role in ("train","val","test")}
    assert not (groups["train"]&groups["val"] or groups["train"]&groups["test"] or groups["val"]&groups["test"])
    queries={r["content_hash"] for r in records if r["retrieval_role"]=="query"}
    gallery={r["content_hash"] for r in records if r["retrieval_role"]=="gallery"}
    assert queries and gallery and not queries&gallery
    command[-1]="evaluate"
    result=subprocess.run(command,capture_output=True,text=True,env=env)
    assert result.returncode!=0 and "Required run asset is missing" in result.stderr
    assert not (tmp_path/"run/checkpoints").exists()
    assert before==inventory()


def test_no_external_private_paths_or_experimental_assets():
    forbidden=("/work/", "/home/", "Proto summary", "TTA summary", "OldAdapter")
    for path in RELEASE_ROOT.rglob("*.py"):
        text=path.read_text()
        ast.parse(text)
        if not path.is_relative_to(RELEASE_ROOT/"tests"):
            assert not any(value in text for value in forbidden),path
    assert not [p for p in RELEASE_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in
                (".pt",".pth",".jpg",".png",".npz",".zip",".tar")]


def test_frozen_transfer_components_in_isolated_process():
    result=subprocess.run([sys.executable,str(RELEASE_ROOT/"tools/synthetic_transfer.py")],
                          capture_output=True,text=True,
                          env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1"})
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)["optimizer_constructed"] is False
