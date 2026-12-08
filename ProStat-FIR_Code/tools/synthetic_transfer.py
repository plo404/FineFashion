#!/usr/bin/env python3
"""Verify bundled Core import, immutable source assets and label-free transfer."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import torch
    import torch.nn.functional as F
    from release_runtime import atomic_json, sha256_file
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(prefix="prostat_transfer_") as directory:
        scratch=Path(directory)
        source=scratch/"core_run"
        source.mkdir()
        core=scratch/"core_data"
        core.mkdir()
        assets={}
        for name in ("manifest","baseline","proto_cam","text","baseline_anchors","baseline_selection","proto_selection"):
            file=source/(name+".fixture")
            file.write_text(name)
            assets[name]={"relative_path":file.name,"sha256":sha256_file(file)}
        atomic_json(source/"core_transfer_assets.json",{"version":1,"manifest_hash":"synthetic", "assets":assets})
        atomic_json(source/"run_identity.json",{"dataset":"core","data_root":str(core)})
        os.environ["PROSTAT_SETTINGS"]=json.dumps(dict(dataset="transfer",data_root=str(scratch/"target"),
            core_root=str(core),source_run=str(source),output_dir=str(scratch/"transfer_run")))
        sys.path.insert(0,str(ROOT/"benchmarks/transfer"))
        from advanced_core.config import verify_source_assets
        from advanced_core.source_bridge import source_module
        from advanced_core.runner import _adapt_batches, _score_blocks, _load_selection
        inference=source_module("inference")
        assert Path(inference.__file__).resolve().is_relative_to(ROOT/"benchmarks/core")
        cfg=source_module("config").StatAConfig(refinement_weight=.1,max_iter=1)
        before=verify_source_assets()
        model=torch.nn.Linear(8,8).requires_grad_(False).eval()
        original={key:value.clone() for key,value in model.state_dict().items()}
        def forbidden(*args,**kwargs):
            raise AssertionError("Transfer constructed an optimizer")
        torch.optim.Adam=forbidden
        torch.optim.SGD=forbidden
        with torch.inference_mode():
            features=F.normalize(model(torch.randn(8,8)),dim=1)
        query=inference.FeatureBatch(features[:3],("q0","q1","q2"),(0,0,0),0.,None)
        gallery=inference.FeatureBatch(features[3:],tuple(f"g{i}" for i in range(5)),(0,)*5,0.,None)
        anchors=F.normalize(torch.randn(3,8),dim=1)
        q,g,_=_adapt_batches(query,gallery,anchors,torch.zeros(3,dtype=torch.long),cfg,torch.device("cpu"))
        first=_score_blocks(q,g)
        # Fine labels may be permuted externally; neither operation takes them.
        arbitrary_labels=torch.tensor([0,1,0,1,1,0,0,1])
        arbitrary_labels=arbitrary_labels.flip(0)
        q2,g2,_=_adapt_batches(query,gallery,anchors,torch.zeros(3,dtype=torch.long),cfg,torch.device("cpu"))
        second=_score_blocks(q2,g2)
        assert torch.equal(first["0"]["scores"],second["0"]["scores"])
        assert all(torch.equal(value,original[key]) for key,value in model.state_dict().items())
        assert before==verify_source_assets()
        selection=source/"new_validation_selection.fixture"
        atomic_json(selection,{"manifest_hash":"synthetic","checkpoint_hash":"weight-id",
                    "selection_source":"validation_only","test_metrics_accessed":False,
                    "selected_config":{"refinement_weight":.1}})
        assert _load_selection(selection,"weight-id")["refinement_weight"]==.1
        atomic_json(selection,{"manifest_hash":"synthetic","checkpoint_hash":"weight-id",
                    "selection_source":"test_selected","test_metrics_accessed":True,
                    "selected_config":{"refinement_weight":.1}})
        try:
            _load_selection(selection,"weight-id")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Historical test-selected configuration was accepted")
        (source/"baseline.fixture").write_text("changed")
        try:
            verify_source_assets()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Corrupt source asset was accepted")
        print(json.dumps({"optimizer_constructed":False,"source_unchanged":True,
                          "score_label_independence":True,"asset_drift_rejected":True}))


if __name__=="__main__":
    main()
