#!/usr/bin/env python3
"""Offline CPU checks of real backend components; no epochs or dataset inference."""
from __future__ import annotations
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_backend(name):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(prefix="prostat_synthetic_") as directory:
        cfg = {"dataset": name, "data_root": directory + "/data", "output_dir": directory + "/run"}
        os.environ["PROSTAT_SETTINGS"] = json.dumps(cfg)
        sys.path.insert(0, str(ROOT / "benchmarks" / name))
        if name == "inshop":
            from inshop_core.modeling import model_and_head
            # In-Shop's dependency resolves to this release's CAP code.
            model, _, weighting = model_and_head(4, pretrained=False)
            model.backbonenet.activation_checkpointing = True
            models = importlib.import_module("advanced_core.models")
        else:
            models = importlib.import_module("advanced_core.models")
            model = models.build_embedding_model(128, .99, pretrained=False)
            weighting = models.AutomaticWeightedLoss(2)
        proto = importlib.import_module("advanced_core.proto_cam").ProtoCAMHead
        assert Path(models.__file__).resolve().is_relative_to(ROOT)
        # Import the actual pipeline, not only a stand-in network.
        for module in ("data", "inference", "train_engine"):
            importlib.import_module(("inshop_core." if name == "inshop" else "advanced_core.") + module)
        if name in ("core", "aircraft", "cub"):
            importlib.import_module("protocol")
            if name == "core":
                # A best-validation snapshot alone must not masquerade as a
                # completed 20-epoch run after a power loss or interruption.
                from types import SimpleNamespace
                import protocol
                from advanced_core.config import TrainConfig
                config = TrainConfig()
                path = Path(directory) / "model_best.pth.tar"
                snapshot = {"epoch": 7, "variant": "baseline", "manifest_hash": "fixture",
                            "train_config": config.to_dict(), "training_protocol_hash": "fixture"}
                torch.save(snapshot, path)
                torch.save({**snapshot, "epoch": 19, "best_epoch": 7}, path.with_name("checkpoint.pth.tar"))
                try:
                    protocol._require_completed_training(path, SimpleNamespace(manifest_hash="fixture"), config)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Interrupted best snapshot was accepted as completed training")
                torch.save({**snapshot, "epoch": 20, "best_epoch": 7}, path.with_name("checkpoint.pth.tar"))
                protocol._require_completed_training(path, SimpleNamespace(manifest_hash="fixture"), config)
        elif name == "cap":
            importlib.import_module("advanced_core.experiment")
            from advanced_core.config import TASKS
            assert len(TASKS) == 6

        size = 448 if name in ("aircraft", "cub") else 224
        model.train()
        images = torch.randn(2, 3, size, size)
        texts = torch.randn(2, 512)
        z, student, teacher = model(images, texts, texts, augmented_images=images.flip(-1))
        assert z.shape == (2, 128) and not teacher.requires_grad
        torch.testing.assert_close(z.norm(dim=1), torch.ones(2), atol=2e-5, rtol=0)
        mapping = torch.tensor([0, 0, 1, 1])
        head = proto(128, 4, temperature=.1, class_to_task=mapping)
        tasks, targets = torch.tensor([0, 1]), torch.tensor([0, 2])
        # Task-local smoothing avoids allocating probability mass to masked classes.
        logits = head(z, tasks)
        positive = -F.log_softmax(logits, 1)[torch.arange(2), targets].mean()
        assert bool((head(z, tasks).argmax(1) // 2 == tasks).all())
        loss = weighting(positive, (z[0] - z[1]).square().mean())
        loss = loss + 1e-4 * F.mse_loss(student, teacher.detach())
        loss.backward()
        assert torch.isfinite(loss)
        assert head.prototypes.grad is not None and head.prototypes.grad.abs().sum() > 0
        assert model.conv1.weight.grad is not None and model.conv1.weight.grad.abs().sum() > 0
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        with torch.no_grad():
            # One synthetic update tests the real parameter path, not a training epoch.
            model.conv1.weight.add_(model.conv1.weight.grad, alpha=-1e-4)
        model.update_teacher()
        model.eval()
        with torch.no_grad():
            inference = model(images, texts, texts, inference=True)
        assert inference.shape == (2, 128) and torch.isfinite(inference).all()

        # Verify both weighting conventions without substituting one for the other.
        first, second = torch.tensor(1.2), torch.tensor(.7)
        result = weighting(first, second)
        parameters = weighting.params
        expected = sum(torch.exp(s) * value / 2 + s for s, value in zip(parameters, (first, second))) if name in ("core", "aircraft") else sum(
            torch.exp(-s.clamp(-5, 5)) * value + s.clamp(-5, 5) for s, value in zip(parameters, (first, second)))
        torch.testing.assert_close(result, expected)
        del model
        check_stata(name)
        print(json.dumps({"backend": name, "input_size": size, "forward_backward": "passed",
                          "task_mask": "passed", "weighting": "passed", "stata": "passed"}))


def check_stata(name):
    import inspect
    import torch
    import torch.nn.functional as F
    features = F.normalize(torch.randn(10, 8), dim=1)
    anchors = F.normalize(torch.randn(4, 8), dim=1)
    source = (features @ anchors.T / .1).softmax(1)
    covariance = torch.ones_like(anchors) * .1
    if name == "inshop":
        from dataclasses import replace
        from inshop_core.config import Config
        from inshop_core.stata import OpenSetStatATTA, unlabeled_training_anchors
        cfg = replace(Config(), stata_anchors=4, stata_outer_iter=1, stata_inner_iter=1)
        training = F.normalize(torch.randn(30, 8), dim=1)
        anchors, covariance = unlabeled_training_anchors(training, cfg)
        state = OpenSetStatATTA(cfg).adapt(features=features, initial_anchors=anchors,
                                          initial_covariance=covariance, rho=0)
        assert torch.equal(state.refined_features, features)
        method = OpenSetStatATTA(cfg).adapt
    elif name in ("core", "aircraft"):
        from advanced_core.config import StatAConfig
        from advanced_core.stata_tta import StatATTA
        method = StatATTA(StatAConfig(max_iter=1, refinement_weight=0)).adapt
        state = method(features, anchors, torch.zeros(10, dtype=torch.long), torch.zeros(4, dtype=torch.long))
        assert torch.equal(state.refined_features, features)
    else:
        from advanced_core.config import StatAConfig
        from advanced_core.stata_tta import StatATTA
        method = StatATTA(StatAConfig(max_iter=1, inner_iter=1)).adapt
        if name == "cub":
            state = method(features, source, anchors, initial_covariance=covariance)
            from advanced_core.inference import refine_features
            output = refine_features(features, source, state, anchors, rho=0)
        else:
            # CAP's StatA API additionally requires known task IDs for each row/anchor.
            state = method(features, source, anchors, torch.zeros(10, dtype=torch.long),
                           torch.zeros(4, dtype=torch.long), initial_covariance=covariance)
            from advanced_core.inference import refine_statistical_features
            output = refine_statistical_features(features, source, state, anchors, [0]*10, [0.]*6)
        assert torch.equal(output, features)
    assert not {"labels", "targets", "item_ids", "class_ids"}.intersection(inspect.signature(method).parameters)
    assert torch.isfinite(state.posteriors).all() and torch.isfinite(state.covariance).all()
    torch.testing.assert_close(state.posteriors.sum(1), torch.ones(10), atol=1e-5, rtol=0)
    assert bool((state.covariance > 0).all())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--backend", choices=("core", "cap", "inshop", "aircraft", "cub"))
    args = parser.parse_args()
    if args.all:
        for name in ("core", "cap", "inshop", "aircraft", "cub"):
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--backend", name],
                           cwd=ROOT, env=env, check=True)
    elif args.backend:
        check_backend(args.backend)
    else:
        parser.error("Choose --all or --backend.")


if __name__ == "__main__":
    main()
