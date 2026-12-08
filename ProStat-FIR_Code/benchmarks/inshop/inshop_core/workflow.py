from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch

from .config import ADAPTER_ROOT, Config, PROTOCOL, output_path
from .data import BBOX, PARTITION, Manifest, load_manifest, sha256_file, source_inventory
from .inference import (adapt_from_training_features, extract_features, load_frozen_model,
                        score_matrix_to_memmap)
from .metrics import retrieval_metrics
from .modeling import checkpoint_sha256
from .train_engine import train_model


def _logger() -> logging.Logger:
    path = output_path(ADAPTER_ROOT / 'logs' / f'run_ablation_{time.strftime("%Y%m%d_%H%M%S")}.log')
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f'inshop_workflow_{time.time_ns()}')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.FileHandler(path, encoding='utf8'), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
        logger.addHandler(handler)
    return logger


def _validated_existing(path: Path, manifest: Manifest, cfg: Config, variant: str):
    if not path.is_file():
        return None
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if (payload.get('variant') != variant or payload.get('epoch') != 20
            or payload.get('manifest_hash') != manifest.manifest_hash or payload.get('config_hash') != cfg.hash
            or payload.get('protocol') != PROTOCOL):
        raise ValueError(f'--reuse rejected mismatched {variant} checkpoint')
    if variant == 'proto_cam':
        baseline = ADAPTER_ROOT / 'checkpoints/baseline/seed_42/model_final.pth.tar'
        if not baseline.is_file() or payload.get('source_checkpoint_sha256') != checkpoint_sha256(baseline):
            raise ValueError('Proto source Baseline hash changed')
    return path


def _validated_recovery(path: Path, manifest: Manifest, cfg: Config, variant: str,
                        *, source_checkpoint: Path | None = None) -> bool:
    if not path.is_file():
        return False
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if (payload.get('variant') != variant or payload.get('epoch') != 20
            or payload.get('manifest_hash') != manifest.manifest_hash
            or payload.get('config_hash') != cfg.hash or payload.get('protocol') != PROTOCOL):
        raise ValueError(f'Staged {variant} recovery checkpoint belongs to another protocol')
    if variant == 'proto_cam' and (source_checkpoint is None or
            payload.get('source_checkpoint_sha256') != checkpoint_sha256(source_checkpoint)):
        raise ValueError('Staged Proto recovery source Baseline SHA-256 changed')
    return True


def _publish(staged: list[tuple[Path, Path]]):
    """Best-effort transactional multi-file replacement with rollback."""
    backups = []
    committed = []
    try:
        for source, target in staged:
            target = output_path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            backup = source.parent / f'backup_{len(backups)}'
            if target.exists():
                shutil.copy2(target, backup)
                backups.append((target, backup))
            os.replace(source, target)
            committed.append(target)
    except Exception:
        for target in reversed(committed):
            previous = next((backup for name, backup in backups if name == target), None)
            if previous is not None:
                os.replace(previous, target)
            else:
                target.unlink(missing_ok=True)
        raise


def _csv_payload(results: dict) -> str:
    import io
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['experiment', 'recall_at_1', 'recall_at_5', 'recall_at_10', 'recall_at_20', 'mAP', 'macro_mAP',
                     'upper_body_mAP', 'upper_body_macro_mAP', 'lower_body_mAP', 'lower_body_macro_mAP',
                     'full_body_mAP', 'full_body_macro_mAP'])
    for name, metric in results.items():
        row = [name] + [metric[key] for key in ('recall_at_1','recall_at_5','recall_at_10','recall_at_20','mAP','macro_mAP')]
        for type_name in ('upper_body', 'lower_body', 'full_body'):
            row.extend([metric['per_clothes_type'][type_name][key] for key in ('mAP', 'macro_mAP')])
        writer.writerow(row)
    return stream.getvalue()


def _evaluate_source(variant, checkpoint, manifest, cfg, device, stage, log):
    train_unlabeled = [r.unlabeled() for r in manifest.role('train')]
    query_unlabeled = [r.unlabeled() for r in manifest.role('query')]
    gallery_unlabeled = [r.unlabeled() for r in manifest.role('gallery')]
    test_unlabeled = query_unlabeled + gallery_unlabeled
    log.info('EXTRACT %s on %s: label-free train and whole official query+gallery', variant, device)
    model, head, payload = load_frozen_model(checkpoint, manifest.manifest_hash, cfg, device)
    train_features, train_ids, train_seconds = extract_features(model, train_unlabeled, cfg, device)
    test_features, test_ids, test_seconds = extract_features(model, test_unlabeled, cfg, device)
    if test_ids != [r.sample_id for r in test_unlabeled]:
        raise AssertionError('Unlabeled test feature order changed')
    del model, head
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    log.info('ADAPT %s: train-label-free 128 anchors, single whole-test StatA call', variant)
    refined, state, seconds = adapt_from_training_features(train_features, test_features, cfg, device)
    if len(refined) != len(test_features):
        raise AssertionError('StatA changed test feature count')
    del state, train_features
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    scores_by_experiment = {}
    nq = len(query_unlabeled)
    for experiment, features in ((variant, test_features), (variant+'_stata', refined)):
        score_file = stage / f'{experiment}.score_matrix.tmp'
        scores, digest = score_matrix_to_memmap(features[:nq], features[nq:], score_file, device)
        scores_by_experiment[experiment] = {'scores': scores, 'digest': digest}
        log.info('score_matrix=%s sha256=%s generated_before_evaluator_truth', experiment, digest)
    timings = {'train_extract_seconds': train_seconds, 'test_extract_seconds': test_seconds,
               'stata_seconds': seconds}
    return test_ids, scores_by_experiment, timings


def run(cfg: Config, device: torch.device, *, reuse: bool = False,
        devices: tuple[torch.device, torch.device, torch.device, torch.device] | None = None) -> Path:
    if cfg.seed != 42:
        raise ValueError('The pre-registered In-Shop experiment only uses seed 42')
    log = _logger()
    manifest = load_manifest()
    log.info('official_manifest=%s source=%s audit=%s config=%s', manifest.manifest_hash,
             manifest.source_hashes, manifest.audit, cfg.hash)
    before = source_inventory(manifest)
    runtime = output_path(ADAPTER_ROOT / 'runtime')
    runtime.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='ablation_seed42_', dir=runtime))
    baseline_recovery = runtime / 'recovery_baseline_seed42.pth.tar'
    proto_recovery = runtime / 'recovery_proto_cam_seed42.pth.tar'
    try:
        baseline_target = ADAPTER_ROOT / 'checkpoints/baseline/seed_42/model_final.pth.tar'
        proto_target = ADAPTER_ROOT / 'checkpoints/proto_cam/seed_42/model_final.pth.tar'
        baseline_stage = stage / 'baseline.pth.tar'
        proto_stage = stage / 'proto_cam.pth.tar'
        if reuse:
            baseline_checkpoint = _validated_existing(baseline_target, manifest, cfg, 'baseline')
            proto_checkpoint = _validated_existing(proto_target, manifest, cfg, 'proto_cam')
            if baseline_checkpoint is None or proto_checkpoint is None:
                raise ValueError('--reuse requires both valid completed checkpoints')
        else:
            if _validated_recovery(baseline_recovery, manifest, cfg, 'baseline'):
                shutil.copy2(baseline_recovery, baseline_stage)
                baseline_checkpoint = baseline_stage
                log.info('RECOVER complete strict Baseline checkpoint sha256=%s', checkpoint_sha256(baseline_stage))
            else:
                log.info('TRAIN baseline: 20 epochs from ImageNet initialization')
                baseline_checkpoint = train_model(manifest, cfg, devices[0] if devices else device,
                                                  variant='baseline', stage_path=baseline_stage)
                shutil.copy2(baseline_checkpoint, baseline_recovery)
            if _validated_recovery(proto_recovery, manifest, cfg, 'proto_cam', source_checkpoint=baseline_stage):
                shutil.copy2(proto_recovery, proto_stage)
                proto_checkpoint = proto_stage
                log.info('RECOVER complete strict Proto checkpoint sha256=%s', checkpoint_sha256(proto_stage))
            else:
                log.info('TRAIN Proto-CAM: 20 additional epochs from complete Baseline state')
                proto_checkpoint = train_model(manifest, cfg, devices[1] if devices else device,
                                               variant='proto_cam', stage_path=proto_stage,
                                               baseline_path=baseline_checkpoint)
                shutil.copy2(proto_checkpoint, proto_recovery)
        all_ids = {}
        score_artifacts = {}
        timings = {}
        query_unlabeled = [r.unlabeled() for r in manifest.role('query')]
        gallery_unlabeled = [r.unlabeled() for r in manifest.role('gallery')]
        if devices:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = {'baseline': pool.submit(_evaluate_source, 'baseline', baseline_checkpoint,
                                                manifest, cfg, devices[2], stage, log),
                        'proto_cam': pool.submit(_evaluate_source, 'proto_cam', proto_checkpoint,
                                                 manifest, cfg, devices[3], stage, log)}
                for variant, future in jobs.items():
                    ids, artifacts, timing = future.result()
                    all_ids[variant] = ids
                    score_artifacts.update(artifacts)
                    timings[variant] = timing
        else:
            for variant, checkpoint in (('baseline', baseline_checkpoint), ('proto_cam', proto_checkpoint)):
                ids, artifacts, timing = _evaluate_source(variant, checkpoint, manifest, cfg, device, stage, log)
                all_ids[variant] = ids
                score_artifacts.update(artifacts)
                timings[variant] = timing
        # True test item IDs and clothes types enter only now, after all four
        # embedding-based matrices have been generated and SHA-256 hashed.
        truth = manifest.truth_by_id()
        query_ids = all_ids['baseline'][:len(query_unlabeled)]
        gallery_ids = all_ids['baseline'][len(query_unlabeled):]
        if set(query_ids) & set(gallery_ids):
            raise ValueError('Official query/gallery sample IDs overlap')
        query_items = [truth[s].item_id for s in query_ids]
        gallery_items = [truth[s].item_id for s in gallery_ids]
        query_types = [truth[s].clothes_type for s in query_ids]
        results = {}
        for experiment in ('baseline', 'proto_cam', 'baseline_stata', 'proto_cam_stata'):
            results[experiment] = retrieval_metrics(score_artifacts[experiment]['scores'],
                                                      query_items, gallery_items, query_types)
            log.info('METRICS %s: %s', experiment, results[experiment])
        if results['baseline_stata'] == results['baseline'] and cfg.rho != 0:
            log.warning('Baseline StatA used nonzero rho but retrieval did not change; report identity-like outcome')
        if results['proto_cam_stata'] == results['proto_cam'] and cfg.rho != 0:
            log.warning('Proto StatA used nonzero rho but retrieval did not change; report identity-like outcome')
        after = source_inventory(manifest)
        if before != after:
            raise ValueError('Source dataset changed during the experiment')
        if (sha256_file(PARTITION) != manifest.source_hashes['partition']
                or sha256_file(BBOX) != manifest.source_hashes['clothes_type']):
            raise ValueError('Official annotation files changed during the experiment')
        log.info('dataset_zero_writes confirmed images_sha256=%s; training/test timing=%s', after, timings)
        summary_stage = stage / 'MCL-FIR-summary.json'
        summary_stage.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        seed_stage = stage / 'seed_42_summary.json'
        seed_stage.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        csv_stage = stage / 'metrics.csv'
        csv_stage.write_text(_csv_payload(results))
        audit_stage = stage / 'duplicate_content_audit.json'
        audit_stage.write_text(json.dumps(manifest.audit, ensure_ascii=False, indent=2))
        staged = [(summary_stage, ADAPTER_ROOT / 'results/MCL-FIR-summary.json'),
                  (seed_stage, ADAPTER_ROOT / 'results/seed_42/summary.json'),
                  (csv_stage, ADAPTER_ROOT / 'results/seed_42/metrics.csv'),
                  (audit_stage, ADAPTER_ROOT / 'results/seed_42/duplicate_content_audit.json')]
        if not reuse:
            staged = [(baseline_stage, baseline_target), (proto_stage, proto_target)] + staged
        for artifact in score_artifacts.values():
            artifact['scores'].flush()
        score_artifacts.clear()
        _publish(staged)
        if not reuse:
            baseline_recovery.unlink(missing_ok=True)
            proto_recovery.unlink(missing_ok=True)
        log.info('PUBLISHED four-way official In-Shop metrics: %s', ADAPTER_ROOT / 'results/MCL-FIR-summary.json')
        return ADAPTER_ROOT / 'results/MCL-FIR-summary.json'
    finally:
        if stage.is_relative_to(runtime) and stage.name.startswith('ablation_seed42_'):
            shutil.rmtree(stage, ignore_errors=True)
