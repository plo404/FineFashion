from __future__ import annotations

from collections import defaultdict
import logging
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import Config, PROTOCOL, digest_json, output_path
from .data import Manifest, TripletDataset
from .modeling import (TaskSupervisedContrastive, ProtoCAMHead, checkpoint_sha256,
                       embed_batch, expand_text, generic_text_features, model_and_head)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def logger_for(name: str) -> logging.Logger:
    target = output_path(Path(__file__).resolve().parents[1] / 'logs' /
                         f'train_{name}_seed_42_{time.strftime("%Y%m%d_%H%M%S")}.log')
    target.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f'inshop_{name}_{time.time_ns()}')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.FileHandler(target, encoding='utf8'), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
        logger.addHandler(handler)
    return logger


def _train_prototype_means(model, records, item_index, text, device, cfg):
    from .data import InferenceDataset
    record_lookup = {r.sample_id: r for r in records}
    loader = DataLoader(InferenceDataset([r.unlabeled() for r in records]), batch_size=64,
                        shuffle=False, num_workers=cfg.num_workers, pin_memory=device.type == 'cuda')
    sums = torch.zeros((len(item_index), 128), dtype=torch.float64)
    counts = torch.zeros(len(item_index), dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        for images, ids in loader:
            features = embed_batch(model, images.to(device, non_blocking=True), text).cpu().double()
            for j, sample_id in enumerate(ids):
                class_index = item_index[record_lookup[sample_id].item_id]
                sums[class_index] += features[j]
                counts[class_index] += 1
    if bool((counts == 0).any()):
        raise ValueError('Every training product must have a prototype')
    return F.normalize((sums / counts[:, None]).float(), dim=1)


def train_model(manifest: Manifest, cfg: Config, device: torch.device, *,
                variant: str, stage_path: Path, baseline_path: Path | None = None) -> Path:
    """Train only source item identities; never construct a test-item classifier.

    Baseline starts from ImageNet. Proto loads the complete Baseline model,
    auxiliary linear head and metric weights, then initializes class directions
    from TRAINING item means. Its continuation stage freezes BN running statistics
    while retaining trainable affine parameters. Three views contribute supervised
    contrastive/classification/KD terms within each physical microbatch; gradients
    accumulate over the logical batch. EMA is updated after the optimizer step,
    followed by the existing explicit projection of auxiliary directions.
    """
    if variant not in ('baseline', 'proto_cam'):
        raise ValueError('Unsupported variant')
    seed_all(cfg.seed)
    log = logger_for(variant)
    train_records = manifest.role('train')
    train_items = sorted({r.item_id for r in train_records})
    item_index = {item: i for i, item in enumerate(train_items)}
    text = generic_text_features(device)
    model, head, weighting = model_and_head(len(train_items), pretrained=variant == 'baseline')
    source_hash = None
    if variant == 'proto_cam':
        if baseline_path is None or not baseline_path.is_file():
            raise FileNotFoundError('Proto needs a complete frozen Baseline checkpoint')
        source = torch.load(baseline_path, map_location='cpu', weights_only=False)
        if source.get('variant') != 'baseline' or source.get('epoch') != 20 or source.get('manifest_hash') != manifest.manifest_hash or source.get('config_hash') != cfg.hash:
            raise ValueError('Baseline warm-start checkpoint does not match the strict protocol')
        source_hash = checkpoint_sha256(baseline_path)
        model.load_state_dict(source['model'], strict=True)
        head.load_state_dict(source['head'], strict=True)
        weighting.load_state_dict(source['weighting'], strict=True)
    model.backbonenet.activation_checkpointing = True
    model.to(device)
    head.to(device)
    weighting.to(device)
    auxiliary = None
    if variant == 'proto_cam':
        seed_all(cfg.seed + 501)
        auxiliary = ProtoCAMHead(128, len(train_items), .07, torch.zeros(len(train_items), dtype=torch.long),
                                 torch.arange(len(train_items))).to(device)
        directions = _train_prototype_means(model, train_records, item_index, text, device, cfg)
        with torch.no_grad():
            auxiliary.prototypes.copy_(directions.to(device))
        seed_all(cfg.seed)
        model.train()
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
    contrastive = TaskSupervisedContrastive(cfg.contrastive_temperature).to(device)
    base_rate = cfg.baseline_lr if variant == 'baseline' else cfg.proto_base_lr
    head_rate = cfg.baseline_head_lr if variant == 'baseline' else cfg.proto_head_lr
    groups = [{'params': list(model.parameters()), 'lr': base_rate},
              {'params': list(head.parameters()), 'lr': head_rate},
              {'params': list(weighting.parameters()), 'lr': base_rate}]
    if auxiliary is not None:
        groups.append({'params': list(auxiliary.parameters()), 'lr': cfg.proto_lr})
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=.9)
    stage_path = output_path(stage_path)
    stage_path.parent.mkdir(parents=True, exist_ok=True)
    plan_hashes = []
    log.info('variant=%s manifest=%s config=%s train_images=%d train_items=%d source=%s',
             variant, manifest.manifest_hash, cfg.hash, len(train_records), len(train_items), source_hash)
    for epoch in range(1, cfg.epochs + 1):
        dataset = TripletDataset(train_records, cfg.seed, epoch, item_index, cfg.num_triplets)
        plan_hash = digest_json(dataset.plan)
        plan_hashes.append(plan_hash)
        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=device.type == 'cuda')
        model.train()
        if variant == 'proto_cam':
            for layer in model.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        head.train()
        if auxiliary is not None:
            auxiliary.train()
        meters = defaultdict(float)
        started = time.monotonic()
        for batch_index, (anchor, positive, negative, anchor_aug, positive_aug, negative_aug, labels) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            micro = cfg.micro_batch_size
            triplets = len(anchor)
            for sl in range(0, triplets, micro):
                stop = min(sl + micro, triplets)
                fraction = (stop - sl) / triplets
                a = anchor[sl:stop].to(device, non_blocking=True)
                p = positive[sl:stop].to(device, non_blocking=True)
                negative_batch = negative[sl:stop].to(device, non_blocking=True)
                aa = anchor_aug[sl:stop].to(device, non_blocking=True)
                pa = positive_aug[sl:stop].to(device, non_blocking=True)
                na = negative_aug[sl:stop].to(device, non_blocking=True)
                truth = labels[sl:stop].to(device, non_blocking=True)
                n = stop - sl
                first, second = expand_text(text, n)
                za, student_a, teacher_a = model(a, first, second, augmented_images=aa)
                zp, student_p, teacher_p = model(p, first, second, augmented_images=pa)
                zn, student_n, teacher_n = model(negative_batch, first, second, augmented_images=na)
                z = torch.cat((za, zp, zn), dim=0)
                kd = sum(F.mse_loss(F.normalize(student, dim=1), F.normalize(teacher.detach(), dim=1))
                         for student, teacher in ((student_a, teacher_a), (student_p, teacher_p),
                                                  (student_n, teacher_n)))
                positive_similarity = (za*zp).sum(1)
                negative_similarity = (za*zn).sum(1)
                # Exactly the native normalized-embedding cosine margin-ranking
                # formula used by the Category adapter: max(0,m+Sneg-Spos).
                triplet = F.relu(cfg.margin + negative_similarity - positive_similarity).mean()
                truth_all = torch.cat((truth[:, 0], truth[:, 1], truth[:, 2]))
                supcon = contrastive(z, truth_all)
                class_logits = head(z, torch.zeros(3 * n, device=device, dtype=torch.long))
                cls = F.cross_entropy(class_logits, truth_all, label_smoothing=.1)
                loss = weighting(triplet, supcon) + cfg.kd_weight * kd + cfg.cls_weight * cls
                proto = z.new_zeros(())
                weight = 0.0
                if auxiliary is not None:
                    weight = cfg.proto_weight * min(max(epoch - 1, 0), 4) / 4
                    if weight > 0:
                        proto = F.cross_entropy(auxiliary(z), truth_all, label_smoothing=.1)
                        loss = loss + weight * proto
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'Non-finite {variant} loss at epoch {epoch}, batch {batch_index}')
                (loss * fraction).backward()
                meters['loss'] += float(loss.detach()) * n
                meters['triplet'] += float(triplet.detach()) * n
                meters['supcon'] += float(supcon.detach()) * n
                meters['cls'] += float(cls.detach()) * n
                meters['kd'] += float(kd.detach()) * n
                meters['proto'] += float(proto.detach()) * n
                meters['active_triplet'] += float((cfg.margin + negative_similarity - positive_similarity > 0).float().mean()) * n
            optimizer.step()
            model.update_teacher()
            if auxiliary is not None:
                with torch.no_grad():
                    auxiliary.prototypes.copy_(F.normalize(auxiliary.prototypes, dim=1))
            meters['samples'] += triplets
            if batch_index % 50 == 0:
                log.info('epoch=%02d batch=%03d/%03d loss=%.4f triplet=%.4f supcon=%.4f cls=%.4f proto=%.4f active=%.3f',
                         epoch, batch_index, len(loader), meters['loss']/meters['samples'],
                         meters['triplet']/meters['samples'], meters['supcon']/meters['samples'],
                         meters['cls']/meters['samples'], meters['proto']/meters['samples'],
                         meters['active_triplet']/meters['samples'])
        scheduler.step()
        log.info('epoch=%02d complete seconds=%.1f plan=%s loss=%.4f active=%.3f proto_weight=%.5f',
                 epoch, time.monotonic()-started, plan_hash,
                 meters['loss']/max(meters['samples'],1), meters['active_triplet']/max(meters['samples'],1),
                 cfg.proto_weight * min(max(epoch - 1, 0), 4)/4 if auxiliary else 0)
    payload = {'protocol': PROTOCOL, 'variant': variant, 'epoch': cfg.epochs,
               'extra_training_epochs': cfg.epochs if variant == 'proto_cam' else 0,
               'manifest_hash': manifest.manifest_hash, 'config_hash': cfg.hash,
               'source_checkpoint_sha256': source_hash,
               'train_items': train_items, 'model': {k:v.detach().cpu() for k,v in model.state_dict().items()},
               'head': {k:v.detach().cpu() for k,v in head.state_dict().items()},
               'weighting': {k:v.detach().cpu() for k,v in weighting.state_dict().items()},
               'auxiliary': {k:v.detach().cpu() for k,v in auxiliary.state_dict().items()} if auxiliary else None,
               'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
               'plan_hashes': plan_hashes, 'config': cfg.to_dict(),
               'initialization': 'ImageNet-1K V1' if variant == 'baseline' else 'complete_baseline_state'}
    temporary = stage_path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(stage_path)
    log.info('checkpoint=%s sha256=%s', stage_path, checkpoint_sha256(stage_path))
    return stage_path
