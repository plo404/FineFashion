from __future__ import annotations

import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import InferenceDataset, UnlabeledRecord
from .modeling import embed_batch, generic_text_features, model_and_head
from .stata import OpenSetStatATTA, unlabeled_training_anchors


def load_frozen_model(checkpoint: Path, manifest_hash: str, cfg: Config, device: torch.device):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (payload.get('manifest_hash') != manifest_hash or payload.get('config_hash') != cfg.hash
            or payload.get('epoch') != 20 or payload.get('variant') not in ('baseline', 'proto_cam')):
        raise ValueError('Checkpoint protocol does not match official In-Shop experiment')
    model, head, weighting = model_and_head(len(payload['train_items']), pretrained=False)
    model.load_state_dict(payload['model'], strict=True)
    head.load_state_dict(payload['head'], strict=True)
    weighting.load_state_dict(payload['weighting'], strict=True)
    model = model.to(device).eval()
    head = head.to(device).eval()
    return model, head, payload


@torch.inference_mode()
def extract_features(model, records: list[UnlabeledRecord], cfg: Config,
                     device: torch.device, *, batch_size: int = 64):
    if any(not isinstance(record, UnlabeledRecord) for record in records):
        raise TypeError('Feature extraction accepts only label-free UnlabeledRecord')
    loader = DataLoader(InferenceDataset(records), batch_size=batch_size, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=device.type == 'cuda')
    text = generic_text_features(device)
    chunks = []
    sample_ids = []
    start = time.monotonic()
    model.eval()
    for images, ids in loader:
        chunks.append(embed_batch(model, images.to(device, non_blocking=True), text).cpu())
        sample_ids.extend(ids)
    features = torch.cat(chunks)
    if not bool(torch.isfinite(features).all()):
        raise FloatingPointError('Feature extraction produced NaN or Infinity')
    return features, sample_ids, time.monotonic()-start


def adapt_from_training_features(train_features: torch.Tensor, test_features: torch.Tensor,
                                 cfg: Config, device: torch.device, *, rho: float | None = None):
    anchors, covariance = unlabeled_training_anchors(train_features.to(device), cfg)
    adapter = OpenSetStatATTA(cfg)
    began = time.monotonic()
    state = adapter.adapt(features=test_features.to(device), initial_anchors=anchors,
                          initial_covariance=covariance, rho=rho)
    if adapter.call_count != 1:
        raise AssertionError('Whole-batch open-set StatA must run exactly once')
    return state.refined_features.cpu(), state, time.monotonic()-began


def score_matrix_to_memmap(query: torch.Tensor, gallery: torch.Tensor, path: Path,
                           device: torch.device, *, query_batch: int = 256) -> tuple[np.memmap, str]:
    if query.shape[1] != gallery.shape[1]:
        raise ValueError('Feature dimensions differ')
    scores = np.memmap(path, mode='w+', dtype='<f4', shape=(len(query), len(gallery)))
    gallery_device = gallery.to(device).float().T.contiguous()
    digest = hashlib.sha256()
    for begin in range(0, len(query), query_batch):
        end = min(begin+query_batch, len(query))
        chunk = (query[begin:end].to(device).float() @ gallery_device).cpu().numpy().astype('<f4', copy=False)
        scores[begin:end] = chunk
        digest.update(chunk.tobytes(order='C'))
    scores.flush()
    return scores, digest.hexdigest()
