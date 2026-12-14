from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from .config import ADAPTER_ROOT, CATEGORY_CORE, PROMPTS, output_path

if str(CATEGORY_CORE) not in sys.path:
    sys.path.insert(0, str(CATEGORY_CORE))

from advanced_core.models import (  # noqa: E402
    AutomaticWeightedLoss, TaskMaskedLinearHead, TaskSupervisedContrastive,
    build_embedding_model,
)
from advanced_core.proto_cam import ProtoCAMHead  # noqa: E402


def model_and_head(num_items: int, *, pretrained: bool):
    model = build_embedding_model(128, 0.99, pretrained=pretrained)
    mapping = torch.zeros(num_items, dtype=torch.long)
    head = TaskMaskedLinearHead(128, num_items, mapping, 0.07)
    weighting = AutomaticWeightedLoss(2)
    return model, head, weighting


def generic_text_features(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cache = output_path(ADAPTER_ROOT / 'artifacts/clothing_item_clip_text.pt')
    if cache.is_file():
        payload = torch.load(cache, map_location='cpu', weights_only=False)
        if tuple(payload['prompts']) != PROMPTS or payload['features'].shape != (2, 512):
            raise ValueError('The generic clothing-item text cache is incompatible')
        return tuple(value.to(device).float() for value in payload['features'])
    from transformers import CLIPModel, CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch16')
    text_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').to(device).eval()
    vectors = []
    with torch.inference_mode():
        for prompt in PROMPTS:
            tokenized = tokenizer([prompt], padding='max_length', truncation=True, return_tensors='pt')
            vectors.append(text_model.get_text_features(**{k: v.to(device) for k, v in tokenized.items()}).squeeze(0).cpu())
    features = torch.stack(vectors)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix('.pt.tmp')
    torch.save({'prompts': PROMPTS, 'features': features, 'source': 'openai/clip-vit-base-patch16'}, temporary)
    temporary.replace(cache)
    del text_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return tuple(value.to(device).float() for value in features)


def expand_text(text: tuple[torch.Tensor, torch.Tensor], count: int) -> tuple[torch.Tensor, torch.Tensor]:
    return text[0].unsqueeze(0).expand(count, -1), text[1].unsqueeze(0).expand(count, -1)


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def embed_batch(model, images: torch.Tensor, text: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Broadcast two frozen [512] conditions; map [N,3,224,224] to unit [N,128]."""
    first, second = expand_text(text, len(images))
    return model(images, first, second, inference=True)


def normalized_proto(embedding: torch.Tensor, prototypes: torch.Tensor, temperature: float = .07):
    return F.normalize(embedding, dim=1) @ F.normalize(prototypes, dim=1).T / temperature
