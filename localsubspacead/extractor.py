"""A frozen Hugging Face ViT's hidden states as patch tokens, with an optional on-disk
feature cache."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import Tensor, nn


class HFViTExtractor(nn.Module):
    """Patch tokens ``(B, h*w, C)`` of a frozen Hugging Face ViT (e.g. DINOv2, DINOv3).

    Args:
        model_tag: Hub name, e.g. ``"facebook/dinov2-with-registers-giant"``.
        hidden_states: Hidden states to read: 0 is the patch embedding, i the output of
            block i. The blocks after the last one are dropped.
        combine: ``"mean"`` averages the states (C = width); ``"concat"`` stacks them
            along the channels in the order listed (C = len(hidden_states) * width).
        cache_dir: On-disk cache, one file per image keyed by its content, under a
            subdirectory named by the settings above; support (training) features go to
            its ``support/`` subdirectory. Defaults to ``$LOCALSUBSPACEAD_FEATURE_CACHE``;
            None and unset disable it.

    CLS and register tokens are dropped. ``num_states`` and ``state_width`` describe the
    channel layout for ``combine="concat"``.
    """

    def __init__(
        self,
        model_tag: str,
        hidden_states: list[int],
        combine: str = "mean",
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        if combine not in ("mean", "concat"):
            raise ValueError(f"combine must be 'mean' or 'concat', got {combine!r}")
        self.model_tag = model_tag
        self.hidden_states = list(hidden_states)
        self.combine = combine
        self.backbone = AutoModel.from_pretrained(model_tag)
        self.backbone.requires_grad_(False)
        # DINOv2 keeps its blocks in .encoder, DINOv3 in .model
        encoder = self.backbone.encoder if hasattr(self.backbone, "encoder") else self.backbone.model
        encoder.layer = encoder.layer[: max(self.hidden_states)]
        config = self.backbone.config
        self.patch_size = config.patch_size
        self.num_prefix_tokens = 1 + getattr(config, "num_register_tokens", 0)
        self.num_states = len(self.hidden_states) if combine == "concat" else 1
        self.state_width = config.hidden_size

        cache_dir = cache_dir or os.environ.get("LOCALSUBSPACEAD_FEATURE_CACHE")
        self.cache_dir = None
        if cache_dir:
            settings = {
                "model_tag": model_tag,
                "hidden_states": self.hidden_states,
                "combine": combine,
            }
            text = json.dumps(settings, sort_keys=True)
            self.cache_dir = Path(cache_dir) / hashlib.sha256(text.encode()).hexdigest()[:12]
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / "settings.json").write_text(text)

    def train(self, mode: bool = True) -> HFViTExtractor:
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def embed(self, images: Tensor) -> Tensor:
        """``(B, h*w, C)`` features, without the cache."""
        outputs = self.backbone(pixel_values=images, output_hidden_states=True)
        features = torch.stack([outputs.hidden_states[i] for i in self.hidden_states], dim=1)
        features = features[:, :, self.num_prefix_tokens :].float()
        if self.combine == "concat":
            return features.permute(0, 2, 1, 3).flatten(2)
        return features.mean(dim=1)

    def forward(self, images: Tensor) -> Tensor:
        if self.cache_dir is None:
            return self.embed(images)
        keys = [hashlib.blake2b(x.cpu().numpy().tobytes()).digest() for x in images]
        found = [self._load(key) for key in keys]
        missing = [i for i, value in enumerate(found) if value is None]
        if missing:
            # Cloned so each cached tensor owns its storage rather than viewing the batch's
            computed = [value.clone() for value in self.embed(images[missing]).cpu()]
            for i, value in zip(missing, computed):
                found[i] = value
                self._store(keys[i], value)
        return torch.stack(found).to(images.device)

    def _path(self, key: bytes) -> Path:
        directory = self.cache_dir / "support" if self.training else self.cache_dir
        return directory / f"{key.hex()}.pt"

    def _load(self, key: bytes) -> Tensor | None:
        path = self._path(key)
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        return None

    def _store(self, key: bytes, value: Tensor) -> None:
        # Written then renamed, so a reader in another process never sees half a file
        path = self._path(key)
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(value, tmp)
        os.replace(tmp, path)
