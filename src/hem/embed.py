"""Image and text embeddings, cached to disk.

Everything downstream assumes L2-normalized rows, so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np


def class_prompt(label: str) -> str:
    """'honda_civic' -> 'a photo of a honda civic, a type of car.'"""
    return f"a photo of a {label.replace('_', ' ')}, a type of car."


class Embedder(Protocol):
    name: str

    def embed_images(self, paths: list[str]) -> np.ndarray: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


class _ClipImages:
    """Module level so DataLoader workers can pickle it (Windows uses spawn)."""

    def __init__(self, paths: list[str], image_processor):
        self.paths, self.image_processor = paths, image_processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        img = Image.open(self.paths[i]).convert("RGB")
        return self.image_processor(images=img, return_tensors="pt")["pixel_values"][0]


def _features(out):
    """transformers 4.x returns a tensor here; 5.x returns an output object whose
    pooler_output holds the projected embedding. Accept both."""
    return out.pooler_output if hasattr(out, "pooler_output") else out


class ClipEmbedder:
    """CLIP through Hugging Face transformers."""

    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 256, num_workers: int = 4,
                 model=None, processor=None, revision: str | None = None):
        import torch

        self.name = model_name
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.batch_size = batch_size
        self.num_workers = num_workers
        if model is None or processor is None:
            from transformers import CLIPModel, CLIPProcessor

            # Pin the exact weights when the config gives a revision (a Hub commit hash).
            model = CLIPModel.from_pretrained(model_name, revision=revision)
            processor = CLIPProcessor.from_pretrained(model_name, revision=revision)
        self.model = model.to(self.device).eval()
        self.processor = processor

    def embed_images(self, paths: list[str]) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        image_processor = getattr(self.processor, "image_processor", self.processor)
        loader = DataLoader(_ClipImages(paths, image_processor), batch_size=self.batch_size, num_workers=self.num_workers)
        out = []
        with torch.no_grad(), torch.autocast(self.device, enabled=self.device == "cuda"):
            for batch in loader:
                feats = _features(self.model.get_image_features(pixel_values=batch.to(self.device)))
                out.append(feats.float().cpu().numpy())
        return _normalize(np.concatenate(out))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            tok = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
            feats = _features(self.model.get_text_features(**tok))
        return _normalize(feats.float().cpu().numpy())


class EmbeddingStore:
    """Embeddings for a fixed list of ids, looked up by id."""

    def __init__(self, ids: list[str], vectors: np.ndarray):
        assert len(ids) == len(vectors)
        self.ids = list(ids)
        self.vectors = vectors.astype(np.float32)
        self.row = {i: r for r, i in enumerate(self.ids)}

    def __call__(self, ids: list[str]) -> np.ndarray:
        return self.vectors[[self.row[i] for i in ids]]

    def save(self, path: str | Path, meta: dict) -> None:
        path = Path(path)
        np.save(path.with_suffix(".npy"), self.vectors)
        meta = {**meta, "ids_sha256": _ids_hash(self.ids)}
        path.with_suffix(".json").write_text(json.dumps({"meta": meta, "ids": self.ids}))

    @classmethod
    def load(cls, path: str | Path) -> tuple["EmbeddingStore", dict]:
        path = Path(path)
        info = json.loads(path.with_suffix(".json").read_text())
        return cls(info["ids"], np.load(path.with_suffix(".npy"))), info["meta"]


def _ids_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_or_compute(cache_path: str | Path, ids: list[str], paths: list[str], embedder: Embedder) -> EmbeddingStore:
    """Reuse the cache only if the model and the exact id list match."""
    cache_path = Path(cache_path)
    if cache_path.with_suffix(".npy").exists():
        store, meta = EmbeddingStore.load(cache_path)
        if meta.get("model") == embedder.name and meta.get("ids_sha256") == _ids_hash(list(ids)):
            return store
    vecs = embedder.embed_images(list(paths))
    store = EmbeddingStore(list(ids), vecs)
    store.save(cache_path, {"model": embedder.name})
    return store
