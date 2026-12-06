"""The real CLIP embedder, run against a small random-weight CLIP so no download is needed."""

import numpy as np
import pytest
from PIL import Image

transformers = pytest.importorskip("transformers")


def test_clip_embedder_image_path_shapes_and_norm(tmp_path):
    from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel

    from hem.embed import ClipEmbedder

    cfg = CLIPConfig(
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 1},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 1,
                       "image_size": 32, "patch_size": 8},
        projection_dim=16,
    )
    model = CLIPModel(cfg)
    proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    paths = []
    for i in range(5):
        p = tmp_path / f"{i}.png"
        Image.fromarray((np.random.default_rng(i).random((40, 48, 3)) * 255).astype(np.uint8)).save(p)
        paths.append(str(p))
    emb = ClipEmbedder("tiny-random-clip", device="cpu", batch_size=2, num_workers=0, model=model, processor=proc)
    v = emb.embed_images(paths)
    assert v.shape == (5, 16)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)


def test_features_accepts_tensor_or_output_object():
    import torch

    from hem.embed import _features

    t = torch.ones(2, 3)
    assert _features(t) is t

    class Out:
        pooler_output = t

    assert _features(Out()) is t


def test_clip_image_dataset_pickles_for_spawned_workers():
    import pickle

    from transformers import CLIPImageProcessor

    from hem.embed import _ClipImages

    ds = _ClipImages(["a.png"], CLIPImageProcessor())
    assert len(pickle.loads(pickle.dumps(ds))) == 1
