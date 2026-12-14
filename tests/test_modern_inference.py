"""Opt-in integration test: downloads the upstream default Japanese model."""
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SBV2_TEST_DOWNLOAD") != "1",
    reason="Set SBV2_TEST_DOWNLOAD=1 to download the public test models.",
)


def test_japanese_inference(tmp_path):
    import torch
    from huggingface_hub import hf_hub_download
    from scipy.io import wavfile
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.nlp import bert_models
    from style_bert_vits2.tts_model import TTSModel

    device = os.environ.get("SBV2_TEST_DEVICE", "cpu")
    if device == "cuda":
        assert torch.cuda.is_available()
    repo = "litagin/sbv2_amitaro"
    paths = {
        name: Path(hf_hub_download(repo, "amitaro/" + name))
        for name in ("config.json", "style_vectors.npy", "amitaro.safetensors")
    }
    bert_id = "ku-nlp/deberta-v2-large-japanese-char-wwm"
    bert_models.load_model(Languages.JP, bert_id)
    bert_models.load_tokenizer(Languages.JP, bert_id)
    model = TTSModel(
        model_path=paths["amitaro.safetensors"],
        config_path=paths["config.json"],
        style_vec_path=paths["style_vectors.npy"],
        device=device,
    )
    text = "こんにちは。今日は音声合成の実験です。"
    for pitch, length in ((1.0, 1.0), (1.1, 1.2)):
        sr, audio = model.infer(
            text=text, language=Languages.JP, pitch_scale=pitch, length=length
        )
        assert sr > 0 and audio.size > 0
        assert np.isfinite(audio).all() and np.any(audio != 0)
        wavfile.write(tmp_path / f"pitch_{pitch}.wav", sr, audio)
