"""Model-independent compatibility checks for the experimental runtime."""
import numpy as np
import pyopenjtalk
import torch
from style_bert_vits2.tts_model import TTSModel
from style_bert_vits2.voice import adjust_voice


def test_numpy_torch_bridge():
    x = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(torch.from_numpy(x).numpy(), x)


def test_japanese_frontend():
    features = pyopenjtalk.run_frontend("こんにちは。")
    assert features
    assert pyopenjtalk.make_label(features)


def test_pitch_adjustment():
    fs = 44100
    t = np.arange(fs, dtype=np.float64) / fs
    signal = sum(0.1 / k * np.sin(2 * np.pi * 180 * k * t) for k in range(1, 8))
    sr, audio = adjust_voice(fs, signal, pitch_scale=1.1, intonation_scale=1.0)
    assert sr == fs
    assert audio.size > 0
    assert np.isfinite(audio).all()
    assert np.max(np.abs(audio)) > 0


def test_model_api():
    assert callable(TTSModel.infer)


def test_colab_dependency_versions():
    from importlib.metadata import version
    from packaging.version import Version

    assert Version(version("transformers")) >= Version("5")
    assert Version("1.32") <= Version(version("huggingface-hub")) < Version("2")
    assert Version(version("nltk")) >= Version("3.9")


def test_english_nltk_tagger():
    from style_bert_vits2.nlp.english.g2p import _get_g2p

    assert _get_g2p()("Hello world.")
