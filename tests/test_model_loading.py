"""Pickled models load onto the CPU when CUDA is unavailable."""

import pickle

import torch

from mosaic import model_loading


def _pickled_model(tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(torch.nn.Linear(3, 2)))
    return path


def _spy_on_torch_load(monkeypatch):
    calls = []
    real_load = torch.load

    def spy(*args, **kwargs):
        calls.append(kwargs.get("map_location"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    return calls


def test_without_cuda_tensors_are_mapped_to_the_cpu(tmp_path, monkeypatch):
    path = _pickled_model(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = _spy_on_torch_load(monkeypatch)
    original = torch.storage._load_from_bytes

    model = model_loading.load_pickled_model(path)

    assert isinstance(model, torch.nn.Linear)
    assert calls and set(calls) == {"cpu"}
    assert torch.storage._load_from_bytes is original  # restored


def test_with_cuda_loading_is_unchanged(tmp_path, monkeypatch):
    path = _pickled_model(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = _spy_on_torch_load(monkeypatch)

    model_loading.load_pickled_model(path)

    assert calls and set(calls) == {None}


def test_storage_loader_is_restored_after_a_failed_load(tmp_path, monkeypatch):
    path = tmp_path / "broken.pkl"
    path.write_bytes(b"not a pickle")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original = torch.storage._load_from_bytes
    try:
        model_loading.load_pickled_model(path)
    except Exception:  # pylint: disable=broad-except
        pass
    assert torch.storage._load_from_bytes is original
