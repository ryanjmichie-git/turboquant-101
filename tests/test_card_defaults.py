import argparse
import sys
import types

import pytest

from conftest import ROOT

import niah.backends as backends

sys.path.insert(0, str(ROOT / "scripts"))
import benchmark  # noqa: E402

NORMAL_CACHE_TOKENS = 12736


def test_cli_limit_fits_the_normal_cache():
    ap = argparse.ArgumentParser()
    backends.add_backend_args(ap)
    assert ap.parse_args([]).max_model_len == 12288 <= NORMAL_CACHE_TOKENS


def test_backend_limit_fits_the_normal_cache(monkeypatch):
    seen = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def get_tokenizer(self):
            return None

    mod = types.ModuleType("vllm")
    mod.LLM = FakeLLM
    mod.SamplingParams = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", mod)
    backends.VLLMBackend()
    assert seen["max_model_len"] == 12288


def test_plain_benchmark_command_fits_every_card(monkeypatch):
    seen = {}
    monkeypatch.setattr(benchmark, "run", lambda args: seen.update(vars(args)) or 0)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--backend", "vllm"])
    with pytest.raises(SystemExit):
        benchmark.main()
    assert seen["contexts"] == [8192]
    assert seen["max_model_len"] == 12288
    assert seen["gpu_mem_util"] is None


def test_mac_benchmark_keeps_both_contexts(monkeypatch):
    seen = {}
    monkeypatch.setattr(benchmark, "run", lambda args: seen.update(vars(args)) or 0)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--backend", "llamacpp"])
    with pytest.raises(SystemExit):
        benchmark.main()
    assert seen["contexts"] == [8192, 16384]
