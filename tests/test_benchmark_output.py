import argparse
import json
import sys
import types

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import benchmark  # noqa: E402

LONG_REPLY = "The code is DYNAMO-1572. " * 10


class SlowBackend:
    def describe(self):
        return "fake"

    def count_tokens(self, text):
        return len(text) // 4

    def generate(self, prompt):
        return types.SimpleNamespace(text=LONG_REPLY, gen_tokens=9, seconds=36.0)

    def decode_speed(self, a, b):
        return None

    def close(self):
        pass


def test_run_keeps_the_whole_reply_and_shows_a_slow_rate(monkeypatch, tmp_path, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("filler")
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    monkeypatch.setattr(benchmark, "CORPUS", corpus)
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(benchmark, "build_backend", lambda args: SlowBackend())
    monkeypatch.setattr(benchmark, "build_prompt", lambda *a, **k: "prompt")
    args = argparse.Namespace(backend="llamacpp", label="slow", cache_dtype=None,
                              needles=1, depths=[50], contexts=[8192], reps=1)
    assert benchmark.run(args) == 0
    saved = json.loads((tmp_path / "results" / "slow.json").read_text())
    assert saved["trials"][0]["response"] == LONG_REPLY.strip()
    assert "median e2e 0.25 tok/s" in capsys.readouterr().out


def test_report_shows_a_rate_under_one_token_per_second(monkeypatch, tmp_path, capsys):
    (tmp_path / "slow.json").write_text(json.dumps({
        "label": "slow", "decode_probe": {},
        "trials": [{"context_tokens": 8192, "hit": True, "gen_tokens": 9, "seconds": 36.0}],
    }))
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    assert benchmark.report() == 0
    row = [line for line in capsys.readouterr().out.splitlines() if line.startswith("slow")][0]
    assert row.split()[-1] == "0.25"
