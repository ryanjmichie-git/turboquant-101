import importlib.util
import sys
import types

import niah
from conftest import ROOT

spec = importlib.util.spec_from_file_location(
    "hide_needle", ROOT / "scripts" / "hide_needle.py")
hn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hn)

REFUSAL = (
    "ValueError: To serve at least one request with the model's max seq len "
    "(27288), (3.75 GiB KV cache is needed, which is larger than the "
    "available KV cache memory (1.75 GiB). Based on the available memory, "
    "the estimated maximum model length is 12736. Try increasing "
    "`gpu_memory_utilization` (which also controls CPU memory on the CPU "
    "backend) or decreasing `max_model_len` when initializing the engine.\n"
)
NO_FIT_LOG = "NEED 25120\n" + REFUSAL
REFUSED_BUT_FITS_LOG = "NEED 11120\n" + REFUSAL
CRASH_LOG = (
    "NEED 10128\n"
    "Traceback (most recent call last):\n  ...\n"
    "OSError: Could not load this library: libtorchcodec_image.so\n"
)


class FakeTokenizer:
    @classmethod
    def from_pretrained(cls, model):
        return cls()

    def encode(self, text):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)

    def apply_chat_template(self, messages, **_):
        return "<user> " + messages[0]["content"] + " <assistant>"


def _answer(kv_tokens, doc_tokens):
    return (
        f"INFO GPU KV cache size: {kv_tokens:,} tokens\n"
        'RESULT {"answer": "PURPLE-OTTER-42", '
        f'"doc_tokens": {doc_tokens}, "file_tokens": 171750}}\n'
    )


def _main(monkeypatch, capsys, tmp_path, logs, argv=()):
    doc = tmp_path / "doc.txt"
    doc.write_text("words " * 50, encoding="utf-8")
    it = iter(logs)
    cmds = []

    def fake_run(cmd, **_):
        cmds.append(cmd)
        log, returncode = next(it)
        return types.SimpleNamespace(stdout=log, stderr="", returncode=returncode)

    monkeypatch.setattr(hn.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["hide_needle.py", "--file", str(doc), *argv])
    hn.main()
    return capsys.readouterr().out, cmds


def _ask(monkeypatch, capsys, tmp_path, doc_tokens, limit):
    made = {}

    class FakeBackend:
        def __init__(self, **kwargs):
            made.update(kwargs)

        def generate(self, prompt):
            return types.SimpleNamespace(text=" PURPLE-OTTER-42 ")

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(AutoTokenizer=FakeTokenizer))
    monkeypatch.setattr(niah, "VLLMBackend", FakeBackend)
    doc = tmp_path / "doc.txt"
    doc.write_text("words " * 50, encoding="utf-8")
    hn.ask(None, doc, "The needle.", "Where?", 50, doc_tokens, limit)
    return made, capsys.readouterr().out


def test_default_text_keeps_the_12288_limit():
    assert hn.max_model_len_for(10_000) == 12_288


def test_limit_is_a_whole_number_of_vllm_blocks():
    for doc_tokens in (5_000, 25_000, 25_001):
        limit = hn.max_model_len_for(doc_tokens)
        assert limit % 16 == 0 and 0 <= limit - doc_tokens - 2_288 < 16


def test_need_covers_the_request_the_reply_and_a_margin():
    for request_tokens in (5_000, 25_000, 25_001):
        need = hn.need_for(request_tokens)
        assert need % 16 == 0 and 0 <= need - request_tokens - 64 - 16 < 16


def test_child_sizes_the_limit_from_the_text(monkeypatch, capsys, tmp_path):
    made, out = _ask(monkeypatch, capsys, tmp_path, 25_000, None)
    # 50 words + 2 (needle) + 1 (question) + 2 (fake chat template) = 55
    assert out.startswith(f"NEED {hn.need_for(55)}\n")
    assert made["max_model_len"] == hn.max_model_len_for(50) == 2_352
    assert '"doc_tokens": 50' in out and '"answer": "PURPLE-OTTER-42"' in out


def test_child_uses_the_limit_it_is_given(monkeypatch, capsys, tmp_path):
    made, _ = _ask(monkeypatch, capsys, tmp_path, 25_000, 12_736)
    assert made["max_model_len"] == 12_736


def test_refused_text_that_fits_gets_a_second_try(monkeypatch, capsys, tmp_path):
    out, cmds = _main(monkeypatch, capsys, tmp_path,
                      [(REFUSED_BUT_FITS_LOG, 1), (_answer(12736, 11000), 0),
                       (_answer(37056, 11000), 0)],
                      ["--doc-tokens", "11000"])
    assert len(cmds) == 3
    assert "--_limit" not in cmds[0] and "--_limit" not in cmds[2]
    assert cmds[1][-2:] == ["--_limit", "12736"]
    assert "Does not fit" not in out
    assert "Same answer both times, with 2.91x more room in the cache." in out


def test_no_fit_room_reads_what_vllm_reports():
    assert hn.no_fit_room(NO_FIT_LOG) == 12736


def test_other_crashes_are_not_called_no_fit():
    assert hn.no_fit_room(CRASH_LOG) is None


def test_long_text_fits_only_with_turboquant(monkeypatch, capsys, tmp_path):
    out, cmds = _main(monkeypatch, capsys, tmp_path,
                      [(NO_FIT_LOG, 1), (_answer(37056, 25000), 0)],
                      ["--doc-tokens", "25000"])
    assert len(cmds) == 2
    assert ("Does not fit: this text needs room for 25,120 tokens. "
            "This cache holds 12,736.") in out
    assert "Room in the KV cache: 37,056 tokens  (2.91x run 1)" in out
    assert "Model read: 25,000 of 171,750 tokens" in out
    assert "Answer: PURPLE-OTTER-42" in out
    assert "The text fits only with TurboQuant on." in out
    assert "FAILED" not in out and "ValueError" not in out


def test_text_too_long_for_both_caches(monkeypatch, capsys, tmp_path):
    out, _ = _main(monkeypatch, capsys, tmp_path,
                   [(NO_FIT_LOG, 1), (NO_FIT_LOG, 1)], ["--doc-tokens", "25000"])
    assert "The text does not fit in either cache." in out
    assert "--doc-tokens" in out


def test_two_answers_still_compare(monkeypatch, capsys, tmp_path):
    out, _ = _main(monkeypatch, capsys, tmp_path,
                   [(_answer(12736, 10000), 0), (_answer(37056, 10000), 0)])
    assert "Same answer both times, with 2.91x more room in the cache." in out
    assert out.count("Model read:") == 1


def test_other_failures_still_show_the_log(monkeypatch, capsys, tmp_path):
    out, _ = _main(monkeypatch, capsys, tmp_path,
                   [(CRASH_LOG, 1), (_answer(37056, 10000), 0)])
    assert "FAILED. Last lines of the engine log:" in out
    assert "One run failed" in out


def test_child_run_gets_the_text_size(monkeypatch, capsys, tmp_path):
    _, cmds = _main(monkeypatch, capsys, tmp_path,
                    [(_answer(12736, 5000), 0), (_answer(37056, 5000), 0)],
                    ["--doc-tokens", "5000"])
    for cmd in cmds:
        assert cmd[cmd.index("--doc-tokens") + 1] == "5000"
