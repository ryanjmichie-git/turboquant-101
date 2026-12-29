#!/usr/bin/env python3
"""Needle test over HTTP, for a vLLM server you started yourself (NVIDIA or Apple Silicon).

It is the same test as scripts/hide_needle.py: hide one sentence in the first N tokens of
Pride and Prejudice, then ask the model for it. hide_needle.py starts its own engine, which
only works on NVIDIA. This script talks to a running server instead, so you run it once per
server setting (TurboQuant off, then on) and compare the two answers.

  python3 scripts/needle_http.py                 # server at http://127.0.0.1:8000, 10,000 tokens
  python3 scripts/needle_http.py --doc-tokens 16000
  python3 scripts/needle_http.py --needle "Mr. Bennet keeps a spare key under the blue flowerpot." \
      --question "Where does Mr. Bennet keep his spare key? Reply in one short sentence." \
      --expect flowerpot

Needs only the Python standard library. The room in the KV cache is not visible over HTTP:
read it from the server's startup log.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

BOOK_URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"
BOOK = pathlib.Path.home() / ".cache" / "tq101" / "pride-and-prejudice.txt"


def call(url: str, payload: dict | None = None, timeout: int = 900) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        sys.exit(f"The server answered {e.code} for {url}:\n{e.read().decode(errors='replace')[:800]}")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach {url}: {e.reason}. Is the server running?")


def fetch_book() -> str:
    """Pride and Prejudice without Project Gutenberg's header and footer (as hide_needle.py)."""
    if not BOOK.exists():
        print("Downloading Pride and Prejudice from Project Gutenberg (public domain, under 1 MB)...")
        raw = urllib.request.urlopen(BOOK_URL, timeout=120).read().decode("utf-8", errors="replace")
        start = raw.find("*** START")
        start = raw.find("\n", start) + 1 if start != -1 else 0
        end = raw.find("*** END")
        end = end if end != -1 else len(raw)
        BOOK.parent.mkdir(parents=True, exist_ok=True)
        BOOK.write_text(raw[start:end].strip().replace("\r\n", "\n"), encoding="utf-8")
    return BOOK.read_text(encoding="utf-8", errors="replace")


def first_tokens(base: str, model: str, book: str, n: int) -> str:
    """The first n tokens of the book, counted by the server's own tokenizer."""
    chars = int(n * 4.6)
    for _ in range(5):
        r = call(base + "/tokenize", {"model": model, "prompt": book[:chars], "add_special_tokens": False})
        if r["count"] >= n or chars >= len(book):
            return call(base + "/detokenize", {"model": model, "tokens": r["tokens"][:n]})["prompt"]
        chars = int(chars * n / r["count"] * 1.05)
    sys.exit("Could not cut the book to the requested number of tokens.")


def ask(base: str, model: str, prompt: str, thinking_off: bool) -> tuple[str, float, float, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 64,
        "seed": 1234,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking_off:  # Qwen3 writes a <think> block first unless told not to
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    text, first, usage, t0 = "", None, {}, time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content") or ""
                    if piece and first is None:
                        first = time.perf_counter() - t0
                    text += piece
    except urllib.error.HTTPError as e:
        sys.exit(f"The server answered {e.code}:\n{e.read().decode(errors='replace')[:800]}")
    total = time.perf_counter() - t0
    return text.strip(), (first if first is not None else total), total, usage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="the server's address")
    ap.add_argument("--model", help="the model name the server uses (default: ask the server)")
    ap.add_argument("--doc-tokens", type=int, default=10_000, help="how much of the book to use")
    ap.add_argument("--needle", default="The secret password is PURPLE-OTTER-42.")
    ap.add_argument("--question", default="What is the secret password? Reply with the password only.")
    ap.add_argument("--depth", type=int, default=50, help="where to hide the needle, in percent")
    ap.add_argument("--expect", default="PURPLE-OTTER-42", help="text a right answer must contain")
    ap.add_argument("--keep-thinking", action="store_true", help="do not switch Qwen3's thinking mode off")
    a = ap.parse_args()

    base = a.url.rstrip("/")
    model = a.model or call(base + "/v1/models")["data"][0]["id"]
    text = first_tokens(base, model, fetch_book(), a.doc_tokens)
    at = len(text) * a.depth // 100
    cut = text.rfind("\n", 0, at)
    cut = cut if cut > 0 else at
    prompt = f"{text[:cut]}\n{a.needle}\n{text[cut:]}\n\n{a.question}"

    print(f"Server:   {base}  (model {model})")
    print(f"Document: the first {a.doc_tokens:,} tokens of Pride and Prejudice")
    print(f"Needle:   {a.needle!r}, hidden {a.depth}% of the way in")
    print(f"Question: {a.question!r}")
    answer, first, total, usage = ask(base, model, prompt, not a.keep_thinking)
    print(f"Answer:   {answer}")
    found = a.expect.casefold() in answer.casefold()
    print(f"Check:    {'FOUND' if found else 'NOT FOUND'} ({a.expect!r} in the answer)")
    print(f"Time:     {first:.1f} s to the first word, {total:.1f} s in all")
    if usage:
        print(f"Tokens:   {usage.get('prompt_tokens', '?')} read, {usage.get('completion_tokens', '?')} written")
    sys.exit(0 if found else 1)


if __name__ == "__main__":
    main()
