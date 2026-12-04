"""Streaming OpenAI-compatible chat client with server-side token counting, and prompt sizing."""
import json
import os
import time

import requests


class Client:
    def __init__(self, base, model, extra, tokenizer=None):
        self.base, self.model, self.extra = base.rstrip("/"), model, extra or {}
        self.s = requests.Session()
        if os.environ.get("MB_API_KEY"):  # servers that need a key (oMLX, LM Studio ...)
            self.s.headers["Authorization"] = "Bearer " + os.environ["MB_API_KEY"]
        self.tokenizer_id, self._tok, self._mode = tokenizer, None, None

    def count_tokens(self, messages):
        """Templated prompt length in tokens. Asks the server (vLLM/SGLang /tokenize, or llama.cpp
        /apply-template + /tokenize); servers without either (MLX, Ollama ...) need a local tokenizer."""
        kw = self.extra.get("chat_template_kwargs")
        if self._mode in (None, "vllm"):
            try:
                body = {"model": self.model, "messages": messages, "add_generation_prompt": True}
                if kw:
                    body["chat_template_kwargs"] = kw
                r = self.s.post(self.base + "/tokenize", json=body, timeout=120)
                j = r.json()
                if r.ok and "count" in j:
                    self._mode = "vllm"
                    return j["count"]
            except Exception:
                pass
        if self._mode in (None, "llamacpp"):
            try:
                body = {"messages": messages}
                if kw:
                    body["chat_template_kwargs"] = kw
                p = self.s.post(self.base + "/apply-template", json=body, timeout=120).json()["prompt"]
                n = len(self.s.post(self.base + "/tokenize", json={"content": p, "add_special": True},
                                    timeout=120).json()["tokens"])
                self._mode = "llamacpp"
                return n
            except Exception:
                if self._mode == "llamacpp":
                    raise
        if self._tok is None:
            if not self.tokenizer_id:
                raise RuntimeError("server has no /tokenize endpoint; set `tokenizer` on the model's weight set")
            from transformers import AutoTokenizer  # optional dependency, only for such servers
            self._tok = AutoTokenizer.from_pretrained(self.tokenizer_id)
            self._mode = "local"
        return len(self._tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **(kw or {})))

    def chat(self, messages, max_tokens, ignore_eos=False, temperature=0.0, seed=42, timeout=7200):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
        body.update(self.extra)
        if ignore_eos:
            body["ignore_eos"] = True
        out = {"content": "", "reasoning": "", "usage": None, "timings": None,
               "finish_reason": None, "error": None}
        t0 = time.perf_counter()
        t_first = None
        try:
            with self.s.post(self.base + "/v1/chat/completions", json=body, stream=True, timeout=timeout) as r:
                if not r.ok:
                    out["error"] = f"HTTP {r.status_code}: {r.text[:500]}"
                    return out
                # split SSE on b"\n" only and decode UTF-8 explicitly (iter_lines(decode_unicode)
                # falls back to latin-1 and splits on U+0085/U+2028 inside JSON strings)
                def sse_lines(resp):
                    buf = b""
                    for chunk in resp.iter_content(chunk_size=None):
                        buf += chunk
                        while b"\n" in buf:
                            ln, buf = buf.split(b"\n", 1)
                            yield ln.decode("utf-8").strip()
                    if buf.strip():
                        yield buf.decode("utf-8").strip()

                for line in sse_lines(r):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    j = json.loads(data)
                    if j.get("usage"):
                        out["usage"] = j["usage"]
                    if j.get("timings"):
                        out["timings"] = j["timings"]
                    for ch in j.get("choices") or []:
                        d = ch.get("delta") or {}
                        got = False
                        if d.get("content"):
                            out["content"] += d["content"]; got = True
                        rc = d.get("reasoning_content") or d.get("reasoning")
                        if rc:
                            out["reasoning"] += rc; got = True
                        if got and t_first is None:
                            t_first = time.perf_counter()
                        if ch.get("finish_reason"):
                            out["finish_reason"] = ch["finish_reason"]
        except Exception as e:
            out["error"] = repr(e)
        t_end = time.perf_counter()
        out["ttft_s"] = (t_first - t0) if t_first else None
        out["wall_s"] = t_end - t0
        out["decode_s"] = (t_end - t_first) if t_first else None
        return out


def sized_messages(client, filler, target, instruction, nonce):
    """User message whose templated prompt is the largest that is <= target tokens.
    The random nonce at the top defeats prefix caching between requests."""
    def build(k):
        body = filler[:k]
        return [{"role": "user", "content": f"[session {nonce}]\n{body}\n\n{instruction}"}]

    # largest filler length k whose templated prompt has <= target tokens (binary search)
    overhead = client.count_tokens(build(0))
    est = max(1, int((target - overhead) * 3.5))
    n_est = client.count_tokens(build(est))
    est = max(1, int(est * (target - overhead) / max(1, n_est - overhead)))
    lo, hi = max(0, int(est * 0.9)), int(est * 1.1) + 64
    while client.count_tokens(build(lo)) > target:
        lo //= 2
    while client.count_tokens(build(hi)) <= target and hi < len(filler):
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if client.count_tokens(build(mid)) <= target:
            lo = mid
        else:
            hi = mid
    return build(lo), client.count_tokens(build(lo))
