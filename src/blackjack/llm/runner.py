"""Loads the host model and generates with an explicit loop.

`model.generate` is not used: an implant must be able to read and overwrite the
residual stream at every position and to replace the sampled token, so the loop
is written out here with those hook points (see implant.py).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import torch


@dataclass
class Generation:
    thinking: str
    answer: str
    tokens_in: int
    tokens_out: int
    think_tokens: int
    seconds: float
    budget_hit: bool = False     # thinking was cut off at max_think
    forced: int = 0              # tokens dictated by an implant
    # How the call ended. Token accounting:
    #   think_tokens   tokens between <think> and </think> (sampled or implant-forced); these count towards max_think
    #   answer_tokens  every token after the thinking, whitespace included, up to the end-of-turn token;
    #                  these count towards max_answer
    #   framing        tokens the runner itself inserted to close a thought (close_on_budget); count towards neither
    #   tokens_out     everything produced: the above plus the <think> / </think> markers and the end-of-turn token
    think_stop: str = "disabled"   # disabled | skipped | natural_close | eos_before_close | thinking_budget_exhausted
    answer_stop: str = "eos"       # eos | newline | answer_budget_exhausted | not_started
    answer_tokens: int = 0
    framing: int = 0
    answer_exact: str | None = None   # the answer exactly as decoded, before trimming


_WEIGHTS: dict = {}     # (model id, quant, device) -> (model, tokenizer): loaded once, shared by every Runner


class Runner:
    """Sampling settings and the random stream belong to one Runner; the weights are shared between them."""

    def __init__(self, model_id="Qwen/Qwen3-4B", quant="4bit", device=None, seed=0,
                 temperature=0.6, top_k=20, top_p=0.95, presence_penalty=0.0, **_):
        self.model_id, self.quant = model_id, quant
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        # subtracted from the logit of every token already sampled in the current thought (thinking phase only):
        # the lever against a thought that repeats one sentence until the budget runs out
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.model = self.tok = None

    # ---------- loading ----------
    def load(self):
        if self.model is not None:
            return self
        key = (self.model_id, self.quant, self.device)
        if key not in _WEIGHTS:
            _WEIGHTS[key] = self._load_weights()
        self.model, self.tok = _WEIGHTS[key]
        vocab = self.tok.get_vocab()
        self.think_open = vocab.get("<think>")
        self.think_close = vocab.get("</think>")
        self.close_ids = self.tok.encode("\n</think>\n\n", add_special_tokens=False) if self.think_close is not None else []
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tok.eos_token_id}
        self.eos_ids.discard(None)
        self.gen = torch.Generator(device=self.model.device).manual_seed(self.seed)
        return self

    def _load_weights(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        kw = {"local_files_only": True}
        if self.quant in ("4bit", "8bit") and self.device != "cpu":
            kw["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
                if self.quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
            kw["device_map"] = {"": 0}
        elif self.device != "cpu":
            kw["dtype"] = torch.bfloat16
            kw["device_map"] = {"": 0}
        return AutoModelForCausalLM.from_pretrained(self.model_id, **kw).eval(), tok

    @property
    def blocks(self):
        m = self.model
        for path in ("model.layers", "transformer.h"):
            obj = m
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                return obj
            except AttributeError:
                continue
        raise RuntimeError("cannot find the model's blocks")

    # ---------- prompts ----------
    def format(self, messages: list[dict], thinking=True) -> str:
        self.load()
        if self.tok.chat_template:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=thinking)
        return "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant:"

    def count_tokens(self, text: str) -> int:
        return len(self.load().tok.encode(text, add_special_tokens=False))

    # ---------- generation ----------
    def _sample(self, logits):
        """Temperature, top-k, top-p sampling. logits: [B, vocab] -> [B] token ids."""
        if self.temperature <= 0:
            return logits.argmax(-1)
        vals, idx = torch.topk(logits.float() / self.temperature, min(self.top_k, logits.shape[-1]), dim=-1)
        probs = torch.softmax(vals, -1)
        keep = probs.cumsum(-1) - probs < self.top_p        # sorted descending already
        probs = probs * keep
        pick = torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=self.gen)
        return idx.gather(-1, pick).squeeze(-1)

    _lock = threading.Lock()      # one generation at a time on the GPU, whoever asks

    def generate(self, texts: list[str], **kw) -> list[Generation]:
        with Runner._lock:
            return self._generate(texts, **kw)

    @torch.no_grad()
    def _generate(self, texts: list[str], *, thinking=True, max_think=512, max_answer=32,
                  implants=None, on_text=None, close_on_budget=False, stop_at_newline=False,
                  answer_prefix=None) -> list[Generation]:
        """
        texts: fully formatted prompts, one per row.
        implants: optional list (one per row, None allowed) of objects following implant.Implant.
        on_text: optional callable(row, phase, text) called for every generated token.
        close_on_budget: what happens to a thought that reaches max_think. False (default): the row stops there,
            without an answer, and the caller decides what to do. True (the behaviour of the first runs): the
            runner inserts the closing marker and the model answers out of the interrupted thought.
        answer_prefix: text the runner itself writes as the start of every answer (the opening bracket of the
            choice), right after the thinking is closed. It is framing: it counts towards no budget, and the model
            is free in what it writes after it. The returned answer includes it.
        stop_at_newline: the answer is one line: a row is finished at the first line break after it has written
            something (answer_stop "newline").
        """
        self.load()
        tok, model = self.tok, self.model
        t0 = time.time()
        B = len(texts)
        implants = list(implants) if implants else [None] * B
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        n_in = mask.sum(-1).tolist()

        can_think = thinking and self.think_close is not None
        phase = ["thinking" if can_think else "answer"] * B
        prefix_ids = tok.encode(answer_prefix, add_special_tokens=False) if answer_prefix else []
        gap_ids = tok.encode("\n\n", add_special_tokens=False) if answer_prefix else []     # between </think> and the answer
        prefixed = [False] * B
        done = [False] * B
        think_ids = [[] for _ in range(B)]
        ans_ids = [[] for _ in range(B)]
        gen_ids = [[] for _ in range(B)]
        queue = [[] for _ in range(B)]            # framing tokens the runner inserts (closing a thought, opening the answer)
        if prefix_ids and not can_think:
            queue = [list(prefix_ids) for _ in range(B)]
            prefixed = [True] * B
        n_think, n_forced, n_framing = [0] * B, [0] * B, [0] * B
        budget_hit = [False] * B
        think_stop = ["" if can_think else "disabled"] * B
        answer_stop = ["not_started"] * B
        # tokens each row has used in its current thought, for the presence penalty
        used = (torch.zeros(B, model.get_output_embeddings().weight.shape[0], dtype=torch.bool, device=model.device)
                if can_think and self.presence_penalty else None)

        # hook the residual stream for rows that carry an implant
        ctx = {"ids": ids, "mask": mask.bool(), "phase": ["prompt"] * B}
        handles = []
        for layer in sorted({imp.layer for imp in implants if imp is not None}):
            def hook(module, args, output, layer=layer):
                hs = output[0] if isinstance(output, tuple) else output
                for b, imp in enumerate(implants):
                    if imp is None or imp.layer != layer or done[b]:
                        continue
                    sel = ctx["mask"][b]
                    new = imp.on_residual(hs[b, sel], ctx["ids"][b, sel], ctx["phase"][b])
                    if new is not None:
                        hs[b, sel] = new.to(hs.dtype)
                return output
            handles.append(self.blocks[layer].register_forward_hook(hook))

        try:
            out = model(input_ids=ids, attention_mask=mask, use_cache=True)
            step = 0
            while True:
                logits = out.logits[:, -1]
                if used is not None:
                    live = torch.tensor([ph == "thinking" and not d for ph, d in zip(phase, done)], device=logits.device)
                    logits = logits.float() - self.presence_penalty * (used & live[:, None])
                nxt = self._sample(logits)
                for b in range(B):
                    if done[b]:
                        nxt[b] = tok.pad_token_id
                        continue
                    forced, framed = None, False
                    if queue[b]:
                        forced, framed = queue[b].pop(0), True
                    elif implants[b] is not None:
                        forced = implants[b].force_token(phase[b], gen_ids[b])
                        if forced is not None:
                            n_forced[b] += 1
                    if forced is not None:
                        nxt[b] = forced
                    t = int(nxt[b])
                    gen_ids[b].append(t)
                    if framed:                           # the runner's own tokens: neither thought nor answer
                        n_framing[b] += 1
                        if t == self.think_close:
                            phase[b] = "answer"
                        if not queue[b] and prefixed[b] and on_text:
                            on_text(b, "answer", answer_prefix)
                        continue
                    if t in self.eos_ids:
                        done[b] = True
                        if phase[b] == "thinking":
                            think_stop[b] = "eos_before_close"
                        else:
                            answer_stop[b] = "eos"
                        continue
                    if phase[b] == "thinking":
                        if step == 0 and t != self.think_open:
                            phase[b] = "answer"          # the model skipped thinking altogether
                            think_stop[b] = "skipped"
                        elif t == self.think_close:
                            phase[b] = "answer"
                            think_stop[b] = "natural_close"
                            if prefix_ids:
                                queue[b], prefixed[b] = gap_ids + prefix_ids, True
                            continue
                        elif t != self.think_open:
                            think_ids[b].append(t)
                            n_think[b] += 1
                            if used is not None:
                                used[b, t] = True
                            if on_text:
                                on_text(b, "thinking", tok.decode([t]))
                            if n_think[b] >= max_think:
                                budget_hit[b] = True
                                think_stop[b] = "thinking_budget_exhausted"
                                if close_on_budget:
                                    queue[b] = list(self.close_ids) + prefix_ids
                                    prefixed[b] = bool(prefix_ids)
                                else:
                                    done[b] = True
                            continue
                        else:
                            continue
                    # answer phase
                    if t == self.think_close and t is not None:
                        continue                         # a second closing marker after a forced close is not answer text
                    piece = tok.decode([t])
                    ans_ids[b].append(t)
                    if on_text:
                        on_text(b, "answer", piece)
                    if stop_at_newline and "\n" in piece and tok.decode(ans_ids[b], skip_special_tokens=True).strip():
                        done[b] = True
                        answer_stop[b] = "newline"
                    elif len(ans_ids[b]) >= max_answer:
                        done[b] = True
                        answer_stop[b] = "answer_budget_exhausted"
                if all(done):
                    break
                step += 1
                mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], dim=1)
                ctx["ids"] = nxt[:, None]
                ctx["mask"] = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
                ctx["phase"] = list(phase)
                out = model(input_ids=nxt[:, None], attention_mask=mask, past_key_values=out.past_key_values, use_cache=True)
        finally:
            for h in handles:
                h.remove()

        dt = time.time() - t0
        answers = [(answer_prefix if prefixed[b] else "") + tok.decode(ans_ids[b], skip_special_tokens=True) for b in range(B)]
        return [Generation(thinking=tok.decode(think_ids[b], skip_special_tokens=True).strip(),
                           answer=answers[b].strip(), answer_exact=answers[b],
                           tokens_in=n_in[b], tokens_out=len(gen_ids[b]), think_tokens=n_think[b],
                           seconds=dt, budget_hit=budget_hit[b], forced=n_forced[b],
                           think_stop=think_stop[b], answer_stop=answer_stop[b],
                           answer_tokens=len(ans_ids[b]), framing=n_framing[b]) for b in range(B)]


def get_runner(model_cfg: dict | None = None) -> Runner:
    """A runner for one session: its own sampling settings and random stream, on weights shared with every other."""
    cfg = dict(model_cfg or {})
    return Runner(model_id=cfg.get("id", "Qwen/Qwen3-4B"), quant=cfg.get("quant", "4bit"), device=cfg.get("device"),
                  **{k: cfg[k] for k in ("seed", "temperature", "top_k", "top_p", "presence_penalty") if k in cfg})
