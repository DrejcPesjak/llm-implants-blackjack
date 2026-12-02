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


class Runner:
    def __init__(self, model_id="Qwen/Qwen3-4B", quant="4bit", device=None, seed=0,
                 temperature=0.6, top_k=20, top_p=0.95, **_):
        self.model_id, self.quant = model_id, quant
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.seed = seed
        self.model = self.tok = None

    # ---------- loading ----------
    def load(self):
        if self.model is not None:
            return self
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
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
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kw).eval()
        vocab = self.tok.get_vocab()
        self.think_open = vocab.get("<think>")
        self.think_close = vocab.get("</think>")
        self.close_ids = self.tok.encode("\n</think>\n\n", add_special_tokens=False) if self.think_close is not None else []
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tok.eos_token_id}
        self.eos_ids.discard(None)
        self.gen = torch.Generator(device=self.model.device).manual_seed(self.seed)
        return self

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
    def _generate(self, texts: list[str], *, thinking=True, max_think=512, max_answer=12,
                  implants=None, on_text=None) -> list[Generation]:
        """
        texts: fully formatted prompts, one per row.
        implants: optional list (one per row, None allowed) of objects following implant.Implant.
        on_text: optional callable(row, phase, text) called for every generated token.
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
        done = [False] * B
        think_ids = [[] for _ in range(B)]
        ans_ids = [[] for _ in range(B)]
        gen_ids = [[] for _ in range(B)]
        queue = [[] for _ in range(B)]            # tokens forced by the thinking budget
        n_think, n_ans, n_forced = [0] * B, [0] * B, [0] * B
        budget_hit = [False] * B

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
                nxt = self._sample(out.logits[:, -1])
                for b in range(B):
                    if done[b]:
                        nxt[b] = tok.pad_token_id
                        continue
                    forced = None
                    if queue[b]:
                        forced = queue[b].pop(0)
                    elif implants[b] is not None:
                        forced = implants[b].force_token(phase[b], gen_ids[b])
                        if forced is not None:
                            n_forced[b] += 1
                    if forced is not None:
                        nxt[b] = forced
                    t = int(nxt[b])
                    gen_ids[b].append(t)
                    if t in self.eos_ids:
                        done[b] = True
                        continue
                    if phase[b] == "thinking":
                        if step == 0 and t != self.think_open and not queue[b]:
                            phase[b] = "answer"          # the model skipped thinking altogether
                        elif t == self.think_close:
                            phase[b] = "answer"
                            continue
                        elif t != self.think_open:
                            think_ids[b].append(t)
                            n_think[b] += 1
                            if on_text:
                                on_text(b, "thinking", tok.decode([t]))
                            if n_think[b] >= max_think and not queue[b] and not budget_hit[b]:
                                budget_hit[b] = True
                                queue[b] = list(self.close_ids)
                            continue
                        else:
                            continue
                    # answer phase
                    piece = tok.decode([t])
                    ans_ids[b].append(t)
                    if piece.strip():
                        n_ans[b] += 1
                    if on_text:
                        on_text(b, "answer", piece)
                    if n_ans[b] >= max_answer:
                        done[b] = True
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
        return [Generation(thinking=tok.decode(think_ids[b], skip_special_tokens=True).strip(),
                           answer=tok.decode(ans_ids[b], skip_special_tokens=True).strip(),
                           tokens_in=n_in[b], tokens_out=len(gen_ids[b]), think_tokens=n_think[b],
                           seconds=dt, budget_hit=budget_hit[b], forced=n_forced[b]) for b in range(B)]


_RUNNERS: dict = {}


def get_runner(model_cfg: dict | None = None) -> Runner:
    """One runner per distinct model config; every LLM seat shares it."""
    cfg = dict(model_cfg or {})
    key = (cfg.get("id", "Qwen/Qwen3-4B"), cfg.get("quant", "4bit"), cfg.get("device"))
    if key not in _RUNNERS:
        _RUNNERS[key] = Runner(model_id=key[0], quant=key[1], device=key[2],
                               **{k: cfg[k] for k in ("seed", "temperature", "top_k", "top_p") if k in cfg})
    return _RUNNERS[key]
