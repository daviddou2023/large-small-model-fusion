"""Measured local model calls for the semantic experiment."""
from __future__ import annotations

import json
import re
import time


def json_object(raw):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            value, _ = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


class Model:
    def __init__(self, location, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.location, self.device = torch, location, device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device unavailable; specify device='cpu' only for diagnostics")
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(location, dtype=torch.float16, device_map=device, local_files_only=True)
        self.load_seconds = time.perf_counter() - started
        self.peak_mb = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None

    def call(self, system, user, max_new_tokens=80):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = self.tokenizer(text, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            y = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=self.tokenizer.eos_token_id)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        raw = self.tokenizer.decode(y[0][x.input_ids.shape[-1]:], skip_special_tokens=True)
        return {"input": messages, "raw": raw, "parsed": json_object(raw),
                "latency_s": elapsed, "input_tokens": int(x.input_ids.shape[-1]),
                "output_tokens": int(y.shape[-1] - x.input_ids.shape[-1])}

    def choose_ab(self, system, user):
        """One-token constrained decoding: mask vocabulary to the A/B token IDs."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        ids = {letter: self.tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"}
        if any(len(v) != 1 for v in ids.values()):
            raise RuntimeError(f"A/B are not single tokens: {ids}")
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            logits = self.model(**x).logits[0, -1]
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        scores = {letter: float(logits[value[0]]) for letter, value in ids.items()}
        choice = max("AB", key=lambda letter: scores[letter])
        return {"input": messages, "raw": choice, "parsed": choice,
                "logits_ab": scores, "token_ids_ab": ids,
                "latency_s": time.perf_counter() - started,
                "input_tokens": int(x.input_ids.shape[-1]), "output_tokens": 1}


SLM_SYSTEM = ("You are an onboard executor. Select one of five numbered candidate actions. "
              "A candidate with available=false is occupied, completed, or unreachable; never select it. "
              "Among available candidates, select the largest numeric expected_gain. "
              "Use the supplied intent and local map for context. Do not invent coordinates. "
              "Output only a JSON object with keys choice and confidence, such as "
              "{\"choice\":2,\"confidence\":0.8}. choice must be an integer from 0 to 4. "
              "Do not include any other text.")


def slm_user(intent, local, agent_id, candidates):
    payload = {"intent": intent, "local_map": local, "agent_id": agent_id,
               "candidate_actions": [{"number": c["choice"], "coordinate": c["coordinate"],
                                      "target_id": c["target_id"], "expected_gain": c["expected_gain"],
                                      "path_steps": c["path_steps"], "deadline_step": c["deadline_step"],
                                      "available": c["expected_gain"] >= 0}
                                     for c in candidates]}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def choice_from(response):
    value = response["parsed"]
    if not isinstance(value, dict) or set(value) != {"choice", "confidence"}:
        return None
    if type(value["choice"]) is not int or not 0 <= value["choice"] <= 4:
        return None
    if type(value["confidence"]) not in (float, int) or not 0 <= value["confidence"] <= 1:
        return None
    return value["choice"]
