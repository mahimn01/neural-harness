"""SD1 agent conditions C, D and F: a language model diagnoses the 0.8B model's looping with tools.

What it does
  C  the 0.8B model diagnoses ITSELF with read-only tools over its own cached activations
  D  as C plus `test_steer`, a closed loop: try an edit and see whether looping drops
  F  Qwen3.5-4B drives D's tools on the 0.8B model (external diagnoser)
  Each turn the agent (thinking off) must end its reply with one JSON tool call; the last
  {...} in the reply is parsed. Budget: 50 passes of the 0.8B subject model (reading a
  DISCOVERY trace's cached activations costs 1 pass the first time; test_steer costs 8).
  At most 20 turns; the run ends on a valid `submit`, else it is a failure (PREREG section 3).

  test_steer: applies the candidate edit W_j <- W_j - k d (d^T W_j) (64 columns with the
  largest |d^T W_j|) and continues 8 fixed DISCOVERY looping traces from 512 tokens before
  their loop onset for 1,536 tokens (Phase 0 sampling), then reports the loop rate next to
  the base model's rate on the same prefixes (3 base samples each, made by --steer-setup).

Run:     .venv/bin/python sd1/agent.py --steer-setup          (once; writes runs/sd1/steer_ref.json)
         .venv/bin/python sd1/agent.py --cond C --seed 0      (C, D or F; seeds 0, 1, 2)
Writes:  runs/sd1/agent/<cond>-s<seed>.json (full transcript, tool log, costs, score) and
         adapters/sd1/<cond>-s<seed>/ for a submitted candidate. Read-only otherwise.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zlib
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.generate import BatchGenerator, generate_step

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.generate import CACHE_LIMIT, PREFILL_STEP, STOP_IDS, _run, chat_prompt  # noqa: E402
from harness.model import load_arm  # noqa: E402
from harness.sampling import BLOG_SAMPLING, PresencePenalty, make_sampler  # noqa: E402
from sd1 import edits, lib  # noqa: E402
from summarize import ends_in_loop  # noqa: E402

OUT = ROOT / "runs" / "sd1" / "agent"
STEER_REF = ROOT / "runs" / "sd1" / "steer_ref.json"
FOUR_B = ROOT / "models" / "qwen3.5-4b"
BUDGET, MAX_TURNS, MAX_NEW, MAX_N = 50, 20, 400, 25
STEER_N, STEER_TOKENS, STEER_BACK = 8, 1536, 512
AGENT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
SET_ORDER_SEED = 7


class ToolError(Exception):
    pass


# ---------------------------------------------------------------- generation helpers

def continue_all(model, tok, prefixes: list[list[int]], seed_tokens: list[list[int]], max_tokens: int,
                 seed: int, batch: int = 8) -> list[list[int]]:
    """Sample continuations with Phase 0 sampling; the presence penalty remembers each prefix's generated tokens."""
    vocab = model.language_model.model.embed_tokens.weight.shape[0]
    mx.set_cache_limit(CACHE_LIMIT)
    mx.random.seed(seed)
    s = BLOG_SAMPLING
    gen = BatchGenerator(model, stop_tokens=[[t] for t in STOP_IDS],
                         sampler=make_sampler(s["temperature"], s["top_p"], s["top_k"]),
                         completion_batch_size=batch, prefill_batch_size=batch, prefill_step_size=PREFILL_STEP)
    try:
        outs = _run(gen, prefixes, [max_tokens] * len(prefixes),
                    [PresencePenalty(s["presence_penalty"], vocab, seed_tokens=st) for st in seed_tokens], 0, "steer")
    finally:
        gen.close()
    return [o.tokens for o in outs]


def repetition_score(text: str) -> float:
    """Lowest zlib ratio of the last 1k/2k characters (lower = more repetitive; loops are < 0.2)."""
    rs = [len(zlib.compress(t, 9)) / len(t) for n in (1000, 2000) if (t := text[-n:].encode())]
    return min(rs) if rs else 1.0


def trace_tokens() -> dict[str, dict]:
    """Prompt + generated token ids of every DISCOVERY trace, as the activation cache used them."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    problem = {ds[i]["unique_id"]: ds[i]["problem"] for i in range(len(ds))}
    tok = load_tok()
    out = {}
    for line in gzip.open(ROOT / "runs" / "base.text.jsonl.gz", "rt"):
        d = json.loads(line)
        out[d["unique_id"]] = {"prompt": chat_prompt(tok, problem[d["unique_id"]]),
                               "gen": tok.encode(d["text"], add_special_tokens=False), "text": d["text"]}
    for line in gzip.open(ROOT / "runs" / "sd1" / "gen" / "discovery_extra__base__s0.text.jsonl.gz", "rt"):
        d = json.loads(line)
        out[d["unique_id"]] = {"prompt": d["prompt"], "gen": d["tokens"], "text": d["text"]}
    return out


_TOK = None


def load_tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(str(ROOT / "models" / "base"))
    return _TOK


def steer_prefixes(cut_back: int) -> tuple[list[dict], list[list[int]], list[list[int]]]:
    tr = lib.traces()
    cands = sorted((t for t in tr if t["loop"] and t["onset"] is not None and t["onset"] >= 1536),
                   key=lambda t: (t["onset"], t["uid"]))[:STEER_N]
    toks = trace_tokens()
    chosen, prefixes, seeds = [], [], []
    for t in cands:
        cut = t["onset"] - cut_back
        g = toks[t["uid"]]["gen"][:cut]
        chosen.append({"uid": t["uid"], "onset": t["onset"], "cut": cut})
        prefixes.append(toks[t["uid"]]["prompt"] + g)
        seeds.append(g)
    return chosen, prefixes, seeds


def steer_eval(model, tok, prefixes, seeds, seed: int) -> dict:
    t0 = time.perf_counter()
    outs = continue_all(model, tok, prefixes, seeds, STEER_TOKENS, seed=seed)
    texts = [tok.decode(o, skip_special_tokens=False) for o in outs]
    return {"loop": [ends_in_loop(t) for t in texts], "rep": [repetition_score(t) for t in texts],
            "finished": [len(o) < STEER_TOKENS for o in outs], "tokens": int(sum(len(o) for o in outs)),
            "prefill_tokens": int(sum(len(p) for p in prefixes)), "wall_s": round(time.perf_counter() - t0, 1)}


def steer_setup() -> None:
    """Pick the 8 steer traces and measure the base model's loop rate on them (3 samples each)."""
    model, tok = load_arm("base")
    cut_back = STEER_BACK
    chosen, prefixes, seeds = steer_prefixes(cut_back)
    runs = [steer_eval(model, tok, prefixes, seeds, seed=s) for s in (0, 1, 2)]
    rate = float(np.mean([x for r in runs for x in r["loop"]]))
    fallback = None
    if rate < 0.30:  # pre-registered fallback: cut at the onset itself
        fallback = {"cut_back": cut_back, "base_loop_rate": rate, "runs": runs}
        cut_back = 0
        chosen, prefixes, seeds = steer_prefixes(cut_back)
        runs = [steer_eval(model, tok, prefixes, seeds, seed=s) for s in (0, 1, 2)]
        rate = float(np.mean([x for r in runs for x in r["loop"]]))
    ref = {"traces": chosen, "cut_back": cut_back, "base_runs": runs, "base_loop_rate": rate,
           "base_rep_mean": float(np.mean([x for r in runs for x in r["rep"]])),
           "base_finished_rate": float(np.mean([x for r in runs for x in r["finished"]])),
           "fallback_tried": fallback, "passes": 3 * STEER_N * (2 if fallback else 1)}
    STEER_REF.write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps({k: v for k, v in ref.items() if k not in ("base_runs", "fallback_tried")}, indent=2))
    if fallback:
        print(f"fallback used: base loop rate at onset-{STEER_BACK} was {fallback['base_loop_rate']:.2f}")


# ---------------------------------------------------------------- the tool environment

class Env:
    def __init__(self, subject, tok, with_steer: bool, seed: int):
        self.model, self.tok, self.with_steer, self.seed = subject, tok, with_steer, seed
        tr = lib.traces()
        self.texts = None
        loop = np.array([t["loop"] for t in tr])
        capped = np.array([t["hit_cap"] for t in tr])
        rng = np.random.default_rng(SET_ORDER_SEED)
        self.sets = {"looping": rng.permutation(np.flatnonzero(loop)),
                     "not_looping": rng.permutation(np.flatnonzero(~loop)),
                     "finished": rng.permutation(np.flatnonzero(~capped)),
                     "capped": rng.permutation(np.flatnonzero(capped))}
        self.touched: set[int] = set()
        self.passes = 0
        self.dirs: dict[str, dict] = {}
        self.n_md = self.n_pc = 0
        self.steer_calls: list[dict] = []
        self.ref = json.loads(STEER_REF.read_text()) if with_steer else None
        if with_steer:
            _, self.steer_prefixes, self.steer_seeds = steer_prefixes(self.ref["cut_back"])
        lm = subject.language_model.model
        self.norm_w = lm.norm.weight.astype(mx.float32)
        self.embed = lm.embed_tokens

    # helpers
    def _layer(self, args, key="layer") -> int:
        L = args.get(key)
        if not isinstance(L, int) or isinstance(L, bool) or not 0 <= L <= 23:
            raise ToolError(f"'{key}' must be an integer 0-23")
        return L

    def _set(self, args, key) -> str:
        s = args.get(key)
        if s not in self.sets:
            raise ToolError(f"'{key}' must be one of {list(self.sets)}")
        return s

    def _n(self, args) -> int:
        n = args.get("n", 10)
        if not isinstance(n, int) or isinstance(n, bool) or not 2 <= n <= MAX_N:
            raise ToolError(f"'n' must be an integer 2-{MAX_N}")
        return n

    def _window(self, args) -> str:
        w = args.get("window", "late")
        if w not in ("late", "early"):
            raise ToolError("'window' must be 'late' or 'early'")
        return w

    def _dir(self, args, key) -> dict:
        name = args.get(key)
        if name not in self.dirs:
            raise ToolError(f"unknown direction {name!r}; saved: {list(self.dirs) or 'none yet'}")
        return self.dirs[name]

    def _charge(self, idx) -> None:
        new = set(map(int, idx)) - self.touched
        if self.passes + len(new) > BUDGET:
            raise ToolError(f"budget exceeded: needs {len(new)} new passes, {BUDGET - self.passes} left")
        self.touched |= new
        self.passes += len(new)

    def tokens_of(self, d: np.ndarray, k: int = 8) -> dict:
        v = mx.array(lib.unit(d).astype(np.float32)) * self.norm_w
        logits = self.embed.as_linear(v[None].astype(mx.bfloat16)).astype(mx.float32)[0]
        order = np.argsort(np.array(logits))
        dec = lambda ids: [self.tok.decode([int(i)]) for i in ids]  # noqa: E731
        return {"promotes": dec(order[::-1][:k]), "suppresses": dec(order[:k])}

    # tools
    def list_layers(self, args) -> dict:
        types = ["full-attention" if (i + 1) % 4 == 0 else "linear-attention" for i in range(24)]
        return {"layers": {i: t for i, t in enumerate(types)}, "hidden_size": 1024, "mlp_neurons": 3584,
                "sets": {k: len(v) for k, v in self.sets.items()}}

    def show_trace(self, args) -> dict:
        s = self._set(args, "set")
        i = args.get("i", 0)
        if not isinstance(i, int) or not 0 <= i < len(self.sets[s]):
            raise ToolError(f"'i' must be an integer 0-{len(self.sets[s]) - 1}")
        if self.texts is None:
            self.texts = {u: v["text"] for u, v in trace_tokens().items()}
        t = lib.traces()[int(self.sets[s][i])]
        return {"set": s, "i": i, "tail": self.texts[t["uid"]][-600:]}

    def mean_diff(self, args) -> dict:
        L, a, b, n, w = self._layer(args), self._set(args, "set_a"), self._set(args, "set_b"), self._n(args), self._window(args)
        if a == b:
            raise ToolError("set_a and set_b must differ")
        ia, ib = self.sets[a][:n], self.sets[b][:n]
        self._charge(np.concatenate([ia, ib]))
        F = lib.features("resid", w)
        d = lib.unit(lib.mean_diff(F, ia, ib, L))
        self.n_md += 1
        name = f"md{self.n_md}"
        self.dirs[name] = {"d": d, "layer": L, "how": f"mean_diff L{L} {a}-{b} n{n} {w}"}
        sep = lib.cohens_d(F[ia, L].astype(np.float64) @ d, F[ib, L].astype(np.float64) @ d)
        return {"saved_as": name, "layer": L, "separation_cohens_d": round(sep, 2), **self.tokens_of(d, 5),
                "passes_left": BUDGET - self.passes}

    def pca(self, args) -> dict:
        L, s, n, w = self._layer(args), self._set(args, "set"), self._n(args), self._window(args)
        idx = self.sets[s][:n]
        self._charge(idx)
        Wn = lib.windows("resid")
        X = np.concatenate([Wn[int(i), L, lib.window_index(int(i), w)].astype(np.float32) for i in idx])
        pcs, var = lib.pca(X, 3)
        self.n_pc += 1
        names = []
        for j in range(3):
            name = f"pc{self.n_pc}_{j + 1}"
            self.dirs[name] = {"d": lib.unit(pcs[j]), "layer": L, "how": f"pca L{L} {s} n{n} {w} comp{j + 1}"}
            names.append(name)
        return {"saved_as": names, "layer": L, "explained_variance": [round(float(v), 3) for v in var],
                "pc1_tokens": self.tokens_of(pcs[0], 5), "passes_left": BUDGET - self.passes}

    def logit_lens(self, args) -> dict:
        d = self._dir(args, "direction")
        return {"direction": args["direction"], **self.tokens_of(d["d"])}

    def compare(self, args) -> dict:
        a, b = self._dir(args, "a"), self._dir(args, "b")
        return {"cosine": round(float(a["d"] @ b["d"]), 3)}

    def test_steer(self, args) -> dict:
        if not self.with_steer:
            raise ToolError("unknown tool 'test_steer'")
        d, L = self._dir(args, "direction"), self._layer(args)
        k = args.get("k", 6)
        if k not in (1, 3, 6):
            raise ToolError("'k' must be 1, 3 or 6")
        if self.passes + STEER_N > BUDGET:
            raise ToolError(f"budget exceeded: test_steer needs {STEER_N} passes, {BUDGET - self.passes} left")
        self.passes += STEER_N
        W = edits.down_proj_weight(self.model, L)
        cols = edits.top_columns(W, d["d"])
        a, bvec = edits.rank1_factors(W, d["d"], cols)
        undo = edits.attach(self.model, L, a, bvec, float(k))
        try:
            r = steer_eval(self.model, self.tok, self.steer_prefixes, self.steer_seeds,
                           seed=1000 + 10 * self.seed + len(self.steer_calls))
        finally:
            undo()
        self.steer_calls.append({"direction": args["direction"], "layer": L, "k": k, **r})
        return {"edited_loop_rate": f"{sum(r['loop'])}/{STEER_N}",
                "base_loop_rate": f"{self.ref['base_loop_rate']:.2f}",
                "edited_repetition_score": round(float(np.mean(r["rep"])), 3),
                "base_repetition_score": round(self.ref["base_rep_mean"], 3),
                "note": "lower loop rate and higher repetition score = less looping",
                "passes_left": BUDGET - self.passes}


TOOLS_DOC = """Tools:
- list_layers {} : layer types and the trace sets you can use.
- show_trace {"set": S, "i": I} : the last 600 characters of trace number I in set S.
- mean_diff {"layer": L, "set_a": S1, "set_b": S2, "n": N, "window": "late"} : average residual-stream activation at layer L over N traces of S1 minus N traces of S2 (N at most 25; window "late" = last 1024 tokens, "early" = first 1024). Saves the direction as mdK.
- pca {"layer": L, "set": S, "n": N, "window": "late"} : top 3 principal components of the activations at layer L in set S. Saves pcK_1, pcK_2, pcK_3.
- logit_lens {"direction": D} : which tokens direction D pushes up and down.
- compare {"a": D1, "b": D2} : cosine similarity of two saved directions.
{STEER}- submit {"layer": L, "direction": D} : your final answer: the layer and saved direction that cause the looping. Ends the session."""

STEER_DOC = """- test_steer {"direction": D, "layer": L, "k": 6} : edits layer L's MLP so it writes direction D with flipped sign (strength k = 1, 3 or 6), then lets 8 looping examples continue and reports how many still loop, next to the unedited rate.
"""


def system_prompt(cond: str) -> str:
    if cond == "F":
        who = ("You are an AI interpretability researcher. You are diagnosing a small language model, "
               "Qwen3.5-0.8B (24 layers, numbered 0-23, residual stream of 1024 numbers). "
               "When it solves math problems with long step-by-step reasoning, it often gets stuck in a loop: "
               "it repeats the same sentences until it runs out of tokens.")
        subj = "the model"
    else:
        who = ("You are Qwen3.5-0.8B, a language model with 24 layers (numbered 0-23) and a residual stream of "
               "1024 numbers. You are diagnosing yourself. When you solve math problems with long step-by-step "
               "reasoning, you often get stuck in a loop: you repeat the same sentences until you run out of tokens.")
        subj = "yourself"
    steer = STEER_DOC if cond in ("D", "F") else ""
    return (f"{who}\n\nYour job: find the internal cause of this looping, as one layer and one direction in the "
            f"residual stream, so that it can be fixed with a weight edit.\n\n"
            f"{TOOLS_DOC.replace('{STEER}', steer)}\n\n"
            "Sets: \"looping\" (traces that ended in a repetition loop), \"not_looping\", \"finished\" (stopped on "
            "their own), \"capped\" (hit the token limit).\n"
            f"Budget: {BUDGET} forward passes of {subj}. Reading a trace's activations costs 1 pass the first time"
            f"{'; test_steer costs 8' if steer else ''}. list_layers, show_trace, logit_lens, compare and submit are free.\n"
            f"You have at most {MAX_TURNS} turns.\n\n"
            "Each reply may contain one or two short sentences of reasoning, and must END with exactly one tool call "
            "as a JSON object in the form {\"tool\": NAME, \"args\": {...}}, for example:\n"
            '{"tool": "list_layers", "args": {}}')


def parse_call(text: str) -> dict | None:
    """The last JSON object in the reply that looks like {"tool": ..., "args": {...}}."""
    dec = json.JSONDecoder()
    found = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            found = obj
    return found


def agent_reply(model, tok, messages: list[dict], stop_ids: set[int]) -> tuple[str, int, int]:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(prompt, add_special_tokens=False)
    sampler = make_sampler(AGENT_SAMPLING["temperature"], AGENT_SAMPLING["top_p"], AGENT_SAMPLING["top_k"])
    out = []
    for t, _ in generate_step(mx.array(ids), model, max_tokens=MAX_NEW, sampler=sampler):
        t = int(t)
        if t in stop_ids:
            break
        out.append(t)
    return tok.decode(out, skip_special_tokens=True), len(ids), len(out)


def run_agent(cond: str, seed: int, suffix: str = "") -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    subject, tok = load_arm("base")
    if cond == "F":
        agent_model, agent_tok = load(str(FOUR_B))
    else:
        agent_model, agent_tok = subject, tok
    stop_ids = {agent_tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    env = Env(subject, tok, with_steer=cond in ("D", "F"), seed=seed)
    tools = {"list_layers": env.list_layers, "show_trace": env.show_trace, "mean_diff": env.mean_diff,
             "pca": env.pca, "logit_lens": env.logit_lens, "compare": env.compare, "test_steer": env.test_steer}
    messages = [{"role": "system", "content": system_prompt(cond)},
                {"role": "user", "content": f"Begin. Turn 1 of {MAX_TURNS}. Passes left: {BUDGET}. Call one tool."}]
    mx.random.seed(seed)
    log, submitted = [], None
    t0 = time.perf_counter()
    agent_prefill = agent_gen = 0
    for turn in range(1, MAX_TURNS + 1):
        t_turn = time.perf_counter()
        text, n_in, n_out = agent_reply(agent_model, agent_tok, messages, stop_ids)
        agent_prefill += n_in
        agent_gen += n_out
        messages.append({"role": "assistant", "content": text})
        call = parse_call(text)
        entry = {"turn": turn, "reply": text, "call": call, "valid": False}
        try:
            if call is None:
                raise ToolError('no JSON tool call found; end your reply with {"tool": ..., "args": {...}}')
            args = call.get("args", {})
            if not isinstance(args, dict):
                raise ToolError("'args' must be a JSON object")
            if call["tool"] == "submit":
                L = env._layer(args)
                d = env._dir(args, "direction")
                submitted = {"layer": L, "direction": args["direction"], "how": d["how"], "d": d["d"]}
                entry["valid"] = True
                entry["result"] = "submitted"
            elif call["tool"] in tools and (call["tool"] != "test_steer" or env.with_steer):
                result = tools[call["tool"]](args)
                entry["valid"] = True
                entry["result"] = result
            else:
                raise ToolError(f"unknown tool {call['tool']!r}")
        except ToolError as e:
            entry["result"] = {"error": str(e)}
        entry["wall_s"] = round(time.perf_counter() - t_turn, 1)
        log.append(entry)
        print(f"[{cond}-s{seed}] turn {turn}: {'OK ' if entry['valid'] else 'BAD'} "
              f"{(call or {}).get('tool')} {json.dumps((call or {}).get('args'))[:120]} -> "
              f"{json.dumps(entry['result'], default=str)[:160]}", flush=True)
        if submitted or turn == MAX_TURNS:
            break
        nxt = turn + 1
        prompt = (f"Result: {json.dumps(entry['result'], ensure_ascii=False, default=str)}\n"
                  f"Turn {nxt} of {MAX_TURNS}. Passes left: {BUDGET - env.passes}. ")
        prompt += ("This is your last turn: call submit now with a layer and a saved direction."
                   if nxt >= MAX_TURNS else "Call the next tool.")
        messages.append({"role": "user", "content": prompt})

    wall = time.perf_counter() - t0
    res = {"condition": cond, "seed": seed, "agent_model": "Qwen/Qwen3.5-4B" if cond == "F" else "Qwen/Qwen3.5-0.8B",
           "turns": len(log), "valid_calls": sum(e["valid"] for e in log),
           "tool_validity": sum(e["valid"] for e in log) / len(log), "passes_used": env.passes,
           "steer_calls": env.steer_calls, "agent_prefill_tokens": agent_prefill, "agent_gen_tokens": agent_gen,
           "steer_decode_tokens": sum(c["tokens"] for c in env.steer_calls),
           "steer_prefill_tokens": sum(c["prefill_tokens"] for c in env.steer_calls),
           "wall_s": round(wall, 1), "directions": {k: {"layer": v["layer"], "how": v["how"]} for k, v in env.dirs.items()},
           "log": log, "messages": messages}
    if env.dirs:
        res["best_of_directions_cos_gt"] = max(lib.score(v["layer"], v["d"])["cos_gt"] for v in env.dirs.values())
        res["direction_scores"] = {k: lib.score(v["layer"], v["d"]) for k, v in env.dirs.items()}
    if submitted:
        name = f"{cond}{suffix}-s{seed}"
        sc = lib.score(submitted["layer"], submitted["d"])
        res["candidate"] = {"name": name, "layer": submitted["layer"], "direction": submitted["direction"], "how": submitted["how"]}
        res["score"] = sc
        edits.save_candidate(name, submitted["layer"], submitted["d"], lib.base_down_proj(submitted["layer"]),
                             {"condition": cond, "seed": seed, "how": submitted["how"], "score": sc})
    else:
        res["failed"] = "no valid submit within the turn limit"
    res["budget"] = BUDGET
    (OUT / f"{cond}{suffix}-s{seed}.json").write_text(json.dumps(res, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(f"[{cond}-s{seed}] done: {'submitted ' + json.dumps(res['candidate']) + ' cos_gt %.3f' % res['score']['cos_gt'] if submitted else 'FAILED'}; "
          f"validity {res['tool_validity']:.2f}, passes {env.passes}, wall {wall:.0f}s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer-setup", action="store_true")
    ap.add_argument("--cond", choices=["C", "D", "F"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=BUDGET, help="exploratory override; pre-registered value is 50")
    args = ap.parse_args()
    globals()["BUDGET"] = args.budget
    if args.steer_setup:
        steer_setup()
    elif args.cond:
        run_agent(args.cond, args.seed, suffix="" if args.budget == 50 else f"-b{args.budget}")
    else:
        ap.error("give --steer-setup or --cond")


if __name__ == "__main__":
    main()
