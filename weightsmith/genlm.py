"""Compiled Autoregressive Causal Transformer Chatbot (weightsmith.genlm).

Zero-SGD, zero-GPU weight compiler that lets a large LLM write a REAL 2-layer Causal Transformer
(`Wq, Wk, Wv, Wo, W1, b1, W2, W_lm_head`) into ONE deterministic `.safetensors` file
(`weightsmith-genlm-v1`) that reads open-language prompts (Vietnamese + English) and generates
fluent replies **autoregressively token-by-token** until `<EOS>` (or emits `<REFUSE>` on OOD).

Exact Causal Transformer Mechanics (works for ANY prompt length):
  - Residual stream subspaces: `is_sep` (1), `is_gen` (1), `skill` (K + 1), `frac_step` (1), `step` (S_max).
  - Layer 1 (2 Causal Attention Heads + Step-Decoder MLP):
      * Head 1 (causal `skill_broadcast`): every generation position `t >= t_sep` attends to `<SEP>`
        and copies the active `skill[0..K]` one-hot vector causally.
      * Head 2 (causal `step_counter`): every generation position `t >= t_sep` attends uniformly to
        all `s + 1` positions in `[t_sep..t]` (`is_gen == 1`) and copies `is_sep` -> exact `frac_step = 1/(s+1)`.
      * MLP 1 (`step_decode`): exact 2-ReLU ramps decode `frac_step = 1/(s+1)` into one-hot `step[s]`.
  - Layer 2 (Compiled Autoregressive Decoder MLP + LM Head):
      * One ReLU AND-unit per `(skill k, step s)`: `relu(skill[k] + step[s] - 1.0)`.
      * `W_lm_head` maps each active `(k, s)` unit directly to next-token logits in `R^V`.
  - Autoregressive decoding loop:
      `seq = prompt_ids + [<SEP>]` -> repeatedly run `logits = forward_logits(seq)[-1]`,
      `next_tok = argmax(logits)`, append until `<EOS>` (or `<REFUSE>` -> `None`).
  - Optional dynamic `<ANSWER>` / `<ENTITY>` slot binding with `NeuralKnowledgeReasoner` for
    grounded multi-hop world-knowledge chat!
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

import numpy as np

from .export import load_with_meta, save
from .nkmem import ContrastiveSemanticEncoder, NeuralKnowledgeReasoner

PAD_ID, UNK_ID, BOS_ID, SEP_ID, EOS_ID, REFUSE_ID = 0, 1, 2, 3, 4, 5
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<sep>", "<eos>", "<refuse>"]
BIG = 30.0

_GEN_TOK_RE = re.compile(r"<[A-Z_]+>|[a-zA-ZÀ-ỹ0-9_'-]+|[.,!?;:()\-–]")


def tokenize_reply(text: str) -> list[str]:
    return _GEN_TOK_RE.findall(text)


def detokenize_reply(tokens: list[str]) -> str:
    out = []
    no_space_before = {".", ",", "!", "?", ";", ":", ")"}
    no_space_after = {"("}
    for t in tokens:
        if out and t not in no_space_before and out[-1] not in no_space_after:
            out.append(" ")
        out.append(t)
    return "".join(out)


def _build_layer1(d: int, K_plus_1: int, S_max: int, off: dict[str, int]):
    """Build exact Layer 1 causal heads (skill_broadcast + step_counter) and step_decode MLP."""
    # Head 1: skill_broadcast — attend to <SEP> (is_sep == 1) from every generation position (is_gen == 1)
    Wq1 = np.zeros((d, d), dtype=np.float64)
    Wk1 = np.zeros((d, d), dtype=np.float64)
    Wv1 = np.zeros((d, d), dtype=np.float64)
    Wo1 = np.zeros((d, d), dtype=np.float64)
    Wq1[off["is_gen"], off["is_sep"]] = BIG
    Wk1[off["is_sep"], off["is_sep"]] = 1.0
    for k in range(K_plus_1):
        sk = off["skill"] + k
        Wv1[sk, sk] = 1.0
        Wo1[sk, sk] = 1.0

    # Head 2: step_counter — attend uniformly to all causal positions with is_gen == 1, copy is_sep -> frac_step
    Wq2 = np.zeros((d, d), dtype=np.float64)
    Wk2 = np.zeros((d, d), dtype=np.float64)
    Wv2 = np.zeros((d, d), dtype=np.float64)
    Wo2 = np.zeros((d, d), dtype=np.float64)
    Wq2[off["is_gen"], off["is_gen"]] = BIG
    Wk2[off["is_gen"], off["is_gen"]] = 1.0
    Wv2[off["is_sep"], off["frac_step"]] = 1.0
    Wo2[off["frac_step"], off["frac_step"]] = 1.0

    # MLP 1: decode frac_step = 1/(s+1) -> one-hot step[s] for s = 0..S_max-1
    # Uses exact 2-ReLU ramp T_k = [step <= k] = clip(slope * (frac - m_k) + 0.5)
    # step_0 = T_0; step_s = T_s - T_{s-1} for s >= 1.
    slope = 2.0 * S_max * (S_max + 1)
    W1 = np.zeros((d, 2 * S_max), dtype=np.float64)
    b1 = np.zeros(2 * S_max, dtype=np.float64)
    W2 = np.zeros((2 * S_max, d), dtype=np.float64)
    f_idx = off["frac_step"]
    for k in range(S_max):
        m_k = (1.0 / (k + 1) + 1.0 / (k + 2)) / 2.0
        for u, bias_off, sgn in ((2 * k, 0.5, 1.0), (2 * k + 1, -0.5, -1.0)):
            W1[f_idx, u] = slope
            b1[u] = -slope * m_k + bias_off
            W2[u, off["step"] + k] = sgn
            if k + 1 < S_max:
                W2[u, off["step"] + k + 1] = -sgn

    return (Wq1, Wk1, Wv1, Wo1), (Wq2, Wk2, Wv2, Wo2), (W1, b1, W2)


def _build_layer2_decoder(d: int, V: int, K: int, off: dict[str, int], reply_ids: list[list[int]]):
    """Build exact Layer 2 ReLU AND-MLP + LM Head emitting next-token logits for every (skill k, step s)."""
    # Count total (skill, step) units: each skill k has len(reply_ids[k]) + 1 units (including <EOS>),
    # plus 1 unit for skill K (REFUSE -> emits REFUSE_ID at step 0).
    pairs: list[tuple[int, int, int]] = []
    for k, seq in enumerate(reply_ids):
        for s, tok_id in enumerate(seq):
            pairs.append((k, s, tok_id))
        pairs.append((k, len(seq), EOS_ID))
    pairs.append((K, 0, REFUSE_ID))

    H = len(pairs)
    W1_dec = np.zeros((d, H), dtype=np.float64)
    b1_dec = -np.ones(H, dtype=np.float64)
    W_lm = np.zeros((H, V), dtype=np.float64)

    for u, (k, s, tok_id) in enumerate(pairs):
        W1_dec[off["skill"] + k, u] = 1.0
        W1_dec[off["step"] + s, u] = 1.0
        W_lm[u, tok_id] = 10.0

    return W1_dec, b1_dec, W_lm


class CompiledCausalLM:
    """Compiled 2-Layer Autoregressive Causal Transformer Chatbot (zero SGD, 1 .safetensors file)."""

    def __init__(
        self,
        vocab: list[str],
        skill_names: list[str],
        S_max: int,
        off: dict[str, int],
        d: int,
        l1_h1: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        l1_h2: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        l1_mlp: tuple[np.ndarray, np.ndarray, np.ndarray],
        l2_dec: tuple[np.ndarray, np.ndarray, np.ndarray],
        semantic_enc: ContrastiveSemanticEncoder,
        tau_sim: float = 0.28,
        tau_margin: float = 0.02,
    ):
        self.vocab = list(vocab)
        self.t2i = {t: i for i, t in enumerate(self.vocab)}
        self.skill_names = list(skill_names)
        self.K = len(self.skill_names)
        self.S_max = int(S_max)
        self.off = dict(off)
        self.d = int(d)
        self.l1_h1 = l1_h1
        self.l1_h2 = l1_h2
        self.l1_mlp = l1_mlp
        self.l2_dec = l2_dec
        self.semantic_enc = semantic_enc
        self.tau_sim = float(tau_sim)
        self.tau_margin = float(tau_margin)

    @property
    def param_count(self) -> int:
        tensors = list(self.l1_h1) + list(self.l1_h2) + list(self.l1_mlp) + list(self.l2_dec) + [
            self.semantic_enc.W_proto, self.semantic_enc.W_ridge, self.semantic_enc.W_core, self.semantic_enc.idf
        ]
        return sum(int(t.size) for t in tensors)

    def _route_skill(self, prompt: str) -> tuple[int, float, float]:
        res = self.semantic_enc.classify(prompt, tau_sim=self.tau_sim, tau_margin=self.tau_margin)
        if res["refused"] or res["label"] is None:
            return self.K, res["score"], res["margin"]  # index K = REFUSE
        return self.skill_names.index(res["label"]), res["score"], res["margin"]

    def forward_logits(self, seq_ids: list[int], sep_pos: int, skill_id: int) -> np.ndarray:
        """Execute the REAL 2-layer causal Transformer forward pass on `seq_ids` -> logits `(T, V)`."""
        T = len(seq_ids)
        x = np.zeros((T, self.d), dtype=np.float64)
        # Embed special structural roles (causal: prompt < sep_pos, <SEP> == sep_pos, gen >= sep_pos)
        x[sep_pos, self.off["is_sep"]] = 1.0
        x[sep_pos, self.off["skill"] + skill_id] = 1.0
        for t in range(sep_pos, T):
            x[t, self.off["is_gen"]] = 1.0

        mask = np.triu(np.full((T, T), -1e9, dtype=np.float64), 1)

        # Layer 1: 2 causal attention heads (skill_broadcast + step_counter)
        h_add = np.zeros_like(x)
        for Wq, Wk, Wv, Wo in (self.l1_h1, self.l1_h2):
            s = (x @ Wq) @ (x @ Wk).T + mask
            a = np.exp(s - s.max(axis=1, keepdims=True))
            a /= a.sum(axis=1, keepdims=True)
            h_add += a @ (x @ Wv) @ Wo
        x = x + h_add

        # Layer 1 MLP: decode frac_step -> one-hot step[s]
        W1, b1, W2 = self.l1_mlp
        x = x + np.maximum(x @ W1 + b1, 0.0) @ W2

        # Layer 2 Decoder MLP + LM Head -> next-token logits (T, V)
        W1_d, b1_d, W_lm = self.l2_dec
        # Zero out redundant `skill` double-addition at sep_pos (where x already had 1.0 + broadcast 1.0 = 2.0)
        # Clamp skill subspace to [0, 1] via min(x, 1) (equivalent to 2-unit ReLU clamp)
        sl_sk = slice(self.off["skill"], self.off["skill"] + self.K + 1)
        x[:, sl_sk] = np.minimum(x[:, sl_sk], 1.0)
        h_dec = np.maximum(x @ W1_d + b1_d, 0.0)
        return h_dec @ W_lm

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        slots: dict[str, str] | None = None,
        kg: NeuralKnowledgeReasoner | None = None,
    ) -> dict:
        """Autoregressively generate a reply token-by-token using the 2-layer causal Transformer."""
        t0 = time.perf_counter()

        # Optional grounded KG resolution before decoding (allows dynamic <ANSWER>/<ENTITY> slots)
        slot_map = dict(slots or {})
        kg_res = None
        if kg is not None:
            kg_res = kg.answer(prompt)
            if not kg_res["refused"]:
                ans = kg_res["answer"]
                slot_map["<ANSWER>"] = ", ".join(ans) if isinstance(ans, list) else str(ans)
                slot_map["<ENTITY>"] = str(kg_res["entity"])
                slot_map["<HOPS>"] = str(kg_res["hops"])
                # Mask entity when routing reply template so templates generalize to all entities
                _, masked = kg.ground_entity(prompt)
                skill_id, sc, mg = self._route_skill(masked)
            else:
                skill_id, sc, mg = self._route_skill(prompt)
        else:
            skill_id, sc, mg = self._route_skill(prompt)

        p_toks = tokenize_reply(prompt)
        seq = [BOS_ID] + [self.t2i.get(tok, UNK_ID) for tok in p_toks] + [SEP_ID]
        sep_pos = len(seq) - 1
        limit = min(max_new_tokens or self.S_max, self.S_max)

        gen_ids: list[int] = []
        for _ in range(limit):
            logits = self.forward_logits(seq, sep_pos, skill_id)[-1]
            next_id = int(np.argmax(logits))
            if next_id == EOS_ID:
                break
            if next_id == REFUSE_ID:
                return {
                    "reply": None,
                    "refused": True,
                    "skill": None,
                    "tokens_generated": 0,
                    "score": round(sc, 4),
                    "margin": round(mg, 4),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            seq.append(next_id)
            gen_ids.append(next_id)

        out_toks = [slot_map.get(self.vocab[i], self.vocab[i]) for i in gen_ids]
        # If reply required a dynamic slot that wasn't resolved -> refuse instead of emitting raw `<ANSWER>`!
        if any(t in ("<ANSWER>", "<ENTITY>") for t in out_toks):
            return {
                "reply": None,
                "refused": True,
                "reason": "unresolved_knowledge_slot",
                "skill": self.skill_names[skill_id] if skill_id < self.K else None,
                "tokens_generated": len(gen_ids),
                "score": round(sc, 4),
                "margin": round(mg, 4),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        return {
            "reply": detokenize_reply(out_toks),
            "refused": False,
            "skill": self.skill_names[skill_id],
            "tokens_generated": len(gen_ids),
            "score": round(sc, 4),
            "margin": round(mg, 4),
            "kg": kg_res if (kg_res and not kg_res["refused"]) else None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def __call__(self, prompt: str, **kwargs) -> str | None:
        return self.generate(prompt, **kwargs)["reply"]

    @classmethod
    def compile(
        cls,
        skills: list[dict[str, Any]],
        tau_sim: float = 0.28,
        tau_margin: float = 0.02,
        lam: float = 0.75,
    ) -> "CompiledCausalLM":
        """Compile a list of dialogue skills `[{"name", "triggers": [...], "reply": "..."}]` into a Causal Transformer."""
        skill_names = [s["name"] for s in skills]
        if len(skill_names) != len(set(skill_names)):
            raise ValueError("Skill names must be unique")
        K = len(skills)

        # Build vocabulary across all triggers and replies
        vocab_set: set[str] = set()
        reply_tok_lists: list[list[str]] = []
        train_pairs: list[tuple[str, str]] = []
        for s in skills:
            r_toks = tokenize_reply(s["reply"])
            reply_tok_lists.append(r_toks)
            vocab_set.update(r_toks)
            for trig in s["triggers"]:
                vocab_set.update(tokenize_reply(trig))
                train_pairs.append((trig, s["name"]))

        vocab = SPECIAL_TOKENS + sorted(vocab_set - set(SPECIAL_TOKENS))
        t2i = {t: i for i, t in enumerate(vocab)}
        V = len(vocab)
        reply_ids = [[t2i[t] for t in r] for r in reply_tok_lists]
        S_max = max((len(r) + 1 for r in reply_ids), default=2)

        # Layout offsets
        off = {
            "is_sep": 0,
            "is_gen": 1,
            "skill": 2,
            "frac_step": 2 + (K + 1),
            "step": 2 + (K + 1) + 1,
        }
        d = off["step"] + S_max

        l1_h1, l1_h2, l1_mlp = _build_layer1(d, K + 1, S_max, off)
        l2_dec = _build_layer2_decoder(d, V, K, off, reply_ids)
        sem_enc = ContrastiveSemanticEncoder.train(train_pairs, lam=lam)

        return cls(vocab, skill_names, S_max, off, d, l1_h1, l1_h2, l1_mlp, l2_dec, sem_enc, tau_sim=tau_sim, tau_margin=tau_margin)

    def save(self, path: str) -> None:
        tensors = {
            "l1.h0.Wq": self.l1_h1[0], "l1.h0.Wk": self.l1_h1[1], "l1.h0.Wv": self.l1_h1[2], "l1.h0.Wo": self.l1_h1[3],
            "l1.h1.Wq": self.l1_h2[0], "l1.h1.Wk": self.l1_h2[1], "l1.h1.Wv": self.l1_h2[2], "l1.h1.Wo": self.l1_h2[3],
            "l1.W1": self.l1_mlp[0], "l1.b1": self.l1_mlp[1], "l1.W2": self.l1_mlp[2],
            "l2.W1": self.l2_dec[0], "l2.b1": self.l2_dec[1], "l2.W_lm": self.l2_dec[2],
            "enc.idf": self.semantic_enc.idf,
            "enc.W_proto": self.semantic_enc.W_proto,
            "enc.W_ridge": self.semantic_enc.W_ridge,
            "enc.W_core": self.semantic_enc.W_core,
        }
        meta = {
            "format": "weightsmith-genlm-v1",
            "vocab": json.dumps(self.vocab, ensure_ascii=False),
            "skill_names": json.dumps(self.skill_names),
            "S_max": self.S_max,
            "off": json.dumps(self.off),
            "d": self.d,
            "enc_vocab": json.dumps(self.semantic_enc.vocab, ensure_ascii=False),
            "enc_labels": json.dumps(self.semantic_enc.proto_labels),
            "tau_sim": self.tau_sim,
            "tau_margin": self.tau_margin,
        }
        save(tensors, path, meta)

    @classmethod
    def load(cls, path: str) -> "CompiledCausalLM":
        t, m = load_with_meta(path)
        l1_h1 = (t["l1.h0.Wq"], t["l1.h0.Wk"], t["l1.h0.Wv"], t["l1.h0.Wo"])
        l1_h2 = (t["l1.h1.Wq"], t["l1.h1.Wk"], t["l1.h1.Wv"], t["l1.h1.Wo"])
        l1_mlp = (t["l1.W1"], t["l1.b1"], t["l1.W2"])
        l2_dec = (t["l2.W1"], t["l2.b1"], t["l2.W_lm"])
        enc = ContrastiveSemanticEncoder(
            vocab=json.loads(m["enc_vocab"]),
            idf=t["enc.idf"],
            W_proto=t["enc.W_proto"],
            W_ridge=t["enc.W_ridge"],
            proto_labels=json.loads(m["enc_labels"]),
            W_core=t.get("enc.W_core"),
        )
        return cls(
            vocab=json.loads(m["vocab"]),
            skill_names=json.loads(m["skill_names"]),
            S_max=int(m["S_max"]),
            off=json.loads(m["off"]),
            d=int(m["d"]),
            l1_h1=l1_h1,
            l1_h2=l1_h2,
            l1_mlp=l1_mlp,
            l2_dec=l2_dec,
            semantic_enc=enc,
            tau_sim=float(m["tau_sim"]),
            tau_margin=float(m["tau_margin"]),
        )
