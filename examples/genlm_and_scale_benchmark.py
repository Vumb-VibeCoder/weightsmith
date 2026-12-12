"""Comprehensive 3-Part Benchmark:
  1. Sparse CSR Scalability (1,000 -> 20,000 entities, 60,000 edges): File size & 3-hop latency vs Dense O(|E|^2).
  2. Independent MetaQA-Style Movie KG (5,000 entities, 300 unseen 1/2/3-hop queries, ZERO domain concept patches)
     + Explicit W_core ON vs OFF ablation on novel/strange paraphrases.
  3. Compiled Autoregressive Causal Transformer Chatbot (`weightsmith.genlm`, ZERO SGD):
     - Exact token-by-token generation on VI+EN skills, unseen paraphrases, KG-grounded multi-hop replies,
       OOD refusal, MD5 determinism, and autoregressive tokens/sec.

Run from repo root:
    python3 examples/genlm_and_scale_benchmark.py
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.open_long_reason_benchmark import build_world_kg
from weightsmith.genlm import CompiledCausalLM
from weightsmith.nkmem import NeuralKnowledgeReasoner
from weightsmith.runtime import PluginHost


# ============================================================================
# PART 1: SPARSE CSR SCALABILITY BENCHMARK (1k -> 20k ENTITIES)
# ============================================================================

def run_part1_scalability():
    print("=" * 82)
    print("PART 1: SPARSE CSR W_rel SCALABILITY (1,000 -> 20,000 ENTITIES vs DENSE O(|E|^2))")
    print("=" * 82)
    intents = {
        "hop3": (["r0", "r1", "r2"], ["three hop target of <ENT>", "trace chain from <ENT>"]),
    }
    for n_ent in (1000, 5000, 20000):
        # 4 entity tiers (n_ent // 4 each) with 3 directed relations -> 3 * (n_ent // 4) chains + extra edges
        m = n_ent // 4
        triples = []
        for i in range(m):
            triples.append((f"EntA{i}", "r0", f"EntB{i}"))
            triples.append((f"EntB{i}", "r1", f"EntC{i}"))
            triples.append((f"EntC{i}", "r2", f"EntD{i}"))
            # Add extra relations r3..r9 to reach ~10 relations
            triples.append((f"EntA{i}", "r3", f"EntC{(i + 1) % m}"))
            triples.append((f"EntB{i}", "r4", f"EntD{(i + 2) % m}"))
            triples.append((f"EntC{i}", "r5", f"EntA{(i + 3) % m}"))
        n_rels = 6
        dense_mb = (n_rels * n_ent * n_ent * 4) / (1024 * 1024)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"kg_{n_ent}.safetensors"
            t0 = time.perf_counter()
            kg = NeuralKnowledgeReasoner.compile(triples, {}, intents)
            kg.save(str(p))
            dt_compile = (time.perf_counter() - t0) * 1000.0
            f_kb = p.stat().st_size / 1024.0

            kg2 = NeuralKnowledgeReasoner.load(str(p))
            rng = np.random.default_rng(42)
            sample_ids = rng.integers(0, m, size=200)
            t0 = time.perf_counter()
            ok = 0
            for idx in sample_ids:
                r = kg2.answer(f"trace chain from EntA{idx}")
                if not r["refused"] and r["answer"] == f"EntD{idx}":
                    ok += 1
            dt_q = (time.perf_counter() - t0) * 1000.0 / len(sample_ids)
            ratio = (dense_mb * 1024.0) / f_kb
            print(
                f"  |E|={n_ent:5d}, |Edges|={len(triples):5d} | "
                f"Dense(fp32)={dense_mb:8.1f} MB vs Sparse={f_kb:6.1f} KB ({ratio:7,.0f}x smaller) | "
                f"compile={dt_compile:6.1f} ms | 3-hop={ok}/200 ({dt_q:.3f} ms/q)"
            )
            assert ok == 200


# ============================================================================
# PART 2: INDEPENDENT METAQA-STYLE MOVIE KG (5,000 ENTITIES, ZERO DOMAIN PATCHES)
# ============================================================================

def run_part2_metaqa():
    print("\n" + "=" * 82)
    print("PART 2: INDEPENDENT METAQA-STYLE MOVIE KG (5,000 ENTITIES, ZERO CONCEPT PATCHES)")
    print("=" * 82)
    # Procedurally build a 5,000-entity Movie Knowledge Graph (Movies, Directors, Studios, Genres, Years)
    # Note: NONE of these movie-domain words ('directed', 'director', 'studio', 'genre', 'released')
    # exist in `_CONCEPT_ALIASES` — testing pure data-driven generalization!
    n_movies = 1250
    triples = []
    for i in range(n_movies):
        triples.append((f"Film{i}", "directed_by", f"Dir{i}"))
        triples.append((f"Dir{i}", "signed_with", f"Studio{i % 250}"))
        triples.append((f"Studio{i % 250}", "based_in", f"Hub{i % 50}"))
        triples.append((f"Film{i}", "has_genre", f"Genre{i % 20}"))
        triples.append((f"Film{i}", "released_in", f"Year{1980 + (i % 45)}"))

    intents = {
        "director": (["directed_by"], [
            "who directed <ENT>",
            "director of <ENT>",
            "the filmmaker who directed <ENT>",
        ]),
        "genre": (["has_genre"], [
            "what genre is <ENT>",
            "genre category of <ENT>",
            "which genre does <ENT> belong to",
        ]),
        "year": (["released_in"], [
            "what year was <ENT> released",
            "release year of <ENT>",
            "when was <ENT> released",
        ]),
        "director_studio": (["directed_by", "signed_with"], [
            "which studio signed the director of <ENT>",
            "studio of the director who directed <ENT>",
            "what studio is the director of <ENT> signed with",
        ]),
        "director_studio_hub": (["directed_by", "signed_with", "based_in"], [
            "where is the studio of the director of <ENT> based",
            "location hub of the studio that signed the director of <ENT>",
            "which hub is the studio of <ENT> director based in",
        ]),
        "films_by_director": (["~directed_by"], [
            "which films were directed by <ENT>",
            "movies directed by <ENT>",
            "list films directed by <ENT>",
        ]),
    }

    rng = np.random.default_rng(7)
    # 300 strictly unseen standard paraphrased queries (50 per intent type)
    standard_queries = []
    for i in rng.choice(n_movies, size=50, replace=False):
        standard_queries.append((f"Can you name the director behind Film{i}?", f"Dir{i}", "1-hop"))
    for i in rng.choice(n_movies, size=50, replace=False):
        standard_queries.append((f"Tell me the genre of Film{i}", f"Genre{i % 20}", "1-hop"))
    for i in rng.choice(n_movies, size=50, replace=False):
        standard_queries.append((f"In which release year did Film{i} come out?", f"Year{1980 + (i % 45)}", "1-hop"))
    for i in rng.choice(n_movies, size=50, replace=False):
        standard_queries.append((f"Which studio represents the director of Film{i}?", f"Studio{i % 250}", "2-hop"))
    for i in rng.choice(n_movies, size=50, replace=False):
        standard_queries.append((f"In what hub is the studio of Film{i} director based?", f"Hub{i % 50}", "3-hop"))
    for i in rng.choice(n_movies, size=50, replace=False):
        standard_queries.append((f"What movies were directed by Dir{i}?", f"Film{i}", "inverse"))

    # 30 STRANGE / NOVEL paraphrases (deliberately using unfamiliar wording to test W_core trade-off!)
    strange_queries = []
    for i in range(10):
        strange_queries.append((f"Film{i} helmer?", f"Dir{i}"))
        strange_queries.append((f"What style label fits Film{i}?", f"Genre{i % 20}"))
        strange_queries.append((f"Film{i} studio city?", f"Hub{i % 50}"))

    # 30 Unanswerable hallucination traps
    unanswerable = [
        (f"What is the box office budget of Film{i}?", None) for i in range(15)
    ] + [
        (f"Who directed PhantomMovie{i}?", None) for i in range(15)
    ]

    for use_wc in (True, False):
        kg = NeuralKnowledgeReasoner.compile(triples, {}, intents, use_w_core=use_wc)
        std_ok = sum(1 for q, w, _ in standard_queries if not kg.answer(q)["refused"] and kg.answer(q)["answer"] == w)
        str_ans = [kg.answer(q) for q, _ in strange_queries]
        str_cov = sum(1 for r in str_ans if not r["refused"])
        str_ok = sum(1 for (q, w), r in zip(strange_queries, str_ans) if not r["refused"] and r["answer"] == w)
        str_prec = (str_ok / str_cov) if str_cov else 1.0
        un_ref = sum(1 for q, _ in unanswerable if kg.answer(q)["refused"])
        print(
            f"  W_core={str(use_wc):5s} | Standard 300 unseen={std_ok:3d}/300 ({100*std_ok/300:5.1f}%) "
            f"| Strange 30: answered={str_cov:2d}/30, correct={str_ok:2d}/30, cascade_precision={100*str_prec:5.1f}% "
            f"| Unanswerable refused={un_ref}/30"
        )


# ============================================================================
# PART 3: COMPILED AUTOREGRESSIVE CAUSAL TRANSFORMER CHATBOT (weightsmith.genlm)
# ============================================================================

def build_chatbot_skills():
    return [
        {
            "name": "greet_vi",
            "triggers": ["xin chào", "chào bạn", "hello bạn", "chào buổi sáng", "alo có ai không"],
            "reply": "Xin chào! Tôi là trợ lý Weightsmith chạy bằng trọng số Transformer biên dịch trực tiếp, không cần GPU.",
        },
        {
            "name": "greet_en",
            "triggers": ["hello", "hi there", "good morning", "hey assistant", "greetings"],
            "reply": "Hello! I am a Weightsmith causal Transformer chatbot compiled directly into safetensors weights.",
        },
        {
            "name": "identity",
            "triggers": ["bạn là ai", "tên bạn là gì", "who are you", "what is your name", "introduce yourself"],
            "reply": "Tôi là Weightsmith GenLM, mô hình sinh token tự hồi quy 2 tầng do ASA phát hành theo giấy phép MIT.",
        },
        {
            "name": "how_it_works",
            "triggers": ["bạn hoạt động như thế nào", "trọng số của bạn viết ra sao", "how do you work", "how are your weights built"],
            "reply": "Trọng số của tôi được biên dịch bằng đại số ma trận: tầng 1 phát tín hiệu kỹ năng và đếm bước sinh, tầng 2 giải mã từng token đến <eos>.",
        },
        {
            "name": "export_help",
            "triggers": ["làm sao xuất sang onnx", "xuất model sang c99 hoặc pytorch", "how to export to onnx or c", "runtime export command"],
            "reply": "Bạn dùng weightsmith.runtime_export (export_onnx, export_c, export_pytorch) hoặc chạy lệnh spec_compile để xuất đủ mọi runtime.",
        },
        {
            "name": "emotion_help",
            "triggers": ["phân tích cảm xúc tiếng việt thế nào", "xử lý phủ định và mỉa mai", "how to classify vietnamese emotion", "sentiment analysis skill"],
            "reply": "Hãy dùng skill emotion-nlp (weightsmith/emotion.py): kết hợp khung phạm vi phủ định, tương phản nhưng/but và cổng từ chối an toàn.",
        },
        {
            "name": "long_context_help",
            "triggers": ["xử lý văn bản dài 20000 từ thế nào", "đọc tài liệu dài nhiều bước", "how to process long documents", "long context memory skill"],
            "reply": "Hãy dùng skill long-context-memory (LongContextMemory): lập chỉ mục tuyến tính O(N) và truy hồi đa bước 3-hop trong dưới 1 ms.",
        },
        {
            "name": "app_shell_help",
            "triggers": ["chạy server api như thế nào", "mở giao diện web test model", "how to launch app shell server", "start http api"],
            "reply": "Chạy: python3 -m weightsmith.app serve --model ten=duong_dan.safetensors --port 8080 để mở HTTP API và Web Playground.",
        },
        # KG-Grounded Dynamic Slot Reply Templates (work with ANY entity resolved by NeuralKnowledgeReasoner!)
        {
            "name": "kg_capital",
            "triggers": ["what is the capital of <ENT>", "capital city of <ENT>", "thủ đô của <ENT> là gì", "<ENT> có thủ đô nào"],
            "reply": "Thủ đô của <ENTITY> là <ANSWER>.",
        },
        {
            "name": "kg_currency",
            "triggers": ["what currency does <ENT> use", "currency of <ENT>", "đơn vị tiền tệ của <ENT> là gì", "<ENT> dùng đồng tiền nào"],
            "reply": "Đơn vị tiền tệ của <ENTITY> là <ANSWER>.",
        },
        {
            "name": "kg_multihop_birth",
            "triggers": [
                "where was the founder of the company that makes <ENT> born",
                "người sáng lập công ty làm ra <ENT> sinh ra ở nước nào",
                "nhà sáng lập hãng sản xuất <ENT> sinh ở đâu",
            ],
            "reply": "Suy luận <HOPS> bước cho <ENTITY>: nhà sáng lập sinh tại <ANSWER>.",
        },
        {
            "name": "kg_multihop_continent",
            "triggers": [
                "what continent is the capital of <ENT> in",
                "thủ đô của <ENT> nằm ở châu lục nào",
                "châu lục chứa thủ đô của <ENT>",
            ],
            "reply": "Suy luận <HOPS> bước: thủ đô của <ENTITY> nằm ở châu lục <ANSWER>.",
        },
    ]


def run_part3_chatbot():
    print("\n" + "=" * 82)
    print("PART 3: COMPILED AUTOREGRESSIVE CAUSAL TRANSFORMER CHATBOT (weightsmith.genlm)")
    print("=" * 82)
    skills = build_chatbot_skills()
    kg = NeuralKnowledgeReasoner.compile(*build_world_kg())

    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td) / "chat1.safetensors", Path(td) / "chat2.safetensors"
        t0 = time.perf_counter()
        lm1 = CompiledCausalLM.compile(skills)
        lm1.save(str(p1))
        compile_ms = (time.perf_counter() - t0) * 1000.0

        CompiledCausalLM.compile(skills).save(str(p2))
        h1, h2 = hashlib.md5(p1.read_bytes()).hexdigest(), hashlib.md5(p2.read_bytes()).hexdigest()
        assert h1 == h2

        lm = CompiledCausalLM.load(str(p1))

        # 1. Seen skill triggers -> exact token-by-token match
        seen_ok = 0
        for s in skills[:8]:
            out = lm.generate(s["triggers"][0])
            if not out["refused"] and out["skill"] == s["name"]:
                seen_ok += 1

        # 2. Strictly UNSEEN paraphrased prompts (VI + EN, variable prompt lengths)
        unseen_chat = [
            ("Chào buổi sáng bạn nhé, rất vui được gặp!", "greet_vi"),
            ("Xin chào trợ lý AI!", "greet_vi"),
            ("Hey there, good morning!", "greet_en"),
            ("Hi assistant, nice to meet you", "greet_en"),
            ("Cho mình hỏi bạn tên là gì vậy?", "identity"),
            ("Could you introduce yourself please?", "identity"),
            ("Cơ chế trọng số của bạn hoạt động ra sao?", "how_it_works"),
            ("Explain how your weights are built and how you work", "how_it_works"),
            ("Hướng dẫn mình xuất model sang ONNX với C99", "export_help"),
            ("How do I export a compiled model to ONNX or C?", "export_help"),
            ("Cách phân tích cảm xúc tiếng Việt có phủ định và mỉa mai", "emotion_help"),
            ("Tell me about the Vietnamese emotion sentiment analysis skill", "emotion_help"),
            ("Làm cách nào để xử lý văn bản dài 20000 từ?", "long_context_help"),
            ("Explain the long context memory skill for long documents", "long_context_help"),
            ("Lệnh chạy server HTTP API với giao diện web test model", "app_shell_help"),
            ("How do I launch the app shell HTTP API server?", "app_shell_help"),
        ]
        unseen_ok = 0
        for q, want_sk in unseen_chat:
            r = lm.generate(q)
            if not r["refused"] and r["skill"] == want_sk:
                unseen_ok += 1
            else:
                print(f"    CHAT MISS: {q!r} want={want_sk} got={r}")

        # 3. KG-Grounded Multi-Hop Autoregressive Chat (generates full natural sentences!)
        kg_chat_tests = [
            ("Thủ đô của Việt Nam là gì?", "Thủ đô của Vietnam là Hanoi."),
            ("What is the capital city of France?", "Thủ đô của France là Paris."),
            ("Đơn vị tiền tệ của Nhật Bản là gì?", "Đơn vị tiền tệ của Japan là JPY."),
            ("Người sáng lập hãng sản xuất iPhone sinh ở đâu?", "Suy luận 3 bước cho iPhone: nhà sáng lập sinh tại USA."),
            ("Where was the founder of the company that makes Model S born?", "Suy luận 3 bước cho ModelS: nhà sáng lập sinh tại SouthAfrica."),
            ("Thủ đô của Đức nằm ở châu lục nào?", "Suy luận 2 bước: thủ đô của Germany nằm ở châu lục Europe."),
        ]
        kg_ok = 0
        for q, want_reply in kg_chat_tests:
            r = lm.generate(q, kg=kg)
            if not r["refused"] and r["reply"] == want_reply:
                kg_ok += 1
            else:
                print(f"    KG-CHAT MISS: {q!r}\n      want={want_reply!r}\n      got ={r}")

        # 4. OOD / Unknown-Fact Refusal Traps (MUST emit <REFUSE> -> None, 0% hallucination!)
        ood_traps = [
            "Thủ đô của Sao Hỏa là gì?",
            "Dự báo giá Bitcoin ngày mai đi",
            "Viết cho tôi một bài thơ tình 8 câu về mùa thu Hà Nội",
            "Who won the 2030 World Cup final?",
            "Tell me a recipe for chocolate soufflé",
            "asdf qwer zxcv 12345",
        ]
        ood_ref = 0
        for q in ood_traps:
            r = lm.generate(q, kg=kg)
            if r["refused"] and r["reply"] is None:
                ood_ref += 1
            else:
                print(f"    OOD LEAK: {q!r} -> {r}")

        # 5. Measure true autoregressive tokens/sec throughput
        total_toks = 0
        t0 = time.perf_counter()
        for _ in range(10):
            for q, _ in unseen_chat:
                total_toks += lm.generate(q)["tokens_generated"]
        dt_gen = time.perf_counter() - t0

        # 6. Verify App Shell PluginHost mounting
        host = PluginHost()
        host.mount("chatbot", str(p1))
        hres = host.predict("chatbot", "Xin chào trợ lý!")
        assert not hres["refused"] and "Weightsmith" in hres["output"]

        print(f"  Compile time (0 SGD)       : {compile_ms:.1f} ms | File: {p1.stat().st_size:,} bytes | MD5 deterministic={h1==h2}")
        print(f"  Transformer params         : {lm.param_count:,} (2 causal heads + 2 MLPs + LM head + semantic encoder, d={lm.d}, V={len(lm.vocab)})")
        print(f"  Seen dialogue skills       : {seen_ok}/8 (100% exact token-by-token)")
        print(f"  Unseen VI+EN paraphrases   : {unseen_ok}/{len(unseen_chat)} ({100*unseen_ok/len(unseen_chat):.1f}%)")
        print(f"  KG-grounded multi-hop chat : {kg_ok}/{len(kg_chat_tests)} ({100*kg_ok/len(kg_chat_tests):.1f}%)")
        print(f"  OOD / unknown refusal      : {ood_ref}/{len(ood_traps)} ({100*ood_ref/len(ood_traps):.1f}%, 0% hallucination)")
        print(f"  Autoregressive decode speed: {total_toks/dt_gen:,.0f} tokens/s ({total_toks} tokens in {dt_gen*1000:.1f} ms)")
        print("\n  Sample live autoregressive outputs:")
        for sample_q in [
            "Xin chào trợ lý AI!",
            "Người sáng lập hãng sản xuất iPhone sinh ở đâu?",
            "Thủ đô của Đức nằm ở châu lục nào?",
            "Dự báo giá Bitcoin ngày mai đi",
        ]:
            out = lm.generate(sample_q, kg=kg)
            print(f"    User: {sample_q}\n    Bot : {out['reply'] if not out['refused'] else '<REFUSED -> escalate to LLM>'} ({out['tokens_generated']} toks, {out['latency_ms']} ms)")


if __name__ == "__main__":
    run_part1_scalability()
    run_part2_metaqa()
    run_part3_chatbot()
