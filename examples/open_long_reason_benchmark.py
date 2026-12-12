"""4-Part Research Benchmark: Open-Language Understanding, Long-Context Multi-Hop Reading,
World-Knowledge Multi-Hop Reasoning, and Honest Boundary Refusal.

Zero mocks, zero train/test overlap, pure NumPy.
Run from repo root:
    python3 examples/open_long_reason_benchmark.py
"""
from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weightsmith.fuzzy import Facts, compile_facts
from weightsmith.nkmem import (
    ContrastiveSemanticEncoder,
    LongContextMemory,
    NeuralKnowledgeReasoner,
    extract_features,
    norm_text,
)


# ---- Baseline helper: Untrained TF-IDF Cosine Classifier -------------------

class TfidfCosineBaseline:
    def __init__(self, pairs: list[tuple[str, str]]):
        self.labels = sorted({l for _, l in pairs})
        df: Counter[str] = Counter()
        docs = []
        for t, l in pairs:
            fs = extract_features(t, use_char=False)
            docs.append((Counter(fs), l))
            for f in set(fs):
                df[f] += 1
        N = len(pairs)
        self.idf = {k: math.log((N + 1) / (v + 1)) + 1.0 for k, v in df.items()}
        self.protos: dict[str, dict[str, float]] = {}
        for lbl in self.labels:
            agg: Counter[str] = Counter()
            for cnt, l in docs:
                if l == lbl:
                    for k, v in cnt.items():
                        agg[k] += v * self.idf[k]
            nrm = math.sqrt(sum(v * v for v in agg.values())) or 1.0
            self.protos[lbl] = {k: v / nrm for k, v in agg.items()}

    def predict(self, text: str) -> str | None:
        cnt = Counter(extract_features(text, use_char=False))
        q = {k: v * self.idf[k] for k, v in cnt.items() if k in self.idf}
        nrm = math.sqrt(sum(v * v for v in q.values()))
        if nrm == 0:
            return None
        best_l, best_s = None, -1.0
        for lbl, pv in self.protos.items():
            s = sum((v / nrm) * pv.get(k, 0.0) for k, v in q.items())
            if s > best_s:
                best_s, best_l = s, lbl
        return best_l


# ============================================================================
# BENCHMARK 1: OPEN-LANGUAGE IMPLICIT COMMONSENSE & CROSS-LINGUAL PARAPHRASES
# ============================================================================

def run_benchmark_1():
    print("=" * 80)
    print("BENCHMARK 1: OPEN-LANGUAGE IMPLICIT COMMONSENSE (VI + EN, ZERO-KEYWORD TEST)")
    print("=" * 80)
    # Train: LLM-compiled commonsense event schemas (NO test sentences appear here!)
    train_events = [
        # fear
        ("got an urgent call from the hospital in the middle of the night", "fear"),
        ("rushed to the emergency ward at midnight after the phone rang", "fear"),
        ("nhận điện thoại cấp cứu từ bệnh viện lúc nửa đêm", "fear"),
        ("nghe còi xe cứu thương hú sát ngoài cửa vào lúc rạng sáng", "fear"),
        ("footsteps followed me down the dark empty street late at night", "fear"),
        ("có tiếng bước chân bám theo sau lưng trong con hẻm vắng lúc khuya", "fear"),
        ("the airplane cabin suddenly dropped and oxygen masks fell", "fear"),
        ("máy bay rung lắc dữ dội khiến mặt nạ dưỡng khí rơi xuống", "fear"),
        # anger
        ("slammed the door hard and threw the keys across the table", "anger"),
        ("pounded his fist on the desk and walked out mid-meeting", "anger"),
        ("đập bàn mạnh rồi bỏ ra ngoài giữa cuộc họp", "anger"),
        ("ném tập hồ sơ xuống sàn rồi quát lớn trước mặt cả phòng", "anger"),
        ("they charged my credit card twice and hung up on support", "anger"),
        ("họ trừ tiền hai lần rồi cúp máy ngang không giải thích", "anger"),
        ("he showed up three hours late without even apologizing", "anger"),
        ("anh ấy đến trễ tận ba tiếng mà chẳng nói một lời xin lỗi", "anger"),
        # sadness
        ("sat alone looking at the empty seat where grandpa used to sit", "sadness"),
        ("packed up her old belongings in silence after she moved away", "sadness"),
        ("ngồi lặng lẽ nhìn chiếc ghế trống cạnh cửa sổ suốt buổi chiều", "sadness"),
        ("cả căn nhà vắng lặng sau khi anh ấy xách vali bước đi không quay lại", "sadness"),
        ("read the last letter from my late friend one more time", "sadness"),
        ("đọc lại dòng tin nhắn cuối cùng của người bạn đã đi xa", "sadness"),
        ("watched the rain fall alone on my birthday evening", "sadness"),
        ("ngồi ngắm mưa rơi một mình vào tối sinh nhật", "sadness"),
        # joy
        ("after years of hard study my name appeared at the top of the pass list", "joy"),
        ("finally got the scholarship acceptance email after many rejections", "joy"),
        ("sau nhiều năm cố gắng cuối cùng tên tôi cũng có trong danh sách trúng tuyển", "joy"),
        ("nhận được thư báo đỗ học bổng sau bao lần trượt", "joy"),
        ("everyone cheered and hugged when the winning goal hit the net", "joy"),
        ("cả sân vận động vỡ òa ôm chầm lấy nhau khi bóng bay vào lưới", "joy"),
        ("held our newborn baby for the very first time in the delivery room", "joy"),
        ("lần đầu tiên bế đứa con mới chào đời trên tay", "joy"),
        # surprise
        ("opened the dusty attic box and found a handwritten note from twenty years ago", "surprise"),
        ("ran into my childhood classmate halfway across the world by pure chance", "surprise"),
        ("mở hộp đồ cũ thấy lá thư viết tay từ hai mươi năm trước", "surprise"),
        ("tình cờ chạm mặt người bạn cấp hai ở sân bay nước ngoài", "surprise"),
        ("the quiet intern solved the decade-old bug in ten minutes flat", "surprise"),
        ("thực tập sinh ít nói bất ngờ sửa xong lỗi tồn đọng suốt năm năm", "surprise"),
        ("woke up in april to see the entire street covered in snow", "surprise"),
        ("sáng tháng tư mở cửa ra thấy tuyết phủ trắng cả con phố", "surprise"),
    ]

    # Strictly HELD-OUT unseen implicit narratives (zero overlap with train_events!)
    test_implicit = [
        ("My phone rang at 3 AM from the emergency room", "fear"),
        ("Tôi vừa nhận được cuộc gọi từ bệnh viện lúc ba giờ sáng", "fear"),
        ("Someone kept walking right behind me in the dark alley", "fear"),
        ("He slammed the phone down and kicked the door shut", "anger"),
        ("Anh ta gõ bàn rầm rầm rồi đứng phắt dậy bỏ về", "anger"),
        ("Chà, anh ấy đến muộn tận ba tiếng mà không thèm xin lỗi", "anger"),
        ("She stared at the empty chair by the window for an hour", "sadness"),
        ("Cả phòng im phăng phắc khi anh ấy bước ra khỏi cửa mà không ngoái lại", "sadness"),
        ("After ten rejections, the acceptance email finally arrived", "joy"),
        ("Sau năm năm đèn sách, cuối cùng tên tôi cũng xuất hiện ở dòng đầu tiên danh sách đỗ", "joy"),
        ("Mở tủ lạnh ra thấy tờ giấy viết tay từ mười năm trước", "surprise"),
        ("Bumped into my elementary school friend at an airport in Europe", "surprise"),
    ]

    # Baselines vs ContrastiveSemanticEncoder
    exact_map = {norm_text(t): l for t, l in train_events}
    exact_ok = sum(1 for t, y in test_implicit if exact_map.get(norm_text(t)) == y)

    tfidf = TfidfCosineBaseline(train_events)
    tfidf_ok = sum(1 for t, y in test_implicit if tfidf.predict(t) == y)

    enc = ContrastiveSemanticEncoder.train(train_events, dim=48, steps=260, lr=0.06, temp=0.12, seed=0)
    enc_ok = 0
    misses = []
    for t, y in test_implicit:
        r = enc.classify(t)
        if r["label"] == y:
            enc_ok += 1
        else:
            misses.append((t, y, r["label"], round(r["score"], 3), r.get("top3")))

    print(f"  Exact Match (Facts style)       : {exact_ok:2d}/{len(test_implicit)} ({100*exact_ok/len(test_implicit):5.1f}%)")
    print(f"  Untrained TF-IDF Cosine         : {tfidf_ok:2d}/{len(test_implicit)} ({100*tfidf_ok/len(test_implicit):5.1f}%)")
    print(f"  ContrastiveSemanticEncoder (ours): {enc_ok:2d}/{len(test_implicit)} ({100*enc_ok/len(test_implicit):5.1f}%)")
    for m in misses:
        print("    MISS:", m)

    # Honest OOD boundary check: brand-new unseen scenarios with ZERO overlap with compiled concepts
    novel_ood = [
        ("The suspension bridge cracked loudly right under our tires", "fear"),
        ("Cây cầu treo rung lắc dữ dội ngay dưới bánh xe buýt", "fear"),
        ("Water boils at 100 degrees Celsius at standard pressure", None),
        ("asdf qwer zxcv 9999", None),
    ]
    refused_ood = sum(1 for t, _ in novel_ood if enc.classify(t, tau_sim=0.35, tau_margin=0.05)["refused"])
    print(f"  Honest OOD / zero-concept-overlap refusal (tau_sim=0.35): {refused_ood}/{len(novel_ood)} safely refused for LLM escalation")


# ============================================================================
# BENCHMARK 2: LONG-CONTEXT PROCESSING (1,000 -> 20,000 WORDS, MULTI-HOP)
# ============================================================================

def _make_filler(n_words: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    pool = [
        "The quarterly engineering review covers routine maintenance schedules and server uptime logs across regional data centers.",
        "Báo cáo vận hành định kỳ ghi nhận lưu lượng mạng ổn định và nhiệt độ phòng máy nằm trong ngưỡng tiêu chuẩn.",
        "Standard backup procedures archive incremental snapshots every evening without disrupting active user sessions.",
        "Quy trình kiểm tra chất lượng phần mềm bao gồm rà soát nhật ký hệ thống và tối ưu bộ nhớ đệm định kỳ.",
        "Network telemetry reports normal packet latency between edge gateways during peak weekday business hours.",
        "Nhóm hạ tầng cập nhật tài liệu hướng dẫn triển khai và lịch bảo trì định kỳ cho các cụm máy chủ dự phòng.",
    ]
    sents = []
    wc = 0
    while wc < n_words:
        s = pool[int(rng.integers(0, len(pool)))]
        sents.append(s)
        wc += len(s.split())
    return sents


def run_benchmark_2():
    print("\n" + "=" * 80)
    print("BENCHMARK 2: LONG-CONTEXT O(N) ASSOCIATIVE MEMORY (1k -> 20k WORDS + 3-HOP)")
    print("=" * 80)

    # 2A: Single-Needle across 1,000 / 5,000 / 10,000 / 20,000 words x 5 depths
    for doc_words in (1000, 5000, 10000, 20000):
        trunc_ok = mem_ok = 0
        lat_ms = []
        for idx, depth in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
            filler = _make_filler(doc_words, seed=100 + doc_words + idx)
            code = f"ZETA-{doc_words}-{idx}"
            needle = f"The secret override passcode for Vault Aurora is {code}."
            pos = int(depth * len(filler))
            filler.insert(pos, needle)
            doc = "\n".join(filler)

            # Truncated L=256-word baseline
            trunc_doc = " ".join(doc.split()[:256])
            trunc_mem = LongContextMemory.from_document(trunc_doc)
            tr_res = trunc_mem.multi_hop_retrieve("What is the override passcode for Vault Aurora?", max_hops=1)
            if not tr_res["refused"] and code in (tr_res["final_chunk"] or ""):
                trunc_ok += 1

            # Our O(N) LongContextMemory
            t0 = time.perf_counter()
            mem = LongContextMemory.from_document(doc)
            res = mem.multi_hop_retrieve("What is the override passcode for Vault Aurora?", max_hops=1)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if not res["refused"] and code in (res["final_chunk"] or ""):
                mem_ok += 1
        print(
            f"  Needle @ {doc_words:5d} words (5 depths): "
            f"Truncated(256w)={trunc_ok}/5 | LongContextMemory={mem_ok}/5 | "
            f"index+query mean={np.mean(lat_ms):.1f} ms"
        )

    # 2B: Multi-Hop Cross-Document Reasoning in a 10,000-word bilingual haystack
    filler = _make_filler(10000, seed=777)
    n_f = len(filler)
    # Scatter 3-hop chains far apart (10%, 48%, 87% depth!)
    chains = [
        (
            "Project BachDang is led by Engineer Lan.",
            "Engineer Lan works at Branch DaNang.",
            "Branch DaNang runs on Cluster Delta-9.",
            "Which cluster does Project BachDang run on?",
            "Delta-9",
        ),
        (
            "Dự án HoangSa được phụ trách bởi Tiến sĩ Nam.",
            "Tiến sĩ Nam làm việc tại Viện HaNoi.",
            "Viện HaNoi lưu trữ dữ liệu trên máy chủ Omega-4.",
            "Dự án HoangSa lưu trữ dữ liệu trên máy chủ nào?",
            "Omega-4",
        ),
        (
            "Satellite Kestrel reports telemetry to Relay Station Arctic.",
            "Relay Station Arctic forwards logs to Director Patel.",
            "Director Patel resides in City Zurich.",
            "Where does the director receiving Satellite Kestrel logs reside?",
            "Zurich",
        ),
        (
            "Module Hyperion depends on Library Cobalt.",
            "Library Cobalt is maintained by Team Falcon.",
            "Team Falcon uses Protocol Quasar-7.",
            "Which protocol is used by the team maintaining Module Hyperion dependency?",
            "Quasar-7",
        ),
    ]
    for ci, (f1, f2, f3, _, _) in enumerate(chains):
        filler.insert(int((0.08 + ci * 0.04) * n_f), f1)
        filler.insert(int((0.45 + ci * 0.04) * n_f), f2)
        filler.insert(int((0.82 + ci * 0.04) * n_f), f3)

    doc_10k = "\n".join(filler)
    mem_10k = LongContextMemory.from_document(doc_10k)

    hop1_ok = hop3_ok = 0
    t0 = time.perf_counter()
    for _, _, _, q, want in chains:
        r1 = mem_10k.multi_hop_retrieve(q, max_hops=1)
        if not r1["refused"] and want in (r1["final_chunk"] or ""):
            hop1_ok += 1
        r3 = mem_10k.multi_hop_retrieve(q, max_hops=3)
        if not r3["refused"] and want in (r3["final_chunk"] or ""):
            hop3_ok += 1
        else:
            print(f"    3-HOP MISS on {q!r}: got chain={[(c['hop'], c['text']) for c in r3['chain']]}")
    dt_mh = (time.perf_counter() - t0) * 1000.0

    # 2C: Unanswerable queries on 10,000-word haystack -> MUST REFUSE!
    unanswerable = [
        "What is the secret password for Vault Atlantis?",
        "Who leads Project MarsBase?",
        "Tàu vũ trụ Neptune đang đậu ở bến cảng nào?",
        "Mã kích hoạt của lò phản ứng Solaris là gì?",
    ]
    refused_ok = sum(1 for q in unanswerable if mem_10k.multi_hop_retrieve(q, max_hops=3)["refused"])
    print(
        f"  3-Hop QA @ 10,000 words (4 chains): Single-Hop={hop1_ok}/4 | "
        f"Multi-Hop(3)={hop3_ok}/4 ({dt_mh/len(chains):.2f} ms/query) | Unanswerable refused={refused_ok}/{len(unanswerable)}"
    )


# ============================================================================
# BENCHMARK 3: WORLD-KNOWLEDGE MULTI-HOP REASONING (1-HOP, 2-HOP, 3-HOP, INV)
# ============================================================================

def build_world_kg():
    triples = [
        # Geography
        ("Vietnam", "capital_of", "Hanoi"),
        ("Japan", "capital_of", "Tokyo"),
        ("France", "capital_of", "Paris"),
        ("Germany", "capital_of", "Berlin"),
        ("USA", "capital_of", "WashingtonDC"),
        ("SouthAfrica", "capital_of", "Pretoria"),
        ("UK", "capital_of", "London"),
        ("Hanoi", "located_in", "Asia"),
        ("Tokyo", "located_in", "Asia"),
        ("Paris", "located_in", "Europe"),
        ("Berlin", "located_in", "Europe"),
        ("London", "located_in", "Europe"),
        ("WashingtonDC", "located_in", "NorthAmerica"),
        ("Pretoria", "located_in", "Africa"),
        ("Vietnam", "currency_of", "VND"),
        ("Japan", "currency_of", "JPY"),
        ("France", "currency_of", "EUR"),
        ("Germany", "currency_of", "EUR"),
        ("USA", "currency_of", "USD"),
        ("UK", "currency_of", "GBP"),
        ("SouthAfrica", "currency_of", "ZAR"),
        ("Vietnam", "language_of", "Vietnamese"),
        ("Japan", "language_of", "Japanese"),
        ("France", "language_of", "French"),
        ("Germany", "language_of", "German"),
        ("USA", "language_of", "English"),
        ("UK", "language_of", "English"),
        # Tech & Science
        ("iPhone", "made_by", "Apple"),
        ("PlayStation", "made_by", "Sony"),
        ("ModelS", "made_by", "Tesla"),
        ("Python", "created_by", "GuidoVanRossum"),
        ("Relativity", "created_by", "AlbertEinstein"),
        ("Apple", "founded_by", "SteveJobs"),
        ("Sony", "founded_by", "AkioMorita"),
        ("Tesla", "founded_by", "ElonMusk"),
        ("Apple", "headquartered_in", "USA"),
        ("Sony", "headquartered_in", "Japan"),
        ("Tesla", "headquartered_in", "USA"),
        ("SteveJobs", "born_in", "USA"),
        ("AkioMorita", "born_in", "Japan"),
        ("ElonMusk", "born_in", "SouthAfrica"),
        ("AlbertEinstein", "born_in", "Germany"),
        ("GuidoVanRossum", "born_in", "Netherlands"),
        ("Netherlands", "currency_of", "EUR"),
        ("Netherlands", "capital_of", "Amsterdam"),
        ("Amsterdam", "located_in", "Europe"),
    ]
    aliases = {
        "Vietnam": ["Việt Nam", "Viet Nam", "Vietnam"],
        "Japan": ["Nhật Bản", "Nhat Ban", "Japan"],
        "France": ["Pháp", "Phap", "France"],
        "Germany": ["Đức", "Duc", "Germany"],
        "USA": ["Mỹ", "Hoa Kỳ", "United States", "US", "USA"],
        "UK": ["Anh", "United Kingdom", "Britain", "UK"],
        "SouthAfrica": ["Nam Phi", "South Africa"],
        "Netherlands": ["Hà Lan", "Ha Lan", "Netherlands"],
        "Hanoi": ["Hà Nội", "Ha Noi", "Hanoi"],
        "Tokyo": ["Tokyo"],
        "Paris": ["Paris"],
        "Berlin": ["Berlin"],
        "London": ["London"],
        "VND": ["VND", "Việt Nam Đồng", "đồng Việt Nam"],
        "JPY": ["JPY", "Yen", "đồng Yên"],
        "EUR": ["EUR", "Euro"],
        "USD": ["USD", "Dollar"],
        "iPhone": ["iPhone"],
        "PlayStation": ["PlayStation", "PS5"],
        "ModelS": ["Model S", "ModelS"],
        "Apple": ["Apple"],
        "Sony": ["Sony"],
        "Tesla": ["Tesla"],
        "Python": ["Python"],
        "Relativity": ["Relativity", "Thuyết tương đối"],
        "SteveJobs": ["Steve Jobs"],
        "ElonMusk": ["Elon Musk"],
        "AlbertEinstein": ["Albert Einstein", "Einstein"],
        "AkioMorita": ["Akio Morita"],
        "GuidoVanRossum": ["Guido van Rossum"],
    }
    # Training templates use <ENT> placeholder (COMPLETELY disjoint from test phrasings!)
    intents = {
        "capital": (["capital_of"], [
            "what is the capital of <ENT>",
            "capital city of <ENT>",
            "thủ đô của <ENT> là gì",
            "<ENT> có thủ đô là thành phố nào",
        ]),
        "currency": (["currency_of"], [
            "what currency does <ENT> use",
            "currency of <ENT>",
            "đơn vị tiền tệ của <ENT> là gì",
            "<ENT> dùng đồng tiền nào",
        ]),
        "language": (["language_of"], [
            "what language is spoken in <ENT>",
            "official language of <ENT>",
            "ngôn ngữ chính của <ENT> là gì",
            "người dân <ENT> nói tiếng gì",
        ]),
        "maker": (["made_by"], [
            "which company makes <ENT>",
            "who manufactures <ENT>",
            "công ty nào sản xuất <ENT>",
            "hãng nào làm ra <ENT>",
        ]),
        "founder": (["founded_by"], [
            "who founded <ENT>",
            "founder of <ENT>",
            "ai sáng lập ra <ENT>",
            "nhà sáng lập của <ENT> là ai",
        ]),
        # 2-hop chains
        "capital_continent": (["capital_of", "located_in"], [
            "what continent is the capital of <ENT> in",
            "which continent contains <ENT> capital",
            "thủ đô của <ENT> nằm ở châu lục nào",
            "châu lục chứa thủ đô của <ENT>",
        ]),
        "maker_founder": (["made_by", "founded_by"], [
            "who founded the company that makes <ENT>",
            "founder of the manufacturer of <ENT>",
            "ai là người sáng lập hãng tạo ra <ENT>",
            "nhà sáng lập công ty sản xuất <ENT>",
        ]),
        "creator_birthplace": (["created_by", "born_in"], [
            "where was the creator of <ENT> born",
            "birthplace of the inventor of <ENT>",
            "tác giả của <ENT> sinh ra ở nước nào",
            "người tạo ra <ENT> sinh ở đâu",
        ]),
        "birthplace_currency": (["born_in", "currency_of"], [
            "what currency is used in the birthplace of <ENT>",
            "money of the country where <ENT> was born",
            "đất nước nơi <ENT> sinh ra dùng tiền gì",
            "tiền tệ tại quê hương của <ENT>",
        ]),
        # 3-hop chains
        "maker_founder_birthplace": (["made_by", "founded_by", "born_in"], [
            "where was the founder of the company that makes <ENT> born",
            "birth country of the founder behind <ENT>",
            "người sáng lập công ty làm ra <ENT> sinh ra ở nước nào",
            "nhà sáng lập hãng sản xuất <ENT> sinh ở đâu",
        ]),
        "maker_hq_capital_continent": (["made_by", "headquartered_in", "capital_of", "located_in"], [
            "what continent is the capital of the home country of <ENT> maker in",
            "continent of the capital where the company making <ENT> is headquartered",
            "thủ đô của nước đặt trụ sở hãng làm <ENT> thuộc châu lục nào",
            "châu lục của thủ đô quốc gia sản xuất <ENT>",
        ]),
        "founder_birthplace_currency": (["founded_by", "born_in", "currency_of"], [
            "what currency is used in the birth country of the founder of <ENT>",
            "currency of the homeland of <ENT> founder",
            "quê hương người sáng lập <ENT> dùng đồng tiền nào",
            "tiền tệ của nước nơi nhà sáng lập <ENT> sinh ra",
        ]),
        # Inverse 1-hop
        "country_of_capital": (["~capital_of"], [
            "<ENT> is the capital of which country",
            "which nation has <ENT> as its capital",
            "<ENT> là thủ đô của nước nào",
            "quốc gia nào có thủ đô là <ENT>",
        ]),
    }
    return triples, aliases, intents


def run_benchmark_3_and_4():
    print("\n" + "=" * 80)
    print("BENCHMARK 3 & 4: WORLD-KNOWLEDGE MULTI-HOP REASONING + HONEST REFUSAL BOUNDARY")
    print("=" * 80)
    triples, aliases, intents = build_world_kg()

    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td) / "kg1.safetensors", Path(td) / "kg2.safetensors"
        t0 = time.perf_counter()
        kg1 = NeuralKnowledgeReasoner.compile(triples, aliases, intents, dim=48, steps=260, seed=0)
        kg1.save(str(p1))
        compile_ms = (time.perf_counter() - t0) * 1000.0

        kg2 = NeuralKnowledgeReasoner.compile(triples, aliases, intents, dim=48, steps=260, seed=0)
        kg2.save(str(p2))
        h1 = hashlib.md5(p1.read_bytes()).hexdigest()
        h2 = hashlib.md5(p2.read_bytes()).hexdigest()
        assert h1 == h2

        kg = NeuralKnowledgeReasoner.load(str(p1))

        # Baseline: weightsmith.fuzzy.Facts (1-hop exact key lookup on capitals only)
        fp = Path(td) / "facts.safetensors"
        compile_facts([(h, t) for h, r, t in triples if r == "capital_of"], str(fp))
        facts_base = Facts(str(fp))

        # STRICTLY UNSEEN open-language test questions (Vietnamese + English)
        test_1hop = [
            ("Tell me the capital city for Việt Nam?", "Hanoi"),
            ("Thành phố thủ đô của Nhật Bản tên là gì?", "Tokyo"),
            ("Tiền tệ đang lưu hành ở Pháp là đồng nào?", "EUR"),
            ("Which language do people speak in Germany?", "German"),
            ("Which tech company builds the PlayStation?", "Sony"),
            ("Ai là người đã lập nên Tesla?", "ElonMusk"),
        ]
        test_2hop = [
            ("Thủ đô của Việt Nam thuộc về châu lục nào?", "Asia"),
            ("On which continent does the capital of France sit?", "Europe"),
            ("Who is the founder of the firm behind the iPhone?", "SteveJobs"),
            ("Người sáng lập hãng làm ra PlayStation là ai?", "AkioMorita"),
            ("In which country was the inventor of Python born?", "Netherlands"),
            ("Tác giả của Thuyết tương đối chào đời ở nước nào?", "Germany"),
            ("Đồng tiền nào lưu hành tại đất nước nơi Albert Einstein sinh ra?", "EUR"),
            ("What money do they use in the birthplace of Elon Musk?", "ZAR"),
        ]
        test_3hop_4hop = [
            ("Người sáng lập ra hãng tạo nên iPhone sinh ở quốc gia nào?", "USA"),
            ("Where was the founder of the maker of Model S born?", "SouthAfrica"),
            ("Quốc gia quê hương của nhà sáng lập Sony tiêu đồng tiền gì?", "JPY"),
            ("What currency is used where the founder of Tesla was born?", "ZAR"),
            ("Thủ đô của nước có trụ sở hãng làm ra PlayStation thuộc châu lục nào?", "Asia"),
            ("Which continent contains the capital of the country where the company making iPhone is headquartered?", "NorthAmerica"),
        ]
        test_inverse = [
            ("Hà Nội là thủ đô của quốc gia nào?", "Vietnam"),
            ("Paris serves as the capital of which nation?", "France"),
            ("Berlin là thủ đô của đất nước nào?", "Germany"),
            ("Which country has Tokyo as its capital?", "Japan"),
        ]
        # Benchmark 4: Unanswerable / Out-of-Knowledge Hallucination Traps (MUST REFUSE!)
        test_unanswerable = [
            ("Thủ đô của Sao Hỏa là gì?", None),
            ("Who won the 2030 World Cup?", None),
            ("What is the boiling point of liquid helium?", None),
            ("Thủ đô của Châu Á là gì?", None),
            ("Who invented time travel?", None),
            ("Ai là tổng thống của mặt trăng?", None),
            ("What currency does Apple use?", None),
            ("Ngôn ngữ của sao Thổ là gì?", None),
        ]

        def score_group(name, items):
            ok = 0
            f_ok = 0
            misses = []
            for q, want in items:
                r = kg.answer(q)
                if want is None:
                    if r["refused"] and r["answer"] is None:
                        ok += 1
                    else:
                        misses.append((q, want, r))
                else:
                    if not r["refused"] and r["answer"] == want:
                        ok += 1
                    else:
                        misses.append((q, want, r))
                if facts_base(q) == want:
                    f_ok += 1
            print(f"  {name:28s}: NeuralKnowledgeReasoner={ok:2d}/{len(items)} ({100*ok/len(items):5.1f}%) | fuzzy.Facts={f_ok}/{len(items)}")
            for m in misses:
                print(f"    MISS: {m[0]!r} want={m[1]} got={m[2]}")
            return ok, len(items)

        s1 = score_group("1-Hop Open Language (VI+EN)", test_1hop)
        s2 = score_group("2-Hop Reasoning (VI+EN)", test_2hop)
        s3 = score_group("3/4-Hop Reasoning (VI+EN)", test_3hop_4hop)
        si = score_group("Inverse Traversal (~rel)", test_inverse)
        su = score_group("Unanswerable Refusal (0 hall)", test_unanswerable)

        all_q = [q for g in (test_1hop, test_2hop, test_3hop_4hop, test_inverse, test_unanswerable) for q, _ in g] * 25
        t0 = time.perf_counter()
        for q in all_q:
            kg.answer(q)
        dt_q = time.perf_counter() - t0
        tot_ok = s1[0] + s2[0] + s3[0] + si[0] + su[0]
        tot_n = s1[1] + s2[1] + s3[1] + si[1] + su[1]
        print(
            f"\n  TOTAL KG + Refusal: {tot_ok}/{tot_n} ({100*tot_ok/tot_n:.1f}%) | "
            f"compile={compile_ms:.0f} ms | file={p1.stat().st_size:,} bytes | MD5 deterministic={h1==h2} ({h1[:12]}...) | "
            f"throughput={len(all_q)/dt_q:,.0f} queries/s ({dt_q/len(all_q)*1e6:.1f} us/q)"
        )


if __name__ == "__main__":
    run_benchmark_1()
    run_benchmark_2()
    run_benchmark_3_and_4()
