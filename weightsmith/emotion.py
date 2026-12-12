"""Compositional Scope-Aware Dual-Stream Hybrid Emotion Model (Vietnamese + English, NumPy only).

Architecture (engineered via iterative ablation benchmarking):
  1. Diacritic-Aware Bilingual Tokenizer:
     - Detects whether Vietnamese diacritics are present; uses exact accented lexicon first to avoid
       tonal collisions (e.g. 'hoảng' fear != 'hoang' wild, 'sợ' fear != 'sơ' rough, 'tồi' != 'tôi').
     - Falls back cleanly to accent-folded + chat-slang normalization ('ko', 'dc', 'vl', 'bt') for
       no-diacritics Vietnamese and English, plus emoji & punctuation cues.
  2. Frozen Compositional Scope State Machine (exact matrix transitions, zero training drift):
     - 8 internal channels: 6 core emotions (joy, sadness, anger, fear, surprise, neutral) +
       2 compositional channels: `neg_eval` (negative quality: tệ/dở/bad -> anger when affirmative,
       joy under negation/litotes!) and `un_pos` (negated positive: unhappy/không vui -> sadness
       when affirmative, joy under double negation!).
     - Exact 8x6 projection matrices `M_AFF` (affirmative) and `M_NEG` (negated under odd negation parity).
     - Clause-contrast & concessive attention weighting (post-'nhưng'/'tuy nhiên'/'but'/'however' = 2.4x,
       pre-contrast / concessive 'mặc dù'/'although' = 0.25x).
     - Intensifier/diminisher modulation + sarcasm surface-vs-event detector.
  3. Scope-Gated Hybrid Residual Classifier:
     - logits = gamma_rule * emo_comp + gamma_lex(scope) * sparse_ngram_logits + b
     - Frozen compositional anchor prevents small-data n-grams from overriding exact negation,
       double negation, contrast reversal, and sarcasm.
     - Learned sparse word/negation-bigram + char 3-4 gram residual generalizes to unseen domain
       phrasings and supports LLM-teacher KL distillation.
  4. Calibrated Selective Refusal Gate (`tau` margin + `min_known_ratio` OOD guard) in ONE `.safetensors` file.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter

import numpy as np

from .export import load_with_meta, save

EMOTIONS = ("joy", "sadness", "anger", "fear", "surprise", "neutral")
EMO2ID = {e: i for i, e in enumerate(EMOTIONS)}

# 8 internal compositional channels: 6 core emotions + neg_eval + un_pos
CHANNELS = ("joy", "sadness", "anger", "fear", "surprise", "neutral", "neg_eval", "un_pos")
CH2ID = {c: i for i, c in enumerate(CHANNELS)}

# 8x6 Affirmative projection matrix M_AFF (channel -> 6 emotion classes)
M_AFF = np.array([
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # joy
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # sadness
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # anger
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # fear
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # surprise
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # neutral
    [0.0, 0.2, 1.0, 0.0, 0.0, 0.0],  # neg_eval (tệ/dở/bad -> anger/negative)
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # un_pos (unhappy/unsatisfied -> sadness)
], dtype=np.float64)

# 8x6 Negated projection matrix M_NEG (exact odd-parity negation transition)
M_NEG = np.array([
    [-0.9,  1.1,  0.1,  0.0,  0.0,  0.0],  # not joy ("không vui", "not happy") -> sadness
    [ 0.2, -1.0,  0.0,  0.0,  0.0,  1.0],  # not sadness ("không buồn") -> neutral/reassured
    [ 0.1,  0.0, -1.0,  0.0,  0.0,  1.0],  # not anger ("không giận") -> neutral/calm
    [ 0.2,  0.0,  0.0, -1.0,  0.0,  1.0],  # not fear ("đừng sợ", "not afraid") -> neutral/reassured
    [ 0.0,  0.0,  0.0,  0.0, -1.0,  1.0],  # not surprise -> neutral
    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.4],  # not neutral -> neutral
    [ 1.3, -0.3, -1.0,  0.0,  0.0,  0.0],  # not neg_eval ("không hề tệ", "not bad", "không xấu") -> JOY (litotes!)
    [ 1.2, -1.0,  0.0,  0.0,  0.0,  0.0],  # not un_pos ("not unhappy") -> JOY (double negation!)
], dtype=np.float64)

SLANG_MAP = {
    "ko": "khong", "k": "khong", "kh": "khong", "khg": "khong", "hk": "khong", "hem": "khong", "hok": "khong",
    "dc": "duoc", "dk": "duoc", "đc": "duoc",
    "bt": "binh_thuong", "bth": "binh_thuong",
    "wa": "qua", "quaa": "qua", "quaaa": "qua", "vl": "cuc_ky", "vcl": "cuc_ky",
    "tks": "cam_on", "thanks": "cam_on", "ty": "cam_on", "thx": "cam_on",
    "dont": "not", "doesnt": "not", "didnt": "not", "cant": "not", "wont": "not", "isnt": "not",
    "arent": "not", "wasnt": "not", "werent": "not", "havent": "not", "hasnt": "not", "couldnt": "not",
    "wouldnt": "not", "shouldnt": "not", "ain't": "not", "n't": "not",
    "gr8": "great", "wtf": "furious", "omg": "shocked",
}

# Multi-word phrases (accent-folded; multi-word context removes tonal ambiguity cleanly)
PHRASE_LEXICON: dict[str, tuple[str, float]] = {
    # Negation phrases (each flips negation parity once)
    "khong he": ("NEG", 1.0), "chang he": ("NEG", 1.0), "khong phai": ("NEG", 1.0),
    "chang phai": ("NEG", 1.0), "khong the": ("NEG", 1.0), "khong chut": ("NEG", 1.0),
    "khong con": ("NEG", 1.0), "chua tung": ("NEG", 1.0),
    "not at all": ("NEG_END", 1.0), "chut nao": ("NEG_END", 1.0),
    "no longer": ("NEG", 1.0), "by no means": ("NEG", 1.0),
    # Contrast / Adversative
    "nhung ma": ("CONTRAST", 1.0), "tuy nhien": ("CONTRAST", 1.0), "co ma": ("CONTRAST", 1.0),
    "nguoc lai": ("CONTRAST", 1.0), "chi tiec": ("CONTRAST", 1.0), "the nhung": ("CONTRAST", 1.0),
    "on the other hand": ("CONTRAST", 1.0), "even so": ("CONTRAST", 1.0),
    # Concessive
    "mac du": ("CONCESS", 1.0), "du rang": ("CONCESS", 1.0), "tuy rang": ("CONCESS", 1.0),
    "cho du": ("CONCESS", 1.0), "even though": ("CONCESS", 1.0), "in spite of": ("CONCESS", 1.0),
    # Intensifiers / Diminishers
    "cuc ky": ("INTENS", 1.8), "vo cung": ("INTENS", 1.8), "qua troi": ("INTENS", 1.8),
    "het suc": ("INTENS", 1.7), "khong chiu noi": ("INTENS", 1.8), "rat dc": ("joy", 1.3),
    "rat duoc": ("joy", 1.3), "so much": ("INTENS", 1.7), "a lot": ("INTENS", 1.5),
    "mot chut": ("DIMIN", 0.6), "chut it": ("DIMIN", 0.6), "a bit": ("DIMIN", 0.6),
    "a little": ("DIMIN", 0.6), "kind of": ("DIMIN", 0.65),
    # Idioms & Litotes
    "khong te": ("joy", 1.4), "khong toi": ("joy", 1.4), "khong do": ("joy", 1.4),
    "khong xau": ("joy", 1.3), "not bad": ("joy", 1.4), "no problem": ("joy", 1.0),
    "can not wait": ("joy", 1.5), "cant wait": ("joy", 1.5),
    "waste of time": ("anger", 1.6), "fed up": ("anger", 1.6), "sick of": ("anger", 1.6),
    "pissed off": ("anger", 1.7), "what a joke": ("anger", 1.6),
    "broken heart": ("sadness", 1.7), "heart broken": ("sadness", 1.7), "miss you": ("sadness", 1.3),
    "blown away": ("surprise", 1.6), "no way": ("surprise", 1.4), "what a shock": ("surprise", 1.7),
    "freaked out": ("fear", 1.6), "scared to death": ("fear", 1.8),
    # Vietnamese compounds
    "tuyet voi": ("joy", 1.6), "hanh phuc": ("joy", 1.6), "vui ve": ("joy", 1.5),
    "hai long": ("joy", 1.5), "yeu thich": ("joy", 1.5), "thich thu": ("joy", 1.5),
    "dang tien": ("joy", 1.5), "xuat sac": ("joy", 1.6), "hoan hao": ("joy", 1.6),
    "cam on": ("joy", 1.2), "phan khoi": ("joy", 1.6), "tu hao": ("joy", 1.5),
    "hao hung": ("joy", 1.5), "de thuong": ("joy", 1.4), "ung y": ("joy", 1.5),
    "an mung": ("joy", 1.5), "rat tot": ("joy", 1.5), "qua dinh": ("joy", 1.6),
    "that vong": ("sadness", 1.6), "buon ba": ("sadness", 1.6), "dau long": ("sadness", 1.7),
    "chan nan": ("sadness", 1.6), "co don": ("sadness", 1.6), "tui than": ("sadness", 1.6),
    "tiec nuoi": ("sadness", 1.5), "met moi": ("sadness", 1.3), "suy sup": ("sadness", 1.7),
    "tuyet vong": ("sadness", 1.8), "khoc loc": ("sadness", 1.6), "nho nhung": ("sadness", 1.4),
    "nho nha": ("sadness", 1.4), "mat viec": ("sadness", 1.3), "u am": ("sadness", 1.4),
    "tuc gian": ("anger", 1.7), "buc minh": ("anger", 1.6), "buc boi": ("anger", 1.6),
    "kho chiu": ("anger", 1.5), "phan no": ("anger", 1.8), "dien tiet": ("anger", 1.8),
    "tuc dien": ("anger", 1.8), "uc che": ("anger", 1.7), "cam ghet": ("anger", 1.7),
    "lua dao": ("anger", 1.8), "vo trach nhiem": ("anger", 1.7), "te hai": ("anger", 1.6),
    "tham hoa": ("anger", 1.6), "rac ruoi": ("anger", 1.7), "tho lo": ("anger", 1.6),
    "coi thuong": ("anger", 1.5), "treo dung": ("anger", 1.2),
    "lo lang": ("fear", 1.7), "so hai": ("fear", 1.7), "hoang so": ("fear", 1.8),
    "hoang loan": ("fear", 1.8), "bat an": ("fear", 1.6), "hoi hop": ("fear", 1.4),
    "run ray": ("fear", 1.6), "nguy hiem": ("fear", 1.5), "am anh": ("fear", 1.6),
    "khiep so": ("fear", 1.8), "lo au": ("fear", 1.6), "thap thom": ("fear", 1.5),
    "khong an toan": ("fear", 1.6), "kinh di": ("fear", 1.5),
    "bat ngo": ("surprise", 1.7), "ngac nhien": ("surprise", 1.7), "kinh ngac": ("surprise", 1.8),
    "sung sot": ("surprise", 1.8), "ngo ngang": ("surprise", 1.7), "khong ngo": ("surprise", 1.7),
    "kho tin": ("surprise", 1.5), "soc nang": ("surprise", 1.8), "giat minh": ("surprise", 1.5),
    "lat keo": ("surprise", 1.4), "dao nguoc": ("surprise", 1.4),
    "binh thuong": ("neutral", 1.5), "tam on": ("neutral", 1.2), "khong sao": ("neutral", 1.1),
    # Vietnamese compound nouns starting with 'khong'/'hoang' (NOT negation / NOT panic!)
    "khong khi": ("NEU_SKIP", 0.0), "khong gian": ("NEU_SKIP", 0.0), "khong trung": ("NEU_SKIP", 0.0),
    "hang khong": ("NEU_SKIP", 0.0), "hoang so cua": ("NEU_SKIP", 0.0),
    # Explicit no-diacritics 'dung' (= đừng) phrases so bare 'dung' (= dùng/đúng/đứng) is not misread as negation
    "dung so": ("neutral", 1.1), "dung lo": ("neutral", 1.1), "dung buon": ("neutral", 1.1), "dung gian": ("neutral", 1.1),
    # Sarcasm markers
    "hay qua ha": ("SARCASM", 2.0), "gioi qua ha": ("SARCASM", 2.0),
    "tuyet voi ghe": ("SARCASM", 1.8), "tuyet voi qua": ("SARCASM_MAYBE", 1.2),
    "oh great": ("SARCASM", 2.0), "yeah right": ("SARCASM", 2.0),
    "just great": ("SARCASM", 1.9), "awesome job": ("SARCASM_MAYBE", 1.2),
}

# EXACT ACCENTED Vietnamese single-word lexicon (prevents tonal collisions when input has diacritics!)
VI_ACCENTED_LEXICON: dict[str, tuple[str, float]] = {
    "không": ("NEG", 1.0), "chẳng": ("NEG", 1.0), "chả": ("NEG", 1.0),
    "đừng": ("NEG", 1.0), "chưa": ("NEG", 1.0),
    "nhưng": ("CONTRAST", 1.0), "song": ("CONTRAST", 0.9),
    "dù": ("CONCESS", 1.0), "tuy": ("CONCESS", 1.0),
    "rất": ("INTENS", 1.6), "quá": ("INTENS", 1.6), "siêu": ("INTENS", 1.7), "cực": ("INTENS", 1.7),
    "hơi": ("DIMIN", 0.6), "chút": ("DIMIN", 0.6), "khá": ("DIMIN", 0.8),
    # Joy
    "vui": ("joy", 1.5), "thích": ("joy", 1.4), "yêu": ("joy", 1.5), "tốt": ("joy", 1.3),
    "hay": ("joy", 1.1), "đẹp": ("joy", 1.2), "ngon": ("joy", 1.4), "tuyệt": ("joy", 1.5),
    "sướng": ("joy", 1.5), "mê": ("joy", 1.3), "ưng": ("joy", 1.3), "phê": ("joy", 1.4),
    "cười": ("joy", 1.3), "đỉnh": ("joy", 1.4),
    # Sadness
    "buồn": ("sadness", 1.6), "chán": ("sadness", 1.5), "khóc": ("sadness", 1.6),
    "đau": ("sadness", 1.4), "nhớ": ("sadness", 1.1), "tiếc": ("sadness", 1.4),
    "mệt": ("sadness", 1.1), "nhạt": ("sadness", 1.2), "thua": ("sadness", 1.1),
    # Anger & neg_eval
    "tức": ("anger", 1.7), "giận": ("anger", 1.7), "ghét": ("anger", 1.7), "bực": ("anger", 1.6),
    "cay": ("anger", 1.3), "điên": ("anger", 1.5), "lỗi": ("anger", 1.2), "hỏng": ("anger", 1.3),
    "rác": ("anger", 1.6), "chậm": ("anger", 1.0),
    "tệ": ("neg_eval", 1.5), "dở": ("neg_eval", 1.4), "tồi": ("neg_eval", 1.4),
    "xấu": ("neg_eval", 1.3), "kém": ("neg_eval", 1.3),
    # Fear (note: 'hoang' without hook is NOT here, 'sơ' is NOT here!)
    "sợ": ("fear", 1.6), "lo": ("fear", 1.4), "hoảng": ("fear", 1.7), "run": ("fear", 1.3),
    "khiếp": ("fear", 1.7), "hãi": ("fear", 1.6), "ngại": ("fear", 1.1),
    # Surprise
    "sốc": ("surprise", 1.7), "ngờ": ("surprise", 1.4), "ồ": ("surprise", 1.3), "òa": ("surprise", 1.3),
    # Neutral
    "ổn": ("neutral", 0.5), "tạm": ("neutral", 0.7),
}

# Folded / English / Emoji lexicon (used for English, emojis, and no-diacritics Vietnamese)
WORD_LEXICON: dict[str, tuple[str, float]] = {
    # English + safe no-diacritics VI control words (omit bare 'dung' because dùng/đúng/đứng/đừng collide!)
    "khong": ("NEG", 1.0), "chang": ("NEG", 1.0), "cha": ("NEG", 1.0), "chua": ("NEG", 1.0),
    "not": ("NEG", 1.0), "never": ("NEG", 1.0), "no": ("NEG", 1.0),
    "hardly": ("NEG", 1.0), "barely": ("NEG", 1.0), "neither": ("NEG", 1.0), "nor": ("NEG", 1.0),
    "nhung": ("CONTRAST", 1.0), "but": ("CONTRAST", 1.0), "however": ("CONTRAST", 1.0),
    "yet": ("CONTRAST", 1.0), "though": ("CONTRAST", 0.9), "unfortunately": ("CONTRAST", 1.0),
    "although": ("CONCESS", 1.0), "despite": ("CONCESS", 1.0),
    "rat": ("INTENS", 1.6), "qua": ("INTENS", 1.6), "sieu": ("INTENS", 1.7), "cuc": ("INTENS", 1.7),
    "very": ("INTENS", 1.6), "so": ("INTENS", 1.5), "extremely": ("INTENS", 1.8),
    "really": ("INTENS", 1.5), "super": ("INTENS", 1.7), "totally": ("INTENS", 1.6),
    "completely": ("INTENS", 1.6), "utterly": ("INTENS", 1.7), "absolutely": ("INTENS", 1.7), "deeply": ("INTENS", 1.6),
    "hoi": ("DIMIN", 0.6), "slightly": ("DIMIN", 0.6), "somewhat": ("DIMIN", 0.65), "mildly": ("DIMIN", 0.6),
    # Safe no-diacritics VI emotion words (avoiding ambiguous tonal words like toi/do/so/hoang/dau/nho)
    "vui": ("joy", 1.5), "thich": ("joy", 1.4), "yeu": ("joy", 1.4), "tot": ("joy", 1.2),
    "dep": ("joy", 1.2), "ngon": ("joy", 1.4), "tuyet": ("joy", 1.5), "suong": ("joy", 1.4),
    "buon": ("sadness", 1.6), "chan": ("sadness", 1.4), "khoc": ("sadness", 1.6), "tiec": ("sadness", 1.3),
    "tuc": ("anger", 1.7), "gian": ("anger", 1.7), "ghet": ("anger", 1.7), "buc": ("anger", 1.6),
    "dien": ("anger", 1.4), "hong": ("anger", 1.3), "rac": ("anger", 1.6),
    "te": ("neg_eval", 1.4), "xau": ("neg_eval", 1.3), "kem": ("neg_eval", 1.3),
    "khiep": ("fear", 1.6), "soc": ("surprise", 1.7), "binh_thuong": ("neutral", 1.4),
    # English Joy
    "happy": ("joy", 1.5), "joy": ("joy", 1.6), "joyful": ("joy", 1.6), "love": ("joy", 1.5),
    "loved": ("joy", 1.5), "great": ("joy", 1.4), "awesome": ("joy", 1.6), "amazing": ("joy", 1.6),
    "wonderful": ("joy", 1.6), "excellent": ("joy", 1.5), "fantastic": ("joy", 1.6),
    "delighted": ("joy", 1.6), "thrilled": ("joy", 1.6), "excited": ("joy", 1.5),
    "glad": ("joy", 1.4), "cheerful": ("joy", 1.5), "pleased": ("joy", 1.4), "good": ("joy", 1.2),
    "nice": ("joy", 1.1), "best": ("joy", 1.4), "delicious": ("joy", 1.4), "proud": ("joy", 1.4),
    "grateful": ("joy", 1.4), "blessed": ("joy", 1.4), "smile": ("joy", 1.2), "smiled": ("joy", 1.3), "laugh": ("joy", 1.3),
    # English Sadness & un_pos
    "unhappy": ("un_pos", 1.6), "unsatisfied": ("un_pos", 1.5), "unpleasant": ("un_pos", 1.5),
    "sad": ("sadness", 1.6), "depressed": ("sadness", 1.7), "depressing": ("sadness", 1.7),
    "lonely": ("sadness", 1.6), "miserable": ("sadness", 1.7), "heartbroken": ("sadness", 1.8),
    "heartbreaking": ("sadness", 1.8), "disappointed": ("sadness", 1.6), "disappointing": ("sadness", 1.6),
    "sorry": ("sadness", 1.2), "grief": ("sadness", 1.7), "sorrow": ("sadness", 1.7),
    "cry": ("sadness", 1.6), "crying": ("sadness", 1.6), "tears": ("sadness", 1.6),
    "hopeless": ("sadness", 1.7), "gloomy": ("sadness", 1.6), "hurt": ("sadness", 1.4),
    "boring": ("sadness", 1.3), "missed": ("sadness", 1.2), "regret": ("sadness", 1.4),
    "down": ("sadness", 0.9), "empty": ("sadness", 1.1), "tired": ("sadness", 1.0),
    # English Anger & neg_eval
    "angry": ("anger", 1.7), "mad": ("anger", 1.6), "furious": ("anger", 1.8), "rage": ("anger", 1.8),
    "hate": ("anger", 1.7), "hated": ("anger", 1.7), "annoyed": ("anger", 1.6), "annoying": ("anger", 1.6),
    "frustrated": ("anger", 1.7), "frustrating": ("anger", 1.7), "irritated": ("anger", 1.6),
    "outraged": ("anger", 1.8), "useless": ("anger", 1.6), "broken": ("anger", 1.4),
    "ruined": ("anger", 1.6), "trash": ("anger", 1.6), "garbage": ("anger", 1.6), "scam": ("anger", 1.8),
    "rude": ("anger", 1.6), "stupid": ("anger", 1.5), "crash": ("anger", 1.4), "crashed": ("anger", 1.5),
    "crashes": ("anger", 1.5), "unacceptable": ("anger", 1.7),
    "bad": ("neg_eval", 1.4), "terrible": ("neg_eval", 1.6), "horrible": ("neg_eval", 1.6),
    "awful": ("neg_eval", 1.6), "worst": ("neg_eval", 1.7), "poor": ("neg_eval", 1.3),
    # English Fear
    "afraid": ("fear", 1.6), "scared": ("fear", 1.7), "terrified": ("fear", 1.8), "fear": ("fear", 1.6),
    "fearful": ("fear", 1.6), "anxious": ("fear", 1.7), "worried": ("fear", 1.6), "worry": ("fear", 1.5),
    "nervous": ("fear", 1.6), "panic": ("fear", 1.8), "panicking": ("fear", 1.8), "dread": ("fear", 1.7),
    "frightened": ("fear", 1.7), "creepy": ("fear", 1.5), "scary": ("fear", 1.6), "threat": ("fear", 1.5),
    "danger": ("fear", 1.5), "unsafe": ("fear", 1.6), "uneasy": ("fear", 1.5), "trembling": ("fear", 1.6),
    # English Surprise
    "wow": ("surprise", 1.6), "whoa": ("surprise", 1.6), "surprised": ("surprise", 1.7),
    "surprising": ("surprise", 1.6), "shocked": ("surprise", 1.8), "shocking": ("surprise", 1.8),
    "astonished": ("surprise", 1.8), "astonishment": ("surprise", 1.7), "amazed": ("surprise", 1.6),
    "stunned": ("surprise", 1.8), "unexpected": ("surprise", 1.6), "unbelievable": ("surprise", 1.6),
    "suddenly": ("surprise", 1.0), "omg": ("surprise", 1.7), "twist": ("surprise", 1.3),
    # English Neutral
    "normal": ("neutral", 1.3), "normally": ("neutral", 1.3), "average": ("neutral", 1.3),
    "okay": ("neutral", 1.1), "ok": ("neutral", 1.0), "fine": ("neutral", 0.9),
    "regular": ("neutral", 1.2), "standard": ("neutral", 1.2),
    # Emojis
    "😀": ("joy", 1.6), "😃": ("joy", 1.6), "😄": ("joy", 1.6), "😁": ("joy", 1.6),
    "😊": ("joy", 1.6), "🥰": ("joy", 1.7), "😍": ("joy", 1.7), "❤️": ("joy", 1.6), "👍": ("joy", 1.4), "🎉": ("joy", 1.5),
    "😢": ("sadness", 1.7), "😭": ("sadness", 1.8), "💔": ("sadness", 1.8), "😞": ("sadness", 1.6), "😔": ("sadness", 1.6),
    "😡": ("anger", 1.8), "😠": ("anger", 1.7), "🤬": ("anger", 1.9), "😤": ("anger", 1.6), "👎": ("anger", 1.5),
    "😨": ("fear", 1.7), "😰": ("fear", 1.7), "😱": ("fear", 1.7), "😟": ("fear", 1.5), "🥶": ("fear", 1.5),
    "😲": ("surprise", 1.7), "😮": ("surprise", 1.6), "🤯": ("surprise", 1.8), "😯": ("surprise", 1.6),
    "😐": ("neutral", 1.5), "😶": ("neutral", 1.4),
}

_NEG_EVENT_WORDS = {
    "hong", "loi", "mat", "tre", "muon", "cham", "crash", "crashed", "crashes", "broken",
    "failed", "fail", "delay", "delayed", "ruined", "bug", "bugs", "error", "lag", "gone", "waste",
}

_EMOJI_RE = r"[😀😃😄😁😊🥰😍❤️👍🎉😢😭💔😞😔😡😠🤬😤👎😨😰😱😟🥶😲😮🤯😯😐😶]"
_TOK_RE = re.compile(rf"{_EMOJI_RE}|[a-zA-ZÀ-ỹ0-9]+(?:'[a-zA-Z]+)?|[!?.,;:]")
_VI_DIACRITIC_RE = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]")


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    nf = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nf if unicodedata.category(ch) != "Mn")


def tokenize_text(text: str) -> tuple[list[str], list[str], bool, dict[str, float]]:
    has_diacritics = bool(_VI_DIACRITIC_RE.search(text))
    raw = _TOK_RE.findall(text)
    upper_words = sum(1 for t in raw if len(t) >= 2 and t.isupper() and any(c.isalpha() for c in t))
    alpha_words = sum(1 for t in raw if any(c.isalpha() for c in t))
    excl = text.count("!")
    quest = text.count("?")

    raw_low, folded = [], []
    for t in raw:
        tl = t.lower()
        if tl.endswith("n't") and len(tl) > 3:
            stem = strip_accents(tl[:-3])
            raw_low.extend([tl[:-3], "not"])
            folded.extend([SLANG_MAP.get(stem, stem), "not"])
        else:
            f = strip_accents(tl)
            f = SLANG_MAP.get(f, f)
            raw_low.append(tl)
            folded.append(f)

    stats = {
        "excl": min(excl, 3) / 3.0,
        "quest": min(quest, 3) / 3.0,
        "excl_quest": 1.0 if ("?!" in text or "!?" in text) else 0.0,
        "caps_ratio": upper_words / max(alpha_words, 1),
    }
    return raw_low, folded, has_diacritics, stats


def _merge_phrases(raw_low: list[str], folded: list[str]) -> list[tuple[str, str]]:
    """Greedy longest-match phrase merger returning [(raw_tok_or_phrase, folded_tok_or_phrase)]."""
    out = []
    i, n = 0, len(folded)
    while i < n:
        matched = None
        for span in (4, 3, 2):
            if i + span <= n:
                cand = " ".join(folded[i:i + span])
                if cand in PHRASE_LEXICON:
                    matched = (" ".join(raw_low[i:i + span]), cand, span)
                    break
        if matched is not None:
            out.append((matched[0], matched[1]))
            i += matched[2]
        else:
            out.append((raw_low[i], folded[i]))
            i += 1
    return out


def _lookup_tag(raw_tok: str, fold_tok: str, has_diacritics: bool) -> tuple[str, float] | None:
    # 1. Multi-word phrase match (context disambiguates)
    if fold_tok in PHRASE_LEXICON:
        return PHRASE_LEXICON[fold_tok]
    # 2. If text has Vietnamese diacritics, check exact accented VI lexicon FIRST!
    if has_diacritics:
        if raw_tok in VI_ACCENTED_LEXICON:
            return VI_ACCENTED_LEXICON[raw_tok]
        # Only fall through to English / Emoji entries (skip folded VI words so 'hoang' != 'hoảng', 'tôi' != 'tồi')
        if raw_tok == fold_tok and fold_tok in WORD_LEXICON:
            # Skip ambiguous Vietnamese words that carry different tone meaning when unaccented
            if fold_tok not in {"te", "xau", "kem", "chan", "dien", "hong", "rac", "tuc", "gian", "ghet", "buc", "soc", "khiep", "vui", "thich", "yeu", "tot", "dep", "ngon", "tuyet", "suong", "buon", "khoc", "tiec", "rat", "qua", "sieu", "cuc", "hoi", "khong", "chang", "cha", "dung", "chua", "nhung"}:
                return WORD_LEXICON[fold_tok]
        return None
    # 3. No-diacritics Vietnamese or English -> folded lexicon
    return WORD_LEXICON.get(fold_tok)


def compositional_scope_encode(text: str) -> tuple[np.ndarray, list[str], dict]:
    """Exact Compositional Scope State Machine (Frozen Rule Backbone).

    Returns:
      - emo_total: 6-dim exact composed emotion activation vector
      - scoped_tokens: negation-tagged tokens for sparse learned head
      - info: structural metadata dict (lex_hits, neg_count, has_contrast, has_concess, has_sarcasm)
    """
    raw_low, folded, has_diacritics, stats = tokenize_text(text)
    merged = _merge_phrases(raw_low, folded)

    # Clause segmentation on CONTRAST or comma following CONCESS
    clauses: list[list[tuple[str, str]]] = [[]]
    has_contrast = False
    has_concess = False

    for pair in merged:
        raw_t, fold_t = pair
        tag = _lookup_tag(raw_t, fold_t, has_diacritics)
        if tag is not None and tag[0] == "CONTRAST":
            has_contrast = True
            clauses.append([])
        elif tag is not None and tag[0] == "CONCESS":
            has_concess = True
        elif fold_t in (",", ";") and has_concess and len(clauses) == 1 and clauses[0]:
            clauses.append([])
        else:
            clauses[-1].append(pair)

    n_cl = len(clauses)
    clause_weights = [1.0] * n_cl
    if (has_contrast or has_concess) and n_cl >= 2:
        for idx in range(n_cl - 1):
            clause_weights[idx] = 0.20
        clause_weights[-1] = 2.40

    emo_total = np.zeros(6, dtype=np.float64)
    scoped_tokens: list[str] = []
    neg_count = 0
    sarcasm_explicit = 0.0
    sarcasm_maybe = 0.0
    pos_surface = 0.0
    neg_event_hits = 0
    lex_hits = 0

    for cl_pairs, cw in zip(clauses, clause_weights):
        neg_parity = 1  # +1 = affirmative, -1 = negated
        neg_window = 0
        intens = 1.0
        cl_emo = np.zeros(6, dtype=np.float64)

        for raw_t, fold_t in cl_pairs:
            if fold_t in (".", "!", "?", ",", ";", ":"):
                neg_parity = 1
                neg_window = 0
                intens = 1.0
                continue

            if fold_t in _NEG_EVENT_WORDS or any(w in _NEG_EVENT_WORDS for w in fold_t.split()):
                neg_event_hits += 1

            tag = _lookup_tag(raw_t, fold_t, has_diacritics)
            if tag is not None:
                kind, val = tag
                if kind == "NEU_SKIP":
                    continue
                if kind == "NEG":
                    neg_parity *= -1
                    neg_window = 5
                    neg_count += 1
                    scoped_tokens.append("SYS_NEG")
                    continue
                if kind == "NEG_END":
                    # Trailing emphatic negator ("chút nào", "not at all") reinforces existing negation, doesn't double-flip
                    continue
                if kind == "INTENS":
                    intens = max(intens, val)
                    continue
                if kind == "DIMIN":
                    intens = min(intens, val)
                    continue
                if kind == "SARCASM":
                    sarcasm_explicit += val
                    lex_hits += 1
                    continue
                if kind == "SARCASM_MAYBE":
                    sarcasm_maybe += val
                    pos_surface += val
                    lex_hits += 1
                    cl_emo[EMO2ID["joy"]] += val
                    continue
                if kind in CH2ID:
                    lex_hits += 1
                    ch_vec = np.zeros(len(CHANNELS), dtype=np.float64)
                    ch_vec[CH2ID[kind]] = val * intens
                    if kind == "joy" and neg_parity == 1:
                        pos_surface += val
                    proj = (ch_vec @ M_NEG) if (neg_parity == -1) else (ch_vec @ M_AFF)
                    cl_emo += proj
                    scoped_tokens.append(f"NEG_{fold_t}" if neg_parity == -1 else fold_t)
                    intens = 1.0
                    if neg_window > 0:
                        neg_window -= 1
                        if neg_window == 0:
                            neg_parity = 1
                    continue

            scoped_tokens.append(f"NEG_{fold_t}" if neg_parity == -1 else fold_t)
            if neg_window > 0:
                neg_window -= 1
                if neg_window == 0:
                    neg_parity = 1

        emo_total += cw * cl_emo

    # Sarcasm / Irony override: explicit sarcasm marker OR (positive surface + negative event without contrast/concess)
    has_sarcasm = False
    if sarcasm_explicit > 0.0 or (pos_surface >= 1.1 and neg_event_hits >= 1 and not has_contrast and not has_concess) or (sarcasm_maybe > 0.0 and neg_event_hits >= 1):
        has_sarcasm = True
        joy_amt = max(emo_total[EMO2ID["joy"]], 1.5)
        emo_total[EMO2ID["joy"]] = -1.5 * joy_amt
        emo_total[EMO2ID["anger"]] += 1.6 * joy_amt + sarcasm_explicit + sarcasm_maybe

    if stats["excl_quest"] > 0.0 and emo_total[EMO2ID["anger"]] < 1.5:
        emo_total[EMO2ID["surprise"]] += 1.2
        lex_hits += 1

    info = {
        "lex_hits": lex_hits,
        "neg_count": neg_count,
        "has_contrast": has_contrast,
        "has_concess": has_concess,
        "has_sarcasm": has_sarcasm,
        "has_structure": (neg_count > 0) or has_contrast or has_concess or has_sarcasm,
        "has_diacritics": has_diacritics,
    }
    return emo_total, scoped_tokens, info


def rule_only_predict(text: str, refuse_if_empty: bool = False) -> int | None:
    emo, _, info = compositional_scope_encode(text)
    if info["lex_hits"] == 0 and not info["has_sarcasm"]:
        return None if refuse_if_empty else EMO2ID["neutral"]
    top = int(np.argmax(emo))
    if emo[top] <= 0.15:
        return EMO2ID["neutral"]
    return top


def extract_sparse_keys(text: str, scoped_tokens: list[str], use_char_ngrams: bool = True) -> list[str]:
    keys = list(scoped_tokens)
    for a, b in zip(scoped_tokens, scoped_tokens[1:]):
        keys.append(f"{a}|{b}")
    if use_char_ngrams:
        folded_str = " ".join(re.findall(r"[a-z0-9]+", strip_accents(text.lower())))
        if len(folded_str) >= 3:
            padded = f"^{folded_str}$"
            for k in (3, 4):
                for i in range(len(padded) - k + 1):
                    keys.append(f"c{k}:{padded[i:i + k]}")
    return keys


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class EmotionNet:
    """Scope-Gated Frozen Compositional Backbone + Learned Sparse N-gram Hybrid Emotion Model.

    Logits formula:
      logits(x) = gamma_rule * emo_comp(x) + gamma_lex(x) * (sum_i W_lex[i] / sqrt(|F(x)|)) + b
    where:
      - `emo_comp(x)` comes from the FROZEN compositional scope state machine (exact negation parity,
        M_AFF/M_NEG matrices, clause contrast, intensifiers, sarcasm).
      - `gamma_lex(x)` is automatically gated down to `struct_gate` (default 0.20) when active
        structural operators (negation/contrast/sarcasm) are present so bag-of-words n-grams NEVER
        override exact linguistic scope, and stays 1.0 on open/unstructured text so learned n-grams
        handle unseen domain phrasing & neutral facts.
    """

    def __init__(
        self,
        vocab: list[str],
        use_comp: bool = True,
        use_sparse: bool = True,
        use_char_ngrams: bool = True,
        gamma_rule: float = 2.0,
        struct_gate: float = 0.15,
    ):
        self.vocab = list(vocab)
        self.v2i = {k: i for i, k in enumerate(self.vocab)}
        self.use_comp = bool(use_comp)
        self.use_sparse = bool(use_sparse)
        self.use_char_ngrams = bool(use_char_ngrams)
        self.gamma_rule = float(gamma_rule)
        self.struct_gate = float(struct_gate)
        self.num_classes = len(EMOTIONS)
        self.tau = 0.0
        self.min_known_ratio = 0.0

        self.W_lex = np.zeros((max(len(self.vocab), 1), self.num_classes), dtype=np.float64)
        self.b = np.zeros(self.num_classes, dtype=np.float64)

    def _featurize(self, texts: list[str]):
        emo_comp = np.zeros((len(texts), 6), dtype=np.float64)
        word_rows: list[list[int]] = []
        char_rows: list[list[int]] = []
        lex_hits = np.zeros(len(texts), dtype=np.int32)
        has_struct = np.zeros(len(texts), dtype=bool)
        known_ratios = np.zeros(len(texts), dtype=np.float64)
        for i, t in enumerate(texts):
            e_vec, scoped, info = compositional_scope_encode(t)
            emo_comp[i] = e_vec
            lex_hits[i] = info["lex_hits"]
            has_struct[i] = info["has_structure"]
            keys = extract_sparse_keys(t, scoped, use_char_ngrams=self.use_char_ngrams)
            w_idxs, c_idxs = [], []
            for k in set(keys):
                idx = self.v2i.get(k)
                if idx is not None:
                    if k.startswith("c3:") or k.startswith("c4:"):
                        c_idxs.append(idx)
                    else:
                        w_idxs.append(idx)
            word_rows.append(w_idxs)
            char_rows.append(c_idxs)
            word_keys = [k for k in scoped if not k.startswith("SYS_")]
            known_w = sum(
                1 for k in word_keys
                if k in self.v2i or k.removeprefix("NEG_") in WORD_LEXICON or k.removeprefix("NEG_") in PHRASE_LEXICON
            )
            if info["lex_hits"] > 0:
                known_ratios[i] = 1.0
            else:
                known_ratios[i] = known_w / max(len(word_keys), 1)
        return emo_comp, word_rows, char_rows, lex_hits, has_struct, known_ratios

    def _logits_batch(self, emo_comp: np.ndarray, word_rows: list[list[int]], char_rows: list[list[int]], has_struct: np.ndarray):
        N = len(emo_comp)
        logits = np.broadcast_to(self.b, (N, self.num_classes)).copy()
        if self.use_comp:
            logits += self.gamma_rule * emo_comp
        if self.use_sparse and len(self.vocab) > 0:
            for i, (w_idxs, c_idxs) in enumerate(zip(word_rows, char_rows)):
                g = self.struct_gate if (self.use_comp and has_struct[i]) else 1.0
                if w_idxs:
                    logits[i] += g * (self.W_lex[w_idxs].sum(axis=0) / np.sqrt(len(w_idxs)))
                if c_idxs:
                    logits[i] += (0.5 * g) * (self.W_lex[c_idxs].sum(axis=0) / np.sqrt(len(c_idxs)))
        return logits

    @classmethod
    def train(
        cls,
        train_data: list[tuple[str, int]],
        min_df: int = 1,
        use_comp: bool = True,
        use_sparse: bool = True,
        use_char_ngrams: bool = True,
        gamma_rule: float = 2.0,
        struct_gate: float = 0.15,
        teacher_probs: np.ndarray | None = None,
        alpha_kd: float = 0.5,
        lr: float = 0.05,
        steps: int = 240,
        l2_lex: float = 1e-3,
    ) -> "EmotionNet":
        texts = [t for t, _ in train_data]
        y = np.array([int(lbl) for _, lbl in train_data], dtype=np.int64)

        df: Counter[str] = Counter()
        if use_sparse:
            for t in texts:
                _, scoped, _ = compositional_scope_encode(t)
                for k in set(extract_sparse_keys(t, scoped, use_char_ngrams=use_char_ngrams)):
                    df[k] += 1
        vocab = sorted(k for k, c in df.items() if c >= min_df)

        net = cls(
            vocab=vocab,
            use_comp=use_comp,
            use_sparse=use_sparse,
            use_char_ngrams=use_char_ngrams,
            gamma_rule=gamma_rule,
            struct_gate=struct_gate,
        )
        emo_comp, word_rows, char_rows, _, has_struct, _ = net._featurize(texts)
        N = len(texts)
        y_oh = np.eye(net.num_classes)[y]
        target = (1.0 - alpha_kd) * y_oh + alpha_kd * teacher_probs if teacher_probs is not None else y_oh

        # Strictly freeze compositional backbone: optimize ONLY W_lex and b!
        params = [net.W_lex, net.b]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8

        for step in range(1, steps + 1):
            logits = net._logits_batch(emo_comp, word_rows, char_rows, has_struct)
            probs = _softmax(logits)
            dlogits = (probs - target) / N

            gW_lex = np.zeros_like(net.W_lex)
            gb = dlogits.sum(axis=0)
            if net.use_sparse and len(net.vocab) > 0:
                for i, (w_idxs, c_idxs) in enumerate(zip(word_rows, char_rows)):
                    g = net.struct_gate if (net.use_comp and has_struct[i]) else 1.0
                    if w_idxs:
                        gW_lex[w_idxs] += dlogits[i] * (g / np.sqrt(len(w_idxs)))
                    if c_idxs:
                        gW_lex[c_idxs] += dlogits[i] * ((0.5 * g) / np.sqrt(len(c_idxs)))
                gW_lex += l2_lex * net.W_lex

            for j, (p, g) in enumerate(zip(params, [gW_lex, gb])):
                m[j] = b1_a * m[j] + (1.0 - b1_a) * g
                v[j] = b2_a * v[j] + (1.0 - b2_a) * (g * g)
                p -= lr * (m[j] / (1.0 - b1_a ** step)) / (np.sqrt(v[j] / (1.0 - b2_a ** step)) + eps)

        return net

    def predict_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        emo_comp, word_rows, char_rows, lex_hits, has_struct, known_ratios = self._featurize(texts)
        logits = self._logits_batch(emo_comp, word_rows, char_rows, has_struct)
        return _softmax(logits), lex_hits, known_ratios

    def calibrate_refusal(
        self,
        dev_data: list[tuple[str, int]],
        target_acc: float = 0.98,
        min_coverage: float = 0.95,
        min_known: float = 0.25,
    ) -> float:
        """Choose margin threshold `tau` strictly on DEV.

        Picks the HIGHEST safety margin `tau` that meets both `target_acc` and `min_coverage` on DEV,
        so genuinely implicit / zero-signal open-world sentences (low margin) are refused/escalated
        instead of hallucinating a label.
        """
        texts = [t for t, _ in dev_data]
        y = np.array([int(lbl) for _, lbl in dev_data])
        probs, _, _ = self.predict_proba(texts)
        srt = np.sort(probs, axis=1)
        margins = srt[:, -1] - srt[:, -2]
        preds = probs.argmax(axis=1)
        best_tau = 0.0
        for cand in np.linspace(0.0, 0.95, 96):
            keep = margins >= cand
            cov = float(keep.mean())
            if cov < min_coverage:
                break
            if float((preds[keep] == y[keep]).mean()) >= target_acc:
                best_tau = float(cand)
        self.tau = best_tau
        self.min_known_ratio = float(min_known)
        return best_tau

    def predict_one(self, text: str, allow_refuse: bool = False) -> dict:
        probs, lex_hits, known = self.predict_proba([text])
        p = probs[0]
        srt = np.sort(p)
        margin = float(srt[-1] - srt[-2])
        cls_id = int(p.argmax())
        refused = bool(allow_refuse and (known[0] < self.min_known_ratio or margin < self.tau))
        return {
            "label": None if refused else EMOTIONS[cls_id],
            "id": None if refused else cls_id,
            "confidence": float(p[cls_id]),
            "margin": margin,
            "known_ratio": float(known[0]),
            "lex_hits": int(lex_hits[0]),
            "probs": {EMOTIONS[i]: round(float(p[i]), 4) for i in range(self.num_classes)},
        }

    def __call__(self, text: str, allow_refuse: bool = True) -> str | None:
        return self.predict_one(text, allow_refuse=allow_refuse)["label"]

    def save(self, path: str) -> None:
        tensors = {"W_lex": self.W_lex, "b": self.b, "M_aff": M_AFF, "M_neg": M_NEG}
        meta = {
            "format": "weightsmith-emotion-v2",
            "emotions": json.dumps(list(EMOTIONS)),
            "vocab": json.dumps(self.vocab),
            "use_comp": int(self.use_comp),
            "use_sparse": int(self.use_sparse),
            "use_char_ngrams": int(self.use_char_ngrams),
            "gamma_rule": self.gamma_rule,
            "struct_gate": self.struct_gate,
            "tau": self.tau,
            "min_known_ratio": self.min_known_ratio,
        }
        save(tensors, path, meta)

    @classmethod
    def load(cls, path: str) -> "EmotionNet":
        t, m = load_with_meta(path)
        net = cls(
            vocab=json.loads(m["vocab"]),
            use_comp=bool(int(m["use_comp"])),
            use_sparse=bool(int(m["use_sparse"])),
            use_char_ngrams=bool(int(m["use_char_ngrams"])),
            gamma_rule=float(m["gamma_rule"]),
            struct_gate=float(m["struct_gate"]),
        )
        net.W_lex = t["W_lex"]
        net.b = t["b"]
        net.tau = float(m["tau"])
        net.min_known_ratio = float(m["min_known_ratio"])
        return net
