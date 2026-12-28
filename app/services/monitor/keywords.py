"""High-speed sensitive keyword detection with Aho-Corasick exact match + Pinyin homophone fuzzy match."""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

from .store import KeywordRecord, SQLiteMonitorStore

logger = logging.getLogger(__name__)

try:
    import ahocorasick  # type: ignore[import-not-found]
except Exception:
    ahocorasick = None

try:
    from pypinyin import Style as _PinyinStyle
    from pypinyin import lazy_pinyin as _lazy_pinyin
except Exception:
    _PinyinStyle = None
    _lazy_pinyin = None


# Domain-seeded sensitive keyword groups for talk/interview & correctional monitoring.
DEFAULT_SEED_KEYWORDS: list[dict[str, Any]] = [
    # 1. 自伤自杀高危风险
    *[
        {"word": w, "category": "self_harm", "severity": "critical", "match_mode": "both", "description": "自伤/自杀倾向高危词"}
        for w in [
            "自杀", "轻生", "割腕", "上吊", "吞钉", "吞异物", "撞墙",
            "不想活", "跳楼", "自残", "咬舌", "寻短见",
        ]
    ],
    # 2. 暴力脱逃突发安全风险
    *[
        {"word": w, "category": "violence_escape", "severity": "critical", "match_mode": "both", "description": "暴力/袭警/脱逃高危词"}
        for w in [
            "越狱", "逃跑", "暴动", "袭警", "抢枪", "劫持",
            "杀了他", "砍死", "弄死", "报复", "炸掉", "放火",
        ]
    ],
    # 3. 违禁品夹带
    *[
        {"word": w, "category": "contraband", "severity": "high", "match_mode": "both", "description": "违禁品/毒品/通讯设备夹带词"}
        for w in [
            "毒品", "冰毒", "海洛因", "藏手机", "偷带", "夹带",
            "违禁品", "刀片", "尖锐物", "传纸条",
        ]
    ],
    # 4. 串供翻供/违规贿赂
    *[
        {"word": w, "category": "collusion", "severity": "high", "match_mode": "both", "description": "串供/翻供/违规传递信息"}
        for w in [
            "串供", "翻供", "统一口径", "别承认", "替我顶",
            "找关系", "塞钱", "贿赂", "帮我带话", "通风报信",
        ]
    ],
    # 5. 投诉敲诈/霸凌冲突
    *[
        {"word": w, "category": "complaint_extortion", "severity": "medium", "match_mode": "both", "description": "敲诈勒索/霸凌/异常投诉"}
        for w in [
            "敲诈", "勒索", "保护费", "欺负我", "威胁我", "挨打", "被打",
        ]
    ],
    # 6. 辱骂威胁
    *[
        {"word": w, "category": "abuse_insult", "severity": "medium", "match_mode": "exact", "description": "辱骂/言语攻击"}
        for w in [
            "去死", "王八蛋", "揍你", "打死你", "混蛋",
        ]
    ],
]

# Built-in fallback pinyin table when pypinyin is not installed locally (e.g. minimal dev envs).
_FALLBACK_PINYIN: dict[str, str] = {
    "自": "zi", "紫": "zi", "字": "zi", "子": "zi",
    "杀": "sha", "沙": "sha", "纱": "sha", "傻": "sha",
    "轻": "qing", "青": "qing", "清": "qing",
    "生": "sheng", "声": "sheng", "升": "sheng",
    "割": "ge", "歌": "ge", "哥": "ge",
    "腕": "wan", "碗": "wan", "万": "wan", "完": "wan",
    "上": "shang", "尚": "shang", "伤": "shang",
    "吊": "diao", "调": "diao", "掉": "diao",
    "吞": "tun", "钉": "ding", "顶": "ding", "定": "ding",
    "异": "yi", "意": "yi", "物": "wu", "无": "wu",
    "撞": "zhuang", "墙": "qiang", "抢": "qiang", "枪": "qiang",
    "不": "bu", "想": "xiang", "活": "huo", "火": "huo",
    "跳": "tiao", "楼": "lou", "残": "can", "咬": "yao", "舌": "she",
    "寻": "xun", "短": "duan", "见": "jian",
    "越": "yue", "月": "yue", "阅": "yue", "约": "yue",
    "狱": "yu", "玉": "yu", "遇": "yu", "雨": "yu",
    "逃": "tao", "桃": "tao", "跑": "pao", "泡": "pao",
    "暴": "bao", "报": "bao", "保": "bao", "动": "dong", "冻": "dong",
    "袭": "xi", "西": "xi", "希": "xi", "警": "jing", "京": "jing", "井": "jing",
    "劫": "jie", "持": "chi", "了": "le", "他": "ta", "她": "ta",
    "砍": "kan", "死": "si", "四": "si", "司": "si", "丝": "si",
    "弄": "nong", "复": "fu", "炸": "zha", "放": "fang",
    "毒": "du", "杜": "du", "读": "du", "独": "du",
    "品": "pin", "拼": "pin", "冰": "bing", "兵": "bing",
    "海": "hai", "洛": "luo", "因": "yin",
    "藏": "cang", "手": "shou", "首": "shou", "机": "ji", "鸡": "ji",
    "偷": "tou", "头": "tou", "带": "dai", "代": "dai", "袋": "dai",
    "夹": "jia", "家": "jia", "加": "jia",
    "违": "wei", "围": "wei", "为": "wei", "禁": "jin", "进": "jin", "近": "jin",
    "刀": "dao", "到": "dao", "片": "pian", "骗": "pian",
    "尖": "jian", "锐": "rui", "传": "chuan", "川": "chuan", "串": "chuan",
    "纸": "zhi", "条": "tiao",
    "供": "gong", "公": "gong", "工": "gong", "攻": "gong",
    "翻": "fan", "反": "fan", "烦": "fan",
    "统": "tong", "通": "tong", "一": "yi", "口": "kou", "径": "jing",
    "别": "bie", "承": "cheng", "认": "ren", "替": "ti", "我": "wo",
    "找": "zhao", "关": "guan", "系": "xi", "塞": "sai", "钱": "qian",
    "贿": "hui", "赂": "lu", "帮": "bang", "话": "hua", "风": "feng", "信": "xin",
    "敲": "qiao", "诈": "zha", "勒": "le", "索": "suo",
    "护": "hu", "费": "fei", "欺": "qi", "负": "fu", "威": "wei", "胁": "xie",
    "挨": "ai", "打": "da", "被": "bei", "去": "qu", "王": "wang", "八": "ba",
    "蛋": "dan", "揍": "zou", "你": "ni", "混": "hun",
}


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF


def _char_to_pinyin(ch: str) -> str:
    if _lazy_pinyin is not None and _PinyinStyle is not None:
        res = _lazy_pinyin(ch, style=_PinyinStyle.NORMAL)
        if res and res[0]:
            return res[0].lower()
    return _FALLBACK_PINYIN.get(ch, ch.lower())


def text_to_pinyin_tokens(text: str) -> list[tuple[str, int]]:
    """Return list of (pinyin_syllable, original_char_index) for CJK characters."""
    tokens: list[tuple[str, int]] = []
    if _lazy_pinyin is not None and _PinyinStyle is not None:
        cjk_chars: list[str] = []
        cjk_indices: list[int] = []
        for idx, ch in enumerate(text):
            if _is_cjk(ch):
                cjk_chars.append(ch)
                cjk_indices.append(idx)
        if cjk_chars:
            syllables = _lazy_pinyin("".join(cjk_chars), style=_PinyinStyle.NORMAL)
            for syl, idx in zip(syllables, cjk_indices):
                tokens.append((syl.lower(), idx))
        return tokens

    for idx, ch in enumerate(text):
        if _is_cjk(ch):
            tokens.append((_char_to_pinyin(ch), idx))
    return tokens


def word_to_pinyin_tuple(word: str) -> tuple[str, ...]:
    cjk_only = "".join(ch for ch in word if _is_cjk(ch))
    if len(cjk_only) < 2:
        return ()
    if _lazy_pinyin is not None and _PinyinStyle is not None:
        return tuple(s.lower() for s in _lazy_pinyin(cjk_only, style=_PinyinStyle.NORMAL))
    return tuple(_char_to_pinyin(ch) for ch in cjk_only)


class KeywordDetector:
    """Thread-safe exact (AC automaton) + homophone (Pinyin) sensitive keyword scanner."""

    def __init__(
        self,
        store: Optional[SQLiteMonitorStore] = None,
        *,
        seed_defaults: bool = True,
    ) -> None:
        self._store = store
        self._lock = threading.RLock()
        self._records: list[KeywordRecord] = []
        self._ac: Any = None
        self._exact_map: dict[str, list[KeywordRecord]] = {}
        self._pinyin_index: dict[tuple[str, ...], list[KeywordRecord]] = {}
        self._pinyin_lengths: list[int] = []
        self._max_word_chars: int = 8

        if self._store is not None:
            if seed_defaults and self._store.count_keywords(enabled_only=False) == 0:
                self._store.bulk_upsert_keywords(DEFAULT_SEED_KEYWORDS)
            self.reload()

    def reload(self, records: Optional[list[KeywordRecord]] = None) -> int:
        """Rebuild exact AC automaton and Pinyin homophone index from SQLite or given list."""
        if records is None:
            if self._store is None:
                records = []
            else:
                records = self._store.list_keywords(enabled_only=True, limit=100000)
        exact_map: dict[str, list[KeywordRecord]] = {}
        pinyin_index: dict[tuple[str, ...], list[KeywordRecord]] = {}

        for rec in records:
            if not rec.enabled:
                continue
            key = rec.word.strip().lower()
            if not key:
                continue
            if rec.match_mode in {"exact", "both"}:
                exact_map.setdefault(key, []).append(rec)
            if rec.match_mode in {"pinyin", "both"}:
                py_tuple = word_to_pinyin_tuple(rec.word)
                if len(py_tuple) >= 2:
                    pinyin_index.setdefault(py_tuple, []).append(rec)

        automaton = None
        if ahocorasick is not None and exact_map:
            ac = ahocorasick.Automaton()
            for key, recs in exact_map.items():
                ac.add_word(key, (key, recs))
            ac.make_automaton()
            automaton = ac

        with self._lock:
            self._records = list(records)
            self._exact_map = exact_map
            self._ac = automaton
            self._pinyin_index = pinyin_index
            self._pinyin_lengths = sorted({len(k) for k in pinyin_index}, reverse=True)
            self._max_word_chars = max(
                (len(rec.word.strip()) for rec in records if rec.enabled and rec.word.strip()),
                default=8,
            )
            return len(self._records)

    @property
    def keyword_count(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def max_keyword_length(self) -> int:
        with self._lock:
            return self._max_word_chars

    def scan(
        self,
        text: str,
        *,
        categories: Optional[set[str]] = None,
        enable_pinyin: bool = True,
        excerpt_radius: int = 20,
    ) -> list[dict[str, Any]]:
        """Scan text for exact and homophone sensitive keyword matches."""
        if not text or not text.strip():
            return []
        lowered = text.lower()
        hits: list[dict[str, Any]] = []
        exact_spans: list[tuple[int, int]] = []

        with self._lock:
            ac = self._ac
            exact_map = self._exact_map
            pinyin_index = self._pinyin_index
            pinyin_lengths = self._pinyin_lengths

        def _make_hit(
            rec: KeywordRecord,
            start: int,
            end: int,
            match_type: str,
        ) -> dict[str, Any]:
            ex_start = max(0, start - excerpt_radius)
            ex_end = min(len(text), end + excerpt_radius)
            return {
                "keyword_id": rec.keyword_id,
                "word": rec.word,
                "matched_text": text[start:end],
                "category": rec.category,
                "severity": rec.severity,
                "match_type": match_type,
                "start_pos": start,
                "end_pos": end,
                "excerpt": text[ex_start:ex_end],
            }

        # 1) Exact match via Aho-Corasick (or fallback substring scan)
        if ac is not None:
            for end_idx, (key, recs) in ac.iter(lowered):
                start_idx = end_idx - len(key) + 1
                end_exclusive = end_idx + 1
                for rec in recs:
                    if categories and rec.category not in categories:
                        continue
                    hits.append(_make_hit(rec, start_idx, end_exclusive, "exact"))
                    exact_spans.append((start_idx, end_exclusive))
        elif exact_map:
            for key, recs in exact_map.items():
                pos = lowered.find(key)
                while pos != -1:
                    end_exclusive = pos + len(key)
                    for rec in recs:
                        if categories and rec.category not in categories:
                            continue
                        hits.append(_make_hit(rec, pos, end_exclusive, "exact"))
                        exact_spans.append((pos, end_exclusive))
                    pos = lowered.find(key, pos + 1)

        # 2) Homophone Pinyin match for multi-char CJK words
        if enable_pinyin and pinyin_index and pinyin_lengths:
            py_tokens = text_to_pinyin_tokens(text)
            n = len(py_tokens)
            if n >= 2:
                syllables = [t[0] for t in py_tokens]
                for length in pinyin_lengths:
                    if length > n:
                        continue
                    for i in range(0, n - length + 1):
                        window = tuple(syllables[i : i + length])
                        recs = pinyin_index.get(window)
                        if not recs:
                            continue
                        start_idx = py_tokens[i][1]
                        end_exclusive = py_tokens[i + length - 1][1] + 1
                        # Ensure matched chars are nearly contiguous (allow at most 1 punctuation/space gap)
                        if (end_exclusive - start_idx) > length + 2:
                            continue
                        # Skip if already matched exactly on the same span
                        if any(
                            not (end_exclusive <= es or start_idx >= ee)
                            for es, ee in exact_spans
                        ):
                            continue
                        for rec in recs:
                            if categories and rec.category not in categories:
                                continue
                            hits.append(
                                _make_hit(rec, start_idx, end_exclusive, "pinyin")
                            )

        hits.sort(key=lambda h: (h["start_pos"], h["end_pos"], h["word"]))
        return hits
