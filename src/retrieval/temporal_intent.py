from __future__ import annotations

import json
import re
from typing import Any, List, Literal, Optional, Tuple

from src.models.schema import TemporalIntentResult

ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2}-[01]\d-[0-3]\d)\b")
YEAR_RE = re.compile(r"(?<!\d)((?:19\d{2}|20[0-3]\d))(?!\d)")
# Pre-1900 historical years (1000-1899) only matched with explicit temporal context so ports/counts (e.g. 1024, 1200 QPS) are never mistaken for years
PRE1900_YEAR_RE = re.compile(
    r"(?:(?:\b(?:in|from|to|until|till|before|after|during|around|circa|since|between|by|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+)(1[0-8]\d{2})(?!\d)"
    r"|(?<!\d)(1[0-8]\d{2})年)",
    re.IGNORECASE,
)

# Diachronic cues: asking for evolution, timeline, comparison, or multi-version diff
DIACHRONIC_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("evolution_cn", re.compile(r"(演进|演变|变迁|迭代过程|发展历程|演进历程|版本演进|历史演进|时间线|演进路径)")),
    ("compare_cn", re.compile(r"(对比|比较|新旧对比|新旧版本|前后对比|前后差异|版本差异|不同版本|各版本|不同阶段|三个阶段|新旧方案)")),
    ("change_cn", re.compile(r"(升级前后|迁移前后|重构前后|经历了哪些变化|发生了哪些变化|做了哪些调整|改了哪些|如何从.+迁移|从.+演进到|从.+升级到|从.+变更为|v1.{0,12}v[23])", re.IGNORECASE)),
    ("evolution_en", re.compile(r"\b(evolution|evolve|evolved|evolving|timeline|progression|across\s+versions|over\s+time|change\s+over\s+time)\b", re.IGNORECASE)),
    ("compare_en", re.compile(r"\b(compare|comparison|difference\s+between|differ\s+between|versus|vs\.?|old\s+and\s+new|previous\s+and\s+current|how\s+did\s+.+\s+change|from\s+v1\s+to\s+v[23])\b", re.IGNORECASE)),
)

# Historical cues: asking about a past point in time, legacy/deprecated design, or deprecation rationale
HISTORICAL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("deprecation_why_cn", re.compile(r"(?:为什么|为何)[^。！？?!\n]{0,24}(?:被弃用|弃用|被废弃|废弃|淘汰|放弃|替换|移除)|(弃用原因|废弃原因|淘汰原因)")),
    ("before_migration_cn", re.compile(r"(?:迁移|升级|切换|替换|重构|废弃|弃用|改造)[^。！？?!\n]{0,20}(?:之前|前)")),
    ("legacy_cn", re.compile(r"(旧版|旧系统|旧方案|旧架构|旧配置|旧参数|旧策略|老版本|老系统|早期|最初|初版|初始版本|第一版|上一版|原先|原来|以前|曾经|当年|当时|那时|历史版本|之前采用|之前使用|之前用|之前配置|之前是|v1版|v1版本)", re.IGNORECASE)),
    ("deprecation_why_en", re.compile(r"\b(why\s+was\s+.+\s+(?:deprecated|replaced|abandoned|dropped|removed|retired)|reason\s+for\s+deprecat\w+|deprecated\s+because)\b", re.IGNORECASE)),
    ("legacy_en", re.compile(r"\b(originally|previously|formerly|used\s+to|in\s+the\s+past|back\s+in|initial\s+version|earlier\s+version|old\s+(?:version|system|config|setup|architecture|design|setting)|older\s+version|prior\s+version|legacy|prior\s+to|before\s+(?:migrat\w+|upgrad\w+|switch\w+|mov\w+|replac\w+)|at\s+first|historical)\b", re.IGNORECASE)),
)

# Past-tense / point-in-time historical anchor patterns (disambiguates TimeQA queries like "was active in 2025")
PAST_TENSE_ANCHOR_RE = re.compile(
    r"\b(?:was|were|did|had)\b|\b(?:in|during|around|circa|as\s+of|back\s+in|from)\s+(?:1\d{3}|20[0-3]\d)\b",
    re.IGNORECASE,
)
STRICT_PRESENT_EN_RE = re.compile(
    r"\b(?:currently|now|today|at\s+present|presently|up-to-date|most\s+recent|as\s+of\s+now|latest)\b",
    re.IGNORECASE,
)

# Latest cues: explicitly asking for current / active / production state
LATEST_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("latest_cn", re.compile(r"(目前|当前|现在|最新|现行|如今|线上当前|生产环境目前|最终采用|(?<!实)现阶段|最新的)")),
    ("latest_en", re.compile(r"\b(currently|current|latest|now|today|at\s+present|presently|up-to-date|most\s+recent|active|as\s+of\s+now)\b", re.IGNORECASE)),
)


class TemporalIntentClassifier:
    """
    Query Temporal Intent Classifier for ChronoDebias.

    Classifies user query `q` into:
        I(q) in {"latest", "historical", "diachronic"}
    and returns the continuous recency-gating strength alpha(q):
        - "latest"     -> alpha_latest     (default 1.0): full recency decay & deprecation suppression
        - "historical" -> alpha_historical (default 0.0): zero recency decay / zero deprecation penalty,
                                                          plus extracted target_year/target_date for alignment boost
        - "diachronic" -> alpha_diachronic (default 0.3): gentle recency weighting preserving both old & new versions

    Supports both:
      1. Fast deterministic multilingual (CN + EN) rule/pattern classifier (`mode="deterministic"`, <0.1ms, zero API cost).
      2. Optional LLM-based classifier (`mode="llm"`) with seamless deterministic fallback.
    """

    def __init__(
        self,
        mode: Literal["deterministic", "llm"] = "deterministic",
        llm_client: Optional[Any] = None,
        reference_year: int = 2026,
        alpha_latest: float = 1.0,
        alpha_historical: float = 0.0,
        alpha_diachronic: float = 0.3,
    ) -> None:
        self.mode = mode
        self.llm_client = llm_client
        self.reference_year = int(reference_year)
        self.alpha_map = {
            "latest": float(alpha_latest),
            "historical": float(alpha_historical),
            "diachronic": float(alpha_diachronic),
        }

    def classify(
        self,
        query: str,
        reference_year: Optional[int] = None,
    ) -> TemporalIntentResult:
        ref_yr = int(reference_year) if reference_year is not None else self.reference_year
        if self.mode == "llm" and self.llm_client is not None:
            llm_res = self._classify_with_llm(query, ref_yr)
            if llm_res is not None:
                return llm_res
        return self._classify_deterministic(query, ref_yr)

    @staticmethod
    def _extract_temporal_anchors(query: str) -> Tuple[Optional[str], List[int]]:
        iso_match = ISO_DATE_RE.search(query)
        target_date = iso_match.group(1) if iso_match else None
        year_set = {int(y) for y in YEAR_RE.findall(query)}
        for g1, g2 in PRE1900_YEAR_RE.findall(query):
            y_str = g1 or g2
            if y_str:
                year_set.add(int(y_str))
        return target_date, sorted(year_set)

    def _classify_deterministic(self, query: str, ref_year: int) -> TemporalIntentResult:
        q = query.strip()
        target_date, years = self._extract_temporal_anchors(q)

        diachronic_cues = [name for name, pat in DIACHRONIC_PATTERNS if pat.search(q)]
        historical_cues = [name for name, pat in HISTORICAL_PATTERNS if pat.search(q)]
        latest_cues = [name for name, pat in LATEST_PATTERNS if pat.search(q)]

        past_years = [y for y in years if y < ref_year]
        # Only treat a bare multi-year span (without explicit comparison/evolution cues) as diachronic when
        # it bridges past-to-present across ref_year (e.g. "2024 to 2026"); pure past intervals like
        # "from May 1997 to May 2001" (max(years) < ref_year, no comparison cues) are historical!
        has_cross_epoch_span = len(years) >= 2 and (max(years) >= ref_year > min(years))

        # 1. Diachronic: explicit comparison/evolution cues OR cross-epoch past-to-present year span
        if diachronic_cues or has_cross_epoch_span:
            cues = list(diachronic_cues)
            if len(years) >= 2 and (max(years) - min(years) >= 1):
                cues.append(f"multi_year:{min(years)}-{max(years)}")
            return TemporalIntentResult(
                intent="diachronic",
                alpha=self.alpha_map["diachronic"],
                target_year=None,
                target_date=None,
                confidence=0.92 if diachronic_cues else 0.85,
                matched_cues=cues,
                classifier_mode="deterministic",
            )

        # 2. Historical: deprecation rationale, legacy/old-version ask, or past year/interval without overriding latest ask
        strong_hist_ask = any(
            c in historical_cues for c in ("deprecation_why_cn", "deprecation_why_en")
        )
        if strong_hist_ask:
            t_year = max(past_years) if past_years else (years[0] if years and years[0] < ref_year else None)
            return TemporalIntentResult(
                intent="historical",
                alpha=self.alpha_map["historical"],
                target_year=t_year,
                target_date=target_date,
                confidence=0.95,
                matched_cues=historical_cues,
                classifier_mode="deterministic",
            )

        # Past-tense point-in-time / interval query (e.g., "What database was active in 2025?",
        # "What position did X hold from May 1997 to May 2001?")
        # Avoid letting bare "active"/"current" override an explicit past-tense + past-year historical ask.
        has_past_tense_anchor = bool(past_years) and bool(PAST_TENSE_ANCHOR_RE.search(q))
        has_strict_present = ("latest_cn" in latest_cues) or bool(STRICT_PRESENT_EN_RE.search(q))
        if has_past_tense_anchor and not has_strict_present:
            t_year = max(past_years)
            cues = list(historical_cues) + [f"past_year:{t_year}", "past_tense_anchor"]
            return TemporalIntentResult(
                intent="historical",
                alpha=self.alpha_map["historical"],
                target_year=t_year,
                target_date=target_date,
                confidence=0.92,
                matched_cues=cues,
                classifier_mode="deterministic",
            )

        if (historical_cues or past_years) and not latest_cues:
            cues = list(historical_cues)
            t_year = max(past_years) if past_years else None
            if t_year is not None:
                cues.append(f"past_year:{t_year}")
            return TemporalIntentResult(
                intent="historical",
                alpha=self.alpha_map["historical"],
                target_year=t_year,
                target_date=target_date,
                confidence=0.90 if (historical_cues and past_years) else 0.85,
                matched_cues=cues,
                classifier_mode="deterministic",
            )

        # Edge case: query mentions BOTH a past year/legacy cue AND a latest cue
        # e.g., "相比2025年，目前方案是什么" -> latest; "2025年旧版当时的配置" -> historical (already handled above)
        if latest_cues and (historical_cues or past_years):
            # Check if asking to compare past vs current ("相比/比起/取代/替代")
            if re.search(r"(相比|比起|对比|不同|区别|compared\s+to|vs\.?|versus)", q, re.IGNORECASE):
                return TemporalIntentResult(
                    intent="diachronic",
                    alpha=self.alpha_map["diachronic"],
                    target_year=None,
                    target_date=None,
                    confidence=0.82,
                    matched_cues=latest_cues + historical_cues + [f"past_year:{y}" for y in past_years],
                    classifier_mode="deterministic",
                )
            return TemporalIntentResult(
                intent="latest",
                alpha=self.alpha_map["latest"],
                target_year=None,
                target_date=None,
                confidence=0.80,
                matched_cues=latest_cues,
                classifier_mode="deterministic",
            )

        # 3. Default / Latest: current truth query
        return TemporalIntentResult(
            intent="latest",
            alpha=self.alpha_map["latest"],
            target_year=None,
            target_date=None,
            confidence=0.92 if latest_cues else 0.78,
            matched_cues=latest_cues if latest_cues else ["default_latest"],
            classifier_mode="deterministic",
        )

    def _classify_with_llm(self, query: str, ref_year: int) -> Optional[TemporalIntentResult]:
        sys_p = (
            "Classify the temporal intent of the user query into exactly one of: "
            '"latest" (wants current/most recent fact), '
            '"historical" (asks about a past year/old/deprecated version or why it was deprecated), or '
            '"diachronic" (compares multiple versions/years or asks about evolution over time). '
            f"Reference current year is {ref_year}. "
            'Return ONLY valid JSON: {"intent": "latest|historical|diachronic", "target_year": int_or_null}.'
        )
        try:
            raw = self.llm_client.chat(sys_p, f"Query: {query}", max_tokens=60, temperature=0.0)
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return None
            parsed = json.loads(m.group(0))
            intent = str(parsed.get("intent", "latest")).strip().lower()
            if intent not in self.alpha_map:
                return None
            ty = parsed.get("target_year")
            target_year = int(ty) if isinstance(ty, (int, float)) or (isinstance(ty, str) and ty.isdigit()) else None
            target_date, _ = self._extract_temporal_anchors(query)
            return TemporalIntentResult(
                intent=intent,  # type: ignore[arg-type]
                alpha=self.alpha_map[intent],
                target_year=target_year if intent == "historical" else None,
                target_date=target_date if intent == "historical" else None,
                confidence=0.90,
                matched_cues=[f"llm:{intent}"],
                classifier_mode="llm",
            )
        except Exception:
            return None
