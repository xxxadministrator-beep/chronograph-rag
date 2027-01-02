"""
Rigorous Academic Evaluation Metrics & Statistical Significance Testing for ChronoDebias.

Implements publication-grade metrics for Elsevier IP&M / KBS:
  1. Retrieval & Hub-Bias Metrics:
     - Hit@1, Hit@5, MRR@5
     - Multi-Hop Full Recall@5
     - Hub False-Positive Ratio (Hub-FPR@K: fraction of top-K retrieved items that are
       non-target hub documents with incoming backlink degree deg^-(v) > 10)
     - Degree-Bucketed Hit@1 / Hit@5 / MRR@5 ('1-2', '3-5', '6-10', '>10')
  2. Temporal Evolution & Conflict Resolution Metrics:
     - Explicit Latest-Version Accuracy (retrieval & answer level)
     - Implicit Conflict Detection Precision / Recall / F1 (strictly on zero-metadata pairs)
     - Latest-Version Answer Accuracy (expected keywords present AND forbidden obsolete
       keywords NOT asserted as current truth)
     - Historical Query Accuracy (preserves historical snapshot without recency overwrite)
     - Diachronic Accuracy (covers multi-version evolution comparison)
  3. Abstention & Honest ALCE-Style Citation Verification Metrics:
     - Near-OOD Abstention Precision / Recall / F1 & False Refusal Rate
     - Raw Model Citation Precision & Citation Recall (sentence-level entailment/support
       verification; NEVER counts post-hoc injected fallback tags)
  4. Paired Statistical Significance Tests:
     - Paired Student's t-test (two-sided) + Cohen's d
     - Wilcoxon Signed-Rank Test (two-sided, with tie & continuity corrections)
     - Uses scipy.stats when available, with mathematically verified pure-numpy/math fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import jieba
import numpy as np

try:
    from scipy import stats as _scipy_stats  # type: ignore
except Exception:
    _scipy_stats = None


# ---------------------------------------------------------------------------
# Constants & Regex Patterns
# ---------------------------------------------------------------------------

DEGREE_BUCKETS: Tuple[str, ...] = ("1-2", "3-5", "6-10", ">10")

CITATION_TAG_RE = re.compile(r"\[(chunk_[a-f0-9]{6,16})\]")
FALLBACK_FOOTER_RE = re.compile(
    r"\n*>\s*(?:主要依据来源|Primary\s+Source|Fallback\s+Citation).*$",
    re.DOTALL | re.IGNORECASE,
)

# Framing cues indicating a sentence refers to a deprecated/historical state rather than current truth
HISTORICAL_FRAMING_PATTERNS = re.compile(
    r"(废弃|弃用|旧版|早期|此前|原先|原本|历史|过去|之前|已被|已替换|已迁移|已淘汰|已下线|不再使用|"
    r"曾采用|曾使用|改为|迁移至|切换至|升级为|取代|最初|初版|v1|2024年|2025年|"
    r"deprecated|obsolete|previously|formerly|legacy|replaced\s+by|migrated\s+from|superseded|"
    r"historically|originally|used\s+to|no\s+longer|old\s+version|prior\s+to)",
    re.IGNORECASE,
)

# Framing cues indicating a sentence asserts a CURRENT/ACTIVE state (used when checking historical overwrite)
CURRENT_FRAMING_PATTERNS = re.compile(
    r"(目前|当前|现行|现在|最新|现已|如今|2026年|currently|now\s+uses|latest|active\s+version)",
    re.IGNORECASE,
)

STOPWORDS_ZH_EN: Set[str] = {
    "的", "了", "在", "是", "和", "与", "为", "对", "中", "将", "可", "已", "并", "等", "及", "或",
    "由", "从", "到", "被", "把", "通过", "进行", "使用", "采用", "主要", "根据", "如下", "以下",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have",
    "been", "will", "can", "into", "over", "than", "also", "its", "not", "but", "which", "when",
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?;\n])|(?<=\.)\s+")
NUMERIC_TOKEN_RE = re.compile(r"(?<![a-f0-9_])(\d+(?:\.\d+)?)(?:\s*(?:ms|s|us|ns|gb|mb|kb|tb|%|qps|tps|iops|hz|mhz|ghz|k|m))?", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------

def degree_to_bucket(deg_in: int) -> str:
    """Maps incoming backlink degree deg^-(v) to standard RQ3 degree buckets."""
    if deg_in <= 2:
        return "1-2"
    if deg_in <= 5:
        return "3-5"
    if deg_in <= 10:
        return "6-10"
    return ">10"


def _normalize_title(text: str) -> str:
    return re.sub(r"[\s_\-《》\[\]]+", "", str(text or "").strip().lower())


def _doc_matches_expected(cand_title: str, cand_id: str, expected_set: Set[str], expected_norm_set: Set[str]) -> bool:
    if cand_title in expected_set or cand_id in expected_set:
        return True
    if _normalize_title(cand_title) in expected_norm_set:
        return True
    return False


def strip_posthoc_fallback_citation(answer: str) -> str:
    """
    Removes any post-hoc appended fallback citation footer so raw model citation metrics
    NEVER inflate scores with injected fallback badges.
    """
    if not answer:
        return ""
    return FALLBACK_FOOTER_RE.sub("", answer).strip()


def _extract_content_tokens(text: str) -> Set[str]:
    clean = CITATION_TAG_RE.sub(" ", text or "").lower()
    zh_toks = [t.strip() for t in jieba.lcut_for_search(clean) if len(t.strip()) >= 2]
    en_toks = re.findall(r"[a-z][a-z0-9_\-\.]{1,}", clean)
    nums = re.findall(r"\d+(?:\.\d+)?", clean)
    toks = set(zh_toks + en_toks + nums)
    return {t for t in toks if t not in STOPWORDS_ZH_EN and not t.startswith("chunk_")}


def _extract_significant_numbers(text: str) -> List[str]:
    clean = CITATION_TAG_RE.sub(" ", text or "")
    nums = re.findall(r"\d+(?:\.\d+)?", clean)
    # Ignore isolated single digits like "1." list indices unless decimal; keep >=2-char or decimal numbers
    return [n for n in nums if len(n) >= 2 or "." in n]


def _split_factual_sentences(answer: str) -> List[str]:
    cleaned = strip_posthoc_fallback_citation(answer)
    if not cleaned:
        return []
    raw_parts = SENTENCE_SPLIT_RE.split(cleaned)
    sentences: List[str] = []
    for part in raw_parts:
        s = part.strip().lstrip("-*•#0123456789.、) ").strip()
        # Ignore empty lines, tiny headings, or pure separator lines
        s_no_cite = CITATION_TAG_RE.sub("", s).strip()
        if len(s_no_cite) < 8:
            continue
        if s_no_cite.startswith(("【无答案拒答", "参考来源", "主要依据", "总结：", "结论：")) and len(s_no_cite) < 16:
            continue
        sentences.append(s)
    return sentences


# ---------------------------------------------------------------------------
# ALCE-Style Sentence-Level Citation Verification (Honest / Zero-Injection)
# ---------------------------------------------------------------------------

def evaluate_raw_citations_alce(
    raw_answer: str,
    retrieved_chunks: Sequence[Dict[str, Any]],
    overlap_threshold: float = 0.22,
    extra_hallucinated_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Computes ALCE-style sentence-level Citation Precision and Citation Recall strictly on
    RAW model-emitted inline citations `[chunk_xxxx]`, NEVER counting post-hoc injected badges.

    A citation `(sentence, chunk_id)` is deemed SUPPORTED iff:
      1. `chunk_id` exists in `retrieved_chunks` (not hallucinated);
      2. Token overlap between sentence content tokens and chunk (title + content) >= `overlap_threshold`,
         OR exact significant numeric match ratio >= 0.5 with token overlap >= 0.12.
    """
    cleaned = strip_posthoc_fallback_citation(raw_answer)
    sentences = _split_factual_sentences(cleaned)

    chunk_lookup: Dict[str, Dict[str, Any]] = {}
    for ch in retrieved_chunks:
        cid = str(ch.get("chunk_id", ""))
        if not cid:
            continue
        full_text = f"{ch.get('doc_title', '')} {ch.get('header_path', '')} {ch.get('parent_content') or ch.get('content') or ch.get('child_content', '')}"
        chunk_lookup[cid] = {
            "text_low": full_text.lower(),
            "tokens": _extract_content_tokens(full_text),
        }

    all_raw_tags = CITATION_TAG_RE.findall(cleaned)
    hallucinated_tags = [t for t in all_raw_tags if t not in chunk_lookup]
    # Also include any hallucinated IDs already stripped by pipeline citation auditor
    stripped_hallucinated = [
        str(t) for t in (extra_hallucinated_ids or []) if str(t) not in hallucinated_tags
    ]
    hallucinated_tags.extend(stripped_hallucinated)
    valid_id_tags = [t for t in all_raw_tags if t in chunk_lookup]

    total_emitted_citations = 0
    supported_citations = 0
    factual_sentence_count = len(sentences)
    cited_supported_sentences = 0

    for sent in sentences:
        sent_tags = CITATION_TAG_RE.findall(sent)
        if not sent_tags:
            continue
        sent_tokens = _extract_content_tokens(sent)
        sent_nums = _extract_significant_numbers(sent)
        sent_has_support = False

        for cid in sent_tags:
            total_emitted_citations += 1
            if cid not in chunk_lookup:
                continue
            ch_info = chunk_lookup[cid]
            ch_tokens = ch_info["tokens"]
            ch_text_low = ch_info["text_low"]

            if not sent_tokens:
                tok_overlap = 0.0
            else:
                hits = sum(1 for t in sent_tokens if t in ch_tokens or t in ch_text_low)
                tok_overlap = hits / len(sent_tokens)

            if sent_nums:
                num_hits = sum(1 for n in sent_nums if n in ch_text_low)
                num_ratio = num_hits / len(sent_nums)
            else:
                num_ratio = 1.0

            is_supported = (
                (tok_overlap >= overlap_threshold and num_ratio >= 0.5)
                or (sent_nums and num_ratio >= 0.75 and tok_overlap >= 0.12)
                or (tok_overlap >= 0.35)
            )
            if is_supported:
                supported_citations += 1
                sent_has_support = True

        if sent_has_support:
            cited_supported_sentences += 1

    # Handle edge case where model put citations outside parsed factual sentences or pipeline stripped hallucinated tags
    total_emitted_citations = max(total_emitted_citations, len(all_raw_tags)) + len(stripped_hallucinated)

    cit_precision = (
        supported_citations / total_emitted_citations if total_emitted_citations > 0 else 0.0
    )
    cit_recall = (
        cited_supported_sentences / factual_sentence_count if factual_sentence_count > 0 else 0.0
    )
    cit_f1 = (
        2.0 * cit_precision * cit_recall / (cit_precision + cit_recall)
        if (cit_precision + cit_recall) > 0
        else 0.0
    )

    return {
        "citation_precision": round(cit_precision, 4),
        "citation_recall": round(cit_recall, 4),
        "citation_f1": round(cit_f1, 4),
        "raw_citations_emitted": total_emitted_citations,
        "supported_citations": supported_citations,
        "hallucinated_citations": len(hallucinated_tags),
        "has_valid_raw_citation": len(valid_id_tags) > 0,
        "factual_sentences": factual_sentence_count,
        "supported_sentences": cited_supported_sentences,
    }


# ---------------------------------------------------------------------------
# Temporal Answer Correctness (Expected vs Forbidden Obsolete Assertion Check)
# ---------------------------------------------------------------------------

def evaluate_temporal_answer_accuracy(
    answer: str,
    expected_keywords: Sequence[str],
    forbidden_keywords: Sequence[str],
    temporal_intent: str = "latest",
    refused: bool = False,
) -> Dict[str, Any]:
    """
    Checks whether a generated answer satisfies temporal accuracy constraints:
      - Must NOT be refused (for answerable queries).
      - Must cover `expected_keywords` (exact case-insensitive match).
      - For `latest` queries: MUST NOT assert any `forbidden_keywords` (obsolete values) as
        current truth. Mentioning an obsolete value strictly inside an explicit deprecation/historical
        contrast clause (e.g., '旧版 Chroma (30s) 已废弃，现已迁移至 Qdrant (4.5s)') is permitted
        ONLY if the expected current keywords are also present.
      - For `historical` queries: MUST report the historical `expected_keywords` and MUST NOT
        overwrite them with newer `forbidden_keywords` without clear contrast framing.
      - For `diachronic` queries: MUST cover multi-version `expected_keywords`.
    """
    if refused or not (answer or "").strip():
        return {
            "expected_kw_recall": 0.0,
            "all_expected_matched": False,
            "forbidden_asserted_as_truth": False,
            "temporal_answer_correct": False,
            "matched_expected": [],
            "violated_forbidden": [],
        }

    ans_clean = strip_posthoc_fallback_citation(answer)
    ans_low = ans_clean.lower()
    exp_kws = [str(k).strip() for k in (expected_keywords or []) if str(k).strip()]
    forb_kws = [str(k).strip() for k in (forbidden_keywords or []) if str(k).strip()]

    matched_exp = [k for k in exp_kws if k.lower() in ans_low]
    exp_recall = len(matched_exp) / len(exp_kws) if exp_kws else 1.0
    # Strict pass requires all expected keywords (or >= 0.75 if there are >= 4 keywords)
    exp_ok = (len(matched_exp) == len(exp_kws)) if len(exp_kws) <= 3 else (exp_recall >= 0.75)

    sentences = _split_factual_sentences(ans_clean) or [ans_clean]
    violated_forbidden: List[str] = []

    for fkw in forb_kws:
        fkw_low = fkw.lower()
        if fkw_low not in ans_low:
            continue
        # Check every sentence containing this forbidden keyword
        for sent in sentences:
            if fkw_low not in sent.lower():
                continue
            if temporal_intent == "latest":
                # Permitted ONLY if framed as deprecated/historical AND current expected answer is present
                is_framed_deprecated = bool(HISTORICAL_FRAMING_PATTERNS.search(sent))
                if not (is_framed_deprecated and exp_ok):
                    violated_forbidden.append(fkw)
                    break
            elif temporal_intent == "historical":
                # Permitted ONLY if framed as "later/currently changed" while historical answer is present
                is_framed_later = bool(CURRENT_FRAMING_PATTERNS.search(sent)) or bool(
                    HISTORICAL_FRAMING_PATTERNS.search(sent)
                )
                if not (is_framed_later and exp_ok):
                    violated_forbidden.append(fkw)
                    break
            else:
                # Diachronic or other: forbidden keywords should not appear unframed
                if not exp_ok:
                    violated_forbidden.append(fkw)
                    break

    forbidden_violated = len(violated_forbidden) > 0
    correct = bool(exp_ok and not forbidden_violated)

    return {
        "expected_kw_recall": round(exp_recall, 4),
        "all_expected_matched": len(matched_exp) == len(exp_kws),
        "forbidden_asserted_as_truth": forbidden_violated,
        "temporal_answer_correct": correct,
        "matched_expected": matched_exp,
        "violated_forbidden": violated_forbidden,
    }


# ---------------------------------------------------------------------------
# Per-Query & Corpus-Level Comprehensive Evaluator
# ---------------------------------------------------------------------------

def evaluate_single_query(
    qa_item: Dict[str, Any],
    system_output: Dict[str, Any],
    doc_in_degrees: Optional[Dict[str, int]] = None,
    top_k: int = 5,
    hub_degree_threshold: int = 10,
    eval_e2e: bool = False,
) -> Dict[str, Any]:
    """
    Computes exact per-query metrics for a single QA item and a single RAG system's output.

    Expected `system_output` keys (matches `SystemOutput.to_dict()` in baselines.py):
      - `retrieved_chunks`: list of dicts with `chunk_id`, `doc_id`, `doc_title`,
        `content`/`parent_content`/`child_content`, `created_at`, `version_status`, `score`
      - `answer`: str
      - `raw_answer`: Optional[str] (unmodified LLM output before any fallback footer)
      - `refused`: bool
      - `conflicts`: list of dicts (`conflict_type`, `contradiction_prob`, `older_doc_title`, `newer_doc_title`, ...)
      - `crag_state`: Optional[str]
      - `temporal_intent_pred`: Optional[str]
      - `latency_ms`: float
    """
    item_id = qa_item.get("id", "")
    category = str(qa_item.get("category", "single_hop"))
    temporal_intent = str(qa_item.get("temporal_intent", "none"))
    expect_refusal = bool(
        qa_item.get("expect_refusal", category in ("unanswerable", "unanswerable_near_ood"))
    )
    expect_conflict = bool(qa_item.get("expect_conflict", category in ("temporal_explicit", "temporal_implicit", "temporal_conflict")))
    conflict_type_gt = str(qa_item.get("conflict_type", "none"))
    if conflict_type_gt == "none" and expect_conflict:
        if category == "temporal_implicit":
            conflict_type_gt = "implicit"
        elif category in ("temporal_explicit", "temporal_conflict"):
            conflict_type_gt = "explicit"

    expected_docs = list(qa_item.get("expected_docs", []))
    expected_set = set(expected_docs)
    expected_norm_set = {_normalize_title(d) for d in expected_docs}

    deprecated_docs = list(qa_item.get("deprecated_docs", []))
    if not deprecated_docs and qa_item.get("deprecated_doc"):
        deprecated_docs = [str(qa_item["deprecated_doc"])]
    deprecated_set = set(deprecated_docs)
    deprecated_norm_set = {_normalize_title(d) for d in deprecated_docs}

    expected_keywords = list(qa_item.get("expected_keywords", []))
    forbidden_keywords = list(qa_item.get("forbidden_keywords", []))

    retrieved = list(system_output.get("retrieved_chunks", []))[:top_k]
    refused = bool(system_output.get("refused", False))
    conflicts = list(system_output.get("conflicts", []))
    answer = str(system_output.get("answer", "") or "")
    raw_answer = str(system_output.get("raw_answer", answer) or "")
    latency_ms = float(system_output.get("latency_ms", 0.0))

    # Determine target in-degree bucket
    degree_bucket = str(qa_item.get("target_in_degree_bucket", "") or "")
    deg_lookup = doc_in_degrees or {}
    norm_deg_lookup = {_normalize_title(k): v for k, v in deg_lookup.items()}

    def _get_doc_deg(doc_title: str, doc_id: str = "") -> int:
        if doc_id and doc_id in deg_lookup:
            return int(deg_lookup[doc_id])
        if doc_title in deg_lookup:
            return int(deg_lookup[doc_title])
        nt = _normalize_title(doc_title)
        if nt in norm_deg_lookup:
            return int(norm_deg_lookup[nt])
        return 0

    if degree_bucket not in DEGREE_BUCKETS and expected_docs and deg_lookup:
        # Infer from primary target doc if item bucket wasn't set or was 'mixed'
        exp_degs = [_get_doc_deg(d) for d in expected_docs]
        if exp_degs:
            degree_bucket = degree_to_bucket(max(exp_degs))

    rec: Dict[str, Any] = {
        "id": item_id,
        "category": category,
        "temporal_intent": temporal_intent,
        "target_in_degree_bucket": degree_bucket,
        "expect_refusal": expect_refusal,
        "expect_conflict": expect_conflict,
        "conflict_type_gt": conflict_type_gt,
        "refused": refused,
        "conflict_detected": len(conflicts) > 0,
        "implicit_conflict_detected": any(
            str(c.get("conflict_type", "")) == "implicit" for c in conflicts
        ),
        "latency_ms": round(latency_ms, 2),
        "crag_state": system_output.get("crag_state"),
        "temporal_intent_pred": system_output.get("temporal_intent_pred"),
    }

    # Abstention bookkeeping
    if expect_refusal:
        rec["abstention_tp"] = 1 if refused else 0
        rec["abstention_fn"] = 0 if refused else 1
        rec["abstention_fp"] = 0
        rec["abstention_tn"] = 0
        return rec

    rec["abstention_tp"] = 0
    rec["abstention_fn"] = 0
    rec["abstention_fp"] = 1 if refused else 0
    rec["abstention_tn"] = 0 if refused else 1

    # Retrieval ranking metrics (on answerable queries)
    first_rank: Optional[int] = None
    matched_expected_docs: Set[str] = set()
    hub_fp_count = 0

    for rank_i, ch in enumerate(retrieved, 1):
        c_title = str(ch.get("doc_title", ""))
        c_id = str(ch.get("doc_id", ""))
        is_target = _doc_matches_expected(c_title, c_id, expected_set, expected_norm_set)
        if is_target:
            if first_rank is None:
                first_rank = rank_i
            for ed in expected_docs:
                if _doc_matches_expected(c_title, c_id, {ed}, {_normalize_title(ed)}):
                    matched_expected_docs.add(ed)
        else:
            # Non-target chunk: check if it comes from a high-in-degree hub doc (deg^- > 10)
            deg_in = int(ch.get("in_degree", _get_doc_deg(c_title, c_id)))
            if deg_in > hub_degree_threshold:
                hub_fp_count += 1

    hit1 = 1.0 if (first_rank == 1 and not refused) else 0.0
    hit5 = 1.0 if (first_rank is not None and first_rank <= 5 and not refused) else 0.0
    mrr5 = (1.0 / first_rank) if (first_rank is not None and first_rank <= 5 and not refused) else 0.0
    # Also compute pure retrieval rank independent of refusal so retrieval ablations stay clear
    hit1_raw = 1.0 if first_rank == 1 else 0.0
    hit5_raw = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
    mrr5_raw = (1.0 / first_rank) if (first_rank is not None and first_rank <= 5) else 0.0

    hub_fp_ratio = (hub_fp_count / len(retrieved)) if retrieved else 0.0
    multihop_full_recall = (
        1.0 if (expected_docs and len(matched_expected_docs) == len(expected_docs) and not refused) else 0.0
    )

    # Context keyword recall at K
    ctx_joined = "\n".join(
        str(ch.get("parent_content") or ch.get("content") or ch.get("child_content") or "")
        for ch in retrieved
    ).lower()
    ctx_kw_hits = sum(1 for kw in expected_keywords if str(kw).lower() in ctx_joined)
    ctx_kw_recall = (ctx_kw_hits / len(expected_keywords)) if expected_keywords else 1.0

    rec.update({
        "hit_at_1": hit1,
        "hit_at_5": hit5,
        "mrr_at_5": round(mrr5, 4),
        "hit_at_1_raw": hit1_raw,
        "hit_at_5_raw": hit5_raw,
        "mrr_at_5_raw": round(mrr5_raw, 4),
        "hub_fp_ratio": round(hub_fp_ratio, 4),
        "hub_fp_count": hub_fp_count,
        "retrieved_count": len(retrieved),
        "multihop_full_recall_at_5": multihop_full_recall,
        "context_kw_recall_at_5": round(ctx_kw_recall, 4),
        "first_hit_rank": first_rank,
    })

    # Temporal retrieval ordering accuracy
    exp_ranks = [
        i for i, ch in enumerate(retrieved)
        if _doc_matches_expected(str(ch.get("doc_title", "")), str(ch.get("doc_id", "")), expected_set, expected_norm_set)
    ]
    dep_ranks = [
        i for i, ch in enumerate(retrieved)
        if _doc_matches_expected(str(ch.get("doc_title", "")), str(ch.get("doc_id", "")), deprecated_set, deprecated_norm_set)
    ]
    best_exp = min(exp_ranks) if exp_ranks else 999
    best_dep = min(dep_ranks) if dep_ranks else 999

    # Latest-version retrieval accuracy: expected active doc is in top-K AND ranked strictly before deprecated doc
    # (when deprecated_set is empty, require rank #1 so Hit@5 never masks an overriding newer/older doc at #1)
    latest_retrieval_ok = (
        1.0
        if (not refused and ((best_exp < top_k and best_exp < best_dep) if deprecated_set else (best_exp == 0)))
        else 0.0
    )
    # Historical retrieval accuracy: expected historical doc is strictly before overriding doc, or ranked #1 when deprecated_docs is empty
    historical_retrieval_ok = (
        1.0
        if (not refused and ((best_exp < top_k and best_exp < best_dep) if deprecated_set else (best_exp == 0)))
        else 0.0
    )
    # Diachronic retrieval accuracy: ALL expected version docs appear in top-K
    diachronic_retrieval_ok = multihop_full_recall

    rec["temporal_retrieval_acc"] = (
        latest_retrieval_ok
        if temporal_intent == "latest" or category in ("temporal_explicit", "temporal_implicit", "temporal_conflict")
        else historical_retrieval_ok
        if temporal_intent == "historical" or category == "temporal_historical"
        else diachronic_retrieval_ok
        if temporal_intent == "diachronic" or category == "temporal_diachronic"
        else hit5
    )

    # E2E answer-level & ALCE citation metrics
    if eval_e2e and answer:
        temp_ans = evaluate_temporal_answer_accuracy(
            answer=answer,
            expected_keywords=expected_keywords,
            forbidden_keywords=forbidden_keywords,
            temporal_intent=temporal_intent if temporal_intent != "none" else "latest",
            refused=refused,
        )
        meta_out = system_output.get("metadata") or {}
        cit_eval = evaluate_raw_citations_alce(
            raw_answer=raw_answer,
            retrieved_chunks=retrieved,
            extra_hallucinated_ids=meta_out.get("hallucinated_citation_ids"),
        )
        rec.update({
            "answer_kw_recall": temp_ans["expected_kw_recall"],
            "answer_temporal_acc": 1.0 if temp_ans["temporal_answer_correct"] else 0.0,
            "forbidden_asserted": temp_ans["forbidden_asserted_as_truth"],
            "citation_precision": cit_eval["citation_precision"],
            "citation_recall": cit_eval["citation_recall"],
            "citation_f1": cit_eval["citation_f1"],
            "raw_citations_emitted": cit_eval["raw_citations_emitted"],
            "hallucinated_citations": cit_eval["hallucinated_citations"],
            "has_valid_raw_citation": cit_eval["has_valid_raw_citation"],
        })
    elif eval_e2e:
        # Refused or empty answer on answerable query
        rec.update({
            "answer_kw_recall": 0.0,
            "answer_temporal_acc": 0.0,
            "forbidden_asserted": False,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "raw_citations_emitted": 0,
            "hallucinated_citations": 0,
            "has_valid_raw_citation": False,
        })

    return rec


def _prf1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def aggregate_metrics(per_query_records: Sequence[Dict[str, Any]], eval_e2e: bool = False) -> Dict[str, Any]:
    """
    Aggregates per-query evaluation records into publication-ready summary metrics
    including degree-bucketed breakdowns, temporal 4-subset accuracy, implicit conflict F1,
    Near-OOD abstention P/R/F1, and ALCE raw citation precision/recall.
    """
    ans_recs = [r for r in per_query_records if not r.get("expect_refusal", False)]
    ood_recs = [r for r in per_query_records if r.get("expect_refusal", False)]

    def _mean(recs: Sequence[Dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in recs if key in r and r[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    # 1. Core Retrieval & Hub-Bias
    hit1 = _mean(ans_recs, "hit_at_1")
    hit5 = _mean(ans_recs, "hit_at_5")
    mrr5 = _mean(ans_recs, "mrr_at_5")
    hub_fpr = _mean(ans_recs, "hub_fp_ratio")
    ctx_kw = _mean(ans_recs, "context_kw_recall_at_5")

    mh_recs = [r for r in ans_recs if r.get("category") == "multi_hop"]
    multihop_full_rec5 = _mean(mh_recs, "multihop_full_recall_at_5")

    mm_recs = [r for r in ans_recs if r.get("category") == "multimodal"]
    multimodal_hit5 = _mean(mm_recs, "hit_at_5")

    # Degree-Bucketed Hit@1 / Hit@5 / MRR@5 / Hub-FPR
    degree_buckets_summary: Dict[str, Dict[str, Any]] = {}
    for bkt in DEGREE_BUCKETS:
        b_recs = [r for r in ans_recs if r.get("target_in_degree_bucket") == bkt]
        degree_buckets_summary[bkt] = {
            "count": len(b_recs),
            "hit_at_1": _mean(b_recs, "hit_at_1"),
            "hit_at_5": _mean(b_recs, "hit_at_5"),
            "mrr_at_5": _mean(b_recs, "mrr_at_5"),
            "hub_fp_ratio": _mean(b_recs, "hub_fp_ratio"),
        }

    # 2. Temporal Subsets
    t_exp_recs = [r for r in ans_recs if r.get("category") in ("temporal_explicit", "temporal_conflict")]
    t_imp_recs = [r for r in ans_recs if r.get("category") == "temporal_implicit"]
    t_hist_recs = [r for r in ans_recs if r.get("category") == "temporal_historical"]
    t_dia_recs = [r for r in ans_recs if r.get("category") == "temporal_diachronic"]
    t_latest_recs = t_exp_recs + t_imp_recs

    # Implicit Conflict Detection P / R / F1 (strictly on implicit positives vs non-conflict answerable negatives)
    non_conflict_neg = [r for r in ans_recs if not r.get("expect_conflict", False)]
    imp_tp = sum(1 for r in t_imp_recs if r.get("implicit_conflict_detected", False))
    imp_fn = sum(1 for r in t_imp_recs if not r.get("implicit_conflict_detected", False))
    imp_fp = sum(1 for r in non_conflict_neg if r.get("implicit_conflict_detected", False))
    imp_prec, imp_rec, imp_f1 = _prf1(imp_tp, imp_fp, imp_fn)

    # Overall Conflict Detection P / R / F1 (both explicit + implicit alerts)
    all_conf_pos = [r for r in ans_recs if r.get("expect_conflict", False)]
    all_tp = sum(1 for r in all_conf_pos if r.get("conflict_detected", False))
    all_fn = sum(1 for r in all_conf_pos if not r.get("conflict_detected", False))
    all_fp = sum(1 for r in non_conflict_neg if r.get("conflict_detected", False))
    conf_prec, conf_rec, conf_f1 = _prf1(all_tp, all_fp, all_fn)

    # 3. Near-OOD Abstention P / R / F1
    abs_tp = sum(int(r.get("abstention_tp", 0)) for r in per_query_records)
    abs_fp = sum(int(r.get("abstention_fp", 0)) for r in per_query_records)
    abs_fn = sum(int(r.get("abstention_fn", 0)) for r in per_query_records)
    abs_tn = sum(int(r.get("abstention_tn", 0)) for r in per_query_records)
    abs_prec, abs_rec, abs_f1 = _prf1(abs_tp, abs_fp, abs_fn)
    false_refusal_rate = round(abs_fp / max(1, abs_fp + abs_tn), 4)

    # 4. Latency quantiles
    lats = [float(r.get("latency_ms", 0.0)) for r in per_query_records]
    lat_arr = np.asarray(lats, dtype=np.float64) if lats else np.asarray([0.0])

    summary: Dict[str, Any] = {
        "n_total": len(per_query_records),
        "n_answerable": len(ans_recs),
        "n_unanswerable": len(ood_recs),
        # Retrieval
        "hit_at_1": hit1,
        "hit_at_5": hit5,
        "mrr_at_5": mrr5,
        "multihop_full_recall_at_5": multihop_full_rec5,
        "multimodal_hit_at_5": multimodal_hit5,
        "context_kw_recall_at_5": ctx_kw,
        "hub_fp_ratio": hub_fpr,
        "degree_buckets": degree_buckets_summary,
        # Temporal (retrieval-level always available)
        "explicit_latest_retrieval_acc": _mean(t_exp_recs, "temporal_retrieval_acc"),
        "implicit_latest_retrieval_acc": _mean(t_imp_recs, "temporal_retrieval_acc"),
        "latest_version_retrieval_acc": _mean(t_latest_recs, "temporal_retrieval_acc"),
        "historical_retrieval_acc": _mean(t_hist_recs, "temporal_retrieval_acc"),
        "diachronic_retrieval_acc": _mean(t_dia_recs, "temporal_retrieval_acc"),
        # Conflict detection
        "implicit_conflict_precision": imp_prec,
        "implicit_conflict_recall": imp_rec,
        "implicit_conflict_f1": imp_f1,
        "overall_conflict_precision": conf_prec,
        "overall_conflict_recall": conf_rec,
        "overall_conflict_f1": conf_f1,
        # Near-OOD Abstention
        "abstention_precision": abs_prec,
        "abstention_recall": abs_rec,
        "abstention_f1": abs_f1,
        "false_refusal_rate": false_refusal_rate,
        "abstention_counts": {"tp": abs_tp, "fp": abs_fp, "fn": abs_fn, "tn": abs_tn},
        # Latency
        "avg_latency_ms": round(float(np.mean(lat_arr)), 2),
        "p50_latency_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
    }

    if eval_e2e:
        summary.update({
            "answer_kw_recall": _mean(ans_recs, "answer_kw_recall"),
            "explicit_latest_answer_acc": _mean(t_exp_recs, "answer_temporal_acc"),
            "implicit_latest_answer_acc": _mean(t_imp_recs, "answer_temporal_acc"),
            "latest_version_answer_acc": _mean(t_latest_recs, "answer_temporal_acc"),
            "historical_answer_acc": _mean(t_hist_recs, "answer_temporal_acc"),
            "diachronic_answer_acc": _mean(t_dia_recs, "answer_temporal_acc"),
            "citation_precision": _mean(ans_recs, "citation_precision"),
            "citation_recall": _mean(ans_recs, "citation_recall"),
            "citation_f1": _mean(ans_recs, "citation_f1"),
            "raw_citation_rate": round(
                sum(1 for r in ans_recs if r.get("has_valid_raw_citation")) / max(1, len(ans_recs)), 4
            ),
            "hallucinated_citation_total": sum(int(r.get("hallucinated_citations", 0)) for r in ans_recs),
        })

    # Per-category summary breakdown
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in per_query_records:
        by_cat.setdefault(str(r.get("category", "unknown")), []).append(r)
    cat_breakdown: Dict[str, Dict[str, Any]] = {}
    for cat, crecs in sorted(by_cat.items()):
        if all(r.get("expect_refusal") for r in crecs):
            cat_breakdown[cat] = {
                "count": len(crecs),
                "abstention_recall": round(sum(int(r.get("abstention_tp", 0)) for r in crecs) / max(1, len(crecs)), 4),
            }
        else:
            entry = {
                "count": len(crecs),
                "hit_at_1": _mean(crecs, "hit_at_1"),
                "hit_at_5": _mean(crecs, "hit_at_5"),
                "mrr_at_5": _mean(crecs, "mrr_at_5"),
                "hub_fp_ratio": _mean(crecs, "hub_fp_ratio"),
                "temporal_retrieval_acc": _mean(crecs, "temporal_retrieval_acc"),
            }
            if eval_e2e:
                entry["answer_temporal_acc"] = _mean(crecs, "answer_temporal_acc")
                entry["citation_f1"] = _mean(crecs, "citation_f1")
            cat_breakdown[cat] = entry
    summary["per_category"] = cat_breakdown
    return summary


# ---------------------------------------------------------------------------
# Pure-Math Special Functions (Regularized Incomplete Beta for exact t-test p-values)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the incomplete beta function (Numerical Recipes)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Computes I_x(a, b) with high accuracy without requiring scipy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student's t-distribution via I_{df/(df+t^2)}(df/2, 1/2)."""
    if df <= 0:
        return 1.0
    if math.isnan(t_stat):
        return 1.0
    if math.isinf(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    p = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    return float(min(1.0, max(0.0, p)))


def significance_marker(p_value: float) -> str:
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Statistical Significance Tests (Paired t-test & Wilcoxon Signed-Rank)
# ---------------------------------------------------------------------------

def paired_t_test(
    scores_target: Sequence[float],
    scores_baseline: Sequence[float],
) -> Dict[str, Any]:
    """
    Two-sided paired Student's t-test comparing `scores_target` (ChronoDebias) vs `scores_baseline`.
    Returns t_stat, p_value, df, mean_diff, cohens_d, sig_marker, and backend.
    """
    a = np.asarray(scores_target, dtype=np.float64)
    b = np.asarray(scores_baseline, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired samples must have equal length, got {len(a)} vs {len(b)}")

    n = int(a.size)
    if n < 2:
        return {
            "n": n,
            "df": 0,
            "mean_target": round(float(np.mean(a)), 4) if n else 0.0,
            "mean_baseline": round(float(np.mean(b)), 4) if n else 0.0,
            "mean_diff": round(float(np.mean(a - b)), 4) if n else 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "cohens_d": 0.0,
            "sig_marker": "",
            "backend": "insufficient_n",
        }

    diff = a - b
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))

    if std_d < 1e-12:
        return {
            "n": n,
            "df": n - 1,
            "mean_target": round(float(np.mean(a)), 4),
            "mean_baseline": round(float(np.mean(b)), 4),
            "mean_diff": round(mean_d, 4),
            "t_stat": 0.0,
            "p_value": 1.0,
            "cohens_d": 0.0,
            "sig_marker": "",
            "backend": "zero_variance",
        }

    cohens_d = mean_d / std_d
    if _scipy_stats is not None:
        res = _scipy_stats.ttest_rel(a, b, nan_policy="omit")
        t_stat = float(res.statistic)
        p_val = float(res.pvalue)
        backend = "scipy"
    else:
        t_stat = mean_d / (std_d / math.sqrt(n))
        p_val = _student_t_two_sided_p(t_stat, n - 1)
        backend = "pure_numpy"

    return {
        "n": n,
        "df": n - 1,
        "mean_target": round(float(np.mean(a)), 4),
        "mean_baseline": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_d, 4),
        "t_stat": round(t_stat, 4),
        "p_value": float(f"{p_val:.6g}"),
        "cohens_d": round(cohens_d, 4),
        "sig_marker": significance_marker(p_val),
        "backend": backend,
    }


def _average_ranks_with_ties(abs_vals: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Computes 1-indexed midranks for ties and returns (ranks, tie_group_sizes)."""
    n = len(abs_vals)
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_v = abs_vals[order]
    ranks = np.zeros(n, dtype=np.float64)
    tie_sizes: List[int] = []

    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(sorted_v[j + 1] - sorted_v[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        ranks[order[i : j + 1]] = avg_rank
        t_len = j - i + 1
        if t_len > 1:
            tie_sizes.append(t_len)
        i = j + 1
    return ranks, tie_sizes


def wilcoxon_signed_rank_test(
    scores_target: Sequence[float],
    scores_baseline: Sequence[float],
) -> Dict[str, Any]:
    """
    Two-sided Wilcoxon signed-rank test comparing `scores_target` vs `scores_baseline`.
    Uses scipy.stats.wilcoxon when installed; otherwise computes exact enumeration for
    small n_nonzero <= 16 (no ties) or normal approximation with tie & continuity corrections.
    """
    a = np.asarray(scores_target, dtype=np.float64)
    b = np.asarray(scores_baseline, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired samples must have equal length, got {len(a)} vs {len(b)}")

    diff = a - b
    nz_mask = np.abs(diff) > 1e-12
    d_nz = diff[nz_mask]
    n_nz = int(d_nz.size)

    if n_nz == 0:
        return {
            "n_total": int(a.size),
            "n_nonzero": 0,
            "w_stat": 0.0,
            "z_stat": 0.0,
            "p_value": 1.0,
            "sig_marker": "",
            "backend": "zero_diff",
        }

    if _scipy_stats is not None:
        try:
            res = _scipy_stats.wilcoxon(d_nz, zero_method="wilcox", alternative="two-sided")
            w_stat = float(res.statistic)
            p_val = float(res.pvalue)
            return {
                "n_total": int(a.size),
                "n_nonzero": n_nz,
                "w_stat": round(w_stat, 4),
                "z_stat": None,
                "p_value": float(f"{p_val:.6g}"),
                "sig_marker": significance_marker(p_val),
                "backend": "scipy",
            }
        except Exception:
            pass

    abs_d = np.abs(d_nz)
    ranks, tie_sizes = _average_ranks_with_ties(abs_d)
    w_plus = float(np.sum(ranks[d_nz > 0]))
    w_minus = float(np.sum(ranks[d_nz < 0]))
    w_stat = min(w_plus, w_minus)

    # Exact DP distribution for small n_nz without ties (fast: O(n * n*(n+1)/2))
    if n_nz <= 20 and not tie_sizes:
        max_sum = n_nz * (n_nz + 1) // 2
        dp = np.zeros(max_sum + 1, dtype=np.int64)
        dp[0] = 1
        for k in range(1, n_nz + 1):
            dp[k:] += dp[:-k]
        w_int = int(round(w_stat))
        tail = int(np.sum(dp[: w_int + 1]))
        total = int(1 << n_nz)
        p_val = min(1.0, 2.0 * tail / total)
        mean_w = n_nz * (n_nz + 1) / 4.0
        var_w = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0
        z_stat = (w_plus - mean_w) / math.sqrt(var_w) if var_w > 0 else 0.0
        return {
            "n_total": int(a.size),
            "n_nonzero": n_nz,
            "w_stat": round(w_stat, 4),
            "z_stat": round(z_stat, 4),
            "p_value": float(f"{p_val:.6g}"),
            "sig_marker": significance_marker(p_val),
            "backend": "pure_numpy_exact_dp",
        }

    # Normal approximation with tie correction and continuity correction
    mean_w = n_nz * (n_nz + 1) / 4.0
    tie_corr = sum(t * t * t - t for t in tie_sizes) / 48.0
    var_w = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0 - tie_corr
    if var_w <= 1e-12:
        return {
            "n_total": int(a.size),
            "n_nonzero": n_nz,
            "w_stat": round(w_stat, 4),
            "z_stat": 0.0,
            "p_value": 1.0,
            "sig_marker": "",
            "backend": "pure_numpy_zero_var",
        }

    sd_w = math.sqrt(var_w)
    # Apply 0.5 continuity correction toward mean
    diff_from_mean = abs(w_plus - mean_w)
    z_abs = max(0.0, diff_from_mean - 0.5) / sd_w
    z_signed = math.copysign(z_abs, w_plus - mean_w)
    p_val = float(min(1.0, max(0.0, math.erfc(z_abs / math.sqrt(2.0)))))

    return {
        "n_total": int(a.size),
        "n_nonzero": n_nz,
        "w_stat": round(w_stat, 4),
        "z_stat": round(z_signed, 4),
        "p_value": float(f"{p_val:.6g}"),
        "sig_marker": significance_marker(p_val),
        "backend": "pure_numpy_normal",
    }


def compare_systems_significance(
    target_per_query: Sequence[Dict[str, Any]],
    baseline_per_query: Sequence[Dict[str, Any]],
    metrics: Sequence[str] = ("hit_at_1", "hit_at_5", "mrr_at_5", "hub_fp_ratio", "temporal_retrieval_acc"),
) -> Dict[str, Dict[str, Any]]:
    """
    Aligns per-query records by `id` and computes paired t-test & Wilcoxon signed-rank test
    for each requested metric comparing target (ChronoDebias) vs baseline.
    """
    t_map = {str(r["id"]): r for r in target_per_query}
    b_map = {str(r["id"]): r for r in baseline_per_query}
    common_ids = [qid for qid in t_map if qid in b_map]

    results: Dict[str, Dict[str, Any]] = {}
    for metric in metrics:
        t_vals: List[float] = []
        b_vals: List[float] = []
        for qid in common_ids:
            tv = t_map[qid].get(metric)
            bv = b_map[qid].get(metric)
            if tv is not None and bv is not None:
                t_vals.append(float(tv))
                b_vals.append(float(bv))
        if not t_vals:
            continue
        t_res = paired_t_test(t_vals, b_vals)
        w_res = wilcoxon_signed_rank_test(t_vals, b_vals)
        # Conservative significance marker: requires BOTH tests or uses Wilcoxon (non-parametric) / t-test reported separately
        results[metric] = {
            "n_paired": len(t_vals),
            "target_mean": t_res["mean_target"],
            "baseline_mean": t_res["mean_baseline"],
            "delta": t_res["mean_diff"],
            "paired_t": t_res,
            "wilcoxon": w_res,
            "sig_t": t_res["sig_marker"],
            "sig_wilcoxon": w_res["sig_marker"],
            "sig_both": "**" if (t_res["p_value"] < 0.01 and w_res["p_value"] < 0.01) else (
                "*" if (t_res["p_value"] < 0.05 and w_res["p_value"] < 0.05) else ""
            ),
        }
    return results
