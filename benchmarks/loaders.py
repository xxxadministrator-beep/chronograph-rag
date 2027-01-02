from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import yaml

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:
    import fitz  # type: ignore

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
YEAR_RE = re.compile(r"\b(19[0-9]{2}|20[0-2][0-9])\b")
ISO_DATE_RE = re.compile(r"\b(19[0-9]{2}|20[0-2][0-9])-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])\b")
CAPITALIZED_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9&\-]{2,}(?:\s+[A-Z][a-zA-Z0-9&\-]{2,}){0,3})\b"
)

_ENTITY_STOPWORDS: Set[str] = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "What", "Which", "While", "After", "Before", "During", "Since", "Until",
    "However", "Although", "Because", "Therefore", "Moreover", "Furthermore",
    "Meanwhile", "According", "January", "February", "March", "April", "May",
    "June", "July", "August", "September", "October", "November", "December",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "New", "Also", "First", "Second", "Third", "Last", "Next", "Many", "Most",
    "Some", "Other", "More", "Such", "Only", "Both", "Each", "Even", "Just",
    "Still", "Well", "Back", "Over", "Under", "Into", "From", "With", "About",
    "After", "Image", "Photo", "Source", "Read", "Click", "Share", "Follow",
    "Updated", "Published", "Reported", "Saying", "Told", "Said", "Year", "Years",
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_doc_key(name: str) -> str:
    clean = Path(name).stem.strip().lower()
    clean = re.sub(r"[\s_\-]+", "", clean)
    return clean


def assign_degree_bucket(in_degree: int, clamp_zero: bool = False) -> str:
    """
    Maps a document's incoming graph degree deg^-(v) to standard RQ3 evaluation buckets:
      - ">10": Hub / Index / MOC notes (in-degree >= 11)
      - "6-10": Medium-high degree pillar notes
      - "3-5": Medium-low degree component notes
      - "1-2": Low-degree / leaf notes
      - "0": Isolated notes (or "1-2" when clamp_zero=True)
    """
    if in_degree > 10:
        return ">10"
    if in_degree >= 6:
        return "6-10"
    if in_degree >= 3:
        return "3-5"
    if in_degree >= 1:
        return "1-2"
    return "1-2" if clamp_zero else "0"


@dataclass
class BenchmarkDocument:
    """Unified document representation across PKM-EvoBench, MultiHop-RAG, and TimeQA."""
    doc_id: str
    title: str
    content: str
    source_path: str = ""
    doc_type: str = "markdown"          # markdown | pdf | news | wiki | text
    created_at: str = "2026-01-01"      # ISO YYYY-MM-DD
    topic_key: str = ""                 # Empty "" for zero-metadata implicit-conflict docs
    version_status: str = "active"      # active | deprecated
    superseded_by: str = ""
    domain: str = ""
    tags: List[str] = field(default_factory=list)
    wikilinks: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkEdge:
    """Directed graph edge between two documents (src -> dst)."""
    source_doc_id: str
    target_doc_id: str
    source_title: str
    target_title: str
    edge_type: str = "wikilink"         # wikilink | superseded_by | citation | entity_overlap | wiki_link | temporal_next
    weight: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkQAItem:
    """Unified QA evaluation item supporting retrieval, multi-hop, multimodal, temporal, and abstention metrics."""
    id: str
    category: str
    sub_category: str
    query: str
    temporal_intent: str                # "latest" | "historical" | "diachronic" | "none"
    expected_docs: List[str]
    deprecated_docs: List[str]
    target_in_degree_bucket: str        # "1-2" | "3-5" | "6-10" | ">10" | "mixed" | "none"
    expected_keywords: List[str]
    forbidden_keywords: List[str]
    expect_conflict: bool = False
    conflict_type: str = "none"         # "none" | "explicit" | "implicit"
    expect_refusal: bool = False
    reference_answer: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BenchmarkQAItem":
        return cls(
            id=str(raw["id"]),
            category=str(raw.get("category", "single_hop")),
            sub_category=str(raw.get("sub_category", "")),
            query=str(raw["query"]),
            temporal_intent=str(raw.get("temporal_intent", "none")),
            expected_docs=[str(x) for x in raw.get("expected_docs", [])],
            deprecated_docs=[str(x) for x in raw.get("deprecated_docs", [])],
            target_in_degree_bucket=str(raw.get("target_in_degree_bucket", "none")),
            expected_keywords=[str(x) for x in raw.get("expected_keywords", [])],
            forbidden_keywords=[str(x) for x in raw.get("forbidden_keywords", [])],
            expect_conflict=bool(raw.get("expect_conflict", False)),
            conflict_type=str(raw.get("conflict_type", "none")),
            expect_refusal=bool(raw.get("expect_refusal", False)),
            reference_answer=str(raw.get("reference_answer", "")),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass
class BenchmarkBundle:
    """Standard container returned by all dataset loaders."""
    name: str
    documents: List[BenchmarkDocument]
    graph_edges: List[BenchmarkEdge]
    qa_items: List[BenchmarkQAItem]
    corpus_dir: Optional[Path] = None
    stats: Dict[str, Any] = field(default_factory=dict)

    def in_degree_by_doc_id(self) -> Dict[str, int]:
        """Counts distinct source documents linking to each target document (matching MetadataAndGraphStore.get_doc_in_degrees)."""
        deg: Dict[str, int] = {d.doc_id: 0 for d in self.documents}
        seen_pairs: Set[Tuple[str, str]] = set()
        for e in self.graph_edges:
            if e.source_doc_id == e.target_doc_id:
                continue
            key = (e.source_doc_id, e.target_doc_id)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            if e.target_doc_id in deg:
                deg[e.target_doc_id] += 1
        return deg

    def in_degree_by_title(self) -> Dict[str, int]:
        by_id = self.in_degree_by_doc_id()
        return {d.title: by_id.get(d.doc_id, 0) for d in self.documents}

    def hub_doc_titles(self, threshold: int = 10) -> Set[str]:
        by_title = self.in_degree_by_title()
        return {title for title, deg in by_title.items() if deg > threshold}

    def degree_bucket_of(self, title_or_id: str, clamp_zero: bool = False) -> str:
        by_id = self.in_degree_by_doc_id()
        if title_or_id in by_id:
            return assign_degree_bucket(by_id[title_or_id], clamp_zero=clamp_zero)
        by_title = self.in_degree_by_title()
        return assign_degree_bucket(by_title.get(title_or_id, 0), clamp_zero=clamp_zero)

    def summary(self) -> Dict[str, Any]:
        in_deg = self.in_degree_by_doc_id()
        bucket_counts = Counter(assign_degree_bucket(v) for v in in_deg.values())
        cat_counts = Counter(q.category for q in self.qa_items)
        intent_counts = Counter(q.temporal_intent for q in self.qa_items)
        return {
            "name": self.name,
            "num_documents": len(self.documents),
            "num_edges": len(self.graph_edges),
            "num_qa_items": len(self.qa_items),
            "max_in_degree": max(in_deg.values(), default=0),
            "mean_in_degree": round(sum(in_deg.values()) / max(1, len(in_deg)), 3),
            "doc_degree_buckets": dict(bucket_counts),
            "qa_categories": dict(cat_counts),
            "qa_temporal_intents": dict(intent_counts),
        }


# ==============================================================================
# 1. PKM-EvoBench Loader
# ==============================================================================

def _parse_yaml_frontmatter(raw_md: str) -> Tuple[Dict[str, Any], str]:
    if raw_md.startswith("---\n") or raw_md.startswith("---\r\n"):
        parts = re.split(r"^---\s*$", raw_md, maxsplit=2, flags=re.MULTILINE)
        if len(parts) >= 3:
            try:
                meta = yaml.safe_load(parts[1]) or {}
                return meta, parts[2].strip()
            except Exception:
                pass
    return {}, raw_md.strip()


def _extract_pdf_text_and_meta(pdf_path: Path, corpus_root: Path) -> BenchmarkDocument:
    rel_posix = pdf_path.relative_to(corpus_root).as_posix()
    doc_id = f"doc_{_sha256_text(rel_posix)[:10]}"
    pdf = fitz.open(str(pdf_path))
    pdf_meta = pdf.metadata or {}
    title = (pdf_meta.get("title") or pdf_path.stem).strip()
    subject_meta = (pdf_meta.get("subject") or "").strip()
    keywords_meta = (pdf_meta.get("keywords") or "").strip()

    kv_meta: Dict[str, str] = {}
    for part in re.split(r"[;,]", f"{subject_meta};{keywords_meta}"):
        if "=" in part:
            k, v = part.split("=", 1)
            kv_meta[k.strip().lower()] = v.strip()

    created_at = kv_meta.get("date", "2026-03-01")
    topic_key = kv_meta.get("topic", "")
    version_status = kv_meta.get("status", "active")
    domain = kv_meta.get("domain", "")
    tags = [t.strip() for t in kv_meta.get("tags", "PDF报告").split("|") if t.strip()]

    pages_text: List[str] = []
    all_links: List[str] = []
    for page_idx in range(len(pdf)):
        page = pdf[page_idx]
        txt = page.get_text("text") or ""
        for lk in WIKILINK_RE.findall(txt):
            clean_lk = lk.strip()
            if clean_lk and clean_lk not in all_links:
                all_links.append(clean_lk)
        tables_md: List[str] = []
        try:
            tabs = page.find_tables()
            for t in tabs.tables:
                rows = t.extract()
                clean_rows = [
                    [re.sub(r"\s+", " ", (c or "").strip()) for c in r]
                    for r in rows
                    if r and any((c or "").strip() for c in r)
                ]
                if len(clean_rows) >= 2:
                    ncols = max(len(r) for r in clean_rows)
                    padded = [r + [""] * (ncols - len(r)) for r in clean_rows]
                    header = "| " + " | ".join(padded[0]) + " |"
                    sep = "| " + " | ".join(["---"] * ncols) + " |"
                    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
                    tables_md.append("\n".join([header, sep] + body))
        except Exception:
            pass
        block = txt.strip()
        if tables_md:
            block += "\n\n" + "\n\n".join(tables_md)
        pages_text.append(block)
    pdf.close()

    return BenchmarkDocument(
        doc_id=doc_id,
        title=title,
        content="\n\n".join(pages_text),
        source_path=rel_posix,
        doc_type="pdf",
        created_at=created_at,
        topic_key=topic_key,
        version_status=version_status,
        superseded_by="",
        domain=domain,
        tags=tags,
        wikilinks=all_links,
        metadata={"num_pages": len(pages_text)},
    )


def load_pkm_evobench(
    root_dir: str | Path = "data/pkm_evobench",
    qa_path: Optional[str | Path] = None,
) -> BenchmarkBundle:
    """
    Loads the PKM-EvoBench corpus (Markdown notes + Multi-Column PDFs + WikiLink Graph)
    and its 480-item stratified QA evaluation set into a unified BenchmarkBundle.
    """
    corpus_root = Path(root_dir).resolve()
    if not corpus_root.exists():
        raise FileNotFoundError(
            f"PKM-EvoBench corpus directory not found at '{corpus_root}'. "
            "Generate it first with: python scripts/build_pkm_evobench.py"
        )

    if qa_path is not None:
        resolved_qa = Path(qa_path).resolve()
    else:
        cand1 = corpus_root.parent / "eval" / "pkm_evobench.json"
        cand2 = corpus_root / "pkm_evobench.json"
        resolved_qa = cand1 if cand1.exists() else cand2

    if not resolved_qa.exists():
        raise FileNotFoundError(
            f"PKM-EvoBench QA file not found at '{resolved_qa}'. "
            "Generate it first with: python scripts/build_pkm_evobench.py"
        )

    documents: List[BenchmarkDocument] = []

    # 1. Markdown notes
    for md_path in sorted(corpus_root.rglob("*.md")):
        rel_posix = md_path.relative_to(corpus_root).as_posix()
        raw = md_path.read_text(encoding="utf-8")
        meta, body = _parse_yaml_frontmatter(raw)
        doc_id = f"doc_{_sha256_text(rel_posix)[:10]}"
        title = str(meta.get("title") or md_path.stem)
        created_at = str(meta.get("date") or "2026-01-15")
        topic_key = str(meta.get("topic") or "")
        version_status = str(meta.get("status") or "active")
        superseded_by = str(meta.get("superseded_by") or "")
        domain = str(meta.get("domain") or "")
        tags = [str(t) for t in (meta.get("tags") or [])]
        wikilinks = list(dict.fromkeys(m.strip() for m in WIKILINK_RE.findall(body)))

        documents.append(
            BenchmarkDocument(
                doc_id=doc_id,
                title=title,
                content=body,
                source_path=rel_posix,
                doc_type="markdown",
                created_at=created_at,
                topic_key=topic_key,
                version_status=version_status,
                superseded_by=superseded_by,
                domain=domain,
                tags=tags,
                wikilinks=wikilinks,
                metadata={
                    k: v for k, v in meta.items()
                    if k not in {"title", "date", "topic", "status", "superseded_by", "domain", "tags"}
                },
            )
        )

    # 2. PDF reports
    for pdf_path in sorted(corpus_root.rglob("*.pdf")):
        documents.append(_extract_pdf_text_and_meta(pdf_path, corpus_root))

    # 3. Resolve directed graph edges matching MetadataAndGraphStore rules
    norm_to_doc: Dict[str, BenchmarkDocument] = {}
    for d in documents:
        norm_to_doc[_normalize_doc_key(d.title)] = d
        if d.source_path:
            norm_to_doc[_normalize_doc_key(Path(d.source_path).stem)] = d

    edges: List[BenchmarkEdge] = []
    seen_edges: Set[Tuple[str, str, str]] = set()
    for d in documents:
        src_norms = {
            _normalize_doc_key(d.title),
            _normalize_doc_key(Path(d.source_path).stem) if d.source_path else "",
        }
        for wl in d.wikilinks:
            t_norm = _normalize_doc_key(wl)
            if t_norm and t_norm not in src_norms and t_norm in norm_to_doc:
                target = norm_to_doc[t_norm]
                key = (d.doc_id, target.doc_id, "wikilink")
                if key not in seen_edges:
                    seen_edges.add(key)
                    edges.append(
                        BenchmarkEdge(
                            source_doc_id=d.doc_id,
                            target_doc_id=target.doc_id,
                            source_title=d.title,
                            target_title=target.title,
                            edge_type="wikilink",
                            weight=1.0,
                        )
                    )
        if d.superseded_by:
            s_norm = _normalize_doc_key(d.superseded_by)
            if s_norm and s_norm not in src_norms and s_norm in norm_to_doc:
                target = norm_to_doc[s_norm]
                key = (d.doc_id, target.doc_id, "superseded_by")
                if key not in seen_edges:
                    seen_edges.add(key)
                    edges.append(
                        BenchmarkEdge(
                            source_doc_id=d.doc_id,
                            target_doc_id=target.doc_id,
                            source_title=d.title,
                            target_title=target.title,
                            edge_type="superseded_by",
                            weight=1.15,
                        )
                    )

    # 4. Load QA items
    raw_qa = json.loads(resolved_qa.read_text(encoding="utf-8"))
    if isinstance(raw_qa, dict) and "items" in raw_qa:
        raw_qa = raw_qa["items"]
    qa_items = [BenchmarkQAItem.from_dict(item) for item in raw_qa]

    # Load precomputed stats if available
    stats: Dict[str, Any] = {}
    stats_path = resolved_qa.parent / "pkm_evobench_stats.json"
    if stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            stats = {}

    bundle = BenchmarkBundle(
        name="pkm_evobench",
        documents=documents,
        graph_edges=edges,
        qa_items=qa_items,
        corpus_dir=corpus_root,
        stats=stats,
    )
    if not bundle.stats:
        bundle.stats = bundle.summary()
    return bundle


# ==============================================================================
# 2. MultiHop-RAG Public Benchmark Loader
# ==============================================================================

def _parse_iso_date_fuzzy(raw: str, default: str = "2023-10-01") -> str:
    if not raw:
        return default
    m = ISO_DATE_RE.search(str(raw))
    if m:
        return m.group(0)
    ym = YEAR_RE.search(str(raw))
    if ym:
        return f"{ym.group(1)}-06-15"
    return default


def _extract_salient_entities(text: str, max_entities: int = 30) -> Set[str]:
    """Deterministic lightweight NER-like extractor for English news/wiki cross-doc graph construction."""
    counts: Counter[str] = Counter()
    for match in CAPITALIZED_ENTITY_RE.findall(text[:4000]):
        phrase = match.strip()
        if len(phrase) < 3 or phrase in _ENTITY_STOPWORDS:
            continue
        words = phrase.split()
        if len(words) == 1 and words[0] in _ENTITY_STOPWORDS:
            continue
        counts[phrase] += 1
    return {ent for ent, _ in counts.most_common(max_entities)}


def _build_entity_and_citation_graph(
    documents: List[BenchmarkDocument],
    min_shared_entities: int = 2,
    max_entity_df_ratio: float = 0.25,
    max_out_edges_per_doc: int = 12,
) -> List[BenchmarkEdge]:
    """
    Constructs a label-leakage-free cross-document graph from article text alone:
      1. Explicit title/URL citation links (weight=1.0).
      2. IDF-weighted salient entity-overlap links (weight in [0.55, 0.95]), naturally forming
         power-law hub articles around frequently co-referenced organizations/events so degree-debiasing
         can be evaluated directly on MultiHop-RAG without touching ground-truth evidence_list!
    """
    n_docs = len(documents)
    if n_docs < 2:
        return []

    doc_entities: Dict[str, Set[str]] = {}
    ent_to_docs: Dict[str, List[str]] = defaultdict(list)
    id_to_doc: Dict[str, BenchmarkDocument] = {d.doc_id: d for d in documents}
    url_to_doc: Dict[str, BenchmarkDocument] = {}
    title_norm_to_doc: Dict[str, BenchmarkDocument] = {}

    for d in documents:
        ents = _extract_salient_entities(f"{d.title}\n{d.content}")
        doc_entities[d.doc_id] = ents
        for ent in ents:
            ent_to_docs[ent].append(d.doc_id)
        url = str(d.metadata.get("url") or "").strip()
        if url and len(url) > 12:
            url_to_doc[url] = d
        if len(d.title) >= 18:
            title_norm_to_doc[d.title.lower()] = d

    max_df = max(3, int(n_docs * max_entity_df_ratio))
    idf: Dict[str, float] = {}
    for ent, dlist in ent_to_docs.items():
        df = len(dlist)
        if 2 <= df <= max_df:
            idf[ent] = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0

    edges: List[BenchmarkEdge] = []
    seen: Set[Tuple[str, str, str]] = set()

    # 1. Explicit URL / exact title citations
    for d in documents:
        body_low = d.content.lower()
        for url, target in url_to_doc.items():
            if target.doc_id != d.doc_id and url in d.content:
                key = (d.doc_id, target.doc_id, "citation")
                if key not in seen:
                    seen.add(key)
                    edges.append(
                        BenchmarkEdge(
                            source_doc_id=d.doc_id,
                            target_doc_id=target.doc_id,
                            source_title=d.title,
                            target_title=target.title,
                            edge_type="citation",
                            weight=1.0,
                        )
                    )
        for t_low, target in title_norm_to_doc.items():
            if target.doc_id != d.doc_id and t_low in body_low:
                key = (d.doc_id, target.doc_id, "citation")
                if key not in seen:
                    seen.add(key)
                    edges.append(
                        BenchmarkEdge(
                            source_doc_id=d.doc_id,
                            target_doc_id=target.doc_id,
                            source_title=d.title,
                            target_title=target.title,
                            edge_type="citation",
                            weight=1.0,
                        )
                    )

    # 2. Salient entity-overlap links (directed from newer/longer doc -> referenced peer;
    #    high-entity overview articles accumulate high in-degree naturally)
    for d in documents:
        overlap_score: Dict[str, float] = defaultdict(float)
        shared_cnt: Dict[str, int] = defaultdict(int)
        for ent in doc_entities[d.doc_id]:
            w = idf.get(ent)
            if w is None:
                continue
            for peer_id in ent_to_docs[ent]:
                if peer_id == d.doc_id:
                    continue
                overlap_score[peer_id] += w
                shared_cnt[peer_id] += 1

        candidates = [
            (pid, score)
            for pid, score in overlap_score.items()
            if shared_cnt[pid] >= min_shared_entities
        ]
        candidates.sort(key=lambda x: (-x[1], x[0]))
        for pid, raw_score in candidates[:max_out_edges_per_doc]:
            target = id_to_doc[pid]
            norm_w = round(min(0.95, 0.55 + 0.08 * math.log1p(raw_score)), 4)
            key = (d.doc_id, target.doc_id, "entity_overlap")
            if key not in seen:
                seen.add(key)
                edges.append(
                    BenchmarkEdge(
                        source_doc_id=d.doc_id,
                        target_doc_id=target.doc_id,
                        source_title=d.title,
                        target_title=target.title,
                        edge_type="entity_overlap",
                        weight=norm_w,
                    )
                )

    return edges


def _load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if raw_text[0] == "[":
        return json.loads(raw_text)
    if raw_text[0] == "{":
        # Could be JSONL or wrapped dict
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if len(lines) > 1:
            return [json.loads(ln) for ln in lines]
        obj = json.loads(raw_text)
        for key in ("data", "items", "corpus", "queries", "records"):
            if isinstance(obj.get(key), list):
                return obj[key]
        return [obj]
    return []


def _infer_multihop_temporal_intent(query: str, q_type: str) -> str:
    q_low = query.lower()
    if q_type == "null_query":
        return "none"
    if q_type == "temporal_query" or any(
        kw in q_low for kw in ("before", "after", "earlier", "later", "first", "between", "timeline", "chronolog")
    ):
        if any(kw in q_low for kw in ("latest", "most recent", "currently", "now")):
            return "latest"
        if any(kw in q_low for kw in ("compare", "between", "changed", "evolved", "before and after", "difference")):
            return "diachronic"
        return "historical"
    return "none"


def load_multihop_rag(
    cache_dir: str | Path = "data/public_benchmarks/multihop_rag",
    max_docs: Optional[int] = None,
    max_queries: Optional[int] = None,
    allow_download: bool = True,
) -> BenchmarkBundle:
    """
    Loads the MultiHop-RAG public benchmark (`yixuantt/MultiHop-RAG`) from local JSON cache
    or HuggingFace Hub, building cross-document citation & entity-overlap edges for degree-debiasing.

    Expected local cache files in `cache_dir`:
      - `corpus.json` (or `documents.json`)
      - `MultiHopRAG.json` (or `queries.json`)
    """
    cdir = Path(cache_dir).resolve()
    cdir.mkdir(parents=True, exist_ok=True)

    corpus_candidates = [cdir / "corpus.json", cdir / "documents.json", cdir / "corpus.jsonl"]
    query_candidates = [cdir / "MultiHopRAG.json", cdir / "queries.json", cdir / "MultiHopRAG.jsonl"]

    corpus_file = next((p for p in corpus_candidates if p.exists()), None)
    query_file = next((p for p in query_candidates if p.exists()), None)

    raw_docs: Optional[List[Dict[str, Any]]] = None
    raw_queries: Optional[List[Dict[str, Any]]] = None

    if corpus_file and query_file:
        raw_docs = _load_json_or_jsonl(corpus_file)
        raw_queries = _load_json_or_jsonl(query_file)
    elif allow_download:
        # Attempt 1: huggingface_hub direct download (try official yixuantt/MultiHopRAG + mirror fallback)
        dl_errors: List[str] = []
        try:
            from huggingface_hub import hf_hub_download

            for repo_id in ("yixuantt/MultiHopRAG", "yixuantt/MultiHop-RAG"):
                for ep in (None, "https://hf-mirror.com"):
                    try:
                        dl_kw: Dict[str, Any] = {"repo_id": repo_id, "repo_type": "dataset", "local_dir": str(cdir)}
                        if ep:
                            dl_kw["endpoint"] = ep
                        c_path = hf_hub_download(filename="corpus.json", **dl_kw)
                        q_path = hf_hub_download(filename="MultiHopRAG.json", **dl_kw)
                        raw_docs = _load_json_or_jsonl(Path(c_path))
                        raw_queries = _load_json_or_jsonl(Path(q_path))
                        break
                    except Exception as inner_exc:
                        dl_errors.append(f"hf_hub({repo_id}@{ep or 'default'}): {inner_exc}")
                if raw_docs is not None and raw_queries is not None:
                    break
        except Exception as exc:
            dl_errors.append(f"huggingface_hub: {exc}")

        # Attempt 2: HuggingFace `datasets` library if installed
        if raw_docs is None or raw_queries is None:
            try:
                from datasets import load_dataset  # type: ignore

                ds_corpus = load_dataset("yixuantt/MultiHop-RAG", "corpus", split="train", cache_dir=str(cdir))
                ds_queries = load_dataset("yixuantt/MultiHop-RAG", "MultiHop-RAG", split="train", cache_dir=str(cdir))
                raw_docs = [dict(row) for row in ds_corpus]
                raw_queries = [dict(row) for row in ds_queries]
            except Exception as exc:
                dl_errors.append(f"datasets: {exc}")

        if raw_docs is None or raw_queries is None:
            raise FileNotFoundError(
                "Could not load MultiHop-RAG from local cache or HuggingFace (`yixuantt/MultiHop-RAG`).\n"
                f"Checked cache_dir: {cdir}\n"
                f"Download errors: {'; '.join(dl_errors)}\n"
                "To load offline, download `corpus.json` and `MultiHopRAG.json` from "
                "https://huggingface.co/datasets/yixuantt/MultiHop-RAG into:\n"
                f"  {cdir / 'corpus.json'}\n"
                f"  {cdir / 'MultiHopRAG.json'}"
            )
    else:
        raise FileNotFoundError(
            f"MultiHop-RAG local files not found in '{cdir}' (allow_download=False).\n"
            "Place `corpus.json` and `MultiHopRAG.json` from `yixuantt/MultiHop-RAG` in this folder."
        )

    # Convert documents
    documents: List[BenchmarkDocument] = []
    title_to_doc: Dict[str, BenchmarkDocument] = {}
    for idx, rec in enumerate(raw_docs):
        title = str(rec.get("title") or f"MultiHopRAG_Doc_{idx:04d}").strip()
        body = str(rec.get("body") or rec.get("text") or rec.get("content") or "").strip()
        if not body:
            continue
        url = str(rec.get("url") or "")
        doc_id = f"mhr_{_sha256_text(f'{title}|{url}|{idx}')[:10]}"
        pub_date = _parse_iso_date_fuzzy(str(rec.get("published_at") or ""), default="2023-10-01")
        category = str(rec.get("category") or "news")
        source = str(rec.get("source") or "")
        doc = BenchmarkDocument(
            doc_id=doc_id,
            title=title,
            content=body,
            source_path=f"multihop_rag/{doc_id}.txt",
            doc_type="news",
            created_at=pub_date,
            topic_key="",
            version_status="active",
            domain=category,
            tags=[t for t in [category, source] if t],
            metadata={
                "author": str(rec.get("author") or ""),
                "source": source,
                "url": url,
                "published_at_raw": str(rec.get("published_at") or ""),
            },
        )
        documents.append(doc)
        title_to_doc[title] = doc
        title_to_doc[_normalize_doc_key(title)] = doc

    # Select queries (stratified by question_type if max_queries is set)
    selected_raw_q = raw_queries
    if max_queries is not None and max_queries < len(raw_queries):
        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for q in raw_queries:
            by_type[str(q.get("question_type", "inference_query"))].append(q)
        selected_raw_q = []
        types = sorted(by_type.keys())
        per_type = max(1, max_queries // max(1, len(types)))
        leftover: List[Dict[str, Any]] = []
        for t in types:
            selected_raw_q.extend(by_type[t][:per_type])
            leftover.extend(by_type[t][per_type:])
        if len(selected_raw_q) < max_queries:
            selected_raw_q.extend(leftover[: max_queries - len(selected_raw_q)])
        selected_raw_q = selected_raw_q[:max_queries]

    # Optionally trim docs while retaining all gold evidence docs for selected queries
    if max_docs is not None and max_docs < len(documents):
        required_ids: Set[str] = set()
        for q in selected_raw_q:
            for ev in q.get("evidence_list", []):
                ev_title = ev.get("title", "") if isinstance(ev, dict) else str(ev)
                matched = title_to_doc.get(ev_title) or title_to_doc.get(_normalize_doc_key(ev_title))
                if matched:
                    required_ids.add(matched.doc_id)
        kept = [d for d in documents if d.doc_id in required_ids]
        for d in documents:
            if len(kept) >= max_docs:
                break
            if d.doc_id not in required_ids:
                kept.append(d)
        documents = kept

    # Construct leakage-free graph edges (power-law calibrated: ~10-20% hub articles >10)
    edges = _build_entity_and_citation_graph(
        documents,
        min_shared_entities=3,
        max_entity_df_ratio=0.18,
        max_out_edges_per_doc=7,
    )

    # Precompute in-degree per doc title for bucket annotation
    temp_bundle = BenchmarkBundle(name="multihop_rag", documents=documents, graph_edges=edges, qa_items=[])
    in_deg_by_title = temp_bundle.in_degree_by_title()

    qa_items: List[BenchmarkQAItem] = []
    for idx, q in enumerate(selected_raw_q, 1):
        q_text = str(q.get("query") or q.get("question") or "").strip()
        ans = str(q.get("answer") or "").strip()
        q_type = str(q.get("question_type") or "inference_query").strip()
        ev_list = q.get("evidence_list") or []

        expected_docs: List[str] = []
        ev_facts: List[str] = []
        for ev in ev_list:
            if isinstance(ev, dict):
                ev_title = str(ev.get("title") or "").strip()
                if ev.get("fact"):
                    ev_facts.append(str(ev["fact"]))
            else:
                ev_title = str(ev).strip()
            if ev_title and ev_title not in expected_docs:
                expected_docs.append(ev_title)

        is_null = q_type == "null_query" or ans.lower() in {"insufficient information", "insufficient information.", ""}
        cat = "unanswerable_near_ood" if is_null else (
            "temporal_diachronic" if q_type == "temporal_query" else "multi_hop"
        )
        t_intent = _infer_multihop_temporal_intent(q_text, q_type)

        if is_null or not expected_docs:
            deg_bucket = "none"
        else:
            buckets = {assign_degree_bucket(in_deg_by_title.get(t, 0), clamp_zero=True) for t in expected_docs}
            deg_bucket = next(iter(buckets)) if len(buckets) == 1 else "mixed"

        exp_kws = [] if is_null else ([ans] if ans else [])
        qa_items.append(
            BenchmarkQAItem(
                id=f"MHR-{idx:04d}",
                category=cat,
                sub_category=q_type,
                query=q_text,
                temporal_intent=t_intent,
                expected_docs=[] if is_null else expected_docs,
                deprecated_docs=[],
                target_in_degree_bucket=deg_bucket,
                expected_keywords=exp_kws,
                forbidden_keywords=[],
                expect_conflict=False,
                conflict_type="none",
                expect_refusal=is_null,
                reference_answer=ans,
                metadata={"evidence_facts": ev_facts},
            )
        )

    bundle = BenchmarkBundle(
        name="multihop_rag",
        documents=documents,
        graph_edges=edges,
        qa_items=qa_items,
        corpus_dir=None,
    )
    bundle.stats = bundle.summary()
    return bundle


# ==============================================================================
# 3. TimeQA Public Benchmark Loader
# ==============================================================================

def _clean_ptb_spacing(text: str) -> str:
    """Normalizes Penn Treebank tokenization artifacts (e.g., '2009 . Gibson', '( MP )') for clean matching."""
    s = re.sub(r"\s+([.,;:!?])", r"\1", text)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_wiki_title_from_record(rec: Dict[str, Any], context: str, fallback_idx: int) -> str:
    explicit = str(rec.get("title") or rec.get("entity") or "").strip()
    if explicit:
        return explicit
    rec_idx = str(rec.get("idx") or rec.get("id") or "").strip()
    if "/wiki/" in rec_idx:
        slug = rec_idx.split("/wiki/", 1)[1].split("#", 1)[0]
        decoded = slug.replace("_", " ").strip()
        if decoded:
            return decoded
    first_line = context.splitlines()[0].strip() if context else ""
    if 3 <= len(first_line) <= 60:
        return first_line
    return f"WikiArticle_{fallback_idx:04d}"


def _split_wiki_context_into_passages(
    context: str,
    article_title: str,
    record_idx: str,
    target_chars: int = 560,
) -> List[Tuple[str, str, int]]:
    """
    Splits a TimeQA Wikipedia context string into timestamped passage slices:
    Handles both multi-paragraph `\n\n` inputs AND real hugosousa/TimeQA single-block PTB-tokenized
    articles (0 newlines, ~5k-15k chars) by grouping sentences into ~560-char chronological windows.
    Returns list of (passage_title, passage_text, extracted_year).
    """
    stripped = context.strip()
    if not stripped:
        return []

    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", stripped) if len(p.strip()) >= 40]
    if len(raw_paras) <= 1 and len(stripped) > target_chars:
        # Real TimeQA dev/test contexts are single-line PTB-tokenized Wikipedia articles (e.g. '2009 . Gibson')
        normalized = _clean_ptb_spacing(stripped)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", normalized) if s.strip()]
        raw_paras = []
        buf = ""
        for s in sents:
            if len(buf) + len(s) + 1 <= target_chars:
                buf = f"{buf} {s}".strip() if buf else s
            else:
                if buf:
                    raw_paras.append(buf)
                buf = s
        if buf:
            raw_paras.append(buf)
    elif not raw_paras:
        raw_paras = [_clean_ptb_spacing(stripped)]

    passages: List[Tuple[str, str, int]] = []
    # Seed running_year from first mentioned year in article if lead lacks one
    all_ctx_years = [int(y) for y in YEAR_RE.findall(stripped)]
    running_year = all_ctx_years[0] if all_ctx_years else 2000

    for p_i, p_txt in enumerate(raw_paras, 1):
        years = [int(y) for y in YEAR_RE.findall(p_txt)]
        if years:
            # Use max year in paragraph as the slice's effective temporal anchor
            running_year = max(years)
        p_title = f"{article_title} [Section {p_i} | {running_year}]"
        passages.append((p_title, p_txt, running_year))
    return passages


def _classify_timeqa_intent(
    question: str,
    all_years: Sequence[int],
    targets: Sequence[str] = (),
) -> Tuple[str, Optional[int]]:
    """
    Classifies a TimeQA query into {'latest', 'historical', 'diachronic'}:
      - 'diachronic': explicit comparison/evolution cues OR multi-target answers (>=2 distinct facts across a span).
      - 'latest': explicit present/current/latest cues, temporal 'after <year>' (excluding 'named after'),
                  or querying the entity's most recent chronological epoch (max_q_year >= max_ctx_year - 1).
      - 'historical': past year/span strictly earlier than the entity's latest epoch (or 'before <year>').
    """
    q_low = question.lower()
    q_years = [int(y) for y in YEAR_RE.findall(question)]
    max_ctx_year = max(all_years) if all_years else 2020
    clean_targets = [t.strip() for t in targets if t and t.strip()]

    # 1. Diachronic: explicit comparison/evolution OR multi-period multi-target spans
    if any(kw in q_low for kw in ("compare", "change", "changed", "evolve", "timeline", "how many times", "all the")):
        return "diachronic", None
    if len(clean_targets) >= 2:
        return "diachronic", (max(q_years) if q_years else None)

    # 2. Latest: explicit present cues, temporal 'after YYYY' (not 'named after'), or targeting entity's latest epoch
    if any(kw in q_low for kw in ("currently", "current", "latest", "most recent", "now", "today", "present")):
        return "latest", max_ctx_year
    if re.search(r"(?<!named )\b(?:after|since)\s+(?:[a-z]+\s+)?(19\d{2}|20[0-2]\d)\b", q_low):
        return "latest", (max(q_years) if q_years else max_ctx_year)
    if q_years and not re.search(r"\b(?:before|until)\b", q_low):
        target_y = max(q_years)
        if len(all_years) >= 2 and target_y >= max_ctx_year - 1 and target_y > min(all_years):
            return "latest", target_y
        return "historical", target_y

    # 3. Historical fallback
    return "historical", (max(q_years) if q_years else None)


def load_timeqa(
    cache_dir: str | Path = "data/public_benchmarks/timeqa",
    split: str = "validation",
    max_queries: Optional[int] = None,
    allow_download: bool = True,
) -> BenchmarkBundle:
    """
    Loads the TimeQA temporal QA benchmark (`hugosousa/TimeQA` / `wenhu/TimeQA` or local JSON/JSONL),
    mapping Wikipedia context paragraphs with extracted year timestamps into documents, categorizing
    queries into `latest` / `historical` / `diachronic`, and constructing Wikipedia-style inter-passage links.
    """
    cdir = Path(cache_dir).resolve()
    cdir.mkdir(parents=True, exist_ok=True)

    split_aliases = {
        "validation": ["validation", "dev", "val"],
        "dev": ["dev", "validation", "val"],
        "test": ["test"],
        "train": ["train"],
    }
    names_to_try = split_aliases.get(split.lower(), [split.lower()])
    local_candidates: List[Path] = []
    for nm in names_to_try:
        local_candidates.extend([
            cdir / f"{nm}.json",
            cdir / f"{nm}.jsonl",
            cdir / f"timeqa_{nm}.json",
            cdir / f"timeqa_{nm}.jsonl",
            cdir / f"human_{nm}.json",
        ])

    raw_records: Optional[List[Dict[str, Any]]] = None
    local_file = next((p for p in local_candidates if p.exists()), None)

    if local_file is not None:
        raw_records = _load_json_or_jsonl(local_file)
    elif allow_download:
        dl_errors: List[str] = []
        # Attempt 1: `datasets` library if installed
        try:
            from datasets import load_dataset  # type: ignore

            for repo_id in ("hugosousa/TimeQA", "wenhu/TimeQA"):
                try:
                    ds = load_dataset(repo_id, split=split, cache_dir=str(cdir))
                    raw_records = [dict(r) for r in ds]
                    break
                except Exception as inner_exc:
                    dl_errors.append(f"datasets({repo_id}): {inner_exc}")
        except Exception as exc:
            dl_errors.append(f"datasets import: {exc}")

        # Attempt 2: `huggingface_hub` direct file lookup (with hf-mirror.com fallback)
        if raw_records is None:
            try:
                from huggingface_hub import HfApi, hf_hub_download

                for repo_id in ("hugosousa/TimeQA", "wenhu/TimeQA"):
                    for ep in (None, "https://hf-mirror.com"):
                        try:
                            api = HfApi(endpoint=ep) if ep else HfApi()
                            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                            target_file = None
                            for f in files:
                                f_low = f.lower()
                                if (f_low.endswith(".json") or f_low.endswith(".jsonl")) and any(
                                    nm in f_low for nm in names_to_try
                                ):
                                    target_file = f
                                    break
                            if target_file:
                                dl_kw2: Dict[str, Any] = {
                                    "repo_id": repo_id,
                                    "filename": target_file,
                                    "repo_type": "dataset",
                                    "local_dir": str(cdir),
                                }
                                if ep:
                                    dl_kw2["endpoint"] = ep
                                dl_path = hf_hub_download(**dl_kw2)
                                raw_records = _load_json_or_jsonl(Path(dl_path))
                                break
                        except Exception as inner_exc:
                            dl_errors.append(f"hf_hub({repo_id}@{ep or 'default'}): {inner_exc}")
                    if raw_records is not None:
                        break
            except Exception as exc:
                dl_errors.append(f"huggingface_hub: {exc}")

        if raw_records is None:
            raise FileNotFoundError(
                f"Could not load TimeQA (split='{split}') from local cache or HuggingFace.\n"
                f"Checked cache_dir: {cdir}\n"
                f"Download errors: {'; '.join(dl_errors)}\n"
                "To load offline, place a TimeQA split file (e.g., `validation.json` or `dev.json` with fields "
                "`question`, `context`, `targets`/`answers`, `level`) into:\n"
                f"  {cdir / (split + '.json')}"
            )
    else:
        raise FileNotFoundError(
            f"TimeQA local split file not found in '{cdir}' for split='{split}' (allow_download=False)."
        )

    if max_queries is not None and max_queries < len(raw_records):
        # Deterministically stratify across (temporal_intent, level) and spread across distinct Wikipedia articles
        buckets_strat: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        seen_art_per_bucket: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        observed_levels: List[str] = []
        for rec in raw_records:
            q_s = str(rec.get("question") or rec.get("query") or "")
            ctx_s = str(rec.get("context") or "")
            lvl = str(rec.get("level") or "standard").strip().lower()
            if lvl not in observed_levels:
                observed_levels.append(lvl)
            raw_t = rec.get("targets") or rec.get("answers") or rec.get("answer") or []
            tgts = [raw_t.strip()] if isinstance(raw_t, str) else [str(t).strip() for t in raw_t if str(t).strip()]
            is_unans = (not tgts) or all(t.lower() in {"", "unanswerable", "none"} for t in tgts)
            if is_unans:
                bkey = "unanswerable"
            else:
                ctx_yrs = [int(y) for y in YEAR_RE.findall(ctx_s)]
                ti, _ = _classify_timeqa_intent(q_s, ctx_yrs, tgts)
                bkey = ti
            art_key = str(rec.get("idx") or "").split("#", 1)[0] or q_s[:30]
            # Prefer diversity across Wikipedia articles (max 2 queries per article per (intent, level) bucket)
            if seen_art_per_bucket[(bkey, lvl)][art_key] < 2:
                buckets_strat[(bkey, lvl)].append(rec)
                seen_art_per_bucket[(bkey, lvl)][art_key] += 1

        # Target proportions for rich temporal evaluation: historical ~40%, latest ~25%, diachronic ~20%, unanswerable ~15%
        quotas = {
            "historical": int(round(max_queries * 0.40)),
            "latest": int(round(max_queries * 0.25)),
            "diachronic": int(round(max_queries * 0.20)),
            "unanswerable": max(0, max_queries - int(round(max_queries * 0.40)) - int(round(max_queries * 0.25)) - int(round(max_queries * 0.20))),
        }
        selected: List[Dict[str, Any]] = []
        leftovers: List[Dict[str, Any]] = []
        n_lvls = max(1, len(observed_levels))
        for bkey in ("historical", "latest", "diachronic", "unanswerable"):
            q_n = quotas[bkey]
            # Split each temporal bucket evenly across difficulty levels (e.g., 50% easy, 50% hard)
            per_lvl = q_n // n_lvls
            rem = q_n - per_lvl * n_lvls
            b_picked: List[Dict[str, Any]] = []
            b_left: List[Dict[str, Any]] = []
            for l_i, lvl in enumerate(observed_levels):
                pool = buckets_strat.get((bkey, lvl), [])
                take = per_lvl + (1 if l_i < rem else 0)
                b_picked.extend(pool[:take])
                b_left.extend(pool[take:])
            if len(b_picked) < q_n:
                need = q_n - len(b_picked)
                b_picked.extend(b_left[:need])
                b_left = b_left[need:]
            selected.extend(b_picked)
            leftovers.extend(b_left)
        if len(selected) < max_queries:
            selected.extend(leftovers[: max_queries - len(selected)])
        raw_records = selected[:max_queries]

    documents: List[BenchmarkDocument] = []
    doc_by_hash: Dict[str, BenchmarkDocument] = {}
    edges: List[BenchmarkEdge] = []
    seen_edges: Set[Tuple[str, str, str]] = set()
    qa_items: List[BenchmarkQAItem] = []

    for r_i, rec in enumerate(raw_records, 1):
        rec_id = str(rec.get("idx") or rec.get("id") or f"TQA-{r_i:04d}")
        question = str(rec.get("question") or rec.get("query") or "").strip()
        context = str(rec.get("context") or "").strip()
        level = str(rec.get("level") or "standard").strip().lower()

        raw_targets = rec.get("targets") or rec.get("answers") or rec.get("answer") or []
        if isinstance(raw_targets, str):
            targets = [_clean_ptb_spacing(raw_targets)] if raw_targets.strip() else []
        else:
            targets = [_clean_ptb_spacing(str(t)) for t in raw_targets if str(t).strip()]

        article_title = _extract_wiki_title_from_record(rec, context, r_i)

        passages = _split_wiki_context_into_passages(context, article_title, rec_id)
        if not passages:
            continue

        all_years = [y for _, _, y in passages]
        t_intent, target_year = _classify_timeqa_intent(question, all_years, targets)

        article_docs: List[BenchmarkDocument] = []
        for p_title, p_text, p_year in passages:
            p_hash = _sha256_text(f"{article_title}|{p_text}")[:12]
            if p_hash in doc_by_hash:
                doc = doc_by_hash[p_hash]
            else:
                doc_id = f"tqa_{p_hash[:10]}"
                doc = BenchmarkDocument(
                    doc_id=doc_id,
                    title=p_title,
                    content=p_text,
                    source_path=f"timeqa/{doc_id}.txt",
                    doc_type="wiki",
                    created_at=f"{p_year:04d}-06-15",
                    topic_key="",  # Zero-metadata by default for honest temporal evaluation
                    version_status="active",
                    domain="wikipedia_temporal",
                    tags=["timeqa", level, str(p_year)],
                    metadata={"article_title": article_title, "extracted_year": p_year},
                )
                doc_by_hash[p_hash] = doc
                documents.append(doc)
            article_docs.append(doc)

        # Build Wikipedia-style inter-passage links:
        # (a) All sub-sections link back to Section 1 lead/hub passage (creates natural Wiki hub degree!)
        # (b) Chronological next/prev links between consecutive passages
        lead_doc = article_docs[0]
        for idx_p, d_cur in enumerate(article_docs):
            if idx_p > 0:
                key_lead = (d_cur.doc_id, lead_doc.doc_id, "wiki_link")
                if key_lead not in seen_edges:
                    seen_edges.add(key_lead)
                    edges.append(
                        BenchmarkEdge(
                            source_doc_id=d_cur.doc_id,
                            target_doc_id=lead_doc.doc_id,
                            source_title=d_cur.title,
                            target_title=lead_doc.title,
                            edge_type="wiki_link",
                            weight=1.0,
                        )
                    )
                prev_doc = article_docs[idx_p - 1]
                for a_doc, b_doc in ((prev_doc, d_cur), (d_cur, prev_doc)):
                    key_seq = (a_doc.doc_id, b_doc.doc_id, "temporal_next")
                    if key_seq not in seen_edges:
                        seen_edges.add(key_seq)
                        edges.append(
                            BenchmarkEdge(
                                source_doc_id=a_doc.doc_id,
                                target_doc_id=b_doc.doc_id,
                                source_title=a_doc.title,
                                target_title=b_doc.title,
                                edge_type="temporal_next",
                                weight=0.9,
                            )
                        )

        # Match gold passage(s) containing target answer(s) & matching temporal scope
        is_unanswerable = (not targets) or all(t.lower() in {"", "unanswerable", "none"} for t in targets)
        expected_docs: List[str] = []
        deprecated_docs: List[str] = []

        if not is_unanswerable:
            scored_passages: List[Tuple[int, BenchmarkDocument]] = []
            for d_p in article_docs:
                low_txt = _clean_ptb_spacing(d_p.content).lower()
                ans_hit = any(t.lower() in low_txt for t in targets if t)
                p_year = int(d_p.metadata.get("extracted_year", 2000))
                year_hit = (target_year is not None and str(target_year) in d_p.content) or (
                    target_year is not None and p_year == target_year
                )
                score = (2 if ans_hit else 0) + (1 if year_hit else 0)
                if score > 0:
                    scored_passages.append((score, d_p))
            scored_passages.sort(key=lambda x: -x[0])
            if scored_passages:
                best_score = scored_passages[0][0]
                expected_docs = [d_p.title for sc, d_p in scored_passages if sc == best_score][:3]
            else:
                expected_docs = [article_docs[-1].title if t_intent == "latest" else article_docs[0].title]

            if t_intent == "latest":
                deprecated_docs = [d_p.title for d_p in article_docs if d_p.title not in expected_docs][:2]
            elif t_intent == "historical":
                # Track strictly newer passages from the same article as distractor counterparts
                newer_peers = [
                    d_p.title for d_p in article_docs
                    if d_p.title not in expected_docs
                    and target_year is not None
                    and int(d_p.metadata.get("extracted_year", 0)) > target_year
                ]
                deprecated_docs = newer_peers[:2]

        cat = (
            "unanswerable_near_ood"
            if is_unanswerable
            else (
                "temporal_implicit"
                if t_intent == "latest"
                else ("temporal_diachronic" if t_intent == "diachronic" else "temporal_historical")
            )
        )
        qa_items.append(
            BenchmarkQAItem(
                id=f"TQA-{r_i:04d}",
                category=cat,
                sub_category=f"timeqa_{level}",
                query=question,
                temporal_intent="none" if is_unanswerable else t_intent,
                expected_docs=[] if is_unanswerable else expected_docs,
                deprecated_docs=deprecated_docs,
                target_in_degree_bucket="none",  # Filled after cross-article graph edges are computed
                expected_keywords=[] if is_unanswerable else targets,
                forbidden_keywords=[],
                expect_conflict=(t_intent in {"latest", "diachronic"} and len(article_docs) > 1),
                conflict_type="implicit" if (t_intent in {"latest", "diachronic"} and len(article_docs) > 1) else "none",
                expect_refusal=is_unanswerable,
                reference_answer="; ".join(targets),
                metadata={"source_idx": rec_id, "level": level, "target_year": target_year},
            )
        )

    # Add cross-article entity overlap links for multi-article hub topology
    cross_edges = _build_entity_and_citation_graph(
        documents, min_shared_entities=2, max_entity_df_ratio=0.2, max_out_edges_per_doc=6
    )
    for e in cross_edges:
        key = (e.source_doc_id, e.target_doc_id, e.edge_type)
        if key not in seen_edges:
            seen_edges.add(key)
            edges.append(e)

    bundle = BenchmarkBundle(
        name="timeqa",
        documents=documents,
        graph_edges=edges,
        qa_items=qa_items,
        corpus_dir=None,
    )
    in_deg_title = bundle.in_degree_by_title()
    for q in bundle.qa_items:
        if q.expect_refusal or not q.expected_docs:
            q.target_in_degree_bucket = "none"
        else:
            buckets = {assign_degree_bucket(in_deg_title.get(t, 0), clamp_zero=True) for t in q.expected_docs}
            q.target_in_degree_bucket = next(iter(buckets)) if len(buckets) == 1 else "mixed"

    bundle.stats = bundle.summary()
    return bundle


def load_benchmark(
    name: str,
    root_or_cache_dir: Optional[str | Path] = None,
    **kwargs: Any,
) -> BenchmarkBundle:
    """Convenience dispatcher for loading any supported benchmark by name."""
    key = name.strip().lower()
    if key in {"pkm_evobench", "pkm-evobench", "pkmevobench"}:
        return load_pkm_evobench(root_dir=root_or_cache_dir or "data/pkm_evobench", **kwargs)
    if key in {"multihop_rag", "multihop-rag", "multihoprag"}:
        return load_multihop_rag(cache_dir=root_or_cache_dir or "data/public_benchmarks/multihop_rag", **kwargs)
    if key in {"timeqa", "time_qa", "time-qa"}:
        return load_timeqa(cache_dir=root_or_cache_dir or "data/public_benchmarks/timeqa", **kwargs)
    raise ValueError(f"Unknown benchmark name: {name!r}. Supported: 'pkm_evobench', 'multihop_rag', 'timeqa'.")
