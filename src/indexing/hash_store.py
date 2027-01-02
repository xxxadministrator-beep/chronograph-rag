from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from src.indexing.parser import normalize_doc_key
from src.models.schema import ChildChunk, ImageAsset, ParentChunk


def classify_degree_bucket(deg_in: int) -> str:
    """Maps incoming backlink degree deg^-(v) into canonical ChronoDebias evaluation buckets."""
    if deg_in <= 0:
        return "0"
    if deg_in <= 2:
        return "1-2"
    if deg_in <= 5:
        return "3-5"
    if deg_in <= 10:
        return "6-10"
    return ">10"


class MetadataAndGraphStore:
    """
    SQLite-backed Two-Level Hash Store + Parent-Child Metadata Store + Bidirectional WikiLink Graph:
      - Tracks `file_hash` (Level 1) and `chunk_hash` (Level 2) for fine-grained set-diff incremental sync.
      - Stores `ParentChunk`s for context restoration and `ChildChunk`s for fine-grained retrieval.
      - Builds bidirectional `[[WikiLink]]` + `topic_key` graph edges for 1-Hop Graph Expansion without Neo4j overhead.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    doc_title TEXT NOT NULL,
                    title_norm TEXT NOT NULL,
                    source_path TEXT UNIQUE NOT NULL,
                    file_hash TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    topic_key TEXT DEFAULT '',
                    version_status TEXT DEFAULT 'active',
                    superseded_by TEXT DEFAULT '',
                    tags_json TEXT DEFAULT '[]',
                    wikilinks_json TEXT DEFAULT '[]',
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS parents (
                    parent_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    header_path TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    topic_key TEXT DEFAULT '',
                    version_status TEXT DEFAULT 'active',
                    superseded_by TEXT DEFAULT '',
                    tags_json TEXT DEFAULT '[]',
                    wikilinks_json TEXT DEFAULT '[]',
                    image_refs_json TEXT DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS children (
                    chunk_id TEXT PRIMARY KEY,
                    parent_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    header_path TEXT NOT NULL,
                    content TEXT NOT NULL,
                    chunk_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    topic_key TEXT DEFAULT '',
                    version_status TEXT DEFAULT 'active',
                    tags_json TEXT DEFAULT '[]',
                    wikilinks_json TEXT DEFAULT '[]',
                    image_url TEXT
                );

                CREATE TABLE IF NOT EXISTS graph_edges (
                    src_doc_id TEXT NOT NULL,
                    dst_norm_key TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    weight REAL NOT NULL,
                    PRIMARY KEY (src_doc_id, dst_norm_key, edge_type)
                );

                CREATE TABLE IF NOT EXISTS image_assets (
                    image_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    rel_url TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    route TEXT NOT NULL,
                    ocr_text TEXT DEFAULT '',
                    vlm_summary TEXT DEFAULT '',
                    caption TEXT DEFAULT '',
                    elapsed_ms REAL DEFAULT 0.0
                );

                CREATE INDEX IF NOT EXISTS idx_doc_title_norm ON documents(title_norm);
                CREATE INDEX IF NOT EXISTS idx_doc_topic ON documents(topic_key);
                CREATE INDEX IF NOT EXISTS idx_children_doc ON children(doc_id);
                CREATE INDEX IF NOT EXISTS idx_children_parent ON children(parent_id);
                CREATE INDEX IF NOT EXISTS idx_graph_src ON graph_edges(src_doc_id);
                CREATE INDEX IF NOT EXISTS idx_graph_dst ON graph_edges(dst_norm_key);
                """
            )

    def get_all_doc_hashes(self) -> Dict[str, Tuple[str, str]]:
        """Returns {source_path: (doc_id, file_hash)}."""
        with self._connect() as conn:
            rows = conn.execute("SELECT source_path, doc_id, file_hash FROM documents").fetchall()
        return {r["source_path"]: (r["doc_id"], r["file_hash"]) for r in rows}

    def get_doc_chunk_hashes(self, doc_id: str) -> Dict[str, str]:
        """Returns {chunk_hash: chunk_id} for an existing document (Level-2 Chunk Hash lookup)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_hash, chunk_id FROM children WHERE doc_id = ?", (doc_id,)
            ).fetchall()
        return {r["chunk_hash"]: r["chunk_id"] for r in rows}

    def upsert_document_bundle(
        self,
        doc_meta: Dict[str, Any],
        file_hash: str,
        parents: List[ParentChunk],
        children: List[ChildChunk],
        images: List[ImageAsset],
    ) -> None:
        doc_id = doc_meta["doc_id"]
        title_norm = normalize_doc_key(doc_meta["doc_title"])
        path_stem_norm = normalize_doc_key(Path(doc_meta["source_path"]).stem)

        with self._connect() as conn:
            conn.execute("DELETE FROM parents WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM children WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM graph_edges WHERE src_doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM image_assets WHERE doc_id = ?", (doc_id,))

            conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    doc_id, doc_title, title_norm, source_path, file_hash, doc_type,
                    created_at, topic_key, version_status, superseded_by, tags_json, wikilinks_json, updated_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    doc_meta["doc_title"],
                    title_norm,
                    doc_meta["source_path"],
                    file_hash,
                    doc_meta["doc_type"],
                    doc_meta["created_at"],
                    doc_meta.get("topic_key", ""),
                    doc_meta.get("version_status", "active"),
                    doc_meta.get("superseded_by", ""),
                    json.dumps(doc_meta.get("tags", []), ensure_ascii=False),
                    json.dumps(doc_meta.get("wikilinks", []), ensure_ascii=False),
                    time.time(),
                ),
            )

            for p in parents:
                conn.execute(
                    """
                    INSERT INTO parents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p.parent_id,
                        p.doc_id,
                        p.doc_title,
                        p.source_path,
                        p.doc_type,
                        p.header_path,
                        p.content,
                        p.created_at,
                        p.topic_key,
                        p.version_status,
                        p.superseded_by,
                        json.dumps(p.tags, ensure_ascii=False),
                        json.dumps(p.wikilinks, ensure_ascii=False),
                        json.dumps(p.image_refs, ensure_ascii=False),
                    ),
                )

            for c in children:
                conn.execute(
                    """
                    INSERT INTO children VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.chunk_id,
                        c.parent_id,
                        c.doc_id,
                        c.doc_title,
                        c.source_path,
                        c.doc_type,
                        c.modality,
                        c.header_path,
                        c.content,
                        c.chunk_hash,
                        c.created_at,
                        c.topic_key,
                        c.version_status,
                        json.dumps(c.tags, ensure_ascii=False),
                        json.dumps(c.wikilinks, ensure_ascii=False),
                        c.image_url,
                    ),
                )

            # Insert explicit [[WikiLink]] edges + superseded_by version link
            for wl in doc_meta.get("wikilinks", []):
                target_norm = normalize_doc_key(wl)
                if target_norm and target_norm not in {title_norm, path_stem_norm}:
                    conn.execute(
                        "INSERT OR REPLACE INTO graph_edges VALUES (?, ?, ?, ?)",
                        (doc_id, target_norm, "wikilink", 1.0),
                    )

            sup = doc_meta.get("superseded_by", "")
            if sup:
                sup_norm = normalize_doc_key(sup)
                if sup_norm:
                    conn.execute(
                        "INSERT OR REPLACE INTO graph_edges VALUES (?, ?, ?, ?)",
                        (doc_id, sup_norm, "superseded_by", 1.15),
                    )

            for img in images:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO image_assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{doc_id}_{img.image_id}",
                        doc_id,
                        img.file_path,
                        img.rel_url,
                        img.width,
                        img.height,
                        img.route,
                        img.ocr_text,
                        img.vlm_summary,
                        img.caption,
                        img.elapsed_ms,
                    ),
                )

    def delete_document(self, doc_id: str) -> List[str]:
        """Deletes a document and returns all obsolete chunk_ids to remove from Qdrant."""
        with self._connect() as conn:
            rows = conn.execute("SELECT chunk_id FROM children WHERE doc_id = ?", (doc_id,)).fetchall()
            chunk_ids = [r["chunk_id"] for r in rows]
            conn.execute("DELETE FROM children WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM parents WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM graph_edges WHERE src_doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM image_assets WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return chunk_ids

    def get_all_children(self) -> List[ChildChunk]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM children").fetchall()
        return [self._row_to_child(r) for r in rows]

    def get_child_by_id(self, chunk_id: str) -> Optional[ChildChunk]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM children WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return self._row_to_child(r) if r else None

    def get_parent_by_id(self, parent_id: str) -> Optional[ParentChunk]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM parents WHERE parent_id = ?", (parent_id,)).fetchone()
        if not r:
            return None
        return ParentChunk(
            parent_id=r["parent_id"],
            doc_id=r["doc_id"],
            doc_title=r["doc_title"],
            source_path=r["source_path"],
            doc_type=r["doc_type"],
            header_path=r["header_path"],
            content=r["content"],
            created_at=r["created_at"],
            topic_key=r["topic_key"],
            version_status=r["version_status"],
            superseded_by=r["superseded_by"],
            tags=json.loads(r["tags_json"]),
            wikilinks=json.loads(r["wikilinks_json"]),
            image_refs=json.loads(r["image_refs_json"]),
        )

    def get_same_topic_chunks(self, topic_key: str, exclude_doc_id: str) -> List[ChildChunk]:
        if not topic_key:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM children WHERE topic_key = ? AND doc_id != ? LIMIT 4",
                (topic_key, exclude_doc_id),
            ).fetchall()
        return [self._row_to_child(r) for r in rows]

    def get_children_by_doc_id(self, doc_id: str, limit: int = 8) -> List[ChildChunk]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM children WHERE doc_id = ?
                ORDER BY CASE WHEN modality IN ('image_vlm', 'table', 'image_ocr') THEN 0 ELSE 1 END, rowid ASC
                LIMIT ?
                """,
                (doc_id, limit),
            ).fetchall()
        return [self._row_to_child(r) for r in rows]

    def get_max_doc_date(self) -> Optional[str]:
        """Returns the latest ISO date across indexed documents for dynamic temporal reference_date."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(created_at) AS max_dt FROM documents WHERE created_at IS NOT NULL AND created_at != ''"
            ).fetchone()
        if row and row["max_dt"]:
            return str(row["max_dt"])
        return None

    def get_doc_in_degrees(self) -> Dict[str, int]:
        """
        Computes per-document incoming backlink degree deg^-(v) from SQLite `graph_edges`.
        Counts distinct source documents linking to each target document (excluding self-links).
        """
        with self._connect() as conn:
            docs = conn.execute(
                "SELECT doc_id, title_norm, source_path FROM documents"
            ).fetchall()
            edges = conn.execute(
                "SELECT src_doc_id, dst_norm_key FROM graph_edges"
            ).fetchall()

        norm_to_doc: Dict[str, str] = {}
        incoming_sources: Dict[str, Set[str]] = {}
        for d in docs:
            doc_id = d["doc_id"]
            incoming_sources[doc_id] = set()
            norm_to_doc[d["title_norm"]] = doc_id
            stem_norm = normalize_doc_key(Path(d["source_path"]).stem)
            if stem_norm:
                norm_to_doc[stem_norm] = doc_id

        for e in edges:
            src_id = e["src_doc_id"]
            dst_id = norm_to_doc.get(e["dst_norm_key"])
            if dst_id and dst_id != src_id and src_id in incoming_sources:
                incoming_sources[dst_id].add(src_id)

        return {doc_id: len(srcs) for doc_id, srcs in incoming_sources.items()}

    def get_doc_degree_buckets(self) -> Dict[str, str]:
        """Returns {doc_id: degree_bucket} with buckets in {'0', '1-2', '3-5', '6-10', '>10'}."""
        return {doc_id: classify_degree_bucket(deg) for doc_id, deg in self.get_doc_in_degrees().items()}

    def get_degree_bucket_distribution(self) -> Dict[str, int]:
        """Returns aggregate document counts across canonical incoming backlink degree buckets."""
        dist = {"0": 0, "1-2": 0, "3-5": 0, "6-10": 0, ">10": 0}
        for bucket in self.get_doc_degree_buckets().values():
            dist[bucket] = dist.get(bucket, 0) + 1
        return dist

    def get_1hop_edge_candidates(
        self,
        seed_doc_ids: List[str],
        include_topic_peers: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Retrieves all 1-hop neighbor documents v not in S together with every incident edge from u in N(v) cap S,
        plus v's incoming backlink degree deg^-(v).
        By default (`include_topic_peers=False`), NEVER uses `topic_key` metadata so implicit-conflict evaluation
        remains strictly free of metadata leakage.
        """
        if not seed_doc_ids:
            return {}

        seed_set: Set[str] = set(seed_doc_ids)
        in_degrees = self.get_doc_in_degrees()
        candidates: Dict[str, Dict[str, Any]] = {}

        with self._connect() as conn:
            all_docs = conn.execute(
                "SELECT doc_id, doc_title, title_norm, source_path, topic_key FROM documents"
            ).fetchall()

            norm_to_doc: Dict[str, sqlite3.Row] = {}
            id_to_doc: Dict[str, sqlite3.Row] = {}
            topic_to_docs: Dict[str, List[sqlite3.Row]] = {}

            for d in all_docs:
                id_to_doc[d["doc_id"]] = d
                norm_to_doc[d["title_norm"]] = d
                stem_norm = normalize_doc_key(Path(d["source_path"]).stem)
                if stem_norm:
                    norm_to_doc[stem_norm] = d
                tk = d["topic_key"]
                if tk:
                    topic_to_docs.setdefault(tk, []).append(d)

            def _record_edge(
                neighbor_id: str,
                seed_id: str,
                seed_rank: int,
                weight: float,
                direction: str,
                via_desc: str,
            ) -> None:
                if neighbor_id not in candidates:
                    deg = in_degrees.get(neighbor_id, 0)
                    candidates[neighbor_id] = {
                        "doc_id": neighbor_id,
                        "doc_title": id_to_doc[neighbor_id]["doc_title"],
                        "in_degree": deg,
                        "degree_bucket": classify_degree_bucket(deg),
                        "seed_edges": {},  # seed_id -> best edge dict (avoids double-counting mutual links from same seed)
                    }
                seed_edges = candidates[neighbor_id]["seed_edges"]
                if seed_id not in seed_edges or weight > seed_edges[seed_id]["weight"]:
                    seed_edges[seed_id] = {
                        "seed_doc_id": seed_id,
                        "seed_rank": seed_rank,
                        "weight": weight,
                        "direction": direction,
                        "via_desc": via_desc,
                    }

            for rank_idx, s_id in enumerate(seed_doc_ids):
                if s_id not in id_to_doc:
                    continue
                seed_doc = id_to_doc[s_id]
                seed_decay = 1.0 / (1.0 + 0.22 * rank_idx)
                seed_title = seed_doc["doc_title"]
                seed_norms = {
                    seed_doc["title_norm"],
                    normalize_doc_key(Path(seed_doc["source_path"]).stem),
                }

                # 1. Outgoing [[WikiLinks]] & superseded_by edges from seed_doc
                out_edges = conn.execute(
                    "SELECT dst_norm_key, weight FROM graph_edges WHERE src_doc_id = ?", (s_id,)
                ).fetchall()
                for e in out_edges:
                    target_doc = norm_to_doc.get(e["dst_norm_key"])
                    if target_doc and target_doc["doc_id"] not in seed_set:
                        nd_id = target_doc["doc_id"]
                        w = round(float(e["weight"]) * seed_decay, 6)
                        _record_edge(nd_id, s_id, rank_idx, w, "outgoing", f"双链正向引用自《{seed_title}》")

                # 2. Incoming Backlinks pointing to seed_doc
                for sn in seed_norms:
                    if not sn:
                        continue
                    in_edges = conn.execute(
                        "SELECT src_doc_id, weight FROM graph_edges WHERE dst_norm_key = ?", (sn,)
                    ).fetchall()
                    for e in in_edges:
                        src_id = e["src_doc_id"]
                        if src_id not in seed_set and src_id in id_to_doc:
                            w = round(float(e["weight"]) * 0.92 * seed_decay, 6)
                            _record_edge(src_id, s_id, rank_idx, w, "incoming", f"双链反向引用《{seed_title}》")

                # 3. Optional oracle topic_key peer lookup (strictly gated off by default)
                if include_topic_peers:
                    tk = seed_doc["topic_key"]
                    if tk and tk in topic_to_docs:
                        for peer in topic_to_docs[tk]:
                            p_id = peer["doc_id"]
                            if p_id not in seed_set:
                                w = round(0.95 * seed_decay, 6)
                                _record_edge(p_id, s_id, rank_idx, w, "topic_peer", f"同主题演进簇({tk})")

        for item in candidates.values():
            edges_list = list(item["seed_edges"].values())
            item["edges"] = edges_list
            best_edge = max(edges_list, key=lambda x: x["weight"])
            item["best_via_desc"] = best_edge["via_desc"]
            item["raw_edge_sum"] = round(sum(e["weight"] for e in edges_list), 6)

        return candidates

    def expand_1hop_neighbors(
        self,
        seed_doc_ids: List[str],
        max_neighbors: int = 6,
        include_topic_peers: bool = True,
    ) -> List[Tuple[ChildChunk, float, str]]:
        """
        Legacy Bidirectional 1-Hop WikiLink & Topic Evolution Graph Expansion (kept for backward compatibility).
        For degree-debiased + semantic-gated expansion, use `DegreeDebiasedGraphExpander` in
        `src/retrieval/graph_debias.py`.
        """
        if not seed_doc_ids:
            return []

        edge_cands = self.get_1hop_edge_candidates(
            seed_doc_ids, include_topic_peers=include_topic_peers
        )
        ranked_neighbors = sorted(
            edge_cands.items(),
            key=lambda kv: max(e["weight"] for e in kv[1]["edges"]),
            reverse=True,
        )[:max_neighbors]

        results: List[Tuple[ChildChunk, float, str]] = []
        for nd_id, info in ranked_neighbors:
            best_w = round(max(e["weight"] for e in info["edges"]), 4)
            via_desc = info["best_via_desc"]
            chunks = self.get_children_by_doc_id(nd_id, limit=2)
            for sub_i, ch in enumerate(chunks):
                results.append((ch, round(best_w * (1.0 - 0.1 * sub_i), 4), via_desc))
        return results

    def export_graph_summary(self) -> Dict[str, Any]:
        """Exports nodes, WikiLink edges, topic conflict clusters, and multimodal stats for the Web Workbench."""
        with self._connect() as conn:
            docs = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            edges = conn.execute("SELECT * FROM graph_edges").fetchall()
            imgs = conn.execute("SELECT * FROM image_assets").fetchall()
            chunk_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM children").fetchone()["cnt"]
            parent_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM parents").fetchone()["cnt"]

        in_degrees = self.get_doc_in_degrees()
        degree_dist = {"0": 0, "1-2": 0, "3-5": 0, "6-10": 0, ">10": 0}
        norm_map = {}
        nodes = []
        for d in docs:
            norm_map[d["title_norm"]] = d["doc_id"]
            norm_map[normalize_doc_key(Path(d["source_path"]).stem)] = d["doc_id"]
            deg = in_degrees.get(d["doc_id"], 0)
            bucket = classify_degree_bucket(deg)
            degree_dist[bucket] = degree_dist.get(bucket, 0) + 1
            nodes.append({
                "doc_id": d["doc_id"],
                "title": d["doc_title"],
                "source_path": d["source_path"],
                "doc_type": d["doc_type"],
                "created_at": d["created_at"],
                "topic_key": d["topic_key"],
                "version_status": d["version_status"],
                "in_degree": deg,
                "degree_bucket": bucket,
                "tags": json.loads(d["tags_json"]),
            })

        resolved_links = []
        for e in edges:
            dst_id = norm_map.get(e["dst_norm_key"])
            if dst_id:
                resolved_links.append({
                    "source": e["src_doc_id"],
                    "target": dst_id,
                    "type": e["edge_type"],
                    "weight": e["weight"],
                })

        route_counts: Dict[str, int] = {}
        for im in imgs:
            r = im["route"]
            route_counts[r] = route_counts.get(r, 0) + 1

        return {
            "total_docs": len(nodes),
            "total_parents": parent_cnt,
            "total_children": chunk_cnt,
            "total_edges": len(resolved_links),
            "degree_bucket_distribution": degree_dist,
            "image_route_stats": route_counts,
            "nodes": nodes,
            "links": resolved_links,
        }

    @staticmethod
    def _row_to_child(r: sqlite3.Row) -> ChildChunk:
        return ChildChunk(
            chunk_id=r["chunk_id"],
            parent_id=r["parent_id"],
            doc_id=r["doc_id"],
            doc_title=r["doc_title"],
            source_path=r["source_path"],
            doc_type=r["doc_type"],
            modality=r["modality"],
            header_path=r["header_path"],
            content=r["content"],
            chunk_hash=r["chunk_hash"],
            created_at=r["created_at"],
            topic_key=r["topic_key"],
            version_status=r["version_status"],
            tags=json.loads(r["tags_json"]),
            wikilinks=json.loads(r["wikilinks_json"]),
            image_url=r["image_url"],
        )
