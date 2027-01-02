from __future__ import annotations

from pathlib import Path
import pickle
import re
import time
from typing import Dict, List, Optional, Tuple
import uuid
import jieba
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from src.config import resolve_path
from src.indexing.hash_store import MetadataAndGraphStore
from src.indexing.parser import MultimodalDocumentParser, sha256_bytes
from src.models.embedder import BaseEmbedder
from src.models.schema import ChildChunk, SyncReport
from src.models.vision import ImageTriageRouter
from src.retrieval.cache import LayeredCacheManager


SUPPORTED_EXTS = {".md", ".markdown", ".pdf", ".png", ".jpg", ".jpeg"}


def tokenize_for_bm25(text: str) -> List[str]:
    """Chinese Jieba search segmentation + preserved alphanumeric identifiers (e.g., Hit@5, P99, BGE-M3, 30s)."""
    low = text.lower()
    zh_tokens = [t.strip() for t in jieba.lcut_for_search(low) if len(t.strip()) > 1]
    en_tokens = re.findall(r"[a-z0-9][a-z0-9_\-\.@%]*", low)
    return zh_tokens + en_tokens


def chunk_id_to_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chronograph:{chunk_id}"))


class HybridIndexManager:
    """
    Coordinates Qdrant Dense Vector Index + Persistent BM25 Sparse Index + Two-Level Hash Hot Sync:
      - Level 1 (`file_hash`): skips unchanged files completely in <1ms.
      - Level 2 (`chunk_hash`): on modified documents, computes Set-Diff between old and new chunks;
        reuses existing vectors for unchanged paragraphs and ONLY calls Embedder on added/edited chunks!
      - Triggers `LayeredCacheManager.invalidate_by_doc(doc_id)` on every modified or deleted document.
    """

    def __init__(
        self,
        cfg: dict,
        embedder: BaseEmbedder,
        meta_store: MetadataAndGraphStore,
        cache_manager: Optional[LayeredCacheManager] = None,
    ) -> None:
        self.cfg = cfg
        self.embedder = embedder
        self.meta_store = meta_store
        self.cache_manager = cache_manager

        s_cfg = cfg["storage"]
        self.corpus_dir = resolve_path(s_cfg["corpus_dir"])
        self.qdrant_path = resolve_path(s_cfg["qdrant_path"])
        self.bm25_path = resolve_path(s_cfg["bm25_path"])
        self.collection_name = s_cfg.get("collection_name", "chronograph_chunks")
        self.embed_dim = int(cfg["models"].get("embedding_dim", 1024))

        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.qdrant = QdrantClient(path=str(self.qdrant_path))
        self._ensure_collection()

        extracted_img_dir = self.qdrant_path.parent / "extracted_images"
        self.vision_router = ImageTriageRouter(cfg)
        self.parser = MultimodalDocumentParser(cfg, self.vision_router, extracted_img_dir)

        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunk_ids: List[str] = []
        self._load_bm25_if_exists()

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.qdrant.get_collections().collections]
        if self.collection_name not in existing:
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.embed_dim, distance=Distance.COSINE),
            )

    def _load_bm25_if_exists(self) -> None:
        if self.bm25_path.exists():
            try:
                with open(self.bm25_path, "rb") as f:
                    data = pickle.load(f)
                self._bm25 = data["bm25"]
                self._bm25_chunk_ids = data["chunk_ids"]
            except Exception:
                self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        all_children = self.meta_store.get_all_children()
        if not all_children:
            self._bm25 = None
            self._bm25_chunk_ids = []
            if self.bm25_path.exists():
                self.bm25_path.unlink()
            return

        tokenized_corpus = [tokenize_for_bm25(c.content) for c in all_children]
        self._bm25_chunk_ids = [c.chunk_id for c in all_children]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.bm25_path, "wb") as f:
            pickle.dump({"bm25": self._bm25, "chunk_ids": self._bm25_chunk_ids}, f)

    def sync_corpus(
        self,
        corpus_dir: Optional[Path] = None,
        force_full_rebuild: bool = False,
        use_llm_vision: bool = True,
    ) -> SyncReport:
        t0 = time.perf_counter()
        root = corpus_dir or self.corpus_dir
        root.mkdir(parents=True, exist_ok=True)

        if force_full_rebuild:
            self.qdrant.delete_collection(self.collection_name)
            self._ensure_collection()
            for _, (doc_id, _) in self.meta_store.get_all_doc_hashes().items():
                self.meta_store.delete_document(doc_id)
            if self.cache_manager:
                self.cache_manager.clear_all()

        existing_docs = self.meta_store.get_all_doc_hashes()  # rel_path -> (doc_id, file_hash)
        disk_files: Dict[str, Path] = {}
        for p in sorted(root.rglob("*")):
            # Skip standalone asset images inside `assets/` folder that are embedded by Markdown/PDF docs
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                rel = str(p.relative_to(root)).replace("\\", "/")
                if rel.startswith("assets/") or "/assets/" in rel:
                    continue
                disk_files[rel] = p

        unchanged_docs = 0
        added_docs = 0
        modified_docs = 0
        deleted_docs = 0
        recomputed_chunks = 0
        reused_chunks = 0
        invalidated_keys = 0
        img_filtered = 0
        img_ocr = 0
        img_vlm = 0
        any_index_change = False

        # 1. Detect deleted documents
        for old_rel, (old_doc_id, _) in list(existing_docs.items()):
            if old_rel not in disk_files:
                obsolete_cids = self.meta_store.delete_document(old_doc_id)
                if obsolete_cids:
                    self.qdrant.delete(
                        collection_name=self.collection_name,
                        points_selector=PointIdsList(points=[chunk_id_to_uuid(cid) for cid in obsolete_cids]),
                    )
                if self.cache_manager:
                    invalidated_keys += self.cache_manager.invalidate_by_doc(old_doc_id)
                deleted_docs += 1
                any_index_change = True

        # 2. Detect added & modified documents via Level-1 file_hash and Level-2 chunk_hash diff
        for rel_path, fpath in disk_files.items():
            f_hash = sha256_bytes(fpath.read_bytes())
            if rel_path in existing_docs and existing_docs[rel_path][1] == f_hash:
                unchanged_docs += 1
                continue

            is_modified = rel_path in existing_docs
            old_chunk_hashes: Dict[str, str] = {}
            if is_modified:
                old_doc_id = existing_docs[rel_path][0]
                old_chunk_hashes = self.meta_store.get_doc_chunk_hashes(old_doc_id)
                modified_docs += 1
                if self.cache_manager:
                    invalidated_keys += self.cache_manager.invalidate_by_doc(old_doc_id)
            else:
                added_docs += 1

            doc_meta, parents, children, images = self.parser.parse_file(
                fpath, root, use_llm_vision=use_llm_vision
            )

            for im in images:
                if im.route in ("filtered_small", "filtered_aspect"):
                    img_filtered += 1
                elif im.route == "ocr_text":
                    img_ocr += 1
                elif im.route == "vlm_chart":
                    img_vlm += 1

            new_hashes = {c.chunk_hash for c in children}
            # Delete obsolete chunks removed during edit
            obsolete_cids = [
                cid for chash, cid in old_chunk_hashes.items() if chash not in new_hashes
            ]
            if obsolete_cids:
                self.qdrant.delete(
                    collection_name=self.collection_name,
                    points_selector=PointIdsList(points=[chunk_id_to_uuid(cid) for cid in obsolete_cids]),
                )

            # Partition children into reused (unchanged chunk_hash) vs recomputed (new/edited paragraphs)
            chunks_to_embed: List[ChildChunk] = []
            for c in children:
                if c.chunk_hash in old_chunk_hashes:
                    reused_chunks += 1
                else:
                    chunks_to_embed.append(c)

            if chunks_to_embed:
                vectors = self.embedder.embed_texts([c.content for c in chunks_to_embed])
                points = [
                    PointStruct(
                        id=chunk_id_to_uuid(c.chunk_id),
                        vector=vec,
                        payload={
                            "chunk_id": c.chunk_id,
                            "parent_id": c.parent_id,
                            "doc_id": c.doc_id,
                            "doc_title": c.doc_title,
                            "modality": c.modality,
                            "created_at": c.created_at,
                            "topic_key": c.topic_key,
                            "version_status": c.version_status,
                        },
                    )
                    for c, vec in zip(chunks_to_embed, vectors)
                ]
                self.qdrant.upsert(collection_name=self.collection_name, points=points)
                recomputed_chunks += len(chunks_to_embed)

            self.meta_store.upsert_document_bundle(doc_meta, f_hash, parents, children, images)
            any_index_change = True

        if any_index_change or self._bm25 is None:
            self._rebuild_bm25()

        total_after = len(self._bm25_chunk_ids)
        return SyncReport(
            scanned_files=len(disk_files),
            unchanged_docs=unchanged_docs,
            added_docs=added_docs,
            modified_docs=modified_docs,
            deleted_docs=deleted_docs,
            total_chunks_after=total_after,
            recomputed_chunks=recomputed_chunks,
            reused_chunks=reused_chunks,
            invalidated_cache_keys=invalidated_keys,
            images_filtered=img_filtered,
            images_ocr=img_ocr,
            images_vlm=img_vlm,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def search_dense(self, query_vec: List[float], top_k: int = 12) -> List[Tuple[str, float]]:
        res = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
            with_payload=True,
        )
        hits: List[Tuple[str, float]] = []
        for pt in res.points:
            cid = pt.payload.get("chunk_id") if pt.payload else None
            if cid:
                hits.append((str(cid), float(pt.score)))
        return hits

    def get_chunk_vectors(self, chunk_ids: List[str]) -> Dict[str, List[float]]:
        """
        Retrieves stored dense vectors from Qdrant by chunk_id in a single batched point lookup.
        Used for zero-extra-embedder-call cosine semantic gating in Degree-Debiased Graph Expansion
        and semantic pair similarity in Zero-Metadata Implicit Conflict Detection.
        Falls back gracefully (returning only available vectors) if any point ID is missing.
        """
        if not chunk_ids:
            return {}
        unique_cids = list(dict.fromkeys(cid for cid in chunk_ids if cid))
        if not unique_cids:
            return {}

        uuid_to_cid = {chunk_id_to_uuid(cid): cid for cid in unique_cids}
        try:
            records = self.qdrant.retrieve(
                collection_name=self.collection_name,
                ids=list(uuid_to_cid.keys()),
                with_vectors=True,
                with_payload=True,
            )
        except Exception:
            return {}

        vectors: Dict[str, List[float]] = {}
        for rec in records:
            cid = None
            if rec.payload and isinstance(rec.payload, dict):
                cid = rec.payload.get("chunk_id")
            if not cid:
                cid = uuid_to_cid.get(str(rec.id))
            vec = rec.vector
            if isinstance(vec, dict):
                # Handle named-vector dict defensively if ever configured
                vec = next(iter(vec.values()), None)
            if cid and isinstance(vec, list) and vec:
                vectors[str(cid)] = [float(x) for x in vec]
        return vectors

    def search_bm25(self, query: str, top_k: int = 12) -> List[Tuple[str, float]]:
        if not self._bm25 or not self._bm25_chunk_ids:
            return []
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            (self._bm25_chunk_ids[i], float(scores[i]))
            for i in ranked_indices
            if scores[i] > 0.0
        ]
