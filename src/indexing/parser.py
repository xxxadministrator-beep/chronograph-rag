from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import pymupdf as fitz  # PyMuPDF
import yaml

from src.models.schema import ChildChunk, ImageAsset, ParentChunk
from src.models.vision import ImageTriageRouter

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
MD_HEADER_RE = re.compile(r"^(#{1,4})\s+(.+)$")
DATE_IN_TEXT_RE = re.compile(r"(202[3-6]-[01]\d-[0-3]\d)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_doc_key(name: str) -> str:
    clean = Path(name).stem.strip().lower()
    clean = re.sub(r"[\s_\-]+", "", clean)
    return clean


class MultimodalDocumentParser:
    """
    Structural Multimodal Parser for Markdown, 2-Column/Table PDFs, and Standalone Images:
      - Markdown: YAML frontmatter, Header Hierarchy Tree, [[WikiLink]] graph extraction, Parent-Child chunking.
      - PDF: Two-column block layout de-scrambling, table-to-Markdown reconstruction, embedded image triage.
      - Image Triage: Filters decorative icons/banners; routes dense code/log screenshots to RapidOCR and charts/diagrams to VLM.
    """

    def __init__(self, cfg: dict, vision_router: ImageTriageRouter, extracted_img_dir: Path) -> None:
        p_cfg = cfg.get("parsing", {})
        self.parent_max_chars = int(p_cfg.get("parent_max_chars", 900))
        self.child_max_chars = int(p_cfg.get("child_max_chars", 280))
        self.child_overlap = int(p_cfg.get("child_overlap_chars", 45))
        self.vision_router = vision_router
        self.extracted_img_dir = extracted_img_dir
        self.extracted_img_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _parse_frontmatter(raw_md: str) -> Tuple[Dict[str, Any], str]:
        if raw_md.startswith("---\n") or raw_md.startswith("---\r\n"):
            parts = re.split(r"^---\s*$", raw_md, maxsplit=2, flags=re.MULTILINE)
            if len(parts) >= 3:
                try:
                    meta = yaml.safe_load(parts[1]) or {}
                    return meta, parts[2].strip()
                except Exception:
                    pass
        return {}, raw_md.strip()

    def _split_into_children(self, text: str) -> List[str]:
        clean = text.strip()
        if not clean:
            return []
        if len(clean) <= self.child_max_chars:
            return [clean]

        # Split along sentence / line boundaries first
        segments = re.split(r"(?<=[。！？.!?\n])\s*", clean)
        chunks: List[str] = []
        buf = ""
        for seg in segments:
            if not seg:
                continue
            if len(buf) + len(seg) <= self.child_max_chars:
                buf = f"{buf} {seg}".strip() if buf else seg
            else:
                if buf:
                    chunks.append(buf)
                    tail = buf[-self.child_overlap :] if self.child_overlap > 0 else ""
                    buf = f"{tail}{seg}".strip()
                else:
                    # Single segment longer than child_max_chars
                    step = max(80, self.child_max_chars - self.child_overlap)
                    for i in range(0, len(seg), step):
                        chunks.append(seg[i : i + self.child_max_chars])
                    buf = ""
        if buf:
            chunks.append(buf)
        return chunks

    def _chunk_section_to_parents(self, text: str) -> List[str]:
        clean = text.strip()
        if not clean:
            return []
        if len(clean) <= self.parent_max_chars:
            return [clean]
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]
        parents: List[str] = []
        buf = ""
        for p in paragraphs:
            if len(buf) + len(p) + 2 <= self.parent_max_chars:
                buf = f"{buf}\n\n{p}" if buf else p
            else:
                if buf:
                    parents.append(buf)
                if len(p) <= self.parent_max_chars:
                    buf = p
                else:
                    for i in range(0, len(p), self.parent_max_chars):
                        parents.append(p[i : i + self.parent_max_chars])
                    buf = ""
        if buf:
            parents.append(buf)
        return parents

    def parse_file(
        self,
        file_path: Path,
        corpus_root: Path,
        use_llm_vision: bool = True,
    ) -> Tuple[Dict[str, Any], List[ParentChunk], List[ChildChunk], List[ImageAsset]]:
        suffix = file_path.suffix.lower()
        if suffix in {".md", ".markdown"}:
            return self._parse_markdown(file_path, corpus_root, use_llm_vision)
        if suffix == ".pdf":
            return self._parse_pdf(file_path, corpus_root, use_llm_vision)
        if suffix in {".png", ".jpg", ".jpeg"}:
            return self._parse_standalone_image(file_path, corpus_root, use_llm_vision)
        raise ValueError(f"Unsupported file format: {file_path}")

    def _parse_markdown(
        self,
        file_path: Path,
        corpus_root: Path,
        use_llm_vision: bool,
    ) -> Tuple[Dict[str, Any], List[ParentChunk], List[ChildChunk], List[ImageAsset]]:
        raw = file_path.read_text(encoding="utf-8")
        meta, body = self._parse_frontmatter(raw)

        rel_posix = file_path.relative_to(corpus_root).as_posix()
        doc_id = f"doc_{sha256_text(rel_posix)[:10]}"
        doc_title = str(meta.get("title") or file_path.stem)
        created_at = str(meta.get("date") or "2026-01-15")
        topic_key = str(meta.get("topic") or "")
        version_status = str(meta.get("status") or "active")
        superseded_by = str(meta.get("superseded_by") or "")
        tags = [str(t) for t in (meta.get("tags") or [])]

        all_wikilinks = list(dict.fromkeys(m.strip() for m in WIKILINK_RE.findall(body)))

        # Split Markdown by headers while maintaining hierarchical breadcrumb stack
        header_stack: List[Tuple[int, str]] = []
        sections: List[Tuple[str, List[str]]] = []
        cur_header_path = doc_title
        cur_lines: List[str] = []

        for line in body.splitlines():
            hm = MD_HEADER_RE.match(line.strip())
            if hm:
                if cur_lines:
                    sections.append((cur_header_path, cur_lines))
                    cur_lines = []
                level = len(hm.group(1))
                h_title = hm.group(2).strip()
                while header_stack and header_stack[-1][0] >= level:
                    header_stack.pop()
                header_stack.append((level, h_title))
                breadcrumb = " > ".join(t for _, t in header_stack)
                cur_header_path = f"{doc_title} > {breadcrumb}" if breadcrumb != doc_title else doc_title
            else:
                cur_lines.append(line)
        if cur_lines:
            sections.append((cur_header_path, cur_lines))

        parents: List[ParentChunk] = []
        children: List[ChildChunk] = []
        image_assets: List[ImageAsset] = []
        rel_source = rel_posix

        p_counter = 0
        for h_path, lines in sections:
            sec_text = "\n".join(lines).strip()
            if not sec_text:
                continue

            sec_links = list(dict.fromkeys(m.strip() for m in WIKILINK_RE.findall(sec_text)))
            sec_img_matches = MD_IMAGE_RE.findall(sec_text)
            sec_image_urls: List[str] = []
            multimodal_addons: List[Tuple[ImageAsset, str]] = []

            for caption, img_rel in sec_img_matches:
                img_path = (file_path.parent / img_rel).resolve()
                if not img_path.exists():
                    img_path = (corpus_root / img_rel.lstrip("/")).resolve()
                if img_path.exists():
                    rel_img_url = f"/api/images/{img_path.name}"
                    asset = self.vision_router.process_image(
                        img_path, doc_id=doc_id, rel_url=rel_img_url, caption=caption, use_llm_synthesis=use_llm_vision
                    )
                    image_assets.append(asset)
                    if asset.route == "ocr_text" and asset.ocr_text:
                        sec_image_urls.append(rel_img_url)
                        desc = f"【图片OCR提取：{caption or img_path.name}】\n{asset.ocr_text}"
                        multimodal_addons.append((asset, desc))
                    elif asset.route == "vlm_chart" and asset.vlm_summary:
                        sec_image_urls.append(rel_img_url)
                        desc = f"【图表多模态解析：{caption or img_path.name}】\n{asset.vlm_summary}"
                        multimodal_addons.append((asset, desc))

            enriched_sec_text = sec_text
            if multimodal_addons:
                enriched_sec_text = sec_text + "\n\n" + "\n\n".join(d for _, d in multimodal_addons)

            for p_text in self._chunk_section_to_parents(enriched_sec_text):
                p_counter += 1
                parent_id = f"{doc_id}_p{p_counter:02d}"
                parent_obj = ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    source_path=rel_source,
                    doc_type="markdown",
                    header_path=h_path,
                    content=p_text,
                    created_at=created_at,
                    topic_key=topic_key,
                    version_status=version_status,
                    superseded_by=superseded_by,
                    tags=tags,
                    wikilinks=sec_links or all_wikilinks,
                    image_refs=sec_image_urls,
                )
                parents.append(parent_obj)

                is_table_heavy = p_text.count("|") >= 6 and "---" in p_text
                c_splits = self._split_into_children(p_text)
                for c_idx, c_raw in enumerate(c_splits, 1):
                    indexed_text = f"[{h_path} | {created_at}] {c_raw}"
                    c_hash = sha256_text(f"{parent_id}:{indexed_text}:{version_status}:{topic_key}")
                    chunk_id = f"chunk_{c_hash[:10]}"
                    children.append(
                        ChildChunk(
                            chunk_id=chunk_id,
                            parent_id=parent_id,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_path=rel_source,
                            doc_type="markdown",
                            modality="table" if is_table_heavy else "text",
                            header_path=h_path,
                            content=indexed_text,
                            chunk_hash=c_hash,
                            created_at=created_at,
                            topic_key=topic_key,
                            version_status=version_status,
                            tags=tags,
                            wikilinks=sec_links or all_wikilinks,
                            image_url=sec_image_urls[0] if sec_image_urls else None,
                        )
                    )

            # Also emit dedicated high-precision multimodal ChildChunks bound to the last ParentChunk of the section
            if multimodal_addons and parents:
                bound_parent = parents[-1]
                for asset, mm_desc in multimodal_addons:
                    mm_indexed = f"[{h_path} | 图表/图片：{asset.caption or asset.image_id} | {created_at}] {mm_desc}"
                    mm_hash = sha256_text(f"{bound_parent.parent_id}:mm:{mm_indexed}")
                    children.append(
                        ChildChunk(
                            chunk_id=f"chunk_{mm_hash[:10]}",
                            parent_id=bound_parent.parent_id,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_path=rel_source,
                            doc_type="markdown",
                            modality="image_ocr" if asset.route == "ocr_text" else "image_vlm",
                            header_path=h_path,
                            content=mm_indexed,
                            chunk_hash=mm_hash,
                            created_at=created_at,
                            topic_key=topic_key,
                            version_status=version_status,
                            tags=tags,
                            wikilinks=sec_links or all_wikilinks,
                            image_url=asset.rel_url,
                        )
                    )

        doc_meta = {
            "doc_id": doc_id,
            "doc_title": doc_title,
            "source_path": rel_source,
            "doc_type": "markdown",
            "created_at": created_at,
            "topic_key": topic_key,
            "version_status": version_status,
            "superseded_by": superseded_by,
            "tags": tags,
            "wikilinks": all_wikilinks,
        }
        return doc_meta, parents, children, image_assets

    @staticmethod
    def _order_two_column_blocks(blocks: List[Any], page_width: float) -> List[str]:
        """
        De-scrambles 2-column academic/technical PDF reading order:
        Separates full-width headers/banners from left-column and right-column blocks.
        """
        text_blocks = []
        for b in blocks:
            if len(b) >= 7 and b[6] == 0:  # type 0 = text block
                txt = str(b[4]).strip()
                if txt:
                    text_blocks.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), txt))

        if not text_blocks:
            return []

        mid = page_width * 0.5
        left_col = [b for b in text_blocks if b[2] <= mid * 1.06]
        right_col = [b for b in text_blocks if b[0] >= mid * 0.94]

        # If genuine two-column layout detected on this page
        if len(left_col) >= 2 and len(right_col) >= 2:
            spanning = [
                b for b in text_blocks
                if b not in left_col and b not in right_col
            ]
            top_spanning = sorted([b for b in spanning if b[1] < 160], key=lambda x: x[1])
            bottom_spanning = sorted([b for b in spanning if b[1] >= 160], key=lambda x: x[1])
            left_sorted = sorted(left_col, key=lambda x: x[1])
            right_sorted = sorted(right_col, key=lambda x: x[1])
            ordered = top_spanning + left_sorted + right_sorted + bottom_spanning
        else:
            ordered = sorted(text_blocks, key=lambda x: (round(x[1] / 12.0), x[0]))

        return [b[4] for b in ordered]

    @staticmethod
    def _table_to_markdown(rows: List[List[Optional[str]]]) -> str:
        clean_rows = []
        for r in rows:
            if not r:
                continue
            cells = [re.sub(r"\s+", " ", (c or "").strip()) for c in r]
            if any(cells):
                clean_rows.append(cells)
        if len(clean_rows) < 2:
            return ""
        col_count = max(len(r) for r in clean_rows)
        padded = [r + [""] * (col_count - len(r)) for r in clean_rows]
        header = "| " + " | ".join(padded[0]) + " |"
        sep = "| " + " | ".join(["---"] * col_count) + " |"
        body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
        return "\n".join([header, sep] + body)

    def _parse_pdf(
        self,
        file_path: Path,
        corpus_root: Path,
        use_llm_vision: bool,
    ) -> Tuple[Dict[str, Any], List[ParentChunk], List[ChildChunk], List[ImageAsset]]:
        rel_posix = file_path.relative_to(corpus_root).as_posix()
        rel_source = rel_posix
        doc_id = f"doc_{sha256_text(rel_source)[:10]}"
        pdf = fitz.open(str(file_path))

        pdf_meta = pdf.metadata or {}
        doc_title = (pdf_meta.get("title") or file_path.stem).strip()
        subject_meta = (pdf_meta.get("subject") or "").strip()
        keywords_meta = (pdf_meta.get("keywords") or "").strip()

        # Parse structured metadata embedded in PDF keywords/subject if present (e.g., date=2026-03-10;topic=xxx)
        kv_meta: Dict[str, str] = {}
        for part in re.split(r"[;,]", f"{subject_meta};{keywords_meta}"):
            if "=" in part:
                k, v = part.split("=", 1)
                kv_meta[k.strip().lower()] = v.strip()

        created_at = kv_meta.get("date", "2026-02-20")
        topic_key = kv_meta.get("topic", "")
        version_status = kv_meta.get("status", "active")
        tags = [t.strip() for t in kv_meta.get("tags", "PDF报告").split("|") if t.strip()]

        parents: List[ParentChunk] = []
        children: List[ChildChunk] = []
        image_assets: List[ImageAsset] = []
        all_wikilinks: List[str] = []

        p_counter = 0
        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            page_num = page_idx + 1
            h_path = f"{doc_title} > 第{page_num}页"

            # 1. Two-column aware block extraction
            ordered_paras = self._order_two_column_blocks(page.get_text("blocks"), page.rect.width)
            page_text = "\n\n".join(ordered_paras)

            if page_idx == 0 and "date" not in kv_meta:
                dm = DATE_IN_TEXT_RE.search(page_text)
                if dm:
                    created_at = dm.group(1)

            page_links = list(dict.fromkeys(m.strip() for m in WIKILINK_RE.findall(page_text)))
            for lk in page_links:
                if lk not in all_wikilinks:
                    all_wikilinks.append(lk)

            # 2. Table extraction -> Markdown Table
            md_tables: List[str] = []
            try:
                tabs = page.find_tables()
                for t in tabs.tables:
                    md_t = self._table_to_markdown(t.extract())
                    if md_t:
                        md_tables.append(md_t)
            except Exception:
                pass

            # 3. Embedded PDF images -> ImageTriageRouter
            page_img_urls: List[str] = []
            mm_addons: List[Tuple[ImageAsset, str]] = []
            for img_i, img_info in enumerate(page.get_images(full=True), 1):
                xref = img_info[0]
                base_img = pdf.extract_image(xref)
                if not base_img:
                    continue
                ext = base_img.get("ext", "png")
                img_name = f"{doc_id}_p{page_num}_img{img_i}.{ext}"
                out_img_path = self.extracted_img_dir / img_name
                out_img_path.write_bytes(base_img["image"])
                rel_url = f"/api/images/{img_name}"

                asset = self.vision_router.process_image(
                    out_img_path,
                    doc_id=doc_id,
                    rel_url=rel_url,
                    caption=f"{doc_title} 第{page_num}页插图{img_i}",
                    use_llm_synthesis=use_llm_vision,
                )
                image_assets.append(asset)
                if asset.route == "ocr_text" and asset.ocr_text:
                    page_img_urls.append(rel_url)
                    mm_addons.append((asset, f"【PDF插图OCR】\n{asset.ocr_text}"))
                elif asset.route == "vlm_chart" and asset.vlm_summary:
                    page_img_urls.append(rel_url)
                    mm_addons.append((asset, f"【PDF图表多模态摘要】\n{asset.vlm_summary}"))

            combined_page = page_text
            if md_tables:
                combined_page += "\n\n【结构化表格还原】\n" + "\n\n".join(md_tables)
            if mm_addons:
                combined_page += "\n\n" + "\n\n".join(desc for _, desc in mm_addons)

            for p_text in self._chunk_section_to_parents(combined_page):
                p_counter += 1
                parent_id = f"{doc_id}_p{p_counter:02d}"
                parents.append(
                    ParentChunk(
                        parent_id=parent_id,
                        doc_id=doc_id,
                        doc_title=doc_title,
                        source_path=rel_source,
                        doc_type="pdf",
                        header_path=h_path,
                        content=p_text,
                        created_at=created_at,
                        topic_key=topic_key,
                        version_status=version_status,
                        tags=tags,
                        wikilinks=page_links or all_wikilinks,
                        image_refs=page_img_urls,
                    )
                )
                is_table = "【结构化表格还原】" in p_text or (p_text.count("|") >= 6 and "---" in p_text)
                for c_raw in self._split_into_children(p_text):
                    indexed = f"[{h_path} | {created_at}] {c_raw}"
                    c_hash = sha256_text(f"{parent_id}:{indexed}")
                    children.append(
                        ChildChunk(
                            chunk_id=f"chunk_{c_hash[:10]}",
                            parent_id=parent_id,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_path=rel_source,
                            doc_type="pdf",
                            modality="table" if is_table else "text",
                            header_path=h_path,
                            content=indexed,
                            chunk_hash=c_hash,
                            created_at=created_at,
                            topic_key=topic_key,
                            version_status=version_status,
                            tags=tags,
                            wikilinks=page_links or all_wikilinks,
                            image_url=page_img_urls[0] if page_img_urls else None,
                        )
                    )

            if mm_addons and parents:
                bp = parents[-1]
                for asset, mm_desc in mm_addons:
                    mm_indexed = f"[{h_path} | {asset.caption} | {created_at}] {mm_desc}"
                    mm_hash = sha256_text(f"{bp.parent_id}:pdfmm:{mm_indexed}")
                    children.append(
                        ChildChunk(
                            chunk_id=f"chunk_{mm_hash[:10]}",
                            parent_id=bp.parent_id,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_path=rel_source,
                            doc_type="pdf",
                            modality="image_ocr" if asset.route == "ocr_text" else "image_vlm",
                            header_path=h_path,
                            content=mm_indexed,
                            chunk_hash=mm_hash,
                            created_at=created_at,
                            topic_key=topic_key,
                            version_status=version_status,
                            tags=tags,
                            wikilinks=all_wikilinks,
                            image_url=asset.rel_url,
                        )
                    )

        pdf.close()
        doc_meta = {
            "doc_id": doc_id,
            "doc_title": doc_title,
            "source_path": rel_source,
            "doc_type": "pdf",
            "created_at": created_at,
            "topic_key": topic_key,
            "version_status": version_status,
            "superseded_by": "",
            "tags": tags,
            "wikilinks": all_wikilinks,
        }
        return doc_meta, parents, children, image_assets

    def _parse_standalone_image(
        self,
        file_path: Path,
        corpus_root: Path,
        use_llm_vision: bool,
    ) -> Tuple[Dict[str, Any], List[ParentChunk], List[ChildChunk], List[ImageAsset]]:
        rel_posix = file_path.relative_to(corpus_root).as_posix()
        rel_source = rel_posix
        doc_id = f"doc_{sha256_text(rel_source)[:10]}"
        doc_title = file_path.stem
        rel_url = f"/api/images/{file_path.name}"
        asset = self.vision_router.process_image(
            file_path, doc_id=doc_id, rel_url=rel_url, caption=doc_title, use_llm_synthesis=use_llm_vision
        )
        parents: List[ParentChunk] = []
        children: List[ChildChunk] = []
        body = asset.vlm_summary if asset.route == "vlm_chart" else asset.ocr_text
        if body:
            parent_id = f"{doc_id}_p01"
            p_content = f"【独立图片知识源：{doc_title}】\n{body}"
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    source_path=rel_source,
                    doc_type="image",
                    header_path=doc_title,
                    content=p_content,
                    created_at="2026-03-01",
                    image_refs=[rel_url],
                )
            )
            c_hash = sha256_text(f"{parent_id}:{p_content}")
            children.append(
                ChildChunk(
                    chunk_id=f"chunk_{c_hash[:10]}",
                    parent_id=parent_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    source_path=rel_source,
                    doc_type="image",
                    modality="image_vlm" if asset.route == "vlm_chart" else "image_ocr",
                    header_path=doc_title,
                    content=f"[{doc_title}] {p_content}",
                    chunk_hash=c_hash,
                    created_at="2026-03-01",
                    image_url=rel_url,
                )
            )
        doc_meta = {
            "doc_id": doc_id,
            "doc_title": doc_title,
            "source_path": rel_source,
            "doc_type": "image",
            "created_at": "2026-03-01",
            "topic_key": "",
            "version_status": "active",
            "superseded_by": "",
            "tags": ["图片资产"],
            "wikilinks": [],
        }
        return doc_meta, parents, children, [asset]
