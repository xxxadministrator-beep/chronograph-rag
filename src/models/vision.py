from __future__ import annotations

import base64
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx
import numpy as np
from PIL import Image, ImageOps

from src.models.schema import ImageAsset


class ImageTriageRouter:
    """
    Cost-Aware Multimodal Image Triage Router:
      1. Resolution & Aspect-Ratio Filter: drops tiny decorative icons (<120px) & divider banners (>7.5:1) -> 0 token cost.
      2. PaddleOCR v4 ONNX (RapidOCR): extracts spatial text boxes & character density in ~150ms locally.
      3. Intelligent Route Split:
         - High-density text/code/log screenshots (>= threshold chars & uniform line layout) -> `ocr_text` route.
         - Visual charts, architecture flowcharts & diagrams -> `vlm_chart` route (Ollama Vision model if installed,
           or Spatial-Visual Topology & Chart Analyzer + LLM semantic synthesis).
    """

    def __init__(self, cfg: dict) -> None:
        t_cfg = cfg.get("parsing", {}).get("image_triage", {})
        self.min_width = int(t_cfg.get("min_width", 120))
        self.min_height = int(t_cfg.get("min_height", 120))
        self.max_aspect_ratio = float(t_cfg.get("max_aspect_ratio", 7.5))
        self.ocr_dense_char_threshold = int(t_cfg.get("ocr_dense_char_threshold", 75))

        m_cfg = cfg.get("models", {})
        self.ollama_base_url = m_cfg.get("ollama_base_url", "http://127.0.0.1:11434").rstrip("/")
        self.llm_model = m_cfg.get("llm_model", "qwen3:8b")
        self.vlm_model: Optional[str] = self._detect_ollama_vision_model()
        self._ocr_engine = None

    def _get_ocr(self):
        if self._ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr_engine = RapidOCR()
        return self._ocr_engine

    def _detect_ollama_vision_model(self) -> Optional[str]:
        try:
            resp = httpx.get(f"{self.ollama_base_url}/api/tags", timeout=3.0)
            if resp.status_code == 200:
                names = [m["name"] for m in resp.json().get("models", [])]
                for candidate in names:
                    low = candidate.lower()
                    if any(v in low for v in ["vl", "vision", "llava", "moondream", "minicpm-v"]):
                        return candidate
        except Exception:
            pass
        return None

    @staticmethod
    def _extract_visual_features(img: Image.Image) -> Dict[str, Any]:
        """Inspects actual RGB pixels to detect dark terminal background vs white chart canvas & color clusters."""
        rgb = img.convert("RGB")
        small = rgb.resize((120, 120))
        arr = np.asarray(small, dtype=np.float32)
        mean_lum = float(arr.mean())
        # Saturation / colorfulness detects multi-colored chart bars or architecture boxes
        max_c = arr.max(axis=2)
        min_c = arr.min(axis=2)
        sat = np.where(max_c > 0, (max_c - min_c) / (max_c + 1e-5), 0.0)
        colorful_ratio = float((sat > 0.25).mean())
        is_dark_theme = mean_lum < 75.0
        return {
            "mean_luminance": round(mean_lum, 1),
            "colorful_pixel_ratio": round(colorful_ratio, 3),
            "is_dark_terminal": is_dark_theme,
        }

    @staticmethod
    def _sort_ocr_boxes(ocr_result: List[Any], img_w: int, img_h: int) -> Tuple[str, List[Dict[str, Any]]]:
        if not ocr_result:
            return "", []
        boxes_info = []
        for item in ocr_result:
            box, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text or score < 0.45:
                continue
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            cx, cy = sum(xs) / 4.0, sum(ys) / 4.0
            # Bucket y into horizontal bands (~2.5% of image height) so multi-column items on same row stay ordered
            y_band = int(cy / max(18.0, img_h * 0.028))
            boxes_info.append({
                "text": text,
                "score": round(score, 3),
                "x_rel": round(cx / max(1, img_w), 3),
                "y_rel": round(cy / max(1, img_h), 3),
                "y_band": y_band,
                "x_min": min(xs),
            })
        boxes_info.sort(key=lambda b: (b["y_band"], b["x_min"]))
        lines: List[str] = []
        cur_band = None
        cur_row: List[str] = []
        for b in boxes_info:
            if cur_band is None or b["y_band"] == cur_band:
                cur_row.append(b["text"])
                cur_band = b["y_band"]
            else:
                lines.append(" | ".join(cur_row))
                cur_row = [b["text"]]
                cur_band = b["y_band"]
        if cur_row:
            lines.append(" | ".join(cur_row))
        return "\n".join(lines), boxes_info

    def _synthesize_chart_semantics(
        self,
        image_path: Path,
        caption: str,
        spatial_boxes: List[Dict[str, Any]],
        visual_feats: Dict[str, Any],
    ) -> str:
        """
        Generates structured chart/diagram semantic summary:
        1. If native Ollama VLM (e.g., qwen2.5vl) is available, invokes native multimodal vision inference.
        2. Combines spatial 2D coordinate layout (top-to-bottom / left-to-right regions & numeric values)
           with local Qwen3-8B to produce a structured retrieval-ready summary of nodes, flows, and data comparisons.
        """
        if self.vlm_model:
            try:
                img_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
                resp = httpx.post(
                    f"{self.ollama_base_url}/api/chat",
                    json={
                        "model": self.vlm_model,
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": 260},
                        "messages": [{
                            "role": "user",
                            "content": (
                                f"请准确提取这张技术图表（{caption or image_path.stem}）中的全部组件名称、架构流向、"
                                "坐标轴指标名称以及每一个柱子/节点对应的精确数值与单位，输出紧凑且不遗漏任何数字的中文摘要（220字以内）。"
                            ),
                            "images": [img_b64],
                        }],
                    },
                    timeout=150.0,
                )
                if resp.status_code == 200:
                    vlm_out = resp.json()["message"]["content"].strip()
                    if vlm_out:
                        # Append spatial OCR numeric anchors alongside native VLM semantic summary for 100% numeric precision
                        ocr_anchors = "；".join(b["text"] for b in spatial_boxes[:35])
                        return f"[Native VLM: {self.vlm_model}] {vlm_out}\n【OCR精确数值锚点】{ocr_anchors}"
            except Exception as exc:
                print(f"[WARN] Native VLM {self.vlm_model} failed ({exc}), using spatial-visual fallback.", flush=True)

        # Spatial 2D coordinate map reconstruction + Qwen3-8B semantic synthesis
        spatial_desc_lines = [
            f"[坐标 x={b['x_rel']:.2f}, y={b['y_rel']:.2f}] {b['text']}"
            for b in spatial_boxes[:45]
        ]
        spatial_layout_text = "\n".join(spatial_desc_lines)
        prompt = (
            f"你是一个技术图表结构化解析器。以下是从技术图片（文件名/标题：{caption or image_path.stem}，"
            f"彩色像素占比={visual_feats['colorful_pixel_ratio']}）中按二维空间坐标提取的全部文本锚点：\n"
            f"{spatial_layout_text}\n\n"
            "请根据二维坐标位置关系还原该架构图或数据对比柱状图/折线图的完整语义，直接输出一段包含所有关键组件流向、"
            "对比维度和精确数值的紧凑摘要（160字以内，不要输出多余解释）："
        )
        try:
            resp = httpx.post(
                f"{self.ollama_base_url}/api/chat",
                json={
                    "model": self.llm_model,
                    "think": False,
                    "stream": False,
                    "options": {"num_ctx": 2048, "num_predict": 220, "temperature": 0.1},
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=45.0,
            )
            if resp.status_code == 200:
                summary = resp.json()["message"]["content"].strip()
                if summary:
                    return summary
        except Exception:
            pass

        # Deterministic fallback if Ollama is offline during unit testing
        raw_joined = "；".join(b["text"] for b in spatial_boxes)
        return f"图表语义摘要（{caption or image_path.stem}）：{raw_joined}"

    @staticmethod
    def _sanitize_tech_ocr_text(text: str) -> str:
        """Fixes common OCR digit/letter confusions (0/o, 1/i) inside technical error codes and metric units."""
        text = re.sub(r"(?<=[0-9_\-])[oO](?=[0-9])", "0", text)
        text = re.sub(r"(?<=[0-9])[oO](?=[0-9_\-\s]|ms|s|MB|GB|KB|%|us)", "0", text)
        text = re.sub(r"(?<=[0-9])[iIl](?=[0-9])", "1", text)
        return text

    def process_image(
        self,
        image_path: Path,
        doc_id: str,
        rel_url: str,
        caption: str = "",
        use_llm_synthesis: bool = True,
    ) -> ImageAsset:
        t0 = time.perf_counter()
        tmp_ocr_path: Optional[Path] = None
        with Image.open(image_path) as img:
            w, h = img.size
            aspect = max(w / max(1, h), h / max(1, w))

            if aspect > self.max_aspect_ratio:
                return ImageAsset(
                    image_id=image_path.stem,
                    doc_id=doc_id,
                    file_path=str(image_path),
                    rel_url=rel_url,
                    width=w,
                    height=h,
                    route="filtered_aspect",
                    caption=caption,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )

            if w < self.min_width or h < self.min_height:
                return ImageAsset(
                    image_id=image_path.stem,
                    doc_id=doc_id,
                    file_path=str(image_path),
                    rel_url=rel_url,
                    width=w,
                    height=h,
                    route="filtered_small",
                    caption=caption,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )

            visual_feats = self._extract_visual_features(img)
            # Dark terminal screenshots: invert to black-on-white + 1.5x upscale for crisp PaddleOCR digit recognition
            if visual_feats["is_dark_terminal"]:
                inv = ImageOps.invert(img.convert("RGB"))
                up = inv.resize((int(w * 1.5), int(h * 1.5)), Image.Resampling.LANCZOS)
                tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                tf.close()
                tmp_ocr_path = Path(tf.name)
                up.save(tmp_ocr_path)

        ocr_engine = self._get_ocr()
        try:
            ocr_target = str(tmp_ocr_path) if tmp_ocr_path else str(image_path)
            eff_w = int(w * 1.5) if tmp_ocr_path else w
            eff_h = int(h * 1.5) if tmp_ocr_path else h
            ocr_raw, _ = ocr_engine(ocr_target)
        finally:
            if tmp_ocr_path and tmp_ocr_path.exists():
                tmp_ocr_path.unlink(missing_ok=True)

        sorted_text, spatial_boxes = self._sort_ocr_boxes(ocr_raw or [], eff_w, eff_h)
        sorted_text = self._sanitize_tech_ocr_text(sorted_text)
        for b in spatial_boxes:
            b["text"] = self._sanitize_tech_ocr_text(b["text"])
        clean_char_count = sum(len(b["text"].replace(" ", "")) for b in spatial_boxes)

        # Decision rule:
        # Dark terminal / log / code config screenshots OR high-density uniform text with low colorful chart ratio -> OCR route
        is_code_or_dense_text = (
            visual_feats["is_dark_terminal"]
            or (clean_char_count >= self.ocr_dense_char_threshold and visual_feats["colorful_pixel_ratio"] < 0.08)
        )

        if is_code_or_dense_text:
            return ImageAsset(
                image_id=image_path.stem,
                doc_id=doc_id,
                file_path=str(image_path),
                rel_url=rel_url,
                width=w,
                height=h,
                route="ocr_text",
                ocr_text=sorted_text,
                caption=caption,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        # Otherwise: Architecture diagram / Performance bar chart -> VLM / Spatial-Visual Chart Synthesis route
        if use_llm_synthesis:
            vlm_summary = self._synthesize_chart_semantics(image_path, caption, spatial_boxes, visual_feats)
        else:
            vlm_summary = f"图表结构化信息（{caption or image_path.stem}）：{sorted_text}"

        return ImageAsset(
            image_id=image_path.stem,
            doc_id=doc_id,
            file_path=str(image_path),
            rel_url=rel_url,
            width=w,
            height=h,
            route="vlm_chart",
            ocr_text=sorted_text,
            vlm_summary=vlm_summary,
            caption=caption,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
