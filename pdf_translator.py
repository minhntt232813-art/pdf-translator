"""Translate a PDF into any language with an AI model, keeping the original layout.

How it works:
  1. Read every text block on each page (position, font size, colour, bold/italic).
  2. Send the blocks to the model in batches and get one translation per block back.
  3. Erase only the original text (images, tables and drawings stay) and write the
     translation into the same box, shrinking the font when the translation is longer.

Usage:
  python pdf_translator.py input.pdf -t "Tiếng Việt"
  python pdf_translator.py input.pdf -t English -p gemini --pages 1-3 --bilingual
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import re
import statistics
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pymupdf

from providers import PRESETS, OutputTooLong, QuotaExhausted, TranslationError, make_provider

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a professional document translator.
You receive numbered text segments extracted from one PDF document, in reading order.
Translate every segment into {target}. Source language: {source}.

Rules:
- Return exactly one translation per id. Never merge, split, skip or reorder segments.
- Write natural, fluent {target} that a native reader would expect in this kind of document, and keep terminology consistent across segments.
- Keep numbers, units, URLs, email addresses, code, formulas, citation markers and product names unchanged.
- A segment may be a fragment (a heading, a table cell, part of a sentence that continues in the next segment). Translate it as a fragment; do not complete it.
- If a segment is already in {target}, or has nothing to translate, return it unchanged.
{note}
Reply with JSON only, in this shape: {{"translations": [{{"id": 0, "text": "..."}}]}}"""

ProgressFn = Callable[[int, int, str], None]


@dataclass
class Block:
    page: int
    rect: pymupdf.Rect
    text: str
    size: float
    color: str
    bold: bool
    italic: bool
    serif: bool
    align: str
    indent: float
    lines: int
    translation: str | None = None


# --------------------------------------------------------------------------- extract

_SANS_FONTS = ("sans", "helv", "arial", "verdana", "tahoma", "calibri", "segoe", "roboto", "inter", "lato", "gothic")
_SERIF_FONTS = ("serif", "times", "georgia", "garamond", "cambria", "minion", "palatino", "charis", "book", "tiro")


def _is_serif(font: str, flags: int) -> bool:
    font = font.lower()
    if any(name in font for name in _SANS_FONTS):
        return False
    if any(name in font for name in _SERIF_FONTS):
        return True
    return bool(flags & 4)


def _line_text(line: dict) -> str:
    return "".join(span["text"] for span in line["spans"]).strip()


def _split_line(line: dict) -> list[dict]:
    """Split a line where spans are far apart: table cells or columns sharing a baseline."""
    parts: list[list[dict]] = []
    current: list[dict] = []
    for span in line["spans"]:
        if not span["text"].strip():
            if current:
                current.append(span)
            continue
        if current:
            last = next(s for s in reversed(current) if s["text"].strip())
            if span["bbox"][0] - last["bbox"][2] > 1.5 * max(span["size"], last["size"]):
                parts.append(current)
                current = []
        current.append(span)
    if current:
        parts.append(current)
    result = []
    for spans in parts:
        bbox = pymupdf.Rect()
        for s in spans:
            bbox |= s["bbox"]
        result.append({"spans": spans, "bbox": tuple(bbox), "dir": line["dir"]})
    return result


def _is_bold(span: dict) -> bool:
    font = span["font"].lower()
    return bool(span["flags"] & 16) or "bold" in font or "black" in font


def _line_is_bold(line: dict) -> bool:
    chars = [(len(s["text"].strip()), _is_bold(s)) for s in line["spans"]]
    return sum(n for n, bold in chars if bold) > sum(n for n, _ in chars) / 2


def _starts_new_group(group: list[dict], line: dict) -> bool:
    """Does `line` start a new paragraph / cell, or continue the lines in `group`?"""
    prev = group[-1]
    p, c = prev["bbox"], line["bbox"]
    p_size = max(s["size"] for s in prev["spans"])
    c_size = max(s["size"] for s in line["spans"])
    size = max(p_size, c_size)
    if abs(c_size - p_size) > 0.15 * size or _line_is_bold(prev) != _line_is_bold(line):
        return True  # heading vs. body text
    if c[1] < p[3] - 0.5 * (p[3] - p[1]):
        return True  # side by side (table cells), not one below the other
    if c[0] > p[2] or c[2] < p[0]:
        return True  # no horizontal overlap: different column
    gap = c[1] - p[3]
    if len(group) >= 2:
        usual_gap = p[1] - group[-2]["bbox"][3]
        if gap > usual_gap + 0.4 * size:
            return True  # extra space between paragraphs
        if c[0] - min(ln["bbox"][0] for ln in group[1:]) > 0.8 * size:
            return True  # indented first line of the next paragraph
    elif gap > size:
        return True
    return False


def _join_lines(lines: list[str]) -> str:
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and line[:1].islower():
            out = out[:-1] + line  # re-join a word hyphenated across lines
        else:
            out += " " + line
    return out


def _detect_align(lines: list[dict], rect: pymupdf.Rect) -> tuple[str, float]:
    """Return (text-align, first-line indent)."""
    if len(lines) < 2:
        return "left", 0.0
    lefts = [ln["bbox"][0] - rect.x0 for ln in lines]
    rights = [rect.x1 - ln["bbox"][2] for ln in lines]
    centers = [(ln["bbox"][0] + ln["bbox"][2]) / 2 - (rect.x0 + rect.x1) / 2 for ln in lines]
    if max(lefts[1:]) - min(lefts[1:]) < 3:
        # Left edge is straight (apart from a first-line indent); if the right edge is
        # straight too, except the last line, the paragraph is justified.
        indent = lefts[0] - min(lefts[1:])
        align = "justify" if len(lines) > 2 and max(rights[:-1]) < 3 else "left"
        return align, round(indent, 1) if indent > 3 else 0.0
    if max(abs(c) for c in centers) < 3:
        return "center", 0.0
    if max(rights) - min(rights) < 3:
        return "right", 0.0
    return "left", 0.0


_MATH_FONT = re.compile(r"math|cmmi|cmsy|cmex|msam|msbm|symbol|stix|euler|rsfs", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]{2,}")


def _make_block(page_no: int, lines: list[dict]) -> Block | None:
    texts = [_line_text(ln) for ln in lines]
    text = _join_lines([t for t in texts if t])
    if not _WORD.search(text):
        return None  # page numbers, bare figures, symbols: nothing to translate

    spans = [s for ln in lines for s in ln["spans"] if s["text"].strip()]
    math_chars = sum(len(s["text"].strip()) for s in spans if _MATH_FONT.search(s["font"]))
    if math_chars > 0.5 * sum(len(s["text"].strip()) for s in spans):
        return None  # a displayed formula: leave it exactly as it is
    main = max(spans, key=lambda s: len(s["text"]))  # style of the longest span wins
    rect = pymupdf.Rect()
    for ln in lines:
        rect |= ln["bbox"]
    font = main["font"].lower()
    align, indent = _detect_align(lines, rect)
    return Block(
        page=page_no,
        rect=rect,
        text=text,
        size=round(statistics.median(s["size"] for s in spans), 1),
        color=f"#{main['color']:06x}",
        bold=_is_bold(main),
        italic=bool(main["flags"] & 2) or "italic" in font or "oblique" in font,
        serif=_is_serif(font, main["flags"]),
        align=align,
        indent=indent,
        lines=len(lines),
    )


def extract_blocks(page: pymupdf.Page, page_no: int) -> list[Block]:
    # PyMuPDF's own blocks are unreliable: some PDFs (LaTeX) give one block per line,
    # others put a heading and its paragraph, or a whole table row, in one block.
    # So regroup all lines into paragraphs / cells by their geometry and style.
    blocks: list[Block] = []
    group: list[dict] = []

    def flush() -> None:
        if group and (block := _make_block(page_no, group)):
            blocks.append(block)
        group.clear()

    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    for raw in data["blocks"]:
        if raw.get("type") != 0:
            continue
        if any(abs(ln["dir"][1]) > 0.01 for ln in raw["lines"]):
            flush()
            continue  # rotated / vertical text: leave it as is
        for line in (part for ln in raw["lines"] for part in _split_line(ln) if _line_text(part)):
            if group and _starts_new_group(group, line):
                flush()
            group.append(line)
    flush()
    return blocks


# --------------------------------------------------------------------------- translate


def _make_batches(blocks: list[Block], ids: list[int], max_chars: int) -> list[list[int]]:
    batches: list[list[int]] = []
    current: list[int] = []
    size = 0
    for i in ids:
        if current and size + len(blocks[i].text) > max_chars:
            batches.append(current)
            current, size = [], 0
        current.append(i)
        size += len(blocks[i].text)
    if current:
        batches.append(current)
    return batches


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{") :]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(raw[start : end + 1])


def quota_exhausted(exc: Exception) -> QuotaExhausted | None:
    """Turn a 429 that waiting won't fix (daily limit, no credit left) into a clear QuotaExhausted."""
    text = str(exc)
    lower = text.lower()
    daily = "per day" in lower or "perday" in lower
    if not daily and "insufficient_quota" not in lower:
        return None  # a per-minute limit: waiting a little is enough
    if not daily:
        return QuotaExhausted("Tài khoản API đã hết tiền hoặc hết hạn mức. Kiểm tra phần thanh toán (billing) của nhà cung cấp.")
    limit = re.search(r"limit: (\d+)", text)
    model = re.search(r"model: ([\w.\-]+)", text)
    details = ", ".join(filter(None, [
        f"tối đa {limit.group(1)} yêu cầu mỗi ngày" if limit else "",
        f"model {model.group(1)}" if model else "",
    ]))
    message = "Key miễn phí đã hết lượt dùng trong hôm nay" + (f" ({details})" if details else "") + "."
    wait = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?", text)
    if wait and (wait.group(1) or wait.group(2)):
        message += f" Dùng lại được sau khoảng {int(wait.group(1) or 0)} giờ {int(wait.group(2) or 0)} phút."
    message += " Muốn dịch tiếp ngay: đổi sang model khác (mỗi model có hạn mức riêng) hoặc bật thanh toán cho key."
    return QuotaExhausted(message)


def _complete(provider, system: str, payload: str) -> str:
    """Call the model, waiting longer on rate limits: free tiers allow only a few requests per minute."""
    for attempt in range(5):
        try:
            return provider.complete(system, payload, RESPONSE_SCHEMA)
        except Exception as exc:  # RateLimitError from either SDK
            if type(exc).__name__ != "RateLimitError":
                raise
            if quota := quota_exhausted(exc):
                raise quota from exc  # out of quota for today: retrying only wastes time
            if attempt == 4:
                raise
            time.sleep(15 * (attempt + 1))
    raise AssertionError("unreachable")


# Translations already received are kept here, so running the same file again (e.g. the next day,
# after a free key ran out) only sends the paragraphs that are still missing.
CACHE_FILE = Path.home() / ".dichpdf" / "translations.json"
_CACHE_MAX = 50000


def _cache_key(model: str, target: str, note: str, text: str) -> str:
    return hashlib.sha1(f"{model}\n{target}\n{note}\n{text}".encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, str]:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict[str, str]) -> None:
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        if len(cache) > _CACHE_MAX:
            for key in list(cache)[: len(cache) - _CACHE_MAX]:
                del cache[key]
        tmp = CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE_FILE)
    except OSError:
        pass  # the cache only saves requests; never fail a translation over it


def _translate_batch(provider, system: str, blocks: list[Block], ids: list[int], attempts: int = 3) -> dict[int, str]:
    """Translate the blocks at `ids`; returns {id: translation}. Missing ids are retried."""
    result: dict[int, str] = {}
    pending = list(ids)
    for _ in range(attempts):
        if not pending:
            break
        payload = json.dumps([{"id": i, "text": blocks[i].text} for i in pending], ensure_ascii=False)
        try:
            data = _parse_json(_complete(provider, system, payload))
        except OutputTooLong:
            if len(pending) == 1:
                raise
            half = len(pending) // 2
            result |= _translate_batch(provider, system, blocks, pending[:half], attempts)
            result |= _translate_batch(provider, system, blocks, pending[half:], attempts)
            return result
        except (json.JSONDecodeError, ValueError):
            continue
        for item in data.get("translations", []):
            if isinstance(item, dict) and item.get("id") in pending and isinstance(item.get("text"), str):
                result[item["id"]] = item["text"]
        pending = [i for i in pending if i not in result]
    return result


def translate_blocks(
    blocks: list[Block],
    provider,
    target: str,
    source: str = "auto",
    note: str = "",
    batch_chars: int = 4000,
    workers: int = 4,
    progress: ProgressFn | None = None,
) -> list[str]:
    """Fill in Block.translation for every block. Returns warnings."""
    system = SYSTEM_PROMPT.format(
        target=target,
        source="detect it automatically" if source.lower() in ("", "auto", "tự động") else source,
        note=f"- Extra instructions from the user: {note.strip()}" if note.strip() else "",
    )
    warnings: list[str] = []
    cache = _load_cache()
    keys = [_cache_key(getattr(provider, "model", ""), target, note.strip(), b.text) for b in blocks]
    todo = []
    for i, block in enumerate(blocks):
        if keys[i] in cache:
            block.translation = cache[keys[i]]
        else:
            todo.append(i)
    if len(todo) < len(blocks):
        warnings.append(f"Dùng lại {len(blocks) - len(todo)} đoạn đã dịch ở lần trước (không tốn lượt).")

    batches = _make_batches(blocks, todo, batch_chars)
    if progress:
        progress(0, len(batches), "Đang dịch")

    def apply(ids: list[int], translated: dict[int, str]) -> None:
        for i in ids:
            if i in translated:
                blocks[i].translation = translated[i]
                cache[keys[i]] = translated[i]
        missing = [i for i in ids if i not in translated]
        if missing and len(missing) < len(ids):
            warnings.append(f"Trang {blocks[missing[0]].page + 1}: {len(missing)} đoạn không dịch được, giữ nguyên.")
        _save_cache(cache)

    out_of_quota: QuotaExhausted | None = None
    handled = set()
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = {pool.submit(_translate_batch, provider, system, blocks, ids): ids for ids in batches}
        for future in as_completed(futures):
            ids = futures[future]
            handled.add(future)
            try:
                apply(ids, future.result())
            except TranslationError as exc:
                warnings.append(f"Trang {blocks[ids[0]].page + 1}: {exc} Giữ nguyên bản gốc.")
            except QuotaExhausted as exc:
                out_of_quota = exc
                break  # stop sending: every further request would be refused too
            if progress:
                progress(len(handled), len(batches), "Đang dịch")
    finally:
        # On an API error (bad key, no network), no quota left or Ctrl+C, don't send the remaining batches.
        pool.shutdown(wait=out_of_quota is not None, cancel_futures=True)

    if out_of_quota:
        # Keep whatever finished while we were stopping.
        for future, ids in futures.items():
            if future not in handled and future.done() and not future.cancelled() and future.exception() is None:
                apply(ids, future.result())
        done = sum(b.translation is not None for b in blocks)
        if done == 0:
            raise out_of_quota
        warnings.insert(0, f"{out_of_quota} Đã dịch {done}/{len(blocks)} đoạn, phần còn lại tạm giữ nguyên bản gốc. "
                           "Phần đã dịch được lưu lại: lần sau bấm Dịch file này sẽ chỉ dịch tiếp phần còn thiếu.")
    return warnings


# --------------------------------------------------------------------------- render


def _is_rtl(text: str) -> bool:
    strong = [unicodedata.bidirectional(ch) for ch in text if unicodedata.bidirectional(ch) in ("L", "R", "AL")]
    return bool(strong) and sum(d != "L" for d in strong) / len(strong) > 0.3


def _block_html(block: Block) -> str:
    text = block.translation or ""
    rtl = _is_rtl(text)
    align = block.align
    if rtl and align == "left":
        align = "right"
    style = [
        f"font-size:{block.size}px",
        f"color:{block.color}",
        f"font-family:{'serif' if block.serif else 'sans-serif'}",
        f"text-align:{align}",
        "line-height:1.2",
        "margin:0",
        "padding:0",
    ]
    if block.bold:
        style.append("font-weight:bold")
    if block.italic:
        style.append("font-style:italic")
    if block.indent:
        style.append(f"text-indent:{block.indent}px")
    direction = ' dir="rtl"' if rtl else ""
    return f'<p{direction} style="{";".join(style)}">{html.escape(text)}</p>'


_MEASURE_FONTS = (pymupdf.Font("helv"), pymupdf.Font("cjk"))


def _text_width(text: str, size: float, bold: bool) -> float:
    """Rough rendered width of `text` on one line (only used to decide how far to widen a box)."""
    width = 0.0
    for ch in text:
        font = next((f for f in _MEASURE_FONTS if f.has_glyph(ord(ch))), None)
        width += font.glyph_advance(ord(ch)) if font else 0.55
    return width * size * (1.1 if bold else 1.05)


def _page_obstacles(page: pymupdf.Page) -> list[tuple[float, float, float, float]]:
    """Everything a translated box must not grow into: words, images, lines and box edges."""
    obstacles = [tuple(w[:4]) for w in page.get_text("words")]
    obstacles += [tuple(info["bbox"]) for info in page.get_image_info()]
    items = [item for path in page.get_drawings() for item in path["items"]]
    if len(items) < 5000:  # skip very busy vector art (maps, charts)
        for item in items:
            if item[0] == "l":
                p, q = item[1], item[2]
                obstacles.append((min(p.x, q.x), min(p.y, q.y), max(p.x, q.x), max(p.y, q.y)))
            elif item[0] in ("re", "qu"):
                r = item[1] if item[0] == "re" else item[1].rect
                obstacles += [(r.x0, r.y0, r.x0, r.y1), (r.x1, r.y0, r.x1, r.y1),
                              (r.x0, r.y0, r.x1, r.y0), (r.x0, r.y1, r.x1, r.y1)]
    return obstacles


def _fit_rect(block: Block, obstacles: list, page_rect: pymupdf.Rect, margin: float, column_right: float | None) -> pymupdf.Rect:
    """Grow the block's box into free space so a longer translation needs less shrinking."""
    r = block.rect
    x0, y0, x1, y1 = r.x0, r.y0, r.x1, r.y1
    others = [o for o in obstacles if not (x0 <= (o[0] + o[2]) / 2 <= x1 and y0 <= (o[1] + o[3]) / 2 <= y1)]

    if block.lines == 1:
        needed = _text_width(block.translation or "", block.size, block.bold) - r.width
        if needed > 0:
            left, right = page_rect.x0 + margin, page_rect.x1 - margin
            for o in others:
                if o[3] > y0 + 1 and o[1] < y1 - 1:  # same text row
                    if o[0] >= x1 - 1:
                        right = min(right, o[0] - 2)
                    if o[2] <= x0 + 1:
                        left = max(left, o[2] + 2)
            if column_right:
                right = min(right, column_right)
            left, right = min(left, x0), max(right, x1)
            center = (x0 + x1) / 2
            centred = abs(center - page_rect.width / 2) < 3 or any(
                abs((o[0] + o[2]) / 2 - center) < 3 and o[2] - o[0] > r.width and 0 < y0 - o[3] < 3 * block.size
                for o in others  # e.g. a caption centred under a figure
            )
            if centred:
                grow = min(needed / 2, x0 - left, right - x1)
                x0, x1 = x0 - grow, x1 + grow
                block.align = "center"
            else:
                x1 = min(right, x1 + needed)

    bottom = page_rect.y1 - margin
    for o in others:
        if o[2] > x0 + 1 and o[0] < x1 - 1 and o[1] >= y1 - 1:
            bottom = min(bottom, o[1])
    room = bottom - y1 - block.size * 0.4
    y1 += max(0.0, min(room, max(r.height * 0.5, block.size * 1.5)))
    return pymupdf.Rect(x0, y0, x1, y1)


def render_page(page: pymupdf.Page, blocks: list[Block]) -> None:
    todo = [b for b in blocks if b.translation and b.translation.strip() != b.text.strip()]
    if not todo:
        return

    # Plan the boxes before erasing anything: the original words are the obstacles.
    obstacles = _page_obstacles(page)
    margin = max(18.0, min(b.rect.x0 for b in blocks))
    rects = []
    for block in todo:
        # A heading lines up with the paragraphs under it: don't let it grow past their column.
        peers = [b.rect.x1 for b in blocks if b.lines > 1 and abs(b.rect.x0 - block.rect.x0) < 5]
        rect = _fit_rect(block, obstacles, page.rect, margin, max(peers) if peers else None)
        obstacles.append(tuple(rect))  # later blocks must not grow into this one
        rects.append(rect)

    for block in todo:
        page.add_redact_annot(block.rect, fill=False)
    # Remove only the text: keep images and vector graphics untouched.
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
    )
    _draw_overlay(page, [(rect, _block_html(block)) for block, rect in zip(todo, rects)])


_STORY_CSS = "body {margin:1px;}"


def _draw_overlay(page: pymupdf.Page, items: list[tuple[pymupdf.Rect, str]]) -> None:
    """Draw every translated box onto one overlay page, then stamp it onto `page` once.

    Same result as calling page.insert_htmlbox() per box (shrink-to-fit, fallback fonts),
    but insert_htmlbox re-scans the page's resources on every call, which gets very slow
    on pages with hundreds of text blocks.
    """
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    device = writer.begin_page(page.rect)
    for rect, html_text in items:
        box = pymupdf.Rect(0, 0, rect.width, rect.height)
        if box.is_empty:
            continue
        # How much bigger the box would need to be for the text to fit = how much to shrink the text.
        fit = pymupdf.Story(html_text, user_css=_STORY_CSS).fit_scale(
            box, scale_min=1, scale_max=None, flags=pymupdf.mupdf.FZ_PLACE_STORY_FLAG_NO_OVERFLOW
        )
        if not fit.big_enough:
            continue
        scale = 1 / fit.parameter
        story = pymupdf.Story(html_text, user_css=_STORY_CSS)
        story.place(fit.rect)
        story.draw(device, pymupdf.Matrix(scale, 0, 0, scale, rect.x0, rect.y0))
    writer.end_page()
    writer.close()
    page.show_pdf_page(page.rect, pymupdf.open("pdf", buffer.getvalue()), 0)


def side_by_side(original: pymupdf.Document, translated: pymupdf.Document, pages: list[int]) -> pymupdf.Document:
    out = pymupdf.open()
    for out_no, pno in enumerate(pages):
        r = original[pno].rect
        page = out.new_page(width=r.width * 2, height=r.height)
        page.show_pdf_page(pymupdf.Rect(0, 0, r.width, r.height), original, pno)
        page.show_pdf_page(pymupdf.Rect(r.width, 0, r.width * 2, r.height), translated, out_no)
    return out


# --------------------------------------------------------------------------- pipeline


def parse_pages(spec: str | None, page_count: int) -> list[int]:
    """'1-3,5' -> [0, 1, 2, 4] (0-based). Empty means all pages."""
    if not spec or not spec.strip():
        return list(range(page_count))
    pages: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a or 1), int(b or page_count)
        else:
            start = end = int(part)
        pages.update(p - 1 for p in range(start, end + 1) if 1 <= p <= page_count)
    if not pages:
        raise ValueError(f"Không có trang hợp lệ trong '{spec}' (tài liệu có {page_count} trang).")
    return sorted(pages)


def translate_pdf(
    input_path: str | Path,
    output_path: str | Path,
    provider,
    target: str,
    source: str = "auto",
    pages: str | None = None,
    note: str = "",
    bilingual: bool = False,
    batch_chars: int = 4000,
    workers: int = 4,
    progress: ProgressFn | None = None,
) -> list[str]:
    """Translate `input_path` into `target` and save to `output_path`. Returns warnings."""
    doc = pymupdf.open(input_path)
    if doc.needs_pass:
        raise ValueError("PDF có mật khẩu, hãy mở khoá trước khi dịch.")
    page_list = parse_pages(pages, doc.page_count)
    warnings: list[str] = []

    blocks: list[Block] = []
    for pno in page_list:
        page_blocks = extract_blocks(doc[pno], pno)
        if not page_blocks and doc[pno].get_images():
            warnings.append(f"Trang {pno + 1} không có lớp chữ (có thể là bản scan) nên được giữ nguyên.")
        blocks.extend(page_blocks)
    if not blocks:
        raise ValueError("Không tìm thấy chữ để dịch. PDF có thể là ảnh scan (cần OCR trước).")

    warnings += translate_blocks(blocks, provider, target, source, note, batch_chars, workers, progress)

    by_page: dict[int, list[Block]] = {}
    for block in blocks:
        by_page.setdefault(block.page, []).append(block)
    for done, pno in enumerate(page_list, 1):
        render_page(doc[pno], by_page.get(pno, []))
        if progress:
            progress(done, len(page_list), "Đang tạo PDF")

    if len(page_list) < doc.page_count:
        doc.select(page_list)
    if bilingual:
        original = pymupdf.open(input_path)
        out = side_by_side(original, doc, page_list)
        _save_compact(out, output_path)
        original.close()
    else:
        _save_compact(doc, output_path)
    doc.close()
    return warnings


def _save_compact(doc: pymupdf.Document, path: str | Path) -> None:
    # Each page's overlay embeds its own copy of the fonts: keep only the glyphs used
    # and merge the duplicates, otherwise a 1 MB paper can come out at 30+ MB.
    try:
        doc.subset_fonts()
    except Exception:
        pass  # an unusual font can't be subset; the file is just bigger
    doc.save(path, garbage=4, deflate=True)


def friendly_error(exc: Exception) -> str:
    """Turn SDK exceptions (Anthropic or OpenAI) into a short Vietnamese message."""
    kind = type(exc).__name__
    messages = {
        "AuthenticationError": "API key không hợp lệ hoặc đã hết hạn.",
        "PermissionDeniedError": "API key không có quyền dùng model này.",
        "NotFoundError": "Không tìm thấy model. Kiểm tra lại tên model.",
        "RateLimitError": "Gửi quá nhanh so với giới hạn của key. Đợi 1-2 phút rồi thử lại, hoặc giảm số yêu cầu song song.",
        "APIConnectionError": "Không kết nối được tới server (kiểm tra mạng, hoặc Ollama đã chạy chưa).",
        "APITimeoutError": "Server phản hồi quá lâu. Thử lại hoặc giảm --batch-chars.",
    }
    if kind == "RateLimitError" and (quota := quota_exhausted(exc)):
        return str(quota)
    detail = getattr(exc, "message", None) or str(exc)
    if kind == "BadRequestError" and "api key" in detail.lower():
        kind = "AuthenticationError"  # Gemini reports a bad key as 400, not 401
    return f"{messages[kind]} ({detail})" if kind in messages else detail


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file into os.environ (existing variables win)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(Path(__file__).with_name(".env"))

    parser = argparse.ArgumentParser(description="Dịch PDF sang bất kỳ ngôn ngữ nào bằng AI, giữ nguyên bố cục.")
    parser.add_argument("input", help="File PDF cần dịch")
    parser.add_argument("-t", "--target", required=True, help='Ngôn ngữ đích, ví dụ "Tiếng Việt", English, 日本語')
    parser.add_argument("-o", "--output", help="File PDF kết quả (mặc định: <tên>_<ngôn ngữ>.pdf)")
    parser.add_argument("-s", "--source", default="auto", help="Ngôn ngữ nguồn (mặc định: tự nhận diện)")
    parser.add_argument("-p", "--provider", default="claude", choices=list(PRESETS), help="Nhà cung cấp AI")
    parser.add_argument("-m", "--model", help="Tên model (mặc định theo provider)")
    parser.add_argument("--api-key", help="API key (mặc định đọc từ biến môi trường hoặc file .env)")
    parser.add_argument("--base-url", help="URL server OpenAI-compatible (cho provider custom)")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help="Mức suy nghĩ (chỉ Claude)")
    parser.add_argument("--pages", help='Chỉ dịch một số trang, ví dụ "1-3,5"')
    parser.add_argument("--bilingual", action="store_true", help="Xuất song ngữ: bản gốc bên trái, bản dịch bên phải")
    parser.add_argument("--note", default="", help="Hướng dẫn thêm cho model (thuật ngữ, giọng văn, ...)")
    parser.add_argument("--workers", type=int, default=4, help="Số yêu cầu gửi song song (mặc định 4)")
    parser.add_argument("--batch-chars", type=int, help="Số ký tự mỗi lần gửi (mặc định theo provider)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Không tìm thấy file: {input_path}", file=sys.stderr)
        return 1
    safe_target = "".join(ch for ch in args.target if ch.isalnum()) or "translated"
    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_{safe_target}.pdf")

    try:
        provider = make_provider(args.provider, args.model, args.api_key, args.base_url, args.effort)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    def show(done: int, total: int, label: str) -> None:
        print(f"\r{label}: {done}/{total}", end="" if done < total else "\n", flush=True)

    print(f"Dịch {input_path.name} -> {args.target} bằng {args.provider} ({provider.model})")
    try:
        warnings = translate_pdf(
            input_path,
            output_path,
            provider,
            target=args.target,
            source=args.source,
            pages=args.pages,
            note=args.note,
            bilingual=args.bilingual,
            batch_chars=args.batch_chars or PRESETS[args.provider].batch_chars,
            workers=args.workers,
            progress=show,
        )
    except Exception as exc:  # show a readable message instead of a traceback
        print(f"\nLỗi: {friendly_error(exc)}", file=sys.stderr)
        return 1
    for warning in warnings:
        print(f"Cảnh báo: {warning}")
    print(f"Xong: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
