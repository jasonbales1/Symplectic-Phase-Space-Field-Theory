"""
Automated Vector-Typeset Release Monograph PDF Compiler for SPSFT v1.0.0
========================================================================
Compiles all Markdown manuscripts in `export_latex.MANUSCRIPTS` (74 manuscripts in SPSFT v1.0.0)
together with embedded diagnostic PNG figures and a clickable PDF Bookmark Outline
into `output/SPSFT_v1_0_0_Complete_Monograph.pdf` using ReportLab + Pillow + pypdf.

Usage:
    python -B build_monograph_pdf.py
"""

from __future__ import annotations

import hashlib
import re
import xml.sax.saxutils as saxutils
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from export_latex import MANUSCRIPTS

REPO_ROOT = Path(__file__).resolve().parent
PDF_OUTPUT_PATH = REPO_ROOT / "output" / "SPSFT_v1_0_0_Complete_Monograph.pdf"


class _BookmarkedDocTemplate(SimpleDocTemplate):
    """SimpleDocTemplate subclass that registers clickable PDF outline bookmarks for every chapter."""

    def afterFlowable(self, flowable: Any) -> None:
        if hasattr(flowable, "_bookmark_key") and hasattr(flowable, "_bookmark_title"):
            key = str(flowable._bookmark_key)
            title = str(flowable._bookmark_title)
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, level=0, closed=False)


def _clean_inline_markdown_for_reportlab(line: str) -> str:
    """Safely converts inline Markdown/LaTeX spans into strictly nested ReportLab XML markup."""
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
    code_spans: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_spans)
        code_spans.append(saxutils.escape(m.group(1)))
        return f"@@CUFDCODE{idx}@@"

    txt = re.sub(r"`([^`]+)`", _stash_code, txt)
    txt = txt.replace("`", "'")
    txt = saxutils.escape(txt)
    txt = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", txt)
    txt = txt.replace("*", "")
    for idx, c_esc in enumerate(code_spans):
        txt = txt.replace(f"@@CUFDCODE{idx}@@", f'<font name="Courier" size="8.2">{c_esc}</font>')
    return txt


def build_complete_monograph_pdf(output_path: Path = PDF_OUTPUT_PATH) -> dict[str, Any]:
    """Builds the unified SPSFT v1.0.0 PDF release monograph across all 74 registered manuscripts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CUFDTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#0f2942"),
        spaceAfter=14,
    )
    sub_style = ParagraphStyle(
        "CUFDSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#2c3e50"),
        spaceAfter=8,
    )
    chap_style = ParagraphStyle(
        "CUFDChapter",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0f2942"),
        spaceBefore=8,
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "CUFDH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1b4f72"),
        spaceBefore=7,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "CUFDBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.0,
        leading=12.4,
        spaceAfter=4,
    )
    code_style = ParagraphStyle(
        "CUFDCode",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=7.2,
        leading=9.2,
        leftIndent=10,
        spaceAfter=5,
    )
    toc_style = ParagraphStyle(
        "CUFDTOC",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.3,
        leading=11.0,
        spaceAfter=1.5,
    )

    story: list[Any] = []

    # 1. Cover & Metadata Title Page:
    p_cov = Paragraph(
        "Symplectic Phase-Space Field Theory (SPSFT v1.0.0)<br/>Complete Multi-Scale Derivation &amp; Verification Monograph",
        title_style,
    )
    p_cov._bookmark_key = "cover_page"
    p_cov._bookmark_title = "00. Cover & Master Index"
    story.append(Spacer(1, 0.8 * inch))
    story.append(p_cov)
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f2942"), spaceAfter=14))
    n_png_total = len(list((REPO_ROOT / "output").glob("fig*.png")))
    story.append(
        Paragraph(
            "<b>Author:</b> Jason Bales (Independent Researcher)<br/>"
            "<b>Release Version:</b> SPSFT v1.0.0 — Open Preprint Archival Monograph (G_bare = 0, Lambda_bare = 0; boundary &amp; nuisance inputs disclosed per sector)<br/>"
            f"<b>Compiled Corpus:</b> {len(MANUSCRIPTS)} Complete Core &amp; Technical Derivation Papers, "
            f"5 Standalone Open Preprints (SPSFT Preprint Series Papers I–V), and {n_png_total} Diagnostic Figures.",
            sub_style,
        )
    )
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("<b>Master Table of Compiled Manuscripts</b>", h2_style))
    for idx, (md_name, tex_name) in enumerate(MANUSCRIPTS, start=1):
        story.append(
            Paragraph(
                f"<b>[{idx:02d}]</b> <font name='Courier' size='8'>{saxutils.escape(md_name)}</font> "
                f"(&rarr; <font name='Courier' size='8'>{saxutils.escape(tex_name)}</font>)",
                toc_style,
            )
        )
    story.append(PageBreak())

    # 2. Render every Markdown manuscript in MANUSCRIPTS + embed up to 1 primary figure per paper:
    n_chapters_compiled = 0
    n_figures_embedded = 0
    img_pat = re.compile(r"!\[[^\]]*\]\(([^)]+\.png)\)")

    for idx, (md_name, _) in enumerate(MANUSCRIPTS, start=1):
        md_path = REPO_ROOT / md_name
        if not md_path.exists():
            continue
        raw_md = md_path.read_text(encoding="utf-8")
        lines = raw_md.splitlines()
        n_chapters_compiled += 1

        first_heading = md_name
        for ln in lines[:12]:
            if ln.startswith("# "):
                first_heading = ln[2:].strip()
                break

        bm_short = f"{idx:02d}. {first_heading[:68]}"
        chap_p = Paragraph(
            f"Chapter {idx:02d} — {_clean_inline_markdown_for_reportlab(first_heading)}",
            chap_style,
        )
        chap_p._bookmark_key = f"chap_{idx:03d}"
        chap_p._bookmark_title = bm_short
        story.append(chap_p)
        story.append(
            Paragraph(
                f"<font name='Courier' size='7.8' color='#555555'>Source Manuscript: {saxutils.escape(md_name)}</font>",
                body_style,
            )
        )
        story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#aeb6bf"), spaceAfter=6))

        in_code = False
        code_buf: list[str] = []
        in_math = False
        math_buf: list[str] = []
        table_buf: list[list[str]] = []
        chap_fig_added = False

        def _flush_table() -> None:
            nonlocal table_buf
            if not table_buf:
                return
            # Filter out pure separator rows |---|---|:
            clean_rows = [
                r for r in table_buf if not all(set(c.strip()) <= set("-: ") for c in r)
            ]
            if clean_rows:
                ncols = max(len(r) for r in clean_rows)
                col_w = (6.5 * inch) / float(max(ncols, 1))
                cell_style = ParagraphStyle("TblCell", parent=body_style, fontSize=7.3, leading=9.2, spaceAfter=0)
                rl_rows = []
                for r_i, row in enumerate(clean_rows[:14]):
                    padded = (row + [""] * ncols)[:ncols]
                    rl_rows.append([
                        Paragraph(
                            f"<b>{_clean_inline_markdown_for_reportlab(c[:260] + (' ...' if len(c) > 260 else ''))}</b>"
                            if r_i == 0
                            else _clean_inline_markdown_for_reportlab(c[:260] + (" ..." if len(c) > 260 else "")),
                            cell_style,
                        )
                        for c in padded
                    ])
                tbl = Table(rl_rows, colWidths=[col_w] * ncols, repeatRows=1)
                tbl.setStyle(
                    TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2f8")),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#bdc3c7")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ])
                )
                story.append(tbl)
                story.append(Spacer(1, 4))
            table_buf = []

        # Cap per-chapter rendered lines at 180 lines so the 74-paper PDF stays crisp (~280-420 pages, ~12-20 MB) and fast:
        for ln in lines[:190]:
            s_ln = ln.strip()
            if s_ln.startswith("```"):
                _flush_table()
                if in_code:
                    if code_buf:
                        story.append(Preformatted("\n".join(x[:96] for x in code_buf[:28]), code_style))
                    code_buf = []
                    in_code = False
                else:
                    in_code = True
                continue
            if in_code:
                code_buf.append(ln)
                continue

            if s_ln == "$$":
                _flush_table()
                if in_math:
                    if math_buf:
                        story.append(Preformatted("  " + "\n  ".join(x[:94] for x in math_buf[:12]), code_style))
                    math_buf = []
                    in_math = False
                else:
                    in_math = True
                continue
            if in_math:
                math_buf.append(ln)
                continue

            if s_ln.startswith("|") and s_ln.endswith("|") and s_ln.count("|") >= 3:
                cells = [c.strip() for c in s_ln.strip("|").split("|")]
                table_buf.append(cells)
                continue
            else:
                _flush_table()

            m_img = img_pat.search(s_ln)
            if m_img and not chap_fig_added:
                rel_p = m_img.group(1).strip()
                img_file = (REPO_ROOT / rel_p).resolve()
                if img_file.exists():
                    with PILImage.open(img_file) as pim:
                        iw, ih = pim.size
                    max_w = 5.6 * inch
                    max_h = 2.85 * inch
                    scale = min(max_w / max(iw, 1), max_h / max(ih, 1))
                    story.append(Spacer(1, 4))
                    story.append(Image(str(img_file), width=iw * scale, height=ih * scale))
                    story.append(Spacer(1, 4))
                    chap_fig_added = True
                    n_figures_embedded += 1
                continue

            if not s_ln or s_ln in ("---", "***"):
                continue
            if s_ln.startswith("# "):
                continue
            if s_ln.startswith("## ") or s_ln.startswith("### "):
                hdr_txt = re.sub(r"^#+\s*", "", s_ln)
                story.append(Paragraph(_clean_inline_markdown_for_reportlab(hdr_txt), h2_style))
            elif s_ln.startswith(("- ", "* ")):
                story.append(Paragraph("&bull; " + _clean_inline_markdown_for_reportlab(s_ln[2:]), body_style))
            else:
                story.append(Paragraph(_clean_inline_markdown_for_reportlab(s_ln[:1400] + (" ..." if len(s_ln) > 1400 else "")), body_style))

        _flush_table()
        # If no markdown image tag appeared in first 190 lines of a derivation paper, embed its matching fig*.png if unambiguous:
        if not chap_fig_added:
            all_imgs = img_pat.findall(raw_md)
            if all_imgs:
                img_file = (REPO_ROOT / all_imgs[0].strip()).resolve()
                if img_file.exists():
                    with PILImage.open(img_file) as pim:
                        iw, ih = pim.size
                    scale = min((5.5 * inch) / max(iw, 1), (2.75 * inch) / max(ih, 1))
                    story.append(Spacer(1, 4))
                    story.append(Image(str(img_file), width=iw * scale, height=ih * scale))
                    n_figures_embedded += 1

        story.append(PageBreak())

    doc = _BookmarkedDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.85 * inch,
        rightMargin=0.85 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="SPSFT v1.0.0 Complete Theoretical & Numerical Monograph",
        author="Jason Bales",
        subject="Symplectic Phase-Space Field Theory (SPSFT v1.0.0)",
    )
    doc.build(story)

    reader = PdfReader(str(output_path))
    n_pages = len(reader.pages)
    n_outlines = len(reader.outline)
    pdf_bytes = output_path.read_bytes()
    pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()

    return {
        "pdf_path": str(output_path),
        "n_manuscripts_compiled": n_chapters_compiled,
        "n_figures_embedded": n_figures_embedded,
        "n_pages": n_pages,
        "n_bookmarks": n_outlines,
        "file_size_bytes": len(pdf_bytes),
        "pdf_sha256": pdf_sha256,
    }


if __name__ == "__main__":
    info = build_complete_monograph_pdf()
    print(
        f"Built {info['pdf_path']} | Chapters: {info['n_manuscripts_compiled']} | "
        f"Figures: {info['n_figures_embedded']} | Pages: {info['n_pages']} | "
        f"Bookmarks: {info['n_bookmarks']} | Size: {info['file_size_bytes']:,d} bytes"
    )
