"""Render docs/09-numbers-card.md into a mobile-friendly .docx.

Why: the markdown card is the single source of truth for every number in the
resume, but markdown renders as raw text on a phone. This produces the same
content as a Word file with explicit East Asian fonts, so it opens correctly in
WPS / Word mobile / WeChat preview.

  python -m scripts.build_numbers_docx
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "09-numbers-card.md"
OUT = ROOT / "docs" / "09-numbers-card.docx"
FONT = "微软雅黑"


def set_cjk(run) -> None:
    run.font.name = FONT
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), FONT)


def text_of(cell: str) -> str:
    """Strip markdown emphasis/code markers; keep the text itself."""
    s = cell.strip().replace("`", "")
    s = s.replace("**", "").replace("__", "")
    return s.strip("*").strip()


def main() -> None:
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = FONT
    style.font.size = Pt(10)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            r = p.add_run(line[2:].strip())
            r.bold = True
            r.font.size = Pt(18)
            set_cjk(r)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("## "):
            p = doc.add_paragraph()
            r = p.add_run(line[3:].strip())
            r.bold = True
            r.font.size = Pt(14)
            r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
            set_cjk(r)
            p.space_before = Pt(12)
        elif line.startswith("> "):
            p = doc.add_paragraph()
            r = p.add_run(line[2:].strip())
            r.italic = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
            set_cjk(r)
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            rows = []
            for b in block:
                cells = [c for c in b.strip().strip("|").split("|")]
                if all(re.fullmatch(r"\s*:?-{2,}:?\s*", c) for c in cells):
                    continue
                rows.append([text_of(c) for c in cells])
            if rows:
                ncol = max(len(r) for r in rows)
                tbl = doc.add_table(rows=len(rows), cols=ncol)
                tbl.style = "Table Grid"
                for ri, row in enumerate(rows):
                    for ci in range(ncol):
                        cell = tbl.cell(ri, ci)
                        cell.text = ""
                        run = cell.paragraphs[0].add_run(row[ci] if ci < len(row) else "")
                        run.font.size = Pt(8)
                        run.bold = ri == 0
                        set_cjk(run)
            continue
        elif line.startswith(("- ", "* ")):
            p = doc.add_paragraph(style="List Bullet")
            r = p.add_run(line[2:].strip().replace("**", "").replace("`", ""))
            set_cjk(r)
        elif re.match(r"^\d+\.\s", line):
            p = doc.add_paragraph(style="List Number")
            r = p.add_run(re.sub(r"^\d+\.\s", "", line).replace("**", "").replace("`", ""))
            set_cjk(r)
        else:
            p = doc.add_paragraph()
            r = p.add_run(line.replace("**", "").replace("`", ""))
            set_cjk(r)
        i += 1

    doc.save(OUT)
    size = OUT.stat().st_size / 1024
    print(f"[write] {OUT}  ({size:.1f} KB)")
    check = Document(OUT)
    print(f"  paragraphs={len(check.paragraphs)} tables={len(check.tables)}")


if __name__ == "__main__":
    main()
