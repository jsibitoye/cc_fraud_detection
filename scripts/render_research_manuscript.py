"""Render the research manuscript source and its scientific figures to a paginated PDF."""

from argparse import ArgumentParser
from html import escape
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


INK = colors.HexColor("#212C3D")
ACCENT = colors.HexColor("#185C64")
QUIET = colors.HexColor("#526177")
LIGHT = colors.HexColor("#E8EFF1")


def styles() -> dict:
    body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=11, leading=15, textColor=INK, spaceAfter=8)
    return {
        "body": body,
        "title": ParagraphStyle("Title", parent=body, fontName="Helvetica-Bold", fontSize=25, leading=29,
                                textColor=INK, spaceAfter=12, keepWithNext=True),
        "heading": ParagraphStyle("Heading", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=17,
                                  textColor=ACCENT, spaceBefore=10, spaceAfter=6, keepWithNext=True),
        "caption": ParagraphStyle("Caption", parent=body, fontName="Helvetica", fontSize=8.5, leading=11.5,
                                  textColor=QUIET, spaceAfter=10),
        "table": ParagraphStyle("Table", parent=body, fontName="Helvetica", fontSize=8.5, leading=11.5,
                                spaceAfter=0),
        "table_header": ParagraphStyle("TableHeader", parent=body, fontName="Helvetica-Bold", fontSize=8.5,
                                       leading=11.5, spaceAfter=0),
    }


def inline(text: str) -> str:
    encoded = escape(" ".join(text.split()), quote=False)
    encoded = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", encoded)
    encoded = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", encoded)

    def link(match):
        label, url = match.groups()
        return f'<link href="{escape(url, quote=True).replace("&amp;amp;", "&amp;")}" color="#185C64">{label}</link>' \
            if url.startswith("https://") else label

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, encoded)


def table(block: str, format_styles: dict, width: float) -> Table:
    source_rows = [line.strip().strip("|").split("|") for line in block.splitlines()]
    cells = [source_rows[0], *source_rows[2:]]
    cols = len(cells[0])
    if cols < 2 or any(len(row) != cols for row in cells):
        raise ValueError("Manuscript table rows do not match their header")
    display = [[Paragraph(inline(text), format_styles["table_header" if index == 0 else "table"]) for text in row]
               for index, row in enumerate(cells)]
    weights = [1.22] + [1] * (cols - 1)
    result = Table(display, colWidths=[width * weight / sum(weights) for weight in weights], repeatRows=1,
                   hAlign="LEFT", spaceAfter=10, spaceBefore=2)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, ACCENT), ("LINEBELOW", (0, 1), (-1, -1), 0.35, LIGHT),
    ]))
    return result


def footer(canvas, doc):
    page_width, _ = A4
    canvas.saveState()
    canvas.setStrokeColor(LIGHT)
    canvas.line(doc.leftMargin, 43, page_width - doc.rightMargin, 43)
    canvas.setFillColor(QUIET)
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(page_width - doc.rightMargin, 30, str(doc.page))
    canvas.restoreState()


def render(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Choose a new manuscript PDF destination")
    document_styles = styles()
    blocks = source.read_text(encoding="utf-8").strip().split("\n\n")
    title = blocks[0].removeprefix("# ")
    document = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=56, rightMargin=56,
                                 topMargin=56, bottomMargin=58, title=title, author="")
    flow = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if block.startswith("# "):
            flow.append(Paragraph(inline(block[2:]), document_styles["title"]))
        elif block.startswith("## "):
            flow.append(Paragraph(inline(block[3:]), document_styles["heading"]))
        elif block.startswith("|"):
            flow.append(table(block, document_styles, document.width - 12))
        elif figure_match := re.fullmatch(r"!\[[^\]]*\]\(([^)]+)\)", block):
            figure = (source.parent / figure_match.group(1)).resolve(strict=True)
            if not figure.is_relative_to(source.parent.resolve()) or figure.suffix != ".png":
                raise ValueError("Manuscript figure must be a PNG under its source directory")
            width, height = ImageReader(str(figure)).getSize()
            draw_width = document.width - 12
            picture = Image(str(figure), width=draw_width, height=draw_width * height / width)
            picture.hAlign = "LEFT"
            items = [picture, Spacer(1, 4)]
            if index + 1 < len(blocks) and blocks[index + 1].startswith("Figure "):
                index += 1
                items.append(Paragraph(inline(blocks[index]), document_styles["caption"]))
            flow.append(KeepTogether(items))
        else:
            flow.append(Paragraph(inline(block), document_styles["body"]))
        index += 1
    document.build(flow, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    render(arguments.source, arguments.output)
