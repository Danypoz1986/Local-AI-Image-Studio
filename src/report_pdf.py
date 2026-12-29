"""Vector, searchable generation report. ReportLab is only needed for PDF export."""
from html import escape
from pathlib import Path
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, Flowable,
)

NAVY = colors.HexColor("#101f2c")
INK = colors.HexColor("#233746")
MUTED = colors.HexColor("#526b79")
TEAL = colors.HexColor("#0e716b")
BAR = colors.HexColor("#299b91")
TRACK = colors.HexColor("#e2ecee")
PANEL = colors.HexColor("#f1f6f7")
BORDER = colors.HexColor("#d4e2e5")
AMBER = colors.HexColor("#986315")
WHITE = colors.white
WIDTH = A4[0] - 68
GAP = 12


def _fonts():
    normal, bold = "Helvetica", "Helvetica-Bold"
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for regular, heavy in ((windows / "segoeui.ttf", windows / "segoeuib.ttf"),
                           (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))):
        if regular.is_file() and heavy.is_file():
            try:
                pdfmetrics.registerFont(TTFont("StudioNormal", str(regular)))
                pdfmetrics.registerFont(TTFont("StudioBold", str(heavy)))
                return "StudioNormal", "StudioBold"
            except Exception:
                pass
    return normal, bold


class Bar(Flowable):
    def __init__(self, value, max_value, width):
        super().__init__()
        self.width = width
        self.height = 7
        self.ratio = value / max_value if max_value else 0

    def draw(self):
        canvas = self.canv
        canvas.setFillColor(TRACK)
        canvas.roundRect(0, 0, self.width, self.height, 3, stroke=0, fill=1)
        if self.ratio:
            canvas.setFillColor(BAR)
            bar_width = max(2, self.width * self.ratio)
            canvas.roundRect(0, 0, bar_width, self.height, min(3, bar_width / 2), stroke=0, fill=1)


def write_pdf(file, report, items, coverage, warning, duration, measure):
    normal, bold = _fonts()
    regular = ParagraphStyle("regular", fontName=normal, fontSize=9, leading=12, textColor=INK)
    small = ParagraphStyle("small", parent=regular, fontSize=8, leading=11, textColor=MUTED)
    title = ParagraphStyle("section", parent=regular, fontName=bold, fontSize=11, leading=14,
                           textColor=TEAL, spaceAfter=6, keepWithNext=True)
    label = ParagraphStyle("label", parent=small, fontName=bold)
    metric = ParagraphStyle("metric", parent=regular, fontName=bold, fontSize=16, leading=21)
    number = ParagraphStyle("number", parent=regular, alignment=TA_RIGHT)
    header = ParagraphStyle("tablehead", parent=small, fontName=bold, textColor=WHITE)
    header_num = ParagraphStyle("tableheadnum", parent=header, alignment=TA_RIGHT)
    warn = ParagraphStyle("warn", parent=small, textColor=AMBER, leading=11)
    doc = SimpleDocTemplate(file, pagesize=A4, leftMargin=34, rightMargin=34,
                            topMargin=91, bottomMargin=38, title="Local AI Image Studio - Generation Report",
                            author="Local AI Image Studio")
    # Platypus's default frame has 6pt horizontal padding on each side.
    width = WIDTH - 12
    story = []
    mark_path = Path(__file__).resolve().parent.parent / "assets" / "studio-mark.png"
    try:
        mark = ImageReader(str(mark_path)) if mark_path.is_file() else None
        if mark is not None:
            mark.getSize()
    except Exception:
        mark = None

    def p(value, style=regular):
        return Paragraph(escape(str(value)).replace("\n", " "), style)

    def page(canvas, doc):
        w, h = A4
        canvas.setFillColor(NAVY)
        canvas.rect(0, h-76, w, 76, stroke=0, fill=1)
        canvas.setFillColor(BAR)
        canvas.rect(0, h-76, 5, 76, stroke=0, fill=1)
        text_x = 34
        if mark is not None:
            canvas.drawImage(mark, 34, h-61, 46, 46, mask="auto")
            text_x = 92
        canvas.setFillColor(WHITE)
        canvas.setFont(bold, 18)
        canvas.drawString(text_x, h-33, "Local AI Image Studio")
        canvas.setFillColor(colors.HexColor("#b9dbe0"))
        canvas.setFont(normal, 9)
        canvas.drawString(text_x, h-53, "Generation Report  |  " + report["created_at"].replace("T", " "))
        canvas.setStrokeColor(BORDER)
        canvas.line(34, 30, w-34, 30)
        canvas.setFillColor(MUTED)
        canvas.setFont(normal, 8)
        canvas.drawString(34, 18, "Generation Report")
        canvas.drawRightString(w-34, 18, f"Page {doc.page}")

    def section(text):
        return p(text, title)

    def cards():
        cell_width = (width - 2*GAP) / 3
        cells = []
        for name, value in items:
            t = Table([[p(name, label)], [p(value, metric)]], colWidths=[cell_width])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,-1), PANEL),
                ("BOX", (0,0), (-1,-1), .6, BORDER),
                ("LEFTPADDING", (0,0), (-1,-1), 10),
                ("RIGHTPADDING", (0,0), (-1,-1), 10),
                ("TOPPADDING", (0,0), (0,0), 8),
                ("BOTTOMPADDING", (0,0), (0,0), 2),
                ("TOPPADDING", (0,1), (0,1), 1),
                ("BOTTOMPADDING", (0,1), (0,1), 8),
            ]))
            cells.append(t)
        t = Table([[cells[0], "", cells[1], "", cells[2]],
                   [cells[3], "", cells[4], "", cells[5]]],
                  colWidths=[cell_width,GAP,cell_width,GAP,cell_width])
        t.setStyle(TableStyle([
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING", (0,0), (-1,-1), 0),
            ("RIGHTPADDING", (0,0), (-1,-1), 0),
            ("TOPPADDING", (0,0), (-1,-1), 0),
            ("BOTTOMPADDING", (0,0), (-1,0), 8),
            ("BOTTOMPADDING", (0,1), (-1,1), 0),
        ]))
        return t

    def chart(title_text, entries, w, limit=8, recent=False):
        selected = entries[-limit:] if recent else entries[:limit]
        content = [p(title_text, title)]
        if not selected:
            return content + [p("No data", small)]
        peak = max(row["count"] for row in selected)
        label_w, bar_w, num_w = w*.62, w*.26, w*.12
        data = [[p(row["label"]), Bar(row["count"], peak, bar_w-6),
                 p(f'{row["count"]:,}', number)] for row in selected]
        t = Table(data, colWidths=[label_w, bar_w, num_w], hAlign="LEFT")
        t.setStyle(TableStyle([
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("LEFTPADDING", (0,0), (-1,-1), 0),
            ("RIGHTPADDING", (0,0), (-1,-1), 5),
            ("RIGHTPADDING", (-1,0), (-1,-1), 0),
            ("TOPPADDING", (0,0), (-1,-1), 1),
            ("BOTTOMPADDING", (0,0), (-1,-1), 1),
        ]))
        content.append(t)
        if len(entries) > limit:
            content += [Spacer(1,3), p(f"Showing {len(selected)} of {len(entries)} groups. Full data in JSON/CSV.", small)]
        return content

    def pair(first, second):
        half = (width-GAP)/2
        t = Table([[first, "", second]], colWidths=[half, GAP, half])
        t.setStyle(TableStyle([
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING", (0,0), (-1,-1), 0),
            ("RIGHTPADDING", (0,0), (-1,-1), 0),
            ("TOPPADDING", (0,0), (-1,-1), 0),
            ("BOTTOMPADDING", (0,0), (-1,-1), 0),
        ]))
        return t

    filters = report["filters"]
    story += [p(f'{filters["period"]}  /  {filters["mode"]}  /  Group: {filters["activity_group"]}', small),
              Spacer(1,9), cards(), Spacer(1,10)]
    half = (width-GAP)/2
    story += [pair(chart("By mode", report["by_mode"], half), chart("By model / tool", report["by_model"], half)),
              Spacer(1,12)]
    group = filters["activity_group"]
    activity_title = "Activity by " + ("week (Monday start)" if group == "Week" else group.lower())
    story += [pair(chart(activity_title, report["activity"], half, limit=10, recent=True),
                   chart("GPU recorded", report["by_gpu"], half)), Spacer(1,12)]

    headers = [p("Model / tool", header), *[p(x, header_num) for x in ("Images", "Timed", "Avg. time", "Peak VRAM")]]
    rows = [headers]
    for row in report["model_performance"]:
        rows.append([p(row["model"]), p(row["images"], number), p(row["timed_images"], number),
                     p(duration(row["avg_seconds"]), number), p(measure(row["peak_vram_gb"], "GiB"), number)])
    if len(rows) == 1:
        rows.append([p("No data"), "", "", "", ""])
    table = Table(rows, colWidths=[width*.41, width*.135, width*.11, width*.16, width*.185],
                  repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [PANEL, WHITE]),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LINEBELOW", (0,0), (-1,-1), .4, BORDER),
    ]))
    details = [section("Processing by model / tool"), table, Spacer(1,10), section("Data quality"),
               p(coverage, small), Spacer(1,4), p(report["scope"], small)]
    if warning:
        details += [Spacer(1,5), p(warning, warn)]
    # Keep typical small tables with their notes; large tables may split across pages.
    story += [KeepTogether(details)] if len(rows) <= 12 else details
    doc.build(story, onFirstPage=page, onLaterPages=page)
