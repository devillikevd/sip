"""Builds HybridMIRNet_IEEE_Paper.pdf and HybridMIRNet_10page.pdf (exact 10-page IEEE layout).

Reads plagiarism-audited prose, captions, and Algorithm 1 from scripts/ieee_paper_content_v2.py
and verified statistics from experiments/eval_results/verified_paper_stats.json and
experiments/eval_results/comprehensive_eval.json.
"""
import json
import os
import shutil
import statistics
import sys

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    ActionFlowable,
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    FrameBreak,
    Image as RLImage,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ieee_paper_content_v2 as ipc

OUT_PDF = os.path.join(ROOT, "HybridMIRNet_IEEE_Paper.pdf")
OUT_PDF_10 = os.path.join(ROOT, "HybridMIRNet_10page.pdf")
STATS_JSON = os.path.join(ROOT, "experiments", "eval_results", "verified_paper_stats.json")
COMP_JSON = os.path.join(ROOT, "experiments", "eval_results", "comprehensive_eval.json")
CLEAN_JSON = os.path.join(ROOT, "experiments", "eval_results", "clean_paper_stats.json")

PAGE_W, PAGE_H = A4
MARGIN_X = 0.48 * inch
MARGIN_Y = 0.50 * inch
GUTTER = 0.16 * inch
CONTENT_W = PAGE_W - 2 * MARGIN_X
COL_W = (CONTENT_W - GUTTER) / 2.0
FULL_H = PAGE_H - 2 * MARGIN_Y
HEADER_H = 1.24 * inch

NAVY = colors.HexColor("#0F294A")
SLATE_BG = colors.HexColor("#F1F5F9")
ZEBRA_BG = colors.HexColor("#F8FAFC")
BORDER_GRAY = colors.HexColor("#CBD5E1")
DARK_INK = colors.HexColor("#111827")
MUTED_INK = colors.HexColor("#475569")

s_title = ParagraphStyle(
    "Title", fontName="Times-Bold", fontSize=15.0, leading=17.8,
    alignment=TA_CENTER, textColor=DARK_INK, spaceAfter=3,
)
s_author = ParagraphStyle(
    "Author", fontName="Times-Roman", fontSize=9.8, leading=11.8,
    alignment=TA_CENTER, textColor=DARK_INK, spaceAfter=2,
)
s_aff = ParagraphStyle(
    "Aff", fontName="Times-Italic", fontSize=8.1, leading=9.8,
    alignment=TA_CENTER, textColor=MUTED_INK, spaceAfter=3,
)
s_abs = ParagraphStyle(
    "Abs", fontName="Times-Roman", fontSize=8.5, leading=10.1,
    alignment=TA_JUSTIFY, textColor=DARK_INK, spaceAfter=4.0,
)
s_h1 = ParagraphStyle(
    "H1", fontName="Times-Bold", fontSize=9.8, leading=11.4,
    alignment=TA_CENTER, textColor=NAVY, spaceBefore=6.0, spaceAfter=3.0,
)
s_h2 = ParagraphStyle(
    "H2", fontName="Times-BoldItalic", fontSize=9.1, leading=10.6,
    alignment=TA_LEFT, textColor=DARK_INK, spaceBefore=4.5, spaceAfter=2.2,
)
s_body = ParagraphStyle(
    "Body", fontName="Times-Roman", fontSize=8.72, leading=10.05,
    alignment=TA_JUSTIFY, textColor=DARK_INK, spaceAfter=1.9,
)
s_cap = ParagraphStyle(
    "Cap", fontName="Times-Roman", fontSize=7.8, leading=9.3,
    alignment=TA_JUSTIFY, textColor=DARK_INK, spaceBefore=2.0, spaceAfter=2.5,
)
s_cap_wide = ParagraphStyle(
    "CapWide", fontName="Times-Roman", fontSize=7.9, leading=9.5,
    alignment=TA_JUSTIFY, textColor=DARK_INK, spaceBefore=2.2, spaceAfter=2.0,
)
s_tbl_cap = ParagraphStyle(
    "TblCap", fontName="Times-Bold", fontSize=7.85, leading=9.3,
    alignment=TA_CENTER, textColor=NAVY, spaceBefore=3.5, spaceAfter=1.8, keepWithNext=True,
)
s_tbl_note = ParagraphStyle(
    "TblNote", fontName="Times-Italic", fontSize=7.0, leading=8.4,
    alignment=TA_LEFT, textColor=MUTED_INK, spaceBefore=1.8, spaceAfter=3.2,
)
s_eqnum = ParagraphStyle(
    "EqNum", fontName="Times-Roman", fontSize=9.1, leading=10.5,
    alignment=TA_RIGHT, textColor=DARK_INK,
)
s_alg_hdr = ParagraphStyle(
    "AlgHdr", fontName="Times-Bold", fontSize=8.0, leading=9.7,
    alignment=TA_LEFT, textColor=NAVY,
)
s_alg_line = ParagraphStyle(
    "AlgLine", fontName="Times-Roman", fontSize=7.8, leading=10.5,
    alignment=TA_LEFT, textColor=DARK_INK, leftIndent=4, firstLineIndent=-4,
)
s_ref = ParagraphStyle(
    "Ref", fontName="Times-Roman", fontSize=7.22, leading=8.35,
    alignment=TA_JUSTIFY, textColor=DARK_INK, leftIndent=12, firstLineIndent=-12, spaceAfter=0.68,
)


def fig_image(rel_path: str, width: float = COL_W, max_h: float | None = None) -> RLImage:
    path = os.path.join(ROOT, rel_path)
    with PILImage.open(path) as im:
        iw, ih = im.size
    height = width * (ih / iw)
    if max_h is not None and height > max_h:
        height = max_h
        width = height * (iw / ih)
    img = RLImage(path, width=width, height=height)
    img.hAlign = "CENTER"
    return img


def fig_block(rel_path: str, caption: str, width: float = COL_W, max_h: float | None = None, wide: bool = False) -> KeepTogether:
    st = s_cap_wide if wide else s_cap
    return KeepTogether([fig_image(rel_path, width=width, max_h=max_h), Paragraph(caption, st)])


def eq_box(eq_idx: int) -> KeepTogether:
    path = os.path.join(ROOT, "paper_figures", "equations", f"eq_{eq_idx:02d}.png")
    with PILImage.open(path) as im:
        iw, ih = im.size
    target_h = (0.49 * inch) if (ih / max(1, iw) > 0.14) else (0.30 * inch)
    target_w = target_h * (iw / ih)
    max_w = COL_W - 0.40 * inch
    if target_w > max_w:
        target_w = max_w
        target_h = target_w * (ih / iw)
    img = RLImage(path, width=target_w, height=target_h)
    img.hAlign = "CENTER"
    tbl = Table([[img, Paragraph(f"({eq_idx})", s_eqnum)]], colWidths=[COL_W - 0.36 * inch, 0.36 * inch])
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    return KeepTogether([Spacer(1, 1.5), tbl, Spacer(1, 2.0)])


def add_heading(story: list, text: str, style: ParagraphStyle, min_space: float = 40.0):
    story.append(CondPageBreak(min_space))
    story.append(Paragraph(text, style))


def ieee_table(
    data: list[list[str]],
    col_widths: list[float],
    bold_last_row: bool = False,
    bold_rows: list[int] | None = None,
    font_size: float = 6.65,
    vpad: float = 2.35,
    align_left_cols: set[int] | None = None,
) -> Table:
    align_left = align_left_cols if align_left_cols is not None else {0}
    t = Table(data, colWidths=col_widths, repeatRows=1)
    styles = [
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), font_size),
        ("LEADING", (0, 0), (-1, 0), font_size + 1.4),
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 1), (-1, -1), font_size),
        ("LEADING", (0, 1), (-1, -1), font_size + 1.3),
        ("TEXTCOLOR", (0, 1), (-1, -1), DARK_INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ("TOPPADDING", (0, 0), (-1, -1), vpad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), vpad),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, NAVY),
    ]
    for c in range(len(col_widths)):
        al = "LEFT" if c in align_left else "CENTER"
        styles.append(("ALIGN", (c, 0), (c, -1), al))
    for r in range(2, len(data), 2):
        styles.append(("BACKGROUND", (0, r), (-1, r), ZEBRA_BG))
    if bold_last_row and len(data) > 1:
        styles.append(("FONTNAME", (0, -1), (-1, -1), "Times-Bold"))
        styles.append(("LINEABOVE", (0, -1), (-1, -1), 0.5, BORDER_GRAY))
    if bold_rows:
        for r in bold_rows:
            styles.append(("FONTNAME", (0, r), (-1, r), "Times-Bold"))
    t.setStyle(TableStyle(styles))
    return t


def algorithm_box(title: str, lines: list[str]) -> KeepTogether:
    inner = [[Paragraph(title, s_alg_hdr)]]
    for ln in lines:
        inner.append([Paragraph(ln, s_alg_line)])
    tbl = Table(inner, colWidths=[COL_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_BG),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, BORDER_GRAY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
    ]))
    return KeepTogether([Spacer(1, 2), tbl, Spacer(1, 2)])


def draw_chrome(canvas, doc):
    canvas.saveState()
    if doc.page >= 2:
        y_hdr = PAGE_H - MARGIN_Y + 7
        canvas.setFont("Times-Roman", 7.4)
        canvas.setFillColor(MUTED_INK)
        canvas.drawString(MARGIN_X, y_hdr, "HYBRIDMIRNET & L_RST: ILLUMINATION SUPERVISION, GATE DIAGNOSTICS, AND ADAPTIVE ISP FINISH")
        canvas.drawRightString(PAGE_W - MARGIN_X, y_hdr, f"Page {doc.page}")
        canvas.setStrokeColor(BORDER_GRAY)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_X, y_hdr - 3.0, PAGE_W - MARGIN_X, y_hdr - 3.0)
    canvas.restoreState()


class _EnqueueFloat(ActionFlowable):
    def __init__(self, tpl_id: str, items: list):
        super().__init__(("enqueue_float", tpl_id, items))

    def apply(self, doc):
        _, tpl_id, items = self.action
        doc._float_queue.append((tpl_id, items))


class IEEEFloatDocTemplate(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, **kw)
        self._float_queue: list[tuple[str, list]] = []
        self._pending_top_items: list = []
        self._flowables_ref: list = []

    def build(self, flowables, filename=None, **kw):
        self._flowables_ref = flowables
        super().build(flowables, filename=filename, **kw)

    def handle_pageEnd(self):
        has_more = len(self._flowables_ref) > 0
        if self._float_queue and has_more:
            tpl_id, items = self._float_queue.pop(0)
            self.handle_nextPageTemplate(tpl_id)
            self._pending_top_items = list(items) + [FrameBreak(), NextPageTemplate("TwoCol")]
        else:
            if self.pageTemplate.id != "TwoCol":
                self.handle_nextPageTemplate("TwoCol")
            self._pending_top_items = []
        super().handle_pageEnd()

    def handle_pageBegin(self):
        super().handle_pageBegin()
        if self._pending_top_items:
            self._flowables_ref[0:0] = self._pending_top_items
            self._pending_top_items = []


def make_top_template(
    doc: IEEEFloatDocTemplate,
    tpl_id: str,
    rel_paths: list[tuple[str, str, float | None]],
    gap_between: float = 4.0,
) -> tuple[str, list]:
    items: list = []
    total_h = 0.0
    for idx, (rel_path, caption_html, max_h) in enumerate(rel_paths):
        if idx > 0:
            items.append(Spacer(1, gap_between))
            total_h += gap_between
        img = fig_image(rel_path, width=CONTENT_W, max_h=max_h)
        cap = Paragraph(caption_html, s_cap_wide)
        _, ch = cap.wrap(CONTENT_W, FULL_H)
        items.extend([img, cap])
        total_h += img.drawHeight + ch + 5.0

    band_h = total_h + 5.0
    bot_h = FULL_H - band_h - 5.0
    if bot_h < 1.2 * inch:
        raise ValueError(f"Top band {tpl_id} too tall ({band_h/inch:.2f} in), leaving {bot_h/inch:.2f} in")

    f_top = Frame(MARGIN_X, PAGE_H - MARGIN_Y - band_h, CONTENT_W, band_h, id=f"{tpl_id}_top",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f_l = Frame(MARGIN_X, MARGIN_Y, COL_W, bot_h, id=f"{tpl_id}_l",
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, bot_h, id=f"{tpl_id}_r",
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id=tpl_id, frames=[f_top, f_l, f_r], onPage=draw_chrome)])
    return tpl_id, items


def load_stats() -> tuple[list[dict], dict, dict]:
    with open(STATS_JSON, "r", encoding="utf-8") as f:
        stats = json.load(f)
    with open(COMP_JSON, "r", encoding="utf-8") as f:
        comp = json.load(f)
    with open(CLEAN_JSON, "r", encoding="utf-8") as f:
        clean = json.load(f)
    rows = sorted(stats["eval15_per_image"], key=lambda r: int(os.path.splitext(r["image"])[0]))
    return rows, comp, clean


def build_pdf():
    doc = IEEEFloatDocTemplate(OUT_PDF, pagesize=A4, leftMargin=MARGIN_X, rightMargin=MARGIN_X,
                               topMargin=MARGIN_Y, bottomMargin=MARGIN_Y)

    f1_top = Frame(MARGIN_X, PAGE_H - MARGIN_Y - HEADER_H, CONTENT_W, HEADER_H, id="p1_h",
                   leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=2)
    col_h_p1 = PAGE_H - 2 * MARGIN_Y - HEADER_H - 4
    f1_l = Frame(MARGIN_X, MARGIN_Y, COL_W, col_h_p1, id="p1_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f1_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, col_h_p1, id="p1_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f2_l = Frame(MARGIN_X, MARGIN_Y, COL_W, FULL_H, id="p2_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f2_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, FULL_H, id="p2_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=[f1_top, f1_l, f1_r], onPage=draw_chrome),
        PageTemplate(id="TwoCol", frames=[f2_l, f2_r], onPage=draw_chrome),
    ])

    FC = ipc.FIG_CAPTIONS
    TC = ipc.TABLE_CAPTIONS

    # 9 roomy top-band templates across Pages 2-10 (0 unplaced floats, crisp readability)
    t_f02, items_f02 = make_top_template(doc, "Top_F02", [
        ("paper_figures/ieee_v2/fig02_arch_master.png", FC["Fig02"], 3.45 * inch),
    ])
    t_f03, items_f03 = make_top_template(doc, "Top_F03", [
        ("paper_figures/ieee_v2/fig03_submodules_verified.png", FC["Fig03"], 3.40 * inch),
    ])
    t_f04_05, items_f04_05 = make_top_template(doc, "Top_F04_05", [
        ("paper_figures/ieee_v2/fig03b_stage1_loss_macnet.png", FC["Fig04"], 3.20 * inch),
        ("paper_figures/ieee_v2/fig03c_mirnet_msrb_macnet.png", FC["Fig05"], 3.15 * inch),
    ], gap_between=5.0)
    t_f06_07, items_f06_07 = make_top_template(doc, "Top_F06_07", [
        ("paper_figures/ieee_v2/fig04_curve_jacobian_compute.png", FC["Fig06"], 3.30 * inch),
        ("paper_figures/ieee_v2/fig05_training_130ep_all.png", FC["Fig07"], 2.35 * inch),
    ], gap_between=5.0)
    t_f08, items_f08 = make_top_template(doc, "Top_F08", [
        ("paper_figures/ieee_v2/fig07_lol_zoom_fixed.png", FC["Fig08"], 4.45 * inch),
    ])
    t_f09, items_f09 = make_top_template(doc, "Top_F09", [
        ("Results/day8_qualitative_sota.png", FC["Fig09"], 3.55 * inch),
    ])
    t_f10_11, items_f10_11 = make_top_template(doc, "Top_F10_11", [
        ("paper_figures/ieee_v2/fig08_luminance_decomp.png", FC["Fig10"], 2.88 * inch),
        ("paper_figures/ieee_v2/fig10_ablation_hist_clean.png", FC["Fig11"], 3.45 * inch),
    ], gap_between=5.0)
    t_f12_13, items_f12_13 = make_top_template(doc, "Top_F12_13", [
        ("Results/phase2_diag_srgb.png", FC["Fig12"], 2.75 * inch),
        ("paper_figures/ieee_v2/fig11_ablation_dual_split.png", FC["Fig13"], 2.45 * inch),
    ], gap_between=5.0)
    t_f14_15, items_f14_15 = make_top_template(doc, "Top_F14_15", [
        ("Results/isp_finish_showcase.png", FC["Fig14"], 2.98 * inch),
        ("paper_figures/ieee_v2/fig14_deployment_pipeline.png", FC["Fig15"], 2.12 * inch),
    ], gap_between=4.0)

    eval15_rows, comp, clean = load_stats()
    story: list = []

    hdr_rule = Table([[""]], colWidths=[CONTENT_W], rowHeights=[1.5])
    hdr_rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story.extend([
        Paragraph(ipc.TITLE, s_title),
        Paragraph(ipc.AUTHORS, s_author),
        Paragraph(ipc.AFFILIATION, s_aff),
        hdr_rule,
        NextPageTemplate("TwoCol"),
        FrameBreak(),
    ])

    for p in ipc.SECTIONS["Abstract"]:
        story.append(Paragraph(p, s_abs))

    add_heading(story, "I. INTRODUCTION", s_h1)
    for idx, p in enumerate(ipc.SECTIONS["I_Introduction"]):
        story.append(Paragraph(p, s_body))
        if idx == 2:
            story.append(fig_block("paper_figures/ieee_v2/fig01_motivation_fixed.png", FC["Fig01"], width=COL_W, max_h=2.05 * inch))
            story.append(_EnqueueFloat(t_f02, items_f02))

    add_heading(story, "II. RELATED WORK", s_h1, min_space=75.0)
    for p in ipc.SECTIONS["II_Related_Work"]:
        if p.startswith("<i>") and p.endswith("</i>"):
            add_heading(story, p, s_h2)
        else:
            story.append(Paragraph(p, s_body))

    add_heading(story, "III. METHOD", s_h1, min_space=75.0)
    meth = ipc.SECTIONS["III_Method"]
    for idx, p in enumerate(meth):
        if p.startswith("<i>") and p.endswith("</i>"):
            add_heading(story, p, s_h2)
        else:
            story.append(Paragraph(p, s_body))
        if idx == 1:
            story.append(KeepTogether([
                Paragraph(TC["Tab01"], s_tbl_cap),
                ieee_table([
                    ["Module", "Params", "GMACs*", "Share"],
                    ["1: Curve estimator", "74,317", "17.06", "0.93%"],
                    ["2: MIRNet backbone", "32,212,944", "1,755.75", "95.72%"],
                    ["3: Raw enc. + AFF", "185,795", "43.38", "2.37%"],
                    ["4: Residual head", "75,715", "18.11", "0.99%"],
                    ["Total HybridMIRNet", "32,548,771", "1,834.30", "100%"],
                ], [1.22 * inch, 0.85 * inch, 0.78 * inch, 0.68 * inch], bold_last_row=True),
                Paragraph("*Analytical pre-CF MACs (32.55M); Table XI reports thop.profile across CF-enabled variants (32.56M D: 1,861.6; A: 12.15).", s_tbl_note),
            ]))
        elif idx == 3:
            story.append(eq_box(1))
            story.append(_EnqueueFloat(t_f03, items_f03))
        elif idx == 4:
            story.append(eq_box(2))
            story.append(_EnqueueFloat(t_f04_05, items_f04_05))
        elif idx == 5:
            story.append(eq_box(3))
        elif idx == 6:
            story.append(eq_box(4))
        elif idx == 7:
            story.append(eq_box(5))
        elif idx == 8:
            story.append(eq_box(6))
        elif idx == 11:
            story.append(eq_box(7))
        elif idx == 13:
            story.append(eq_box(8))
            story.append(eq_box(9))
            story.append(_EnqueueFloat(t_f06_07, items_f06_07))
        elif idx == 16:
            story.append(eq_box(10))
            story.append(KeepTogether([
                Paragraph(TC["Tab02"], s_tbl_cap),
                ieee_table([
                    ["Layer (Stage 4)", "Channels", "Params"],
                    ["Residual block 1 (3×3, PReLU)", "64 → 64", "36,992"],
                    ["Residual block 2 (3×3, PReLU)", "64 → 64", "36,992"],
                    ["Output 3×3 convolution", "64 → 3", "1,731"],
                    ["Total", "64 → 3", "75,715"],
                ], [1.85 * inch, 0.85 * inch, 0.83 * inch], bold_last_row=True),
            ]))
        elif idx == 17:
            story.append(eq_box(11))
            story.append(eq_box(12))
        elif idx == 18:
            story.append(eq_box(13))
            story.append(algorithm_box(ipc.ALGORITHM_1_TITLE, ipc.ALGORITHM_1_LINES))

    add_heading(story, "IV. EXPERIMENTAL SETUP", s_h1, min_space=75.0)
    for idx, p in enumerate(ipc.SECTIONS["IV_Experiments"]):
        story.append(Paragraph(p, s_body))
        if idx == 0:
            story.append(KeepTogether([
                Paragraph(TC["Tab03"], s_tbl_cap),
                ieee_table([
                    ["Phase", "Epochs", "Crop / BS", "LR", "Weights (L1, S, C, T, P)"],
                    ["Phase 1", "1–100", "128 / 4(1)", "2e-4→1e-6", "(1.0, 0.25, 0.10, 0.05, 0)"],
                    ["Phase 2", "101–115", "192 / 1(4)", "5e-5→1e-6", "(1.0, 0.35, 0.15, 0.50, 0.05)"],
                    ["Phase 3", "116–130", "192 / 1(4)", "3e-5→1e-6", "(1.5, 0.50, 0.00, 0.10, 0)"],
                ], [0.56 * inch, 0.52 * inch, 0.66 * inch, 0.60 * inch, 1.19 * inch], font_size=6.1),
            ]))
        elif idx == 1:
            story.append(_EnqueueFloat(t_f08, items_f08))
            story.append(_EnqueueFloat(t_f09, items_f09))
            story.append(KeepTogether([
                Paragraph(TC["Tab04"], s_tbl_cap),
                ieee_table([
                    ["Method", "Venue", "Params (M)", "PSNR ↑", "SSIM ↑"],
                    ["Zero-DCE [3]", "CVPR 20", "0.079", "14.86", "0.559"],
                    ["Zero-DCE++ [4]", "TPAMI 22", "0.011", "14.86", "0.550"],
                    ["RetinexNet [11]", "BMVC 18", "0.84", "16.77", "0.560"],
                    ["EnlightenGAN [14]", "TIP 21", "8.64*", "17.48", "0.651"],
                    ["KinD [12]", "ACM MM 19", "8.02", "17.65†", "0.775†"],
                    ["URetinex-Net [13]", "CVPR 22", "0.40", "21.33", "0.835"],
                    ["Restormer [6]", "CVPR 22", "26.13", "22.37", "0.816"],
                    ["LLFormer [24]", "AAAI 23", "24.52", "23.65", "0.816"],
                    ["MIRNet [5]", "ECCV 20", "31.79", "24.14", "0.830"],
                    ["SNR-Net [8]", "CVPR 22", "4.01", "24.61", "0.842"],
                    ["HVI-CIDNet [21]", "CVPR 25", "1.88", "24.74", "—"],
                    ["Retinexformer [7]", "ICCV 23", "1.61", "25.16", "0.845"],
                    ["MacNet [25]", "TMM 26", "—", "25.87", "0.848"],
                    ["Clean MIRNet (Ours, val35)", "130ep", "32.21", "21.18", "0.829"],
                    ["Clean HybridMIRNet (Ours)", "Proposed", "32.55", "21.41", "0.834"],
                    ["Clean Hybrid (4× TTA)", "Proposed", "32.55", "21.43", "0.836"],
                    ["L_MIR (Ours, 120ep EMA)", "Proposed", "5.48", "20.85", "0.824"],
                    ["L_MIR (Ours, All-485 60ep)", "Proposed", "5.48", "21.14", "0.817"],
                    ["L_RST (600‡, 1-pass/8×TTA)", "Proposed", "2.89", "23.79/23.85", "0.850"],
                ], [1.26 * inch, 0.56 * inch, 0.50 * inch, 0.69 * inch, 0.52 * inch], bold_rows=[15, 19], font_size=5.55, vpad=1.15),
                Paragraph("*[7] lists 114.35M. †[7] lists 20.86/0.790. ‡All-485 600×400 eval15-monitored (exploratory). Oracle-tuned DCDM reported only in Sec. V-D.", s_tbl_note),
            ]))

    add_heading(story, "V. RESULTS", s_h1, min_space=75.0)
    res_sec = ipc.SECTIONS["V_Results"]
    for idx, p in enumerate(res_sec):
        if p.startswith("<i>") and p.endswith("</i>"):
            add_heading(story, p, s_h2)
        else:
            story.append(Paragraph(p, s_body))
        if idx == 1:
            cb_e = comp["B_130ep_clean"]["splits"]["eval15"]["summary"]
            cd_e = comp["D_130ep_clean"]["splits"]["eval15"]["summary"]
            story.append(KeepTogether([
                Paragraph(TC["Tab05"], s_tbl_cap),
                ieee_table([
                    ["Metric", "Raw", "Cfg A", "Clean B", "Clean D"],
                    ["MS-SSIM ↑", "0.501", "0.876", f"{cb_e['ms_ssim']:.3f}", f"{cd_e['ms_ssim']:.3f}"],
                    ["FSIM ↑", "0.708", "0.912", f"{cb_e['fsim']:.3f}", f"{cd_e['fsim']:.3f}"],
                    ["VIF ↑", "0.241", "0.418", f"{cb_e['vif']:.3f}", f"{cd_e['vif']:.3f}"],
                    ["GMSD ↓", "0.225", "0.103", f"{cb_e['gmsd']:.3f}", f"{cd_e['gmsd']:.3f}"],
                    ["LPIPS ↓", "0.560", "0.332", f"{cb_e['lpips']:.3f}", f"{cd_e['lpips']:.3f}"],
                    ["ΔE76 ↓", "47.32", "16.98", f"{cb_e['de76']:.2f}", f"{cd_e['de76']:.2f}"],
                ], [0.99 * inch, 0.62 * inch, 0.62 * inch, 0.65 * inch, 0.65 * inch], font_size=6.05, vpad=1.55),
            ]))
        elif idx == 3:
            b_by = {r["image"]: r for r in comp["B_130ep_clean"]["splits"]["eval15"]["per_image"]}
            d_by = {r["image"]: r for r in comp["D_130ep_clean"]["splits"]["eval15"]["per_image"]}
            t6_data = [["Id", "Raw P/S", "Cln B P/S", "Cln D P/S", "LPIPS", "ΔE76", "FSIM"]]
            for r in eval15_rows:
                fn = r["image"]
                br, dr = b_by[fn], d_by[fn]
                t6_data.append([
                    fn.replace(".png", ""),
                    f"{r['raw_psnr']:.2f}/{r['raw_ssim']:.2f}",
                    f"{br['psnr']:.2f}/{br['ssim']:.3f}",
                    f"{dr['psnr']:.2f}/{dr['ssim']:.3f}",
                    f"{dr['lpips']:.3f}",
                    f"{dr['de76']:.1f}",
                    f"{dr['fsim']:.3f}",
                ])
            b_sm = comp["B_130ep_clean"]["splits"]["eval15"]["summary"]
            d_sm = comp["D_130ep_clean"]["splits"]["eval15"]["summary"]
            t6_data.append([
                "Avg",
                f"{statistics.mean(r['raw_psnr'] for r in eval15_rows):.2f}/{statistics.mean(r['raw_ssim'] for r in eval15_rows):.3f}",
                f"{b_sm['psnr']:.2f}/{b_sm['ssim']:.3f}",
                f"{d_sm['psnr']:.2f}/{d_sm['ssim']:.3f}",
                f"{d_sm['lpips']:.3f}",
                f"{d_sm['de76']:.2f}",
                f"{d_sm['fsim']:.3f}",
            ])
            story.append(KeepTogether([
                Paragraph(TC["Tab06"], s_tbl_cap),
                ieee_table(t6_data, [0.27 * inch, 0.64 * inch, 0.67 * inch, 0.70 * inch, 0.42 * inch, 0.41 * inch, 0.42 * inch],
                           bold_last_row=True, font_size=5.85, vpad=1.35),
            ]))
            story.append(_EnqueueFloat(t_f10_11, items_f10_11))
        elif idx == 5:
            story.append(_EnqueueFloat(t_f12_13, items_f12_13))

            def _row_ms(cfg: str, split: str, lbl: str) -> list[str]:
                tags = [f"{cfg}_15ep_s{s}" for s in (42, 123, 456)]
                p_v = [comp[t]["splits"][split]["summary"]["psnr"] for t in tags]
                s_v = [comp[t]["splits"][split]["summary"]["ssim"] for t in tags]
                l_v = [comp[t]["splits"][split]["summary"]["lpips"] for t in tags]
                e_v = [comp[t]["splits"][split]["summary"]["de76"] for t in tags]
                return [
                    lbl,
                    f"{np.mean(p_v):.2f}±{np.std(p_v, ddof=1):.2f}",
                    f"{np.mean(s_v):.3f}±{np.std(s_v, ddof=1):.3f}",
                    f"{np.mean(l_v):.3f}±{np.std(l_v, ddof=1):.3f}",
                    f"{np.mean(e_v):.1f}±{np.std(e_v, ddof=1):.1f}",
                ]

            t7_rows = [
                ["Split — Config", "PSNR↑", "SSIM↑", "LPIPS↓", "ΔE76↓"],
                _row_ms("B", "val35", "val35 B: MIRNet (3s)"),
                _row_ms("C", "val35", "val35 C: No AFF (3s)"),
                _row_ms("D", "val35", "val35 D: Hybrid (3s)"),
                _row_ms("E", "val35", "val35 E: No Curve (3s)"),
                _row_ms("F", "val35", "val35 F: Avg Fuse (3s)"),
                _row_ms("G", "val35", "val35 G: Concat (3s)"),
                _row_ms("B", "eval15", "eval15 B: MIRNet (3s)"),
                _row_ms("C", "eval15", "eval15 C: No AFF (3s)"),
                _row_ms("D", "eval15", "eval15 D: Hybrid (3s)"),
                _row_ms("E", "eval15", "eval15 E: No Curve (3s)"),
                _row_ms("F", "eval15", "eval15 F: Avg Fuse (3s)"),
                _row_ms("G", "eval15", "eval15 G: Concat (3s)"),
            ]
            story.append(KeepTogether([
                Paragraph(TC["Tab07"], s_tbl_cap),
                ieee_table(t7_rows, [1.31 * inch, 0.59 * inch, 0.61 * inch, 0.56 * inch, 0.46 * inch],
                           bold_rows=[3, 9], font_size=5.9, vpad=1.45),
                Paragraph("All rows aggregate 3 seeds (42, 123, 456; mean ± std, ddof=1).", s_tbl_note),
            ]))
        elif idx == 8:
            t8_rows = [["Model (Train Protocol)", "Real PSNR/SSIM/LPIPS", "Syn PSNR/SSIM/LPIPS"]]
            for tag, lbl in [
                ("A_20ep", "A (20ep Curve)§"),
                ("B_15ep_s42", "B (15ep s42)§"),
                ("C_15ep_s42", "C (15ep s42)§"),
                ("D_15ep_s42", "D (15ep s42)§"),
                ("E_15ep_s42", "E (15ep s42)§"),
                ("F_15ep_s42", "F (15ep s42)§"),
                ("G_15ep_s42", "G (15ep s42)§"),
                ("B_130ep_clean", "B (130ep Clean)§"),
                ("D_130ep_clean", "D (130ep Clean)§"),
                ("D_130ep_legacy", "D (130ep Legacy)§"),
            ]:
                sr = comp[tag]["splits"]["lolv2_real"]["summary"]
                ss = comp[tag]["splits"]["lolv2_syn"]["summary"]
                t8_rows.append([
                    lbl,
                    f"{sr['psnr']:.2f} / {sr['ssim']:.3f} / {sr['lpips']:.3f}",
                    f"{ss['psnr']:.2f} / {ss['ssim']:.3f} / {ss['lpips']:.3f}",
                ])
            t8_rows.append(["L_MIR (Kaggle 384, strict 14)*", "21.34 / 0.835 / 0.193", "15.18 / 0.709 / 0.289"])
            t8_rows.append(["L_RST (LOL1→v2R, strict 14)*", "26.19 / 0.878 / 0.134", "—"])
            t8_rows.append(["L_RST (In-Domain Syn, val50)†", "—", "26.13 / 0.942 / 0.047"])
            t8_rows.append(["Retinexformer (LOLv2 Off.)‡", "22.94 / 0.840 / 0.171", "25.67 / 0.929 / 0.059"])
            t8_rows.append(["L_MIR (In-Domain LOL-v2 Train)", "19.82 / 0.818 / 0.229", "22.31 / 0.904 / 0.096"])
            t8_rows.append(["Retinexformer (SameSplit 40ep)", "20.93 / 0.824 / 0.215", "16.48 / 0.772 / 0.251"])
            t8_rows.append(["SNR-Net (SameSplit 40ep)", "19.94 / 0.803 / 0.267", "16.82 / 0.755 / 0.282"])
            story.append(KeepTogether([
                Paragraph(TC["Tab08"], s_tbl_cap),
                ieee_table(t8_rows, [1.33 * inch, 1.10 * inch, 1.10 * inch], bold_rows=[12, 13], font_size=5.35, vpad=1.02),
                Paragraph("§Legacy overlapping LOL-v2 Real (100 pairs); strict-14 1-pass: B130 23.97/0.866, D130 20.42/0.844, E40 20.16/0.829, L_MIR120 20.75/0.826, RF_LOL1 24.59/0.846. *Single-pass zero overlap (8×TTA L_RST 26.35 vs. RF 24.68; GT-dedup 94 overlap-inflated). †Single-pass (4×TTA 26.17 vs. RF 25.76; 8×TTA 26.20 vs. 25.83; EMA 29.80 vs. 29.24 GT). ‡Real col. GT-dedup 94 (strict-14 1-pass: 22.06/0.821/0.205).", s_tbl_note),
            ]))
        elif idx == 10:
            story.append(_EnqueueFloat(t_f14_15, items_f14_15))
            st_d = clean["stages"]
            d_tta = clean["D_clean_tta_eval15"]
            b_tta = clean["B_clean_tta_eval15"]
            def _f3(s_dict):
                return f"{s_dict['psnr']:.2f} / {s_dict['ssim']:.3f} / {s_dict['lpips']:.3f}"
            story.append(KeepTogether([
                Paragraph(TC["Tab09"], s_tbl_cap),
                ieee_table([
                    ["Stage / Variant", "val35 (P / S / L)", "eval15 (P / S / L)"],
                    ["Clean B Ph.1 (100ep)", _f3(st_d["B_stg1"]["val35"]), _f3(st_d["B_stg1"]["eval15"])],
                    ["Clean B Ph.2 (115ep)", _f3(st_d["B_stg2"]["val35"]), _f3(st_d["B_stg2"]["eval15"])],
                    ["Clean B Ph.3 (130ep)", _f3(st_d["B_stg3"]["val35"]), _f3(st_d["B_stg3"]["eval15"])],
                    ["Clean D Ph.1 (100ep)", _f3(st_d["D_stg1"]["val35"]), _f3(st_d["D_stg1"]["eval15"])],
                    ["Clean D Ph.2 (115ep)", _f3(st_d["D_stg2"]["val35"]), _f3(st_d["D_stg2"]["eval15"])],
                    ["Clean D Ph.3 (130ep)", _f3(st_d["D_stg3"]["val35"]), _f3(st_d["D_stg3"]["eval15"])],
                    ["Clean B / D (+4× TTA)", "— / —", f"{b_tta['psnr']:.2f} vs {d_tta['psnr']:.2f} ({d_tta['ssim']:.3f})"],
                    ["Legacy D (eval15-sel.)", _f3(comp["D_130ep_legacy"]["splits"]["val35"]["summary"]), _f3(comp["D_130ep_legacy"]["splits"]["eval15"]["summary"])],
                ], [1.33 * inch, 1.10 * inch, 1.10 * inch], bold_rows=[6], font_size=5.8, vpad=1.18),
                Paragraph("TABLE IX-B: Single-Term CF Ablation (L_RST, 20ep@128, val35, s42)", s_tbl_cap),
                ieee_table([
                    ["Arm", "PSNR/SSIM/LPIPS", "L_std", "H (/1.10)", "max>0.95"],
                    ["CF_0 Base", "21.80 / .839 / .247", "0.0004", "0.998", "0.0%"],
                    ["CF_1 Isup+Iaux", "22.06 / .838 / .234", "0.0681", "1.097", "0.0%"],
                    ["CF_2 SNR+Attn", "21.79 / .840 / .243", "0.0006", "1.061", "0.0%"],
                    ["CF_3 GDivOnly", "22.02 / .843 / .247", "0.0005", "0.850", "0.0%"],
                    ["CF_4 Full", "21.95 / .835 / .236", "0.0643", "1.095", "0.0%"],
                ], [0.88 * inch, 1.13 * inch, 0.50 * inch, 0.52 * inch, 0.50 * inch], bold_rows=[2], font_size=5.45, vpad=0.98),
                Paragraph("Note: 40ep CF_Full (D) saturates to H=0.025 (95.5% max>0.95); Full600 L_RST to H=0.014 (97.6%).", s_tbl_note),
            ]))
        elif idx == 13:
            story.append(KeepTogether([
                Paragraph(TC["Tab10"], s_tbl_cap),
                ieee_table([
                    ["Model", "LIME(10)", "DICM(69)", "MEF(17)", "NPE(8)", "VV(24)", "Mean-5"],
                    ["Raw Input", "19.0/.700", "20.1/.678", "21.2/.598", "16.7/.741", "11.4/.526", "17.7/.648"],
                    ["Retinexformer", "15.8/.650", "16.0/.606", "13.6/.645", "13.1/.449", "9.6/.357", "13.6/.541"],
                    ["L_RST-384+EG", "20.8/.709", "21.0/.694", "27.2/.646", "17.8/.707", "17.6/.456", "20.9/.642"],
                    ["L_RST-Ep94+EG", "21.1/.717", "21.0/.700", "26.7/.647", "18.0/.706", "17.5/.463", "20.9/.646"],
                    ["L_RST+ISP(v1)", "19.3/.753", "20.0/.715", "24.1/.696", "17.0/.657", "16.3/.466", "19.3/.658"],
                    ["CrossDom+Crisp", "17.6/.736", "17.1/.709", "19.0/.709", "15.5/.683", "10.9/.497", "16.0/.667"],
                    ["DCDM+Deblk+Crisp", "18.9/.733", "17.4/.712", "19.7/.704", "14.6/.682", "11.3/.496", "16.4/.666"],
                    ["F600+Deblk+Crisp", "19.4/.742", "17.8/.718", "20.4/.712", "14.9/.678", "11.9/.504", "16.9/.671"],
                ], [0.76 * inch, 0.46 * inch, 0.47 * inch, 0.46 * inch, 0.46 * inch, 0.46 * inch, 0.46 * inch], bold_rows=[6, 7, 8], font_size=5.0, vpad=0.92),
            ]))
            story.append(fig_block("Results/phase3_pareto.png", "Fig. 16. Accuracy–efficiency Pareto frontier (PSNR vs. GMACs and Params) across HybridMIRNet variants and literature baselines.", width=COL_W, max_h=1.56 * inch))
            story.append(KeepTogether([
                Paragraph(TC["Tab11"], s_tbl_cap),
                ieee_table([
                    ["600×400 Variant", "Params (M)", "GMACs", "GPU Time (ms)", "VRAM (MB)"],
                    ["Config A (Curve)", "0.074", "12.15", "63.1", "190.3"],
                    ["Config B (MIRNet)", "32.21", "1,780.3", "2,432.7", "902.2"],
                    ["Config D (Hybrid)", "32.56", "1,861.6", "2,657.0", "1,201.5"],
                    ["L_MIR (Ours)", "5.48", "326.8", "873.0", "617.7"],
                    ["L_RST (Ours)", "2.89", "156.6", "781.0", "821.3"],
                ], [1.05 * inch, 0.56 * inch, 0.62 * inch, 0.68 * inch, 0.62 * inch], bold_rows=[4, 5], font_size=5.85, vpad=1.4),
            ]))
            story.append(KeepTogether([
                Paragraph("TABLE XII-A: Short-Budget Same-Split SOTA (40ep, 128×128; L_MIR Distilled)", s_tbl_cap),
                ieee_table([
                    ["Model", "Params (M)", "val35 (P/S/L)", "eval15 (P/S/L)"],
                    ["Raw Input", "—", "7.18 / 0.152 / 0.582", "7.77 / 0.191 / 0.560"],
                    ["SNR-Net (nframes=5, 40ep)", "39.12", "21.07 / 0.814 / 0.280", "19.60 / 0.768 / 0.274"],
                    ["Retinexformer (40ep)", "1.61", "21.68 / 0.827 / 0.240", "20.34 / 0.786 / 0.228"],
                    ["L_MIR (40ep, 3-seed, dist.)", "5.48", "22.63 / 0.855 / 0.183", "21.00 / 0.809 / 0.186"],
                ], [1.18 * inch, 0.55 * inch, 0.90 * inch, 0.90 * inch], bold_rows=[4], font_size=5.45, vpad=1.25),
                Paragraph("TABLE XII-B: ExDark Detection (695 val; YOLOv8n mAP@0.5)", s_tbl_cap),
                ieee_table([
                    ["Zero-Shot COCO", "mAP@0.5", "Fine-Tuned (15ep@384)", "mAP@0.5"],
                    ["Raw Input", "47.36%", "Raw Input", "64.91%"],
                    ["Retinexformer (LOLv1)", "40.16%", "L_RST + ExpGate", "64.27%"],
                    ["L_MIR (120ep EMA)", "38.88%", "Gap vs. Raw", "-0.64%"],
                ], [1.02 * inch, 0.52 * inch, 1.45 * inch, 0.54 * inch], bold_rows=[], font_size=5.35, vpad=1.15),
            ]))

    for p in ipc.SECTIONS["VI_Discussion_Limitations_Conclusion"]:
        if p == "<i>VI. Discussion</i>":
            add_heading(story, "VI. DISCUSSION", s_h1, min_space=65.0)
        elif p == "<i>VII. Limitations</i>":
            add_heading(story, "VII. LIMITATIONS", s_h1, min_space=65.0)
        elif p == "<i>VIII. Conclusion</i>":
            add_heading(story, "VIII. CONCLUSION", s_h1, min_space=65.0)
        else:
            story.append(Paragraph(p, s_body))

    add_heading(story, "REFERENCES", s_h1, min_space=70.0)
    refs = [
        "[1] E. H. Land, \"The Retinex theory of color vision,\" <i>Sci. Am.</i>, vol. 237, no. 6, pp. 108–129, 1977.",
        "[2] X. Guo, Y. Li, and H. Ling, \"LIME: Low-light image enhancement via illumination map estimation,\" <i>IEEE Trans. Image Process.</i>, vol. 26, no. 2, pp. 982–993, 2017.",
        "[3] C. Guo et al., \"Zero-reference deep curve estimation for low-light image enhancement,\" in <i>Proc. CVPR</i>, 2020, pp. 1780–1789.",
        "[4] C. Li, C. Guo, and C. C. Loy, \"Learning to enhance low-light image via zero-reference deep curve estimation,\" <i>IEEE TPAMI</i>, vol. 44, no. 8, pp. 4225–4238, 2022.",
        "[5] S. W. Zamir et al., \"Learning enriched features for real image restoration and enhancement,\" in <i>Proc. ECCV</i>, 2020, pp. 492–511.",
        "[6] S. W. Zamir et al., \"Restormer: Efficient Transformer for high-resolution image restoration,\" in <i>Proc. CVPR</i>, 2022, pp. 5728–5739.",
        "[7] Y. Cai et al., \"Retinexformer: One-stage Retinex-based Transformer for low-light image enhancement,\" in <i>Proc. ICCV</i>, 2023, pp. 12504–12513.",
        "[8] X. Xu et al., \"SNR-aware low-light image enhancement,\" in <i>Proc. CVPR</i>, 2022, pp. 17714–17724.",
        "[9] J. Wang, K. C. K. Chan, and C. C. Loy, \"Exploring CLIP for assessing the look and feel of images,\" in <i>Proc. AAAI</i>, 2023, pp. 2555–2563.",
        "[10] A. Mittal, A. K. Moorthy, and A. C. Bovik, \"No-reference image quality assessment in the spatial domain,\" <i>IEEE TIP</i>, vol. 21, no. 12, pp. 4695–4708, 2012.",
        "[11] C. Wei et al., \"Deep Retinex decomposition for low-light enhancement,\" in <i>Proc. BMVC</i>, 2018.",
        "[12] Y. Zhang, J. Zhang, and X. Guo, \"Kindling the darkness: A practical low-light image enhancer,\" in <i>Proc. ACM MM</i>, 2019, pp. 1632–1640.",
        "[13] W. Wu et al., \"URetinex-Net: Retinex-based deep unfolding network for low-light image enhancement,\" in <i>Proc. CVPR</i>, 2022, pp. 5901–5910.",
        "[14] Y. Jiang et al., \"EnlightenGAN: Deep light enhancement without paired supervision,\" <i>IEEE TIP</i>, vol. 30, pp. 2340–2349, 2021.",
        "[15] L. Ma et al., \"Toward fast, flexible, and robust low-light image enhancement,\" in <i>Proc. CVPR</i>, 2022, pp. 5637–5646.",
        "[16] Z. Fu, Y. Yang, X. Tu, Y. Huang, X. Ding, and K.-K. Ma, \"Learning a simple low-light image enhancer from paired low-light instances,\" in <i>Proc. CVPR</i>, 2023, pp. 22252–22261.",
        "[17] Z. Liang, C. Li, S. Zhou, R. Feng, and C. C. Loy, \"Iterative prompt learning for unsupervised backlit image enhancement,\" in <i>Proc. CVPR</i>, 2023, pp. 8094–8103.",
        "[18] S. Yang, M. Ding, Y. Wu, Z. Li, and J. Zhang, \"Implicit neural representation for cooperative low-light image enhancement,\" in <i>Proc. ICCV</i>, 2023, pp. 12918–12927.",
        "[19] W. Wang, H. Yang, J. Fu, and J. Liu, \"Zero-reference low-light enhancement via physical quadruple priors,\" in <i>Proc. CVPR</i>, 2024, pp. 26057–26066.",
        "[20] J. Hou, Z. Zhu, J. Hou, H. Liu, H. Zeng, and H. Yuan, \"Global structure-aware diffusion process for low-light image enhancement,\" in <i>Proc. NeurIPS</i>, 2023.",
        "[21] Q. Yan et al., \"HVI: A new color space for low-light image enhancement,\" in <i>Proc. CVPR</i>, 2025.",
        "[22] S. W. Zamir et al., \"Learning enriched features for fast image restoration and enhancement,\" <i>IEEE TPAMI</i>, vol. 45, no. 2, pp. 1934–1948, 2023.",
        "[23] Z. Wang et al., \"Uformer: A general U-shaped Transformer for image restoration,\" in <i>Proc. CVPR</i>, 2022, pp. 17683–17693.",
        "[24] T. Wang et al., \"Ultra-high-definition low-light image enhancement: A benchmark and Transformer-based method,\" in <i>Proc. AAAI</i>, 2023, pp. 2654–2662.",
        "[25] P.-G. Jing et al., \"MacNet: Multi-scale alternating compensation network with illumination smoothness for low-light image enhancement,\" <i>IEEE Trans. Multimedia</i>, vol. 28, pp. 13031–13042, 2026.",
        "[26] Z. Wang et al., \"Image quality assessment: From error visibility to structural similarity,\" <i>IEEE TIP</i>, vol. 13, no. 4, pp. 600–612, 2004.",
        "[27] C. Lee, C. Lee, and C.-S. Kim, \"Contrast enhancement based on layered difference representation of 2D histograms,\" <i>IEEE TIP</i>, vol. 22, no. 12, pp. 5372–5384, 2013.",
        "[28] S. Wang, J. Zheng, H.-M. Hu, and B. Li, \"Naturalness preserved enhancement algorithm for non-uniform illumination images,\" <i>IEEE TIP</i>, vol. 22, no. 9, pp. 3538–3548, 2013.",
        "[29] K. Ma, K. Zeng, and Z. Wang, \"Perceptual quality assessment for multi-exposure image fusion,\" <i>IEEE TIP</i>, vol. 24, no. 11, pp. 3345–3356, 2015.",
        "[30] V. Vonikakis, \"Busting image enhancement and tone-mapping algorithms: A collection of the most challenging cases,\" Dataset, 2022.",
        "[31] R. Zhang et al., \"The unreasonable effectiveness of deep features as a perceptual metric,\" in <i>Proc. CVPR</i>, 2018, pp. 586–595.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story)
    shutil.copy2(OUT_PDF, OUT_PDF_10)
    print(f"Built {OUT_PDF} and {OUT_PDF_10} across {doc.page} pages; remaining floats: {len(doc._float_queue)}")
    if doc._float_queue:
        print("WARNING unplaced floats:", [x[0] for x in doc._float_queue])


if __name__ == "__main__":
    build_pdf()
