from pathlib import Path
import math
import textwrap

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "model_architecture_brief"
DIAGRAM_PATH = WORK_DIR / "twostage_architecture.png"
DOCX_PATH = OUTPUT_DIR / "TwoStageMLDynED_Architecture_and_Design_Rationale.docx"


COLORS = {
    "navy": "0B2545",
    "blue": "2E74B5",
    "blue_dark": "1F4D78",
    "blue_fill": "E8EEF5",
    "gray_fill": "F4F6F9",
    "gray": "64748B",
    "ink": "202124",
    "green": "0F766E",
    "green_fill": "E9F5F2",
    "gold": "9A6700",
    "gold_fill": "FFF6D8",
    "border": "D7DEE8",
    "white": "FFFFFF",
}


def rgb(value):
    return RGBColor.from_string(value)


def set_run_font(run, name="Calibri", size=11, color="202124", bold=None,
                 italic=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = rgb(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    return run


def set_style_font(style, name, size, color, bold=None, italic=None):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.color.rgb = rgb(color)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    rpr = style._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)


def set_keep(paragraph, keep_next=False, keep_together=False):
    ppr = paragraph._p.get_or_add_pPr()
    if keep_next:
        ppr.append(OxmlElement("w:keepNext"))
    if keep_together:
        ppr.append(OxmlElement("w:keepLines"))
    ppr.append(OxmlElement("w:widowControl"))


def add_paragraph_shading(paragraph, fill):
    ppr = paragraph._p.get_or_add_pPr()
    existing = ppr.find(qn("w:shd"))
    if existing is not None:
        ppr.remove(existing)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def add_paragraph_left_border(paragraph, color, size=18, space=8):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), str(space))
    left.set(qn("w:color"), color)
    pbdr.append(left)


def add_right_tab(paragraph, position_dxa=9360):
    ppr = paragraph._p.get_or_add_pPr()
    tabs = ppr.find(qn("w:tabs"))
    if tabs is None:
        tabs = OxmlElement("w:tabs")
        ppr.append(tabs)
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "right")
    tab.set(qn("w:pos"), str(position_dxa))
    tabs.append(tab)


def add_page_field(paragraph):
    run = paragraph.add_run("Page ")
    set_run_font(run, size=8.5, color=COLORS["gray"])
    field_run = paragraph.add_run()
    set_run_font(field_run, size=8.5, color=COLORS["gray"])
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    field_run._r.extend([begin, instr, separate, placeholder, end])


def create_numbering(doc, kind):
    numbering = doc.part.numbering_part.element
    abstract_ids = [
        int(node.get(qn("w:abstractNumId")))
        for node in numbering.findall(qn("w:abstractNum"))
    ]
    num_ids = [
        int(node.get(qn("w:numId")))
        for node in numbering.findall(qn("w:num"))
    ]
    abstract_id = max(abstract_ids, default=-1) + 1
    num_id = max(num_ids, default=0) + 1

    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)

    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    level.append(start)
    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), "bullet" if kind == "bullet" else "decimal")
    level.append(num_fmt)
    level_text = OxmlElement("w:lvlText")
    level_text.set(qn("w:val"), "•" if kind == "bullet" else "%1.")
    level.append(level_text)
    level_jc = OxmlElement("w:lvlJc")
    level_jc.set(qn("w:val"), "left")
    level.append(level_jc)

    ppr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "540")
    tabs.append(tab)
    ppr.append(tabs)
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "540")
    indent.set(qn("w:hanging"), "270")
    ppr.append(indent)
    level.append(ppr)

    rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Calibri")
    fonts.set(qn("w:hAnsi"), "Calibri")
    rpr.append(fonts)
    level.append(rpr)
    abstract.append(level)
    # All abstractNum definitions must precede concrete num instances in
    # numbering.xml. Word otherwise falls back to a continuous decimal list.
    first_num = numbering.find(qn("w:num"))
    if first_num is None:
        numbering.append(abstract)
    else:
        numbering.insert(numbering.index(first_num), abstract)

    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), str(abstract_id))
    num.append(abstract_ref)
    numbering.append(num)
    return num_id


def apply_numbering(paragraph, num_id):
    ppr = paragraph._p.get_or_add_pPr()
    num_pr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num = OxmlElement("w:numId")
    num.set(qn("w:val"), str(num_id))
    num_pr.extend([ilvl, num])
    ppr.append(num_pr)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.25
    set_keep(paragraph, keep_together=True)


def add_labeled_list_item(doc, num_id, label, body):
    p = doc.add_paragraph()
    apply_numbering(p, num_id)
    set_run_font(p.add_run(label + " "), size=11, color=COLORS["navy"], bold=True)
    set_run_font(p.add_run(body), size=11, color=COLORS["ink"])
    return p


def font_path(bold=False):
    candidates = [
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def load_font(size, bold=False):
    path = font_path(bold=bold)
    if path:
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_centered_lines(draw, box, title, body, title_font, body_font,
                        title_fill, body_fill, body_width=28):
    x1, y1, x2, y2 = box
    body_lines = textwrap.wrap(body, width=body_width) if body else []
    line_gap = 8
    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    title_h = title_bbox[3] - title_bbox[1]
    body_heights = []
    for line in body_lines:
        bbox = draw.textbbox((0, 0), line, font=body_font)
        body_heights.append(bbox[3] - bbox[1])
    body_h = sum(body_heights) + max(0, len(body_lines) - 1) * 4
    total_h = title_h + (line_gap if body_lines else 0) + body_h
    y = y1 + (y2 - y1 - total_h) / 2
    title_w = title_bbox[2] - title_bbox[0]
    draw.text(((x1 + x2 - title_w) / 2, y), title, font=title_font,
              fill=title_fill)
    y += title_h + line_gap
    for line, line_h in zip(body_lines, body_heights):
        bbox = draw.textbbox((0, 0), line, font=body_font)
        line_w = bbox[2] - bbox[0]
        draw.text(((x1 + x2 - line_w) / 2, y), line, font=body_font,
                  fill=body_fill)
        y += line_h + 4


def draw_arrow(draw, start, end, color, width=7, dashed=False):
    x1, y1 = start
    x2, y2 = end
    if dashed:
        length = math.hypot(x2 - x1, y2 - y1)
        if length > 0:
            ux, uy = (x2 - x1) / length, (y2 - y1) / length
            cursor = 0.0
            while cursor < max(0.0, length - 22):
                seg_end = min(cursor + 22, length - 22)
                draw.line((x1 + ux * cursor, y1 + uy * cursor,
                           x1 + ux * seg_end, y1 + uy * seg_end),
                          fill=color, width=width)
                cursor += 38
    else:
        draw.line((x1, y1, x2, y2), fill=color, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    head = 20
    wing = 0.58
    points = [
        (x2, y2),
        (x2 - head * math.cos(angle - wing), y2 - head * math.sin(angle - wing)),
        (x2 - head * math.cos(angle + wing), y2 - head * math.sin(angle + wing)),
    ]
    draw.polygon(points, fill=color)


def draw_box(draw, box, title, body, fill, outline, title_color=None,
             body_color="344054", radius=20, body_width=24):
    title_color = title_color or COLORS["navy"]
    draw.rounded_rectangle(box, radius=radius, fill="#" + fill,
                           outline="#" + outline, width=4)
    draw_centered_lines(
        draw, box, title, body, load_font(34, bold=True), load_font(25),
        "#" + title_color, "#" + body_color, body_width=body_width,
    )


def build_diagram(path):
    width, height = 1800, 770
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    label_font = load_font(30, bold=True)
    small_font = load_font(24)

    draw.text((42, 20), "INFERENCE - read only", font=label_font,
              fill="#" + COLORS["blue"])

    main_y1, main_y2 = 100, 360
    boxes = {
        "input": (40, 135, 190, 325),
        "stage1": (255, main_y1, 565, main_y2),
        "gate": (630, main_y1, 880, main_y2),
        "stage2": (945, main_y1, 1265, main_y2),
        "decision": (1330, main_y1, 1640, main_y2),
        "output": (1690, 145, 1770, 315),
    }

    draw_box(draw, boxes["input"], "x_t", "raw feature row", COLORS["gray_fill"],
             COLORS["border"], body_width=14)
    draw_box(draw, boxes["stage1"], "Stage 1: route", "decayed feature micro-clusters\nproduce cluster scores s_j",
             COLORS["blue_fill"], COLORS["blue"], body_width=27)
    draw_box(draw, boxes["gate"], "Adaptive gate", "score floor union top-r\nselects plausible clusters",
             COLORS["gold_fill"], COLORS["gold"], title_color=COLORS["gold"],
             body_width=24)
    draw_box(draw, boxes["stage2"], "Stage 2: discriminate", "sparse-RMS input plus per-label\nonline logistic models p_l",
             COLORS["green_fill"], COLORS["green"], title_color=COLORS["green"],
             body_width=29)
    draw_box(draw, boxes["decision"], "Couple + decide", "I[cluster in G] * s_j^gamma * p_l\nthen adaptive thresholds",
             COLORS["gray_fill"], COLORS["navy"], body_width=30)
    draw_box(draw, boxes["output"], "y_hat", "labels", COLORS["navy"],
             COLORS["navy"], title_color=COLORS["white"], body_color=COLORS["white"],
             body_width=8)

    arrow_color = "#" + COLORS["navy"]
    draw_arrow(draw, (190, 230), (255, 230), arrow_color)
    draw_arrow(draw, (565, 230), (630, 230), arrow_color)
    draw_arrow(draw, (880, 230), (945, 230), arrow_color)
    draw_arrow(draw, (1265, 230), (1330, 230), arrow_color)
    draw_arrow(draw, (1640, 230), (1690, 230), arrow_color)

    draw.text((42, 428), "LEARNING + STRUCTURAL ADAPTATION - after y_t arrives",
              font=label_font, fill="#" + COLORS["blue"])
    lower_boxes = {
        "labels": (40, 505, 255, 705),
        "stats": (330, 485, 730, 725),
        "partition": (805, 485, 1190, 725),
        "migration": (1265, 485, 1760, 725),
    }
    draw_box(draw, lower_boxes["labels"], "y_t", "revealed labels", COLORS["gray_fill"],
             COLORS["border"], body_width=18)
    draw_box(draw, lower_boxes["stats"], "Affinity + drift evidence",
             "decayed co-occurrence, global fitness,\nand local cohesion Hoeffding triggers",
             COLORS["blue_fill"], COLORS["blue"], body_width=36)
    draw_box(draw, lower_boxes["partition"], "Adaptive label partition",
             "Louvain or greedy modularity;\nmaximum cluster size 12",
             COLORS["gold_fill"], COLORS["gold"], title_color=COLORS["gold"],
             body_width=33)
    draw_box(draw, lower_boxes["migration"], "State continuity",
             "remap micro-cluster meta state; preserve IDs;\nwarm-start affected label learners",
             COLORS["green_fill"], COLORS["green"], title_color=COLORS["green"],
             body_width=42)
    draw_arrow(draw, (255, 605), (330, 605), arrow_color)
    draw_arrow(draw, (730, 605), (805, 605), arrow_color)
    draw_arrow(draw, (1190, 605), (1265, 605), arrow_color)

    dashed = "#" + COLORS["gray"]
    draw_arrow(draw, (1000, 485), (760, 360), dashed, width=5, dashed=True)
    draw_arrow(draw, (1510, 485), (1105, 360), dashed, width=5, dashed=True)
    draw.text((690, 398), "partition", font=small_font, fill=dashed)
    draw.text((1180, 408), "migration", font=small_font, fill=dashed)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True, dpi=(220, 220))


def configure_styles(doc):
    normal = doc.styles["Normal"]
    set_style_font(normal, "Calibri", 11, COLORS["ink"])
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    title = doc.styles["Title"]
    set_style_font(title, "Calibri", 24, COLORS["navy"], bold=True)
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(4)
    title.paragraph_format.line_spacing = 1.0
    title_ppr = title._element.get_or_add_pPr()
    title_border = title_ppr.find(qn("w:pBdr"))
    if title_border is not None:
        title_ppr.remove(title_border)

    subtitle = doc.styles["Subtitle"]
    set_style_font(subtitle, "Calibri", 11.5, COLORS["gray"])
    subtitle.paragraph_format.space_before = Pt(0)
    subtitle.paragraph_format.space_after = Pt(8)
    subtitle.paragraph_format.line_spacing = 1.1

    h1 = doc.styles["Heading 1"]
    set_style_font(h1, "Calibri", 16, COLORS["blue"], bold=True)
    h1.paragraph_format.space_before = Pt(18)
    h1.paragraph_format.space_after = Pt(10)
    h1.paragraph_format.line_spacing = 1.0

    h2 = doc.styles["Heading 2"]
    set_style_font(h2, "Calibri", 13, COLORS["blue"], bold=True)
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(7)
    h2.paragraph_format.line_spacing = 1.0

    h3 = doc.styles["Heading 3"]
    set_style_font(h3, "Calibri", 12, COLORS["blue_dark"], bold=True)
    h3.paragraph_format.space_before = Pt(10)
    h3.paragraph_format.space_after = Pt(5)
    h3.paragraph_format.line_spacing = 1.0

    caption = doc.styles["Caption"]
    set_style_font(caption, "Calibri", 8.5, COLORS["gray"], italic=True)
    caption.paragraph_format.space_before = Pt(2)
    caption.paragraph_format.space_after = Pt(6)
    caption.paragraph_format.line_spacing = 1.0

    for name, base in (("Brief Kicker", "Normal"), ("Source Note", "Normal")):
        if name not in [style.name for style in doc.styles]:
            doc.styles.add_style(name, 1)
        style = doc.styles[name]
        style.base_style = doc.styles[base]
    kicker = doc.styles["Brief Kicker"]
    set_style_font(kicker, "Calibri", 8.5, COLORS["blue"], bold=True)
    kicker.paragraph_format.space_before = Pt(0)
    kicker.paragraph_format.space_after = Pt(3)
    kicker.paragraph_format.line_spacing = 1.0
    source = doc.styles["Source Note"]
    set_style_font(source, "Calibri", 7.5, COLORS["gray"], italic=True)
    source.paragraph_format.space_before = Pt(5)
    source.paragraph_format.space_after = Pt(0)
    source.paragraph_format.line_spacing = 1.0


def configure_section(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    add_right_tab(p)
    set_run_font(p.add_run("TwoStageMLDynED"), size=8.5,
                 color=COLORS["gray"], bold=True)
    set_run_font(p.add_run("\tArchitecture and design rationale"), size=8.5,
                 color=COLORS["gray"])

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    add_page_field(fp)


def add_heading(doc, text, level, page_start=False):
    p = doc.add_paragraph(text, style=f"Heading {level}")
    if page_start:
        p.paragraph_format.space_before = Pt(0)
    set_keep(p, keep_next=True, keep_together=True)
    return p


def add_callout(doc, label, body, fill=None, accent=None):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.14)
    p.paragraph_format.right_indent = Inches(0.14)
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.18
    add_paragraph_shading(p, fill or COLORS["gray_fill"])
    add_paragraph_left_border(p, accent or COLORS["blue"], size=18, space=8)
    set_run_font(p.add_run(label + " "), size=11, color=COLORS["navy"], bold=True)
    set_run_font(p.add_run(body), size=11, color=COLORS["ink"])
    set_keep(p, keep_together=True)
    return p


def build_document():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    build_diagram(DIAGRAM_PATH)

    doc = Document()
    configure_styles(doc)
    configure_section(doc.sections[0])
    doc.core_properties.title = "TwoStageMLDynED: Architecture and Design Rationale"
    doc.core_properties.subject = "Two-page technical architecture brief"
    doc.core_properties.keywords = (
        "multi-label stream classification, micro-clusters, label clustering, "
        "conditional computation, concept drift"
    )

    bullet_num = create_numbering(doc, "bullet")
    decimal_num = create_numbering(doc, "decimal")

    kicker = doc.add_paragraph("TECHNICAL ARCHITECTURE BRIEF", style="Brief Kicker")
    set_keep(kicker, keep_next=True)
    title = doc.add_paragraph("TwoStageMLDynED", style="Title")
    set_keep(title, keep_next=True)
    subtitle = doc.add_paragraph(
        "Architecture and design rationale for adaptive multi-label stream classification",
        style="Subtitle",
    )
    set_keep(subtitle, keep_next=True)

    meta = doc.add_paragraph()
    meta.paragraph_format.space_before = Pt(0)
    meta.paragraph_format.space_after = Pt(8)
    meta.paragraph_format.line_spacing = 1.0
    set_run_font(meta.add_run("MODEL CLASS  "), size=8.5, color=COLORS["blue"], bold=True)
    set_run_font(meta.add_run("Prequential two-stage label-cluster classifier"),
                 size=8.5, color=COLORS["gray"])

    add_callout(
        doc,
        "Core idea.",
        "Separate routing from discrimination. A decayed micro-cluster layer predicts "
        "which label groups are plausible; a conditional binary-relevance layer then "
        "scores only labels inside that gate. The partition, learners, gate width, and "
        "decision thresholds all adapt online after each prediction.",
    )

    picture_p = doc.add_paragraph()
    picture_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture_p.paragraph_format.space_before = Pt(1)
    picture_p.paragraph_format.space_after = Pt(0)
    picture_run = picture_p.add_run()
    picture_run.add_picture(str(DIAGRAM_PATH), width=Inches(6.5))
    inline = picture_p._p.xpath(".//wp:inline")
    if inline:
        doc_pr = inline[0].find(qn("wp:docPr"))
        if doc_pr is not None:
            doc_pr.set(
                "descr",
                "TwoStageMLDynED inference pipeline and post-label structural adaptation loop",
            )
    set_keep(picture_p, keep_together=True)

    caption = doc.add_paragraph(
        "Figure 1. Read-only inference (top) and the update path that begins when the true labels arrive (bottom).",
        style="Caption",
    )
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_keep(caption, keep_next=True)

    add_heading(doc, "How to read the pipeline", 2)
    add_labeled_list_item(
        doc, bullet_num, "Stage 1 routes.",
        "Online feature statistics and fading micro-clusters estimate an activation "
        "score for every current label cluster from the three nearest mature prototypes.",
    )
    add_labeled_list_item(
        doc, bullet_num, "The gate protects recall.",
        "It takes the union of clusters scoring at least 0.05 and an adaptive top-r set. "
        "The extra top-r path prevents an empty or overly narrow gate when Stage 1 is uncertain.",
    )
    add_labeled_list_item(
        doc, bullet_num, "Stage 2 resolves labels.",
        "Separate sparse-RMS features feed per-label online logistic models only inside "
        "the gate. For label l in cluster j, the emitted score is "
        "I[j in G] * s_j^gamma * p_l; adaptive per-label thresholds produce the binary output.",
    )
    add_labeled_list_item(
        doc, bullet_num, "The trade-off is observable.",
        "Diagnostics separate Stage-1 routing misses from Stage-2 decision misses and "
        "report labels scored and trained, partition events, migrations, and trigger fires. "
        "Flat, frozen, random-partition, soft-gate, and gamma variants isolate each contribution.",
    )

    add_callout(
        doc,
        "Default operating point.",
        "k=3 mature neighbors; maturity weight=3; feature decay=0.25; label-structure "
        "decay=0.001; gate floor=0.05; margin=1; gamma=1; maximum label-cluster size=12; "
        "thresholds start at 0.5.",
        fill=COLORS["gold_fill"],
        accent=COLORS["gold"],
    )

    page2_heading = add_heading(doc, "Learning and adaptation", 1, page_start=True)
    page2_heading.paragraph_format.page_break_before = True
    intro = doc.add_paragraph(
        "Each stream item is processed test-then-train. predict_detailed(x_t) freezes the "
        "partition, gate, scores, and decision in a prediction trace; learn_one(x_t, y_t) "
        "reuses that same trace after y_t is revealed, preventing look-ahead and keeping "
        "calibration tied to scores that were actually emitted."
    )
    set_keep(intro, keep_together=True)

    add_labeled_list_item(
        doc, decimal_num, "Update the feature prototypes.",
        "Stage 1 absorbs the row into the nearest compatible mature or immature "
        "micro-cluster when its projected radius stays within theta; otherwise it creates "
        "a new prototype. Feature geometry fades quickly (default decay 0.25).",
    )
    add_labeled_list_item(
        doc, decimal_num, "Train conditionally.",
        "Stage 2 updates every label learner in each true-active cluster, using positive "
        "and within-cluster negative targets, while unrelated clusters receive no update. "
        "The gate-width tracker then observes the true active-cluster count.",
    )
    add_labeled_list_item(
        doc, decimal_num, "Accumulate label structure.",
        "Revealed labels update slowly decayed pair and marginal masses. Their normalized "
        "affinity, C_ij / sqrt(N_i N_j), is the graph used for label clustering.",
    )
    add_labeled_list_item(
        doc, decimal_num, "Detect structural drift.",
        "Weighted one-sided Hoeffding tests watch global partition fitness and local "
        "cluster cohesion. A local drop attempts a split first; a global drop triggers a "
        "full Louvain (or greedy-modularity) repartition, capped at 12 labels per cluster.",
    )
    add_labeled_list_item(
        doc, decimal_num, "Migrate instead of resetting.",
        "The model preserves stable cluster IDs where possible, remaps Stage-1 meta state, "
        "and warm-starts affected label learners with a 2x learning-rate burst for 20 updates. "
        "Incompatible threshold history is cleared, but learned thresholds are retained.",
    )

    add_heading(doc, "Why these design choices", 1)
    add_labeled_list_item(
        doc, bullet_num, "Two-stage conditional computation.",
        "Coarse routing exploits label dependencies and reduces the number of label models "
        "scored and trained; fine learners preserve label-specific decisions inside relevant contexts.",
    )
    add_labeled_list_item(
        doc, bullet_num, "Separated time scales and feature paths.",
        "Fast prototype fading follows geometric drift, while slow label-affinity decay "
        "avoids unstable repartitioning. Cumulative scalers keep learned coordinates from moving abruptly.",
    )
    add_labeled_list_item(
        doc, bullet_num, "Recall-aware safeguards.",
        "Threshold-union-top-r gating and a one-cluster margin reduce irreversible Stage-1 "
        "misses. Decision thresholds optimize precision-leaning example F0.5 subject to a recall floor.",
    )
    add_labeled_list_item(
        doc, bullet_num, "Sparse, stable online learning.",
        "Stage 2 uses its own sparse-RMS transform, a scale floor, and clipping so zeros stay "
        "sparse and newly active features cannot create extreme first gradients.",
    )
    add_labeled_list_item(
        doc, bullet_num, "Continuity under drift.",
        "Selective state migration retains useful decision boundaries and limits the blast "
        "radius of structural changes; the short learning-rate burst restores plasticity where context changed.",
    )
    doc.save(DOCX_PATH)
    print(DOCX_PATH)


if __name__ == "__main__":
    build_document()
