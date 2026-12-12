"""Build the coding-challenge slides on top of the course template.

Usage: python build_slides.py [out.pptx]   (needs python-pptx, numpy, Pillow; reads eurosat_cache/ for the class examples)
"""
import copy, csv, io, json, sys
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "presentation/2026-MCS-Machine_Learning-Master-Template.pptx"
OUT = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "presentation/coding_challenge_slides_draft.pptx")
FINAL = REPO / "final_submission"  # final runs: #22 small, #28 medium

FONT = "Titillium Web"
GREEN_D, GREEN, GREEN_M, GREEN_L = (RGBColor.from_string(c) for c in ("115C2E", "249662", "54A47C", "8FBFA9"))
TINT = RGBColor.from_string("EAF3EE")
TABLE_GREEN = RGBColor.from_string("007B00")  # the template table's summary row
ORANGE = RGBColor.from_string("ED904B")
TEXT = RGBColor.from_string("1A1A1A")
MUTED = RGBColor.from_string("595959")
GRID = RGBColor.from_string("D9D9D9")
WHITE = RGBColor.from_string("FFFFFF")

X0, W, Y0 = 0.76, 12.0, 1.8  # content area, inches


def class_examples():
    """One true-colour EuroSAT example per class (B4, B3, B2; dataset-wide 2nd to 98th percentile stretch)."""
    cache = REPO / "eurosat_cache"
    X = np.load(cache / "X_ms.npy", mmap_mode="r")  # (27000, 64, 64, 13) uint16, B8A stored last
    sample = np.asarray(X[::90, :, :, [3, 2, 1]]).astype(np.float32)
    lo, hi = np.percentile(sample, 2, axis=(0, 1, 2)), np.percentile(sample, 98, axis=(0, 1, 2))
    picks = [50, 3200, 6050, 9000, 11750, 14150, 16000, 18600, 21650, 24050]  # chosen by eye, one per class
    out = []
    for i in picks:
        a = np.asarray(X[i][:, :, [3, 2, 1]]).astype(np.float32)
        img = Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        buf.seek(0)
        out.append(buf)
    return out


prs = Presentation(TEMPLATE)
L_TOP = {l.name.strip(): l for l in prs.slide_layouts}["HSG - AIML Borth - Slide Top-Title"]
s_title, s_agenda, s_example, s_questions = list(prs.slides)
FOOTER_SPS = [sp._element for sp in s_agenda.shapes if sp.is_placeholder
              and sp.placeholder_format.type in (PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER)]


# ---------- helpers ----------
def highlight(run):
    rPr = run._r.get_or_add_rPr()
    hl = rPr.makeelement(qn("a:highlight"), {})
    hl.append(hl.makeelement(qn("a:srgbClr"), {"val": "FFFF00"}))
    rPr.append(hl)


def style_run(run, size, color=TEXT, bold=False):
    f = run.font
    f.size, f.bold, f.name = Pt(size), bold, FONT
    f.color.rgb = color


def text(slide, x, y, w, h, paras, size=14, color=TEXT, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=0, name=None):
    """paras: list of paragraphs; each a str or a list of (text, {overrides}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = t
            style_run(r, o.get("size", size), o.get("color", color), o.get("bold", bold))
            if o.get("highlight"):
                highlight(r)
    return tb


def box(slide, x, y, w, h, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if name:
        s.name = name
    return s


def shape_text(s, paras, color=WHITE):
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0.05))
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.CENTER
        for t, o in p:
            r = para.add_run()
            r.text = t
            style_run(r, o.get("size", 13), o.get("color", color), o.get("bold", False))


def badge(slide, x, y, d, label, size, name):
    c = box(slide, x, y, d, d, fill=GREEN_D, shape=MSO_SHAPE.OVAL, name=name)
    shape_text(c, [[(label, {"bold": True, "size": size})]])


def new_slide(title, takeaway, notes):
    s = prs.slides.add_slide(L_TOP)
    for el in FOOTER_SPS:
        s.shapes._spTree.append(copy.deepcopy(el))
    for ph in list(s.placeholders):
        if ph.placeholder_format.type == PP_PLACEHOLDER.TITLE:
            ph.text_frame.text = title
        elif ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)
    text(s, X0, 1.02, W, 0.5, [takeaway], size=20, color=GREEN_D, bold=True, anchor=MSO_ANCHOR.MIDDLE, name="Takeaway")
    s.notes_slide.notes_text_frame.text = notes
    return s


def footnote(slide, t, y=6.62):
    text(slide, X0, y, W, 0.3, [t], size=10, color=MUTED, name="Footnote")


def picture(slide, src, x, y, w, h, name, alt):
    pic = slide.shapes.add_picture(src if isinstance(src, io.BytesIO) else str(src), Inches(x), Inches(y), Inches(w), Inches(h))
    pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)


def style_chart(ch, title=None, legend=False):
    ch.font.name, ch.font.size = FONT, Pt(12)
    ch.font.color.rgb = MUTED
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        style_run(ch.chart_title.text_frame.paragraphs[0].runs[0], 14, TEXT, bold=True)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size, ch.legend.font.name = Pt(12), FONT


def quiet_axis(ax, fmt=None, grid=True, line=False):
    ax.has_major_gridlines = grid
    if grid:
        ax.major_gridlines.format.line.color.rgb = GRID
        ax.major_gridlines.format.line.width = Pt(0.75)
    if line:
        ax.format.line.color.rgb = GRID
    else:
        ax.format.line.fill.background()
    if fmt:
        ax.tick_labels.number_format = fmt
        ax.tick_labels.number_format_is_linked = False
    ax.tick_labels.font.size, ax.tick_labels.font.name = Pt(12), FONT
    ax.tick_labels.font.color.rgb = MUTED


def axis_title(ax, t):
    ax.has_title = True
    ax.axis_title.text_frame.text = t
    style_run(ax.axis_title.text_frame.paragraphs[0].runs[0], 12, MUTED)


def curves_chart(slide, track, x, y, w, h):
    rows = list(csv.DictReader(open(FINAL / track / "history.csv")))
    cd = XyChartData()
    for name, col in (("Training", "train_acc"), ("Validation", "val_acc")):
        ser = cd.add_series(name)
        for r in rows:
            ser.add_data_point(int(r["epoch"]), float(r[col]))
    gf = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = "Accuracy curves"
    ch = gf.chart
    style_chart(ch, "Accuracy per epoch", legend=True)
    for ser, color in zip(ch.series, (GREEN_L, GREEN_D)):
        ser.smooth = False
        ser.format.line.color.rgb = color
        ser.format.line.width = Pt(2.5)
    va, ca = ch.value_axis, ch.category_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0.6, 1.0, 0.1
    quiet_axis(va, "0%")
    ca.minimum_scale, ca.maximum_scale, ca.major_unit = 0, 30, 5
    quiet_axis(ca, "0", grid=False, line=True)
    axis_title(ca, "Epoch")


def bar_chart(slide, x, y, w, h, cats, vals, title, fmt, colors, horizontal=False, vmin=None, vmax=None,
              label_fmt=None, name="Bar chart", hide_axis=False):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("Value", vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    style_chart(ch, title)
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.vary_by_categories = False
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = label_fmt or fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.name, dl.font.color.rgb = Pt(12), FONT, TEXT
    ser = ch.series[0]
    ser.invert_if_negative = False
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    va, ca = ch.value_axis, ch.category_axis
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    quiet_axis(va, fmt, grid=not hide_axis)
    va.visible = not hide_axis
    quiet_axis(ca, grid=False, line=True)
    if horizontal:
        ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW


def flow(slide, items, y_mid, heights, fills, w_box, name):
    """Left-to-right architecture flow; items: (label, tensor shape)."""
    n = len(items)
    gap = (W - n * w_box) / (n - 1)
    for i, ((lab, dims), hgt, fill) in enumerate(zip(items, heights, fills)):
        x = X0 + i * (w_box + gap)
        b = box(slide, x, y_mid - hgt / 2, w_box, hgt, fill=fill, radius=0.1, name=f"{name} {i + 1}")
        col = WHITE if fill in (GREEN_D, GREEN, GREEN_M) else TEXT
        shape_text(b, [[(lab, {"bold": True, "size": 13})], [(dims, {"size": 12})]], color=col)
        if i < n - 1:
            box(slide, x + w_box + gap / 2 - 0.09, y_mid - 0.1, 0.18, 0.2, fill=GREEN_L, shape=MSO_SHAPE.RIGHT_ARROW,
                name=f"{name} arrow {i + 1}")


def card(slide, x, y, w, h, heading, lines, name):
    box(slide, x, y, w, h, name=f"{name} card")
    text(slide, x + 0.2, y + 0.15, w - 0.4, 0.4, [heading], size=16, color=GREEN_D, bold=True, name=f"{name} heading")
    text(slide, x + 0.2, y + 0.6, w - 0.4, h - 0.75, lines, size=14, space_after=6, name=f"{name} body")


def stat(slide, x, y, w, number, label, color=GREEN_D, num_w=1.9, size=36, name="Stat"):
    text(slide, x, y, num_w, 0.8, [number], size=size, color=color, bold=True, anchor=MSO_ANCHOR.MIDDLE, name=f"{name} number")
    text(slide, x + num_w + 0.1, y, w - num_w - 0.1, 0.8, [label], size=14, anchor=MSO_ANCHOR.MIDDLE, name=f"{name} label")


def table(slide, x, y, widths, rows, row_h, name, summary=None):
    """Template-style table; optional green summary row spanning all columns."""
    n = len(rows) + (1 if summary else 0)
    gf = slide.shapes.add_table(n, len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * n))
    gf.name = name
    t = gf.table
    for c, wd in enumerate(widths):
        t.columns[c].width = Inches(wd)
    for r in range(n):
        t.rows[r].height = Inches(row_h)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if val:
                cell.text = val
                style_run(cell.text_frame.paragraphs[0].runs[0], 14, WHITE if r == 0 else TEXT, bold=(r == 0 or c == 0))
    if summary:
        cell = t.cell(n - 1, 0)
        cell.merge(t.cell(n - 1, len(widths) - 1))
        cell.text = summary
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = TABLE_GREEN
        style_run(cell.text_frame.paragraphs[0].runs[0], 14, WHITE, bold=True)


# ---------- 1. title slide (template) ----------
for sp in s_title.placeholders:
    if sp.placeholder_format.idx == 12:  # team members
        p = sp.text_frame.paragraphs[0]
        for r in list(p.runs):
            p._p.remove(r._r)
        for t_, hl in (("Mateo González, ", False), ("<Member 2>", True), (", ", False), ("<Member 3>", True)):
            r = p.add_run()
            r.text = t_
            if hl:
                highlight(r)
s_title.notes_slide.notes_text_frame.text = (
    "(Fill in the team name and the two other members, highlighted in yellow.)\n"
    "Hi, we are <team name>. Today we show how we sorted satellite images into ten land-cover classes, and why "
    "the hardest part was not the model but the data.")

# ---------- 2. agenda (template) ----------
body = [sp for sp in s_agenda.placeholders if sp.placeholder_format.idx == 1][0]
items = ["Who we are, and what makes this challenge hard",
         "Track 1: the medium model, a ResNet with 8.9M parameters",
         "Track 2: the small model, a CNN with 0.59M parameters",
         "What we learned, and our final submissions"]
for p, t in zip([p for p in body.text_frame.paragraphs if p.runs], items):
    p.runs[0].text = t
s_agenda.notes_slide.notes_text_frame.text = (
    "We have about ten minutes: three for the setup, three for each model, and one for the lessons and the summary.")

# ---------- 3. team ----------
s = new_slide("Team introduction", "Every experiment logged, every submission reproducible from its saved files",
              "Let us quickly introduce ourselves. (Each member says their name.)\n"
              "We worked from one shared notebook that trains both models; a single switch picks the track. We logged "
              "all 30 of our Kaggle submissions and kept the notebook, settings and weights behind each one, so we can "
              "rebuild any result.")
for i, (ini, name, hl) in enumerate([("MG", "Mateo González", False), ("?", "<Member 2>", True), ("?", "<Member 3>", True)]):
    y = Y0 + i * 1.75
    box(s, X0, y, 6.6, 1.45, name=f"Member {i + 1} card")
    badge(s, X0 + 0.3, y + 0.27, 0.9, ini, 20, f"Member {i + 1} badge")
    text(s, X0 + 1.45, y + 0.25, 4.95, 0.95, [[(name, {"highlight": hl})]], size=20, bold=True,
         anchor=MSO_ANCHOR.MIDDLE, name=f"Member {i + 1} name")
for i, (n, lab) in enumerate([("30", "Kaggle submissions, each one logged and saved so we can rebuild it"),
                              ("0.700", "public accuracy of our final small model"),
                              ("1", "notebook that trains both models")]):
    stat(s, 7.9, Y0 + 0.32 + i * 1.75, 4.86, n, lab, name=f"Team stat {i + 1}")

# ---------- 4. challenge ----------
s = new_slide("The challenge", "The catch: training images include the atmosphere, test images have it removed",
              "The task sounds simple: 64 by 64 pixel satellite images, ten classes such as forest, river or highway, "
              "and Kaggle scores us on accuracy.\n"
              "The catch is how the images were processed. Our training images are Level 1C, so they still contain the "
              "atmosphere: haze makes them brighter, especially in blue. The Kaggle test images are Level 2A, with the "
              "atmosphere removed, and they lack the cirrus band.\n"
              "Our very first model shows what that means: 98.7% on our own validation set, but only 14% on Kaggle, "
              "because it put almost every test image into the same class.")
names = ["Annual Crop", "Forest", "Herbaceous Vegetation", "Highway", "Industrial", "Pasture", "Permanent Crop",
         "Residential", "River", "Sea Lake"]
gap = (W - 10 * 1.0) / 9
for i, (nm, img) in enumerate(zip(names, class_examples())):
    x = X0 + i * (1.0 + gap)
    picture(s, img, x, Y0, 1.0, 1.0, f"Example {nm}", f"EuroSAT example image of the class {nm}, true colour")
    text(s, x - gap / 2, Y0 + 1.05, 1.0 + gap, 0.45, [nm], size=11, align=PP_ALIGN.CENTER, name=f"Label {nm}")
text(s, X0, 3.33, W, 0.3, ["One example per class from EuroSAT, shown in true colour"],
     size=10, color=MUTED, name="Examples caption")
table(s, X0, 3.85, (1.5, 3.0, 3.0),
      [("", "Training: EuroSAT", "Test: Kaggle"), ("Processing", "Level 1C: atmosphere included", "Level 2A: atmosphere removed"),
       ("Bands", "13", "12 (cirrus band B10 missing)"), ("Images", "27,000 with labels", "4,232 without labels"),
       ("File type", "GeoTIFF", "NumPy (.npy)")], 0.55, "Train vs test table")
box(s, 8.6, 3.85, 4.16, 2.75, name="First run card")
text(s, 8.85, 3.95, 3.7, 0.7, ["98.7%"], size=36, color=GREEN_D, bold=True, name="Val stat")
text(s, 8.85, 4.6, 3.7, 0.45, ["for our first model on validation"], size=14, name="Val stat label")
text(s, 8.85, 5.1, 3.7, 0.7, ["14.2%"], size=36, color=ORANGE, bold=True, name="Kaggle stat")
text(s, 8.85, 5.75, 3.7, 0.7, ["on Kaggle: it put 93% of the test images into one class"], size=14, name="Kaggle stat label")

# ---------- 5. approach ----------
s = new_slide("Our approach (both tracks)", "Most of the gain came from preparing the data, not from the model",
              "We use the same five steps for both models, and two of them do most of the work.\n"
              "First, we scale the test images with their own statistics instead of the training statistics. That "
              "alone took us from 14 to 41 percent.\n"
              "Second, during training we randomly change the brightness of each band, which imitates the difference "
              "the atmosphere makes. That took us to 70 percent.\n"
              "The dagger marks methods the course labs do not cover: augmentation, averaging over flipped copies, "
              "AdamW and the cosine schedule.")
steps = [("Use 12 bands", "Band B10 is missing from the test set, so we drop it", "Effect on Kaggle", "required"),
         ("Scale separately", "Training and test images each use their own band statistics", "Effect on Kaggle", "0.14 → 0.41"),
         ("Vary the brightness †", "Random flips, rotations and brightness changes per band", "Effect on Kaggle", "0.41 → 0.70"),
         ("Train the CNN", "Small CNN or ResNet, AdamW and cosine schedule †, 30 epochs", "Both models reach", "0.68 to 0.70"),
         ("Average predictions †", "Predict 8 flipped and rotated copies and average them", "Used in", "every run")]
bw = 2.12
gap = (W - 5 * bw) / 4
for i, (head, desc, lab, eff) in enumerate(steps):
    x = X0 + i * (bw + gap)
    box(s, x, Y0 + 0.1, bw, 3.0, name=f"Step {i + 1} card")
    badge(s, x + 0.2, Y0 + 0.3, 0.55, str(i + 1), 18, f"Step {i + 1} badge")
    text(s, x + 0.2, Y0 + 1.0, bw - 0.4, 0.75, [head], size=16, color=GREEN_D, bold=True, name=f"Step {i + 1} heading")
    text(s, x + 0.2, Y0 + 1.75, bw - 0.4, 1.3, [desc], size=14, name=f"Step {i + 1} text")
    if i < 4:
        box(s, x + bw + gap / 2 - 0.1, Y0 + 1.48, 0.2, 0.24, fill=GREEN_L, shape=MSO_SHAPE.RIGHT_ARROW, name=f"Step arrow {i + 1}")
    text(s, x, 5.2, bw, 0.3, [lab], size=11, color=MUTED, align=PP_ALIGN.CENTER, name=f"Step {i + 1} effect label")
    text(s, x, 5.5, bw, 0.5, [eff], size=20 if "→" in eff else 16, color=ORANGE if "→" in eff else GREEN_D,
         bold=True, align=PP_ALIGN.CENTER, name=f"Step {i + 1} effect")
footnote(s, "† not covered in the course labs")

# ---------- 6. medium architecture ----------
s = new_slide("Track 1: medium model", "A ResNet in the style of Lab 4, using 8.9M of the 10M parameters allowed",
              "For the medium track we built a ResNet the way Lab 4 does: residual blocks with two convolutions and a "
              "skip connection that adds the input back.\n"
              "We changed three things: the network takes all 12 bands, it halves the image size in stages 2 to 4, so "
              "a 64 pixel image ends at 4 by 4, and it uses global average pooling at the end.\n"
              "That gives 8.9 million parameters, just under the limit, and almost all of them sit in the last two "
              "stages. We train with AdamW at a learning rate of 0.001 with a cosine schedule, dropout 0.3, batch size "
              "128 and 30 epochs, and keep the epoch with the best validation accuracy.")
flow(s, [("Input", "12×64×64"), ("First conv", "64×32×32"), ("Stage 1", "64×32×32"), ("Stage 2", "128×16×16"),
         ("Stage 3", "256×8×8"), ("Stage 4", "384×4×4"), ("Pool, dropout", "384"), ("Output", "10 classes")],
     2.85, [2.0, 1.6, 1.6, 1.3, 1.05, 0.85, 0.85, 0.85],
     [TINT, GREEN_L, GREEN_M, GREEN_M, GREEN, GREEN, GREEN_D, GREEN_D], 1.25, "ResNet")
text(s, X0, 3.95, W, 0.3, ["Each stage has two residual blocks. Unlike Lab 4, we feed in 12 bands and halve the "
                           "image size in stages 2 to 4."],
     size=12, color=MUTED, align=PP_ALIGN.CENTER, name="Flow caption")
bar_chart(s, X0, 4.35, 4.6, 2.2, ["First conv", "Stage 1", "Stage 2", "Stage 3", "Stage 4", "Output"],
          [7040, 147968, 591104, 2361856, 5754624, 3850], "Where the parameters are", '#,##0,"k"',
          [GREEN_M] * 4 + [GREEN_D, GREEN_M], horizontal=True, vmin=0, vmax=7000000, name="ResNet parameters", hide_axis=True)
card(s, 5.66, 4.35, 3.4, 2.2, "Residual block, as in Lab 4",
     ["Two 3×3 convolutions with BatchNorm and ReLU", "A skip connection adds the input back"], "Residual")
card(s, 9.36, 4.35, 3.4, 2.2, "How we train",
     ["AdamW, cosine schedule †", "30 epochs, batch size 128", "We keep the best epoch"], "Training")
footnote(s, "† not covered in the course labs")

# ---------- 7. medium training ----------
s = new_slide("Track 1: training and validation", "It learns cleanly: 98.1% on validation and no sign of overfitting",
              "Training and validation accuracy rise together, so the model does not overfit. Validation is at times "
              "even a little above training, because augmentation and dropout only run during training.\n"
              "The curves end at 97.7%; with averaging over flipped copies, the saved model reaches 98.1%.\n"
              "In the confusion matrix, most of the few mistakes are between the crop and vegetation classes.")
curves_chart(s, "medium", X0, Y0, 6.3, 5.1)
picture(s, FINAL / "medium/confusion_matrix.png", 7.36, Y0 + 0.19, 5.4, 5.4 * 1050 / 1200, "Medium confusion matrix",
        "Validation confusion matrix of the medium ResNet, submission 28")

# ---------- 8. medium results ----------
s = new_slide("Track 1: results", "A bigger model didn't help: 0.681 on Kaggle, the small one got 0.700",
              "The ResNet has 15 times as many parameters, the same training settings and about the same validation "
              "accuracy, but it scores 0.681 on Kaggle, a little below the small model's 0.700.\n"
              "That gap is about the size of our seed noise: the same small setup with three different random seeds "
              "scored between 0.677 and 0.695. Rerunning both models in Colab gave 0.680 to 0.684.\n"
              "So capacity is not what limits us; the difference between the training and test images is.")
for i, (n, lab) in enumerate([("98.1%", "on validation, about the same as the small model"),
                              ("0.681", "on Kaggle, our final medium submission"),
                              ("24.4%", "of test images called SeaLake, like the small model"),
                              ("±0.018", "is how much a different random seed moves the score")]):
    stat(s, X0, Y0 + 0.1 + i * 1.25, 4.4, n, lab, color=ORANGE if i == 3 else GREEN_D, size=32, name=f"Medium stat {i + 1}")
bar_chart(s, 5.5, Y0, 7.26, 5.1, ["Small, final", "Small, Colab rerun", "Medium, final", "Medium, Colab rerun"],
          [0.7000, 0.6841, 0.6813, 0.6804], "Kaggle score of each run", "0.0", [GREEN_M, GREEN_M, GREEN_D, GREEN_D],
          vmin=0, vmax=0.8, label_fmt="0.000", name="Track comparison")

# ---------- 9. small architecture ----------
s = new_slide("Track 2: small model", "A compact CNN from Lab 4 layers, using 0.59M of the 1M parameters allowed",
              "The small model is a plain CNN built only from Lab 4 layers: four blocks of convolution, BatchNorm and "
              "ReLU, each ending with max pooling, then global average pooling, dropout and one output layer.\n"
              "It uses 588 thousand parameters, about 60% of the budget. We tried a wider version, but it called only "
              "14% of the test images SeaLake, which, as we will show, means a much lower score, so we did not submit "
              "it. Training is exactly the same as for the medium model.")
flow(s, [("Input", "12×64×64"), ("Block 1", "32×32×32"), ("Block 2", "64×16×16"), ("Block 3", "128×8×8"),
         ("Block 4", "256×4×4"), ("Pool, dropout", "256"), ("Output", "10 classes")],
     2.85, [2.0, 1.6, 1.3, 1.05, 0.85, 0.85, 0.85], [TINT, GREEN_L, GREEN_M, GREEN, GREEN, GREEN_D, GREEN_D], 1.4, "SmallCNN")
text(s, X0, 3.95, W, 0.3, ["Blocks 1 to 3 have two convolutions, block 4 has one, and each block ends by halving "
                           "the image size."],
     size=12, color=MUTED, align=PP_ALIGN.CENTER, name="Flow caption")
bar_chart(s, X0, 4.35, 4.6, 2.2, ["Block 1", "Block 2", "Block 3", "Block 4", "Output"],
          [12800, 55552, 221696, 295424, 2570], "Where the parameters are", '#,##0.0,"k"',
          [GREEN_M] * 3 + [GREEN_D, GREEN_M], horizontal=True, vmin=0, vmax=400000, name="SmallCNN parameters", hide_axis=True)
card(s, 5.66, 4.35, 3.4, 2.2, "Each block",
     ["3×3 convolution, BatchNorm and ReLU, usually twice", "Then 2×2 max pooling"], "Block")
card(s, 9.36, 4.35, 3.4, 2.2, "Why this size",
     ["It uses 59% of the budget", "A wider version called too few images SeaLake, so we never submitted it"], "Size")

# ---------- 10. small progression ----------
s = new_slide("Track 2: from 0.14 to 0.70", "Three changes to the data got us there; tuning the model did not",
              "Here is how the small model's score developed. Our first try scaled the test images with the training "
              "statistics: 0.14. Scaling them with their own statistics: 0.41. Adding random brightness changes during "
              "training: 0.67. Making those changes stronger: 0.695, and our final setting reached 0.700. That last "
              "step is within seed noise.\n"
              "Everything else we tuned, seeds, learning rate, batch size, epochs and bands, stayed between 0.672 and "
              "0.700. Full points start at 69.498%, last year's best team, and we are just above that on the public "
              "leaderboard.")
bar_chart(s, X0, Y0, 7.6, 5.1, ["First try", "Own statistics", "+ Brightness changes", "Stronger changes", "Final model"],
          [0.1418, 0.4076, 0.6654, 0.6954, 0.7000], "Kaggle score of the small model", "0.0",
          [GREEN_L, GREEN_M, GREEN, GREEN, ORANGE], vmin=0, vmax=0.8, label_fmt="0.000", name="Score progression")
card(s, 8.66, Y0, 4.1, 5.1, "Where we stand",
     [[("0.700 ", {"bold": True, "color": GREEN_D}), ("with our final small model", {})],
      [("69.498% ", {"bold": True, "color": GREEN_D}), ("is the bar for full points, set by last year's best team", {})],
      [("12 tuning runs ", {"bold": True, "color": GREEN_D}),
       ("of seeds, learning rate, batch size and bands all landed between 0.672 and 0.700", {})],
      [("Validation ", {"bold": True, "color": GREEN_D}),
       ("stayed at 98 to 99% the whole time, so it could not tell good runs from bad ones", {})]], "Standing")

# ---------- 11. small training ----------
s = new_slide("Track 2: training and validation", "98.3% on validation; the few mistakes are mostly between crop types",
              "Same picture as the medium model: both curves rise together and there is no overfitting. With "
              "averaging over flipped copies, the saved model reaches 98.3%.\n"
              "The biggest mistakes are annual crops taken for permanent crops, 13 images, and permanent crops taken "
              "for herbaceous vegetation, 10 images. SeaLake is almost perfect here, yet, as the next slide shows, it "
              "is exactly the class that decides the Kaggle score.")
curves_chart(s, "small", X0, Y0, 6.3, 5.1)
picture(s, FINAL / "small/confusion_matrix.png", 7.36, Y0 + 0.19, 5.4, 5.4 * 1050 / 1200, "Small confusion matrix",
        "Validation confusion matrix of the small CNN, submission 22")

# ---------- 12. highlight: SeaLake share ----------
pts = {  # submission: (track, predicted SeaLake share on the test set, public score); shares from the archived CSVs
    9: ("s", .244, .6954), 11: ("s", .235, .6809), 12: ("s", .193, .6401), 13: ("s", .168, .5994),
    14: ("s", .240, .6776), 15: ("s", .134, .5803), 16: ("s", .157, .6121), 17: ("s", .245, .6823),
    18: ("s", .245, .6883), 19: ("s", .244, .6907), 20: ("s", .244, .7000), 21: ("s", .243, .6954),
    22: ("s", .243, .7000), 23: ("s", .244, .6940), 24: ("s", .224, .6766), 25: ("s", .228, .6720),
    26: ("s", .227, .6771), 27: ("s", .244, .6893), 28: ("m", .244, .6813), 29: ("s", .243, .6841),
    30: ("m", .245, .6804)}
fit = np.array([v[1:] for k, v in pts.items() if 9 <= k <= 25])
slope, icept = np.polyfit(fit[:, 0], fit[:, 1], 1)
r = np.corrcoef(fit[:, 0], fit[:, 1])[0, 1]
assert abs(slope - 1.03) < 0.01 and r > 0.97, (slope, r)  # matches the fit in SUBMISSIONS.md
s = new_slide("Highlight: a score predictor", f"Validation can't rank our runs; the SeaLake share can (r = {r:.2f})",
              "This was our most useful finding. Validation accuracy was 98% for every run, so it could not tell us "
              "which change would help. What did predict the Kaggle score was how many test images the model called "
              "SeaLake. Every good run called about 24% of them SeaLake; every bad run called fewer.\n"
              "About 360 test images sit right on the boundary between SeaLake and herbaceous vegetation, and they "
              f"really are SeaLake. A straight line, score ≈ {slope:.2f} × share + {icept:.2f}, predicted our next two "
              "runs within 0.003 before we submitted them, and our experiment queue now skips any run below 21%.")
cd = XyChartData()
for label, key in (("Small model", "s"), ("Medium model", "m")):
    ser = cd.add_series(label)
    for tr, sh, pub in pts.values():
        if tr == key:
            ser.add_data_point(sh, pub)
ser = cd.add_series("Fitted line")
for xv in (0.13, 0.25):
    ser.add_data_point(xv, slope * xv + icept)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(X0), Inches(Y0), Inches(7.4), Inches(5.1), cd)
gf.name = "SeaLake share scatter"
ch = gf.chart
style_chart(ch, "Kaggle score vs. share of SeaLake predictions", legend=True)
series = list(ch.series)
for ser, color in zip(series[:2], (GREEN_M, ORANGE)):
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 9
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.rgb = color
    ser.marker.format.line.fill.background()
    ser.format.line.fill.background()
series[2].marker.style = XL_MARKER_STYLE.NONE
series[2].format.line.color.rgb = GREEN_D
series[2].format.line.width = Pt(1.5)
series[2].format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0.55, 0.72, 0.05
quiet_axis(va, "0.00")
ca.minimum_scale, ca.maximum_scale, ca.major_unit = 0.12, 0.26, 0.02
quiet_axis(ca, "0%", grid=False, line=True)
axis_title(ca, "Share of test images predicted as SeaLake")
card(s, 8.46, Y0, 4.3, 5.1, "What we found",
     ["Every run that scored 0.67 or more called 23.5 to 24.5% of the test images SeaLake. In EuroSAT it is only 11%.",
      "Validation was 98% for good and bad runs alike.",
      "Each point of SeaLake share is worth about one point of accuracy. The line predicted two new runs within 0.003.",
      "Now we check the SeaLake share before we submit."], "Finding")

# ---------- 13. highlight: what did not work ----------
s = new_slide("Highlight: what did not work", "The ideas that hurt most all pulled test images out of SeaLake",
              "Not everything worked. Each bar shows how much a single change cost compared with our default run at "
              "0.695.\n"
              "Forcing EuroSAT's class mix onto the predictions cost the most, because the test set simply has more "
              "water. Scaling each image on its own, label smoothing and an extra NDVI band all lowered the SeaLake "
              "share, and the score with it. Dropping band B01 and adapting BatchNorm to the test images cost about as "
              "much as seed noise.\n"
              "Three lessons: fix the data before the model, trust Kaggle rather than validation, and know how much "
              "noise a single run has.")
bar_chart(s, X0, Y0, 6.9, 4.75, ["AdaBN on test images †", "Dropping band B01", "Adding NDVI as a band", "Label smoothing †",
                                  "Scaling each image alone", "Forcing EuroSAT's class mix †"],
          [0.0178, 0.0234, 0.0553, 0.0833, 0.0960, 0.1151], "Kaggle score lost, compared with our default", "0.000",
          [ORANGE] * 6, horizontal=True, vmin=0, vmax=0.14, name="Failed ideas", hide_axis=True)
for i, (head, desc) in enumerate([
        ("Fix the data, not the model", "Scaling and augmentation added 0.55; a 15 times bigger model added nothing."),
        ("Trust Kaggle, not validation", "Validation stayed at 98% for runs that scored anywhere from 0.58 to 0.70."),
        ("Know your noise", "One setup with three seeds scored 0.677 to 0.695, so smaller gaps are ties.")]):
    y = Y0 + i * 1.6
    box(s, 7.96, y, 4.8, 1.4, name=f"Lesson {i + 1} card")
    badge(s, 8.16, y + 0.2, 0.5, str(i + 1), 16, f"Lesson {i + 1} badge")
    text(s, 8.85, y + 0.17, 3.75, 0.4, [head], size=16, color=GREEN_D, bold=True, name=f"Lesson {i + 1} heading")
    text(s, 8.85, y + 0.6, 3.75, 0.75, [desc], size=14, name=f"Lesson {i + 1} text")
footnote(s, "† not covered in the course labs")

# ---------- 14. summary: final submissions ----------
cfg = {t: json.load(open(FINAL / t / "config.json")) for t in ("small", "medium")}
assert cfg["small"]["RUN_NAME"] == "small_20261006_220714" and cfg["medium"]["RUN_NAME"] == "medium_20261205_165802"
s = new_slide("Summary: final submissions", "Same pipeline, two model sizes: how we handle the data decides the score",
              "To sum up: both models share the same pipeline. The small CNN scored 0.700 and the medium ResNet 0.681 "
              "on the public leaderboard; the private leaderboard decides the final ranking.\n"
              "Everything is reproducible: the notebook rebuilds each submitted file from its saved model and checks "
              "that every label matches.")
table(s, X0, Y0, (1.4, 2.4, 2.4, 1.8, 1.8, 2.2),
      [("Track", "Model", "Parameters", "Submission", "Validation", "Kaggle (public)"),
       ("Small", "CNN", "588,042 of 1M", "#22", "98.3%", "0.700"),
       ("Medium", "ResNet (Lab 4)", "8,866,442 of 10M", "#28", "98.1%", "0.681")], 0.6, "Final submissions table",
      summary="Both models: 12 bands, own statistics for the test images, brightness augmentation †, averaged predictions †")
for i, (head, desc) in enumerate([
        ("Reproducible", "The notebook rebuilds each submitted file from its saved model and checks every label."),
        ("Complete package", "One notebook for both tracks, plus both submission files, models and settings."),
        ("Built on the course", "Uses Lab 2's evaluation, Lab 3's training loop and Lab 4's residual blocks.")]):
    x = X0 + i * 4.15
    card(s, x, 4.45, 3.7, 2.0, head, [desc], f"Summary {i + 1}")
footnote(s, "† not covered in the course labs. We used Claude Code (Claude Opus 5.5) to draft the notebook code and "
            "run experiments; see notebook cell ①.")

# ---------- order: title, agenda, new slides..., questions; drop the template's example slide ----------
lst = prs.slides._sldIdLst
ids = list(lst)
prs.part.drop_rel(ids[2].get(qn("r:id")))
lst.remove(ids[2])
lst.remove(ids[3])
lst.append(ids[3])
s_questions.notes_slide.notes_text_frame.text = "Thank you for listening. We are happy to take your questions."

prs.save(OUT)
print("saved", OUT)
