"""Build Fig. 1 (study design) as a native Visio .vsdx file.
Package skeleton (document styles, theme, rels) comes from a Visio-generated file;
page geometry is written explicitly. All coordinates are in mm, origin top-left.
"""
import os, re, shutil, zipfile, sys
from xml.sax.saxutils import escape

import tempfile, vsdx as _vsdx_pkg      # pip install vsdx (only its bundled Visio template is used)
BASE = tempfile.mkdtemp()
zipfile.ZipFile(os.path.join(os.path.dirname(_vsdx_pkg.__file__), "media", "media.vsdx")).extractall(BASE)
OUT = sys.argv[1] if len(sys.argv) > 1 else "fig01_framework.vsdx"
W, H = 190.0, 89.0                   # page size, mm (Elsevier double column = 190 mm)
IN = 1 / 25.4

# ---- palette: forcing-level colours identical to Figs 5, 7, 9 of the paper ----
LEV = {"F0": "#b7d3f6", "F1": "#6da7ec", "F2b": "#eb6834", "F2e": "#eb6834", "F2": "#2a78d6", "F3": "#104281"}
INK, MID, LIGHT, RULE = "#1a1a1a", "#595959", "#f2f2f2", "#8c8c8c"


def tint(hexc, a):
    """mix colour with white; a = share of colour"""
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(255 - (255 - c) * a) for c in (r, g, b))


shapes = []


def cell(n, v, u=None, f=None):
    s = f"<Cell N='{n}' V='{v}'"
    if u: s += f" U='{u}'"
    if f: s += f" F='{escape(f, {chr(39): '&apos;'})}'"
    return s + "/>"


def text_xml(runs, align, size):
    """runs: list of (text, dict(bold, italic, color, size)); '\n' splits paragraphs."""
    styles, chars, body = [], [], []
    for t, st in runs:
        key = (st.get("bold", False), st.get("italic", False), st.get("color", INK), st.get("size", size))
        if key not in styles:
            styles.append(key)
        body.append(f"<cp IX='{styles.index(key)}'/>" + escape(t))
    for i, (b, it, col, sz) in enumerate(styles):
        chars.append(f"<Row IX='{i}'>" + cell("Font", "Arial") + cell("Color", col) + cell("Style", (1 if b else 0) | (2 if it else 0))
                     + cell("Size", f"{sz / 72:.6f}", "PT") + cell("LangID", "en-GB") + "</Row>")
    para = f"<Section N='Paragraph'><Row IX='0'>{cell('HorzAlign', align)}{cell('SpLine', '-1.1')}{cell('SpBefore', '0')}{cell('SpAfter', '0')}</Row></Section>"
    return f"<Section N='Character'>{''.join(chars)}</Section>{para}", "<Text><pp IX='0'/>" + "".join(body) + "</Text>"


def add(x, y, w, h, runs=None, fill=None, line=RULE, lw=0.5, dash=False, align=1, valign=1, size=7.0,
        geom="rect", margin=1.0, rounding=0.0, arrow=False, pts=None):
    sid = len(shapes) + 1
    px, py = (x + w / 2) * IN, (H - (y + h / 2)) * IN
    c = [cell("PinX", f"{px:.6f}"), cell("PinY", f"{py:.6f}"), cell("Width", f"{max(w, 0.01) * IN:.6f}"),
         cell("Height", f"{max(h, 0.01) * IN:.6f}"), cell("LocPinX", f"{max(w, 0.01) * IN / 2:.6f}", f="Width*0.5"),
         cell("LocPinY", f"{max(h, 0.01) * IN / 2:.6f}", f="Height*0.5"), cell("Angle", "0")]
    c += [cell("LineWeight", f"{lw / 72:.6f}", "PT") if lw else cell("LineWeight", "0", "PT"),
          cell("LineColor", line or "#ffffff"), cell("LinePattern", "1" if not dash else "2") if line else cell("LinePattern", "0"),
          cell("Rounding", f"{rounding * IN:.6f}", "MM"),
          cell("FillForegnd", fill or "#ffffff"), cell("FillPattern", "1" if fill else "0"), cell("ShdwPattern", "0")]
    if arrow:
        c += [cell("EndArrow", "4"), cell("EndArrowSize", "0")]
    m = f"{margin / 25.4:.6f}"
    c += [cell("LeftMargin", m, "MM"), cell("RightMargin", m, "MM"), cell("TopMargin", m, "MM"), cell("BottomMargin", m, "MM"),
          cell("VerticalAlign", str(valign))]
    g = ""
    nofill = "0" if fill else "1"
    noline = "0" if line else "1"
    if geom == "rect":
        g = (f"<Section N='Geometry' IX='0'>{cell('NoFill', nofill)}{cell('NoLine', noline)}{cell('NoShow', '0')}{cell('NoSnap', '0')}"
             "<Row T='RelMoveTo' IX='1'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row>"
             "<Row T='RelLineTo' IX='2'><Cell N='X' V='1'/><Cell N='Y' V='0'/></Row>"
             "<Row T='RelLineTo' IX='3'><Cell N='X' V='1'/><Cell N='Y' V='1'/></Row>"
             "<Row T='RelLineTo' IX='4'><Cell N='X' V='0'/><Cell N='Y' V='1'/></Row>"
             "<Row T='RelLineTo' IX='5'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row></Section>")
    elif geom == "poly":  # open polyline, pts in page mm -> local inches (origin bottom-left of bbox)
        rows = []
        for k, (qx, qy) in enumerate(pts):
            lx, ly = (qx - x) * IN, (y + h - qy) * IN
            rows.append(f"<Row T='{'MoveTo' if k == 0 else 'LineTo'}' IX='{k + 1}'><Cell N='X' V='{lx:.6f}'/><Cell N='Y' V='{ly:.6f}'/></Row>")
        g = f"<Section N='Geometry' IX='0'>{cell('NoFill', '1')}{cell('NoLine', '0')}{cell('NoShow', '0')}{cell('NoSnap', '0')}{''.join(rows)}</Section>"
    elif geom == "segs":  # independent line segments [((x1,y1),(x2,y2)), ...]
        rows = []
        k = 1
        for (p1, p2) in pts:
            for T, (qx, qy) in (("MoveTo", p1), ("LineTo", p2)):
                lx, ly = (qx - x) * IN, (y + h - qy) * IN
                rows.append(f"<Row T='{T}' IX='{k}'><Cell N='X' V='{lx:.6f}'/><Cell N='Y' V='{ly:.6f}'/></Row>")
                k += 1
        g = f"<Section N='Geometry' IX='0'>{cell('NoFill', '1')}{cell('NoLine', '0')}{cell('NoShow', '0')}{cell('NoSnap', '0')}{''.join(rows)}</Section>"
    tx = ""
    if runs:
        if isinstance(runs, str):
            runs = [(runs, {})]
        sec, tx = text_xml(runs, align, size)
        g += sec
    shapes.append(f"<Shape ID='{sid}' Type='Shape' LineStyle='0' FillStyle='0' TextStyle='0'>{''.join(c)}{g}{tx}</Shape>")


def label(x, y, w, h, runs, align=0, size=7.0, valign=1):
    add(x, y, w, h, runs, fill=None, line=None, lw=0, align=align, size=size, valign=valign, geom="none", margin=0.3)


def hline(x1, y, x2, color=RULE, lw=0.5, dash=False, arrow=False):
    add(min(x1, x2), y - 0.05, abs(x2 - x1), 0.1, None, fill=None, line=color, lw=lw, dash=dash, geom="poly",
        pts=[(x1, y), (x2, y)], arrow=arrow)


def vline(x, y1, y2, color=RULE, lw=0.5, dash=False, arrow=False):
    add(x - 0.05, min(y1, y2), 0.1, abs(y2 - y1), None, fill=None, line=color, lw=lw, dash=dash, geom="poly",
        pts=[(x, y1), (x, y2)], arrow=arrow)


B = {"bold": True}
I = {"italic": True}
BI = {"bold": True, "italic": True}
G = {"color": MID}
GI = {"color": MID, "italic": True}


LH = 0.36  # line height factor: mm per pt (≈1.0 line spacing)


def lines(x, y, w, items, align=0, size=7.0):
    """stack single-style text lines; items: list of (text, style-dict). Returns y after last line."""
    for t, st in items:
        sz = st.get("size", size)
        h = sz * LH + 0.4
        label(x, y, w, h, [(t, st)], align=align, size=sz)
        y += h
    return y


# =============================== (a) data-availability chart ===========================
AX0 = 2.0
XL, XP0, XT, XF1 = 2.0, 13.0, 37.0, 61.0      # level labels | past bars | issue time t | end of window
XS = 63.5                                     # source text
OPER, DIAG_FILL, DIAG_LINE = "#3a3a3a", "#ededed", "#8c8c8c"


def hatch(x, y, w, h, step=0.9, color=DIAG_LINE, lw=0.35):
    """diagonal (45°) hatch lines clipped to the box (x, y, w, h)"""
    segs = []
    c = -h
    while c < w:
        x1, y1 = x + c, y + h          # start on bottom edge (may be left of box)
        x2, y2 = x + c + h, y          # end on top edge
        if x1 < x: y1 -= (x - x1); x1 = x
        if x2 > x + w: y2 += (x2 - x - w); x2 = x + w
        if x2 > x1: segs.append(((x1, y1), (x2, y2)))
        c += step
    add(x, y, w, h, None, fill=None, line=color, lw=lw, geom="segs", pts=segs)


def bar(kind, x, y, w, h):
    if kind == "operational":
        add(x, y, w, h, None, fill=OPER, line=None, lw=0)
    elif kind == "diagnostic":
        add(x, y, w, h, None, fill=DIAG_FILL, line=DIAG_LINE, lw=0.4)
        hatch(x, y, w, h)
    elif kind == "upper bound":
        add(x, y, w, h, None, fill="#ffffff", line=INK, lw=0.6)


label(AX0, 1.0, 120, 5, [("(a) Information available to each forcing level at issue time t", B)], size=8)
label(XP0, 7.6, XT - XP0, 3.2, [("past", G)], align=1, size=6.5)
label(XT, 7.6, XF1 - XT, 3.2, [("future window", G)], align=1, size=6.5)
label(XS, 7.6, 122 - XS, 3.2, [("source of future information", G)], size=6.5)
hline(XL, 11.2, 122.0, color=RULE, lw=0.4)

rows = [("F0", "operational", None),
        ("F1", "diagnostic", "ERA5-Land air T, VPD, SW↓ (no rain)"),
        ("F2b", "operational", "GEFSv12 ensemble mean, issued ≤ t − 6 h"),
        ("F2e", "operational", "F2b + 31-member spread and P(rain > k mm)"),
        ("F2", "diagnostic", "ERA5-Land rain + met (reanalysis)"),
        ("F3", "upper bound", "observed gauge rain")]
RY0, RP, BH = 12.6, 5.6, 2.2
for i, (lev, avail, src) in enumerate(rows):
    yc = RY0 + i * RP + RP / 2
    label(XL, yc - 2.0, 9, 4.0, [(lev, B)], size=7.5)
    add(XP0, yc - BH / 2, XT - XP0 - 0.4, BH, None, fill="#a6a6a6", line=None, lw=0)
    if lev in ("F1", "F2", "F3"):
        add(XP0, yc + BH / 2 + 0.35, XT - XP0 - 0.4, 0.8, None, fill="#d0d0d0", line=None, lw=0)
    if lev == "F0":
        label(XS, yc - 2.0, 122 - XS, 4.0, [("none", GI)], size=7)
    else:
        bar(avail, XT + 0.4, yc - BH / 2, XF1 - XT - 0.4, BH)
        label(XS, yc - 2.0, 122 - XS, 4.0, [(src, {})], size=7)
ybot = RY0 + 6 * RP
hline(XL, ybot + 0.6, 122.0, color=RULE, lw=0.4)
YA = ybot + 3.0
hline(XP0, YA, XF1 + 3.0, color=INK, lw=0.6)
vline(XT, YA - 1.0, YA + 1.0, color=INK, lw=0.6)
vline(XF1, YA - 1.0, YA + 1.0, color=INK, lw=0.6)
vline(XT, RY0 - 0.6, ybot + 0.2, color=INK, lw=0.4, dash=True)
label(XT - 4, YA + 0.9, 8, 3.2, [("t", I)], align=1, size=7)
label(XF1 - 6, YA + 0.9, 12, 3.2, [("t + h", I)], align=1, size=7)
label(XP0, YA + 0.9, 18, 3.2, [("up to 720 h", G)], size=6.5)
label(XT + 3, YA + 0.9, 16, 3.2, [("h = 1–120 h", G)], align=1, size=6.5)
# legends: past inputs (left) | future information by availability (right)
LY = YA + 5.0
add(XL, LY + 0.6, 5, 2.0, None, fill="#a6a6a6", line=None, lw=0)
label(XL + 6, LY, 54, 3.2, [("sensors (VWC, ψ, soil T, EC) + real-time rain", G)], size=6.5)
add(XL, LY + 4.2, 5, 0.8, None, fill="#d0d0d0", line=None, lw=0)
label(XL + 6, LY + 3.2, 54, 3.2, [("past ERA5-Land (diagnostic levels only)", G)], size=6.5)
for k, (kind, txt) in enumerate([("operational", "operational: available at issue time"),
                                  ("diagnostic", "diagnostic: reanalysis, not available in real time"),
                                  ("upper bound", "upper bound: observed future rain")]):
    yk = LY + k * 3.2
    bar(kind, XS, yk + 0.6, 5, 2.0)
    label(XS + 6, yk, 54, 3.2, [(txt, G)], size=6.5)

# =============================== right column: typographic panels =====================
BX0, BX1 = 128.0, 188.0
label(BX0, 1.0, BX1 - BX0, 5, [("(b) Models, identical across levels", B)], size=8)
hline(BX0, 7.0, BX1, color=RULE, lw=0.4)
lines(BX0, 8.0, BX1 - BX0,
      [("Persistence-anchored LightGBM (Δ target)", B),
       ("variants: shrink, hurdle, monotone, censored", {}),
       ("Benchmarks", B),
       ("persistence (reference), damped persistence,", {}),
       ("climatology, Ridge ARX, bucket model", {}),
       ("Deep learning", B),
       ("seq2seq LSTM, TiDE-MLP", {})])

label(BX0, 31.5, BX1 - BX0, 5, [("(c) Strict rolling-origin evaluation", B)], size=8)
hline(BX0, 37.5, BX1, color=RULE, lw=0.4)
FY, FH = 39.5, 2.6
add(BX0, FY, 35, FH, None, fill="#a6a6a6", line=None, lw=0)
add(BX0 + 35.4, FY, 6.0, FH, None, fill="#ffffff", line=INK, lw=0.4, dash=True)
add(BX0 + 41.8, FY, BX1 - BX0 - 41.8, FH, None, fill="#6e6e6e", line=None, lw=0)
label(BX0, FY + FH + 0.2, 35, 3.0, [("training (labels t + h)", G)], size=6.5)
label(BX0 + 32.5, FY + FH + 0.2, 12, 3.0, [("120 h", G)], align=1, size=6.5)
label(BX0 + 43, FY + FH + 0.2, BX1 - BX0 - 43, 3.0, [("test quarter", G)], align=1, size=6.5)
lines(BX0, 46.5, BX1 - BX0,
      [("7 quarterly test blocks, 2022Q1–2023Q3 (Fig. 3)", {}),
       ("hyper-parameters tuned on 2021 only", {}),
       ("audit gate A1–A6 passed before scoring", {})])

# =============================== (d) verification, full width ==========================
DY = 68.0
label(AX0, DY, BX1 - AX0, 5, [("(d) Verification relative to persistence", B)], size=8)
hline(AX0, DY + 6.0, BX1, color=RULE, lw=0.4)
cols = [[("Deterministic", B), ("RMSE skill vs persistence", {}), ("1–120 h (7–14 d extension)", {}), ("weekly block-bootstrap CIs", {})],
        [("Probabilistic", B), ("quantile LightGBM", {}), ("split CQR, delayed-feedback ACI", {}), ("CRPSS, coverage, width", {})],
        [("Event warnings", B), ("suction < 10, 20, 50 kPa; VWC rise", {}), ("AUC, BSS, lead time", {}), ("relative economic value", {})],
        [("Robustness, attribution", B), ("LOSO, embargo, hyper-parameters", {}), ("training length, seeds, rain errors", {}), ("TreeSHAP", {})]]
cw = (BX1 - AX0) / 4
for k, items in enumerate(cols):
    x = AX0 + k * cw
    if k:
        vline(x - 1.2, DY + 7.0, DY + 19.0, color="#d0d0d0", lw=0.4)
    lines(x + (0 if k == 0 else 0.6), DY + 7.0, cw - 2, items)

# =============================== write package =======================================
tmp = OUT + ".d"
shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(BASE, tmp)
page = ("<?xml version='1.0' encoding='utf-8' ?>\n<PageContents xmlns='http://schemas.microsoft.com/office/visio/2012/main' "
        "xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships' xml:space='preserve'><Shapes>"
        + "".join(shapes) + "</Shapes></PageContents>")
open(f"{tmp}/visio/pages/page1.xml", "w", encoding="utf-8").write(page)
os.remove(f"{tmp}/visio/pages/_rels/page1.xml.rels")           # page no longer uses the master
p = open(f"{tmp}/visio/pages/pages.xml", encoding="utf-8").read()
p = re.sub(r"<Cell N='PageWidth' V='[^']*'/>", f"<Cell N='PageWidth' V='{W * IN:.6f}' U='MM'/>", p)
p = re.sub(r"<Cell N='PageHeight' V='[^']*'/>", f"<Cell N='PageHeight' V='{H * IN:.6f}' U='MM'/>", p)
p = p.replace("<Cell N='DrawingSizeType' V='0'/>", "<Cell N='DrawingSizeType' V='3'/>")
p = re.sub(r"ViewCenterX='[^']*' ViewCenterY='[^']*'", f"ViewCenterX='{W * IN / 2:.4f}' ViewCenterY='{H * IN / 2:.4f}'", p)
open(f"{tmp}/visio/pages/pages.xml", "w", encoding="utf-8").write(p)
wdw = open(f"{tmp}/visio/windows.xml", encoding="utf-8").read()
wdw = re.sub(r"ViewCenterX='[^']*' ViewCenterY='[^']*'", f"ViewCenterX='{W * IN / 2:.4f}' ViewCenterY='{H * IN / 2:.4f}'", wdw)
wdw = wdw.replace("<ShowGrid>1</ShowGrid>", "<ShowGrid>0</ShowGrid>")
open(f"{tmp}/visio/windows.xml", "w", encoding="utf-8").write(wdw)
d = open(f"{tmp}/visio/document.xml", encoding="utf-8").read()
if "NameU='Arial'" not in d:
    d = d.replace("<FaceNames>", "<FaceNames><FaceName NameU='Arial' UnicodeRanges='-536859905 -1073711037 9 0' CharSets='1073742335 -65536' Panose='2 11 6 4 2 2 2 2 2 4' Flags='325'/>")
open(f"{tmp}/visio/document.xml", "w", encoding="utf-8").write(d)
# drop the stale thumbnail
os.remove(f"{tmp}/docProps/thumbnail.emf")
r = open(f"{tmp}/_rels/.rels", encoding="utf-8").read()
r = re.sub(r"<Relationship Id=\"rId2\" Type=\"[^\"]*thumbnail\" Target=\"docProps/thumbnail.emf\"/>", "", r)
open(f"{tmp}/_rels/.rels", "w", encoding="utf-8").write(r)
if os.path.exists(OUT): os.remove(OUT)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    ct = f"{tmp}/[Content_Types].xml"
    z.write(ct, "[Content_Types].xml")
    for root, _, files in os.walk(tmp):
        for fn in files:
            fp = os.path.join(root, fn); arc = os.path.relpath(fp, tmp)
            if arc != "[Content_Types].xml": z.write(fp, arc)
shutil.rmtree(tmp)
print("wrote", OUT, len(shapes), "shapes")
