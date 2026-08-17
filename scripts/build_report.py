"""Build the polished freight-rate assessment report.

The report is intentionally generated from frozen, repository-local evidence.
Run from the repository root with the workspace Python runtime or ``uv run``.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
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

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUTPUT = REPORTS / "Freight_Rate_Assessment_Report.pdf"

PAGE_W, PAGE_H = A4
MARGIN_X = 17 * mm
TOP_MARGIN = 20 * mm
BOTTOM_MARGIN = 17 * mm
CONTENT_W = PAGE_W - (2 * MARGIN_X)

NAVY = HexColor("#173B63")
NAVY_DARK = HexColor("#102A43")
TEAL = HexColor("#238A84")
ORANGE = HexColor("#F47B36")
GOLD = HexColor("#D8A321")
INK = HexColor("#1F2933")
MUTED = HexColor("#6B7C8F")
LINE = HexColor("#D9E2EA")
PAPER = colors.white
MIST = HexColor("#F3F7F9")
PALE_BLUE = HexColor("#EAF1F7")
PALE_TEAL = HexColor("#E7F4F2")
PALE_ORANGE = HexColor("#FFF1E8")
SUCCESS = HexColor("#19785F")


def _register_fonts() -> None:
    """Use Aptos when available, with standard PDF fonts as a safe fallback."""

    font_dir = Path("C:/Windows/Fonts")
    regular = font_dir / "aptos.ttf"
    semibold = font_dir / "aptos-display.ttf"
    if regular.exists():
        pdfmetrics.registerFont(TTFont("ReportSans", str(regular)))
    if semibold.exists():
        pdfmetrics.registerFont(TTFont("ReportSansBold", str(semibold)))


_register_fonts()
BODY_FONT = "ReportSans" if "ReportSans" in pdfmetrics.getRegisteredFontNames() else "Helvetica"
BOLD_FONT = (
    "ReportSansBold" if "ReportSansBold" in pdfmetrics.getRegisteredFontNames() else "Helvetica-Bold"
)


BASE = getSampleStyleSheet()
STYLES = {
    "cover_tag": ParagraphStyle(
        "cover_tag",
        parent=BASE["Normal"],
        fontName=BOLD_FONT,
        fontSize=8.5,
        leading=11,
        textColor=HexColor("#FFD2B8"),
        spaceAfter=0,
    ),
    "cover_title": ParagraphStyle(
        "cover_title",
        parent=BASE["Title"],
        fontName=BOLD_FONT,
        fontSize=29,
        leading=32,
        textColor=PAPER,
        alignment=TA_LEFT,
        spaceAfter=8,
    ),
    "cover_dek": ParagraphStyle(
        "cover_dek",
        parent=BASE["Normal"],
        fontName=BODY_FONT,
        fontSize=12.2,
        leading=17,
        textColor=HexColor("#DCE8F1"),
        spaceAfter=0,
    ),
    "kicker": ParagraphStyle(
        "kicker",
        parent=BASE["Normal"],
        fontName=BOLD_FONT,
        fontSize=7.8,
        leading=10,
        textColor=ORANGE,
        spaceAfter=3,
    ),
    "h1": ParagraphStyle(
        "h1",
        parent=BASE["Heading1"],
        fontName=BOLD_FONT,
        fontSize=20,
        leading=24,
        textColor=NAVY_DARK,
        spaceBefore=0,
        spaceAfter=5,
    ),
    "h2": ParagraphStyle(
        "h2",
        parent=BASE["Heading2"],
        fontName=BOLD_FONT,
        fontSize=11.5,
        leading=14,
        textColor=NAVY,
        spaceBefore=3,
        spaceAfter=5,
    ),
    "dek": ParagraphStyle(
        "dek",
        parent=BASE["Normal"],
        fontName=BODY_FONT,
        fontSize=9.7,
        leading=13.5,
        textColor=MUTED,
        spaceAfter=8,
    ),
    "body": ParagraphStyle(
        "body",
        parent=BASE["BodyText"],
        fontName=BODY_FONT,
        fontSize=8.8,
        leading=12.6,
        textColor=INK,
        spaceAfter=6,
    ),
    "small": ParagraphStyle(
        "small",
        parent=BASE["BodyText"],
        fontName=BODY_FONT,
        fontSize=7.4,
        leading=10.2,
        textColor=MUTED,
        spaceAfter=3,
    ),
    "caption": ParagraphStyle(
        "caption",
        parent=BASE["BodyText"],
        fontName=BODY_FONT,
        fontSize=7.1,
        leading=9.5,
        textColor=MUTED,
        spaceBefore=2,
        spaceAfter=5,
    ),
    "metric_label": ParagraphStyle(
        "metric_label",
        parent=BASE["Normal"],
        fontName=BOLD_FONT,
        fontSize=7.1,
        leading=9,
        textColor=MUTED,
        alignment=TA_CENTER,
    ),
    "metric_value": ParagraphStyle(
        "metric_value",
        parent=BASE["Normal"],
        fontName=BOLD_FONT,
        fontSize=17,
        leading=19,
        textColor=NAVY_DARK,
        alignment=TA_CENTER,
    ),
    "table_header": ParagraphStyle(
        "table_header",
        parent=BASE["Normal"],
        fontName=BOLD_FONT,
        fontSize=7.1,
        leading=8.7,
        textColor=PAPER,
    ),
    "table_cell": ParagraphStyle(
        "table_cell",
        parent=BASE["Normal"],
        fontName=BODY_FONT,
        fontSize=7.1,
        leading=9.2,
        textColor=INK,
    ),
    "table_cell_right": ParagraphStyle(
        "table_cell_right",
        parent=BASE["Normal"],
        fontName=BODY_FONT,
        fontSize=7.1,
        leading=9.2,
        textColor=INK,
        alignment=TA_RIGHT,
    ),
    "callout_title": ParagraphStyle(
        "callout_title",
        parent=BASE["Normal"],
        fontName=BOLD_FONT,
        fontSize=8.4,
        leading=10.4,
        textColor=NAVY_DARK,
        spaceAfter=2,
    ),
    "callout_body": ParagraphStyle(
        "callout_body",
        parent=BASE["Normal"],
        fontName=BODY_FONT,
        fontSize=7.9,
        leading=10.8,
        textColor=INK,
    ),
    "bullet": ParagraphStyle(
        "bullet",
        parent=BASE["BodyText"],
        fontName=BODY_FONT,
        fontSize=8.0,
        leading=11.2,
        textColor=INK,
        leftIndent=10,
        firstLineIndent=-7,
        bulletIndent=0,
        spaceAfter=3,
    ),
    "code": ParagraphStyle(
        "code",
        parent=BASE["Code"],
        fontName="Courier",
        fontSize=6.7,
        leading=9.0,
        textColor=NAVY_DARK,
        leftIndent=7,
        rightIndent=7,
        borderPadding=7,
        backColor=MIST,
        borderColor=LINE,
        borderWidth=0.5,
        borderRadius=3,
    ),
}


def p(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, STYLES[style])


def section(number: str, title: str, dek: str) -> list:
    return [
        p(f"{number} / ASSESSMENT EVIDENCE", "kicker"),
        p(title, "h1"),
        p(dek, "dek"),
        HRFlowable(width="100%", thickness=0.7, color=LINE, spaceAfter=8),
    ]


def image(path: Path, width: float = CONTENT_W, max_height: float | None = None) -> Image:
    if not path.exists():
        raise FileNotFoundError(path)
    reader = ImageReader(str(path))
    source_w, source_h = reader.getSize()
    height = width * source_h / source_w
    if max_height is not None and height > max_height:
        scale = max_height / height
        width *= scale
        height *= scale
    result = Image(str(path), width=width, height=height)
    result.hAlign = "CENTER"
    return result


def caption(text: str) -> Paragraph:
    return p(text, "caption")


def metric_cards(items: list[tuple[str, str, str]]) -> Table:
    cells = []
    for label, value, note in items:
        cells.append(
            [
                p(value, "metric_value"),
                p(label, "metric_label"),
                p(note, "small"),
            ]
        )
    nested = []
    for cell in cells:
        nested.append(
            Table(
                [[cell[0]], [cell[1]], [cell[2]]],
                colWidths=[CONTENT_W / len(items) - 8],
                rowHeights=[22, 12, 18],
                style=TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ("TOPPADDING", (0, 0), (-1, -1), 1),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                    ]
                ),
            )
        )
    table = Table([nested], colWidths=[CONTENT_W / len(items)] * len(items), rowHeights=[66])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PAPER),
                ("BOX", (0, 0), (-1, -1), 0.7, LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.7, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def callout(title: str, text: str, color: colors.Color = TEAL) -> Table:
    table = Table(
        [["", p(title, "callout_title"), p(text, "callout_body")]],
        colWidths=[4, 105, CONTENT_W - 109],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), MIST),
                ("BACKGROUND", (0, 0), (0, 0), color),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (0, 0), 0),
                ("RIGHTPADDING", (0, 0), (0, 0), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (1, 0), (-1, -1), 8),
                ("RIGHTPADDING", (1, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def evidence_table(
    headers: list[str], rows: list[list[str]], widths: list[float], numeric_cols: set[int] | None = None
) -> Table:
    numeric_cols = numeric_cols or set()
    data = [[p(value, "table_header") for value in headers]]
    for row in rows:
        converted = []
        for index, value in enumerate(row):
            converted.append(p(value, "table_cell_right" if index in numeric_cols else "table_cell"))
        data.append(converted)
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row_index in range(1, len(data)):
        if row_index % 2 == 0:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), MIST))
    table.setStyle(TableStyle(commands))
    return table


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(f"<bullet>&bull;</bullet>{item}", STYLES["bullet"]) for item in items]


def architecture_flow() -> Table:
    stages = [
        ("CONTRACT", "Schema, dates,<br/>IDs, finite values"),
        ("TRANSFORM", "Fold-fit repairs,<br/>geometry, calendar"),
        ("MODEL", "3 x CatBoost<br/>RPM / MAE"),
        ("ENSEMBLE", "Fixed equal<br/>seed average"),
        ("EXPORT", "Keyed merge,<br/>positive + finite"),
    ]
    cells = []
    for index, (label, description) in enumerate(stages):
        block = Table(
            [[p(label, "table_header")], [p(description, "table_cell")]],
            colWidths=[86],
            rowHeights=[16, 36],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, 0), NAVY if index != 2 else TEAL),
                    ("BACKGROUND", (0, 1), (0, 1), PALE_BLUE if index != 2 else PALE_TEAL),
                    ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            ),
        )
        cells.append(block)
        if index < len(stages) - 1:
            cells.append(p("&gt;", "metric_value"))
    return Table(
        [cells],
        colWidths=[86, 18, 86, 18, 86, 18, 86, 18, 86],
        style=TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        ),
    )


def cover_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFillColor(NAVY_DARK)
    canvas.rect(0, PAGE_H - 94 * mm, PAGE_W, 94 * mm, fill=1, stroke=0)
    canvas.setFillColor(ORANGE)
    canvas.rect(0, PAGE_H - 94 * mm, 7 * mm, 94 * mm, fill=1, stroke=0)
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_X, 12 * mm, PAGE_W - MARGIN_X, 12 * mm)
    canvas.setFont(BODY_FONT, 6.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN_X, 7.5 * mm, "CANDIDATE SUBMISSION  |  SPOTTER FREIGHT RATE ML ASSESSMENT")
    canvas.drawRightString(PAGE_W - MARGIN_X, 7.5 * mm, f"PAGE {doc.page}")
    canvas.restoreState()


def regular_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_X, PAGE_H - 13 * mm, PAGE_W - MARGIN_X, PAGE_H - 13 * mm)
    canvas.setFont(BOLD_FONT, 6.8)
    canvas.setFillColor(NAVY)
    canvas.drawString(MARGIN_X, PAGE_H - 9.2 * mm, "FREIGHT RATE FORECASTING ASSESSMENT")
    canvas.setFont(BODY_FONT, 6.8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 9.2 * mm, "LEAKAGE-SAFE CANDIDATE SOLUTION")
    canvas.setStrokeColor(LINE)
    canvas.line(MARGIN_X, 12 * mm, PAGE_W - MARGIN_X, 12 * mm)
    canvas.setFont(BODY_FONT, 6.8)
    canvas.drawString(MARGIN_X, 7.5 * mm, "ASSESSMENT-PROVIDED DATA ONLY  |  NO HIDDEN TARGETS USED")
    canvas.drawRightString(PAGE_W - MARGIN_X, 7.5 * mm, f"PAGE {doc.page}")
    canvas.restoreState()


def build_story() -> list:
    story: list = []

    # Page 1 - Executive summary
    story.extend(
        [
            Spacer(1, 4),
            p("MACHINE LEARNING ASSESSMENT  /  17 AUGUST 2026", "cover_tag"),
            Spacer(1, 12),
            p("Freight Rate<br/>Forecasting", "cover_title"),
            p(
                "A leakage-safe, regime-aware solution for blind November-December inference. "
                "The final model is deliberately quote-neutral because the inference-period quote "
                "relationship is observably neutral.",
                "cover_dek",
            ),
            Spacer(1, 74),
            metric_cards(
                [
                    ("AUGUST HOLDOUT MAE", "$81.205", "4,759 rows; all labels retained"),
                    ("AUGUST HOLDOUT RMSE", "$613.308", "Tail-sensitive primary score"),
                    ("CENTRAL AUGUST MAE", "$30.966", "98.57% of August; diagnostic"),
                    ("BLIND PREDICTIONS", "12,000", "Official ID-aligned output"),
                ]
            ),
            Spacer(1, 14),
            p("EXECUTIVE DECISION", "h2"),
            callout(
                "Signal diagnosis",
                "The supplied quote changes from normal to inverted across labeled months and becomes "
                "near-zero against distance in August, November, and December. The detector uses no target.",
                ORANGE,
            ),
            Spacer(1, 7),
            callout(
                "Model choice",
                "Use an equal average of three CatBoost seeds trained on structural rate-per-mile features. "
                "Exclude quote-derived, identifier, target-history, raw lane, and post-hoc cycle fields.",
                TEAL,
            ),
            Spacer(1, 7),
            callout(
                "Evidence",
                "Jan-Jul to neutral August yields MAE 81.205 versus 129.418 for the clean rolling baseline. "
                "Direct quote formulas receive zero weight in the matched neutral regime.",
                NAVY,
            ),
            Spacer(1, 10),
            p(
                "Scope note: the 12,000 blind November-December targets are not provided. This report claims "
                "no hidden-set accuracy score; it documents target-free selection, labeled backtests, output "
                "contracts, and the official scorer result.",
                "small",
            ),
        ]
    )
    story.append(PageBreak())

    # Page 2 - Data and audit
    story.extend(
        section(
            "01",
            "Data contract and audit",
            "The pipeline treats schema, alignment, and corrupted numeric fields as model risk - not cleanup details.",
        )
    )
    story.append(
        metric_cards(
            [
                ("LABELED TRAIN", "48,000", "Jan-Oct 2025"),
                ("BLIND VALIDATION", "12,000", "Nov-Dec 2025"),
                ("DECEMBER SCENARIO", "31", "One fixed lane, daily dates"),
                ("DUPLICATE IDs", "0", "Train and validation"),
            ]
        )
    )
    story.extend([Spacer(1, 10), p("Observed quality and deployment risks", "h2")])
    story.append(
        evidence_table(
            ["Check", "Train", "Blind validation", "Assessment action"],
            [
                ["Missing weight", "300 (0.625%)", "165 (1.375%)", "Fold-fit median + missing flag"],
                ["Negative weight", "292 (0.608%)", "145 (1.208%)", "Absolute value + corruption flag"],
                ["Missing market index", "374 (0.779%)", "249 (2.075%)", "Fold-fit median + missing flag"],
                ["New endpoint city", "-", "1,447 (12.058%)", "Coordinate-first features + stress test"],
                ["Unseen directed lane", "-", "1,461 (12.175%)", "No raw lane dependency"],
                ["Distinct new cities", "-", "8", "Retain geometry and coarse region"],
            ],
            [118, 92, 105, CONTENT_W - 315],
            numeric_cols={1, 2},
        )
    )
    story.extend([Spacer(1, 12), p("Control path", "h2"), architecture_flow(), Spacer(1, 10)])
    two_col = Table(
        [
            [
                [
                    p("Pre-fit assertions", "callout_title"),
                    *bullets(
                        [
                            "Exact columns, row counts, date spans, ID uniqueness, and input-file hashes.",
                            "Distance and quote must be finite and positive; coordinates must be finite.",
                            "Training-only target is separated before any transformation is fitted.",
                        ]
                    ),
                ],
                [
                    p("Post-prediction assertions", "callout_title"),
                    *bullets(
                        [
                            "One-to-one merge by load_id; never positional row assignment.",
                            "Exact cardinality plus finite, positive predictions.",
                            "December dates and fixed scenario fields must match the official contract.",
                        ]
                    ),
                ],
            ]
        ],
        colWidths=[CONTENT_W / 2 - 5, CONTENT_W / 2 - 5],
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), MIST),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        ),
    )
    story.append(two_col)
    story.append(PageBreak())

    # Page 3 - Validation
    story.extend(
        section(
            "02",
            "Validation mirrors deployment",
            "Chronology is preserved, the inference regime is matched explicitly, and unseen-city risk is tested jointly with forward time.",
        )
    )
    story.append(image(FIGURES / "validation_timeline.png", max_height=242))
    story.append(
        caption(
            "Figure 1. Expanding folds estimate time generalization. August is evaluated separately because its "
            "observable quote regime matches blind November and December."
        )
    )
    story.append(
        evidence_table(
            ["Evidence", "Design / scope", "Rows", "MAE ($)", "RMSE ($)"],
            [
                ["Clean baseline", "3 expanding two-month OOF folds", "28,890", "129.418", "635.631"],
                ["Observable regime gate", "Same 3 rolling OOF folds", "28,890", "84.975", "625.708"],
                ["Selected neutral ensemble", "Jan-Jul -> August; all rows", "4,759", "81.205", "613.308"],
                ["Time + city stress", "Jan-Jul -> held-city August rows", "1,142", "101.911", "802.701"],
            ],
            [104, 190, 60, 69, 69],
            numeric_cols={2, 3, 4},
        )
    )
    story.extend(
        [
            Spacer(1, 8),
            callout(
                "Joint time + city stress",
                "Two deterministic folds hold out disjoint city sets from every Jan-Jul fitting row, then score "
                "exclusive August loads touching those cities: 571 + 571 = 1,142 rows. Pooled MAE is 101.911 "
                "and RMSE is 802.701; all rare label tails remain included.",
                GOLD,
            ),
            Spacer(1, 7),
            p(
                "Interpretation: the stress run is a conservative single-seed 550-iteration diagnostic, not the "
                "three-seed 900-iteration final ensemble. Its scope is therefore not directly rank-comparable to "
                "the full August result. The test isolates the combined risks that matter: future time and unseen "
                "endpoints. The official validation has 1,447 one-new-endpoint loads and zero loads with two new endpoints.",
                "small",
            ),
            Spacer(1, 4),
            callout(
                "Leakage boundary",
                "Split construction uses only load_id, pickup, and delivery. Held cities are absent from training; "
                "validation IDs and held-city sets are exclusive; target, quote, raw city/lane tokens, and post-hoc "
                "cycle features are prohibited.",
                NAVY,
            ),
        ]
    )
    story.append(PageBreak())

    # Page 4 - Quote regime
    story.extend(
        section(
            "03",
            "Target-free quote regime discovery",
            "Monthly Spearman corr(quote_signal, distance) is observable at inference and detects whether the supplied quote behaves normally, inversely, or neutrally.",
        )
    )
    story.append(image(FIGURES / "quote_regime_by_month.png", max_height=244))
    story.append(
        caption(
            "Figure 2. A fixed neutral gate of |rho| < 0.30 classifies August (+0.018), November (+0.018), "
            "and December (+0.011) as neutral. The gate never uses posted_rate."
        )
    )
    story.append(image(FIGURES / "quote_neutrality_by_equipment.png", max_height=247))
    story.append(
        caption(
            "Figure 3. The neutral decision persists within Dry Van, Flatbed, and Reefer strata. Whiskers are "
            "fixed-seed paired-rank bootstrap intervals; every point remains well inside the pre-set neutral gate."
        )
    )
    story.append(
        callout(
            "Why this matters",
            "Retrospectively, quote-to-actual-RPM correlation is about +0.96 in normal months and -0.96 in "
            "inverted months, but near zero in August. That target evidence validates the interpretation; it is not "
            "used by the inference gate or the final model.",
            TEAL,
        )
    )
    story.append(PageBreak())

    # Page 5 - Model and features
    story.extend(
        section(
            "04",
            "Leakage-safe model and features",
            "The champion predicts rate per mile from stable freight structure, then converts back to dollars. Equal seed averaging reduces variance without fitting weights on the reporting holdout.",
        )
    )
    story.append(architecture_flow())
    story.extend([Spacer(1, 10), p("Selected model specification", "h2")])
    model_table = evidence_table(
        ["Component", "Target / loss", "Trees", "Depth", "Learning rate", "L2", "Seed", "Weight"],
        [
            ["CatBoost RPM A", "posted_rate / distance; MAE", "900", "6", "0.04", "10", "2026", "1/3"],
            ["CatBoost RPM B", "posted_rate / distance; MAE", "900", "6", "0.04", "10", "17", "1/3"],
            ["CatBoost RPM C", "posted_rate / distance; MAE", "900", "6", "0.04", "10", "73", "1/3"],
        ],
        [80, 135, 43, 39, 65, 35, 42, 40],
        numeric_cols={2, 3, 4, 5, 6, 7},
    )
    story.append(model_table)
    story.append(Spacer(1, 10))
    feature_grid = Table(
        [
            [p("USED", "table_header"), p("REPAIRED / FLAGGED", "table_header"), p("EXCLUDED", "table_header")],
            [
                bullets(
                    [
                        "Distance, weight, equipment, market index.",
                        "Pickup/delivery coordinates and route geometry.",
                        "Coarse regions, fold-fit clusters, generic calendar and holiday distance.",
                    ]
                ),
                bullets(
                    [
                        "Missing weight and market index via fold-fit medians.",
                        "Negative weight sign repaired with corruption flag.",
                        "Missingness and cap indicators retained as explicit features.",
                    ]
                ),
                bullets(
                    [
                        "quote_signal and every quote-derived feature.",
                        "load_id, target encodings, and target histories.",
                        "Raw city/lane tokens and post-hoc cycle flags.",
                    ]
                ),
            ],
        ],
        colWidths=[CONTENT_W / 3] * 3,
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("BACKGROUND", (0, 1), (-1, 1), MIST),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        ),
    )
    story.append(feature_grid)
    story.extend([Spacer(1, 10), p("Seed stability on the matched August holdout", "h2")])
    story.append(
        evidence_table(
            ["Model", "MAE ($)", "RMSE ($)", "Decision"],
            [
                ["Seed 2026", "81.491", "613.484", "Component"],
                ["Seed 17", "81.836", "613.056", "Component"],
                ["Seed 73", "81.558", "613.508", "Component"],
                ["Equal seed ensemble", "81.205", "613.308", "Selected"],
            ],
            [180, 86, 86, CONTENT_W - 352],
            numeric_cols={1, 2},
        )
    )
    story.extend(
        [
            Spacer(1, 8),
            callout(
                "Frozen decision",
                "Weights are exactly 1/3, 1/3, 1/3 and dollar calibration is $0. No blend parameter is fitted "
                "on the August score being reported.",
                TEAL,
            ),
        ]
    )
    story.append(PageBreak())

    # Page 6 - Results and tail behavior
    story.extend(
        section(
            "05",
            "Results, quote sensitivity, and tail risk",
            "The neutral champion materially improves typical-load accuracy; the remaining RMSE is almost entirely a rare, separated label tail that is retained in every primary score.",
        )
    )
    story.append(image(FIGURES / "august_quote_sensitivity.png", max_height=255))
    story.append(
        caption(
            "Figure 4. On neutral August, the structural champion beats normal, fixed-inverted, and midpoint "
            "quote formulas. MAE-optimized non-negative weights are 1.000 / 0.000 / 0.000."
        )
    )
    story.append(image(FIGURES / "august_champion_segments.png", max_height=248))
    story.append(
        caption(
            "Figure 5. Central RPM labels contain 4,691 of 4,759 August rows (98.57%) and score MAE 30.966 / "
            "RMSE 44.607. Just 68 low/high tail rows account for 99.48% of squared error."
        )
    )
    story.append(
        callout(
            "Primary score policy",
            "All 4,759 rows - including the 68 separated RPM-tail labels - remain in MAE 81.205 and RMSE "
            "613.308. The central result is a diagnostic for operational behavior, not a replacement score. "
            "Across the full labeled set, 677 tail rows represent 1.41% of training data.",
            ORANGE,
        )
    )
    story.append(PageBreak())

    # Page 7 - Final deliverables
    story.extend(
        section(
            "06",
            "Final outputs and official scorer",
            "The Jan-Oct refit produces two assessment-ready files. Both passed the unmodified official scorer and all output contracts.",
        )
    )
    story.append(
        evidence_table(
            ["Artifact", "Rows", "Exact contract", "Official status"],
            [
                ["validation_predictions.csv", "12,000", "load_id,predicted_rate; keyed 1:1", "Validated"],
                ["december_predictions.csv", "31", "Original 7-column fixed scenario", "Validated"],
                ["candidate_december.png", "31 days", "2025-12-01 through 2025-12-31", "Created"],
            ],
            [138, 57, 205, CONTENT_W - 400],
            numeric_cols={1},
        )
    )
    story.extend([Spacer(1, 9)])
    story.append(image(FIGURES / "candidate_december.png", max_height=255))
    story.append(
        caption(
            "Figure 6. Chart created by score.py from the fixed Lexington-to-Fort Wayne, 360-mile, Dry Van, "
            "32,000-lb scenario. Only the date changes. Predicted daily rates range from $819.93 to $851.97."
        )
    )
    story.append(
        metric_cards(
            [
                ("VALIDATION MIN", "$193.28", "All predictions positive"),
                ("VALIDATION MEDIAN", "$2,046.41", "Mean $2,368.97"),
                ("VALIDATION MAX", "$6,804.09", "12,000 finite values"),
                ("DECEMBER MEAN", "$835.49", "31 fixed-scenario days"),
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 9),
            callout(
                "Scorer output",
                "Validated 12,000 final predictions. Validated 31 fixed December predictions. Created "
                "scorer_results/candidate_december.png.",
                SUCCESS,
            ),
            Spacer(1, 7),
            p(
                "The official scorer verifies file structure, ID/scenario integrity, and chart generation. Blind "
                "posted_rate labels are unavailable, so the validated status is not presented as a hidden-set accuracy score.",
                "small",
            ),
        ]
    )
    story.append(PageBreak())

    # Page 8 - Reproducibility and limitations
    story.extend(
        section(
            "07",
            "Reproducibility, limitations, and handoff",
            "The repository is designed to be reviewed, rerun, and challenged. Frozen configuration, exact hashes, locked dependencies, tests, and manifests make every decision auditable.",
        )
    )
    story.append(p("Exact reproduction commands", "h2"))
    story.append(
        Preformatted(
            """uv sync --extra dev
uv run ruff check .
uv run pytest

uv run python run_shift_experiments.py \\
  --run-name reproduce_neutral_seed_selection \\
  --specs cb_rpm_structural_honest_geo_d6_mae,cb_rpm_structural_honest_geo_d6_seed17,cb_rpm_structural_honest_geo_d6_seed73 \\
  --equal-ensemble

uv run python train_final.py
uv run python score.py --predictions validation_predictions.csv \\
  --december-predictions december_predictions.csv""",
            STYLES["code"],
        )
    )
    story.extend([Spacer(1, 10), p("Audit trail", "h2")])
    story.append(
        evidence_table(
            ["Artifact", "Purpose"],
            [
                ["configs/final_ensemble.json", "Frozen components, weights, calibration, and selection metrics"],
                ["reports/final_run_manifest.json", "Sanitized config/output SHA-256 hashes, package versions, and prediction summary"],
                ["reports/input_manifest.csv", "Assessment input SHA-256 hashes, byte sizes, and source-file provenance"],
                ["reports/tables/*.csv", "Machine-readable evidence behind report figures"],
                ["reports/LOOM_SCRIPT.md", "Concise 2-3 minute walkthrough for reviewer handoff"],
                ["tests/ + .github/workflows/", "Leakage, schema, split, invariance, and CI controls"],
            ],
            [220, CONTENT_W - 220],
        )
    )
    story.extend([Spacer(1, 10), p("Limitations and monitoring", "h2")])
    story.extend(
        bullets(
            [
                "Blind November-December targets are unavailable; no hidden accuracy is claimed or used in selection.",
                "The final model assumes the inference months remain quote-neutral. Recompute the target-free monthly gate and route to another expert if |rho| >= 0.30.",
                "Rare separated RPM labels dominate squared error. They are retained, reported, and should be monitored with MAE plus a tail alert rather than silently trimmed.",
                "The joint city stress is deterministic and deployment-shaped but not exhaustive; the official set has no load with two unseen endpoints.",
                "No external enrichment is used. Structural coordinates and coarse geography support cold start, but operational deployment could benefit from vetted lane-capacity or weather covariates.",
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 6),
            callout(
                "Handoff conclusion",
                "The submission is defensible because the inference decision is observable, the validation regime "
                "matches deployment, the champion is quote-independent, every primary metric retains difficult rows, "
                "and the final outputs are contract-validated and reproducible from a frozen configuration.",
                TEAL,
            ),
            Spacer(1, 7),
            p(
                "Model: equal-seed structural CatBoost RPM ensemble  |  Selection: Jan-Jul -> neutral August  |  "
                "Final fit: Jan-Oct 2025  |  Blind inference: Nov-Dec 2025",
                "small",
            ),
        ]
    )
    return story


def build_report() -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=MARGIN_X,
        leftMargin=MARGIN_X,
        topMargin=TOP_MARGIN,
        bottomMargin=BOTTOM_MARGIN,
        title="Freight Rate Forecasting Assessment",
        author="Candidate submission",
        subject="Leakage-safe freight rate modeling and blind inference",
        creator="scripts/build_report.py",
    )
    doc.build(build_story(), onFirstPage=cover_page, onLaterPages=regular_page)
    return OUTPUT


if __name__ == "__main__":
    report_path = build_report()
    print(report_path)
