"""Build a polished 5-page PDF submission report.

The report is intentionally screenshot-led and contains no running headers,
footers, or page numbers. Each page is a standalone submission section:

1. Inputs considered
2-4. Process to be followed
5. Expected output
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
ASSET_DIR = REPORT_DIR / "assets"
RAW_ASSET_DIR = REPORT_DIR / "assets_raw"
OUT = REPORT_DIR / "automl_copilot_5_page_submission_report.pdf"

PAGE_W, PAGE_H = A4
MARGIN_X = 48
CONTENT_W = PAGE_W - (2 * MARGIN_X)

INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#526173")
FAINT = colors.HexColor("#F8FAFC")
CARD = colors.HexColor("#FFFFFF")
LINE = colors.HexColor("#CBD5E1")
BLUE = colors.HexColor("#1D4ED8")
BLUE_DARK = colors.HexColor("#0F3E8A")
BLUE_SOFT = colors.HexColor("#EAF2FF")
CYAN_SOFT = colors.HexColor("#E6FBFF")
GREEN_SOFT = colors.HexColor("#EAFBF1")
GREEN = colors.HexColor("#14885B")
AMBER_SOFT = colors.HexColor("#FFF7E6")


def resolve_asset(name: str) -> Path:
    for directory in (ASSET_DIR, RAW_ASSET_DIR):
        candidate = directory / name
        if candidate.exists():
            return candidate
    return ASSET_DIR / name


def wrap_lines(c: canvas.Canvas, text: str, max_width: float, font: str, size: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if c.stringWidth(candidate, font, size) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_text(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    max_width: float,
    font: str = "Helvetica",
    size: float = 9.0,
    color=INK,
    leading: float | None = None,
) -> float:
    leading = leading or (size * 1.32)
    c.setFont(font, size)
    c.setFillColor(color)
    for line in wrap_lines(c, text, max_width, font, size):
        c.drawString(x, y, line)
        y -= leading
    return y


def draw_page_title(c: canvas.Canvas, title: str, section: str, summary: str) -> float:
    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)

    y = PAGE_H - 58
    c.setFillColor(BLUE)
    c.rect(MARGIN_X, y + 12, 38, 3.5, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(MARGIN_X, y - 2, "PROJECT SUBMISSION REPORT")

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 24)
    c.drawString(MARGIN_X, y - 42, title)
    y = draw_text(c, summary, MARGIN_X, y - 63, CONTENT_W, size=9.2, color=MUTED, leading=12)

    c.setStrokeColor(colors.HexColor("#E2E8F0"))
    c.setLineWidth(1)
    c.line(MARGIN_X, y - 8, PAGE_W - MARGIN_X, y - 8)
    return y - 30


def draw_box(c: canvas.Canvas, x: float, y: float, w: float, h: float, fill, stroke=LINE, radius: float = 7) -> None:
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(0.8)
    c.roundRect(x, y, w, h, radius, fill=1, stroke=1)


def draw_callout(
    c: canvas.Canvas,
    title: str,
    body: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill=BLUE_SOFT,
    accent=BLUE,
) -> None:
    draw_box(c, x, y, w, h, fill=fill, stroke=colors.HexColor("#A7C8FF"))
    c.setFillColor(accent)
    c.rect(x, y, 5, h, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 9.4)
    c.setFillColor(INK)
    c.drawString(x + 15, y + h - 19, title)
    draw_text(c, body, x + 15, y + h - 35, w - 28, size=8.4, color=INK, leading=10.7)


def draw_metric_cards(c: canvas.Canvas, cards: list[tuple[str, str]], x: float, y: float, w: float, h: float) -> None:
    gap = 9
    card_w = (w - gap * (len(cards) - 1)) / len(cards)
    for idx, (label, body) in enumerate(cards):
        cx = x + idx * (card_w + gap)
        draw_box(c, cx, y, card_w, h, CARD)
        c.setFillColor(BLUE)
        c.rect(cx, y + h - 4, card_w, 4, fill=1, stroke=0)
        c.setFont("Helvetica-Bold", 8.8)
        c.setFillColor(BLUE_DARK)
        c.drawString(cx + 10, y + h - 22, label)
        draw_text(c, body, cx + 10, y + h - 39, card_w - 20, size=7.8, color=INK, leading=9.6)


def draw_bullets(c: canvas.Canvas, items: list[str], x: float, y: float, max_width: float, size: float = 8.5) -> float:
    for item in items:
        c.setFillColor(BLUE)
        c.rect(x, y - 2.5, 4, 4, fill=1, stroke=0)
        y = draw_text(c, item, x + 12, y, max_width - 12, size=size, color=INK, leading=size * 1.32)
        y -= 6
    return y


def draw_centered_wrapped(
    c: canvas.Canvas,
    text: str,
    center_x: float,
    y: float,
    max_width: float,
    font: str,
    size: float,
    color,
    leading: float = 9.0,
) -> float:
    c.setFont(font, size)
    c.setFillColor(color)
    for line in wrap_lines(c, text, max_width, font, size):
        c.drawCentredString(center_x, y, line)
        y -= leading
    return y


def draw_panel(c: canvas.Canvas, title: str, items: list[str], x: float, y: float, w: float, h: float, fill=BLUE_SOFT) -> None:
    draw_box(c, x, y, w, h, fill=fill, stroke=colors.HexColor("#A7C8FF"))
    c.setFillColor(BLUE)
    c.roundRect(x, y + h - 29, w, 29, 7, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 9.2)
    c.drawString(x + 13, y + h - 19, title)
    draw_bullets(c, items, x + 14, y + h - 48, w - 28, size=8.0)


def draw_screenshot(
    c: canvas.Canvas,
    img_name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    caption: str,
    focus: str,
) -> None:
    path = resolve_asset(img_name)
    draw_box(c, x, y, w, h, fill=FAINT, stroke=colors.HexColor("#94A3B8"), radius=4)
    c.setFillColor(colors.white)
    c.rect(x + 5, y + 5, w - 10, h - 10, fill=1, stroke=0)

    if path.exists():
        img = Image.open(path)
        img_w, img_h = img.size
        scale = min((w - 18) / img_w, (h - 18) / img_h)
        draw_w = img_w * scale
        draw_h = img_h * scale
        draw_x = x + (w - draw_w) / 2
        draw_y = y + (h - draw_h) / 2
        c.drawImage(ImageReader(img), draw_x, draw_y, draw_w, draw_h, preserveAspectRatio=True, mask="auto")

    c.setFont("Helvetica-Bold", 7.8)
    c.setFillColor(BLUE_DARK)
    c.drawCentredString(x + w / 2, y - 13, caption)


def draw_process_ribbon(c: canvas.Canvas, labels: list[str], x: float, y: float, w: float) -> None:
    gap = 7
    box_w = (w - gap * (len(labels) - 1)) / len(labels)
    for idx, label in enumerate(labels):
        bx = x + idx * (box_w + gap)
        draw_box(c, bx, y, box_w, 45, fill=CYAN_SOFT, stroke=colors.HexColor("#A7E3EF"), radius=7)
        c.setFont("Helvetica-Bold", 7.7)
        c.setFillColor(BLUE_DARK)
        lines = wrap_lines(c, label, box_w - 14, "Helvetica-Bold", 7.7)
        text_y = y + 28 if len(lines) == 1 else y + 32
        for line in lines:
            c.drawCentredString(bx + box_w / 2, text_y, line)
            text_y -= 9
        if idx < len(labels) - 1:
            c.setStrokeColor(BLUE)
            c.setLineWidth(1.2)
            c.line(bx + box_w + 2, y + 22.5, bx + box_w + gap - 2, y + 22.5)


def draw_model_catalog(c: canvas.Canvas, x: float, y: float, w: float, h: float) -> None:
    rows = [
        ("Classification", "Logistic Regression, Random Forest, Gradient Boosting"),
        ("Regression", "Linear, Random Forest, Gradient Boosting regressors"),
        ("Clustering", "K-Means with cluster profiling"),
        ("Time series", "Lag features with linear and tree-based forecasting"),
        ("NLP", "TF-IDF classifiers for text classification"),
        ("Recommendation", "User-item baseline and popularity fallback"),
    ]
    draw_panel(c, "Model Families Supported", [], x, y, w, h, fill=BLUE_SOFT)
    row_y = y + h - 48
    for label, body in rows:
        c.setFont("Helvetica-Bold", 8.0)
        c.setFillColor(BLUE_DARK)
        c.drawString(x + 14, row_y, label)
        draw_text(c, body, x + 112, row_y, w - 126, size=7.8, color=INK, leading=9.5)
        row_y -= 19


def page_inputs(c: canvas.Canvas) -> None:
    y = draw_page_title(
        c,
        "AutoML Data Science Copilot",
        "INPUTS CONSIDERED",
        "A concise industry-style report showing how the platform accepts raw data, configures the workflow, automates ML, and produces judge-ready outputs.",
    )
    draw_callout(
        c,
        "Project Objective",
        "Build an adaptive data science platform that accepts CSV files, understands dataset quality, recommends the right machine learning workflow, trains models, and explains results in business-ready language.",
        MARGIN_X,
        y - 70,
        CONTENT_W,
        62,
    )
    draw_metric_cards(
        c,
        [
            ("Dataset input", "CSV upload or demo dataset with rows, columns, and candidate target fields."),
            ("Workflow controls", "Automatic or manual task mode: classification, regression, clustering, forecasting, NLP, or recommendation."),
            ("Context settings", "Target, time, text, user, item, rating, and explanation level for tailored analysis."),
        ],
        MARGIN_X,
        y - 158,
        CONTENT_W,
        70,
    )
    draw_screenshot(
        c,
        "01_inputs_config.png",
        MARGIN_X,
        250,
        CONTENT_W,
        238,
        "Input configuration screen",
        "CSV preview, workflow mode, target column, task fields, and explanation level.",
    )
    c.setFont("Helvetica-Bold", 10)
    c.setFillColor(INK)
    c.drawString(MARGIN_X, 198, "Architecture flow")
    draw_process_ribbon(
        c,
        [
            "Raw CSV",
            "Dataset intelligence",
            "Task detection",
            "AutoML training",
            "Explainable results",
            "Dashboard export",
        ],
        MARGIN_X,
        128,
        CONTENT_W,
    )


def page_dataset_process(c: canvas.Canvas) -> None:
    y = draw_page_title(
        c,
        "Dataset Intelligence & Preprocessing",
        "PROCESS TO BE FOLLOWED",
        "The platform first audits the dataset so the user sees readiness, risk, and recommended preparation before training begins.",
    )
    draw_process_ribbon(
        c,
        ["Validate CSV", "Profile schema", "Score health", "Clean features", "Prepare train/test"],
        MARGIN_X,
        y - 62,
        CONTENT_W,
    )
    draw_screenshot(
        c,
        "section_02_dataset_intelligence.png",
        MARGIN_X,
        386,
        CONTENT_W,
        178,
        "Dataset intelligence dashboard",
        "Missing values, data quality checks, health score, and schema findings.",
    )
    draw_metric_cards(
        c,
        [
            ("Diagnostics", "Detects missingness, duplicates, outliers, class imbalance, and likely target columns."),
            ("Preprocessing", "Fills numeric and categorical gaps, encodes categories, expands datetime fields, and scales where useful."),
        ],
        MARGIN_X,
        218,
        CONTENT_W,
        100,
    )
    draw_panel(
        c,
        "Automated Intake Pipeline",
        [
            "Validate uploaded CSV and normalize column names.",
            "Identify numeric, categorical, text, datetime, identifier, and recommender fields.",
            "Generate data health evidence before model training.",
            "Create task-specific features for the selected workflow.",
        ],
        MARGIN_X,
        72,
        CONTENT_W,
        112,
    )


def page_training_process(c: canvas.Canvas) -> None:
    y = draw_page_title(
        c,
        "Adaptive Workflow Builder",
        "PROCESS TO BE FOLLOWED",
        "Dataset understanding is converted into a transparent execution plan, then the system recommends suitable model families with strengths and tradeoffs.",
    )
    draw_screenshot(
        c,
        "03_workflow.png",
        MARGIN_X,
        532,
        CONTENT_W,
        138,
        "Workflow builder",
        "Ingestion, profiling, health scoring, task inference, preprocessing, and training trace.",
    )
    draw_screenshot(
        c,
        "section_03_model_recommendations_top.png",
        MARGIN_X,
        336,
        CONTENT_W,
        146,
        "Model recommendation screen",
        "Candidate models with advantages, limitations, and expected performance.",
    )
    draw_model_catalog(c, MARGIN_X, 116, CONTENT_W, 172)
    draw_callout(
        c,
        "Training Logic",
        "The engine selects the correct workflow, compares candidate models, promotes the strongest performer, persists the artifact, and exposes metrics for review.",
        MARGIN_X,
        44,
        CONTENT_W,
        50,
        fill=GREEN_SOFT,
        accent=GREEN,
    )


def page_evaluation_process(c: canvas.Canvas) -> None:
    y = draw_page_title(
        c,
        "Training, Evaluation & Explainability",
        "PROCESS TO BE FOLLOWED",
        "The platform compares models using task-specific metrics, then turns model behavior into visual and plain-language evidence.",
    )
    draw_screenshot(
        c,
        "section_04_model_results.png",
        MARGIN_X,
        528,
        CONTENT_W,
        138,
        "Model results",
        "Best model, train/test split, accuracy, precision, recall, F1, and ROC-AUC.",
    )
    draw_screenshot(
        c,
        "section_04_visual_lab.png",
        MARGIN_X,
        320,
        CONTENT_W,
        162,
        "Visual lab",
        "Correlation heatmap and explainability-ready visual patterns.",
    )
    draw_panel(
        c,
        "Evaluation Coverage",
        [
            "Classification and NLP: accuracy, precision, recall, F1, ROC-AUC, confusion matrix.",
            "Regression: MAE, RMSE, R2, and feature importance.",
            "Clustering: silhouette score, cluster counts, and cluster profiles.",
            "Time series and recommendation: forecast error or recommendation-quality metrics.",
        ],
        MARGIN_X,
        142,
        CONTENT_W,
        116,
    )
    draw_callout(
        c,
        "Explainable AI Layer",
        "The assistant explains why the model was selected, what patterns mattered, what risks remain, and how a non-technical judge should interpret the outcome.",
        MARGIN_X,
        58,
        CONTENT_W,
        56,
        fill=AMBER_SOFT,
        accent=colors.HexColor("#D97706"),
    )


def page_output(c: canvas.Canvas) -> None:
    y = draw_page_title(
        c,
        "Expected Output",
        "EXPECTED OUTPUT",
        "The final experience is a decision-ready dashboard plus an exportable report that explains the data, workflow, model performance, and recommended next steps.",
    )
    gap = 14
    shot_w = (CONTENT_W - gap) / 2
    draw_screenshot(
        c,
        "section_05_ai_assistant.png",
        MARGIN_X,
        428,
        shot_w,
        210,
        "AI explanation",
        "Dataset patterns, model choice, limitations, and next-step guidance.",
    )
    draw_screenshot(
        c,
        "section_05_export_report.png",
        MARGIN_X + shot_w + gap,
        428,
        shot_w,
        210,
        "Exportable report",
        "Downloadable markdown summary with workflow trace and executive-ready notes.",
    )
    draw_panel(
        c,
        "Expected Deliverables",
        [
            "Interactive Streamlit dashboard with drag-and-drop CSV input.",
            "Detected workflow, model recommendations, and trained model comparison.",
            "Metrics, visuals, confusion matrix, forecast, cluster, or recommendation outputs.",
            "Plain-language explanation adapted to beginner, practitioner, or expert users.",
            "Exportable report and saved model artifact for handoff.",
        ],
        MARGIN_X,
        214,
        CONTENT_W,
        138,
    )
    draw_callout(
        c,
        "Submission Value",
        "This project is stronger than a static notebook because it behaves like a startup-grade data science copilot: it understands data, adapts the workflow, explains decisions, and packages the result for judges or business users.",
        MARGIN_X,
        82,
        CONTENT_W,
        82,
        fill=GREEN_SOFT,
        accent=GREEN,
    )


def build_pdf() -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    c = canvas.Canvas(str(OUT), pagesize=A4)
    for page in (page_inputs, page_dataset_process, page_training_process, page_evaluation_process, page_output):
        page(c)
        c.showPage()
    c.save()
    return OUT


if __name__ == "__main__":
    print(build_pdf().name)
