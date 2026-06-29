from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
ASSET_DIR = REPORT_DIR / "assets"
OUT = REPORT_DIR / "automl_copilot_5_page_submission_report.docx"

NAVY = "0F172A"
BLUE = "2563EB"
SKY = "38BDF8"
MUTED = "64748B"
LIGHT = "F1F5F9"
LINE = "CBD5E1"
WHITE = "FFFFFF"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_text(cell, text, bold=False, size=9.3, color=NAVY):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_borders(cell, color=LINE):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_table_width(table, widths):
    for row in table.rows:
        for idx, width in enumerate(widths):
            row.cells[idx].width = Inches(width)


def add_footer(section):
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.space_after = Pt(0)
    run = footer.add_run("AutoML Data Science Copilot | 5-page project submission report")
    run.font.name = "Calibri"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor.from_string(MUTED)


def set_document_style(doc):
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    add_footer(section)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.7)
    normal.font.color.rgb = RGBColor.from_string(NAVY)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.08

    for name, size, color, before, after in [
        ("Title", 24, NAVY, 0, 7),
        ("Heading 1", 15.5, BLUE, 0, 5),
        ("Heading 2", 11.8, NAVY, 3, 3),
        ("Heading 3", 10.5, NAVY, 2, 2),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = name != "Title"
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)


def add_kicker(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text.upper())
    run.font.name = "Calibri"
    run.font.size = Pt(8.5)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string(BLUE)


def add_title_block(doc, title, subtitle):
    add_kicker(doc, "Innovation report")
    p = doc.add_paragraph(style="Title")
    p.paragraph_format.space_after = Pt(5)
    p.add_run(title)
    p2 = doc.add_paragraph()
    p2.paragraph_format.space_after = Pt(6)
    run = p2.add_run(subtitle)
    run.font.name = "Calibri"
    run.font.size = Pt(10.8)
    run.font.color.rgb = RGBColor.from_string(MUTED)
    add_rule(doc)


def add_rule(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(7)
    p_pr = p._p.get_or_add_pPr()
    border = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "10")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), BLUE)
    border.append(bottom)
    p_pr.append(border)


def add_page_heading(doc, page_no, heading, subtitle):
    add_kicker(doc, f"Page {page_no} of 5")
    h = doc.add_paragraph(style="Heading 1")
    h.add_run(heading)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(subtitle)
    r.font.name = "Calibri"
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor.from_string(MUTED)


def add_callout(doc, title, body, fill="EFF6FF"):
    table = doc.add_table(rows=1, cols=1)
    table.autofit = False
    table.columns[0].width = Inches(6.45)
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    set_borders(cell, "BFDBFE")
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.8)
    r.font.color.rgb = RGBColor.from_string(NAVY)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(1)
    r2 = p2.add_run(body)
    r2.font.name = "Calibri"
    r2.font.size = Pt(9.1)
    r2.font.color.rgb = RGBColor.from_string(NAVY)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Inches(0.18)
        p.paragraph_format.first_line_indent = Inches(-0.05)
        r = p.add_run(item)
        r.font.size = Pt(9.2)
        r.font.color.rgb = RGBColor.from_string(NAVY)


def add_metric_strip(doc, items):
    table = doc.add_table(rows=1, cols=len(items))
    table.autofit = False
    widths = [6.45 / len(items)] * len(items)
    set_table_width(table, widths)
    for idx, (label, value) in enumerate(items):
        cell = table.cell(0, idx)
        set_cell_shading(cell, LIGHT)
        set_borders(cell)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(label.upper())
        r.font.name = "Calibri"
        r.font.size = Pt(7.2)
        r.bold = True
        r.font.color.rgb = RGBColor.from_string(MUTED)
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(1)
        r2 = p2.add_run(value)
        r2.font.name = "Calibri"
        r2.font.size = Pt(11)
        r2.bold = True
        r2.font.color.rgb = RGBColor.from_string(NAVY)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_compact_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    set_table_width(table, widths)
    for idx, header in enumerate(headers):
        cell = table.cell(0, idx)
        set_cell_shading(cell, BLUE)
        set_borders(cell, BLUE)
        set_cell_text(cell, header, bold=True, size=8.8, color=WHITE)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_shading(cells[idx], WHITE)
            set_borders(cells[idx])
            set_cell_text(cells[idx], value, size=8.4)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_screenshot(doc, file_name, caption):
    image_path = ASSET_DIR / file_name
    if image_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(3)
        p.add_run().add_picture(str(image_path), width=Inches(6.35))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(4)
    r = cap.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(8.2)
    r.font.color.rgb = RGBColor.from_string(MUTED)


def new_page(doc):
    doc.add_page_break()


def build():
    REPORT_DIR.mkdir(exist_ok=True)
    doc = Document()
    set_document_style(doc)

    add_title_block(
        doc,
        "AutoML Data Science Copilot with Explainable AI Dashboard",
        "A concise 5-page project submission report for hackathon / industry competition review.",
    )
    add_metric_strip(
        doc,
        [
            ("Project type", "Adaptive AutoML"),
            ("Primary input", "CSV dataset"),
            ("User action", "One-click analysis"),
            ("Core output", "Insights + models"),
        ],
    )
    add_page_heading(
        doc,
        1,
        "Inputs Considered",
        "The platform accepts structured datasets and lightweight task hints, then automatically prepares the right ML workflow.",
    )
    add_compact_table(
        doc,
        ["Input category", "What is captured", "Why it matters"],
        [
            ("Dataset upload", "CSV file with rows, columns, and target candidates", "Provides the raw material for profiling, modeling, and insight generation."),
            ("Workflow mode", "Auto, classification, regression, clustering, time series, NLP, recommendation", "Lets the system adapt to different data science problems."),
            ("Target / helper columns", "Target, time, text, user, item, rating", "Enables task-specific training and evaluation."),
            ("Explanation level", "Beginner, practitioner, expert", "Adjusts communication depth for different reviewers or users."),
        ],
        [1.35, 2.45, 2.45],
    )
    add_callout(
        doc,
        "Screenshot placement",
        "Use the configuration screen to show drag-and-drop upload, target selection, workflow mode, and explanation level in one view.",
    )
    add_screenshot(
        doc,
        "01_inputs_config.png",
        "Figure 1. Input configuration screen with CSV upload, workflow mode, and target selection.",
    )

    new_page(doc)
    add_page_heading(
        doc,
        2,
        "Process to be Followed: Dataset Intelligence",
        "Before training, the copilot performs an automated data audit so users understand quality, risk, and readiness.",
    )
    add_metric_strip(
        doc,
        [
            ("Health score", "0-100"),
            ("Schema", "Auto-detected"),
            ("Risk checks", "Missing / outlier"),
            ("Target hints", "Ranked"),
        ],
    )
    add_bullets(
        doc,
        [
            "Normalize column names and identify numeric, categorical, text, datetime, and identifier columns.",
            "Detect missing values, duplicates, outliers, and target imbalance before model training.",
            "Generate a dataset health score to make quality concerns visible to non-technical reviewers.",
            "Suggest likely target columns when the user has not decided the prediction objective.",
        ],
    )
    add_callout(
        doc,
        "Innovation signal",
        "The system behaves like a data science intake analyst: it does not jump directly to modeling; it first explains whether the dataset is healthy enough for trustworthy automation.",
    )
    add_screenshot(
        doc,
        "02_dashboard.png",
        "Figure 2. Dataset intelligence dashboard showing health score, rows, columns, and quality findings.",
    )

    new_page(doc)
    add_page_heading(
        doc,
        3,
        "Process to be Followed: Adaptive Workflow Builder",
        "The system selects or follows the right workflow and turns the ML pipeline into an understandable execution plan.",
    )
    add_compact_table(
        doc,
        ["Workflow", "Automation performed", "Evaluation focus"],
        [
            ("Classification", "Encode, scale, split, train classifiers", "Accuracy, precision, recall, F1, ROC-AUC"),
            ("Regression", "Prepare features and train numeric predictors", "MAE, RMSE, R2"),
            ("Clustering", "Prepare features and segment rows", "Silhouette score and cluster profile"),
            ("Time series / NLP / RecSys", "Create task-specific features", "MAPE, text F1, recommender RMSE"),
        ],
        [1.55, 2.55, 2.15],
    )
    add_bullets(
        doc,
        [
            "Preprocessing is automatic: missing values, categorical encoding, numeric scaling, text signals, and date expansion.",
            "The workflow trace makes the system demo-friendly because judges can see what happened step by step.",
            "Manual overrides are still supported when a user already knows the intended task.",
        ],
    )
    add_screenshot(
        doc,
        "03_workflow.png",
        "Figure 3. Workflow builder screen showing the generated analysis path from ingestion to report export.",
    )

    new_page(doc)
    add_page_heading(
        doc,
        4,
        "Process to be Followed: Training, Evaluation, Explainability",
        "The platform compares multiple models, selects a winner, and explains performance in business-friendly language.",
    )
    add_metric_strip(
        doc,
        [
            ("Models", "Multi-model"),
            ("Metrics", "Task-specific"),
            ("XAI", "Feature importance"),
            ("Artifacts", "Saved model"),
        ],
    )
    add_bullets(
        doc,
        [
            "Classification compares Logistic Regression, Random Forest, and Gradient Boosting where appropriate.",
            "Regression compares linear and tree-based approaches for baseline and non-linear performance.",
            "Confusion matrix, ROC-AUC, and feature importance make model behavior explainable.",
            "The best model is saved as an artifact for handoff or future integration.",
        ],
    )
    add_callout(
        doc,
        "Screenshot placement",
        "Place the model results screen here because it proves the project is functional, not only conceptual.",
    )
    add_screenshot(
        doc,
        "04_model_results.png",
        "Figure 4. Model comparison and confusion matrix demonstrating end-to-end training and evaluation.",
    )

    new_page(doc)
    add_page_heading(
        doc,
        5,
        "Expected Output",
        "The final user experience is a decision-ready dashboard plus a downloadable report that explains the data, workflow, model, and next steps.",
    )
    add_compact_table(
        doc,
        ["Expected output", "What the user receives", "Submission value"],
        [
            ("Interactive dashboard", "Dataset health, workflow, results, visuals, assistant", "Shows a polished startup-grade product experience."),
            ("Model evaluation", "Metrics, confusion matrix, forecast or recommender output", "Demonstrates technical depth and correctness."),
            ("AI explanations", "Plain-language model and dataset interpretation", "Makes the project accessible to non-ML judges."),
            ("Exportable report", "Markdown report and saved model artifact", "Creates a clear handoff for review or deployment."),
        ],
        [1.55, 2.55, 2.15],
    )
    add_callout(
        doc,
        "Expected reviewer takeaway",
        "This project is not a single-model demo. It is an adaptive data science copilot that understands data, chooses workflows, automates ML, and explains outcomes.",
        fill="ECFDF5",
    )
    add_screenshot(
        doc,
        "05_ai_explanation.png",
        "Figure 5. AI explanation screen translating model decisions into simple, submission-ready language.",
    )

    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    build()
    print("automl_copilot_5_page_submission_report.docx")
