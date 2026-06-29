"""Streamlit frontend for the adaptive AutoML Data Science Copilot."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ai_assistant import answer_dataset_question
from data_profiler import identify_target_column, load_dataset, profile_dataset
from explain import generate_ai_explanation
from ml_engine import train_models
from recommender import SUPPORTED_TASKS, detect_problem_type, suggest_models
from report_exporter import build_markdown_report
from utils.visualization import (
    cluster_count_plot,
    confusion_matrix_plot,
    correlation_heatmap,
    distribution_plots,
    feature_importance_plot,
    forecast_plot,
    missingness_plot,
    outlier_plot,
    recommendation_plot,
)
from workflow import build_workflow


st.set_page_config(
    page_title="AutoML Data Science Copilot",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css(dark_mode: bool) -> None:
    """Add a polished Streamlit skin without external frontend dependencies."""
    if dark_mode:
        surface = "#0f172a"
        surface_2 = "#111827"
        surface_3 = "#1f2937"
        text = "#f9fafb"
        muted = "#cbd5e1"
        border = "#334155"
        accent = "#38bdf8"
        table_header = "#162033"
        table_row = "#0f172a"
        table_alt = "#111c31"
        shadow = "0 18px 45px rgba(0, 0, 0, 0.28)"
    else:
        surface = "#ffffff"
        surface_2 = "#f6f8fb"
        surface_3 = "#eef2f7"
        text = "#0f172a"
        muted = "#475569"
        border = "#dbe3ef"
        accent = "#2563eb"
        table_header = "#f1f5f9"
        table_row = "#ffffff"
        table_alt = "#f8fafc"
        shadow = "0 18px 45px rgba(15, 23, 42, 0.08)"

    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"], .stApp {{
            background: {surface_2} !important;
            color: {text} !important;
        }}
        .stApp {{
            background: {surface_2};
            color: {text};
        }}
        [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {{
            background: {surface_2} !important;
            color: {text} !important;
        }}
        [data-testid="stSidebar"], [data-testid="stSidebarContent"], [data-testid="stSidebar"] > div {{
            background: {surface} !important;
            color: {text} !important;
        }}
        [data-testid="stSidebar"] * {{
            color: {text} !important;
        }}
        [data-testid="stSidebar"] small,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {{
            color: {muted} !important;
        }}
        h1, h2, h3, h4, h5, h6, p, label, span,
        [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"],
        [data-testid="stCaptionContainer"] {{
            color: {text} !important;
        }}
        [data-testid="stCaptionContainer"] *, .stCaptionContainer * {{
            color: {muted} !important;
        }}
        .hero {{
            padding: 26px 28px;
            border: 1px solid {border};
            border-radius: 8px;
            background: {surface};
            box-shadow: {shadow};
            animation: fadeIn 420ms ease-out;
        }}
        .hero h1 {{
            margin: 0;
            font-size: 2.15rem;
            letter-spacing: 0;
            color: {text};
        }}
        .hero p {{
            color: {muted};
            max-width: 920px;
            margin: 10px 0 0 0;
            line-height: 1.55;
        }}
        .metric-tile {{
            border: 1px solid {border};
            background: {surface};
            border-radius: 8px;
            padding: 16px;
            min-height: 104px;
            box-shadow: {shadow};
        }}
        .metric-label {{
            color: {muted};
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0;
            margin-bottom: 8px;
        }}
        .metric-value {{
            color: {text};
            font-size: 1.8rem;
            font-weight: 700;
            line-height: 1.1;
        }}
        .status-pill {{
            display: inline-block;
            border: 1px solid {border};
            border-left: 4px solid {accent};
            padding: 8px 10px;
            border-radius: 6px;
            background: {surface};
            color: {text};
            margin: 4px 6px 4px 0;
        }}
        .workflow-step {{
            border: 1px solid {border};
            background: {surface};
            border-radius: 8px;
            padding: 13px 14px;
            margin-bottom: 10px;
        }}
        .workflow-step strong {{
            color: {text};
        }}
        .workflow-step span {{
            color: {muted};
        }}
        div[data-testid="stFileUploader"] section {{
            border-radius: 8px;
            border: 1px dashed {accent};
            background: {surface_3} !important;
            color: {text} !important;
        }}
        div[data-testid="stFileUploader"] section * {{
            color: {text} !important;
        }}
        div[data-testid="stFileUploader"] button {{
            background: {surface_3} !important;
            border: 1px solid {border} !important;
            color: {text} !important;
        }}
        div[data-testid="stFileUploader"] button *,
        div[data-testid="stFileUploader"] svg {{
            color: {text} !important;
            fill: {text} !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="base-input"] > div,
        input, textarea {{
            background: {surface_3} !important;
            border-color: {border} !important;
            color: {text} !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] svg,
        div[data-baseweb="base-input"] input {{
            color: {text} !important;
            fill: {text} !important;
        }}
        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button {{
            background: {surface_3} !important;
            border: 1px solid {border} !important;
            color: {text} !important;
        }}
        .stButton>button {{
            border-radius: 7px;
            font-weight: 700;
        }}
        [data-testid="stButton"] button[kind="primary"],
        button[kind="primary"] {{
            background: {accent} !important;
            color: #ffffff !important;
            border-color: {accent} !important;
        }}
        [data-testid="stTabs"] button {{
            color: {text} !important;
        }}
        [data-testid="stTabs"] [aria-selected="true"] {{
            border-bottom-color: {accent} !important;
        }}
        [data-testid="stAlert"] {{
            background: {surface} !important;
            border: 1px solid {border} !important;
            color: {text} !important;
        }}
        div[data-testid="stDataFrame"],
        div[data-testid="stTable"],
        div[data-testid="stJson"] {{
            background: {surface} !important;
            color: {text} !important;
            border-color: {border} !important;
        }}
        .dark-table-wrap {{
            max-height: 460px;
            overflow: auto;
            border: 1px solid {border};
            border-radius: 8px;
            background: {surface};
            margin: 8px 0 18px 0;
        }}
        .dark-table-wrap table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92rem;
            color: {text};
        }}
        .dark-table-wrap th {{
            position: sticky;
            top: 0;
            background: {table_header};
            color: {text};
            text-align: left;
            border-bottom: 1px solid {border};
            padding: 10px;
            z-index: 1;
        }}
        .dark-table-wrap td {{
            border-bottom: 1px solid {border};
            padding: 9px 10px;
            color: {text};
            background: {table_row};
        }}
        .dark-table-wrap tr:nth-child(even) td {{
            background: {table_alt};
        }}
        .dark-table-wrap caption {{
            color: {muted};
            text-align: left;
            padding: 8px 0;
        }}
        code, pre {{
            background: {surface_3} !important;
            color: {text} !important;
        }}
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @media (max-width: 760px) {{
            .hero {{ padding: 18px; }}
            .hero h1 {{ font-size: 1.55rem; }}
            .metric-value {{ font-size: 1.35rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _tile(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-tile">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_dataframe(df: pd.DataFrame, max_rows: int = 80, hide_index: bool = True) -> None:
    """Render tables with a real dark-mode surface when the toggle is enabled."""
    if df is None or df.empty:
        st.info("No rows to display.")
        return

    if st.session_state.get("dark_mode_enabled", False):
        preview = df.head(max_rows)
        html = preview.to_html(index=not hide_index, escape=True, classes="dark-table")
        st.markdown(f'<div class="dark-table-wrap">{html}</div>', unsafe_allow_html=True)
        if len(df) > max_rows:
            st.caption(f"Showing first {max_rows:,} rows out of {len(df):,}.")
    else:
        st.dataframe(df.head(max_rows), use_container_width=True, hide_index=hide_index)


def _safe_index(options: list, value) -> int:
    return options.index(value) if value in options else 0


def _render_recommendations(recommendations: list[dict]) -> None:
    for recommendation in recommendations:
        with st.container(border=True):
            st.subheader(recommendation["model"])
            st.write(recommendation["why"])
            col1, col2, col3 = st.columns(3)
            col1.caption("Advantages")
            col1.write(recommendation.get("advantages", "Fast baseline."))
            col2.caption("Limitations")
            col2.write(recommendation.get("limitations", "Validate before production."))
            col3.caption("Expected Performance")
            col3.write(recommendation.get("expected_performance", "Dataset-dependent."))


def _load_active_dataframe(uploaded_file, use_sample: bool) -> pd.DataFrame | None:
    if uploaded_file is not None:
        return load_dataset(uploaded_file)
    if use_sample:
        return load_dataset("sample_data.csv")
    return None


def _run_analysis(
    df: pd.DataFrame,
    target_column: str | None,
    selected_task: str,
    time_column: str | None,
    text_column: str | None,
    expertise: str,
    recommendation_columns: dict,
) -> None:
    """Run profiling, task detection, training, workflow generation, and report creation."""
    validated_target = identify_target_column(df, target_column)
    profile = profile_dataset(df, validated_target)
    problem_info = detect_problem_type(
        df,
        validated_target,
        selected_task,
        time_column=time_column,
        text_column=text_column,
    )
    recommendations = suggest_models(problem_info["problem_type"])
    training_summary = train_models(
        df,
        validated_target,
        problem_info["problem_type"],
        time_column=time_column,
        text_column=text_column,
        recommendation_columns=recommendation_columns,
    )
    workflow = build_workflow(profile, problem_info, training_summary)
    explanation = generate_ai_explanation(
        profile,
        problem_info,
        recommendations,
        training_summary,
        expertise=expertise,
    )

    analysis = {
        "profile": profile,
        "problem_info": problem_info,
        "recommendations": recommendations,
        "training_summary": training_summary,
        "workflow": workflow,
        "explanation": explanation,
        "expertise": expertise,
    }
    analysis["report"] = build_markdown_report(analysis)
    st.session_state["analysis"] = analysis


def _overview_tab(profile: dict) -> None:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _tile("Rows", f"{profile['rows']:,}")
    with col2:
        _tile("Columns", f"{profile['columns']:,}")
    with col3:
        _tile("Health", f"{profile['health_score']}/100")
    with col4:
        _tile("Duplicate Rows", f"{profile['duplicate_rows']:,}")

    st.progress(profile["health_score"] / 100)
    st.caption(f"Health grade: {profile['health_grade']}")
    for finding in profile["health_findings"]:
        st.markdown(f'<span class="status-pill">{finding}</span>', unsafe_allow_html=True)

    st.subheader("Dataset Preview")
    _render_dataframe(profile["dataframe"], max_rows=50)

    st.subheader("Column Intelligence")
    _render_dataframe(profile["column_profiles"], hide_index=True)

    target_candidates = pd.DataFrame(profile["target_candidates"])
    if not target_candidates.empty:
        st.subheader("Likely Target Columns")
        _render_dataframe(target_candidates, hide_index=True)


def _workflow_tab(analysis: dict) -> None:
    problem = analysis["problem_info"]
    workflow = analysis["workflow"]
    st.metric("Detected Workflow", problem["problem_type"].replace("_", " ").title())
    st.progress(problem.get("confidence", 0))
    st.write(problem["reason"])
    if problem.get("signals"):
        st.caption("Signals: " + ", ".join(problem["signals"]))

    for row in workflow.itertuples(index=False):
        st.markdown(
            f"""
            <div class="workflow-step">
                <strong>{row.step}</strong> - {row.status}<br>
                <span>{row.detail}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _results_tab(training: dict) -> None:
    if training.get("status") != "trained":
        st.warning(training.get("message", "No model results are available."))
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Best Model", training["best_model_name"])
    col2.metric("Training Rows", training.get("train_rows", 0))
    col3.metric("Test Rows", training.get("test_rows", 0))

    st.subheader("Model Comparison")
    _render_dataframe(training["results"], hide_index=True)

    if training.get("confusion_matrix") is not None:
        st.subheader("Confusion Matrix")
        st.pyplot(confusion_matrix_plot(training["confusion_matrix"]))

    if training.get("cluster_counts") is not None:
        st.subheader("Cluster Sizes")
        st.pyplot(cluster_count_plot(training["cluster_counts"]))
        if not training.get("cluster_profile", pd.DataFrame()).empty:
            st.subheader("Cluster Profiles")
            _render_dataframe(training["cluster_profile"].reset_index(), hide_index=True)

    if training.get("forecast") is not None:
        st.subheader("Forecast")
        _render_dataframe(training["forecast"], hide_index=True)
        st.pyplot(forecast_plot(training["forecast"]))

    if training.get("top_recommendations") is not None:
        st.subheader("Top Recommendations")
        _render_dataframe(training["top_recommendations"], hide_index=True)
        st.pyplot(recommendation_plot(training["top_recommendations"]))

    if training.get("artifact_path"):
        st.success(f"Model artifact saved: {training['artifact_path']}")


def _visuals_tab(profile: dict, training: dict) -> None:
    chart_tabs = st.tabs(["Correlations", "Distributions", "Missingness", "Outliers", "Explainability"])
    with chart_tabs[0]:
        st.pyplot(correlation_heatmap(profile["dataframe"]))
    with chart_tabs[1]:
        st.pyplot(distribution_plots(profile["dataframe"]))
    with chart_tabs[2]:
        st.pyplot(missingness_plot(profile["missing_summary"]))
    with chart_tabs[3]:
        st.pyplot(outlier_plot(profile["outlier_summary"]))
    with chart_tabs[4]:
        st.pyplot(feature_importance_plot(training.get("feature_importance")))


def _assistant_tab(analysis: dict) -> None:
    st.markdown(analysis["explanation"])
    question = st.text_input(
        "Ask the copilot",
        placeholder="Example: Why did this model win? What should I improve next?",
    )
    if question:
        answer = answer_dataset_question(
            question,
            analysis["profile"],
            analysis["problem_info"],
            analysis["training_summary"],
            expertise=analysis["expertise"],
        )
        st.info(answer)


def _export_tab(analysis: dict) -> None:
    st.subheader("Downloadable Report")
    st.download_button(
        "Export markdown report",
        data=analysis["report"],
        file_name="automl_copilot_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    st.code(analysis["report"][:5000], language="markdown")


with st.sidebar:
    st.header("Control Center")
    dark_mode = st.toggle("Dark mode", value=False)
    st.session_state["dark_mode_enabled"] = dark_mode
    expertise = st.selectbox("Explanation level", ["Beginner", "Practitioner", "Expert"], index=0)
    uploaded_file = st.file_uploader("Drag and drop a CSV dataset", type=["csv"])
    if uploaded_file is not None:
        st.session_state["use_sample_data"] = False
    if st.button("Load sample demo CSV", use_container_width=True):
        st.session_state["use_sample_data"] = True
    use_sample = st.session_state.get("use_sample_data", False)
    st.caption("Uploads are read in memory, validated as CSV, and not stored as raw files.")

_inject_css(dark_mode)

st.markdown(
    """
    <div class="hero">
        <h1>AutoML Data Science Copilot</h1>
        <p>Adaptive dataset intelligence, workflow recommendation, explainable model comparison, and AI-style guidance in one Streamlit platform.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    dataframe = _load_active_dataframe(uploaded_file, use_sample)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

if dataframe is None:
    st.info("Upload a CSV file or load the included sample demo to begin.")
    st.stop()

quick_profile = profile_dataset(dataframe, None)
st.subheader("Configure Analysis")
left, right = st.columns([1.2, 1])
with left:
    _render_dataframe(dataframe, max_rows=12, hide_index=True)
with right:
    task_options = [task.replace("_", " ").title() for task in SUPPORTED_TASKS]
    selected_task_label = st.selectbox("Workflow mode", task_options, index=0)
    selected_task = selected_task_label.lower().replace(" ", "_")

    target_candidate = quick_profile["target_candidates"][0]["column"] if quick_profile["target_candidates"] else ""
    target_options = [""] + dataframe.columns.tolist()
    selected_target = st.selectbox(
        "Target column",
        target_options,
        index=_safe_index(target_options, target_candidate),
        help="Leave blank for clustering. Use a numeric target for regression or forecasting.",
    )
    target_column = selected_target or None

    time_options = [""] + quick_profile["datetime_columns"] + [
        column for column in dataframe.columns if column not in quick_profile["datetime_columns"]
    ]
    time_column = st.selectbox("Time column", time_options, index=0) or None

    text_options = [""] + quick_profile["text_columns"] + [
        column for column in dataframe.columns if column not in quick_profile["text_columns"]
    ]
    text_column = st.selectbox("Text column", text_options, index=0) or None

    rec_cols = quick_profile["recommendation_columns"]
    user_column = st.selectbox(
        "Recommendation user column",
        [""] + dataframe.columns.tolist(),
        index=_safe_index([""] + dataframe.columns.tolist(), rec_cols.get("user")),
    ) or None
    item_column = st.selectbox(
        "Recommendation item column",
        [""] + dataframe.columns.tolist(),
        index=_safe_index([""] + dataframe.columns.tolist(), rec_cols.get("item")),
    ) or None
    rating_column = st.selectbox(
        "Recommendation rating column",
        [""] + dataframe.columns.tolist(),
        index=_safe_index(
            [""] + dataframe.columns.tolist(),
            rec_cols.get("rating") if rec_cols.get("user") and rec_cols.get("item") else None,
        ),
    ) or None

    recommendation_columns = {"user": user_column, "item": item_column, "rating": rating_column}

    analyze = st.button("Analyze dataset", type="primary", use_container_width=True)

if analyze:
    try:
        with st.spinner("Profiling data, building workflow, training models, and generating explanations..."):
            _run_analysis(
                dataframe,
                target_column,
                selected_task,
                time_column,
                text_column,
                expertise,
                recommendation_columns,
            )
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

if "analysis" not in st.session_state:
    st.stop()

analysis = st.session_state["analysis"]
profile = analysis["profile"]
training = analysis["training_summary"]

tabs = st.tabs(
    [
        "Dashboard",
        "Dataset Intelligence",
        "Workflow Builder",
        "Model Recommendations",
        "Model Results",
        "Visual Lab",
        "AI Assistant",
        "Export",
    ]
)

with tabs[0]:
    _overview_tab(profile)

with tabs[1]:
    st.subheader("Missing Values")
    _render_dataframe(profile["missing_summary"], hide_index=True)
    st.subheader("Imbalance")
    st.json(profile["imbalance_summary"])
    st.subheader("Outliers")
    _render_dataframe(profile["outlier_summary"], hide_index=True)
    st.subheader("Detected Special Columns")
    st.json(
        {
            "datetime_columns": profile["datetime_columns"],
            "text_columns": profile["text_columns"],
            "identifier_columns": profile["identifier_columns"],
            "recommendation_columns": profile["recommendation_columns"],
        }
    )

with tabs[2]:
    _workflow_tab(analysis)

with tabs[3]:
    _render_recommendations(analysis["recommendations"])

with tabs[4]:
    _results_tab(training)

with tabs[5]:
    _visuals_tab(profile, training)

with tabs[6]:
    _assistant_tab(analysis)

with tabs[7]:
    _export_tab(analysis)
