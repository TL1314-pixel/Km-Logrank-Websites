import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from llm_extract import extract_km_data
from stats import indirect_comparison, multigroup_logrank_from_rows


st.set_page_config(
    page_title="Kaplan-Meier Log-Rank Tool",
    page_icon="KM",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #152034;
        --muted: #5a6475;
        --blue: #1f68d2;
        --blue-deep: #174f9f;
        --pink: #e64f8a;
        --pink-soft: #ffe6f0;
        --panel: #ffffff;
        --line: #d9e4f6;
        --soft: #f5f9ff;
    }

    .stApp {
        background:
            radial-gradient(circle at 0% 24%, rgba(255, 255, 245, 0.92) 0, rgba(255, 255, 245, 0.68) 22%, transparent 47%),
            linear-gradient(118deg, #e8ecfb 0%, #f8edf3 32%, #f5c4d4 64%, #b51b73 100%);
        color: var(--ink);
    }

    .stApp::before {
        display: none;
    }

    .stApp > header,
    .stApp [data-testid="stAppViewContainer"],
    .stApp [data-testid="stSidebar"] {
        position: relative;
        z-index: 1;
    }

    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: 0;
    }

    .intro, .notice, .result, .article-panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin: 0.75rem 0 1rem 0;
        box-shadow: 0 10px 24px rgba(31, 104, 210, 0.08);
    }

    .intro {
        border-left: 5px solid var(--blue);
    }

    .notice {
        background: var(--pink-soft);
        border-color: #ffc2da;
        border-left: 5px solid var(--pink);
    }

    .result {
        background: #edf5ff;
        border-color: #bfdbff;
        border-left: 5px solid var(--blue);
    }

    .article-panel {
        background: #fff7fb;
        border-color: #ffc2da;
        border-left: 5px solid var(--pink);
    }

    .small {
        color: var(--muted);
        font-size: 0.95rem;
    }

    div.stButton > button {
        background: var(--blue);
        color: white;
        border: 0;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-weight: 650;
    }

    div.stButton > button:hover {
        background: var(--blue-deep);
        color: white;
    }

    [data-testid="stMetricValue"] {
        color: var(--pink);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.25rem;
    }

    .stTabs [data-baseweb="tab"] {
        color: var(--blue);
        border-radius: 8px 8px 0 0;
        padding: 0.7rem 0.9rem;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: var(--pink);
        border-bottom: 3px solid var(--pink);
        font-weight: 700;
    }

    .stTabs [data-baseweb="tab"][aria-selected="false"] {
        color: var(--blue);
        font-weight: 650;
    }

    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] label p {
        color: var(--ink);
        font-weight: 650;
    }

    [data-testid="stRadio"] label,
    [data-testid="stRadio"] label p {
        color: var(--ink);
        font-weight: 650;
    }

    [data-testid="stRadio"] div[role="radiogroup"] label,
    [data-testid="stRadio"] div[role="radiogroup"] p {
        color: var(--ink);
    }

    [data-testid="stMarkdownContainer"] p {
        color: var(--ink);
    }

    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploader"] button p,
    [data-testid="stFileUploader"] button span,
    [data-testid="stFileUploader"] button svg {
        color: #ffffff;
        fill: #ffffff;
        stroke: #ffffff;
    }

    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.94);
        border: 1px solid var(--line);
        border-radius: 8px;
    }

    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {
        background: rgba(255, 255, 255, 0.94);
        border-radius: 8px;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary svg,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] strong {
        color: var(--ink);
        fill: var(--ink);
        stroke: var(--ink);
    }
    
    </style>
    """,
    unsafe_allow_html=True,
)

CACHED_RUN_DIR = Path("examples/cached_runs")
DEFAULT_CACHE_PATH = CACHED_RUN_DIR / "destiny_breast03_ab.json"


def list_cached_extractions() -> list[Path]:
    paths = sorted(CACHED_RUN_DIR.glob("*.json"))
    return [path for path in paths if path.exists()]


def cache_label(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f).get("title", path.stem)
    except (OSError, json.JSONDecodeError):
        return path.stem


st.title("Kaplan-Meier Curve Log-Rank Tool")

st.markdown(
    """
    <div class="intro">
    Upload a Kaplan-Meier curve, extract approximate event times and event indicators with an LLM,
    then compute log-rank test results for two or more treatment groups.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Website Manual: How to Use This Tool", expanded=False):
    st.markdown(
        """
        **1. Choose a data source**

        Keep **Use cached demo output instead of calling the API** checked for the hosted submission.
        Then select one of the cached Kaplan-Meier runs from the dropdown. Each cached run shows the KM curve
        used to create the extracted table.

        To analyze your own image, upload a Kaplan-Meier curve, uncheck cached mode, and click
        **Extract Event Data**. This requires a valid API key in the local `.env` file.

        **2. Review the extracted table**

        The table contains treatment group, approximate time, event indicator, and confidence.
        `event = 1` means an event such as death, progression, or relapse. `event = 0` means a censored
        observation. You can edit table rows before computing the test.

        **3. Understand confidence**

        Confidence is the extractor's estimated certainty for each row. It is not a statistical confidence
        interval and is not used in the log-rank test calculation.

        **4. Compute and interpret the log-rank test**

        Click **Compute Overall Log-Rank Test**. The website reports the test statistic, p-value, and a
        conclusion. If the p-value is below 0.05, reject the null hypothesis and conclude that the curves
        are statistically significantly different. If the p-value is not below 0.05, fail to reject the
        null hypothesis.

        **5. Use the indirect comparison tab**

        The indirect comparison tab estimates A vs C from A vs B and B vs C log hazard ratios. This is a
        teaching example and assumes the studies are reasonably comparable.
        """
    )

def load_cached_extraction() -> dict:
    with DEFAULT_CACHE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_cached_extraction_from_path(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def logrank_conclusion(result: dict, alpha: float = 0.05) -> str:
    groups = ", ".join(result["groups"])
    if result["p_value"] < alpha:
        return (
            f"Because p = {result['p_value']:.6f} is below {alpha}, reject the null hypothesis. "
            f"The survival curves for {groups} show a statistically significant difference."
        )

    return (
        f"Because p = {result['p_value']:.6f} is not below {alpha}, fail to reject the null hypothesis. "
        f"The extracted data do not show a statistically significant difference among {groups} groups."
    )


def cached_curve_image_path(cache_path: Path, extraction: dict) -> Path | None:
    image_path = extraction.get("curve_image")
    if not image_path:
        return None

    path = Path(image_path)
    if not path.is_absolute():
        path = cache_path.parent / path

    return path if path.exists() else None


def show_multigroup_logrank_result(result: dict) -> None:
    groups = ", ".join(result["groups"])
    st.markdown(
        f"""
        <div class="result">
        <h3>Overall Log-Rank Test Result</h3>
        <p><b>Groups:</b> {groups}</p>
        <p><b>Number of groups:</b> {result["group_count"]}</p>
        <p><b>Test statistic:</b> {result["test_statistic"]:.4f}</p>
        <p><b>p-value:</b> {result["p_value"]:.6f}</p>
        <p><b>Statistical conclusion:</b> {logrank_conclusion(result)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


tab_analysis, tab_indirect = st.tabs(
    ["KM Curve Analysis", "Indirect Comparison"]
)

with tab_analysis:
    st.subheader("1. Upload or Use Cached Data")

    if "extraction" not in st.session_state:
        st.session_state["extraction"] = load_cached_extraction()

    left, right = st.columns([1.1, 0.9])

    with left:
        uploaded = st.file_uploader(
            "Upload a Kaplan-Meier curve image",
            type=["png", "jpg", "jpeg"],
        )
        cached_paths = list_cached_extractions()
        use_cached = st.checkbox(
            "Use cached demo output instead of calling the API",
            value=True,
            help="Keep this on for the hosted submission. Turn it off only when using your own OpenAI API key.",
        )
        selected_cache_path = DEFAULT_CACHE_PATH
        if use_cached:
            selected_cache_path = st.selectbox(
                "Choose cached run",
                cached_paths,
                format_func=cache_label,
            )
            cached_preview = load_cached_extraction_from_path(selected_cache_path)
            curve_path = cached_curve_image_path(selected_cache_path, cached_preview)
            if curve_path is not None:
                st.image(
                    str(curve_path),
                    caption="Cached Kaplan-Meier curve used for this run",
                    use_container_width=True,
                )

    with right:
        st.markdown(
            """
            <div class="intro">
            <b>Event indicator rule</b><br>
            event = 1 means event/death/progression<br>
            event = 0 means censored observation<br><br>
            The extractor detects all visible curve groups from the legend or curve labels.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if uploaded is not None:
        st.image(uploaded, caption="Uploaded Kaplan-Meier curve", use_container_width=True)

    if st.button("Extract Event Data"):
        if use_cached:
            extraction = load_cached_extraction_from_path(selected_cache_path)
        else:
            if uploaded is None:
                st.error("Upload a curve image first, or turn on cached demo mode.")
                st.stop()

            suffix = "." + uploaded.name.split(".")[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                image_path = tmp.name

            with st.spinner("Calling the LLM API and extracting event observations..."):
                try:
                    extraction_obj = extract_km_data(image_path)
                    extraction = extraction_obj.model_dump()
                except RuntimeError as exc:
                    st.error(str(exc))
                    st.stop()

        st.session_state["extraction"] = extraction

    if "extraction" in st.session_state:
        extraction = st.session_state["extraction"]

        st.subheader("2. Review Extracted Observations")
        st.markdown(
            '<p class="small">These rows are approximate. Edit the table before testing if the image extraction looks wrong.</p>',
            unsafe_allow_html=True,
        )

        edited_df = st.data_editor(
            pd.DataFrame(extraction["rows"]),
            num_rows="dynamic",
            use_container_width=True,
        )

        st.markdown(
            """
            <div class="intro">
            The confidence column is the extractor's estimated certainty for each row from the Kaplan-Meier curve.
            A value near 1 means the point was easier to identify from the curve, while a lower value means the
            event or censoring time was more uncertain. Confidence is for review only and is not used directly in
            the log-rank test calculation.
            </div>
            """,
            unsafe_allow_html=True,
        )

        arms = sorted(edited_df["arm"].dropna().unique())

        st.subheader("3. Compute Log-Rank Test")
        if len(arms) < 2:
            st.warning("At least two treatment arms are required.")
        else:
            st.markdown(
                f'<p class="small">Detected groups: <b>{", ".join(arms)}</b></p>',
                unsafe_allow_html=True,
            )

            if st.button("Compute Overall Log-Rank Test"):
                result = multigroup_logrank_from_rows(edited_df.to_dict("records"))
                show_multigroup_logrank_result(result)
                st.json(result)

        st.subheader("LLM Notes")
        st.write(extraction.get("notes", ""))

with tab_indirect:
    st.subheader("Extra Credit: Indirect A vs C Comparison")
    st.markdown(
        """
        <div class="article-panel">
        <b>Example article pair for HER2-positive metastatic breast cancer</b><br>
        Article 1 compares <b>A: trastuzumab deruxtecan</b> vs <b>B: trastuzumab emtansine</b>
        in DESTINY-Breast03. The long-term analysis reported PFS HR 0.30
        with 95% CI 0.24 to 0.38.<br>
        Article 2 compares <b>B: trastuzumab emtansine</b> vs
        <b>C: lapatinib plus capecitabine</b> in EMILIA. Published summaries report
        PFS HR 0.65 with 95% CI 0.55 to 0.77.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Use similar populations, endpoints, follow-up definitions, and HR orientation before treating an indirect comparison as meaningful."
    )

    st.markdown(
        """
        Sources:
        [DESTINY-Breast03 long-term analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11333275/) and
        [EMILIA study summary](https://www.hematologyandoncology.net/files/2013/11/ho1013_sup161.pdf).
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Article 1: A vs B**")
        log_hr_ab = st.number_input(
            "log(HR) for A vs B",
            value=-1.20397,
            help="Example uses log(0.30) from DESTINY-Breast03 PFS.",
        )
        se_ab = st.number_input(
            "SE for A vs B",
            value=0.11723,
            min_value=0.0001,
            help="Approximate SE derived from the published 95% CI.",
        )

    with col2:
        st.markdown("**Article 2: B vs C**")
        log_hr_bc = st.number_input(
            "log(HR) for B vs C",
            value=-0.43078,
            help="Example uses log(0.65) from EMILIA PFS.",
        )
        se_bc = st.number_input(
            "SE for B vs C",
            value=0.08583,
            min_value=0.0001,
            help="Approximate SE derived from the published 95% CI.",
        )

    if st.button("Compute Indirect A vs C"):
        indirect = indirect_comparison(log_hr_ab, se_ab, log_hr_bc, se_bc)

        st.markdown(
            f"""
            <div class="result">
            <h3>Indirect A vs C Result</h3>
            <p><b>log(HR):</b> {indirect["log_hr_ac"]:.4f}</p>
            <p><b>Estimated HR:</b> {indirect["hr_ac"]:.4f}</p>
            <p><b>95% CI:</b> {indirect["ci_95_lower"]:.4f} to {indirect["ci_95_upper"]:.4f}</p>
            <p><b>z:</b> {indirect["z_value"]:.4f} &nbsp; <b>p-value:</b> {indirect["p_value"]:.6f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.json(indirect)
