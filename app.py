"""
Data Lineage Stitching Agent — Streamlit UI

Run:  streamlit run src/ui/app.py
      (set API_BASE_URL env var or enter the URL in the sidebar)
"""
from __future__ import annotations

import io
import json
import os
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

from src.ui.api_client import LineageApiClient, ApiError
from src.ui.components import (
    status_chip, render_mermaid, render_graphviz, render_system_legend,
    render_workflow_progress, section_header, metric_row,
    empty_state, confidence_badge, gap_type_badge, PAGE_DESCRIPTIONS,
)
from src.sme.email_handler import parse_responses_from_text
from src.sme.file_handlers import FileHandlerError, extract_text_from_file
from src.sme.artifact_replies import ArtifactReplyError, build_artifact_responses, classify_upload
from src.auth import ROLE_RANK, role_can_publish, role_for_user

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Data Lineage Agent",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None,
)

# ---------------------------------------------------------------------------
# RAISE / Capgemini theme
# ---------------------------------------------------------------------------

def _apply_raise_styles() -> None:
    st.markdown("""
    <style>
        /* ── Hide default Streamlit chrome ── */
        #MainMenu, footer,
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        div[data-testid="stStatusWidget"],
        div[data-testid="stHeader"],
        header[data-testid="stHeader"] {
            display: none !important;
            height: 0 !important;
        }

        /* ── Collapse the top gap left by the hidden header ── */
        .block-container {
            padding-top: 0.5rem !important;
        }

        /* ── Global background ── */
        .stApp, div[data-testid="stAppViewContainer"] {
            background-color: #2d1e5f !important;
        }

        /* ── Main content area ── */
        .block-container {
            background-color: #2d1e5f !important;
            padding-top: 1rem !important;
        }

        /* ── Sidebar ── */
        section[data-testid="stSidebar"] {
            background-color: #1e123a !important;
            border-right: 1px solid #3d2b70 !important;
        }
        section[data-testid="stSidebar"] * {
            color: #e8e0ff !important;
        }
        section[data-testid="stSidebar"] .stRadio label {
            color: #e8e0ff !important;
        }
        section[data-testid="stSidebar"] .stButton > button {
            background-color: #4a3587 !important;
            color: white !important;
            border: none !important;
            border-radius: 4px !important;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background-color: #5e44a8 !important;
        }
        section[data-testid="stSidebar"] hr {
            border-color: #3d2b70 !important;
        }
        section[data-testid="stSidebar"] .stExpander {
            background-color: #3d2b70 !important;
            border: 1px solid #4a3587 !important;
            border-radius: 4px !important;
        }

        /* ── Text colours ── */
        h1, h2, h3, h4, h5, h6, p, label, .stMarkdown {
            color: #e8e0ff !important;
        }
        .stCaption, small { color: #b0a8d0 !important; }

        /* ── Metric cards ── */
        div[data-testid="stMetric"] {
            background-color: #1e123a !important;
            border: 1px solid #3d2b70 !important;
            border-radius: 6px !important;
            padding: 12px !important;
        }
        div[data-testid="stMetric"] label { color: #b0a8d0 !important; }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-size: 2rem !important;
        }

        /* ── Primary buttons ── */
        .stButton > button[kind="primary"] {
            background-color: #1e88e5 !important;
            color: white !important;
            border: none !important;
            border-radius: 4px !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #0d47a1 !important;
        }
        .stButton > button {
            background-color: #3d2b70 !important;
            color: #e8e0ff !important;
            border: 1px solid #4a3587 !important;
            border-radius: 4px !important;
        }
        .stButton > button:hover {
            background-color: #4a3587 !important;
        }

        /* ── Button tooltips ── */
        [data-testid="stTooltip"],
        [data-testid="stTooltipContent"],
        div[data-baseweb="popover"] [role="tooltip"] {
            background-color: #ffffff !important;
            color: #1e123a !important;
            border: 1px solid #d9d3eb !important;
        }
        [data-testid="stTooltip"] *,
        [data-testid="stTooltipContent"] *,
        div[data-baseweb="popover"] [role="tooltip"] * {
            color: #1e123a !important;
        }

        /* ── Expanders ── */
        div[data-testid="stExpander"] {
            background-color: #1e123a !important;
            border: 1px solid #3d2b70 !important;
            border-radius: 6px !important;
        }
        div[data-testid="stExpander"] summary {
            color: #e8e0ff !important;
        }

        /* ── DataFrames / tables ── */
        .stDataFrame { background-color: #1e123a !important; }
        .stDataFrame th {
            background-color: #3d2b70 !important;
            color: white !important;
        }
        .stDataFrame td { color: #e8e0ff !important; }

        /* ── Tabs ── */
        div[data-testid="stTabs"] button {
            color: #b0a8d0 !important;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #ffffff !important;
            border-bottom-color: #1e88e5 !important;
        }

        /* ── Inputs ── */
        .stTextInput input, .stTextArea textarea, .stSelectbox select {
            background-color: #ffffff !important;
            color: #333333 !important;
            border-color: #4a3587 !important;
            border-radius: 4px !important;
        }

        /* ── Code blocks ── */
        code, pre {
            background-color: #1e123a !important;
            color: #c0b8e8 !important;
            border: 1px solid #3d2b70 !important;
            border-radius: 4px !important;
        }

        /* ── Dividers ── */
        hr { border-color: #3d2b70 !important; }

        /* ── Alerts ── */
        div[data-testid="stAlert"] {
            border-radius: 4px !important;
        }

        /* ── Spinner ── */
        div[data-testid="stSpinner"] { color: #1e88e5 !important; }
    </style>
    """, unsafe_allow_html=True)


_apply_raise_styles()

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

_DEFAULTS = {
    "run_id":          None,
    "page":            "Dashboard",
    "api_url":         os.getenv("API_BASE_URL", "http://localhost:8000"),
    "last_error":      None,
    "last_run_result": None,
    "authenticated_user": None,
    "authenticated_role": None,
    "auth_token": None,
}
for key, val in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def _bootstrap_run_from_url() -> None:
    param_run = st.query_params.get("run")
    if param_run and not st.session_state.run_id:
        st.session_state.run_id = param_run
        st.session_state["_run_needs_validation"] = True

_bootstrap_run_from_url()


# ---------------------------------------------------------------------------
# API client (created fresh each run to pick up URL changes)
# ---------------------------------------------------------------------------

def client() -> LineageApiClient:
    return LineageApiClient(st.session_state.api_url, token=st.session_state.auth_token)


st.markdown("""
<style>

/* Dialog background */
[data-testid="stDialog"] > div {
    background-color: #2d1e5f !important;
    color: #1e123a !important;
    border: 1px solid #4a3587 !important;
}

/* Form container */
[data-testid="stForm"] {
    background-color: #2d1e5f !important;
    padding: 1rem !important;
    border-radius: 10px !important;
    border: 1px solid #4a3587 !important;
}

/* Labels */
.stTextInput label,
.stTextArea label {
    color: #1e123a !important;
    font-weight: 500;
}

/* Text input fields */
.stTextInput input {
    background-color: #ffffff !important;
    color: #1e123a !important;
    border: 1px solid #4a3587 !important;
}

/* Password field */
.stTextInput input[type="password"] {
    background-color: #ffffff !important;
    color: #1e123a !important;
}

/* Placeholder text */
.stTextInput input::placeholder {
    color: #756b99 !important;
}

/* Keep typed credentials visible in normal, focused, and autofill states. */
.stTextInput input:focus,
.stTextInput input:-webkit-autofill,
.stTextInput input:-webkit-autofill:focus {
    color: #1e123a !important;
    -webkit-text-fill-color: #1e123a !important;
    caret-color: #1e123a !important;
}

/* Button */
.stButton button,
.stFormSubmitButton button {
    background-color: #1e88e5 !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #0d47a1 !important;
}

/* Dialog title */
[data-testid="stDialog"] h1,
[data-testid="stDialog"] h2,
[data-testid="stDialog"] h3 {
    color: #1e123a !important;
}

</style>
""", unsafe_allow_html=True)


@st.dialog("Data Lineage Stitching Agent")
def render_login() -> None:
    """Show the authenticated application entry point as a modal dialog."""
    logo_left, logo_center, logo_right = st.columns([1, 2, 1])
    with logo_center:
        st.image("assets/capgemini-logo.png", use_container_width=True)
    st.markdown(
        "<div style='text-align:center; padding:0 0 0.5rem;'>"
        "<div style='font-size:1.05rem; font-weight:600; color:#1e123a;'>"
        "Insights &amp; Data"
        "</div>"
        "<div style='color:#1e123a;'>Sign in to Data Lineage Stitching Agent </div>"
        "</div>",
        unsafe_allow_html=True,
    )
    
    with st.form("lineage_login"):
        username = st.text_input("User ID", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        try:
            result = client().login(username, password)
            if result:
                st.session_state.authenticated_user = result["username"]
                st.session_state.authenticated_role = result["role"]
                st.session_state.auth_token = result.get("token")
                st.rerun()
        except ApiError:
            st.error("Invalid username or password.")
        except Exception as exc:
            st.error(f"Unable to sign in: {exc}")


if not st.session_state.authenticated_user:
    render_login()
    st.stop()


def _api_call(fn, *args, **kwargs):
    """Run an API call and surface errors cleanly."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        if exc.status_code == 404:
            return None
        st.error(f"API error {exc.status_code}: {exc.detail[:300]}")
        return None
    except Exception as exc:
        st.error(f"Connection error: {exc}")
        return None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    with st.sidebar:
        st.image("assets/capgemini-logo.png", width=150)
        st.markdown("""
        <div style="padding-top:8px;">
            <div class="app-name">Data Lineage Stitching Agent<span style="font-size: 16px; opacity: 0.7; font-weight: normal; vertical-align: super;"></span></div>
            
        </div>
        """, unsafe_allow_html=True)
        st.divider()
        st.caption(
            f"Signed in: {st.session_state.authenticated_user} "
            f"({st.session_state.authenticated_role})"
        )
        if st.button("Sign out", use_container_width=True):
            st.session_state.authenticated_user = None
            st.session_state.authenticated_role = None
            st.session_state.auth_token = None
            st.rerun()

        # API connection
        with st.expander("⚙️ API Settings", expanded=False):
            url = st.text_input("Backend URL", value=st.session_state.api_url,
                                key="api_url_input")
            if url != st.session_state.api_url:
                st.session_state.api_url = url
                st.rerun()
            health = _api_call(client().health)
            if health:
                st.success("Connected ✓")
                catalog_cfg = health.get("catalog_config", {})
                alation_ready  = catalog_cfg.get("alation_ready", False)
                collibra_ready = catalog_cfg.get("collibra_ready", False)
                st.caption("✅ Alation configured" if alation_ready else "⚠️ Alation: not configured")
                st.caption("✅ Collibra configured" if collibra_ready else "⚠️ Collibra: not configured")
            else:
                st.error("Cannot reach API")

        st.divider()

        # Navigation
        pages = [
            "Dashboard",
            "New Run",
            "Lineage Graph",
            "Gaps & Questions",
            "Submit Responses",
            "Publish",
            "Audit Trail",
        ]
        selected = st.radio("Navigation", pages,
                            index=pages.index(st.session_state.page))
        st.caption(PAGE_DESCRIPTIONS[selected])
        if selected != st.session_state.page:
            st.session_state.page = selected
            st.rerun()

        # Run selector
        if st.session_state.run_id:
            st.divider()
            st.caption("Active run:")
            st.code(st.session_state.run_id[:18] + "...", language=None)
            run = _api_call(client().get_run, st.session_state.run_id)
            if run:
                status_chip(run.get("status", "unknown"))
            if st.button("Clear active run", use_container_width=True):
                st.session_state.run_id = None
                st.session_state.last_run_result = None
                st.query_params.pop("run", None)
                st.rerun()


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------

def page_dashboard() -> None:
    section_header("📊 Dashboard", "All lineage runs")

    col_refresh, col_new, *_ = st.columns([1, 1, 4])
    if col_refresh.button("🔄 Refresh", use_container_width=True):
        st.rerun()
    if col_new.button("➕ New Run", use_container_width=True, type="primary"):
        st.session_state.page = "New Run"
        st.rerun()

    runs = _api_call(client().list_runs) or []

    if not runs:
        empty_state("📭", "No runs yet", "Click 'New Run' to upload artifacts and start.")
        return

    # Build display table
    rows = []
    for r in runs:
        rows.append({
            "Run ID":      r["run_id"][:18] + "...",
            "Status":      r["status"],
            "Nodes":       r["node_count"],
            "Edges":       r["edge_count"],
            "Open Gaps":   r["gaps_open"],
            "_run_id":     r["run_id"],
        })

    df = pd.DataFrame(rows)
    display_df = df.drop(columns=["_run_id"])

    # Colour the status column
    def highlight_status(val):
        colours = {
            "published": "background-color:#e8f5e9",
            "emails_sent": "background-color:#f3e5f5",
            "error": "background-color:#ffebee",
            "publish_failed": "background-color:#ffebee",
        }
        return colours.get(val, "")

    st.dataframe(
        display_df.style.map(highlight_status, subset=["Status"]),
        use_container_width=True,
        hide_index=True,
    )

    # Row-level actions
    st.subheader("Select a run to work with")
    run_options = {f"{r['run_id'][:18]}… ({r['status']})": r["run_id"] for r in runs}
    chosen_label = st.selectbox("Run", list(run_options.keys()), label_visibility="collapsed")
    chosen_id = run_options[chosen_label]

    def _select_run(run_id: str, page: str) -> None:
        st.session_state.run_id = run_id
        st.query_params["run"] = run_id
        st.session_state.page = page
        st.rerun()

    action_cols = st.columns(4)
    if action_cols[0].button("🔍 Open", use_container_width=True, type="primary"):
        _select_run(chosen_id, "Lineage Graph")
    if action_cols[1].button("⚠️ View Gaps", use_container_width=True):
        _select_run(chosen_id, "Gaps & Questions")
    if action_cols[2].button("📧 Respond", use_container_width=True):
        _select_run(chosen_id, "Submit Responses")
    if action_cols[3].button("📤 Publish", use_container_width=True):
        _select_run(chosen_id, "Publish")


# ---------------------------------------------------------------------------
# Page: New Run
# ---------------------------------------------------------------------------

def page_new_run() -> None:
    section_header("🚀 New Run", "Upload artifacts to start lineage extraction")

    with st.form("new_run_form"):
        st.subheader("1. Upload artifacts")
        uploaded = st.file_uploader(
            "SQL scripts, notebooks, DLT pipelines, ADF/Power BI JSON, ETL control tables (.csv), "
            "and text documents (.txt, .md, .docx, .pdf, .xlsx)",
            accept_multiple_files=True,
            type=["sql", "ipynb", "py", "json", "csv", "txt", "md", "docx", "pdf", "xlsx"],
        )

        st.subheader("2. Configuration")
        col_catalog, col_types = st.columns(2)
        catalog = col_catalog.selectbox(
            "Target catalog",
            ["dry_run", "alation", "collibra"],
            index=0,
            help="dry_run: serialise payload without publishing. Use alation/collibra once credentials are configured.",
        )
        artifact_types_hint = col_types.text_input(
            "Artifact type hints (optional)",
            placeholder="sql,notebook,dlt,adf,text  (one per file, in order)",
            help="Leave blank for auto-detection. Use this to disambiguate e.g. a .json that is an ADF pipeline.",
        )

        submitted = st.form_submit_button("▶️ Start Run", type="primary", use_container_width=True)

    if submitted:
        if not uploaded:
            st.error("Please upload at least one artifact file.")
            return

        with st.spinner("Starting run — parsing artifacts and building lineage graph…"):
            files = [
                ("files", (f.name, io.BytesIO(f.read()), "application/octet-stream"))
                for f in uploaded
            ]
            result = _api_call(
                client().start_run,
                files=files,
                catalog=catalog,
                artifact_types=artifact_types_hint,
            )

        if result:
            run_id = result["run_id"]
            st.session_state.run_id = run_id
            st.query_params["run"] = run_id
            st.session_state.last_run_result = result
            st.success(f"Run started: `{run_id}`")
        else:
            st.error("Failed to start run. Check that the API is running.")

    if st.session_state.last_run_result and st.session_state.run_id:
        _show_run_result(st.session_state.last_run_result)


def _show_run_result(run: dict) -> None:
    """Show a summary card after starting or refreshing a run."""
    status = run.get("status", "unknown")
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodes", run.get("node_count", 0))
    col2.metric("Edges", run.get("edge_count", 0))
    col3.metric("Open Gaps", run.get("gaps_open", 0))
    col4.metric("Iteration", run.get("iteration", 0))

    render_workflow_progress(status)

    if status == "emails_sent":
        st.warning(
            "⏸️ Waiting for SME responses. Questions have been emailed. "
            "Submit replies via the **Submit Responses** page."
        )
        if st.button("➡️ Go to Submit Responses"):
            st.session_state.page = "Submit Responses"
            st.rerun()
    elif status in ("finalized", "visuals_ready", "published"):
        st.success("✅ Lineage extraction complete!")
        if st.button("🗺️ View Lineage Graph"):
            st.session_state.page = "Lineage Graph"
            st.rerun()


# ---------------------------------------------------------------------------
# Page: Lineage Graph
# ---------------------------------------------------------------------------

def page_lineage_graph() -> None:
    section_header("🕸️ Lineage Graph", "Visual cross-system lineage map")

    run_id = _require_run()
    if not run_id:
        return

    run = _api_call(client().get_run, run_id)
    lineage = _api_call(client().get_lineage, run_id)
    lineage_edges = (lineage or {}).get("edges", [])
    pending_approvals = sum(
        not (
            edge.get("review_status") == "approved"
            and role_for_user(edge.get("reviewed_by")) == "Data Owner"
        )
        for edge in lineage_edges
    )

    if run:
        render_workflow_progress(run.get("status", ""))
        metric_row([
            ("Nodes",      str(run.get("node_count", 0)), None),
            ("Edges",      str(run.get("edge_count", 0)), None),
            ("Open Gaps",  str(run.get("gaps_open", 0)),  None),
            ("Pending approvals", str(pending_approvals), None),
            ("Iteration",  str(run.get("iteration", 0)),  None),
        ])
        if pending_approvals:
            st.warning(
                f"⚠️ {pending_approvals} lineage edge"
                f"{'s' if pending_approvals != 1 else ''} still require"
                " Data Owner approval before publishing."
            )
        else:
            st.success("✅ All lineage edges have Data Owner approval.")

    st.subheader("System legend")
    render_system_legend()
    st.markdown("")

    # Diagram and data views
    tab_mermaid, tab_dot, tab_nodes, tab_lineage = st.tabs([
        "📊 Table View", "🔵 Graphviz DOT", "🗂️ Tables and Datasets",
        "↔️ Table & Column Lineage Approval",
    ])

    with tab_mermaid:
        visuals = _api_call(client().get_visuals, run_id)
        if visuals:
            height = st.slider("Diagram height", 300, 1200, 500, 50, key="mermaid_height")
            render_mermaid(visuals.get("mermaid", ""), height=height)

            with st.expander("📋 Raw Mermaid source"):
                st.code(visuals.get("mermaid", ""), language="text")
        else:
            empty_state("⌛", "Diagram not yet generated",
                        "The run must reach the 'visuals_ready' stage.")

    with tab_dot:
        if visuals:
            dot = visuals.get("graphviz", "")
            height_dot = st.slider("Diagram height", 300, 1200, 600, 50, key="dot_height")
            render_graphviz(dot, height=height_dot)
            with st.expander("📋 Raw DOT source"):
                st.code(dot, language="dot")
        else:
            empty_state("⌛", "Not yet available")

    with tab_nodes:
        if lineage and lineage.get("nodes"):
            def _display_path(n: dict) -> str:
                # For adf:// placeholder nodes, the actual storage path is
                # in the description field — show that instead.
                fp = n["full_path"]
                if fp.startswith("adf://") and n.get("description"):
                    return n["description"]
                return fp

            df = pd.DataFrame([
                {
                    "Name":      n["name"],
                    "System":    n["system"],
                    "Full Path": _display_path(n),
                    "Owner":     n.get("owner") or "—",
                }
                for n in lineage["nodes"]
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            empty_state("🗂️", "No nodes yet")

    with tab_lineage:
        if lineage and lineage.get("edges"):
            edges = lineage["edges"]
            st.caption(
                "Expand a table row to inspect its source-to-target column mappings."
            )
            header = st.columns([2, 2, 2, 1, 1, 1.5])
            header[0].markdown("**Target table**")
            header[1].markdown("**Source table**")
            header[2].markdown("**System boundary**")
            header[3].markdown("**Confidence**")
            header[4].markdown("**Columns**")
            header[5].markdown("**Approval**")

            for edge in edges:
                source_name = _node_name(lineage, edge["source_id"])
                target_name = _node_name(lineage, edge["target_id"])
                mappings = edge.get("column_mappings", [])
                review_status = edge.get("review_status", "pending")
                approval_role = role_for_user(edge.get("reviewed_by"))
                row = st.columns([2, 2, 2, 1, 1, 1.5])
                row[0].markdown(f"📦 `{target_name}`")
                row[1].markdown(f"`{source_name}`")
                row[2].markdown(edge.get("system_boundary") or "—")
                row[3].markdown(
                    f'{edge.get("confidence", 0):.0%}<br>'
                    f'<small>{edge.get("confidence_level", "low")}</small>',
                    unsafe_allow_html=True,
                )
                row[4].markdown(str(len(mappings)))
                row[5].markdown(
                    f"{'✅' if review_status == 'approved' else '❌' if review_status == 'rejected' else '⏳'} "
                    f"{approval_role or review_status}"
                )

                with st.expander(
                    f"Expand {target_name} ← {source_name}",
                    expanded=False,
                ):
                    st.markdown(
                        f"**Table lineage:** `{source_name}` → `{target_name}`  \n"
                        f"**System boundary:** {edge.get('system_boundary') or '—'}  \n"
                        f"**Transformation:** {edge.get('transformation') or '—'}  \n"
                        + (f"**⚠ Unexplained helpers:** {', '.join(edge['opaque_calls'])}  \n"
                           if edge.get('opaque_calls') else "")
                        + f"**Table confidence:** {edge.get('confidence', 0):.0%} "
                        f"({edge.get('confidence_level', 'low')})  \n"
                        f"**Approval status:** {review_status}  \n"
                        f"**Approval obtained from:** "
                        f"{approval_role or '—'} ({edge.get('reviewed_by') or '—'})"
                    )
                    if not mappings:
                        st.info("No column-level mappings were extracted for this relationship.")
                    else:
                        tree_lines = []
                        for index, mapping in enumerate(mappings):
                            branch = "└──" if index == len(mappings) - 1 else "├──"
                            source_column = mapping["source_column"]
                            source_display = (
                                mapping.get("transformation")
                                or (f"{source_name}.{source_column}"
                                    if "." not in source_column else source_column)
                            )
                            tree_lines.append(
                                f"{branch} {mapping['target_column']} ← {source_display}"
                            )
                        st.code(f"{target_name}\n" + "\n".join(tree_lines), language="text")
                        st.dataframe(
                            pd.DataFrame([
                                {
                                    "Source column": mapping["source_column"],
                                    "Target column": mapping["target_column"],
                                    "Transformation": mapping.get("transformation")
                                    or "direct mapping",
                                    "Confidence": f'{mapping.get("confidence", 0):.0%}',
                                    "Level": mapping.get("confidence_level", "low"),
                                    "Evidence": mapping.get("evidence") or "—",
                                }
                                for mapping in mappings
                            ]),
                            use_container_width=True,
                            hide_index=True,
                        )

                    reviewer = st.session_state.authenticated_user
                    reviewer_role = st.session_state.authenticated_role
                    data_owner_approved = (
                        review_status == "approved" and approval_role == "Data Owner"
                    )
                    if data_owner_approved:
                        st.success(
                            f"🔒 Read-only: approved by Data Owner "
                            f"({edge.get('reviewed_by')})."
                        )
                    elif not reviewer:
                        st.warning("Sign in as an authorized reviewer to make a decision.")
                    else:
                        if review_status == "rejected":
                            st.error(
                                f"Rejected: {edge.get('review_reason') or 'No reason recorded'}"
                            )
                        reason = st.text_input(
                            "Rejection reason (required when rejecting)",
                            key=f"graph_review_reason_{edge['id']}",
                        )
                        if edge.get("stewardship_flag"):
                            st.info("🏷️ Stewardship required (set by a Data Steward).")
                        approve_col, reject_col, flag_col = st.columns(3)
                        if approve_col.button(
                            "✅ Approve lineage",
                            key=f"graph_approve_{edge['id']}",
                        ):
                            with st.spinner("Saving approval…"):
                                result = _api_call(
                                    client().review_lineage_edge,
                                    run_id,
                                    edge["id"],
                                    "approve",
                                )
                            if result:
                                st.success("Lineage edge approved.")
                                st.rerun()
                        if reject_col.button(
                            "❌ Reject lineage",
                            key=f"graph_reject_{edge['id']}",
                        ):
                            if not reason.strip():
                                st.error("A rejection reason is required.")
                            else:
                                with st.spinner("Saving rejection…"):
                                    result = _api_call(
                                        client().review_lineage_edge,
                                        run_id,
                                        edge["id"],
                                        "reject",
                                        reason,
                                    )
                                if result:
                                    st.success("Lineage edge rejected.")
                                    st.rerun()
                        if ROLE_RANK.get(reviewer_role, 0) >= ROLE_RANK["Domain Steward"] and flag_col.button(
                            "🏷️ Stewardship required",
                            key=f"graph_flag_{edge['id']}",
                        ):
                            with st.spinner("Saving flag…"):
                                result = _api_call(
                                    client().review_lineage_edge,
                                    run_id,
                                    edge["id"],
                                    "flag_stewardship",
                                )
                            if result:
                                st.success("Flagged: stewardship required.")
                                st.rerun()
        else:
            empty_state("↔️", "No table relationships available")


def _node_name(lineage: dict, node_id: str) -> str:
    for n in lineage.get("nodes", []):
        if n["id"] == node_id:
            return n["name"]
    return node_id[:12]


# ---------------------------------------------------------------------------
# Page: Gaps & Questions
# ---------------------------------------------------------------------------

def page_gaps_and_questions() -> None:
    section_header("⚠️ Gaps & Questions", "Open lineage gaps and generated SME questions")

    run_id = _require_run()
    if not run_id:
        return

    tab_gaps, tab_questions = st.tabs(["🔍 Gaps", "📧 SME Questions"])

    with tab_gaps:
        col_filter, _ = st.columns([1, 3])
        gap_filter = col_filter.selectbox(
            "Show", ["All", "Open only", "Resolved only"], key="gap_filter"
        )
        resolved_param = None if gap_filter == "All" else gap_filter == "Resolved only"

        gaps_data = _api_call(client().get_gaps, run_id, resolved=resolved_param)
        if not gaps_data:
            return

        metric_row([
            ("Total Gaps",    str(gaps_data.get("total", 0)),    None),
            ("Open",          str(gaps_data.get("open", 0)),     None),
            ("Resolved",      str(gaps_data.get("resolved", 0)), None),
        ])

        gaps = gaps_data.get("gaps", [])
        if not gaps:
            empty_state("✅", "No gaps found", "The lineage graph is complete.")
            return

        for gap in gaps:
            icon = "✅" if gap["resolved"] else "⚠️"
            with st.expander(
                f"{icon} {gap_type_badge(gap['gap_type'])} — {gap['description'][:80]}",
                expanded=not gap["resolved"],
            ):
                st.markdown(f"**Description:** {gap['description']}")
                if gap.get("node_id"):
                    st.caption(f"Node ID: `{gap['node_id']}`")
                if gap.get("edge_id"):
                    st.caption(f"Edge ID: `{gap['edge_id']}`")
                if gap.get("sme_email"):
                    st.caption(f"📧 Assigned SME: {gap['sme_email']}")
                st.caption(f"Gap ID: `{gap['id']}`")

    with tab_questions:
        col_q_filter, _ = st.columns([1, 3])
        q_filter = col_q_filter.selectbox(
            "Show", ["All", "Pending only", "Answered only"], key="q_filter"
        )
        answered_param = None if q_filter == "All" else q_filter == "Answered only"

        q_data = _api_call(client().get_questions, run_id, answered=answered_param)
        if not q_data:
            return

        metric_row([
            ("Total Questions", str(q_data.get("total", 0)),   None),
            ("Pending",         str(q_data.get("pending", 0)), None),
        ])

        questions = q_data.get("questions", [])
        if not questions:
            empty_state("📭", "No questions generated yet",
                        "Questions are generated when gaps are detected.")
            return

        for q in questions:
            status_icon = "✅" if q["answered"] else "⏳"
            label = f"{status_icon} [{q['gap_type']}] {q['question'][:80]}"
            with st.expander(label, expanded=not q["answered"]):
                st.markdown(f"**Question:**\n\n> {q['question']}")
                cols = st.columns(3)
                cols[0].caption(f"Gap ID: `{q['gap_id']}`")
                cols[1].caption(f"SME: {q.get('sme_email') or 'not assigned'}")
                cols[2].caption(f"Send status: {q.get('send_status') or '—'}")

                if not q["answered"]:
                    # Copy-to-clipboard helper
                    ref = q["gap_id"]
                    st.code(f"[REF:{ref}]: <your answer here>", language="text")
                    st.caption("Include the line above in your email reply.")


# ---------------------------------------------------------------------------
# Page: Submit Responses
# ---------------------------------------------------------------------------

def page_submit_responses() -> None:
    section_header("📧 Submit SME Responses",
                   "Paste email replies or upload response files to resume the lineage run")

    run_id = _require_run()
    if not run_id:
        return

    run = _api_call(client().get_run, run_id)
    if not run:
        return

    status = run.get("status", "")
    if status != "emails_sent":
        if status in ("finalized", "visuals_ready", "published"):
            st.success("✅ All gaps resolved — no responses needed.")
            if st.button("🗺️ View Lineage Graph"):
                st.session_state.page = "Lineage Graph"
                st.rerun()
        else:
            st.info(f"This run is currently in status **{status}**. "
                    "Responses can only be submitted when status is `emails_sent`.")
        return

    # Show each question with its answer input directly below it
    q_data = _api_call(client().get_questions, run_id, answered=False)
    questions = q_data.get("questions", []) if q_data else []

    if not questions:
        st.info("No pending questions found.")
        return

    st.subheader(f"📋 {len(questions)} question{'s' if len(questions) != 1 else ''} awaiting answers")
    responder_role = st.session_state.authenticated_role
    st.info(f"Responses will be recorded under the signed-in role: **{responder_role}**")

    upload_answers = {}
    upload_errors = []
    upload_artifacts: list[dict] = []   # scripts/notebooks/ADF-PBI JSON sent as the answer

    # Each question accepts either typed text or an uploaded document. The
    # extracted document text is associated with this question's gap ID.
    for i, q in enumerate(questions):
        gap_id = q["gap_id"]
        answer_key = f"answer_{gap_id}"
        st.markdown(f"**Q{i + 1} — {gap_type_badge(q['gap_type'])}**")
        st.markdown(f"> {q['question']}")
        st.text_input(
                    "Your answer",
                    key=answer_key,
                    placeholder="Type your answer here…",
                    label_visibility="collapsed",
                )
        uploaded_files = st.file_uploader(
            "OR Upload response documents or lineage scripts",
            type=["txt", "docx", "xlsx", "pdf", "json", "sql", "py", "ipynb"],
            key=f"response_file_{gap_id}",
            accept_multiple_files=True,
            help="Upload one or more documents with the answer, or .sql / .py / .ipynb scripts and "
                 "ADF / Power BI .json that contain the missing lineage (e.g. a notebook plus its "
                 "helper modules) — the agent parses them all.",
        )
        answer_parts: list[str] = []
        for uploaded in uploaded_files or []:
            try:
                kind, artifact = classify_upload(uploaded.name, uploaded.getvalue())
                if kind == "artifact":
                    upload_artifacts.extend(build_artifact_responses(
                        artifact, responder_role, run_id, explicit_gap_ids=[gap_id],
                    ))
                    st.caption(f"🧩 Lineage artifact ready to parse: {uploaded.name}")
                    continue
                extracted_text = extract_text_from_file(
                    uploaded.name, uploaded.getvalue()
                ).strip()
                parsed = parse_responses_from_text(
                    extracted_text,
                    sme_email=responder_role,
                    run_id=run_id,
                )
                matching = [
                    item["raw_answer"].strip()
                    for item in parsed
                    if item.get("gap_id") == gap_id and item.get("raw_answer", "").strip()
                ]
                text = "\n".join(matching) or extracted_text
                if not text:
                    upload_errors.append(f"{uploaded.name}: no answer text found")
                else:
                    answer_parts.append(text)
                    st.caption(f"📄 Uploaded answer ready: {uploaded.name}")
            except (FileHandlerError, ArtifactReplyError, ValueError) as exc:
                upload_errors.append(f"{uploaded.name}: {exc}")
            except Exception as exc:
                upload_errors.append(f"{uploaded.name}: {exc}")
        if answer_parts:
            upload_answers[gap_id] = "\n".join(answer_parts)

        st.divider()

    col_submit, col_clear = st.columns([2, 1])
    submit = col_submit.button("📨 Submit All Answers", type="primary", use_container_width=True)
    if col_clear.button("🗑️ Clear All", use_container_width=True):
        for q in questions:
            st.session_state.pop(f"answer_{q['gap_id']}", None)
            st.session_state.pop(f"response_file_{q['gap_id']}", None)
        st.rerun()

    if submit:
        for error in upload_errors:
            st.error(error)
        if upload_errors:
            st.error("Fix the uploaded document errors before submitting.")
            return

        # Build [REF:gap_id] answers from either typed text or uploaded files.
        lines = []
        for q in questions:
            answer = st.session_state.get(f"answer_{q['gap_id']}", "").strip()
            uploaded_answer = upload_answers.get(q["gap_id"], "")
            if answer and uploaded_answer:
                answer = f"{answer}\n{uploaded_answer}"
            else:
                answer = answer or uploaded_answer
            if answer:
                lines.append(f"[REF:{q['gap_id']}]: {answer}")

        if not lines and not upload_artifacts:
            st.error("Please provide at least one answer before submitting.")
            return

        reply_text = "\n".join(lines)
        from src.sme.email_handler import parse_email_responses
        sender = responder_role
        raw = [{"from": sender, "subject": f"[Lineage Agent] Run {run_id} — reply",
                "body": reply_text}]
        parsed = parse_email_responses(raw) if lines else []
        parsed.extend(upload_artifacts)

        for p in parsed:
            p["run_id"] = run_id

        with st.spinner("Processing responses and updating the lineage graph…"):
            result = _api_call(client().submit_responses, run_id, parsed)

        if result:
            st.session_state.last_run_result = result
            # Clear answer inputs and file uploads after successful submission
            for q in questions:
                st.session_state.pop(f"answer_{q['gap_id']}", None)
                st.session_state.pop(f"response_file_{q['gap_id']}", None)
            st.success("✅ Responses submitted! The run is continuing.")
            # Force a rerun to refresh the page and show updated status
            st.session_state.refresh_run = True
            st.rerun()
        else:
            st.error("Failed to submit responses.")

    if st.session_state.last_run_result and st.session_state.run_id and not st.session_state.get("refresh_run"):
        _show_run_result(st.session_state.last_run_result)
    elif st.session_state.get("refresh_run"):
        st.session_state.refresh_run = False


# ---------------------------------------------------------------------------
# Page: Publish
# ---------------------------------------------------------------------------

def page_publish() -> None:
    section_header("📤 Publish to Catalog",
                   "Preview and publish the validated lineage to Alation or Collibra")

    run_id = _require_run()
    if not run_id:
        return

    run = _api_call(client().get_run, run_id)
    if not run:
        return

    status = run.get("status", "")
    PUBLISHABLE = {"finalized", "visuals_ready", "published", "publish_failed"}

    if status not in PUBLISHABLE:
        st.warning(
            f"Run status is **{status}**. "
            "Publishing is available after the run is finalized."
        )
        render_workflow_progress(status)
        return

    lineage = _api_call(client().get_lineage, run_id)
    lineage_edges = (lineage or {}).get("edges", [])
    owner_approved = [
        edge for edge in lineage_edges
        if edge.get("review_status") == "approved"
        and role_can_publish(role_for_user(edge.get("reviewed_by")))
    ]
    lineage_approved = bool(owner_approved) and role_can_publish(
        st.session_state.authenticated_role
    )
    pending_count = len(lineage_edges) - len(owner_approved)
    if not owner_approved:
        st.warning("Publishing is locked until a Data Owner approves at least one lineage edge.")
    elif not role_can_publish(st.session_state.authenticated_role):
        st.warning("Only a Data Owner can publish.")
    elif pending_count:
        st.info(
            f"{len(owner_approved)} Data Owner-approved edge(s) will be published; "
            f"{pending_count} pending or rejected edge(s) will be skipped."
        )

    # Compute catalog_ready BEFORE rendering the columns so the button's
    # disabled state reflects the current selection correctly.
    health = _api_call(client().health)
    catalog_cfg = health.get("catalog_config", {}) if health else {}

    catalog = st.selectbox(
        "Target catalog",
        ["dry_run", "alation", "collibra"],
        index=["dry_run", "alation", "collibra"].index(
            run.get("target_catalog", "dry_run")
        ),
        key="publish_catalog",
    )
    catalog_ready = catalog == "dry_run" or catalog_cfg.get(f"{catalog}_ready", False)

    col_catalog, col_action = st.columns([2, 2])

    if catalog != "dry_run" and not catalog_ready:
        st.warning(
            f"⚠️ **{catalog.capitalize()} is not configured.** "
            f"You can still preview the payload below. "
            f"To publish, set `{catalog.upper()}_BASE_URL` and credentials in `.env`."
        )

    st.divider()

    # Preview
    st.subheader("📋 Payload preview")
    st.caption("See exactly what will be sent to the catalog before committing.")

    if st.button("👁️ Preview payload", use_container_width=False):
        with st.spinner("Generating preview…"):
            preview = _api_call(client().publish_preview, run_id, catalog=catalog)
        if preview:
            _render_publish_result(preview)

    st.divider()

    # Publish
    st.subheader("🚀 Publish")
    if catalog == "dry_run":
        st.info("**dry_run** — the payload will be serialised and returned but NOT sent to any catalog. Safe to use for testing.")

    if st.button(
        f"📤 Publish to {catalog}", type="primary",
        disabled=not catalog_ready or not lineage_approved,
        help=(
            f"Configure {catalog.capitalize()} credentials in .env first"
            if not catalog_ready
            else "Needs a Data Owner login and at least one Data Owner-approved edge"
            if not lineage_approved
            else None
        ),
    ):
        with st.spinner(f"Publishing to {catalog}…"):
            result = _api_call(client().publish, run_id, catalog=catalog)
        if result:
            if result.get("success"):
                st.success(f"✅ Published successfully to {catalog}!")
            else:
                st.error(f"Publish failed: {result.get('errors', [])}")
            _render_publish_result(result)


def _render_publish_result(result: dict) -> None:
    cols = st.columns(4)
    cols[0].metric("Status", result.get("status", "—"))
    cols[1].metric("Nodes", result.get("nodes_published", 0))
    cols[2].metric("Edges", result.get("edges_published", 0))
    cols[3].metric("Errors", len(result.get("errors", [])))

    skipped = result.get("edges_not_published") or []
    if skipped:
        with st.expander(f"⏸️ {len(skipped)} edge(s) not published"):
            st.dataframe(pd.DataFrame(skipped), use_container_width=True, hide_index=True)

    if result.get("errors"):
        with st.expander("❌ Errors"):
            for e in result["errors"]:
                st.error(e)

    if result.get("catalog_urls"):
        with st.expander("🔗 Catalog links"):
            for url in result["catalog_urls"]:
                st.markdown(f"- [{url}]({url})")

    if result.get("payload_summary"):
        payload = result["payload_summary"]
        # Show a human-readable breakdown alongside the raw JSON
        if "lineage" in payload:
            items = payload["lineage"]
            st.subheader(f"📦 Alation payload — {len(items)} lineage item{'s' if len(items) != 1 else ''}")
            for i, item in enumerate(items):
                df_name = item.get("dataflow", {}).get("name", f"item {i+1}")
                with st.expander(f"🔗 {df_name}", expanded=i == 0):
                    st.json(item)
        elif "assets" in payload:
            assets    = payload.get("assets", [])
            relations = payload.get("relations", [])
            st.subheader(f"📦 Collibra payload — {len(assets)} assets, {len(relations)} relations")
            tab_a, tab_r = st.tabs(["Assets", "Relations"])
            with tab_a:
                for asset in assets:
                    with st.expander(
                        f"🔹 {asset.get('name') or asset.get('full_path') or 'Unnamed asset'}",
                        expanded=False,
                    ):
                        st.json(asset)
            with tab_r:
                asset_names = {
                    asset.get("external_id"): (
                        asset.get("name") or asset.get("full_path") or "Unknown node"
                    )
                    for asset in assets
                }
                for relation in relations:
                    source_name = asset_names.get(
                        relation.get("source_external_id"), "Unknown source"
                    )
                    target_name = asset_names.get(
                        relation.get("target_external_id"), "Unknown target"
                    )
                    with st.expander(
                        f"🔗 {source_name} → {target_name}",
                        expanded=False,
                    ):
                        st.json(relation)
                column_rows = []
                for relation in relations:
                    for mapping in relation.get("column_mappings", []):
                        column_rows.append({
                            "Source column": mapping.get("source_column", "—"),
                            "Target column": mapping.get("target_column", "—"),
                            "Transformation": mapping.get("transformation")
                            or "direct mapping",
                            "Confidence": (
                                f'{mapping.get("confidence", 0):.0%}'
                            ),
                            "Level": mapping.get("confidence_level", "low"),
                            "Evidence": mapping.get("evidence") or "—",
                            "SME approved by": (
                                mapping.get("sme_approved_by") or "—"
                            ),
                        })
                if column_rows:
                    st.subheader("🔗 Column lineage")
                    st.dataframe(
                        pd.DataFrame(column_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No column-level mappings are present in the Collibra payload.")
        else:
            with st.expander("📦 Full payload"):
                st.json(payload)


# ---------------------------------------------------------------------------
# Page: Audit Trail
# ---------------------------------------------------------------------------

def _render_governance(run_id: str) -> None:
    """Evidence of the trust controls applied to this run."""
    gov = _api_call(client().get_governance, run_id)
    if not gov:
        return
    llm, ev = gov["llm"], gov["evidence"]
    human, gate = gov["human_oversight"], gov["publish_gate"]

    st.subheader("🛡️ Governance evidence")
    metric_row([
        ("AI-inferred edges", str(ev["ai_inferred"]), None),
        ("Deterministic edges", str(ev["deterministic"]), None),
        ("Human-confirmed edges", str(ev["human_confirmed"]), None),
        ("Open gaps", str(gov["open_gaps"]), None),
    ])
    metric_row([
        ("LLM calls", str(llm["calls"]), None),
        ("Fell back to rules", str(llm["fallbacks_to_deterministic"]), None),
        ("Human decisions", str(human["decisions"]), None),
        ("SME replies", str(human["sme_replies"]), None),
    ])
    metric_row([
        ("Publishable (Data Owner approved)", str(gate["publishable"]), None),
        ("Withheld by gate", str(gate["withheld"]), None),
        ("Stewardship flagged", str(gate["stewardship_flagged"]), None),
        ("Audit entries", str(gov["audit_entries"]), None),
    ])
    details = []
    if llm["models"]:
        details.append(f"Models used: {', '.join(llm['models'])} · {llm['total_tokens']} tokens")
    if human["by_role"]:
        details.append("Decisions by role: " + ", ".join(f"{r} {n}" for r, n in human["by_role"].items()))
    if gate["withheld"]:
        details.append(f"Withheld: {gate['withheld_pending']} pending Data Owner approval, "
                       f"{gate['withheld_rejected']} rejected")
    if details:
        st.caption(" · ".join(details))
    st.divider()


def page_audit_trail() -> None:
    section_header("📜 Audit Trail",
                   "Full history of every action taken during this run")

    run_id = _require_run()
    if not run_id:
        return

    _render_governance(run_id)

    audit = _api_call(client().get_audit, run_id)
    if not audit:
        return

    trail = audit.get("audit_trail", [])
    if not trail:
        empty_state("📜", "Audit trail is empty")
        return

    st.caption(f"{len(trail)} audit entries")

    # Reverse so most recent is first
    for entry in reversed(trail):
        step = entry.get("step", "unknown")
        ts = entry.get("ts", "")
        details = {k: v for k, v in entry.items() if k not in ("step", "ts")}

        with st.expander(f"🔹 **{step}** — {ts[:19]}", expanded=False):
            if details:
                st.json(details)
            else:
                st.caption("No additional details")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_run() -> str | None:
    """Return the active run_id or show a prompt and return None."""
    if not st.session_state.run_id:
        st.info("No active run selected. Choose a run from the **Dashboard** or start a **New Run**.")
        col1, col2, *_ = st.columns([1, 1, 4])
        if col1.button("📊 Go to Dashboard"):
            st.session_state.page = "Dashboard"
            st.rerun()
        if col2.button("➕ New Run"):
            st.session_state.page = "New Run"
            st.rerun()
        return None
    if st.session_state.get("_run_needs_validation"):
        st.session_state["_run_needs_validation"] = False
        if _api_call(client().get_run, st.session_state.run_id) is None:
            st.warning(
                "The run referenced in this URL is no longer available "
                "(the server may have restarted). Select a run from the Dashboard."
            )
            st.session_state.run_id = None
            st.query_params.pop("run", None)
            if st.button("📊 Go to Dashboard"):
                st.session_state.page = "Dashboard"
                st.rerun()
            return None
    return st.session_state.run_id


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

_PAGES = {
    "Dashboard":        page_dashboard,
    "New Run":          page_new_run,
    "Lineage Graph":    page_lineage_graph,
    "Gaps & Questions": page_gaps_and_questions,
    "Submit Responses": page_submit_responses,
    "Publish":          page_publish,
    "Audit Trail":      page_audit_trail,
}


def main() -> None:
    render_sidebar()
    page_fn = _PAGES.get(st.session_state.page, page_dashboard)
    page_fn()


if __name__ == "__main__":
    main()
