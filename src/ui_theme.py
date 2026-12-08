"""Clean academic UI theme helpers (white background with restrained blue and grey accents)."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.errors import StreamlitAPIException

from src.config import COLLEGE_LOGO_PATH, PROJECT_LOGO_PATH

PROJECT_META: dict[str, Any] = {
    "college": "Uttaranchal University, Dehradun",
    "college_affiliation": "Faculty of Uttaranchal Institute of Technology (UIT)",
    "program": "B.Tech",
    "branch": "Computer Science and Engineering (CSE)",
    "department": "Department of Computer Science and Engineering",
    "subject": "Minor Project",
    "subject_code": "CSP-401",
    "project_title": "Credit Card Fraud Detection Using Multiple Machine Learning Models",
    "project_type": "B.Tech Minor Project",
    "subject_type": "B.Tech Minor Project",
    "team": [
        {"S.No.": 1, "Name": "Aung Ko Myo", "Role / Details": "Researcher Team Leader"},
        {"S.No.": 2, "Name": "Aniket Sundriyal", "Role / Details": "Lead Developer / System Architect"},
        {"S.No.": 3, "Name": "Shaksham Aswal", "Role / Details": "Technical Writer"},
        {"S.No.": 4, "Name": "Ayush Pratap Singh", "Role / Details": "Researcher Analyst"},
    ],
}


def configure_page(page_title: str, page_icon: str | None = None) -> None:
    """Set Streamlit page config safely whether launched via st.navigation or standalone."""
    try:
        st.set_page_config(
            page_title=page_title,
            page_icon=page_icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except StreamlitAPIException:
        pass


def apply_custom_theme() -> None:
    """Apply clean, responsive academic styling with white background and subtle borders."""
    css = """
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"] {
    background-color: #FFFFFF;
    color: #1F2937;
}
.block-container {
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 1400px;
}
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .college-info-card { flex-wrap: wrap; }
    .college-info-logo { flex-basis: 100%; min-width: 0; min-height: 110px; }
    .college-info-text { flex-basis: 100%; border-left: 0; border-top: 1px solid #E2E8F0; padding: 1rem 0 0; }
}
[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E5E7EB;
    width: 17rem !important;
    min-width: 17rem !important;
    transform: translateX(0) !important;
}
#stSidebar, [data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    width: 17rem !important;
    min-width: 17rem !important;
    margin-left: 0 !important;
    transform: translateX(0) !important;
}
button[aria-label="Close sidebar"],
button[aria-label="Expand sidebar"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
[data-testid="stAppViewContainer"] {
    grid-template-columns: 17rem minmax(0, 1fr) !important;
}
[data-testid="stSidebarNav"] {
    padding: 0.75rem 0.65rem 1rem;
}
[data-testid="stSidebarNav"] ul {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    padding: 0;
}
[data-testid="stSidebarNav"] li {
    margin: 0;
    padding: 0;
}
[data-testid="stSidebarNavLink"] {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    min-height: 2.55rem;
    margin: 0;
    padding: 0.55rem 0.7rem;
    border-radius: 0.55rem;
    box-sizing: border-box;
    color: #334155;
    font-size: 0.94rem;
    font-weight: 500;
    line-height: 1.25;
    transition: background-color 140ms ease, color 140ms ease;
}
[data-testid="stSidebarNavLink"] > span:first-child {
    display: flex;
    flex: 0 0 1.25rem;
    align-items: center;
    justify-content: center;
    width: 1.25rem;
    height: 1.25rem;
}
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {
    font-size: 1.1rem;
}
[data-testid="stSidebarNavLink"]:hover {
    background-color: #EDF2F8;
    color: #0F3D75;
}
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background-color: #E7EEF8;
    box-shadow: inset 3px 0 0 #1E40AF;
    color: #0F3D75;
    font-weight: 650;
}
.academic-header {
    width: 100%;
    box-sizing: border-box;
    border-bottom: 2px solid #1E40AF;
    padding-bottom: 0.65rem;
    margin-bottom: 1.1rem;
}
.academic-header-centered {
    width: 100%;
    box-sizing: border-box;
    text-align: center;
    border-bottom: 1px solid #E5E7EB;
    padding-bottom: 0.75rem;
    margin-bottom: 1.15rem;
}
.academic-kicker {
    font-size: 0.78rem;
    font-weight: 600;
    color: #1E40AF;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    margin-bottom: 0.2rem;
}
.academic-title {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.25;
    overflow-wrap: anywhere;
}
.academic-subtitle {
    margin: 0.35rem auto 0 auto;
    font-size: 0.96rem;
    color: #4B5563;
    line-height: 1.45;
    max-width: 820px;
}
.academic-header:not(.academic-header-centered) .academic-subtitle {
    margin-left: 0;
    margin-right: 0;
}
.academic-note {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #1E40AF;
    border-radius: 6px;
    padding: 0.8rem 1.05rem;
    margin: 0.6rem 0 0.95rem 0;
    color: #1F2937;
    line-height: 1.55;
    font-size: 0.95rem;
}
.section-heading {
    color: #1E3A8A;
    font-size: 1.12rem;
    font-weight: 700;
    margin-top: 1.1rem;
    margin-bottom: 0.55rem;
    padding-bottom: 0.25rem;
    border-bottom: 1px solid #E5E7EB;
}
.home-hero-title {
    display: block;
    width: 100%;
    box-sizing: border-box;
    text-align: center;
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.3;
    margin: 0.35rem auto 1rem auto;
    max-width: none;
    overflow-wrap: anywhere;
}
.project-logo-container {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    box-sizing: border-box;
    line-height: 0;
    background-color: #FFFFFF;
    overflow: visible;
}
.college-info-card {
    display: flex;
    align-items: center;
    gap: 1.25rem;
    flex-wrap: nowrap;
    width: 100%;
    box-sizing: border-box;
}
.college-info-logo {
    flex: 0 0 28%;
    min-width: 150px;
    min-height: 130px;
    display: flex;
    align-items: center;
    justify-content: center;
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.65rem;
    box-sizing: border-box;
    overflow: hidden;
}
.college-info-text {
    flex: 1 1 0;
    min-width: 0;
    border-left: 1px solid #E2E8F0;
    padding-left: 1.25rem;
    box-sizing: border-box;
}
.college-info-text p {
    margin: 0.18rem 0;
    font-size: 0.94rem;
    color: #1F2937;
    line-height: 1.45;
}
</style>
""".strip()
    st.markdown(css, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _read_logo_b64(path_str: str, mtime: float) -> str:
    """Read and base64-encode a local PNG logo file safely."""
    del mtime
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def render_logo(
    logo_path: Path,
    width_px: int = 280,
    align: str = "center",
    alt_text: str = "Logo",
    margin_bottom: str = "0.4rem",
) -> None:
    """Render an existing project or college logo PNG cleanly on a white background."""
    if not logo_path.exists():
        st.warning(f"Logo file not found: `{logo_path}`")
        return

    b64 = _read_logo_b64(str(logo_path), logo_path.stat().st_mtime)
    safe_alt = html.escape(alt_text)
    markup = (
        f'<div class="project-logo-container" style="text-align:{align};margin-bottom:{margin_bottom};">'
        f'<img src="data:image/png;base64,{b64}" alt="{safe_alt}" '
        f'style="width:min({int(width_px)}px,100%);max-width:100%;max-height:220px;height:auto;object-fit:contain;display:block;margin:0 auto;" />'
        f"</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_college_info_section(
    show_border: bool = True,
    logo_width: int = 145,
) -> None:
    """Display Uttaranchal University details with the small college logo on the left."""
    with st.container(border=show_border):
        if COLLEGE_LOGO_PATH.exists():
            b64 = _read_logo_b64(str(COLLEGE_LOGO_PATH), COLLEGE_LOGO_PATH.stat().st_mtime)
            logo_markup = (
                f'<div class="college-info-logo">'
                f'<img src="data:image/png;base64,{b64}" alt="Uttaranchal University Logo" '
                f'style="width:min({int(logo_width)}px,100%);max-width:100%;max-height:110px;height:auto;object-fit:contain;display:block;margin:0 auto;" />'
                f"</div>"
            )
        else:
            logo_markup = ""
            st.warning(f"College logo file not found: `{COLLEGE_LOGO_PATH}`")

        text_markup = (
            f'<div class="college-info-text">'
            f"<p><strong>Program:</strong> {html.escape(PROJECT_META['program'])}</p>"
            f"<p><strong>Branch:</strong> {html.escape(PROJECT_META['branch'])}</p>"
            f"<p><strong>Department:</strong> {html.escape(PROJECT_META['department'])}</p>"
            f"<p><strong>Subject:</strong> {html.escape(PROJECT_META['subject'])}</p>"
            f"<p><strong>Subject Code:</strong> {html.escape(PROJECT_META['subject_code'])}</p>"
            f"<p><strong>Project Title:</strong> {html.escape(PROJECT_META['project_title'])}</p>"
            f"</div>"
        )
        st.markdown(f'<div class="college-info-card">{logo_markup}{text_markup}</div>', unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str = "",
    kicker: str | None = "Uttaranchal University, Dehradun • Dept. of CSE",
    centered: bool = False,
) -> None:
    """Render a clean academic header safely without Markdown indented-code pitfalls."""
    header_cls = "academic-header-centered" if centered else "academic-header"
    parts = [f'<div class="{header_cls}">']
    if kicker:
        parts.append(f'<div class="academic-kicker">{html.escape(kicker)}</div>')
    parts.append(f'<h1 class="academic-title">{html.escape(title)}</h1>')
    if subtitle:
        parts.append(f'<p class="academic-subtitle">{html.escape(subtitle)}</p>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_section_heading(title: str) -> None:
    """Render a clean underlined subsection heading."""
    st.markdown(f'<div class="section-heading">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_callout_note(html_content: str) -> None:
    """Render a subtle bordered callout note without Markdown indentation issues."""
    compact = " ".join(line.strip() for line in html_content.splitlines() if line.strip())
    st.markdown(f'<div class="academic-note">{compact}</div>', unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent_color: str = "#1E40AF",
) -> None:
    """Render a clean, standard bordered Streamlit metric container."""
    del accent_color
    with st.container(border=True):
        st.metric(label=label, value=value, help=subtext if subtext else None)
        if subtext:
            st.caption(subtext)


