"""
Shared UI theme, CSS styling, animations, SVG helpers, sidebar navigation,
and reusable cards for all Streamlit pages.

Everything is 100% local (no external URLs or CDN links).
Does NOT touch the model, prediction logic, OCR logic, or database behavior.
"""

import base64
from html import escape
from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"

# Palette constants (kept in sync with .streamlit/config.toml)
BG_COLOR = "#0B1020"
CARD_COLOR = "#151B30"
TEXT_COLOR = "#F8FAFC"
MUTED_TEXT = "#94A3B8"
PRIMARY_COLOR = "#7C3AED"
ACCENT_CYAN = "#06B6D4"

COLOR_REAL = "#22C55E"
COLOR_FAKE = "#F43F5E"
COLOR_UNCERTAIN = "#F59E0B"

# Clean local SVG icons for the Home feature cards (no emojis, no external links)
ICON_TEXT = """
<svg width="32" height="32" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <rect x="4" y="3" width="16" height="18" rx="3" stroke="#06B6D4" stroke-width="1.8" fill="rgba(6,182,212,0.12)"/>
  <line x1="8" y1="8.5" x2="16" y2="8.5" stroke="#F8FAFC" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="8" y1="12.5" x2="16" y2="12.5" stroke="#94A3B8" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="8" y1="16.5" x2="13" y2="16.5" stroke="#7C3AED" stroke-width="1.8" stroke-linecap="round"/>
</svg>
"""

ICON_OCR = """
<svg width="32" height="32" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M4 16v2a2 2 0 0 0 2 2h2M16 20h2a2 2 0 0 0 2-2v-2"
        stroke="#7C3AED" stroke-width="1.8" stroke-linecap="round"/>
  <rect x="7.5" y="7.5" width="9" height="9" rx="2" fill="rgba(124,58,237,0.16)" stroke="#06B6D4" stroke-width="1.6"/>
  <line x1="5" y1="12" x2="19" y2="12" stroke="#06B6D4" stroke-width="1.8" stroke-linecap="round"/>
</svg>
"""

ICON_DASHBOARD = """
<svg width="32" height="32" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <rect x="3.5" y="13" width="4" height="7" rx="1.2" fill="#7C3AED"/>
  <rect x="10" y="7" width="4" height="13" rx="1.2" fill="#06B6D4"/>
  <rect x="16.5" y="10" width="4" height="10" rx="1.2" fill="#22C55E"/>
  <line x1="2.5" y1="20" x2="21.5" y2="20" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round"/>
</svg>
"""

CUSTOM_CSS = f"""
<style>
/* Keyframe animations */
@keyframes pageFadeIn {{
    from {{
        opacity: 0;
        transform: translateY(8px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}

@keyframes gradientMove {{
    0%   {{ background-position: 0% 50%; }}
    50%  {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}

@keyframes resultReveal {{
    from {{
        opacity: 0;
        transform: translateY(10px) scale(0.985);
    }}
    to {{
        opacity: 1;
        transform: translateY(0) scale(1);
    }}
}}

/* Main app background and smooth readable typography */
.stApp {{
    background-color: {BG_COLOR};
    color: {TEXT_COLOR};
}}

/* Subtle fade-in on page load */
.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1120px;
    animation: pageFadeIn 0.45s ease-out both;
}}

/* Sidebar styling */
section[data-testid="stSidebar"] {{
    background-color: #0F1528;
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}}

.sidebar-brand {{
    font-size: 1.05rem;
    font-weight: 700;
    background: linear-gradient(90deg, {PRIMARY_COLOR}, {ACCENT_CYAN}, {PRIMARY_COLOR});
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
}}

.sidebar-sub {{
    color: {MUTED_TEXT};
    font-size: 0.8rem;
    margin-bottom: 1rem;
}}

/* Slowly moving gradient on main heading */
.grad-heading {{
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.18;
    margin: 0 0 0.35rem 0;
    background: linear-gradient(120deg, {PRIMARY_COLOR}, {ACCENT_CYAN}, #A78BFA, {ACCENT_CYAN}, {PRIMARY_COLOR});
    background-size: 260% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: gradientMove 9s ease infinite;
}}

.page-subtitle {{
    color: {MUTED_TEXT};
    font-size: 1.05rem;
    margin: 0 0 1.25rem 0;
}}

/* Local banner & illustration container */
.svg-banner-wrap {{
    margin: 0.4rem 0 1.35rem 0;
    border-radius: 20px;
    overflow: hidden;
}}

.svg-banner-wrap img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 20px;
}}

.svg-small-wrap {{
    margin: 0.75rem auto 1rem auto;
    max-width: 640px;
}}

.svg-small-wrap img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 16px;
}}

/* Rounded reusable dark cards with gentle hover lift */
.ui-card {{
    background: {CARD_COLOR};
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}}

.ui-card:hover {{
    transform: translateY(-2px);
    border-color: rgba(124, 58, 237, 0.45);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.30);
}}

.feature-card {{
    background: {CARD_COLOR};
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 1.3rem 1.25rem;
    height: 100%;
    margin-bottom: 0.9rem;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}}

.feature-card:hover {{
    transform: translateY(-4px);
    border-color: rgba(6, 182, 212, 0.55);
    box-shadow: 0 14px 30px rgba(124, 58, 237, 0.20);
}}

.feature-icon-wrap {{
    width: 52px;
    height: 52px;
    border-radius: 13px;
    background: rgba(124, 58, 237, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.18);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.8rem;
}}

.feature-title {{
    font-size: 1.12rem;
    font-weight: 700;
    color: {TEXT_COLOR};
    margin-bottom: 0.4rem;
}}

.feature-desc {{
    font-size: 0.94rem;
    color: {MUTED_TEXT};
    line-height: 1.5;
    margin: 0;
}}

/* Disclaimer banner */
.disclaimer-box {{
    background: rgba(124, 58, 237, 0.10);
    border: 1px solid rgba(124, 58, 237, 0.38);
    border-left: 4px solid {ACCENT_CYAN};
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin: 0.75rem 0 1.35rem 0;
    color: {TEXT_COLOR};
    font-size: 0.95rem;
    line-height: 1.5;
}}

/* Result verdict cards with smooth reveal animation */
.result-card {{
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    margin: 0.5rem 0 1.15rem 0;
    display: flex;
    align-items: center;
    gap: 1rem;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
    animation: resultReveal 0.45s ease-out both;
}}

.result-icon {{
    font-size: 2.1rem;
    line-height: 1;
    flex-shrink: 0;
}}

.result-label {{
    font-size: 1.55rem;
    font-weight: 800;
    line-height: 1.2;
    margin: 0;
}}

.result-sub {{
    font-size: 0.94rem;
    color: #CBD5E1;
    margin: 0.25rem 0 0 0;
}}

.result-real {{
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.5);
    border-left: 6px solid {COLOR_REAL};
}}
.result-real .result-label {{ color: {COLOR_REAL}; }}

.result-fake {{
    background: rgba(244, 63, 94, 0.12);
    border: 1px solid rgba(244, 63, 94, 0.5);
    border-left: 6px solid {COLOR_FAKE};
}}
.result-fake .result-label {{ color: {COLOR_FAKE}; }}

.result-uncertain {{
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.5);
    border-left: 6px solid {COLOR_UNCERTAIN};
}}
.result-uncertain .result-label {{ color: {COLOR_UNCERTAIN}; }}

/* Rounded metric cards with gentle lift on hover */
div[data-testid="stMetric"] {{
    background: {CARD_COLOR};
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    transition: transform 0.2s ease, border-color 0.2s ease;
}}

div[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    border-color: rgba(124, 58, 237, 0.45);
}}

div[data-testid="stMetric"] label {{
    color: {MUTED_TEXT} !important;
}}

/* Inputs & expanders */
textarea, input {{
    border-radius: 12px !important;
}}

div[data-testid="stExpander"] {{
    background: {CARD_COLOR};
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    overflow: hidden;
}}

/* Gradient primary buttons with gentle hover lift */
div.stButton > button[kind="primary"],
div.stButton > button {{
    background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {ACCENT_CYAN} 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    padding: 0.6rem 1.25rem;
    font-weight: 600;
    transition: transform 0.18s ease, box-shadow 0.2s ease, filter 0.18s ease;
    box-shadow: 0 6px 18px rgba(124, 58, 237, 0.28);
}}

div.stButton > button[kind="primary"]:hover,
div.stButton > button:hover {{
    transform: translateY(-2px);
    filter: brightness(1.06);
    box-shadow: 0 10px 24px rgba(6, 182, 212, 0.32);
    color: #FFFFFF;
    border: none;
}}

div.stButton > button:active {{
    transform: translateY(0);
}}

/* Smooth progress bars */
div[data-testid="stProgress"] > div > div > div {{
    background: linear-gradient(90deg, {PRIMARY_COLOR}, {ACCENT_CYAN});
    border-radius: 999px;
}}

/* Mobile / small-screen readability */
@media (max-width: 768px) {{
    .block-container {{
        padding-top: 1.15rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }}
    .grad-heading {{
        font-size: 1.7rem;
    }}
    .page-subtitle {{
        font-size: 0.95rem;
    }}
    .result-card {{
        flex-direction: column;
        align-items: flex-start;
        gap: 0.5rem;
        padding: 1rem 1.05rem;
    }}
    .result-label {{
        font-size: 1.3rem;
    }}
    .ui-card, .feature-card {{
        padding: 1rem;
    }}
}}

/* Respect user's reduced-motion accessibility preference */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }}
    .block-container,
    .grad-heading,
    .result-card {{
        animation: none !important;
        opacity: 1 !important;
        transform: none !important;
    }}
    .ui-card:hover,
    .feature-card:hover,
    div[data-testid="stMetric"]:hover,
    div.stButton > button:hover {{
        transform: none !important;
    }}
}}
</style>
"""


def apply_theme() -> None:
    """Inject shared dark theme CSS and render the custom sidebar navigation."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="sidebar-brand">Fake News Detector</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-sub">NLP + Tesseract OCR • English</div>', unsafe_allow_html=True)
        st.page_link("app.py", label="Home", icon="🏠")
        st.page_link("pages/1_Text_Analysis.py", label="Text Analysis", icon="📝")
        st.page_link("pages/2_Image_Analysis.py", label="Image Analysis", icon="🖼️")
        st.page_link("pages/3_Dashboard.py", label="Dashboard", icon="📊")
        st.page_link("pages/4_History.py", label="History", icon="🕒")
        st.page_link("pages/5_About.py", label="About", icon="ℹ️")
        st.divider()
        st.caption("Estimates writing style only — not fact verification.")


def render_hero(title: str, subtitle: str = "") -> None:
    """Render a slowly animated gradient heading with an optional subtitle."""
    st.markdown(f'<h1 class="grad-heading">{escape(title)}</h1>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="page-subtitle">{escape(subtitle)}</p>', unsafe_allow_html=True)


def render_disclaimer(text: str) -> None:
    """Render a consistent rounded disclaimer banner."""
    st.markdown(f'<div class="disclaimer-box">{text}</div>', unsafe_allow_html=True)


def render_local_svg(filename: str, alt: str, css_class: str = "svg-banner-wrap") -> None:
    """Embed a local SVG illustration from assets/ as a base64 data URI (zero internet links)."""
    svg_path = ASSETS_DIR / filename
    if not svg_path.exists():
        return
    encoded = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    st.markdown(
        f'<div class="{css_class}"><img src="data:image/svg+xml;base64,{encoded}" alt="{escape(alt)}" /></div>',
        unsafe_allow_html=True,
    )


def render_feature_card(svg_icon: str, title: str, description: str) -> None:
    """Render one rounded dark feature card with a clean inline SVG icon."""
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-icon-wrap">{svg_icon}</div>
            <div class="feature-title">{escape(title)}</div>
            <p class="feature-desc">{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(label: str, subtitle: str = "") -> None:
    """Render a color-coded verdict card with icon, label, and smooth reveal animation."""
    if label == "Likely Real":
        css_class = "result-real"
        icon = "✅"
    elif label == "Likely Fake":
        css_class = "result-fake"
        icon = "⚠️"
    else:
        css_class = "result-uncertain"
        icon = "❓"

    sub_html = f'<p class="result-sub">{escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="result-card {css_class}">
            <div class="result-icon">{icon}</div>
            <div>
                <p class="result-label">{escape(label)}</p>
                {sub_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
