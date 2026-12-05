"""
ui/theme.py
-----------
MediScript design system (one place for every colour, size and component).

Why this file exists
    A professional product feels consistent: the same spacing, the same
    colours, the same wording for the same action on every page. Pages must
    not hard-code colours or CSS - they call the helpers below.

Standards followed (public, verifiable ones)
    - WCAG 2.1 level AA: text contrast >= 4.5:1, visible keyboard focus,
      44px minimum touch targets, meaning never carried by colour alone,
      reduced-motion respected, semantic headings and landmarks.
    - 8px spacing grid, one type family, a fixed type scale.
    - Nielsen's usability heuristics: system status is always visible,
      errors say what went wrong and how to fix it, destructive actions
      are confirmed.

Colour tokens (contrast measured with the WCAG formula, text on its surface)
    ink     #17211D on #FFFFFF 16.5:1     muted   #54625B on #FFFFFF  6.4:1
    forest  #174B35 on #FFFFFF 10.0:1     crimson #B21F3A on #FFFFFF  6.7:1
    amber   #7A4B00 on #FFF3D6  6.7:1     focus   #0B5FFF on #FFFFFF  5.1:1
    form-field borders #8A9791 on #FFFFFF 3.0:1 (WCAG 1.4.11 needs 3:1)
"""

from __future__ import annotations

import html
from typing import Iterable, Optional, Sequence

import streamlit as st

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');"
)

TOKENS = {
    "ink": "#17211D",
    "ink_2": "#35433C",
    "muted": "#54625B",
    "paper": "#F5F7F6",
    "surface": "#FFFFFF",
    "line": "#D3DBD7",
    "forest": "#174B35",
    "forest_700": "#103628",
    "forest_50": "#E7F0EB",
    "forest_100": "#CFE2D8",
    "crimson": "#B21F3A",
    "crimson_50": "#FBEAED",
    "amber": "#7A4B00",
    "amber_50": "#FFF3D6",
    "focus": "#0B5FFF",
}


def esc(value) -> str:
    """HTML-escape anything that came from a user, a file or an LLM."""
    return html.escape("" if value is None else str(value), quote=True)


_CSS = """
<style>
__FONT_IMPORT__
:root {
  --ink: __ink__; --ink-2: __ink_2__; --muted: __muted__;
  --paper: __paper__; --surface: __surface__; --line: __line__;
  --forest: __forest__; --forest-700: __forest_700__;
  --forest-50: __forest_50__; --forest-100: __forest_100__;
  --crimson: __crimson__; --crimson-50: __crimson_50__;
  --amber: __amber__; --amber-50: __amber_50__;
  --focus: __focus__;
  --r-sm: 6px; --r-md: 8px;
  --s1: 8px; --s2: 16px; --s3: 24px; --s4: 32px; --s5: 48px;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: 'IBM Plex Sans', 'Segoe UI', Roboto, Arial, sans-serif;
  color: var(--ink);
  background: var(--paper);
}
.stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp input,
.stApp textarea { font-family: inherit; }

/* Layout: reading width, generous page padding */
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1180px;
  padding-top: var(--s3);
  padding-bottom: var(--s5);
}
[data-testid="stHeader"] { background: transparent; }

/* Type scale: 14 / 16 / 20 / 28 / 36 - headings are real <h1>-<h3> */
.stApp h1 { font-size: 2.25rem; line-height: 1.2; font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
.stApp h2 { font-size: 1.75rem; line-height: 1.25; font-weight: 600; color: var(--ink); }
.stApp h3 { font-size: 1.25rem; line-height: 1.3; font-weight: 600; color: var(--ink); }
.stApp p, .stApp li { font-size: 1rem; line-height: 1.6; color: var(--ink-2); max-width: 75ch; }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--muted) !important; font-size: .875rem; }
a { color: var(--forest); text-underline-offset: 2px; }
a:hover { color: var(--forest-700); }

/* Keyboard focus is always visible */
.stApp *:focus-visible, .stApp button:focus-visible, .stApp a:focus-visible,
.stApp input:focus-visible, .stApp textarea:focus-visible,
[data-baseweb="select"] *:focus-visible {
  outline: 3px solid var(--focus) !important;
  outline-offset: 2px !important;
  box-shadow: none !important;
}

/* Sidebar: white rail with grouped navigation */
section[data-testid="stSidebar"] {
  background: var(--surface);
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .block-container,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: var(--s2); }
.brand { display:flex; align-items:center; gap:12px; padding: 4px 4px 12px 4px; }
.brand-mark {
  width: 40px; height: 40px; border-radius: var(--r-md); background: var(--forest);
  color: #fff; display:flex; align-items:center; justify-content:center;
  font-weight: 700; font-size: 1.1rem; letter-spacing: .02em;
}
.brand-name { font-weight: 600; font-size: 1.05rem; color: var(--ink); line-height: 1.15; }
.brand-sub { font-size: .8125rem; color: var(--muted); line-height: 1.2; }
.nav-section {
  margin: var(--s2) 0 4px 4px; font-size: .8125rem; font-weight: 600;
  color: var(--muted); letter-spacing: .02em;
}
section[data-testid="stSidebar"] .stButton > button {
  width: 100%; justify-content: flex-start; text-align: left;
  background: transparent; color: var(--ink-2); border: 1px solid transparent;
  border-radius: var(--r-md); min-height: 40px; padding: 6px 12px;
  font-weight: 500; box-shadow: none;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: var(--forest-50); color: var(--forest-700); border-color: var(--forest-100);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: var(--forest-50); color: var(--forest-700); border: 1px solid var(--forest-100);
  font-weight: 600; box-shadow: inset 3px 0 0 var(--forest);
}
section[data-testid="stSidebar"] .stButton { margin-bottom: 2px; }

/* Buttons (main area): one primary style, one secondary style */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  min-height: 44px; border-radius: var(--r-md); font-weight: 600; padding: 8px 18px;
  transition: background-color 120ms ease, border-color 120ms ease;
}
.stApp [data-testid="stBaseButton-primary"], .stApp [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--forest); color: #fff; border: 1px solid var(--forest);
}
.stApp [data-testid="stBaseButton-primary"]:hover, .stApp [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: var(--forest-700); border-color: var(--forest-700); color: #fff;
}
.stApp [data-testid="stBaseButton-secondary"], .stApp [data-testid="stBaseButton-secondaryFormSubmit"] {
  background: var(--surface); color: var(--forest-700); border: 1px solid var(--forest);
}
.stApp [data-testid="stBaseButton-secondary"]:hover, .stApp [data-testid="stBaseButton-secondaryFormSubmit"]:hover {
  background: var(--forest-50);
}
.stApp button:disabled { opacity: .55; cursor: not-allowed; }

/* Form controls */
.stTextInput input, .stTextArea textarea, .stNumberInput input, .stDateInput input,
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] {
  background: var(--surface) !important; color: var(--ink) !important;
  border-color: #8A9791 !important; border-radius: var(--r-md) !important;
}
.stTextInput label, .stTextArea label, .stSelectbox label, .stMultiSelect label,
.stRadio > label, .stCheckbox label, .stNumberInput label, .stDateInput label,
.stFileUploader label { font-weight: 500; color: var(--ink); }
[data-testid="stFileUploader"] section {
  background: var(--surface); border: 1px dashed #8A9791; border-radius: var(--r-md);
}

/* Containers */
[data-testid="stExpander"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md);
}
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); padding: 12px 16px;
}
[data-testid="stMetricValue"] { color: var(--forest) !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--r-md); }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--line); border-radius: var(--r-md); }
[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
[data-baseweb="tab"] { color: var(--ink-2) !important; min-height: 44px; }
[aria-selected="true"][data-baseweb="tab"] { color: var(--forest-700) !important; font-weight: 600; }
hr { border-color: var(--line) !important; }

/* Chat */
[data-testid="stChatMessage"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md);
}

/* ---- Page header ---- */
.pagehead { margin: 0 0 var(--s3) 0; padding-bottom: var(--s2); border-bottom: 1px solid var(--line); }
.crumbs { font-size: .875rem; color: var(--muted); margin-bottom: 4px; }
.crumbs span + span::before { content: "/"; margin: 0 8px; color: #8A9791; }
.pagehead h1 { margin: 0 0 4px 0; padding: 0; }
.pagehead p { margin: 0; color: var(--ink-2); font-size: 1.0625rem; }

/* ---- Cards ---- */
.card, .stat-card {
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md);
  padding: var(--s3); margin-bottom: var(--s2); color: var(--ink-2);
}
.card h3 { margin: 0 0 8px 0; font-size: 1.125rem; }
.card p { margin: 0 0 8px 0; }
.card p:last-child { margin-bottom: 0; }
.card.is-accent { border-left: 4px solid var(--forest); }
.card-row { display:flex; justify-content:space-between; align-items:flex-start; gap: var(--s2); flex-wrap: wrap; }
.stat-card { text-align: left; padding: var(--s2) var(--s3); }
.stat-number { font-size: 1.75rem; font-weight: 600; color: var(--forest); line-height: 1.2; }
.stat-label { color: var(--muted); font-size: .875rem; }

/* ---- Hero (home): plain, text-led ---- */
.hero {
  background: var(--surface); border: 1px solid var(--line); border-left: 6px solid var(--forest);
  border-radius: var(--r-md); padding: var(--s4); margin-bottom: var(--s3);
}
.hero h1 { font-size: 2.25rem; margin: 0 0 8px 0; }
.hero p { font-size: 1.125rem; color: var(--ink-2); margin: 0 0 8px 0; max-width: 68ch; }

/* ---- Result and notice blocks (status always has a text label, not just colour) ---- */
.notice {
  border-radius: var(--r-md); padding: 14px 16px; margin: 12px 0;
  border: 1px solid var(--line); border-left-width: 5px; background: var(--surface); color: var(--ink);
}
.notice b.ttl { display:block; margin-bottom: 2px; }
.notice p { margin: 0; color: inherit; max-width: none; }
.notice.info    { background:#EEF3FB; border-color:#B7C8E8; border-left-color:#1F4E9E; color:#14305F; }
.notice.success, .medicine-result { background: var(--forest-50); border-color: var(--forest-100); border-left-color: var(--forest); color: var(--forest-700); }
.notice.warning, .warning-result { background: var(--amber-50); border-color:#E9CD86; border-left-color:#B07400; color: var(--amber); }
.notice.danger, .danger-result  { background: var(--crimson-50); border-color:#EDB8C1; border-left-color: var(--crimson); color:#7C1427; }
.medicine-result, .warning-result, .danger-result {
  border-radius: var(--r-md); padding: 16px 20px; margin: 12px 0; border: 1px solid; border-left-width: 5px;
}
.medicine-result { border-left-color: var(--forest); }
.warning-result { border-left-color: #B07400; }
.danger-result { border-left-color: var(--crimson); }
.safe-note {
  background: var(--forest-50); color: var(--forest-700); border: 1px solid var(--forest-100);
  border-radius: var(--r-md); padding: 12px 16px;
}

/* ---- Badges ---- */
.badge {
  display:inline-flex; align-items:center; gap:6px; font-size: .8125rem; font-weight: 600;
  padding: 2px 10px; border-radius: 999px; border: 1px solid var(--line);
  background: #EEF1EF; color: var(--ink-2); line-height: 1.6; white-space: nowrap;
}
.badge::before { content:""; width:8px; height:8px; border-radius:50%; background: currentColor; }
.badge.ok     { background: var(--forest-50); border-color: var(--forest-100); color: var(--forest-700); }
.badge.warn   { background: var(--amber-50);  border-color:#E9CD86; color: var(--amber); }
.badge.bad    { background: var(--crimson-50); border-color:#EDB8C1; color:#7C1427; }
.badge.info   { background:#EEF3FB; border-color:#B7C8E8; color:#14305F; }
.badge.plain::before { display:none; }

/* ---- Stepper (a real sequence, so numbers are appropriate) ---- */
ol.stepper { list-style:none; display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: var(--s2); padding:0; margin: 0 0 var(--s3) 0; counter-reset: step; }
ol.stepper li {
  counter-increment: step; background: var(--surface); border:1px solid var(--line); border-radius: var(--r-md);
  padding: 14px 16px 14px 56px; position: relative; font-size: .9375rem; max-width:none; min-height: 64px;
}
ol.stepper li::before {
  content: counter(step); position:absolute; left:14px; top:14px; width:28px; height:28px; border-radius:50%;
  background: var(--forest-50); color: var(--forest-700); font-weight:700; display:flex; align-items:center; justify-content:center;
  border:1px solid var(--forest-100);
}
ol.stepper li.done::before { background: var(--forest); color:#fff; content: "\\2713"; }
ol.stepper li.current { border-color: var(--forest); box-shadow: inset 0 0 0 1px var(--forest); }
ol.stepper li b { display:block; color: var(--ink); }
ol.stepper li span { color: var(--muted); font-size: .875rem; }

/* ---- Professional cards ---- */
.pro { display:flex; flex-direction:column; gap: 6px; }
.pro .name { font-size: 1.125rem; font-weight: 600; color: var(--ink); }
.pro .meta { color: var(--muted); font-size: .9375rem; }
.pro ul { margin: 4px 0 0 18px; padding:0; }
.pro li { font-size: .9375rem; }


/* ---- Form feedback ---- */
.field-error { color: var(--crimson); font-size: .875rem; font-weight: 500; margin: -6px 0 10px 0; }
.field-error::before { content: "Error: "; font-weight: 700; }
.form-hint { color: var(--muted); font-size: .875rem; margin: -4px 0 8px 0; }

/* ---- Footer ---- */
.site-footer {
  margin-top: var(--s5); padding: var(--s3) 0 var(--s2) 0; border-top: 1px solid var(--line);
  color: var(--muted); font-size: .875rem; display:grid; gap: 8px;
}
.site-footer b { color: var(--ink); }

@media (max-width: 720px) {
  .stApp h1, .hero h1 { font-size: 1.75rem; }
  .hero { padding: var(--s3); }
  [data-testid="stMainBlockContainer"], .block-container { padding-left: 16px; padding-right: 16px; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
</style>
"""

_LARGE_TEXT = """
<style>
html { font-size: 20px; }
.stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp input, .stApp textarea { font-size: 1.1rem !important; }
</style>
"""


def inject_theme(large_text: bool = False) -> None:
    css = _CSS.replace("__FONT_IMPORT__", FONT_IMPORT)
    for key, value in TOKENS.items():
        css = css.replace(f"__{key}__", value)
    st.markdown(css, unsafe_allow_html=True)
    if large_text:
        st.markdown(_LARGE_TEXT, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Components. Every function escapes its inputs; pass trusted HTML only
# through the `*_html` parameters.
# ------------------------------------------------------------------

def page_header(title: str, subtitle: str = "", crumbs: Optional[Sequence[str]] = None) -> None:
    trail = ""
    if crumbs:
        trail = (
            '<nav class="crumbs" aria-label="Breadcrumb">'
            + "".join(f"<span>{esc(c)}</span>" for c in crumbs)
            + "</nav>"
        )
    sub = f"<p>{esc(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<header class="pagehead">{trail}<h1>{esc(title)}</h1>{sub}</header>',
        unsafe_allow_html=True,
    )


def badge(text: str, tone: str = "plain") -> str:
    """Return badge HTML. tone: ok | warn | bad | info | plain."""
    tone = tone if tone in {"ok", "warn", "bad", "info", "plain"} else "plain"
    return f'<span class="badge {tone}">{esc(text)}</span>'


def notice(tone: str, title: str, body: str = "") -> None:
    """Status message. tone: info | success | warning | danger. The title carries
    the meaning in words so it never depends on colour alone."""
    tone = tone if tone in {"info", "success", "warning", "danger"} else "info"
    role = "alert" if tone in {"warning", "danger"} else "status"
    body_html = f"<p>{esc(body)}</p>" if body else ""
    st.markdown(
        f'<div class="notice {tone}" role="{role}"><b class="ttl">{esc(title)}</b>{body_html}</div>',
        unsafe_allow_html=True,
    )


def card(title: str, body: str, accent: bool = False, badges_html: str = "") -> None:
    cls = "card is-accent" if accent else "card"
    st.markdown(
        f'<section class="{cls}"><div class="card-row"><h3>{esc(title)}</h3>{badges_html}</div>'
        f"<p>{esc(body)}</p></section>",
        unsafe_allow_html=True,
    )


def stepper(steps: Iterable[tuple], current: int = -1) -> None:
    """steps: iterable of (title, hint). current: zero-based active step (-1 = none)."""
    items = []
    for i, (title, hint) in enumerate(steps):
        state = "done" if 0 <= current and i < current else ("current" if i == current else "")
        aria = ' aria-current="step"' if i == current else ""
        items.append(f'<li class="{state}"{aria}><b>{esc(title)}</b><span>{esc(hint)}</span></li>')
    st.markdown(f'<ol class="stepper">{"".join(items)}</ol>', unsafe_allow_html=True)


def metric_tile(value: str, label: str) -> None:
    st.markdown(
        f'<div class="stat-card"><div class="stat-number">{esc(value)}</div>'
        f'<div class="stat-label">{esc(label)}</div></div>',
        unsafe_allow_html=True,
    )


def nav_section(label: str) -> None:
    st.markdown(f'<div class="nav-section">{esc(label)}</div>', unsafe_allow_html=True)


def field_error(errors: dict, key: str) -> None:
    """Inline error under a field, in words ("Error: ...") so colour is not the only cue."""
    if key in errors:
        st.markdown(f'<div class="field-error" role="alert">{esc(errors[key])}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        """
        <footer class="site-footer" role="contentinfo">
          <div><b>MediScript AI</b> - academic major project. Decision support only:
          not a doctor, not a diagnostic system, not a prescribing system.</div>
          <div>Always confirm medicine names, doses and timings with the original prescription and a
          qualified doctor or pharmacist. In an emergency call <b>112</b> or go to the nearest hospital.</div>
        </footer>
        """,
        unsafe_allow_html=True,
    )
