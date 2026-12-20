"""JARVIS design system + reusable UI pieces (Streamlit).

Design: dark by default (light available), racing red #E10600 as the only accent, subtle
glow on interactive elements, rounded panels, a thin racing line and a small checkered mark
as the F1 identity. Everything visual lives here; ui/app.py only wires behaviour.
"""
from __future__ import annotations

import html
import json

import streamlit as st

from src.citations import cite_label, split_sources

# ---------------------------------------------------------------- design tokens
THEMES = {
    "dark": {
        "bg": "#0B0B0F", "panel": "#131319", "panel2": "#1B1B23", "border": "#2A2A35",
        "text": "#F2F2F5", "muted": "#9A9AAA", "user": "#1E1E27", "code": "#16161D",
    },
    "light": {
        "bg": "#F6F6F8", "panel": "#FFFFFF", "panel2": "#EFEFF3", "border": "#DEDEE6",
        "text": "#15151A", "muted": "#5F5F6E", "user": "#EDEDF2", "code": "#F1F1F5",
    },
}
RED = "#E10600"

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700;900&display=swap');
:root {
  --bg:%(bg)s; --panel:%(panel)s; --panel2:%(panel2)s; --border:%(border)s; --text:%(text)s;
  --muted:%(muted)s; --user:%(user)s; --code:%(code)s; --red:#E10600; --glow:rgba(225,6,0,.28);
  --radius:14px;
}
html, body, .stApp, .stMarkdown, button, input, textarea, [data-testid="stChatInput"] textarea {
  font-family: 'Titillium Web', 'Segoe UI', system-ui, sans-serif !important; }

/* ---------- surfaces & text ---------- */
.stApp { background: var(--bg) !important; color: var(--text); }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: var(--panel) !important; border-right: 1px solid var(--border); }
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp td, .stApp th,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] { color: var(--text); }
[data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
.stApp a { color: var(--text); }
.block-container { padding-top: 2.2rem; padding-bottom: 7rem; max-width: %(maxw)s; }
hr { border-color: var(--border) !important; }

/* ---------- buttons ---------- */
.stButton button, [data-testid="stPopover"] > div > button, .stFormSubmitButton button {
  background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 10px;
  transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease, background .15s ease; }
.stButton button:hover, [data-testid="stPopover"] > div > button:hover, .stFormSubmitButton button:hover {
  border-color: var(--red); color: var(--text); box-shadow: 0 0 0 3px var(--glow); }
.stButton button:focus-visible, [data-testid="stPopover"] > div > button:focus-visible { outline: 2px solid var(--red); outline-offset: 2px; }
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {
  background: var(--red); color: #fff !important; border-color: var(--red); }
.stButton button[kind="primary"] p, .stButton button[kind="primary"] span,
.stFormSubmitButton button[kind="primary"] p, .stFormSubmitButton button[kind="primary"] span { color: #fff !important; }
.stButton button[kind="primary"]:hover { box-shadow: 0 0 18px var(--glow); filter: brightness(1.05); }
.stButton button[kind="tertiary"] { background: transparent; border-color: transparent; color: var(--muted); }
[data-testid="stSidebar"] .stButton button[kind="tertiary"] { justify-content: flex-start; padding-left: .7rem; }
[data-testid="stSidebar"] .stButton button[kind="tertiary"] > div { justify-content: flex-start; }
.stButton button[kind="tertiary"]:hover { color: var(--text); background: var(--panel2); box-shadow: none; }

/* ---------- chat input ---------- */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--bg) !important; }
[data-testid="stChatInput"] { border-radius: 18px !important; border: 1px solid var(--border) !important;
  background: var(--panel) !important; transition: box-shadow .2s ease, border-color .2s ease; }
[data-testid="stChatInput"]:focus-within { border-color: var(--red) !important; box-shadow: 0 0 0 3px var(--glow); }
[data-testid="stChatInput"] textarea { color: var(--text) !important; background: transparent !important; font-size: 1rem; }
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; }
[data-testid="stChatInputSubmitButton"] { background: var(--red) !important; border-radius: 10px !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: #fff !important; color: #fff !important; }

/* ---------- messages (ChatGPT-like) ---------- */
[data-testid="stChatMessage"] { background: transparent !important; padding: .35rem 0; animation: fadein .3s ease-out; }
@keyframes fadein { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
[data-testid="stChatMessage"]:has(.msg-user) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stChatMessageContent"] {
  background: var(--user); border-radius: 18px; padding: .55rem 1rem; max-width: 80%%; margin-left: auto; flex: 0 1 auto; }
[data-testid="stChatMessage"]:has(.msg-user) [data-testid*="stChatMessageAvatar"] { display: none; }
[data-testid="stChatMessageContent"] p { line-height: 1.6; }
[data-testid="stChatMessage"] pre, [data-testid="stChatMessage"] code { background: var(--code) !important; }
.msg-user, .msg-bot { display: none; }
[data-testid="stElementContainer"]:has(.msg-user), [data-testid="stElementContainer"]:has(.msg-bot),
[data-testid="stElementContainer"]:has(.jv-hidden) { display: none; }

.sources { margin-top: .5rem; display: flex; flex-wrap: wrap; gap: .35rem; }
.sources a, .sources span.src { font-size: .8rem; color: var(--muted); text-decoration: none; border: 1px solid var(--border);
  background: var(--panel); border-radius: 999px; padding: .1rem .6rem; max-width: 100%%; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; transition: border-color .15s ease, color .15s ease; }
.sources a:hover { border-color: var(--red); color: var(--text); }
.sources .n { color: var(--red); font-weight: 700; margin-right: .25rem; }

/* action row under an answer: copy · regenerate · 👍 👎 */
.jv-copy { display: inline-flex; align-items: center; gap: .35rem; white-space: nowrap; font: inherit; font-size: .82rem; padding: .3rem .5rem; line-height: 1; background: transparent; border: 1px solid transparent; color: var(--muted); border-radius: 8px; cursor: pointer;
  transition: background .15s ease, color .15s ease; }
.jv-copy:hover { background: var(--panel2); color: var(--text); }
.jv-copy:focus-visible { outline: 2px solid var(--red); outline-offset: 1px; }
.jv-copy.ok { color: #3ddc84; }
.jv-copy::before { content: ""; width: 14px; height: 14px; background: currentColor; -webkit-mask: url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%%3E%%3Crect x='9' y='9' width='13' height='13' rx='2'/%%3E%%3Cpath d='M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1'/%%3E%%3C/svg%%3E") center/contain no-repeat; mask: url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%%3E%%3Crect x='9' y='9' width='13' height='13' rx='2'/%%3E%%3Cpath d='M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1'/%%3E%%3C/svg%%3E") center/contain no-repeat; }
[class*="st-key-regen-"] button { min-height: 1.9rem; padding: .1rem .45rem; }
[data-testid="stFeedback"] button { color: var(--muted); }

/* thinking indicator: a small car circling a short track */
.thinking { display: flex; align-items: center; gap: .8rem; color: var(--muted); font-size: .95rem; padding: .2rem 0; }
.thinking .mini { position: relative; width: 74px; height: 22px; flex: none; overflow: hidden; }
.thinking .mini::after { content: ""; position: absolute; left: 0; right: 0; bottom: 1px; height: 2px;
  background: repeating-linear-gradient(90deg, var(--red) 0 8px, transparent 8px 13px); background-size: 13px 2px; animation: dashs .3s linear infinite; }
@keyframes dashs { to { background-position: -13px 0; } }
.thinking .mini .car { position: absolute; bottom: 2px; width: 40px; height: auto; animation: lap 1.5s ease-in-out infinite; }
@keyframes lap { 0%% { left: -40px; } 100%% { left: 74px; } }

.ask-card { border: 1px solid var(--border); border-left: 3px solid var(--red); background: var(--panel); border-radius: 12px;
  padding: .75rem 1rem; }
.err-card { border: 1px solid #7A1F1F; background: rgba(225,6,0,.08); border-radius: 12px; padding: .75rem 1rem; }

/* ---------- welcome ---------- */
.welcome { text-align: center; margin: 7vh 0 1.6rem 0; }
.wordmark { display: inline-flex; align-items: center; gap: .55rem; font-weight: 900; font-style: italic; letter-spacing: .08em; }
.wordmark .vis { color: var(--red); }
.wordmark .car { width: 2.3em; height: auto; flex: none; }
/* the start/finish strip: JARVIS on the left, a car leaving it along a dashed red track */
.grid { display: flex; align-items: center; gap: 1.1rem; max-width: 720px; margin: 0 auto; }
.grid .wordmark { font-size: 3rem; flex: none; }
.track { position: relative; flex: 1; height: 64px; cursor: pointer; overflow: hidden; }
.track::before { content: ""; position: absolute; left: 0; right: 0; top: 50px; height: 4px; transform: skewX(-25deg);
  background: repeating-linear-gradient(90deg, var(--red) 0 22px, transparent 22px 34px);
  background-size: 34px 4px; animation: dash .45s linear infinite; opacity: .9; }
@keyframes dash { from { background-position: 0 0; } to { background-position: -34px 0; } }
.track .runner { position: absolute; top: 4px; left: 0; width: 150px; animation: drive 4.2s cubic-bezier(.55,0,.25,1) infinite; }
.track .runner .car { width: 150px; height: auto; display: block; filter: drop-shadow(0 6px 10px rgba(225,6,0,.35)); }
.track .runner::before { content: ""; position: absolute; right: 100%%; top: 22px; width: 90px; height: 18px; opacity: .7;
  background: repeating-linear-gradient(180deg, var(--red) 0 2px, transparent 2px 6px);
  -webkit-mask: linear-gradient(90deg, transparent, #000); mask: linear-gradient(90deg, transparent, #000); }
@keyframes drive { 0%% { transform: translateX(-160px); } 100%% { transform: translateX(calc(var(--trackw, 560px) + 100px)); } }
.track:hover .runner { animation-duration: 1.6s; }
.track.boost .runner { animation-duration: .9s; }
.car .wheel { transform-box: fill-box; transform-origin: center; animation: spin .35s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.welcome h2 { font-size: 1.9rem; font-weight: 700; margin: 1.2rem 0 0; }
.welcome p.sub { color: var(--muted); font-size: 1.2rem; margin: .2rem 0 0; }
.welcome .hint { color: var(--muted); font-size: .78rem; opacity: .7; margin-top: .3rem; }

/* scroll progress: a car that drives along the top as you scroll the conversation */
.jv-lap { position: fixed; top: 0; left: var(--jv-left, 0px); right: 0; height: 26px; z-index: 999990; pointer-events: none;
  opacity: 0; transition: opacity .25s ease; }
html.jv-scrollable .jv-lap { opacity: 1; }
.jv-lap::before { content: ""; position: absolute; left: 0; right: 0; top: 20px; height: 2px; background: var(--border); }
.jv-lap .done { position: absolute; left: 0; top: 20px; height: 2px; width: calc(var(--jv-scroll, 0) * 100%%);
  background: linear-gradient(90deg, transparent, var(--red)); box-shadow: 0 0 10px var(--glow); }
.jv-lap .runner { position: absolute; top: 2px; width: 62px; left: calc(var(--jv-scroll, 0) * (100%% - 62px)); }
.jv-lap .car { width: 62px; height: auto; display: block; }
.jv-lap .car .wheel { animation-play-state: paused; }
html.jv-moving .jv-lap .car .wheel { animation-play-state: running; }

/* messages slide in as you scroll to them */
[data-testid="stChatMessage"].jv-reveal { opacity: 0; transform: translateX(-18px); transition: opacity .45s ease, transform .45s ease; }
[data-testid="stChatMessage"].jv-reveal:has(.msg-user) { transform: translateX(18px); }
[data-testid="stChatMessage"].jv-reveal.jv-in { opacity: 1; transform: none; }

/* suggestion cards (popovers): tilt and glow follow the mouse */
[class*="st-key-card-"] { perspective: 700px; }
[class*="st-key-card-"] [data-testid="stPopover"] > div > button {
  transform: rotateX(var(--rx, 0deg)) rotateY(var(--ry, 0deg)); transition: transform .12s ease-out, box-shadow .2s ease, border-color .2s ease;
  background-image: radial-gradient(220px circle at var(--mx, -300px) var(--my, -300px), rgba(225,6,0,.16), transparent 60%%) !important; }
/* suggestion cards (popovers) */
[class*="st-key-card-"] [data-testid="stPopover"] > div > button, [class*="st-key-card-"] button {
  min-height: 74px; width: 100%%; justify-content: flex-start; text-align: left; padding: .8rem 1rem; border-radius: var(--radius);
  background: var(--panel); }
[class*="st-key-card-"] button p { font-size: 1rem; font-weight: 600; white-space: normal; text-align: left; }
[class*="st-key-card-"] button:hover { transform: translateY(-2px); }
[class*="st-key-sq-"] button { justify-content: flex-start; text-align: left; background: transparent; border-color: transparent; }
[class*="st-key-sq-"] button p { white-space: normal; text-align: left; }
[class*="st-key-sq-"] button > div, [class*="st-key-sq-"] button [data-testid="stMarkdownContainer"] { justify-content: flex-start; width: 100%%; text-align: left; }
[class*="st-key-sq-"] button:hover { background: var(--panel2); box-shadow: none; }
[data-baseweb="popover"] > div, [data-testid="stPopoverBody"] { background: var(--panel) !important; border: 1px solid var(--border);
  border-radius: 12px; color: var(--text); }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] .brand { display: flex; align-items: center; gap: .55rem; margin: -.4rem 0 1rem .1rem; }
[data-testid="stSidebar"] .brand .wordmark { font-size: 1.45rem; }
[data-testid="stSidebar"] .brand .wordmark .car { width: 2.4em; transition: transform .35s ease; }
[data-testid="stSidebar"] .brand:hover .wordmark .car { transform: translateX(4px); }
[data-testid="stSidebar"] .brand .wordmark .car .wheel { animation-play-state: paused; }
[data-testid="stSidebar"] .brand:hover .wordmark .car .wheel { animation-play-state: running; }
[data-testid="stSidebar"] .brand small { color: var(--muted); font-size: .78rem; display: block; margin-top: -.2rem; letter-spacing: .02em; }
.side-label { color: var(--muted); font-size: .74rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; margin: 1.1rem 0 .3rem .25rem; }
[data-testid="stSidebar"] [class*="st-key-open-"] button { background: transparent; border-color: transparent; justify-content: flex-start;
  min-height: 2.15rem; padding: .2rem .55rem; }
[data-testid="stSidebar"] [class*="st-key-open-"] button > div { justify-content: flex-start; width: 100%%; }
[data-testid="stSidebar"] [class*="st-key-open-"] button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: .92rem; }
[data-testid="stSidebar"] [class*="st-key-open-"] button:hover { background: var(--panel2); box-shadow: none; }
[data-testid="stSidebar"] [class*="st-key-del-"] button { opacity: 0; min-height: 2.15rem; transition: opacity .15s ease; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:hover [class*="st-key-del-"] button,
[data-testid="stSidebar"] [class*="st-key-del-"] button:focus-visible { opacity: .8; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { gap: .1rem !important; flex-wrap: nowrap !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 0 !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child { flex: 0 0 2.2rem !important; width: 2.2rem !important; }
[data-testid="stChatMessage"] [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; }
[data-testid="stChatMessage"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 0 0 auto !important; }
.empty { color: var(--muted); font-size: .88rem; padding: .3rem .3rem; }

/* dialogs, expanders, tabs, code (also light mode) */
div[role="dialog"] { background: var(--panel) !important; color: var(--text) !important; border: 1px solid var(--border); }
[data-testid="stExpander"] details { background: var(--panel); border-color: var(--border) !important; border-radius: 12px; }
[data-testid="stExpander"] summary { color: var(--text); }
.stTabs [data-baseweb="tab"] { color: var(--muted); } .stTabs [aria-selected="true"] { color: var(--text) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--red) !important; }
[data-testid="stCode"] pre, .stCodeBlock pre { background: var(--code) !important; }
[data-testid="stMetricValue"] { color: var(--text); }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 10px; }

/* ---------- responsive ---------- */
@media (max-width: 760px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem; }
  .welcome { margin-top: 4vh; } .grid { flex-direction: column; gap: .2rem; } .grid .wordmark { font-size: 2.3rem; }
  .track { width: 100%%; flex: none; } .welcome h2 { font-size: 1.5rem; }
  [data-testid="stChatMessage"]:has(.msg-user) [data-testid="stChatMessageContent"] { max-width: 92%%; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; }
  .track .runner { transform: translateX(40%%); } .jv-lap { display: none; } }
</style>
"""


def car_svg(cls="car"):
    return (
f'<svg class="{cls}" viewBox="0 0 200 56" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
# rear wing: endplate + two elements
'<path d="M6 8 h26 v5 h-26z M8 15 h22 v3 h-22z" fill="#E10600"/>'
'<path d="M10 8 v26 h4 v-26z" fill="#1a1a1f"/>'
# floor / plank
'<path d="M24 41 h134 v3 h-134z" fill="#1a1a1f"/>'
# body: engine cover, airbox, cockpit, sidepod, nose
'<path d="M16 38 L18 27 Q24 24 40 23 L58 15 Q63 12 70 13 L76 22 L94 22 Q99 18 106 18 L112 22 '
'L140 27 Q160 30 186 35 L188 40 L16 40 Z" fill="#E10600"/>'
# dark sidepod inlet + engine cover shading
'<path d="M98 30 L132 30 L140 34 L98 36 Z" fill="#9b0400"/>'
'<path d="M40 25 L58 17 L62 24 L44 29 Z" fill="#ff3b30" opacity=".55"/>'
# white livery stripe
'<path d="M30 33 L150 31 L186 36" stroke="#fff" stroke-width="2" fill="none" opacity=".9"/>'
# cockpit opening, helmet and halo
'<path d="M86 22 L110 22 L106 18 Q98 17 92 19 Z" fill="#111"/>'
'<circle cx="99" cy="17" r="5" fill="#f5f5f7"/><path d="M95 16 h9 v2.5 h-9z" fill="#111"/>'
'<path d="M88 22 Q96 8 112 21" stroke="#2b2b31" stroke-width="3" fill="none" stroke-linecap="round"/>'
# front wing
'<path d="M160 44 h34 v3 h-34z M168 40 h24 v2.5 h-24z" fill="#1a1a1f"/>'
'<path d="M191 34 h4 v13 h-4z" fill="#E10600"/>'
# wheels (spin)
'<g class="wheel"><circle cx="42" cy="40" r="13" fill="#111"/><circle cx="42" cy="40" r="11" fill="none" stroke="#2e2e35" stroke-width="2"/>'
'<circle cx="42" cy="40" r="5" fill="#3a3a42"/><path d="M42 29 v6 M42 45 v6 M31 40 h6 M47 40 h6" stroke="#E10600" stroke-width="1.6"/></g>'
'<g class="wheel"><circle cx="152" cy="41" r="12" fill="#111"/><circle cx="152" cy="41" r="10" fill="none" stroke="#2e2e35" stroke-width="2"/>'
'<circle cx="152" cy="41" r="4.5" fill="#3a3a42"/><path d="M152 31 v5 M152 46 v5 M142 41 h5 M157 41 h5" stroke="#E10600" stroke-width="1.6"/></g>'
'</svg>')

CAR = car_svg()


NATIVE_THEMES = {  # Streamlit's own theme (inputs, selects, charts, tables) for each mode
    "dark": {"base": "dark", "backgroundColor": "#0B0B0F", "secondaryBackgroundColor": "#1B1B23",
             "textColor": "#F2F2F5"},
    "light": {"base": "light", "backgroundColor": "#F6F6F8", "secondaryBackgroundColor": "#EFEFF3",
              "textColor": "#15151A"},
}


def sync_native_theme(theme: str) -> bool:
    """Point Streamlit's theme at the chosen mode. Returns True when it changed (a rerun applies it)."""
    from streamlit import config as st_config

    wanted = NATIVE_THEMES.get(theme, NATIVE_THEMES["dark"])
    changed = False
    for key, value in {**wanted, "primaryColor": RED}.items():
        if st_config.get_option(f"theme.{key}") != value:
            st_config.set_option(f"theme.{key}", value)
            changed = True
    return changed


def inject_css(theme: str = "dark", wide: bool = False) -> None:
    tokens = {**THEMES.get(theme, THEMES["dark"]), "maxw": "1400px" if wide else "820px"}
    st.markdown(_CSS % tokens + f'<div class="jv-lap" aria-hidden="true"><div class="done"></div>'
                f'<div class="runner">{CAR}</div></div>', unsafe_allow_html=True)
    # One page-level click handler for every copy button (inline onclick is stripped by Streamlit).
    st.html(_COPY_JS, unsafe_allow_javascript=True)


_COPY_JS = """<span class="jv-hidden"></span><script>
if (!window.__jvPage) {
  window.__jvPage = true;
  const root = document.documentElement;

  // copy buttons
  document.addEventListener('click', (e) => {
    const b = e.target.closest && e.target.closest('.jv-copy');
    if (b) {
      const text = JSON.parse(b.dataset.text || '""');
      const done = () => { const l = b.querySelector('span'); l.textContent = 'Copied';
                           b.classList.add('ok'); setTimeout(() => { l.textContent = 'Copy'; b.classList.remove('ok'); }, 1500); };
      if (navigator.clipboard && window.isSecureContext) { navigator.clipboard.writeText(text).then(done, () => {}); }
      else { const t = document.createElement('textarea'); t.value = text; document.body.appendChild(t); t.select();
             document.execCommand('copy'); t.remove(); done(); }
      return;
    }
    const tr = e.target.closest && e.target.closest('.track');   // click the track = boost
    if (tr) { tr.classList.add('boost'); setTimeout(() => tr.classList.remove('boost'), 2700); return; }
    const lights = e.target.closest && e.target.closest('.lights');   // click the start lights = restart them
    if (lights) { lights.classList.add('restart'); void lights.offsetWidth; lights.classList.remove('restart'); return; }
    const scene = e.target.closest && e.target.closest('.lp-scene');  // click the podium = celebrate
    if (scene) { const svg = scene.querySelector('svg'); svg.classList.remove('celebrate'); void svg.getBoundingClientRect();
                 svg.classList.add('celebrate'); clearTimeout(window.__jvParty);
                 window.__jvParty = setTimeout(() => svg.classList.remove('celebrate'), 3200); }
  });

  // scroll: the car on the top track follows how far down the conversation you are
  let stopTimer = null;
  const main = () => document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
  const scroller = () => { const m = main(); if (!m) return null;
    let el = m; for (const c of [m, ...m.querySelectorAll('div')].slice(0, 6)) { if (c.scrollHeight > c.clientHeight + 4 &&
      /(auto|scroll)/.test(getComputedStyle(c).overflowY)) { el = c; break; } } return el; };
  const update = (el) => {
    if (!el) return;
    const max = el.scrollHeight - el.clientHeight;
    root.classList.toggle('jv-scrollable', max > 40);
    root.style.setProperty('--jv-scroll', max > 0 ? Math.min(1, Math.max(0, el.scrollTop / max)).toFixed(4) : 0);
    const m = main(); if (m) root.style.setProperty('--jv-left', m.getBoundingClientRect().left + 'px');
  };
  document.addEventListener('scroll', (e) => {
    const el = e.target === document ? document.scrollingElement : e.target;
    if (!el || (el.closest && el.closest('[data-testid="stSidebar"]'))) return;
    update(el);
    root.classList.add('jv-moving'); clearTimeout(stopTimer);
    stopTimer = setTimeout(() => root.classList.remove('jv-moving'), 180);
  }, true);
  window.addEventListener('resize', () => update(scroller()));

  // messages slide in when they scroll into view
  const io = new IntersectionObserver((entries) => entries.forEach((en) => {
    if (en.isIntersecting) { en.target.classList.add('jv-in'); io.unobserve(en.target); } }), { threshold: 0.12 });
  const countUp = (el) => {
    const end = +el.dataset.count || 0, t0 = performance.now();
    const step = (t) => { const k = Math.min(1, (t - t0) / 1400), v = Math.round(end * (1 - Math.pow(1 - k, 3)));
      el.textContent = v.toLocaleString('en-US'); if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  };
  const rio = new IntersectionObserver((entries) => entries.forEach((en) => {
    if (!en.isIntersecting) return;
    en.target.classList.add('in'); en.target.querySelectorAll('[data-count]').forEach(countUp); rio.unobserve(en.target);
  }), { threshold: 0.15 });
  const seen = new WeakSet();
  const scan = () => {
    document.querySelectorAll('[data-testid="stChatMessage"]').forEach((m) => {
      if (seen.has(m)) return; seen.add(m);
      const r = m.getBoundingClientRect();
      if (r.top > window.innerHeight) { m.classList.add('jv-reveal'); io.observe(m); }
    });
    document.querySelectorAll('.track').forEach((t) => t.style.setProperty('--trackw', t.clientWidth + 'px'));
    // welcome page: sections fade up as you scroll to them, numbers count up
    document.querySelectorAll('.rv:not([data-jv])').forEach((el) => { el.setAttribute('data-jv', '1'); rio.observe(el); });
    update(scroller());
  };
  new MutationObserver(() => { clearTimeout(window.__jvScan); window.__jvScan = setTimeout(scan, 60); })
    .observe(document.body, { childList: true, subtree: true });
  scan();

  // suggestion cards tilt toward the mouse and a red glow follows it; the podium drifts with the mouse
  document.addEventListener('mousemove', (e) => {
    const hero = e.target.closest && e.target.closest('.st-key-lp-hero-box');
    const sc = document.querySelector('.lp-scene');
    if (sc) { if (hero) { const r = hero.getBoundingClientRect();
        sc.style.setProperty('--px', (((e.clientX - r.left) / r.width - .5) * -18).toFixed(1) + 'px');
        sc.style.setProperty('--py', (((e.clientY - r.top) / r.height - .5) * -12).toFixed(1) + 'px'); }
      else { sc.style.setProperty('--px', '0px'); sc.style.setProperty('--py', '0px'); } }
    const card = e.target.closest && e.target.closest('[class*="st-key-card-"] [data-testid="stPopover"] > div > button');
    document.querySelectorAll('[data-jv-tilt]').forEach((c) => { if (c !== card) {
      c.style.removeProperty('--rx'); c.style.removeProperty('--ry'); c.style.removeProperty('--mx'); c.removeAttribute('data-jv-tilt'); } });
    if (!card) return;
    const r = card.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    card.setAttribute('data-jv-tilt', '1');
    card.style.setProperty('--mx', x + 'px'); card.style.setProperty('--my', y + 'px');
    card.style.setProperty('--ry', ((x / r.width - .5) * 8).toFixed(2) + 'deg');
    card.style.setProperty('--rx', ((.5 - y / r.height) * 8).toFixed(2) + 'deg');
  });
}
</script>"""


def wordmark(car: bool = True) -> str:
    return (f'<span class="wordmark">{CAR if car else ""}'
            '<span>JAR<span class="vis">VIS</span></span></span>')


def sidebar_brand() -> None:
    st.markdown(f'<div class="brand"><div>{wordmark()}<small>Formula 1 assistant</small></div></div>',
                unsafe_allow_html=True)


def welcome_header() -> None:
    st.markdown(
        f'<div class="welcome"><div class="grid">{wordmark(car=False)}'
        f'<div class="track" title="Click for a boost"><div class="runner">{CAR}</div></div></div>'
        '<h2>Hello! 👋</h2><p class="sub">How can I help you today?</p></div>',
        unsafe_allow_html=True,
    )


def marker(role: str) -> None:
    """Invisible marker so CSS can style user vs assistant messages."""
    st.markdown(f'<span class="msg-{"user" if role == "user" else "bot"}"></span>', unsafe_allow_html=True)


def thinking(text: str = "JARVIS is thinking") -> str:
    return f'<div class="thinking"><span class="mini">{CAR}</span>{html.escape(text)}…</div>'


# Plain-language progress shown next to the thinking dots.
FRIENDLY_STEPS = {
    "router": "Understanding your question",
    "clarify": "Got it",
    "plan_queries": "Planning the search",
    "retrieve": "Searching the FIA rulebook and Wikipedia",
    "grade_documents": "Checking the sources",
    "rewrite": "Searching again with better words",
    "generate": "Writing the answer",
    "check_answer": "Double-checking the citations",
    "general": "Replying",
    "refuse": "Replying",
    "give_up": "Replying",
    "review": "Almost there",
    "finalize": "Almost there",
}


def friendly_step(event: dict) -> str:
    return FRIENDLY_STEPS.get(event.get("node", ""), "Working")


def render_body(answer: str, docs: list[dict] | None, show_sources: bool = True) -> str:
    """Answer as Markdown + compact source chips. Returns the plain body (for copy)."""
    body, footer = split_sources(answer)
    st.markdown(body)
    if show_sources and footer:
        links = {i: d.get("url", "") for i, d in enumerate(docs or [], start=1)}
        chips = []
        for line in footer.splitlines():
            n_text, _, label = line.strip().partition("] ")
            n = n_text.lstrip("[")
            if not label:
                continue
            url = links.get(int(n)) if n.isdigit() else ""
            inner = f'<span class="n">{html.escape(n)}</span>{html.escape(label)}'
            if url:
                chips.append(f'<a href="{html.escape(url)}" target="_blank" title="{html.escape(label)}">{inner}</a>')
            else:
                chips.append(f'<span class="src" title="{html.escape(label)}">{inner}</span>')
        st.markdown(f'<div class="sources">{"".join(chips)}</div>', unsafe_allow_html=True)
    return body


def copy_button(text: str, key: str) -> None:
    """Copy-to-clipboard button; the click is handled by the page script added in inject_css."""
    payload = html.escape(json.dumps(text), quote=True)
    st.html(f'<button type="button" class="jv-copy" id="cp-{key}" title="Copy answer" aria-label="Copy answer" '
            f'data-text="{payload}"><span>Copy</span></button>')


# ---------------------------------------------------------------- developer views
NODE_ICONS = {
    "router": "🧭", "clarify": "❓", "plan_queries": "🗺️", "retrieve": "🔎", "grade_documents": "⚖️",
    "rewrite": "✏️", "generate": "✍️", "check_answer": "🧪", "review": "👍", "finalize": "📦",
    "general": "💬", "refuse": "🚫", "give_up": "🤷",
}


def trace_line(event: dict) -> str:
    icon = NODE_ICONS.get(event.get("node", ""), "•")
    ms = event.get("ms")
    timing = f" · {ms / 1000:.2f}s" if isinstance(ms, int) else ""
    return f"{icon} **{event.get('node')}** — {event.get('summary', '')}{timing}"


def render_trace(events: list[dict], hitl_log: list[str] | None = None) -> None:
    for ev in events:
        st.markdown(trace_line(ev))
        data = ev.get("data", {})
        if ev.get("node") == "rewrite":
            for q in data.get("new_queries", []):
                st.caption(f"↳ new search query: {q[:300]}")
        elif ev.get("node") == "retrieve":
            st.caption(f"↳ queries: {data.get('queries')}")
        elif ev.get("node") == "plan_queries" and len(data.get("queries", [])) > 1:
            for q in data["queries"]:
                st.caption(f"↳ sub-query: {q}")
    if hitl_log:
        st.markdown("**Human-in-the-loop log**")
        for line in hitl_log:
            st.markdown(f"- {line}")


def passage_label(d: dict) -> str:
    return cite_label(d)


def graph_dot(edges: list[tuple[str, str, bool]], visited: list[str], paused_at: str | None = None, theme: str = "dark") -> str:
    """Graphviz DOT of the workflow with the last turn's path highlighted."""
    t = THEMES.get(theme, THEMES["dark"])
    visited_set = set(visited)
    taken = set(zip(visited, visited[1:]))
    nodes = {n for e in edges for n in e[:2]}
    lines = [
        "digraph G {", 'rankdir=TB; bgcolor="transparent"; nodesep=0.25; ranksep=0.35;',
        f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fillcolor="{t["panel2"]}", '
        f'color="{t["border"]}", fontcolor="{t["muted"]}", margin="0.12,0.05"];',
        f'edge [color="{t["border"]}", arrowsize=0.6];',
    ]
    for n in sorted(nodes):
        shape = "ellipse" if n in ("__start__", "__end__") else "box"
        label = {"__start__": "START", "__end__": "END"}.get(n, n)
        style = ""
        if n == paused_at:
            style = ', fillcolor="#FFC400", fontcolor="#111111", color="#FFC400", penwidth=2.5'
        elif n in visited_set:
            style = f', fillcolor="{RED}", fontcolor="#FFFFFF", color="{RED}"'
        lines.append(f'"{n}" [label="{label}", shape={shape}{style}];')
    for src, dst, conditional in edges:
        style = "dashed" if conditional else "solid"
        extra = f', color="{RED}", penwidth=2.2' if (src, dst) in taken else ""
        lines.append(f'"{src}" -> "{dst}" [style={style}{extra}];')
    lines.append("}")
    return "\n".join(lines)
