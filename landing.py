"""JARVIS welcome page: an F1-style intro shown when the app opens.

All figures are original illustrations (anonymous drivers, no real people, no team or F1 branding).
The numbers come from the real index (data/chroma/ingest_stats.json); nothing is made up.
"""
from __future__ import annotations

import json
import random

import streamlit as st

from src.config import settings
from ui.components import CAR, wordmark

def _driver(x, feet, suit, arms="up", scale=1.0, cls=""):
    """An anonymous racing driver: helmet with visor, race suit, gloves. No real person, no team branding."""
    s = scale
    hip = feet - 46 * s; sh = feet - 88 * s; head = feet - 104 * s
    g = [f'<g class="drv {cls}">']
    # legs + boots
    g.append(f'<path d="M{x-11*s} {hip} L{x-12*s} {feet-4*s} L{x-3*s} {feet-4*s} L{x-1*s} {hip+8*s} L{x+1*s} {hip+8*s} '
             f'L{x+3*s} {feet-4*s} L{x+12*s} {feet-4*s} L{x+11*s} {hip} Z" fill="{suit}"/>')
    g.append(f'<rect x="{x-13*s}" y="{feet-5*s}" width="{11*s}" height="{5*s}" rx="{2*s}" fill="#111"/>'
             f'<rect x="{x+2*s}" y="{feet-5*s}" width="{11*s}" height="{5*s}" rx="{2*s}" fill="#111"/>')
    # torso with a stripe + belt
    g.append(f'<path d="M{x-15*s} {sh} Q{x} {sh-5*s} {x+15*s} {sh} L{x+12*s} {hip} L{x-12*s} {hip} Z" fill="{suit}"/>')
    g.append(f'<path d="M{x-12*s} {hip-8*s} h{24*s}" stroke="#111" stroke-width="{3*s}"/>'
             f'<path d="M{x-4*s} {sh} L{x-6*s} {hip-9*s}" stroke="#fff" stroke-width="{2*s}" opacity=".85"/>')
    # arms
    if arms == "up":      # both hands high (holding something above the head)
        g.append(f'<path d="M{x-13*s} {sh+3*s} L{x-17*s} {sh-26*s} L{x-9*s} {sh-48*s}" stroke="{suit}" stroke-width="{7*s}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<path d="M{x+13*s} {sh+3*s} L{x+17*s} {sh-26*s} L{x+9*s} {sh-48*s}" stroke="{suit}" stroke-width="{7*s}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<circle cx="{x-9*s}" cy="{sh-49*s}" r="{4*s}" fill="#111"/><circle cx="{x+9*s}" cy="{sh-49*s}" r="{4*s}" fill="#111"/>')
    elif arms == "bottle":  # right hand points a bottle up and out
        g.append(f'<path d="M{x-13*s} {sh+3*s} L{x-20*s} {sh+20*s} L{x-14*s} {hip}" stroke="{suit}" stroke-width="{7*s}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<g class="arm-r"><path d="M{x+13*s} {sh+3*s} L{x+26*s} {sh-10*s} L{x+34*s} {sh-26*s}" stroke="{suit}" stroke-width="{7*s}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<circle cx="{x+34*s}" cy="{sh-27*s}" r="{4*s}" fill="#111"/>'
                 f'<g transform="rotate(35 {x+36*s} {sh-30*s})"><rect x="{x+32*s}" y="{sh-48*s}" width="{8*s}" height="{22*s}" rx="{3*s}" fill="#1d5c2e"/>'
                 f'<rect x="{x+34*s}" y="{sh-55*s}" width="{4*s}" height="{8*s}" fill="#d8b24a"/></g></g>')
    else:                   # one arm waving
        g.append(f'<path d="M{x-13*s} {sh+3*s} L{x-20*s} {sh+20*s} L{x-14*s} {hip}" stroke="{suit}" stroke-width="{7*s}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<g class="wave" style="transform-origin:{x+13*s}px {sh+3*s}px"><path d="M{x+13*s} {sh+3*s} L{x+25*s} {sh-14*s} L{x+27*s} {sh-36*s}" stroke="{suit}" stroke-width="{7*s}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<circle cx="{x+27*s}" cy="{sh-37*s}" r="{4*s}" fill="#111"/></g>')
    # helmet + visor
    g.append(f'<circle cx="{x}" cy="{head}" r="{15*s}" fill="#f4f4f6"/>'
             f'<path d="M{x-15*s} {head} A{15*s} {15*s} 0 0 1 {x+15*s} {head} Z" fill="{suit}" opacity=".9"/>'
             f'<rect x="{x-12*s}" y="{head-2*s}" width="{24*s}" height="{8*s}" rx="{4*s}" fill="#15151a"/>'
             f'<rect x="{x-9*s}" y="{head-1*s}" width="{9*s}" height="{2.5*s}" rx="{1*s}" fill="#fff" opacity=".35"/>')
    g.append('</g>')
    return "".join(g)


def _trophy(cx, top, s=1.0):
    return (f'<g class="trophy">'
            f'<path d="M{cx-16*s} {top} h{32*s} q0 {26*s} -{16*s} {30*s} q-{16*s} -{4*s} -{16*s} -{30*s} Z" fill="url(#gold)"/>'
            f'<path d="M{cx-16*s} {top+5*s} q-{11*s} 0 -{8*s} {11*s} q{2*s} {6*s} {9*s} {7*s}" stroke="#e0b440" stroke-width="{3*s}" fill="none"/>'
            f'<path d="M{cx+16*s} {top+5*s} q{11*s} 0 {8*s} {11*s} q-{2*s} {6*s} -{9*s} {7*s}" stroke="#e0b440" stroke-width="{3*s}" fill="none"/>'
            f'<rect x="{cx-3*s}" y="{top+30*s}" width="{6*s}" height="{9*s}" fill="#d29d2a"/>'
            f'<rect x="{cx-11*s}" y="{top+38*s}" width="{22*s}" height="{6*s}" rx="{2*s}" fill="url(#gold)"/>'
            f'<path class="glint" d="M{cx-9*s} {top+4*s} l{4*s} {14*s}" stroke="#fff" stroke-width="{2.5*s}" stroke-linecap="round" opacity=".8"/>'
            '</g>')


def podium_scene() -> str:
    rnd = random.Random(7)
    conf = []
    colors = ["#E10600", "#ffffff", "#f5c542", "#9a9aaa"]
    for i in range(46):
        x = rnd.uniform(30, 450); d = rnd.uniform(0, 5); dur = rnd.uniform(3.2, 6); w = rnd.uniform(4, 8)
        conf.append(f'<rect class="conf" x="{x:.0f}" y="-12" width="{w:.1f}" height="{w*0.45:.1f}" fill="{rnd.choice(colors)}" '
                    f'style="animation-delay:-{d:.2f}s;animation-duration:{dur:.2f}s"/>')
    spray = "".join(f'<path class="spray" d="M{158+i*2} 158 Q{185+i*12} {95-i*6} {215+i*14} {120-i*4}" '
                    f'style="animation-delay:{i*0.12:.2f}s"/>' for i in range(5))
    return (
        '<svg class="podium-scene" viewBox="0 0 480 360" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Illustration: a race winner lifting the trophy on the podium">'
        '<defs><linearGradient id="gold" x1="0" x2="1"><stop offset="0" stop-color="#b8861b"/><stop offset=".45" stop-color="#ffe17a"/>'
        '<stop offset="1" stop-color="#c8921f"/></linearGradient>'
        '<radialGradient id="spot" cx=".5" cy=".35" r=".6"><stop offset="0" stop-color="#E10600" stop-opacity=".38"/>'
        '<stop offset="1" stop-color="#E10600" stop-opacity="0"/></radialGradient>'
        '<pattern id="chk" width="14" height="14" patternUnits="userSpaceOnUse"><rect width="7" height="7" fill="#f4f4f6"/>'
        '<rect x="7" y="7" width="7" height="7" fill="#f4f4f6"/><rect x="7" width="7" height="7" fill="#15151a"/><rect y="7" width="7" height="7" fill="#15151a"/></pattern></defs>'
        '<ellipse cx="240" cy="150" rx="230" ry="175" fill="url(#spot)" class="spotlight"/>'
        # waving checkered flags on poles
        '<g class="flag flag-l"><rect x="22" y="40" width="3" height="170" fill="#888"/><path class="cloth" d="M25 42 q22 -8 44 0 t44 0 v44 q-22 8 -44 0 t-44 0 Z" fill="url(#chk)"/></g>'
        '<g class="flag flag-r"><rect x="455" y="40" width="3" height="170" fill="#888"/><path class="cloth" d="M455 42 q-22 -8 -44 0 t-44 0 v44 q22 8 44 0 t44 0 Z" fill="url(#chk)"/></g>'
        # podium blocks
        '<g class="blocks">'
        '<rect x="70" y="252" width="112" height="86" rx="4" fill="#1d1d25"/><rect x="70" y="252" width="112" height="5" fill="#9a9aaa"/>'
        '<rect x="182" y="212" width="116" height="126" rx="4" fill="#22222c"/><rect x="182" y="212" width="116" height="5" fill="#E10600"/>'
        '<rect x="298" y="272" width="112" height="66" rx="4" fill="#1a1a21"/><rect x="298" y="272" width="112" height="5" fill="#b0703a"/>'
        '<text x="126" y="312" class="pn">2</text><text x="240" y="290" class="pn p1">1</text><text x="354" y="322" class="pn">3</text>'
        '<rect x="40" y="338" width="400" height="6" rx="3" fill="#2a2a35"/></g>'
        + spray +
        _driver(126, 252, "#5d6170", arms="bottle", scale=0.92, cls="p2")
        + _driver(354, 272, "#3c4a66", arms="wave", scale=0.9, cls="p3")
        + '<g class="champ">' + _driver(240, 212, "#E10600", arms="up", cls="p1") + _trophy(240, 52) + '</g>'
        + '<g class="confetti">' + "".join(conf) + '</g>'
        '</svg>')



CSS = """<style>
/* the whole intro is a night race: dark panels in both themes */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
.block-container { max-width: 1180px !important; }
.st-key-lp-hero-box { position: relative; border-radius: 26px; padding: 2.4rem 2.4rem 2rem !important; margin-top: .4rem; overflow: hidden; color: #F2F2F5;
  background: radial-gradient(900px 420px at 78% 20%, rgba(225,6,0,.22), transparent 60%),
              linear-gradient(160deg, #15151c 0%, #0B0B0F 70%); border: 1px solid #24242e; }
.st-key-lp-hero-box::after { content: ""; position: absolute; inset: auto 0 0 0; height: 8px;
  background: repeating-linear-gradient(90deg, #f4f4f6 0 12px, #15151a 12px 24px); opacity: .9; }
.lp-eyebrow { color: #E10600; font-weight: 700; letter-spacing: .22em; font-size: .78rem; text-transform: uppercase; }
.st-key-lp-hero-box .wordmark { font-size: 4.2rem; line-height: 1; margin: .35rem 0 .2rem; }
.st-key-lp-hero-box .wordmark .car { width: 2.1em; }
.st-key-lp-hero-box h1 { font-size: 2.05rem; line-height: 1.15; font-weight: 800; margin: .7rem 0 .6rem; color: #fff; }
.st-key-lp-hero-box h1 em { color: #E10600; font-style: italic; }
.st-key-lp-hero-box p.lead { color: #b6b6c4; font-size: 1.08rem; max-width: 34rem; margin: 0 0 1.1rem; }
.lp-scene { transform: translate(var(--px, 0px), var(--py, 0px)); transition: transform .2s ease-out; cursor: pointer; }
.lp-scene small { display: block; text-align: center; color: #7d7d8c; font-size: .75rem; margin-top: .2rem; }

/* start lights: five columns light up one by one, then go out */
.lights { display: inline-flex; gap: 10px; padding: 10px 14px; background: #0d0d11; border: 1px solid #2a2a35; border-radius: 14px;
  cursor: pointer; position: relative; }
.lights .col { display: flex; flex-direction: column; gap: 6px; padding: 5px; background: #1b1b22; border-radius: 9px; }
.lights i { width: 20px; height: 20px; border-radius: 50%; background: #2c0d0d; display: block; animation-duration: 6s; animation-iteration-count: infinite; }
.lights .col:nth-child(1) i { animation-name: l1; } .lights .col:nth-child(2) i { animation-name: l2; }
.lights .col:nth-child(3) i { animation-name: l3; } .lights .col:nth-child(4) i { animation-name: l4; }
.lights .col:nth-child(5) i { animation-name: l5; }
@keyframes l1 { 0%,8% { background:#2c0d0d; box-shadow:none; } 10%,55% { background:#ff1a12; box-shadow:0 0 14px #ff1a12; } 57%,100% { background:#2c0d0d; box-shadow:none; } }
@keyframes l2 { 0%,18% { background:#2c0d0d; box-shadow:none; } 20%,55% { background:#ff1a12; box-shadow:0 0 14px #ff1a12; } 57%,100% { background:#2c0d0d; box-shadow:none; } }
@keyframes l3 { 0%,28% { background:#2c0d0d; box-shadow:none; } 30%,55% { background:#ff1a12; box-shadow:0 0 14px #ff1a12; } 57%,100% { background:#2c0d0d; box-shadow:none; } }
@keyframes l4 { 0%,38% { background:#2c0d0d; box-shadow:none; } 40%,55% { background:#ff1a12; box-shadow:0 0 14px #ff1a12; } 57%,100% { background:#2c0d0d; box-shadow:none; } }
@keyframes l5 { 0%,48% { background:#2c0d0d; box-shadow:none; } 50%,55% { background:#ff1a12; box-shadow:0 0 14px #ff1a12; } 57%,100% { background:#2c0d0d; box-shadow:none; } }
.lights-row { display: flex; align-items: center; gap: 1rem; margin: .2rem 0 1.2rem; }
.lights-msg { white-space: nowrap; font-weight: 900; font-style: italic; letter-spacing: .06em; color: #fff; font-size: 1.05rem; animation: go 6s infinite; }
@keyframes go { 0%,56% { opacity: 0; transform: translateX(-8px); } 60%,92% { opacity: 1; transform: none; } 100% { opacity: 0; } }
.lights.restart i, .lights.restart + .lights-msg { animation: none; }

/* track strip */
.lp-track { margin: 1.6rem 0 .4rem; }
.lp-track .track { height: 70px; }

/* sections */
.lp-h { text-align: center; margin: 3.2rem 0 1.2rem; }
.lp-h .lp-eyebrow { display: block; margin-bottom: .3rem; }
.lp-h h2 { font-size: 2rem; font-weight: 800; margin: 0; }
.lp-h p { color: var(--muted); margin: .3rem 0 0; }

/* feature cards are real buttons (they ask JARVIS a question) */
[class*="st-key-feat-"] button { min-height: 168px; border-radius: 20px !important; padding: 1.1rem 1.2rem !important;
  align-items: flex-start !important; justify-content: flex-start !important; text-align: left !important;
  background: linear-gradient(160deg, var(--panel) 0%, var(--panel2) 100%) !important; border: 1px solid var(--border) !important;
  transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease !important; position: relative; overflow: hidden; }
[class*="st-key-feat-"] button:hover { transform: translateY(-6px); border-color: var(--red) !important; box-shadow: 0 14px 30px rgba(225,6,0,.18) !important; }
[class*="st-key-feat-"] button > div { justify-content: flex-start !important; }
[class*="st-key-feat-"] button p { text-align: left !important; white-space: pre-line; font-size: .95rem; color: var(--muted); line-height: 1.45; }
[class*="st-key-feat-"] button p strong { color: var(--text); font-size: 1.15rem; display: block; margin: .2rem 0 .45rem; }
[class*="st-key-feat-"] button::after { content: "Ask →"; position: absolute; right: 1rem; bottom: .8rem; color: var(--red); font-weight: 700;
  font-size: .85rem; opacity: 0; transform: translateX(-6px); transition: all .2s ease; }
[class*="st-key-feat-"] button:hover::after { opacity: 1; transform: none; }

/* stats */
.lp-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem; }
.lp-stat { background: var(--panel); border: 1px solid var(--border); border-radius: 18px; padding: 1.1rem 1.2rem; position: relative; overflow: hidden; }
.lp-stat::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--red); }
.lp-stat b { display: block; font-size: 2.4rem; font-weight: 900; font-style: italic; line-height: 1.05; }
.lp-stat span { color: var(--muted); font-size: .9rem; }
.lp-note { text-align: center; color: var(--muted); font-size: .82rem; margin-top: .7rem; }

/* race weekend = how an answer is made */
.lp-weekend { display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem; position: relative; }
.lp-weekend::before { content: ""; position: absolute; left: 6%; right: 6%; top: 30px; height: 3px;
  background: repeating-linear-gradient(90deg, var(--red) 0 14px, transparent 14px 24px); opacity: .55; }
.lp-step { position: relative; text-align: center; padding: 0 .4rem; }
.lp-step .dot { width: 60px; height: 60px; margin: 0 auto .7rem; border-radius: 50%; display: grid; place-items: center; font-size: 1.6rem;
  background: var(--panel); border: 2px solid var(--red); box-shadow: 0 0 0 6px var(--bg); transition: transform .25s ease; }
.lp-step:hover .dot { transform: scale(1.12) rotate(-6deg); }
.lp-step h4 { margin: 0; font-size: 1.05rem; } .lp-step .tag { color: var(--red); font-size: .72rem; font-weight: 700; letter-spacing: .15em; }
.lp-step p { color: var(--muted); font-size: .9rem; margin: .25rem 0 0; }

.lp-final { text-align: center; margin: 3.4rem 0 .8rem; }
.lp-final h2 { font-size: 2.2rem; font-weight: 900; font-style: italic; margin: 0 0 .2rem; }
.lp-foot { text-align: center; color: var(--muted); font-size: .76rem; opacity: .8; margin: 1.6rem 0 1rem; }

/* main buttons on the page */
[class*="st-key-lp-go"] button { min-height: 3.1rem; font-size: 1.05rem !important; font-weight: 700; padding: 0 1.6rem !important;
  border-radius: 999px !important; box-shadow: 0 10px 26px rgba(225,6,0,.35); }
[class*="st-key-lp-go"] button:hover { transform: translateY(-2px); }

/* reveal on scroll */
.rv { opacity: 0; transform: translateY(26px); transition: opacity .7s ease, transform .7s ease; }
.rv.in { opacity: 1; transform: none; }

@media (max-width: 760px) {
  .st-key-lp-hero-box { padding: 1.5rem 1.2rem 1.4rem !important; } .st-key-lp-hero-box .wordmark { font-size: 2.8rem; } .st-key-lp-hero-box h1 { font-size: 1.5rem; }
  .lp-stats, .lp-weekend { grid-template-columns: repeat(2, 1fr); row-gap: 1.4rem; } .lp-weekend::before { display: none; }
}
@media (prefers-reduced-motion: reduce) { .rv { opacity: 1; transform: none; } }
""" + """.podium-scene { width: 100%; height: auto; display: block; overflow: visible; }
.podium-scene .pn { font: 900 italic 44px 'Titillium Web', sans-serif; fill: rgba(255,255,255,.12); text-anchor: middle; }
.podium-scene .pn.p1 { fill: rgba(225,6,0,.55); font-size: 60px; }
.podium-scene .champ { animation: lift 2.4s ease-in-out infinite; transform-origin: 240px 212px; }
@keyframes lift { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
.podium-scene .trophy .glint { animation: glint 2.4s ease-in-out infinite; }
@keyframes glint { 0%,70%,100% { opacity: 0; } 80% { opacity: .9; } }
.podium-scene .wave { animation: wave 1.2s ease-in-out infinite; transform-box: view-box; }
@keyframes wave { 0%,100% { transform: rotate(0); } 50% { transform: rotate(-18deg); } }
.podium-scene .spray { fill: none; stroke: #fff6cf; stroke-width: 2.4; stroke-linecap: round; stroke-dasharray: 3 7; opacity: .75;
  animation: spray .6s linear infinite; }
@keyframes spray { to { stroke-dashoffset: -20; } }
.podium-scene .conf { animation: fall 5s linear infinite; transform-box: fill-box; transform-origin: center; }
@keyframes fall { 0% { transform: translateY(0) rotate(0); opacity: 0; } 8% { opacity: 1; } 100% { transform: translateY(360px) rotate(540deg); opacity: .9; } }
.podium-scene .flag .cloth { animation: flap 1.4s ease-in-out infinite; transform-box: fill-box; transform-origin: left center; }
.podium-scene .flag-r .cloth { transform-origin: right center; }
@keyframes flap { 0%,100% { transform: skewY(0) scaleX(1); } 50% { transform: skewY(6deg) scaleX(.93); } }

.podium-scene.celebrate .conf { animation-duration: 1.6s !important; }
.podium-scene.celebrate .champ { animation: jump .5s ease-in-out 3; }
@keyframes jump { 50% { transform: translateY(-22px); } }
.podium-scene.celebrate .spray { stroke-width: 3.6; opacity: 1; }
.podium-scene.celebrate .trophy .glint { animation-duration: .5s; }
</style>"""


FEATURES = [
    ("📜", "Rules & regulations", "Sporting, technical and financial rules from the FIA 2026 regulations.",
     "How many points does a Grand Prix winner get?"),
    ("👤", "Teams & drivers", "Who drives for whom, careers, titles and team histories.",
     "Who are the Ferrari drivers in 2026?"),
    ("🏆", "History & records", "Champions, famous seasons and all-time records.",
     "Which driver has the most race wins?"),
    ("🏎️", "Cars & circuits", "Power units, aerodynamics, the 2026 car and the tracks.",
     "How is the 2026 car different from the 2025 car?"),
]

WEEKEND = [
    ("🚦", "LIGHTS OUT", "You ask", "Any question about Formula 1, in your own words."),
    ("🔎", "SECTOR 1", "JARVIS searches", "The FIA rulebook and Wikipedia, and picks the best passages."),
    ("🧪", "SECTOR 2", "It checks itself", "Weak results? It searches again before it answers."),
    ("🏁", "CHEQUERED FLAG", "You get the answer", "With its sources and the date of the data. Rate it 👍 / 👎."),
]


def _stats() -> dict:
    try:
        return json.loads((settings.chroma_dir / "ingest_stats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def render_landing(on_start, on_ask) -> None:
    """on_start(): go to the chat. on_ask(question): go to the chat and ask it."""
    st.markdown(CSS, unsafe_allow_html=True)

    # ---------------- hero
    with st.container(key="lp-hero-box"):
        left, right = st.columns([1.08, 1], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                '<div class="lp-hero-text"><div class="lp-eyebrow">Formula 1 · AI race engineer</div>'
                f'{wordmark()}'
                '<h1>Every rule, driver and record.<br><em>One question away.</em></h1>'
                '<p class="lead">Ask anything about Formula 1. JARVIS reads the official FIA regulations and Wikipedia, '
                'answers in plain words and shows you where every fact comes from.</p>'
                '<div class="lights-row"><div class="lights" title="Click to restart the lights">'
                + '<div class="col"><i></i><i></i></div>' * 5 +
                '</div><div class="lights-msg">LIGHTS OUT!<br><small style=\'font-weight:600;color:#b6b6c4\'>and away we go</small></div></div></div>',
                unsafe_allow_html=True)
            if st.button("Start chatting", key="lp-go-top", type="primary", icon=":material/sports_score:"):
                on_start()
        with right:
            st.markdown(f'<div class="lp-scene">{podium_scene()}<small>Click the podium to celebrate 🍾</small></div>',
                        unsafe_allow_html=True)

    st.markdown(f'<div class="lp-track"><div class="track" title="Click for a boost"><div class="runner">{CAR}</div></div></div>',
                unsafe_allow_html=True)

    # ---------------- what JARVIS knows (each card asks a real question)
    st.markdown('<div class="lp-h rv"><span class="lp-eyebrow">The garage</span><h2>What can I ask?</h2>'
                '<p>Pick a topic to start with an example question.</p></div>', unsafe_allow_html=True)
    cols = st.columns(4, gap="small")
    for i, (icon, title, desc, question) in enumerate(FEATURES):
        with cols[i]:
            if st.button(f"**{icon}\u2002{title}**\n\n{desc}", key=f"feat-{i}", width="stretch", help=f"Ask: {question}"):
                on_ask(question)

    # ---------------- real numbers from the index
    stats = _stats()
    corpus = stats.get("corpus", {})
    if stats:
        tiles = [
            (corpus.get("fia_pages", 0), "pages of FIA 2026 regulations"),
            (corpus.get("wikipedia_articles", 0), "Wikipedia articles"),
            (stats.get("chunks", 0), "searchable passages"),
            (len(stats.get("chunks_per_collection", {})) or 4, "knowledge areas"),
        ]
        dates = corpus.get("wikipedia_downloaded") or []
        st.markdown(
            '<div class="lp-h rv"><span class="lp-eyebrow">Telemetry</span><h2>Built on real sources</h2></div>'
            '<div class="lp-stats rv">'
            + "".join(f'<div class="lp-stat"><b data-count="{int(n)}">{int(n):,}</b><span>{label}</span></div>' for n, label in tiles)
            + '</div>'
            + (f'<div class="lp-note rv">Wikipedia downloaded {dates[-1]} · FIA sections A–E, latest issues</div>' if dates else ""),
            unsafe_allow_html=True)

    # ---------------- how an answer is made
    st.markdown(
        '<div class="lp-h rv"><span class="lp-eyebrow">Race weekend</span><h2>How JARVIS answers</h2></div>'
        '<div class="lp-weekend rv">'
        + "".join(f'<div class="lp-step"><div class="dot">{icon}</div><div class="tag">{tag}</div><h4>{title}</h4><p>{text}</p></div>'
                  for icon, tag, title, text in WEEKEND)
        + '</div><div class="lp-final rv"><h2>Ready for the formation lap?</h2></div>',
        unsafe_allow_html=True)
    c = st.columns([1, 1, 1])[1]
    with c:
        if st.button("Lights out, let's go", key="lp-go-bottom", type="primary", width="stretch", icon=":material/flag:"):
            on_start()
    st.markdown('<div class="lp-foot">Unofficial fan and student project. Not affiliated with Formula 1, the FIA or any team. '
                'All illustrations are original.</div>', unsafe_allow_html=True)
