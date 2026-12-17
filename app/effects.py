"""Look and motion: theme CSS, left menu, 3D intro, analysing animation and 3D charts."""
import base64
import time

import streamlit.components.v1 as components
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO, ICON = ASSETS / "logo.png", ASSETS / "icon.png"
PALETTE = ["#60A5FA", "#2DD4BF", "#3B82F6", "#5EEAD4"]

PAGES = {  # name: (menu icon, pop-up text)
    "Home": (":material/home:", "Welcome, greeting and what you can do here"),
    "Patient prediction": (":material/stethoscope:", "Readmission and diabetes type for one patient"),
    "Data cleaning": (":material/cleaning_services:", "Watch raw data get cleaned and predicted"),
    "Model performance": (":material/monitoring:", "Compare the models with 2D and 3D graphs"),
    "Records & reports": (":material/folder_shared:", "See saved records and download reports"),
    "About": (":material/info:", "How it works, the data, the papers and the limits"),
}


def uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def style():
    st.markdown("""
<style>
@keyframes rise{from{opacity:0;transform:perspective(900px) rotateX(-14deg) translateY(26px)}to{opacity:1;transform:none}}
@keyframes spin{to{transform:rotateX(360deg) rotateY(360deg)}}
@keyframes orbit{to{transform:rotateX(70deg) rotateZ(360deg)}}
@keyframes fill{to{width:100%}}
@keyframes leave{0%,82%{opacity:1;visibility:visible}100%{opacity:0;visibility:hidden}}
@keyframes enter{0%{opacity:0;transform:rotateY(-140deg) scale(.2) translateZ(-600px)}
 55%{opacity:1;transform:rotateY(14deg) scale(1.06)}75%,100%{opacity:1;transform:none}}
@keyframes step{0%{opacity:.2}100%{opacity:1}}
.stApp{background:linear-gradient(140deg,#0A1020 0%,#0C1A24 60%,#0A1020 100%);color:#E6EDF7;isolation:isolate;}
.stApp::before,.stApp::after{content:"";position:fixed;z-index:-1;pointer-events:none;border-radius:50%;}
.stApp::before{width:620px;height:620px;right:-160px;top:-160px;background:radial-gradient(circle,#0FA3A333,transparent 68%);
 will-change:transform;animation:drift 14s ease-in-out infinite;}
.stApp::after{width:560px;height:560px;left:18%;bottom:-220px;background:radial-gradient(circle,#2563EB26,transparent 68%);
 will-change:transform;animation:drift 18s ease-in-out infinite reverse;}
@keyframes drift{0%,100%{transform:translate(0,0)}50%{transform:translate(-60px,50px)}}
.tile{background:#121B2E;border:1px solid #25365A;border-radius:18px;padding:1.1rem 1.2rem;min-height:176px;
 animation:rise .8s ease-out both;transition:transform .3s,box-shadow .3s,background .3s;}
.tile:hover{transform:perspective(700px) rotateX(4deg) translateY(-8px);box-shadow:0 20px 36px #00000080;
 background:linear-gradient(135deg,#121B2E,#0F2A33);}
.flow{display:flex;flex-wrap:wrap;align-items:stretch;gap:.4rem;margin:.5rem 0 1rem}
.flow .step{flex:1 1 130px;background:#121B2E;border:1px solid #25365A;border-top:4px solid #0FA3A3;border-radius:14px;
 padding:.8rem .9rem;animation:rise .8s ease-out both;transition:transform .25s,box-shadow .25s}
.flow .step:hover{transform:translateY(-6px);box-shadow:0 14px 26px #00000080}
.flow .step b{color:#E6EDF7;display:block}.flow .step small{color:#A8B8D0}
.flow .arrow{align-self:center;color:#0FA3A3;font-size:1.6rem;font-weight:700}
.badge{display:inline-block;border-radius:999px;padding:.25rem .8rem;font-weight:700;font-size:.85rem;margin:.2rem 0 .6rem}
.badge.ok{background:#0F3B3A;color:#5EEAD4}.badge.warn{background:#3A2A0A;color:#FCD34D}
.tile span{font-size:1.9rem;display:block;margin-bottom:.2rem}.tile b{color:#E6EDF7;font-size:1.05rem}
.tile p{margin:.25rem 0 0;color:#A8B8D0;font-size:.9rem}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1150px;padding-top:3.2rem;}
::-webkit-scrollbar{width:13px;height:13px}
::-webkit-scrollbar-track{background:#101A2C}
::-webkit-scrollbar-thumb{background:linear-gradient(#0B3D91,#0FA3A3);border-radius:10px;border:3px solid #101A2C}
[data-testid="stSidebar"]{background:#101A2C;border-right:1px solid #25365A;}
[data-testid="stSidebar"] img,.splash .stage img{background:#fff;border-radius:16px;padding:8px;}
[data-testid="stSidebarContent"]{overflow-y:scroll!important;}
[data-testid="stSidebar"] .stButton button{justify-content:flex-start;padding:.75rem 1rem;border-radius:14px;
 font-weight:700;border:1px solid #25365A;transition:transform .2s,background .2s,box-shadow .2s;}
[data-testid="stSidebar"] .stButton button>div{justify-content:flex-start;}
[data-testid="stSidebar"] .stButton button:hover{transform:translateX(8px) scale(1.03);color:#fff!important;
 background:linear-gradient(100deg,#0B3D91,#0FA3A3)!important;box-shadow:0 10px 22px #0B3D9140;}
[data-testid="stSidebar"] .stButton button[kind="primary"]{background:#0F3B3A;color:#5EEAD4;border-color:#14B8A6;}
[data-testid="stTooltipContent"]{background:#1E2B4A!important;color:#fff!important;border:1px solid #25365A;border-radius:10px;}
[data-testid="stTooltipContent"] p{color:#fff!important;}
#stFloatingOverlayPortal:has([data-testid="stTooltipContent"]) *{pointer-events:none!important;}
.pagehead{border-radius:18px;padding:1.1rem 1.5rem;margin-bottom:1rem;color:#fff;
 background:linear-gradient(110deg,#0B3D91,#0FA3A3);box-shadow:0 14px 30px #0B3D9130;animation:rise .6s ease-out;}
.pagehead b{font-size:1.5rem;display:block;}
[data-testid="stMetric"],[data-testid="stForm"],[data-testid="stExpander"] details{background:#121B2E;
 border:1px solid #25365A;border-radius:16px;animation:rise .7s ease-out;}
[data-testid="stMetric"]{padding:.9rem 1.1rem;border-top:4px solid #0FA3A3;transition:transform .25s,box-shadow .25s;}
[data-testid="stMetric"]:hover{transform:translateY(-6px);box-shadow:0 16px 30px #0FA3A333;}
[data-testid="stPlotlyChart"]{border-radius:16px;overflow:hidden;box-shadow:0 8px 22px #00000066;animation:rise .8s ease-out;}
.main .stButton button,.stDownloadButton button,.stFormSubmitButton button{border-radius:999px;font-weight:700;
 transition:transform .2s,box-shadow .2s;}
.stDownloadButton button:hover,.stFormSubmitButton button:hover{transform:translateY(-3px) scale(1.03);box-shadow:0 10px 22px #0B3D9140;}
.overlay{position:fixed;inset:0;z-index:1000000;display:flex;flex-direction:column;align-items:center;
 justify-content:center;perspective:1000px;background:radial-gradient(circle,#10203A 35%,#060A14 100%);}
.splash{animation:leave 4s ease forwards;}
.splash .stage{position:relative;transform-style:preserve-3d;animation:enter 3s cubic-bezier(.2,.8,.2,1) both;}
.splash img{width:min(620px,86vw);}
.ring{position:absolute;left:50%;top:50%;width:min(760px,95vw);height:min(760px,95vw);margin:calc(min(760px,95vw)/-2);
 border:3px solid transparent;border-top-color:#0FA3A3;border-bottom-color:#3B82F6;border-radius:50%;animation:orbit 2.4s linear infinite;}
.bar{width:min(340px,70vw);height:7px;background:#25365A;border-radius:9px;margin-top:2rem;overflow:hidden;}
.bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,#0B3D91,#0FA3A3);animation:fill var(--time) ease forwards;}
.cube{width:90px;height:90px;position:relative;transform-style:preserve-3d;animation:spin 2s linear infinite;margin-bottom:3rem;}
.cube div{position:absolute;inset:0;border:2px solid #fff;border-radius:10px;background:#0FA3A3B8;}
.cube div:nth-child(1){transform:translateZ(45px)}.cube div:nth-child(2){transform:rotateY(180deg) translateZ(45px);background:#0B3D91B8}
.cube div:nth-child(3){transform:rotateY(90deg) translateZ(45px);background:#2563EBB8}
.cube div:nth-child(4){transform:rotateY(-90deg) translateZ(45px);background:#14B8A6B8}
.cube div:nth-child(5){transform:rotateX(90deg) translateZ(45px);background:#0B3D91B8}
.cube div:nth-child(6){transform:rotateX(-90deg) translateZ(45px)}
.steps span{display:block;text-align:center;font-weight:700;color:#E6EDF7;opacity:.2;animation:step .4s ease forwards;}
.result{border-radius:20px;padding:1.4rem 1.8rem;margin:.4rem 0 1rem;color:#fff;animation:rise .8s cubic-bezier(.2,1.4,.4,1);
 box-shadow:0 18px 34px #0B3D9133;}
.result small{display:block;opacity:.9}.result strong{font-size:2.1rem;}
@keyframes leave2{0%,90%{opacity:1;visibility:visible}100%{opacity:0;visibility:hidden}}
@keyframes stroll{from{transform:translateX(calc(-1 * var(--dw)))}to{transform:translateX(100vw)}}
@keyframes wipe{from{clip-path:inset(-20% calc(100% + var(--dw)) -20% 0)}to{clip-path:inset(-20% 0 -20% 0)}}
@keyframes fadein{to{opacity:1}}
@keyframes sceneout{to{opacity:0;visibility:hidden}}
.splash.walk{animation:leave2 5.8s ease forwards;--dw:min(26vw,190px);--dh:calc(var(--dw) * 1.833);}
.walk .scene{position:absolute;inset:0;animation:sceneout .5s ease 3.55s forwards;}
.walk .doc{position:absolute;left:0;bottom:calc(50% - var(--dh) / 2);width:var(--dw);height:var(--dh);
 animation:stroll 3.8s linear forwards;z-index:2;}
.walk .doc img{width:100%;height:100%;display:block;}
.walk .words{position:absolute;left:0;right:0;top:calc(50% - var(--dh) * .24);display:flex;justify-content:space-around;
 padding:0 4vw;font-size:clamp(1.3rem,4.2vw,3rem);font-weight:800;letter-spacing:.02em;z-index:1;
 animation:wipe 3.8s linear forwards;}
.walk .words span{background:linear-gradient(90deg,#60A5FA,#2DD4BF);-webkit-background-clip:text;background-clip:text;
 color:transparent;}
.walk .ground{position:absolute;left:6vw;right:6vw;top:calc(50% + var(--dh) / 2);height:3px;border-radius:3px;
 background:linear-gradient(90deg,transparent,#0FA3A3,#0B3D91,transparent);opacity:.55;}
.splash.walk .stage{opacity:0;animation:enter 1.9s cubic-bezier(.2,.8,.2,1) 3.4s both;}
.splash.walk .ring{opacity:0;animation:orbit 2.4s linear infinite,fadein .4s ease 3.4s forwards;}
.splash.walk .bar{opacity:0;animation:fadein .3s ease 3.4s forwards;}
.splash.walk .bar i{animation-delay:3.4s;}
@media(prefers-reduced-motion:reduce){*{animation-duration:.01s!important;transition:none!important}.splash{display:none}}
</style>""", unsafe_allow_html=True)


DOCTOR_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 220">
<style>
@keyframes swing{0%,100%{transform:rotate(26deg)}50%{transform:rotate(-26deg)}}
@keyframes swing2{0%,100%{transform:rotate(-26deg)}50%{transform:rotate(26deg)}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
@keyframes held{0%,100%{transform:rotate(-3deg)}50%{transform:rotate(3deg)}}
@keyframes shine{0%,100%{opacity:.25}50%{opacity:1}}
.l,.a{transform-box:fill-box;transform-origin:50% 5%}
.lb{animation:swing .7s ease-in-out infinite}.lf{animation:swing2 .7s ease-in-out infinite}
.ab{animation:swing2 .7s ease-in-out infinite}
.body{animation:bob .35s ease-in-out infinite}
.af{transform-box:fill-box;transform-origin:10% 5%;animation:held .7s ease-in-out infinite}
.sp{animation:shine .7s ease-in-out infinite}
</style>
<ellipse cx="60" cy="214" rx="36" ry="5" fill="#0B2559" opacity=".18"/>
<g class="body">
<g class="a ab"><rect x="54" y="78" width="12" height="50" rx="6" fill="#F4F8FF" stroke="#C9D8EA" stroke-width="2"/>
<circle cx="60" cy="130" r="6" fill="#F2C9A0"/></g>
<g class="l lb"><rect x="50" y="130" width="15" height="74" rx="6" fill="#1E3A6E"/><rect x="48" y="200" width="28" height="11" rx="5.5" fill="#0B2559"/></g>
<g class="l lf"><rect x="50" y="130" width="15" height="74" rx="6" fill="#274C8F"/><rect x="48" y="200" width="28" height="11" rx="5.5" fill="#0B2559"/></g>
<rect x="38" y="62" width="44" height="76" rx="14" fill="#FFFFFF" stroke="#C9D8EA" stroke-width="2"/>
<line x1="60" y1="84" x2="60" y2="138" stroke="#C9D8EA" stroke-width="2"/>
<polygon points="51,62 69,62 60,84" fill="#0FA3A3"/>
<path d="M50 66 Q45 98 60 102 Q75 98 70 66" fill="none" stroke="#0B2559" stroke-width="2.6" stroke-linecap="round"/>
<circle cx="60" cy="104" r="4" fill="#94A3B8" stroke="#0B2559" stroke-width="1.5"/>
<rect x="67" y="112" width="11" height="7" rx="2" fill="#0FA3A3"/>
<rect x="55" y="50" width="10" height="14" fill="#F2C9A0"/>
<circle cx="60" cy="36" r="19" fill="#F2C9A0"/><circle cx="78" cy="39" r="3.4" fill="#F2C9A0"/>
<path d="M40 36 Q40 13 62 14 Q80 15 80 31 Q70 24 58 26 Q48 28 45 42 Z" fill="#2B2118"/>
<circle cx="50" cy="17" r="6" fill="#E5E7EB" stroke="#94A3B8" stroke-width="1.5"/>
<circle cx="69" cy="34" r="2.2" fill="#0B2559"/>
<path d="M64 46 Q70 50 75 45" fill="none" stroke="#8B4A3A" stroke-width="1.8" stroke-linecap="round"/>
<g class="af">
<path d="M62 80 L80 100 L96 88" fill="none" stroke="#C9D8EA" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M62 80 L80 100 L96 88" fill="none" stroke="#FFFFFF" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
<g><rect x="91" y="58" width="17" height="30" rx="4" fill="#CFF0F5" stroke="#0B3D91" stroke-width="1.8"/>
<rect x="92" y="72" width="15" height="15" rx="3" fill="#7DD3E0"/>
<rect x="93" y="50" width="13" height="9" rx="2.5" fill="#0B3D91"/>
<rect x="93" y="64" width="13" height="11" rx="2" fill="#FFFFFF"/>
<path d="M99.5 65.5 q3 3.6 0 6 q-3 -2.4 0 -6z" fill="#E11D48"/>
<circle cx="96" cy="46" r="1.6" fill="#FDE047" class="sp"/><circle cx="108" cy="54" r="1.3" fill="#FDE047" class="sp" style="animation-delay:.25s"/></g>
<circle cx="97" cy="87" r="6.5" fill="#F2C9A0"/></g>
</g></svg>"""


def svg_uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def intro():
    """Opening scene: a doctor walks across holding insulin, words appear behind him, then the logo."""
    if st.session_state.get("intro_done") or st.query_params.get("intro") == "off":
        return
    st.session_state["intro_done"] = True
    st.session_state["intro_playing"] = True
    st.markdown(
        '<div class="overlay splash walk"><div class="scene">'
        '<div class="words"><span>Analyze</span><span>Predict</span><span>Detect</span><span>Report</span></div>'
        f'<div class="doc"><img alt="" src="{svg_uri(DOCTOR_SVG)}"></div><div class="ground"></div></div>'
        '<div class="ring"></div>'
        f'<div class="stage"><img src="{uri(LOGO)}"></div><div class="bar" style="--time:2.2s"><i></i></div></div>',
        unsafe_allow_html=True)


def menu():
    current = st.session_state.setdefault("page", next(iter(PAGES)))
    with st.sidebar:
        st.image(str(LOGO), width="stretch")
        for name, (icon, tip) in PAGES.items():
            if st.button(name, key="nav_" + name, icon=icon, help=tip, width="stretch",
                         type="primary" if name == current else "secondary"):
                st.session_state["page"] = name
                st.rerun()
        st.caption("Academic research prototype. Not a medical diagnosis.")
    if current != "Home":
        st.markdown(f'<div class="pagehead"><b>{current}</b>{PAGES[current][1]}</div>', unsafe_allow_html=True)
    return current


def greeting():
    """Greeting that follows the viewer's own clock. Fades in after the opening animation."""
    wait = 5.6 if st.session_state.pop("intro_playing", False) else 0.1
    components.html("""
<style>
*{box-sizing:border-box}body{margin:0;font-family:"Source Sans Pro",system-ui,sans-serif}
@keyframes up{from{opacity:0;transform:perspective(800px) rotateX(-18deg) translateY(30px)}to{opacity:1;transform:none}}
@keyframes bob{0%,100%{transform:translateY(0) rotate(-4deg)}50%{transform:translateY(-14px) rotate(6deg)}}
@keyframes glow{0%,100%{box-shadow:0 14px 34px #0B3D9140}50%{box-shadow:0 20px 48px #0FA3A366}}
.hero{opacity:0;animation:up .9s cubic-bezier(.2,.9,.3,1) __D__s forwards,glow 5s ease-in-out __G__s infinite;
 border-radius:24px;padding:1.5rem 2rem;color:#fff;display:flex;align-items:center;justify-content:space-between;
 gap:1rem;min-height:150px;background:linear-gradient(115deg,var(--a),var(--b));overflow:hidden;position:relative}
h1{margin:0;font-size:2.2rem}p{margin:.3rem 0 0;opacity:.92}
.icon{font-size:4.6rem;animation:bob 3.5s ease-in-out infinite;filter:drop-shadow(0 8px 10px #0003)}
.clock{text-align:right;font-variant-numeric:tabular-nums}.clock b{font-size:2rem;display:block}
@media(max-width:620px){.clock{display:none}h1{font-size:1.6rem}}
@media(prefers-reduced-motion:reduce){.hero,.icon{animation:none;opacity:1}}
</style>
<div class="hero" id="h"><div style="display:flex;align-items:center;gap:1.2rem"><div class="icon" id="i"></div>
<div><h1 id="g"></h1><p>Welcome to DiaPredict AI. Analyze, predict, improve.</p></div></div>
<div class="clock"><b id="t"></b><span id="d"></span></div></div>
<script>
const slots=[[5,12,"Good morning","☀️","#F59E0B","#0FA3A3"],
 [12,17,"Good afternoon","🌤️","#0B72C8","#0FA3A3"],
 [17,21,"Good evening","🌆","#6D28D9","#0B3D91"],
 [21,29,"Good night","🌙","#1E1B4B","#0B3D91"]];
function tick(){const n=new Date();let h=n.getHours();const hh=h<5?h+24:h;
 const s=slots.find(x=>hh>=x[0]&&hh<x[1]);
 document.getElementById("g").textContent=s[2]+"!";document.getElementById("i").textContent=s[3];
 const r=document.documentElement.style;r.setProperty("--a",s[4]);r.setProperty("--b",s[5]);
 document.getElementById("t").textContent=n.toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",second:"2-digit"});
 document.getElementById("d").textContent=n.toLocaleDateString([], {weekday:"long",day:"numeric",month:"long",year:"numeric"});}
tick();setInterval(tick,1000);
</script>""".replace("__D__", str(wait)).replace("__G__", str(wait + .9)), height=190)


def analysing(signature, key="analysed"):
    """Show the analysing animation once for each new piece of input."""
    if st.session_state.get(key) == signature:
        return
    st.session_state[key] = signature
    steps = ["Reading the data", "Cleaning and preparing", "Running CatBoost", "Running LightGBM", "Building results"]
    spans = "".join(f'<span style="animation-delay:{i * .22}s">✓ {s}</span>' for i, s in enumerate(steps))
    box = st.empty()
    box.markdown(f'<div class="overlay"><div class="cube">{"<div></div>" * 6}</div><div class="steps">{spans}</div>'
                 '<div class="bar" style="--time:1.2s"><i></i></div></div>', unsafe_allow_html=True)
    time.sleep(1.3)
    box.empty()


def speak_button(text):
    """Reads a sentence aloud with the browser's own voice."""
    import json
    components.html("""
<style>button{font:700 15px "Source Sans Pro",system-ui,sans-serif;border:0;border-radius:999px;padding:.6rem 1.2rem;
color:#fff;cursor:pointer;background:linear-gradient(100deg,#0B3D91,#0FA3A3);transition:transform .2s,box-shadow .2s}
button:hover{transform:translateY(-2px) scale(1.03);box-shadow:0 8px 18px #0B3D9140}</style>
<button id="b">🔊 Read result aloud</button>
<script>const t=""" + json.dumps(text) + """;const b=document.getElementById("b");
b.onclick=()=>{if(!("speechSynthesis" in window)){b.textContent="Voice not supported in this browser";return}
if(speechSynthesis.speaking){speechSynthesis.cancel();b.textContent="🔊 Read result aloud";return}
const u=new SpeechSynthesisUtterance(t);u.rate=.95;u.onend=()=>b.textContent="🔊 Read result aloud";
b.textContent="⏹ Stop";speechSynthesis.speak(u)};</script>""", height=52)


def detection_banner(found, probability):
    color = "#B91C1C,#F97316" if found else "#047857,#14B8A6"
    text = "Diabetes likely" if found else "Diabetes not likely"
    st.markdown(f'<div class="result" style="background:linear-gradient(110deg,{color})"><small>CatBoost result</small>'
                f'<strong>{text}</strong><small>Model score {probability:.1%} (not a diagnosis)</small></div>',
                unsafe_allow_html=True)


def result_banner(outcome, probability):
    color = {"No readmission": "#047857,#14B8A6", "Within 30 days": "#B91C1C,#F97316",
             "After 30 days": "#B45309,#F59E0B"}[outcome]
    st.markdown(f'<div class="result" style="background:linear-gradient(110deg,{color})"><small>CatBoost result</small>'
                f'<strong>{outcome}</strong><small>Model score {probability:.1%} (not a calibrated risk)</small></div>',
                unsafe_allow_html=True)


# ---------- 3D charts ----------
def box(x, y, height, color, text):
    """One solid 3D bar."""
    w = .32
    return go.Mesh3d(
        x=[x - w, x + w, x + w, x - w] * 2, y=[y - w, y - w, y + w, y + w] * 2, z=[0] * 4 + [height] * 4,
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2], j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6], color=color, flatshading=True,
        hovertemplate=text + "<extra></extra>", name="")


def bars_3d(title, x_names, y_names, values, z_title, unit=""):
    """values[row][column]: row = y_names, column = x_names."""
    traces = [box(i, j, values[j][i], PALETTE[j % len(PALETTE)],
                  f"{x}<br>{y}: {values[j][i]:,.2f}{unit}".replace(".00", ""))
              for j, y in enumerate(y_names) for i, x in enumerate(x_names)]
    grid = dict(gridcolor="#2F4470", backgroundcolor="#16223A", showbackground=True, zerolinecolor="#2F4470")
    axis = lambda names: dict(title="", tickvals=list(range(len(names))), ticktext=names, **grid)
    fig = go.Figure(traces)
    fig.update_layout(title=title, height=560, margin=dict(t=50, b=0, l=0, r=0), paper_bgcolor="#121B2E", font=dict(color="#E6EDF7"),
                      scene=dict(xaxis=axis(x_names), yaxis=axis(y_names), zaxis=dict(title=z_title, **grid),
                                 aspectmode="manual", aspectratio=dict(x=1.5, y=1.1, z=.9),
                                 camera=dict(eye=dict(x=1.0, y=-2.2, z=1.1), center=dict(x=0, y=0, z=-.15))))
    return fig