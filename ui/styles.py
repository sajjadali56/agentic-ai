"""Global design system for the Streamlit hub.

All colours, fonts and radii live in the CSS variables at the top of
``_CSS``. Components in ``ui/components.py`` only use the class names
defined here, so restyling the whole app means editing this file only.
"""

import streamlit as st

_FONTS = (
    "https://fonts.googleapis.com/css2?"
    "family=Fraunces:opsz,wght@9..144,500;9..144,700"
    "&family=Inter:wght@400;500;600;700"
    "&family=JetBrains+Mono:wght@400;600&display=swap"
)

_CSS = f"""
<style>
@import url('{_FONTS}');

:root {{
  --ink: #14161c;
  --ink-2: #2a2e38;
  --muted: #6b7180;
  --line: #e6e2d9;
  --paper: #f7f5f0;
  --card: #ffffff;
  --ember: #e0673a;
  --ember-soft: #fdeee6;
  --teal: #16877c;
  --teal-soft: #e3f4f1;
  --violet: #6552d0;
  --violet-soft: #eeebfc;
  --amber: #b7791f;
  --amber-soft: #fdf3e1;
  --radius: 16px;
  --shadow: 0 1px 2px rgba(20,22,28,.04), 0 8px 24px rgba(20,22,28,.06);
  --shadow-hover: 0 2px 4px rgba(20,22,28,.06), 0 16px 40px rgba(20,22,28,.10);
  --display: 'Fraunces', Georgia, serif;
  --body: 'Inter', system-ui, sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, monospace;
}}

/* ---------- App shell ---------- */
.stApp {{ background: var(--paper); color: var(--ink); font-family: var(--body); }}
.block-container {{ max-width: 1240px; padding-top: 2rem; padding-bottom: 4rem; }}
h1, h2, h3 {{ font-family: var(--display) !important; color: var(--ink); letter-spacing: -.01em; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #14161c 0%, #1d2029 100%);
  border-right: 1px solid #262a35;
}}
section[data-testid="stSidebar"] * {{ color: #e9eaee; }}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] small {{ color: #9aa0ad !important; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{ border-radius: 10px; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{
  background: rgba(224,103,58,.16);
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{ border-color: #2c303b; }}
section[data-testid="stSidebar"] hr {{ border-color: #2c303b; }}

/* ---------- Control panel: a page's inputs, docked onto the hero ---------- */
div[class*="st-key-panel-"] {{
  position: relative; z-index: 2; width: auto; margin: -78px 28px 14px; padding: 22px 24px 16px; gap: .85rem;
  background: var(--card); border: 1px solid var(--line); border-radius: 20px; box-shadow: var(--shadow-hover);
}}
div[class*="st-key-panel-"]::before {{
  content: ""; position: absolute; left: 24px; right: 24px; top: -1px; height: 3px; border-radius: 0 0 4px 4px;
  background: linear-gradient(90deg, var(--ember), var(--violet));
}}
div[class*="st-key-panel-"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
div[class*="st-key-panel-"] [data-testid="stColumn"] [data-testid="stVerticalBlock"] {{ gap: .45rem; }}
div[class*="st-key-panel-"] [data-testid="stTextInput"] input {{ font-size: 17px; }}
.field-label {{
  font-size: 11px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--muted);
}}
.status-strip {{
  display:flex; flex-wrap:wrap; gap: 6px 22px; padding-top: 12px; border-top: 1px solid var(--line);
  font: 12.5px var(--mono); color: var(--muted);
}}
.status-strip b {{ color: var(--ink); font-weight: 600; }}
@media (max-width: 760px) {{ div[class*="st-key-panel-"] {{ margin-left: 0; margin-right: 0; padding: 18px 16px 14px; }} }}
.timeline {{ border-left: 2px solid var(--line); margin-left: 4px; padding-left: 12px; }}
.timeline div {{ font: 12px var(--mono); color: var(--ink-2); padding: 3px 0; }}
.callout {{
  border-radius: 12px; padding: 12px 14px; margin: 10px 0;
  background: var(--ember-soft); border: 1px solid rgba(224,103,58,.45);
}}
.callout b {{ color: #a8471f; }}
.callout div {{ font-size: 13px; margin-top: 4px; }}

/* ---------- Hero / page header ---------- */
.hero {{
  position: relative; overflow: hidden; border-radius: 24px; padding: 34px 36px;
  background:
    radial-gradient(900px 300px at 95% -20%, rgba(224,103,58,.35), transparent 60%),
    radial-gradient(700px 300px at -10% 120%, rgba(101,82,208,.30), transparent 60%),
    var(--ink);
  color: #fff; margin-bottom: 26px; box-shadow: var(--shadow);
}}
.hero .eyebrow {{
  font: 600 12px var(--mono); letter-spacing: .14em; text-transform: uppercase; color: #f4a37f;
}}
.hero.docked {{ padding-bottom: 104px; margin-bottom: 0; }}
.hero h1 {{ color:#fff !important; font: 700 44px/1.05 var(--display) !important; margin: 10px 0 10px; padding:0; }}
.hero p {{ color: #c9ccd6; font-size: 16px; max-width: 720px; margin: 0; }}
.hero .chips {{ margin-top: 18px; display:flex; flex-wrap:wrap; gap:8px; }}
.hero .chips span {{
  font: 500 12px var(--mono); color:#e9eaee; padding:5px 10px; border-radius:999px;
  background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.14);
}}

.section-title {{ display:flex; align-items:baseline; justify-content:space-between; margin: 28px 0 14px; }}
.section-title h2 {{ font: 700 26px var(--display) !important; margin:0; padding:0; }}
.section-title > span {{ color: var(--muted); font-size: 13px; }}   /* not the span Streamlit puts inside h2 */

/* ---------- Pills ---------- */
.pill {{
  display:inline-block; white-space: nowrap; font: 700 10.5px var(--body); letter-spacing:.08em; text-transform:uppercase;
  padding: 4px 9px; border-radius: 999px; background: var(--ember-soft); color: #a8471f;
}}
.pill.live {{ background: var(--teal-soft); color: var(--teal); }}
.pill.beta {{ background: var(--amber-soft); color: var(--amber); }}
.pill.planned {{ background: var(--violet-soft); color: var(--violet); }}
.pill.tag {{ background: #f0eee8; color: var(--ink-2); font-weight:600; text-transform:none; letter-spacing:0; }}

/* ---------- Stat tiles ---------- */
.stats {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 4px 0 18px; }}
.stat {{
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 16px 18px; box-shadow: var(--shadow);
}}
.stat .label {{ font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing:.06em; }}
.stat .value {{ font: 700 30px var(--display); color: var(--ink); margin-top: 4px; line-height:1.1; }}
.stat .hint {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}

/* ---------- Module cards (home) ---------- */
div[class*="st-key-modcard-"] {{
  background: var(--card); border: 1px solid var(--line); border-radius: 20px;
  padding: 22px 22px 18px; box-shadow: var(--shadow); min-height: 330px; gap: .55rem;
  transition: transform .18s ease, box-shadow .18s ease;
}}
div[class*="st-key-modcard-"]:hover {{ transform: translateY(-3px); box-shadow: var(--shadow-hover); }}
div[class*="st-key-modcard-"] > div:last-child {{ margin-top: auto; }}   /* button sticks to the bottom */
.modcard-top {{ display:flex; justify-content:space-between; align-items:flex-start; }}
.modcard-top .icon {{
  width:46px; height:46px; border-radius:14px; display:grid; place-items:center; font-size:24px;
  background: var(--ember-soft);
}}
div[class*="st-key-modcard-"] [data-testid="stPageLink"] a {{ padding: 0; background: transparent !important; }}
div[class*="st-key-modcard-"] [data-testid="stPageLink"] p {{
  font: 700 23px var(--display) !important; color: var(--ink) !important; transition: color .15s ease;
}}
div[class*="st-key-modcard-"] [data-testid="stPageLink"] a:hover p {{ color: var(--ember) !important; }}
.modcard-summary {{ color: var(--muted); font-size: 14px; line-height:1.5; margin:0 0 4px; }}
div[class*="st-key-modcard-"] .tags {{ display:flex; flex-wrap:wrap; gap:6px; }}

/* ---------- Model cards & found-by matrix ---------- */
.model-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; }}
.model-card {{
  background: var(--card); border: 1px solid var(--line); border-top: 4px solid var(--ember);
  border-radius: var(--radius); padding: 16px 18px; box-shadow: var(--shadow); margin-bottom: 12px;
}}
.model-card.planned {{ border-top-color: var(--violet); }}
.model-card.beta {{ border-top-color: var(--amber); }}
.model-card.live {{ border-top-color: var(--teal); }}
.model-card .mc-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }}
.model-card h4 {{ font: 700 20px var(--display); margin:0; padding:0; color: var(--ink); }}
.model-card p {{ color: #4a505d; font-size: 13.5px; line-height: 1.5; margin: 10px 0; }}
.model-card .mc-row {{ font-size: 13px; color: var(--ink-2); margin: 3px 0; display:flex; gap:8px; }}
.model-card .mc-row b {{ color: var(--teal); min-width: 10px; }}
.model-card .mc-row.minus b {{ color: #c0392b; }}
.model-card .mc-foot {{ font: 11.5px var(--mono); color: var(--muted); margin-top: 10px; }}
.matrix-wrap {{ overflow-x:auto; background: var(--card); border:1px solid var(--line); border-radius: var(--radius);
  box-shadow: var(--shadow); }}
table.matrix {{ width:100%; border-collapse: collapse; font-size: 13.5px; }}
table.matrix th {{ text-align:center; font: 700 11px var(--body); letter-spacing:.08em; text-transform:uppercase;
  color: var(--muted); padding: 12px 10px; border-bottom: 1px solid var(--line); background: #fbfaf7; }}
table.matrix th:first-child {{ text-align:left; padding-left: 16px; }}
table.matrix td {{ padding: 10px; border-bottom: 1px solid #f0ede6; text-align:center; }}
table.matrix tr:last-child td {{ border-bottom: 0; }}
table.matrix td.title {{ text-align:left; padding-left: 16px; }}
table.matrix td.title a {{ color: var(--ink); font-weight: 600; text-decoration:none; }}
table.matrix td.title a:hover {{ color: var(--ember); }}
table.matrix td.title span {{ display:block; color: var(--muted); font-size: 12px; margin-top: 2px; }}
table.matrix td.hit {{ font: 700 13px var(--mono); color: var(--teal); background: var(--teal-soft); }}
table.matrix td.miss {{ color: #c9c4b8; }}
table.matrix td.count {{ font: 600 12.5px var(--mono); color: var(--ink-2); }}

/* ---------- Article grid ---------- */
.article-grid {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; }}
.article {{
  display:flex; flex-direction:column; background: var(--card); border:1px solid var(--line);
  border-radius: var(--radius); padding: 18px 20px; box-shadow: var(--shadow);
  transition: transform .18s ease, box-shadow .18s ease;
}}
.article:hover {{ transform: translateY(-2px); box-shadow: var(--shadow-hover); }}
.article.lead {{ grid-column: 1 / -1; padding: 26px 28px; border-left: 4px solid var(--ember); }}
.article .meta {{ display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom: 10px; }}
.article .date {{ font: 11.5px var(--mono); color: var(--muted); }}
.article h4 {{ font: 700 21px/1.2 var(--display); color: var(--ink); margin: 0 0 8px; padding:0; }}
.article.lead h4 {{ font-size: 30px; }}
.article .summary {{ color: #4a505d; font-size: 14px; line-height: 1.55; margin: 0 0 14px; flex: 1; }}
.article a.read {{
  align-self:flex-start; font-weight:600; font-size: 13.5px; color: var(--ember) !important;
  text-decoration: none; border-bottom: 1.5px solid transparent;
}}
.article a.read:hover {{ border-bottom-color: var(--ember); }}

/* ---------- Search results ---------- */
.result-list {{ display:grid; gap: 14px; }}
.article.result .tags {{ display:flex; flex-wrap:wrap; gap:6px; margin: 0 0 12px; }}
.cite {{ font: 700 13px var(--mono); color: var(--violet); margin-right: 8px; }}
.article.result .meta {{ justify-content:flex-start; flex-wrap:wrap; }}
.article.result .meta .date {{ margin-left:auto; }}
.pill-row {{ display:flex; flex-wrap:wrap; gap:6px; margin: 2px 0 14px; }}
.col-head {{ font: 700 13px var(--mono); letter-spacing:.1em; text-transform:uppercase; color: var(--violet);
  border-bottom: 2px solid var(--violet-soft); padding-bottom: 6px; margin: 6px 0 12px; }}
mark {{ background: #ffe3b8; color: var(--ink); padding: 0 2px; border-radius: 3px; }}
.score {{ display:flex; align-items:center; gap:10px; margin: 0 0 10px; }}
.score .bar {{ flex:1; height:6px; border-radius:999px; background:#efece5; overflow:hidden; }}
.score .bar span {{ display:block; height:100%; border-radius:999px;
  background: linear-gradient(90deg, var(--violet), var(--ember)); }}
.score b {{ font: 600 12px var(--mono); color: var(--ink-2); min-width: 42px; text-align:right; }}
blockquote.answer {{
  margin: 0 0 8px; padding: 20px 24px; border-radius: var(--radius); background: var(--card);
  border: 1px solid var(--line); border-left: 4px solid var(--violet); box-shadow: var(--shadow);
  font: 500 18px/1.55 var(--display); color: var(--ink);
}}
blockquote.answer footer {{ font: 500 12.5px var(--mono); color: var(--muted); margin-top: 10px; }}

/* ---------- Empty / roadmap ---------- */
.empty {{
  text-align:center; padding: 56px 24px; border: 1.5px dashed #d8d3c7; border-radius: 20px;
  background: rgba(255,255,255,.5);
}}
.empty .big {{ font-size: 40px; }}
.empty h3 {{ font: 700 24px var(--display) !important; margin: 8px 0 6px; }}
.empty p {{ color: var(--muted); max-width: 520px; margin: 0 auto; }}
.steps {{ counter-reset: step; display:grid; gap: 12px; }}
.step {{
  position: relative; background: var(--card); border:1px solid var(--line); border-radius: 14px;
  padding: 14px 16px 14px 58px; box-shadow: var(--shadow);
}}
.step::before {{
  counter-increment: step; content: counter(step); position:absolute; left:16px; top:14px;
  width:28px; height:28px; border-radius:8px; display:grid; place-items:center;
  background: var(--violet-soft); color: var(--violet); font: 700 13px var(--mono);
}}
.step b {{ display:block; color: var(--ink); }}
.step span {{ color: var(--muted); font-size: 13.5px; }}

/* ---------- Native widget polish ---------- */
[data-testid="stTextInput"] input {{ background: #fff; border-radius: 12px; }}
[data-baseweb="tab-list"] {{ gap: 6px; flex-wrap: wrap; }}
[data-baseweb="tab"] {{ font-weight: 600; color: var(--muted); }}
[data-baseweb="tab"][aria-selected="true"] {{ color: var(--ink); }}
[data-baseweb="tab-highlight"] {{ background: var(--ember) !important; }}
.stButton button, .stLinkButton a, [data-testid="stPageLink"] a {{ border-radius: 12px; font-weight: 600; }}
code {{ font-family: var(--mono) !important; }}
</style>
"""


def apply_styles() -> None:
    """Inject the global stylesheet. Call once per run, from app.py."""
    st.markdown(_CSS, unsafe_allow_html=True)
