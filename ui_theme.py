"""Look and feel only: CSS plus small HTML builders. No business logic, database or API calls here."""
from html import escape

CSS = """
<style>
.stApp{--accent:#12808A;--accent-dark:#0C636B;--soft:#E4F3F4;--blue:#2274C6;--green:#1B9566;--gold:#B8923F;
  --navy:#1D2838;--ink:#1F2937;--muted:#64748B;--line:#E2E8F0;--card:#FFFFFF;
  background:#F4F7FA;color:var(--ink);}
.stApp:has(.st-key-panel_admin){--accent:#2274C6;--accent-dark:#185A9C;--soft:#E8F1FB;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stMainBlockContainer"],.block-container{max-width:860px;padding:3.2rem 1.25rem 7rem!important;}
.stApp:has(.st-key-panel_admin) .block-container,.stApp:has(.st-key-panel_staff) .block-container{max-width:1240px;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:var(--ink);letter-spacing:-.01em;}
.stApp h4{font-size:1.08rem;margin-top:.6rem;}

/* app bar */
.gl-bar{display:flex;align-items:center;gap:.8rem;padding:.85rem 1.1rem;border-radius:16px;color:#fff;
  background:linear-gradient(120deg,var(--accent-dark),var(--accent));box-shadow:0 8px 22px rgba(15,60,80,.16);}
.gl-bar .gl-mark{width:44px;height:44px;flex:none;border-radius:50%;display:grid;place-items:center;
  background:#fff;color:var(--gold);font:700 1.35rem Georgia,serif;}
.gl-bar b{display:block;font-size:1.12rem;line-height:1.25;color:#fff;}
.gl-bar span{display:block;font-size:.83rem;line-height:1.35;color:rgba(255,255,255,.88);}

/* sidebar: light for customer and staff, navy with gold for admin */
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line);}
.gl-brand{font:700 1.45rem Georgia,"Times New Roman",serif;color:var(--gold);line-height:1.1;}
.gl-brand small{display:block;font:500 .8rem system-ui,sans-serif;color:var(--muted);margin-top:.2rem;}
[data-testid="stSidebar"] .stButton>button{justify-content:flex-start;text-align:left;font-size:.86rem;}
.stApp:has(.st-key-panel_admin) [data-testid="stSidebar"]{background:var(--navy);border-color:var(--navy);}
.stApp:has(.st-key-panel_admin) [data-testid="stSidebar"] :is(p,label,h2,h3,summary,span,small){color:#E8EDF4;}
.stApp:has(.st-key-panel_admin) [data-testid="stSidebar"] .stButton button{background:transparent;border-color:#3A475C;color:#E8EDF4;}
.stApp:has(.st-key-panel_admin) [data-testid="stSidebar"] [data-testid="stExpander"] details{background:#253247;border-color:#3A475C;}
.stApp:has(.st-key-panel_admin) [data-testid="stSidebar"] summary:hover{background:#2F3E56;}

/* cards */
[data-testid="stExpander"] details{background:var(--card);border:1px solid var(--line);border-radius:14px;}
[data-testid="stForm"]{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1.1rem;
  box-shadow:0 4px 16px rgba(30,50,80,.06);}
[data-testid="stExpander"] [data-testid="stForm"]{box-shadow:none;border:0;padding:0;}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-top:3px solid var(--accent);
  border-radius:14px;padding:.8rem 1rem;box-shadow:0 4px 14px rgba(30,50,80,.06);}
[data-testid="stMetricLabel"]{color:var(--muted);}
[data-testid="stMetricValue"]{color:var(--accent-dark);font-size:1.55rem;font-weight:700;}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;}
[data-testid="stAlert"]>div{border-radius:14px;}
[data-testid="stFileUploaderDropzone"]{background:var(--soft);border:2px dashed var(--accent);border-radius:14px;}

/* fields */
.stApp [data-baseweb="input"],.stApp [data-baseweb="textarea"],.stApp [data-baseweb="select"]>div{background:#fff;border-radius:10px;}
.stApp [data-testid="stTextInputRootElement"],.stApp [data-testid="stNumberInputContainer"]{border:1px solid #CBD5E1;border-radius:10px;}

/* buttons */
.stApp :is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"]) button{min-height:44px;border-radius:10px;
  background:#fff;border:1px solid #CBD5E1;color:var(--ink);font-weight:600;}
.stApp :is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"]) button:hover{border-color:var(--accent);color:var(--accent-dark);}
.stApp button[kind^="primary"]{background:var(--accent)!important;border-color:var(--accent)!important;color:#fff!important;}
.stApp button[kind^="primary"] *{color:#fff!important;}
.stApp button[kind^="primary"]:hover{background:var(--accent-dark)!important;}
.stApp :is(.st-key-panel_admin,.st-key-panel_staff) button[kind^="primary"]{background:var(--green)!important;border-color:var(--green)!important;}
.stApp :is(.st-key-panel_admin,.st-key-panel_staff) :is(.st-key-login_admin,.st-key-login_staff) button[kind^="primary"]{background:#12808A!important;border-color:#12808A!important;}
.stApp :is(.st-key-login_admin,.st-key-login_staff) [data-testid="stCaptionContainer"] *{color:#B6C2D2;}
.stApp .st-key-deals_area button[kind^="primary"]{background:var(--gold)!important;border-color:var(--gold)!important;}
.stApp :is(.st-key-acc_del_btn,.st-key-del_old_btn) button{color:#B42318;border-color:#F3B4AE;}
.stApp button:disabled{opacity:.45;}
.stApp :is(button,input,textarea,summary,[role="tab"]):focus-visible{outline:3px solid var(--gold);outline-offset:2px;}

/* panel navigation: the existing tabs, drawn as a menu */
.stApp [data-testid="stTabs"] [role="tablist"]{gap:.35rem;overflow-x:auto;border:0;padding-bottom:.4rem;}
.stApp [data-testid="stTabs"] [role="tab"]{flex:none;height:44px;padding:0 .9rem;border-radius:10px;background:#fff;border:1px solid var(--line);}
.stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"]{background:var(--accent);border-color:var(--accent);}
.stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"] *{color:#fff;}
.stApp [data-testid="stTabs"] :is([data-baseweb="tab-highlight"],[data-baseweb="tab-border"]){display:none;}
@media (min-width:1100px){
  .stApp :is(.st-key-panel_admin,.st-key-panel_staff) [data-testid="stTabs"]{position:relative;padding-left:236px;min-height:440px;}
  .stApp :is(.st-key-panel_admin,.st-key-panel_staff) [data-testid="stTabs"] *:has(>[role="tablist"]){position:static!important;overflow:visible!important;}
  .stApp :is(.st-key-panel_admin,.st-key-panel_staff) [data-testid="stTabs"] [role="tablist"]{position:absolute;left:0;top:0;width:214px;
    flex-direction:column;align-items:stretch;background:#fff;border:1px solid var(--line);border-radius:16px;padding:.6rem;}
  .stApp :is(.st-key-panel_admin,.st-key-panel_staff) [data-testid="stTabs"] [role="tab"]{justify-content:flex-start;border-color:transparent;}
  .stApp :is(.st-key-panel_admin,.st-key-panel_staff) [data-testid="stTabs"] [role="tab"][aria-selected="true"]{background:var(--accent);}
}

/* sign-in cards */
.stApp :is(.st-key-login_admin,.st-key-login_staff){max-width:440px;margin:1.2rem auto;padding:1.6rem;border-radius:20px;
  background:#141C28;box-shadow:0 18px 40px rgba(10,20,35,.28);}
.stApp :is(.st-key-login_admin,.st-key-login_staff) :is(label,p,h3){color:#F1F5F9;}
.stApp :is(.st-key-login_admin,.st-key-login_staff) h3{text-align:center;font-family:Georgia,serif;}

/* chat */
[data-testid="stChatMessage"]{background:#fff;border:1px solid var(--line);border-radius:6px 18px 18px 18px;padding:.85rem 1rem;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){background:var(--soft);border-color:transparent;
  border-radius:18px 6px 18px 18px;flex-direction:row-reverse;}
[data-testid="stBottom"]>div{background:#F4F7FA;}
[data-testid="stChatInput"]{border-radius:999px;background:#fff;}

/* offers */
.gl-offer{border:1px solid #E6D3A3;border-radius:18px;padding:1.1rem 1.2rem;background:linear-gradient(135deg,#FFFDF7,#F8EFD9);text-align:center;}
.gl-offer b{display:block;font:700 1.3rem Georgia,serif;color:#6F551C;}
.gl-offer p{margin:.45rem 0;color:#4B4330;font-size:.92rem;white-space:pre-line;}
.gl-offer small{color:#8A7440;}

/* daily calculation chart */
.gl-chart{background:#fff;border:1px solid var(--line);border-radius:14px;padding:.9rem 1rem;}
.gl-row{display:grid;grid-template-columns:8.5rem 1fr auto;gap:.7rem;align-items:center;padding:.3rem 0;font-size:.88rem;}
.gl-track{height:10px;background:#EEF2F6;border-radius:9px;overflow:hidden;}
.gl-fill{display:block;height:100%;border-radius:9px;}

@media (max-width:1099px){[data-testid="stMetricValue"]{font-size:1.15rem;}}

/* phones and small tablets */
@media (max-width:640px){
  [data-testid="stMainBlockContainer"],.block-container{padding:3.2rem .75rem 7rem!important;}
  .stApp input,.stApp textarea{font-size:16px!important;}  /* stops iPhone zooming on focus */
  .stApp [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stColumn"]{min-width:calc(50% - .5rem)!important;flex:1 1 calc(50% - .5rem)!important;}
  [data-testid="stMetricValue"]{font-size:1.2rem;}
  .gl-row{grid-template-columns:6.5rem 1fr auto;}
}
@media (prefers-reduced-motion:reduce){.stApp *{transition:none!important;animation-duration:.01ms!important;}}
</style>
"""


def _one_line(html: str) -> str:
    """Keeps st.markdown from treating any of the text as Markdown or LaTeX."""
    for ch in "$*_`[]~:":
        html = html.replace(ch, f"&#{ord(ch)};")
    return html.replace("\r", "").replace("\n", "&#10;")


def app_bar(title: str, subtitle: str) -> str:
    return ('<div class="gl-bar"><div class="gl-mark">G</div><div>'
            f'<b>{_one_line(escape(title))}</b><span>{_one_line(escape(subtitle))}</span></div></div>')


BRAND = '<div class="gl-brand">Glossips<small>Beauty Bar</small></div>'


def offer_card(title: str, details: str, valid_till: str = "") -> str:
    till = f"<small>Valid till {escape(valid_till)}</small>" if valid_till else ""
    short = details if len(details) <= 220 else details[:217].rstrip() + "..."
    return ('<div class="gl-offer">'
            f'<b>{_one_line(escape(title))}</b><p>{_one_line(escape(short))}</p>{_one_line(till)}</div>')


def money_bars(rows: list) -> str:
    """rows = [(label, value, shown_text, colour)]."""
    top = max([abs(v) for _, v, _, _ in rows] + [1])
    body = "".join(
        f'<div class="gl-row"><span>{escape(label)}</span><span class="gl-track">'
        f'<span class="gl-fill" style="width:{abs(v) / top * 100:.1f}%;background:{colour}"></span></span>'
        f'<b>{escape(text)}</b></div>'
        for label, v, text, colour in rows)
    return f'<div class="gl-chart">{body}</div>'
