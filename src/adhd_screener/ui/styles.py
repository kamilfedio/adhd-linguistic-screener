CSS = """
<style>
:root { --accent: #0E5E6F; --green: #5A9E3A; --ink: #17212B; --muted: #47525E;
  --line: #D9DFE5; }

html, body, [data-testid="stApp"] {
  font-family: 'Source Sans 3', system-ui, sans-serif;
  background: #F4F6F8; color: var(--ink);
}
[data-testid="stHeader"], footer, #MainMenu { display: none; }
.block-container { max-width: 1392px; padding: 0 24px 40px; }

.ds-app-header { display:flex; align-items:center; justify-content:center; gap:12px;
  min-height:60px; font-size:18px; font-weight:700; }
.ds-title h1 { margin:0; font-size:32px; font-weight:700; letter-spacing:-0.01em;
  padding:0; }
.ds-title p { margin:4px 0 8px; color:var(--muted); max-width:760px; }
.ds-section-head { display:flex; align-items:baseline; justify-content:space-between;
  gap:12px; flex-wrap:wrap; }
.ds-section-head h2 { margin:0; padding:0; font-size:20px; font-weight:700; }
.ds-hint { color:var(--muted); font-size:14px; }
.ds-mono { font-family:'IBM Plex Mono', monospace; font-size:13px; color:var(--muted); }

[data-testid="stTabs"] [role="tablist"] { justify-content:center; }
[data-testid="stTabs"] button[role="tab"] { min-height:44px; font-size:16px;
  font-weight:500; color:var(--muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--accent);
  font-weight:600; }

div[data-testid="stVerticalBlockBorderWrapper"] { background:#FFFFFF;
  border-color:var(--line); border-radius:12px; }

.ds-chip { display:inline-flex; align-items:center; padding:5px 12px;
  border-radius:999px; font-size:14px; font-weight:600; white-space:nowrap; }
.ds-badge { padding:2px 8px; border-radius:6px; font-size:13px; font-weight:600;
  background:#E9ECEF; color:#2F3A45; }
.ds-file { display:flex; align-items:center; gap:12px; padding:12px 14px;
  border:1px solid var(--line); border-radius:10px; margin-bottom:8px; }
.ds-file-main { flex:1; min-width:0; }
.ds-file-name { font-weight:600; overflow-wrap:anywhere; }

.ds-card-head { display:flex; gap:12px; align-items:flex-start;
  justify-content:space-between; flex-wrap:wrap; }
.ds-card-name { display:flex; flex-direction:column; gap:4px; font-size:18px;
  font-weight:700; }
.ds-facts { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 4px; }
.ds-fact { padding:2px 10px; border-radius:999px; font-size:13px; font-weight:600;
  background:#E9F3F5; color:#0B4A58; }
.ds-def { margin:8px 0; color:#2B3743; }
.ds-source { padding:10px 14px; border-radius:8px; background:#F4F6F8; }
.ds-source-label { font-size:12px; font-weight:700; color:var(--muted);
  text-transform:uppercase; letter-spacing:0.04em; }
.ds-source-text { font-style:italic; color:#2B3743; }
.ds-example { font-size:15px; font-style:italic; margin-top:6px; }

.ds-selected { font-size:14px; font-weight:600; padding:3px 8px; border-radius:6px;
  background:#E9F3F5; color:#0B4A58; }
.ds-bubble { max-width:92%; padding:10px 14px; margin:8px 0; white-space:pre-wrap; }
.ds-bubble-user { margin-left:auto; border-radius:14px 14px 4px 14px;
  background:#DDEBEE; color:#0E2A32; }
.ds-bubble-bot { border-radius:14px 14px 14px 4px; background:#FFFFFF;
  border:1px solid var(--line); }
.ds-proposal { border:1px solid #A9B6C1; border-radius:12px; padding:14px;
  margin:4px 0 8px; display:flex; flex-direction:column; gap:10px; font-size:14px; }
.ds-before { padding:8px 10px; border-radius:8px; background:#F1F3F5;
  color:var(--muted); }
.ds-before div { text-decoration:line-through; }
.ds-after { padding:8px 10px; border-radius:8px; background:#E4F3EA; }
[data-testid="stMetricValue"] { font-size:22px; line-height:1.2; }
[data-testid="stMetricLabel"] p { font-size:12px; }
.ds-activate-title { font-weight:700; font-size:17px; }

/* On narrow screens the filter pills wrap instead of scrolling sideways. */
@media (max-width: 1100px) {
  .st-key-filter_pills [data-testid="stButtonGroup"] > div { flex-wrap:wrap;
    overflow:visible; gap:8px; }
}

/* Buttons: primary = filled accent, secondary = outlined */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-primaryFormSubmit"] {
  min-height:44px; border-radius:8px; font-weight:600; font-size:15px;
}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background:var(--accent); border:1px solid var(--accent); color:#FFFFFF;
}
[data-testid="stBaseButton-secondary"] { background:#FFFFFF; color:var(--ink);
  border:1px solid #A9B6C1; }
button:disabled { opacity:0.45; cursor:not-allowed; }
[data-testid="stCaptionContainer"] { color:var(--muted); font-size:14px; }
button:focus-visible, textarea:focus-visible, input:focus-visible,
[role="tab"]:focus-visible, summary:focus-visible { outline:3px solid #7FB3BF;
  outline-offset:2px; }

/* Login: a centred introduction above a narrow form. */
.st-key-intro [data-testid="stElementContainer"] { width:100%; }
.ds-hero { width:100%; text-align:center; padding:56px 0 8px; }
.ds-hero h1.ds-hero-title { margin:0 auto 20px; padding:0; max-width:760px;
  font-size:40px; font-weight:800; letter-spacing:-0.02em; line-height:1.15; }
.ds-hero p.ds-hero-text { margin:0 auto; max-width:820px; font-size:20px;
  font-weight:300; line-height:1.8; color:var(--ink); }
.ds-hero-mark { text-decoration:underline; text-decoration-color:var(--green);
  text-decoration-thickness:3px; text-underline-offset:5px; font-weight:400; }
.st-key-howto { max-width:820px; margin:8px auto 0; }
.st-key-howto details, .st-key-howto [data-testid="stExpander"] { border:0;
  background:transparent; }
.st-key-howto summary { background:transparent; justify-content:center;
  font-weight:700; font-size:15px; color:var(--ink); }
.st-key-howto summary svg { color:var(--green); }
.st-key-login_box { max-width:420px; margin:24px auto 56px; padding:24px 28px;
  background:#FFFFFF; border:1px solid var(--line); border-radius:14px; }
.st-key-login_box h3 { padding-top:0; }
@media (max-width: 700px) {
  .ds-hero { padding-top:32px; }
  .ds-hero h1.ds-hero-title { font-size:30px; }
  .ds-hero p.ds-hero-text { font-size:18px; }
}

/* Shared by every page after login: same rhythm and cards as the login screen. */
.ds-page-head { text-align:center; padding:24px 0 8px; }
.ds-page-head h2.ds-page-title { margin:0 auto 12px; padding:0; max-width:760px;
  font-size:30px; font-weight:800; letter-spacing:-0.02em; line-height:1.2; }
.ds-page-head p.ds-page-text { margin:0 auto; max-width:760px; font-size:18px;
  font-weight:300; line-height:1.7; color:var(--ink); }
.ds-lead { text-align:center; max-width:760px; margin:0 auto 16px;
  font-size:16px; font-weight:300; line-height:1.7; color:var(--ink); }
.ds-panel-title { text-align:center; margin:8px 0 0; font-size:20px;
  font-weight:700; letter-spacing:-0.01em; }
.st-key-panel_metrics { justify-content:center; }
.block-container [data-testid="stCaptionContainer"] { text-align:center; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { text-align:left; }
.ds-title { text-align:center; padding:8px 0; }
.ds-title h1 { font-size:24px; font-weight:800; letter-spacing:-0.02em; }
.ds-title p { margin:8px auto 0; font-size:16px; font-weight:300; line-height:1.7;
  color:var(--ink); }
.ds-empty { padding:32px; text-align:center; background:#FFFFFF; color:var(--muted);
  border:1px dashed #A9B6C1; border-radius:14px; font-size:15px; }
.block-container h3 { font-size:20px; font-weight:700; letter-spacing:-0.01em;
  padding-top:24px; }
[data-testid="stMetric"] { background:#FFFFFF; border:1px solid var(--line);
  border-radius:14px; padding:12px 16px; }
[data-testid="stExpander"] { background:#FFFFFF; border:1px solid var(--line);
  border-radius:14px; }
[data-testid="stExpander"] summary { font-weight:600; }
[data-testid="stForm"] { background:#FFFFFF; border:1px solid var(--line);
  border-radius:14px; padding:24px 28px; }
.st-key-login_box [data-testid="stForm"] { border:0; padding:0; }
[data-testid="stAlert"] { border-radius:14px; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:14px; }
.st-key-howto [data-testid="stExpander"] { border:0; background:transparent; }
.block-container { padding-top:8px; }
@media (max-width: 700px) {
  .ds-page-head h2.ds-page-title { font-size:26px; }
  .ds-page-head p.ds-page-text { font-size:16px; }
  [data-testid="stForm"] { padding:16px; }
  .st-key-panel_metrics [data-testid="stMetric"] { width:100%; }
  .st-key-panel_metrics > [data-testid="stElementContainer"] { flex:1 1 calc(50% - 8px);
    min-width:140px; }
}
</style>
"""
