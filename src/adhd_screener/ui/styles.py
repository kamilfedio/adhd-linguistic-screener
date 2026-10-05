CSS = """
<style>
:root { --accent: #0E5E6F; --ink: #17212B; --muted: #47525E; --line: #D9DFE5; }

html, body, [data-testid="stApp"] {
  font-family: 'Source Sans 3', system-ui, sans-serif;
  background: #F4F6F8; color: var(--ink);
}
[data-testid="stHeader"], footer, #MainMenu { display: none; }
.block-container { max-width: 1392px; padding: 0 24px 40px; }

.ds-app-header { display:flex; align-items:center; gap:12px; min-height:60px;
  font-size:18px; font-weight:700; }
.ds-title h1 { margin:0; font-size:32px; font-weight:700; letter-spacing:-0.01em;
  padding:0; }
.ds-title p { margin:4px 0 8px; color:var(--muted); max-width:760px; }
.ds-section-head { display:flex; align-items:baseline; justify-content:space-between;
  gap:12px; flex-wrap:wrap; }
.ds-section-head h2 { margin:0; padding:0; font-size:20px; font-weight:700; }
.ds-hint { color:var(--muted); font-size:14px; }
.ds-mono { font-family:'IBM Plex Mono', monospace; font-size:13px; color:var(--muted); }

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

.ds-rule-head { display:flex; gap:12px; align-items:flex-start;
  justify-content:space-between; flex-wrap:wrap; }
.ds-rule-name { display:flex; flex-direction:column; gap:4px; font-size:18px;
  font-weight:700; }
.ds-def { margin:8px 0; color:#2B3743; }
.ds-source { padding:10px 14px; border-radius:8px; background:#F4F6F8; }
.ds-source-label { font-size:12px; font-weight:700; color:var(--muted);
  text-transform:uppercase; letter-spacing:0.04em; }
.ds-source-text { font-style:italic; color:#2B3743; }
.ds-examples-row { display:flex; flex-wrap:wrap; gap:12px; margin:12px 0 8px; }
.ds-examples { flex:1 1 260px; padding:12px 14px; border-radius:10px; }
.ds-examples-pos { background:#EAF5EE; } .ds-examples-neg { background:#EEF1F4; }
.ds-examples-title { font-size:14px; font-weight:700; margin-bottom:6px; }
.ds-examples-pos .ds-examples-title { color:#0B5230; }
.ds-examples-neg .ds-examples-title { color:#2F3A45; }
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
.ds-change { padding:8px 10px; border-radius:8px; }
.ds-change-add { background:#E4F3EA; }
.ds-change-del { background:#FBE9E9; }
.ds-change-del .ds-example { text-decoration:line-through; }
.ds-after { padding:8px 10px; border-radius:8px; background:#E4F3EA; }
.ds-activate-title { font-weight:700; font-size:17px; }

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
button:focus-visible, textarea:focus-visible { outline:3px solid #7FB3BF;
  outline-offset:2px; }
</style>
"""
