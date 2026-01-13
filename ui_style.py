# ui_style.py
import streamlit as st

CSS = r"""
/* === UI_STYLE: Light Monochrome Minimalist Theme === */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

:root{
  --bg: #f6f7f9;
  --card: #ffffff;
  --text: #1f2933;
  --muted: #6b7280;
  --border: #e5e7eb;
  --accent: #9ca3af;
  --accent-strong: #6b7280;
  --sidebar-0: #f9fafb;
  --sidebar-1: #f3f4f6;
}

html { color-scheme: light; }

/* GLOBAL */
.stApp, 
div[data-testid="stAppViewContainer"], 
div[data-testid="primaryColumn"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Poppins', sans-serif !important;
}

.main .block-container {
  background: transparent !important;
  padding: 1.25rem 2rem !important;
  max-width: 1200px !important;
  margin: 0 auto !important;
}

/* HEADER removal */
header[data-testid="stHeader"] { display:none !important; }

/* SIDEBAR */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--sidebar-0), var(--sidebar-1)) !important;
  padding: 1.5rem 1rem !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* CODE BLOCKS */
.stMarkdown code, 
div.stCodeBlock code, 
.inline-code, 
kbd {
  background:#eef2f7 !important;
  color:#0f766e !important;
  padding:4px 8px !important;
  border-radius:6px !important;
  font-size:0.9em !important;
}

/* NAVBAR */
.custom-navbar {
  display: flex;
  gap: 16px;
  align-items: center;
  justify-content: space-between;
  padding: 14px 20px;
  border-radius: 12px;
  background: linear-gradient(180deg, #ffffff 0%, #f3f4f6 100%);
  color: var(--text) !important;
  box-sizing: border-box;
  border: 1px solid var(--border);
}

.custom-navbar .title {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
  flex: 1 1 auto;
}

.custom-navbar .title .headline {
  font-size: 16px;
  font-weight: 700;
  line-height: 1.15;
  white-space: normal;
  overflow: visible;
  word-break: break-word;
  margin-right: 12px;
}

.custom-navbar .title .sub {
  font-size: 12px;
  color: var(--muted);
}

.custom-navbar .meta {
  flex: 0 0 auto;
  display:flex;
  gap:12px;
  align-items:center;
}

@media (max-width: 700px) {
  .custom-navbar { flex-direction: column; align-items: stretch; }
  .custom-navbar .meta { justify-content: flex-end; width:100%; }
  .custom-navbar .title .headline {
  color: #1f3a8a !important; 
}

}

/* Container wrapper */
.navbar-wrapper {
  position:relative;
  z-index:9999;
  margin-bottom:20px;
}

/* ============================== */
/* CARDS, BUTTONS, INPUTS         */
/* ============================== */

.section-container {
  background: linear-gradient(180deg, var(--card), #f9fafb) !important;
  border-radius: 12px !important;
  padding: 20px !important;
  margin: 16px 0 !important;
  border:1px solid var(--border) !important;
}

.metric-card {
  background:linear-gradient(180deg,#ffffff,#f3f4f6) !important;
  padding:18px !important;
  border-radius:12px !important;
  border-left:6px solid var(--accent) !important;
}

/* BUTTON */
.stButton>button {
  background:linear-gradient(180deg,#e5e7eb,#d1d5db) !important;
  color:var(--text) !important;
  border-radius:8px !important;
  padding:10px 14px !important;
  border:1px solid var(--border) !important;
}

/* INPUTS */
.stTextInput input, 
.stTextArea textarea {
  background:linear-gradient(180deg,#ffffff,#f9fafb) !important;
  color:var(--text) !important;
  border:1px solid var(--border) !important;
}

/* ===================================================== */
/* SIDEBAR ACCESS SELECTOR — PREMIUM CARD STYLE          */
/* ===================================================== */

/* Hilangkan radio circle sepenuhnya */
[data-testid="stSidebar"] input[type="radio"] {
  display: none !important;
}

/* Container radio group */
[data-testid="stSidebar"] div[role="radiogroup"] {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin-top: 8px;
}

/* Card default */
[data-testid="stSidebar"] div[role="radiogroup"] label {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 14px 16px;
  border-radius: 14px;
  border: 1.5px solid #e5e7eb;
  background: #ffffff;
  font-size: 15px;
  font-weight: 500;
  color: #374151;
  cursor: pointer;
  transition: all 0.25s ease;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}

/* Hover */
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  border-color: #c7d2fe;
  background: #f9fafb;
}

/* Selected state — CLEAN & PREMIUM */
[data-testid="stSidebar"]
div[role="radiogroup"] label:has(input[type="radio"]:checked) {
  background: linear-gradient(180deg, #eef2ff, #e0e7ff);
  border-color: #6366f1;
  color: #1e3a8a;
  font-weight: 600;
  box-shadow: 0 6px 18px rgba(99,102,241,0.25);
}

/* Tambah indikator garis kiri (accent) */
[data-testid="stSidebar"]
div[role="radiogroup"] label:has(input[type="radio"]:checked)::before {
  content: "";
  width: 6px;
  height: 100%;
  background: #6366f1;
  border-radius: 6px;
  margin-right: 8px;
}


"""

def apply_styles():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
