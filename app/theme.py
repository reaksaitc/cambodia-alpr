"""Cambodian ALPR presentation theme."""

def base_theme(st, appearance):
    dark = appearance=='Dark'
    colors = ('#0b1220','#121e30','#18273b','#e6edf5','#9fb0c5','#2a3b52') if dark else (
        '#f4f7fa','#ffffff','#e9f0f5','#14263b','#52667b','#cfdae5')
    bg,surface,secondary,text,muted,border = colors
    st.markdown(f'''<style>
      .stApp {{background:{bg};color:{text};}}
      .stApp, [data-testid="stSidebar"] {{ --text-color:{text}; --background-color:{bg};
        --secondary-background-color:{surface}; --border-color:{border}; --primary-color:#26bea5; }}
      .block-container {{max-width:1280px;padding-top:2rem;padding-bottom:2rem;}}
      [data-testid="stSidebar"] {{background:{surface};border-right:1px solid {border};}}
      [data-testid="stHeader"] {{background:{bg};}}
      [data-testid="stVerticalBlockBorderWrapper"]>div {{border-color:{border};}}
      h1,h2,h3,p,label,[data-testid="stMetricValue"],[data-testid="stMetricLabel"] {{color:{text};}}
      h1 {{letter-spacing:-.045em;font-weight:750;}}
      [data-testid="stCaptionContainer"] p {{color:{muted};}}
      [data-testid="stFileUploaderDropzone"] {{background:{surface};border:1px dashed {border};}}
      [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-minimal"] {{background:{surface};color:{text};border-color:{border};}}
      [data-baseweb="select"]>div,[data-baseweb="popover"], [data-testid="stExpander"] {{background:{surface};color:{text};}}
      [data-testid="stMetric"] {{background:{surface};border:1px solid {border};border-radius:14px;padding:16px;}}
      [data-testid="stMetricValue"] {{font-size:1.65rem;overflow-wrap:anywhere;}}
      [data-testid="stBaseButton-primary"] {{background:#26bea5;color:#072a25;border-color:#26bea5;font-weight:700;}}
      .brand {{color:#26bea5;font-size:.78rem;font-weight:750;letter-spacing:.14em;margin-bottom:8px;}}
      .intro {{color:{muted};font-size:1.05rem;max-width:720px;}}
      .empty {{background:{surface};border:1px solid {border};border-radius:18px;padding:3.5rem 2rem;text-align:center;}}
      .empty h3 {{margin-bottom:.5rem;}} .empty p {{color:{muted};}}
      .note {{color:{muted};font-size:.85rem;}}
    </style>''',unsafe_allow_html=True)

def accessible_theme(st, appearance):
    base_theme(st,appearance)
    dark = appearance=='Dark'
    text,muted,surface,control,border = ('#e6edf5','#9fb0c5','#121e30','#18273b','#2a3b52') if dark else (
        '#14263b','#52667b','#ffffff','#e9f0f5','#cfdae5')
    st.markdown(f'''<style>
      .block-container {{padding-top:4.5rem !important;}}
      .stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {{color:{text} !important;}}
      .stApp [data-testid="stSidebar"] h3 {{color:{text} !important;}}
      .stApp [data-testid="stCaptionContainer"] p,.stApp .intro,.stApp .empty p {{color:{muted} !important;}}
      .stApp [data-testid="stFileUploader"] * {{color:{text} !important;}}
      .stApp [data-testid="stSelectbox"] * {{color:{text} !important;}}
      .stApp [data-testid="stSelectbox"] [role="combobox"],
      .stApp [data-testid="stSelectbox"] input,
      .stApp [data-testid="stSelectbox"] button {{background:{control} !important;}}
      [role="listbox"],[role="option"] {{background:{surface} !important;color:{text} !important;}}
      .stApp button[kind="primary"] p,.stApp button[kind="primary"] span {{color:#072a25 !important;}}
      .stApp hr {{border-color:{border} !important;}}
      @media (max-width:1100px) {{
        [data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"]) {{flex-direction:column !important;}}
        [data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"])>[data-testid="stColumn"] {{width:100% !important;flex:1 1 auto !important;}}
        .block-container {{padding-top:4.5rem !important;padding-left:1.25rem !important;padding-right:1.25rem !important;}}
      }}
    </style>''',unsafe_allow_html=True)
