import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────────────
st.set_page_config(page_title="⚽ FIFA Rating Predictor",
                   page_icon="⚽", layout="wide")

# ── Dark FIFA-Themed CSS ───────────────────────────────────────────
st.markdown("""
<style>
    /* Dark background */
    .stApp { background-color: #0d1117; color: #e6edf3; }
    .main  { background-color: #0d1117; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
        border-right: 1px solid #30363d;
    }
    section[data-testid="stSidebar"] * { color: #e6edf3 !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: #161b22;
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #8b949e !important;
        border-radius: 8px;
        font-weight: 600;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #238636, #2ea043) !important;
        color: #ffffff !important;
    }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #161b22, #1c2128);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    }
    div[data-testid="metric-container"] label { color: #8b949e !important; }
    div[data-testid="metric-container"] div   { color: #2ea043 !important; font-size: 1.6rem !important; }

    /* Dataframe */
    .stDataFrame { border: 1px solid #30363d; border-radius: 10px; }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #238636, #2ea043);
        color: white !important;
        border: none;
        border-radius: 10px;
        font-size: 15px;
        font-weight: 700;
        width: 100%;
        padding: 12px;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(46,160,67,0.4);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2ea043, #3fb950);
        box-shadow: 0 6px 20px rgba(46,160,67,0.6);
        transform: translateY(-1px);
    }

    /* Sliders */
    .stSlider > div > div > div { background: #2ea043 !important; }

    /* Radio */
    .stRadio label { color: #e6edf3 !important; }

    /* Input */
    .stNumberInput input, .stTextInput input {
        background: #161b22 !important;
        border: 1px solid #30363d !important;
        color: #e6edf3 !important;
        border-radius: 8px !important;
    }

    /* Headers */
    h1, h2, h3, h4, h5 { color: #e6edf3 !important; }
    p, li { color: #c9d1d9 !important; }

    /* Selectbox */
    .stSelectbox > div > div {
        background: #161b22 !important;
        border: 1px solid #30363d !important;
        color: #e6edf3 !important;
    }

    /* Info / warning boxes */
    .stInfo    { background: #1f3a5f !important; border-left: 4px solid #1f6feb !important; color: #a5c8ff !important; }
    .stSuccess { background: #1a3a22 !important; border-left: 4px solid #2ea043 !important; }
    .stWarning { background: #3a2a00 !important; border-left: 4px solid #d29922 !important; }
    .stError   { background: #3a1a1a !important; border-left: 4px solid #f85149 !important; }

    /* Divider */
    hr { border-color: #30363d !important; }

    /* Spinner */
    .stSpinner > div { border-top-color: #2ea043 !important; }
</style>
""", unsafe_allow_html=True)

# ── Hero Header ────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 30px 0 10px 0;'>
    <div style='font-size:3.5rem; margin-bottom:6px;'>⚽</div>
    <h1 style='font-size:2.8rem; font-weight:800; margin:0;
               background: linear-gradient(135deg, #2ea043, #3fb950, #ffffff);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;
               background-clip: text;'>
        FIFA Player Rating Predictor
    </h1>
    <p style='color:#8b949e; font-size:1rem; margin-top:8px; letter-spacing:2px;
              text-transform:uppercase;'>
        CS506 &nbsp;|&nbsp; Big Data Analysis Project
    </p>
</div>
<div style='height:3px;
            background:linear-gradient(90deg,transparent,#2ea043,#3fb950,transparent);
            margin:10px 0 30px 0; border-radius:2px;'></div>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────
FEATURES = ['age','potential','pace','shooting','passing',
            'dribbling','defending','physic',
            'international_reputation','weak_foot',
            'skill_moves','preferred_foot_enc']

plt.style.use('dark_background')
PLOT_BG   = '#161b22'
PLOT_FG   = '#e6edf3'
GRID_CLR  = '#30363d'
GREEN     = '#2ea043'
BLUE      = '#1f6feb'
ORANGE    = '#d29922'
RED       = '#f85149'

def style_ax(ax, title=''):
    ax.set_facecolor(PLOT_BG)
    ax.figure.set_facecolor(PLOT_BG)
    for spine in ax.spines.values():
        spine.set_color(GRID_CLR)
    ax.tick_params(colors=PLOT_FG, labelsize=9)
    ax.xaxis.label.set_color(PLOT_FG)
    ax.yaxis.label.set_color(PLOT_FG)
    ax.grid(color=GRID_CLR, linestyle='--', alpha=0.4)
    if title:
        ax.set_title(title, color=PLOT_FG, fontweight='bold', pad=10)

# ── Sample Data ────────────────────────────────────────────────────
@st.cache_data
def generate_sample_data(n=6000):
    np.random.seed(42)
    positions = ['ST','CF','LW','RW','CAM','CM','CDM','CB','LB','RB','GK']
    nations   = ['Brazil','France','Germany','Spain','Argentina','England',
                 'Portugal','Italy','Netherlands','Belgium','Pakistan',
                 'Japan','South Korea','USA','Mexico','Croatia','Uruguay']
    overall = np.random.normal(66, 10, n).clip(46, 99).astype(int)
    df = pd.DataFrame({
        'short_name':               [f'Player {i+1}' for i in range(n)],
        'age':                      np.random.normal(25, 5, n).clip(16, 42).astype(int),
        'overall':                  overall,
        'potential':                np.minimum(99, overall + np.random.randint(0,15,n)).astype(int),
        'nationality':              np.random.choice(nations, n),
        'player_positions':         np.random.choice(positions, n),
        'preferred_foot':           np.random.choice(['Right','Left'], n, p=[0.75,0.25]),
        'international_reputation': np.random.choice([1,2,3,4,5], n, p=[0.60,0.20,0.10,0.07,0.03]),
        'weak_foot':                np.random.choice([1,2,3,4,5], n),
        'skill_moves':              np.random.choice([1,2,3,4,5], n),
        'height_cm':                np.random.normal(181,7,n).clip(155,210).astype(int),
        'weight_kg':                np.random.normal(75,8,n).clip(55,110).astype(int),
        'value_eur': (overall*600_000*np.random.uniform(0.3,3.0,n)).astype(int),
        'wage_eur':  (overall*2_500  *np.random.uniform(0.3,3.0,n)).astype(int),
        'pace':      (overall*0.90+np.random.normal(0,8, n)).clip(20,99).astype(int),
        'shooting':  (overall*0.85+np.random.normal(0,10,n)).clip(10,99).astype(int),
        'passing':   (overall*0.90+np.random.normal(0,8, n)).clip(20,99).astype(int),
        'dribbling': (overall*0.88+np.random.normal(0,9, n)).clip(15,99).astype(int),
        'defending': (overall*0.70+np.random.normal(0,12,n)).clip(10,99).astype(int),
        'physic':    (overall*0.82+np.random.normal(0,10,n)).clip(20,99).astype(int),
    })
    df['preferred_foot_enc'] = (df['preferred_foot'] == 'Left').astype(int)
    return df

def load_kaggle(file):
    try:
        fname = file.name.lower()
        if fname.endswith('.xlsx') or fname.endswith('.xls'):
            df = pd.read_excel(file, engine='openpyxl')
        else:
            df = pd.read_csv(file, low_memory=False)
        df.columns = df.columns.str.strip().str.lower().str.replace(' ','_')
        if 'overall' not in df.columns:
            st.error("❌ 'overall' column not found. Upload players_21.csv")
            return None
        num_cols = df.select_dtypes(include=np.number).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median()).fillna(0)
        cat_cols = df.select_dtypes(exclude=np.number).columns
        df[cat_cols] = df[cat_cols].fillna('Unknown')
        df['preferred_foot_enc'] = (df.get('preferred_foot','Right').astype(str).str.strip()=='Left').astype(int)
        defaults = {'pace':60,'shooting':50,'passing':55,'dribbling':55,
                    'defending':45,'physic':60,'international_reputation':1,
                    'weak_foot':3,'skill_moves':2,'age':25,'potential':70}
        for col,val in defaults.items():
            if col not in df.columns: df[col] = val
        if 'player_positions' in df.columns:
            df['player_positions'] = df['player_positions'].astype(str).str.split(',').str[0].str.strip()
        if 'nationality' not in df.columns:
            df['nationality'] = df.get('nationality_name','Unknown')
        return df
    except Exception as e:
        st.error(f"Error: {e}"); return None

# ── Sidebar ────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div style='text-align:center; padding:15px 0;'>
    <div style='font-size:2.5rem;'>⚽</div>
    <p style='font-weight:700; font-size:1.1rem; color:#2ea043 !important;'>FIFA Predictor</p>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Data Source")
mode = st.sidebar.radio("", ["📦 Demo Data", "📂 Upload Kaggle CSV"])

if mode == "📂 Upload Kaggle CSV":
    up = st.sidebar.file_uploader("Upload CSV or Excel file", type=['csv','xlsx','xls'])
    df = load_kaggle(up) if up else generate_sample_data()
    if up and df is None: df = generate_sample_data()
else:
    df = generate_sample_data()

FEAT = [f for f in FEATURES if f in df.columns]

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
<div style='background:#161b22; border:1px solid #30363d;
            border-radius:10px; padding:14px; margin-top:10px;'>
    <p style='color:#8b949e; margin:0; font-size:0.8rem;'>DATASET STATS</p>
    <p style='color:#2ea043; font-size:1.4rem; font-weight:700; margin:4px 0;'>{len(df):,}</p>
    <p style='color:#8b949e; margin:0; font-size:0.8rem;'>Total Players</p>
    <hr style='border-color:#30363d; margin:8px 0;'/>
    <p style='color:#2ea043; font-size:1.4rem; font-weight:700; margin:4px 0;'>{df['overall'].mean():.1f}</p>
    <p style='color:#8b949e; margin:0; font-size:0.8rem;'>Avg Overall Rating</p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────
t1, t2, t3, t4, t5 = st.tabs([
    "📊  Overview", "📈  Visualizations",
    "🤖  Train Model", "⭐  Predict", "📋  About"
])

# ══════════════════════════════════════════════════════════════════
# TAB 1 ── Overview
# ══════════════════════════════════════════════════════════════════
with t1:
    st.markdown("### 📊 Dataset Overview")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("👥 Total Players",  f"{len(df):,}")
    c2.metric("📌 Features",       len(df.columns))
    c3.metric("🌍 Nationalities",  df['nationality'].nunique())
    c4.metric("⭐ Avg Overall",    f"{df['overall'].mean():.1f}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 🔍 Sample Data")
    show = [c for c in ['short_name','nationality','player_positions',
                         'age','overall','potential','pace',
                         'shooting','passing','dribbling'] if c in df.columns]
    st.dataframe(df[show].head(10), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 📐 Statistical Summary")
        st.dataframe(df[FEAT+['overall']].describe().round(2), use_container_width=True)
    with col_b:
        st.markdown("#### ❓ Missing Values")
        miss = df.isnull().sum().reset_index()
        miss.columns = ['Column','Missing']
        miss['%'] = (miss['Missing']/len(df)*100).round(2)
        result = miss[miss['Missing']>0]
        if result.empty:
            st.success("✅ No missing values in dataset!")
        else:
            st.dataframe(result, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# TAB 2 ── Visualizations
# ══════════════════════════════════════════════════════════════════
with t2:
    st.markdown("### 📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7,4))
        ax.hist(df['overall'], bins=30, color=GREEN, edgecolor='#0d1117', alpha=0.9)
        ax.axvline(df['overall'].mean(), color=RED, ls='--', lw=2,
                   label=f"Mean: {df['overall'].mean():.1f}")
        style_ax(ax, 'Overall Rating Distribution')
        ax.set_xlabel('Overall Rating'); ax.set_ylabel('Count')
        ax.legend(facecolor=PLOT_BG, edgecolor=GRID_CLR, labelcolor=PLOT_FG)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7,4))
        top_nat = df['nationality'].value_counts().head(10)
        bars = ax.barh(top_nat.index[::-1], top_nat.values[::-1],
                       color=BLUE, edgecolor='#0d1117', alpha=0.9)
        for bar, val in zip(bars, top_nat.values[::-1]):
            ax.text(bar.get_width()+5, bar.get_y()+bar.get_height()/2,
                    str(val), va='center', color=PLOT_FG, fontsize=8)
        style_ax(ax, 'Top 10 Nationalities')
        ax.set_xlabel('Number of Players')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(7,4))
        sc = ax.scatter(df['potential'][:2000], df['overall'][:2000],
                        c=df['overall'][:2000], cmap='RdYlGn',
                        alpha=0.5, s=12)
        cb = plt.colorbar(sc, ax=ax)
        cb.ax.yaxis.set_tick_params(color=PLOT_FG)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color=PLOT_FG)
        cb.set_label('Overall', color=PLOT_FG)
        style_ax(ax, 'Overall vs Potential')
        ax.set_xlabel('Potential'); ax.set_ylabel('Overall')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col4:
        fig, ax = plt.subplots(figsize=(7,4))
        if 'player_positions' in df.columns:
            pos_avg = df.groupby('player_positions')['overall']\
                        .mean().sort_values(ascending=False).head(12)
            clrs = [GREEN if v>=68 else ORANGE if v>=64 else RED for v in pos_avg.values]
            pos_avg.plot(kind='bar', ax=ax, color=clrs, edgecolor='#0d1117', width=0.7)
        style_ax(ax, 'Avg Overall by Position')
        ax.set_ylabel('Avg Rating')
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("#### 🔥 Correlation Heatmap")
    heat_cols = [c for c in ['overall','potential','age','pace','shooting',
                              'passing','dribbling','defending','physic',
                              'international_reputation','skill_moves'] if c in df.columns]
    fig, ax = plt.subplots(figsize=(12,5))
    ax.set_facecolor(PLOT_BG); fig.set_facecolor(PLOT_BG)
    sns.heatmap(df[heat_cols].corr(), annot=True, fmt='.2f',
                cmap='RdYlGn', ax=ax, linewidths=0.5,
                linecolor='#0d1117', annot_kws={'size':8,'color':'white'})
    ax.set_title('Feature Correlation Matrix', color=PLOT_FG,
                 fontweight='bold', pad=10)
    ax.tick_params(colors=PLOT_FG, labelsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    col5, col6 = st.columns(2)
    with col5:
        fig, ax = plt.subplots(figsize=(7,4))
        ax.hist(df['age'], bins=25, color='#8b5cf6',
                edgecolor='#0d1117', alpha=0.9)
        ax.axvline(df['age'].mean(), color=ORANGE, ls='--', lw=2,
                   label=f"Mean: {df['age'].mean():.1f}")
        style_ax(ax, 'Age Distribution')
        ax.set_xlabel('Age'); ax.set_ylabel('Count')
        ax.legend(facecolor=PLOT_BG, edgecolor=GRID_CLR, labelcolor=PLOT_FG)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col6:
        fig, ax = plt.subplots(figsize=(7,4))
        df['age_group'] = pd.cut(df['age'], bins=[15,20,25,30,35,45],
                                  labels=['16-20','21-25','26-30','31-35','36+'])
        age_avg = df.groupby('age_group', observed=True)['overall'].mean()
        age_avg.plot(kind='bar', ax=ax, color=ORANGE,
                     edgecolor='#0d1117', width=0.6)
        style_ax(ax, 'Avg Overall by Age Group')
        ax.set_ylabel('Average Rating')
        plt.xticks(rotation=0)
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════
# TAB 3 ── Model Training
# ══════════════════════════════════════════════════════════════════
with t3:
    st.markdown("### 🤖 Model Training & Evaluation")
    st.info(f"**Algorithm:** Random Forest Regressor  |  **Features:** {', '.join(FEAT)}  |  **Target:** Overall Rating")

    col1, col2 = st.columns(2)
    with col1:
        test_pct  = st.slider("Test Split (%)", 10, 40, 20)
        n_trees   = st.slider("Number of Trees", 50, 300, 100, step=50)
    with col2:
        max_depth = st.slider("Max Tree Depth", 3, 20, 10)
        st.markdown(f"""
        <div style='background:#161b22; border:1px solid #30363d;
                    border-radius:10px; padding:14px;'>
            <p style='color:#8b949e; margin:0 0 6px 0;'>MODEL INFO</p>
            <p style='color:#2ea043; margin:2px 0;'>⚡ Random Forest Regressor</p>
            <p style='color:#c9d1d9; margin:2px 0; font-size:0.85rem;'>MAE · RMSE · R² Score</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🚀  Train Model Now"):
        with st.spinner("Training Random Forest... ⏳"):
            mdf = df[FEAT+['overall']].dropna()
            X, y = mdf[FEAT], mdf['overall']
            Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=test_pct/100,random_state=42)
            model = RandomForestRegressor(n_estimators=n_trees, max_depth=max_depth,
                                          random_state=42, n_jobs=-1)
            model.fit(Xtr, ytr)
            yp   = model.predict(Xte)
            mae  = mean_absolute_error(yte, yp)
            rmse = np.sqrt(mean_squared_error(yte, yp))
            r2   = r2_score(yte, yp)
            st.session_state['model'] = model
            st.session_state['feat']  = FEAT

        st.success("✅ Model trained successfully!")
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("R² Score",   f"{r2:.4f}")
        m2.metric("MAE",        f"{mae:.2f}")
        m3.metric("RMSE",       f"{rmse:.2f}")
        m4.metric("Accuracy",   f"{(1-mae/y.mean())*100:.1f}%")

        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(7,5))
            imp = pd.Series(model.feature_importances_, index=FEAT).sort_values()
            clrs = [GREEN if v==imp.max() else BLUE if v>imp.median() else '#8b5cf6'
                    for v in imp.values]
            imp.plot(kind='barh', ax=ax, color=clrs, edgecolor='#0d1117', width=0.7)
            style_ax(ax, 'Feature Importance')
            ax.set_xlabel('Importance Score')
            plt.tight_layout(); st.pyplot(fig); plt.close()

        with col_b:
            fig, ax = plt.subplots(figsize=(7,5))
            idx = np.random.choice(len(yte), min(500,len(yte)), replace=False)
            ax.scatter(np.array(yte)[idx], yp[idx],
                       alpha=0.4, color=GREEN, s=18, edgecolors='none')
            lims = [min(yte.min(),yp.min()), max(yte.max(),yp.max())]
            ax.plot(lims, lims, '--', color=RED, lw=2, label='Perfect Fit')
            style_ax(ax, 'Actual vs Predicted')
            ax.set_xlabel('Actual Overall'); ax.set_ylabel('Predicted Overall')
            ax.legend(facecolor=PLOT_BG, edgecolor=GRID_CLR, labelcolor=PLOT_FG)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        fig, ax = plt.subplots(figsize=(10,3))
        errors = yte.values - yp
        ax.hist(errors, bins=40, color=BLUE, edgecolor='#0d1117', alpha=0.85)
        ax.axvline(0, color=RED, ls='--', lw=2, label='Zero Error')
        style_ax(ax, 'Residual Error Distribution')
        ax.set_xlabel('Error (Actual − Predicted)'); ax.set_ylabel('Count')
        ax.legend(facecolor=PLOT_BG, edgecolor=GRID_CLR, labelcolor=PLOT_FG)
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════
# TAB 4 ── Predict
# ══════════════════════════════════════════════════════════════════
with t4:
    st.markdown("### ⭐ Predict Player Overall Rating")
    st.markdown("<p style='color:#8b949e;'>Adjust the sliders to set player attributes and predict FIFA Overall Rating</p>",
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""<div style='background:#161b22; border:1px solid #30363d;
                        border-radius:10px; padding:14px; margin-bottom:10px;'>
                        <p style='color:#2ea043; font-weight:700; margin:0 0 10px 0;'>
                        👤 Basic Info</p></div>""", unsafe_allow_html=True)
        age         = st.slider("Age",       16, 42, 25)
        potential   = st.slider("Potential", 40, 99, 75)
        intl_rep    = st.select_slider("International Reputation", options=[1,2,3,4,5], value=1)
        weak_foot   = st.select_slider("Weak Foot",   options=[1,2,3,4,5], value=3)
        skill_moves = st.select_slider("Skill Moves", options=[1,2,3,4,5], value=2)
        pref_foot   = st.radio("Preferred Foot", ["Right","Left"], horizontal=True)

    with col2:
        st.markdown("""<div style='background:#161b22; border:1px solid #30363d;
                        border-radius:10px; padding:14px; margin-bottom:10px;'>
                        <p style='color:#f85149; font-weight:700; margin:0 0 10px 0;'>
                        ⚡ Attacking Stats</p></div>""", unsafe_allow_html=True)
        pace      = st.slider("Pace",      20, 99, 65)
        shooting  = st.slider("Shooting",  10, 99, 60)
        dribbling = st.slider("Dribbling", 15, 99, 65)

    with col3:
        st.markdown("""<div style='background:#161b22; border:1px solid #30363d;
                        border-radius:10px; padding:14px; margin-bottom:10px;'>
                        <p style='color:#1f6feb; font-weight:700; margin:0 0 10px 0;'>
                        🛡️ Other Stats</p></div>""", unsafe_allow_html=True)
        passing   = st.slider("Passing",   20, 99, 65)
        defending = st.slider("Defending", 10, 99, 50)
        physic    = st.slider("Physic",    20, 99, 65)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("⭐  Predict Overall Rating"):
        if 'model' not in st.session_state:
            st.error("❌ Please train the model first in the **Train Model** tab!")
        else:
            model = st.session_state['model']
            feat  = st.session_state['feat']
            vals  = {'age':age,'potential':potential,'pace':pace,
                     'shooting':shooting,'passing':passing,'dribbling':dribbling,
                     'defending':defending,'physic':physic,
                     'international_reputation':intl_rep,'weak_foot':weak_foot,
                     'skill_moves':skill_moves,
                     'preferred_foot_enc':1 if pref_foot=='Left' else 0}
            inp  = pd.DataFrame([[vals[f] for f in feat]], columns=feat)
            pred = round(float(np.clip(model.predict(inp)[0], 46, 99)), 1)

            if   pred >= 90: tier,color,emoji = "World Class / ICON", "#f1c40f","🌟"
            elif pred >= 85: tier,color,emoji = "Elite Player",        "#2ea043","⭐"
            elif pred >= 80: tier,color,emoji = "Very Good Player",    "#3fb950","✅"
            elif pred >= 75: tier,color,emoji = "Good Player",         "#1f6feb","👍"
            elif pred >= 70: tier,color,emoji = "Average Player",      "#d29922","😐"
            elif pred >= 60: tier,color,emoji = "Below Average",       "#d47500","📉"
            else:            tier,color,emoji = "Bronze / Weak",       "#f85149","🔴"

            st.markdown(f"""
            <div style='background:linear-gradient(135deg,{color}22,{color}11);
                        border:1px solid {color}55; border-left:5px solid {color};
                        padding:24px; border-radius:14px; margin:20px 0;
                        box-shadow: 0 8px 32px {color}22;'>
                <div style='display:flex; align-items:center; gap:16px;'>
                    <div style='font-size:3rem;'>{emoji}</div>
                    <div>
                        <p style='color:{color}; font-size:2.2rem; font-weight:900;
                                  margin:0; line-height:1;'>Overall: {pred}</p>
                        <p style='color:{color}cc; font-size:1.1rem;
                                  font-weight:600; margin:4px 0 0 0;'>{tier}</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Radar chart
            col_r, col_s = st.columns([1,1])
            with col_r:
                categories = ['Pace','Shooting','Passing','Dribbling','Defending','Physic']
                values     = [pace, shooting, passing, dribbling, defending, physic]
                N      = len(categories)
                angles = [n/float(N)*2*np.pi for n in range(N)] + [0]
                vplot  = values + values[:1]

                fig, ax = plt.subplots(figsize=(5,5), subplot_kw=dict(polar=True))
                ax.set_facecolor(PLOT_BG); fig.set_facecolor(PLOT_BG)
                ax.plot(angles, vplot, 'o-', lw=2, color=color)
                ax.fill(angles, vplot, alpha=0.2, color=color)
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(categories, fontsize=10,
                                   fontweight='bold', color=PLOT_FG)
                ax.set_ylim(0,99)
                ax.set_yticks([20,40,60,80,99])
                ax.set_yticklabels(['20','40','60','80','99'],
                                    color='#8b949e', fontsize=7)
                ax.grid(color=GRID_CLR, alpha=0.4)
                ax.spines['polar'].set_color(GRID_CLR)
                ax.set_title(f'Player Profile — Overall: {pred}',
                             color=PLOT_FG, fontweight='bold', pad=15)
                plt.tight_layout(); st.pyplot(fig); plt.close()

            with col_s:
                st.markdown(f"""
                <div style='background:#161b22; border:1px solid #30363d;
                            border-radius:12px; padding:20px; margin-top:10px;'>
                    <p style='color:#8b949e; margin:0 0 14px 0; font-size:0.85rem;
                               letter-spacing:1px; text-transform:uppercase;'>
                        Player Breakdown</p>
                    {"".join([
                        f"<div style='margin:8px 0;'>"
                        f"<div style='display:flex; justify-content:space-between;'>"
                        f"<span style='color:#c9d1d9; font-size:0.9rem;'>{name}</span>"
                        f"<span style='color:{color}; font-weight:700;'>{val}</span></div>"
                        f"<div style='background:#30363d; border-radius:4px; height:6px; margin-top:4px;'>"
                        f"<div style='background:{color}; width:{val}%; height:6px; border-radius:4px;'></div>"
                        f"</div></div>"
                        for name, val in zip(categories, values)
                    ])}
                </div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# TAB 5 ── About
# ══════════════════════════════════════════════════════════════════
with t5:
    st.markdown("""
    <div style='background:linear-gradient(135deg,#161b22,#1c2128);
                border:1px solid #30363d; border-radius:16px; padding:30px;'>
        <h2 style='color:#2ea043; margin-top:0;'>⚽ FIFA Player Overall Rating Predictor</h2>
        <p style='color:#8b949e; font-size:0.85rem; text-transform:uppercase;
                   letter-spacing:2px;'>CS506 — Big Data Analysis Project</p>
        <hr style='border-color:#30363d; margin:20px 0;'/>
        <h4 style='color:#e6edf3;'>📌 Problem Statement</h4>
        <p style='color:#c9d1d9;'>FIFA assigns an <b>Overall Rating</b> to every player
        based on dozens of attributes. This project uses Big Data Analysis and
        Machine Learning to predict a player's overall rating from key performance
        attributes — helping scouts, clubs, and fans understand what drives a
        player's real value.</p>
        <hr style='border-color:#30363d; margin:20px 0;'/>
        <h4 style='color:#e6edf3;'>🔧 Tech Stack</h4>
        <div style='display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:10px;'>
            <div style='background:#0d1117; border:1px solid #30363d;
                        border-radius:8px; padding:12px;'>
                <p style='color:#2ea043; margin:0; font-weight:700;'>Python</p>
                <p style='color:#8b949e; margin:0; font-size:0.85rem;'>Core Language</p>
            </div>
            <div style='background:#0d1117; border:1px solid #30363d;
                        border-radius:8px; padding:12px;'>
                <p style='color:#1f6feb; margin:0; font-weight:700;'>Pandas / NumPy</p>
                <p style='color:#8b949e; margin:0; font-size:0.85rem;'>Data Preprocessing</p>
            </div>
            <div style='background:#0d1117; border:1px solid #30363d;
                        border-radius:8px; padding:12px;'>
                <p style='color:#d29922; margin:0; font-weight:700;'>Scikit-learn</p>
                <p style='color:#8b949e; margin:0; font-size:0.85rem;'>Random Forest Model</p>
            </div>
            <div style='background:#0d1117; border:1px solid #30363d;
                        border-radius:8px; padding:12px;'>
                <p style='color:#8b5cf6; margin:0; font-weight:700;'>Streamlit</p>
                <p style='color:#8b949e; margin:0; font-size:0.85rem;'>Web Interface</p>
            </div>
        </div>
        <hr style='border-color:#30363d; margin:20px 0;'/>
        <h4 style='color:#e6edf3;'>📥 Dataset</h4>
        <p style='color:#c9d1d9;'>Kaggle → <b>"FIFA 21 complete player dataset"</b>
        by stefanoleone992 → download <b>players_21.csv</b></p>
    </div>
    """, unsafe_allow_html=True)
