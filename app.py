import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.cluster       import KMeans
from xgboost               import XGBClassifier
import shap

st.set_page_config(
    page_title="AthleteIQ — Player Risk Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0f1117;
        color: #e8eaed;
    }

    header[data-testid="stHeader"] {
        background: #0f1117;
    }

    [data-testid="stToolbar"] {
        right: 0.8rem;
    }

    .block-container {
        padding-top: 2.6rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2d2f3e;
    }

    section[data-testid="stSidebar"] * {
        color: #c9cdd4 !important;
    }

    .brand-header {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0 4px 0;
        border-bottom: 1px solid #2d2f3e;
        margin-bottom: 6px;
    }

    .brand-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ff4d4d, #ff8c00);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px;
        line-height: 1;
    }

    .brand-sub {
        font-size: 0.78rem;
        color: #6b7280;
        font-weight: 400;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-top: 2px;
    }

    .risk-gauge-container {
        background: linear-gradient(135deg, #1e2130, #252836);
        border-radius: 16px;
        padding: 28px 32px;
        border: 1px solid #2d2f3e;
        text-align: center;
        position: relative;
        overflow: hidden;
    }

    .risk-gauge-container::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #ff4d4d, #ff8c00);
    }

    .risk-prob-value {
        font-size: 3.8rem;
        font-weight: 800;
        line-height: 1;
        letter-spacing: -2px;
    }

    .risk-prob-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #6b7280;
        margin-top: 6px;
        font-weight: 500;
    }

    .kpi-card {
        background: #1e2130;
        border-radius: 12px;
        padding: 20px 24px;
        border: 1px solid #2d2f3e;
        height: 100%;
    }

    .kpi-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #6b7280;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #e8eaed;
        line-height: 1;
    }

    .kpi-sub {
        font-size: 0.75rem;
        color: #6b7280;
        margin-top: 4px;
    }

    .archetype-pill {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }

    .section-title {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: #6b7280;
        font-weight: 600;
        margin-bottom: 16px;
        margin-top: 8px;
        padding-bottom: 8px;
        border-bottom: 1px solid #2d2f3e;
    }

    .player-header {
        font-size: 1.6rem;
        font-weight: 700;
        color: #e8eaed;
        letter-spacing: -0.5px;
    }

    .player-meta {
        font-size: 0.82rem;
        color: #6b7280;
        margin-top: 2px;
    }

    .insight-box {
        background: #1e2130;
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid #2d2f3e;
        border-left: 3px solid #ff4d4d;
        margin-bottom: 12px;
    }

    .insight-box p {
        margin: 0;
        font-size: 0.85rem;
        color: #c9cdd4;
        line-height: 1.5;
    }

    .insight-box strong {
        color: #e8eaed;
    }

    .stTabs [data-baseweb="tab-list"] {
        background-color: #1a1d27;
        border-radius: 10px;
        padding: 4px;
        border: 1px solid #2d2f3e;
        gap: 2px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #6b7280;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 500;
        padding: 8px 20px;
        border: none;
    }

    .stTabs [aria-selected="true"] {
        background-color: #252836 !important;
        color: #e8eaed !important;
        font-weight: 600 !important;
    }

    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }

    div[data-testid="stMetric"] {
        background: #1e2130;
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid #2d2f3e;
    }

    div[data-testid="stMetric"] label {
        color: #6b7280 !important;
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #e8eaed !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
    }

    .stSelectbox label, .stMultiSelect label {
        color: #9ca3af !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }

    .sidebar-stat {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        border-bottom: 1px solid #2d2f3e;
        font-size: 0.8rem;
    }

    .sidebar-stat-label { color: #6b7280; }
    .sidebar-stat-value { color: #e8eaed; font-weight: 600; }

    .footer-bar {
        margin-top: 40px;
        padding-top: 16px;
        border-top: 1px solid #2d2f3e;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
    }

    .footer-text {
        font-size: 0.72rem;
        color: #4b5563;
        letter-spacing: 0.03em;
    }

    .badge {
        display: inline-block;
        background: #252836;
        border: 1px solid #2d2f3e;
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.68rem;
        color: #6b7280;
        font-weight: 500;
        letter-spacing: 0.05em;
    }

    hr { border-color: #2d2f3e !important; }

    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


DATA_PATH  = "./data/player_match_features.csv"
MODEL_PATH = "./outputs/xgb_model.json"
RESULTS_PATH = "./outputs/results_summary.txt"

FEATURES = [
    'rest_index', 'cumulative_load', 'matches_last_28d',
    'prev_minutes_played', 'prev_pressures', 'prev_duels', 'prev_carries', 'prev_performance_delta',
]

CLUSTER_FEATURES = [
    'pressures', 'duels', 'carries', 'minutes_played',
    'rest_index', 'cumulative_load', 'performance_delta',
    'matches_last_28d', 'mlu', 'acute_load_7d', 'chronic_load_28d',
]

ARCHETYPE_COLORS = {
    'Congestion Risk':     '#ff4d4d',
    'High-Load Workhorse': '#ff8c00',
    'Rotation Player':     '#3b82f6',
    'Technical Low-Load':  '#22c55e',
}

ARCHETYPE_RISK_RATES = {
    'Congestion Risk':     43.0,
    'High-Load Workhorse': 31.5,
    'Rotation Player':     30.4,
    'Technical Low-Load':  23.6,
}

ARCHETYPE_DESCRIPTIONS = {
    'Congestion Risk':     'High minutes with minimal recovery between matches. Highest risk profile — 43% of match appearances fall in the danger zone.',
    'High-Load Workhorse': 'Full appearances with high cumulative season load. Fatigue accumulates progressively across the season.',
    'Rotation Player':     'Squad depth with limited minutes. Reduced physical exposure keeps risk lower but return-from-rest spikes are a concern.',
    'Technical Low-Load':  'Full minutes but lower physical intensity. Best-managed load profile with the lowest risk rate at 23.6%.',
}

RANDOM_STATE = 42
N_CLUSTERS   = 4

PLT_STYLE = {
    'figure.facecolor':  '#1e2130',
    'axes.facecolor':    '#1e2130',
    'axes.edgecolor':    '#2d2f3e',
    'axes.labelcolor':   '#9ca3af',
    'xtick.color':       '#6b7280',
    'ytick.color':       '#6b7280',
    'text.color':        '#e8eaed',
    'grid.color':        '#2d2f3e',
    'grid.linewidth':    0.8,
    'axes.titlecolor':   '#e8eaed',
    'axes.titlesize':    11,
    'axes.titleweight':  'bold',
    'legend.facecolor':  '#252836',
    'legend.edgecolor':  '#2d2f3e',
    'legend.fontsize':   8,
}

FEATURED_DEMO_PLAYERS = [
    {
        "id": "messi",
        "keyword": "Messi",
        "season": "2018/2019",
        "label": "Lionel Messi — 465 matches, 31.2% risk rate",
        "blurb": (
            "Most data in the entire dataset. Full Barcelona career arc and a low risk rate "
            "for an extreme workload — a story about elite load management."
        ),
    },
    {
        "id": "abidal",
        "keyword": "Abidal",
        "season": None,
        "label": "Eric Abidal — 71 matches, 46.5% risk rate",
        "blurb": (
            "Highest risk rate of any player with significant data. Model flags him as the "
            "highest-risk profile purely from load patterns, without medical history."
        ),
    },
    {
        "id": "fabregas",
        "keyword": "Fàbregas",
        "season": None,
        "label": "Cesc Fàbregas — 100 matches, 38% risk rate",
        "blurb": (
            "Known injury history at Arsenal and Barcelona. High risk rate and typically a "
            "congestion-heavy archetype."
        ),
    },
    {
        "id": "xhaka",
        "keyword": "Xhaka",
        "season": None,
        "label": "Granit Xhaka — 59 matches, 40.7% risk rate",
        "blurb": (
            "Modern, well-known name with a high risk rate. Strong example for a younger audience."
        ),
    },
    {
        "id": "busquets",
        "keyword": "Busquets",
        "season": "2018/2019",
        "label": "Sergio Busquets — 329 matches, 35.3% risk rate",
        "blurb": (
            "Second most data in the dataset. Defensive midfielder with a very different load "
            "profile to Messi — great contrast."
        ),
    },
]


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['match_date'] = pd.to_datetime(df['match_date'])
    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Dataset is missing required pre-match features: "
            f"{missing_cols}. Run `python data_pipeline.py` and then `python models.py`."
        )
    return df

@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    return model

@st.cache_data
def load_model_metrics():
    metrics = {
        'roc_auc': None,
        'avg_precision': None,
        'brier': None,
    }
    if not os.path.exists(RESULTS_PATH):
        return metrics
    try:
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            txt = f.read()
    except UnicodeDecodeError:
        # Backward compatibility with Windows-encoded summaries.
        with open(RESULTS_PATH, "r", encoding="cp1252", errors="replace") as f:
            txt = f.read()

    xgb_section = re.search(
        r"XGBoost(.*?)(?:\n[A-Z][^\n]*\nROC-AUC:|\Z)",
        txt,
        flags=re.S
    )
    if not xgb_section:
        return metrics
    block = xgb_section.group(1)
    roc = re.search(r"ROC-AUC:\s+([0-9.]+)", block)
    ap = re.search(r"Average Precision:\s+([0-9.]+)", block)
    brier = re.search(r"Brier Score:\s+([0-9.]+)", block)
    if roc:
        metrics['roc_auc'] = float(roc.group(1))
    if ap:
        metrics['avg_precision'] = float(ap.group(1))
    if brier:
        metrics['brier'] = float(brier.group(1))
    return metrics

@st.cache_resource
def fit_clustering(_df):
    df_clean = _df[CLUSTER_FEATURES].dropna()
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean)
    km       = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=20)
    km.fit(X_scaled)
    return km, scaler

def get_cluster_means(df, km, scaler):
    df_clean = df[CLUSTER_FEATURES].dropna()
    labels   = km.predict(scaler.transform(df_clean))
    cm       = pd.DataFrame(df_clean.values, columns=CLUSTER_FEATURES)
    cm['cluster'] = labels
    return cm.groupby('cluster')[CLUSTER_FEATURES].mean()

def assign_archetype(cluster_id, cluster_means):
    row = cluster_means.loc[cluster_id]
    if row['minutes_played'] > 75 and row['cumulative_load'] > cluster_means['cumulative_load'].mean():
        return 'High-Load Workhorse'
    elif row['rest_index'] < cluster_means['rest_index'].mean() and row['matches_last_28d'] > cluster_means['matches_last_28d'].mean():
        return 'Congestion Risk'
    elif row['minutes_played'] < 60:
        return 'Rotation Player'
    else:
        return 'Technical Low-Load'

def get_risk_level(prob):
    if prob >= 0.7:   return 'HIGH',     '#ff4d4d'
    elif prob >= 0.4: return 'MODERATE', '#ff8c00'
    else:             return 'LOW',      '#22c55e'

def get_confidence_level(prob):
    dist = abs(prob - 0.5)
    if dist >= 0.35:
        return "High confidence"
    if dist >= 0.2:
        return "Medium confidence"
    return "Low confidence"

def predict_risk(model, row):
    x_in = row[FEATURES].values.reshape(1, -1)
    return float(model.predict_proba(x_in)[0][1])

def generate_recommendations(player_row):
    recs = []
    rest_days = player_row.get('rest_index', np.nan)
    m28 = player_row.get('matches_last_28d', np.nan)
    mins = player_row.get('prev_minutes_played', np.nan)
    cum = player_row.get('cumulative_load', np.nan)
    acwr = player_row.get('acwr', np.nan)
    perf = player_row.get('prev_performance_delta', np.nan)

    if pd.notna(rest_days) and rest_days <= 3:
        recs.append("Increase recovery window before next start; current rest is in congestion zone.")
    if pd.notna(m28) and m28 >= 4:
        recs.append("Consider rotation in next fixture block; recent match density is elevated.")
    if pd.notna(mins) and mins >= 80:
        recs.append("Cap projected next-match minutes (for example 55-70) to reduce acute load spike.")
    if pd.notna(acwr) and acwr >= 1.3:
        recs.append("Prioritize load deloading this week; ACWR is above high-risk threshold.")
    if pd.notna(cum) and cum >= 5000:
        recs.append("Add low-intensity training day to offset cumulative season fatigue.")
    if pd.notna(perf) and perf < -0.15:
        recs.append("Monitor neuromuscular fatigue; performance drop suggests recovery deficit.")

    if len(recs) == 0:
        recs.append("Maintain current workload strategy; no immediate high-risk load signal detected.")
    return recs[:3]

def build_matchweek_alerts(df_season, model):
    latest_rows = (
        df_season
        .dropna(subset=FEATURES)
        .sort_values('match_date')
        .groupby('player_name', as_index=False)
        .tail(1)
        .copy()
    )
    if len(latest_rows) == 0:
        return latest_rows

    X = latest_rows[FEATURES].values
    probs = model.predict_proba(X)[:, 1]
    latest_rows['risk_probability'] = probs
    latest_rows['risk_level'] = latest_rows['risk_probability'].apply(lambda p: get_risk_level(p)[0])
    latest_rows['confidence'] = latest_rows['risk_probability'].apply(get_confidence_level)
    latest_rows['data_quality_missing'] = latest_rows[FEATURES].isna().sum(axis=1)
    latest_rows['recommendation'] = latest_rows.apply(
        lambda row: generate_recommendations(row)[0],
        axis=1
    )
    return latest_rows.sort_values('risk_probability', ascending=False).reset_index(drop=True)

def build_coach_brief_text(player_name, season, risk_prob, risk_label, confidence_label, recs):
    lines = [
        f"AthleteIQ Coach Briefing",
        f"Player: {player_name}",
        f"Season: {season}",
        f"Predicted Risk: {risk_prob:.1%} ({risk_label})",
        f"Model Confidence: {confidence_label}",
        "",
        "Top recommended actions:"
    ]
    for idx, rec in enumerate(recs, start=1):
        lines.append(f"{idx}. {rec}")
    return "\n".join(lines)


def styled_fig(figsize):
    with plt.rc_context(PLT_STYLE):
        fig, ax = plt.subplots(figsize=figsize)
    return fig, ax

def plot_acwr_timeline(player_df):
    with plt.rc_context(PLT_STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw={'height_ratios': [2, 1.2, 1]})
        fig.patch.set_facecolor('#1e2130')

        ax = axes[0]
        ax.fill_between(player_df['match_date'], player_df['acwr'].clip(0, 3),
                        alpha=0.15, color='#ff4d4d')
        ax.plot(player_df['match_date'], player_df['acwr'].clip(0, 3),
                color='#ff4d4d', linewidth=2.5, zorder=5)

        ax.axhspan(1.3, 3.0, alpha=0.06, color='#ff4d4d')
        ax.axhspan(0.0, 0.8, alpha=0.06, color='#3b82f6')
        ax.axhline(y=1.3, color='#ff4d4d', linestyle='--', linewidth=1.2,
                   alpha=0.7, label='High risk (1.3)')
        ax.axhline(y=0.8, color='#6b7280', linestyle='--', linewidth=1,
                   alpha=0.6, label='Underload (0.8)')

        high_risk = player_df[player_df['high_risk'] == 1]
        if len(high_risk) > 0:
            ax.scatter(high_risk['match_date'], high_risk['acwr'].clip(0, 3),
                       color='#ff4d4d', s=60, zorder=10, label='High risk match')

        ax.set_ylabel('ACWR', fontsize=9)
        ax.set_title('Acute:Chronic Workload Ratio', fontsize=10, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.set_ylim(0, min(player_df['acwr'].max() * 1.3, 3.5))
        ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        colors = ['#ff4d4d' if r == 1 else '#3b82f6' for r in player_df['high_risk']]
        ax2.bar(player_df['match_date'], player_df['minutes_played'],
                color=colors, alpha=0.85, width=2.5, zorder=5)
        ax2.set_ylabel('Minutes', fontsize=9)
        ax2.set_title('Minutes Played', fontsize=10, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')

        red_patch   = mpatches.Patch(color='#ff4d4d', alpha=0.85, label='High risk')
        blue_patch  = mpatches.Patch(color='#3b82f6', alpha=0.85, label='Low risk')
        ax2.legend(handles=[red_patch, blue_patch], loc='upper right', fontsize=8)

        ax3 = axes[2]
        pd_vals = player_df['performance_delta'].fillna(0)
        pos_colors = ['#22c55e' if v >= 0 else '#ff4d4d' for v in pd_vals]
        ax3.bar(player_df['match_date'], pd_vals, color=pos_colors, alpha=0.8, width=2.5)
        ax3.axhline(y=0, color='#6b7280', linewidth=1)
        ax3.set_ylabel('Perf Δ', fontsize=9)
        ax3.set_title('Performance Delta vs Season Avg', fontsize=10, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')

        plt.tight_layout(h_pad=0.8)
        return fig

def plot_shap_waterfall(model, X_input):
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_input)

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=X_input[0],
        feature_names=FEATURES
    )

    with plt.rc_context({**PLT_STYLE, 'figure.facecolor': '#1e2130'}):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        shap.waterfall_plot(explanation, show=False)
        plt.tight_layout()
    return fig

def plot_archetype_radar(archetype_name, cluster_means_named):
    features = ['pressures', 'duels', 'carries', 'minutes_played',
                'matches_last_28d', 'cumulative_load', 'rest_index']
    labels   = ['Pressures', 'Duels', 'Carries', 'Minutes',
                'Matches/28d', 'Season Load', 'Rest Index']

    summary = cluster_means_named[features]
    norm    = (summary - summary.min()) / (summary.max() - summary.min())

    if archetype_name not in norm.index:
        return None

    values = norm.loc[archetype_name].tolist()
    N      = len(features)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    values += values[:1]
    angles += angles[:1]

    color = ARCHETYPE_COLORS.get(archetype_name, '#3b82f6')

    with plt.rc_context({**PLT_STYLE, 'axes.facecolor': '#1e2130',
                         'figure.facecolor': '#1e2130'}):
        fig, ax = plt.subplots(figsize=(4.5, 4.5), subplot_kw=dict(polar=True))
        ax.set_facecolor('#1e2130')
        fig.patch.set_facecolor('#1e2130')

        ax.plot(angles, values, color=color, linewidth=2.5)
        ax.fill(angles, values, color=color, alpha=0.2)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=8, color='#9ca3af')
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75])
        ax.set_yticklabels(['', '', ''], size=6)
        ax.spines['polar'].set_color('#2d2f3e')
        ax.grid(color='#2d2f3e', linewidth=0.8)

        plt.tight_layout()
    return fig

def plot_risk_bars(current_archetype):
    archetypes = list(ARCHETYPE_RISK_RATES.keys())
    values     = list(ARCHETYPE_RISK_RATES.values())
    colors     = [ARCHETYPE_COLORS[a] for a in archetypes]
    alphas     = [1.0 if a == current_archetype else 0.35 for a in archetypes]

    with plt.rc_context(PLT_STYLE):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_facecolor('#1e2130')

        bars = ax.barh(archetypes, values, color=colors,
                       alpha=0.9, height=0.55, zorder=5)

        for bar, alpha, val, arch in zip(bars, alphas, values, archetypes):
            bar.set_alpha(alpha)
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f'{val:.1f}%', va='center', fontsize=9,
                    color='#e8eaed' if arch == current_archetype else '#6b7280',
                    fontweight='bold' if arch == current_archetype else 'normal')

        ax.set_xlabel('High Risk Match Rate (%)', fontsize=9)
        ax.set_title('Risk Rate by Archetype', fontsize=10, fontweight='bold')
        ax.set_xlim(0, 55)
        ax.grid(True, axis='x', alpha=0.3)
        ax.invert_yaxis()
        plt.tight_layout()
    return fig


def main():
    try:
        df = load_data()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    model      = load_model()
    model_metrics = load_model_metrics()
    km, scaler = fit_clustering(df)
    cm         = get_cluster_means(df, km, scaler)
    arch_map   = {c: assign_archetype(c, cm) for c in range(N_CLUSTERS)}

    with st.sidebar:
        st.markdown("""
        <div style="padding: 16px 0 20px 0; border-bottom: 1px solid #2d2f3e; margin-bottom: 20px;">
            <div style="font-size:1.4rem; font-weight:800; background: linear-gradient(135deg, #ff4d4d, #ff8c00);
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent; letter-spacing:-0.5px;">
                AthleteIQ
            </div>
            <div style="font-size:0.68rem; color:#4b5563; text-transform:uppercase;
                        letter-spacing:0.1em; margin-top:2px;">
                Risk Intelligence System
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Featured demo</div>', unsafe_allow_html=True)
        featured_labels = ["Manual selection"] + [p["label"] for p in FEATURED_DEMO_PLAYERS]
        featured_choice = st.selectbox(
            "",
            featured_labels,
            index=0,
            label_visibility="collapsed",
        )

        df_players = df['player_name'].unique()
        featured_player = None
        featured_season = None
        featured_blurb = ""
        if featured_choice != "Manual selection":
            chosen = next(p for p in FEATURED_DEMO_PLAYERS if p["label"] == featured_choice)
            mask = pd.Series(df['player_name']).str.contains(chosen["keyword"], case=False, na=False)
            names = df.loc[mask, 'player_name'].unique()
            if len(names) > 0:
                featured_player = names[0]
                featured_season = chosen["season"]
                featured_blurb = chosen["blurb"]

        st.markdown('<div class="section-title">Player</div>', unsafe_allow_html=True)
        all_players = sorted(df['player_name'].unique())
        default_player = featured_player if featured_player in all_players else all_players[0]
        player_index = all_players.index(default_player)
        player_name = st.selectbox(
            "",
            all_players,
            index=player_index,
            label_visibility="collapsed"
        )

        st.markdown('<div class="section-title" style="margin-top:16px;">Season</div>',
                    unsafe_allow_html=True)
        player_df_all = df[df['player_name'] == player_name].copy()
        valid_player_rows = player_df_all.dropna(subset=FEATURES)
        player_seasons = sorted(
            valid_player_rows['season_name']
            .dropna()
            .unique()
            .tolist()
        )
        if len(player_seasons) == 0:
            st.warning("No seasons with complete model features are available for this player.")
            return
        default_season = featured_season if (featured_season in player_seasons) else player_seasons[-1]
        season_index = player_seasons.index(default_season)
        season = st.selectbox(
            " ",
            player_seasons,
            index=season_index,
            label_visibility="collapsed"
        )

        st.markdown('<div class="section-title" style="margin-top:24px;">Database</div>',
                    unsafe_allow_html=True)

        stats = [
            ("Players",  f"{df['player_name'].nunique():,}"),
            ("Matches",  f"{df['match_id'].nunique():,}"),
            ("Records",  f"{len(df):,}"),
            ("Seasons",  str(df['season_name'].nunique())),
            ("League",   "La Liga"),
            ("Model",    "XGBoost"),
            ("ROC-AUC",  f"{model_metrics['roc_auc']:.3f}" if model_metrics['roc_auc'] else "N/A"),
        ]
        for label, val in stats:
            st.markdown(f"""
            <div class="sidebar-stat">
                <span class="sidebar-stat-label">{label}</span>
                <span class="sidebar-stat-value">{val}</span>
            </div>
            """, unsafe_allow_html=True)

        if featured_blurb:
            st.markdown(
                f"""
                <div style="margin-top:12px; padding:10px 12px; background:#252836;
                            border-radius:8px; border:1px solid #2d2f3e;">
                    <div style="font-size:0.7rem; color:#6b7280; text-transform:uppercase;
                                letter-spacing:0.08em; margin-bottom:4px;">Demo story</div>
                    <div style="font-size:0.78rem; color:#9ca3af; line-height:1.5;">
                        {featured_blurb}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("""
        <div style="margin-top:24px; padding:12px; background:#252836;
                    border-radius:8px; border:1px solid #2d2f3e;">
            <div style="font-size:0.68rem; color:#6b7280; text-transform:uppercase;
                        letter-spacing:0.08em; margin-bottom:8px;">Methodology</div>
            <div style="font-size:0.75rem; color:#9ca3af; line-height:1.5;">
                ACWR · Murray et al. (2017)<br>
                SMOTE · Chawla et al. (2002)<br>
                SHAP · Lundberg & Lee (2017)
            </div>
        </div>
        """, unsafe_allow_html=True)

    player_df = df[
        (df['player_name'] == player_name) &
        (df['season_name'] == season)
    ].sort_values('match_date')

    if len(player_df) == 0:
        st.warning(f"No data for {player_name} in {season}.")
        return

    player_df_complete = player_df.dropna(subset=FEATURES)
    if len(player_df_complete) == 0:
        st.warning(f"Insufficient model feature data for {player_name} in {season}.")
        return

    latest   = player_df_complete.iloc[-1]
    X_latest = latest[FEATURES].values.reshape(1, -1)

    risk_prob             = model.predict_proba(X_latest)[0][1]
    risk_label, risk_color = get_risk_level(risk_prob)
    confidence_label = get_confidence_level(risk_prob)
    missing_features = int(latest[FEATURES].isna().sum())

    cluster_row = latest[CLUSTER_FEATURES]
    if not cluster_row.isna().any():
        X_cl       = scaler.transform(cluster_row.values.reshape(1, -1))
        cluster_id = km.predict(X_cl)[0]
        archetype  = arch_map[cluster_id]
    else:
        archetype = 'Unknown'

    arch_color = ARCHETYPE_COLORS.get(archetype, '#6b7280')

    col_brand, col_player = st.columns([1, 3])

    with col_brand:
        st.markdown("""
        <div class="brand-header">
            <div>
                <div class="brand-title">AthleteIQ</div>
                <div class="brand-sub">Player Risk Intelligence</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_player:
        st.markdown(f"""
        <div style="padding-top: 12px;">
            <div class="player-header">{player_name}</div>
            <div class="player-meta">
                {season} &nbsp;·&nbsp; {player_df['team_name'].iloc[0]}
                &nbsp;·&nbsp; {len(player_df)} appearances
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns([1.4, 1, 1, 1, 1])

    with c1:
        st.markdown(f"""
        <div class="risk-gauge-container" style="border-top-color: {risk_color};">
            <div class="risk-prob-value" style="color: {risk_color};">{risk_prob:.0%}</div>
            <div class="risk-prob-label">Risk Probability</div>
            <div style="margin-top:10px;">
                <span style="background:{risk_color}22; color:{risk_color};
                             padding:4px 14px; border-radius:20px; font-size:0.78rem;
                             font-weight:700; letter-spacing:0.06em;">
                    {risk_label}
                </span>
            </div>
            <div class="kpi-sub" style="margin-top:10px;">High risk threshold: ACWR &gt; 1.3</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Archetype</div>
                <div class="kpi-value" style="font-size:1.15rem; line-height:1.25;">{archetype}</div>
                <div class="kpi-sub">K-means load profile segment</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        season_risk = player_df['high_risk'].mean() * 100
        st.metric("Season Risk Rate", f"{season_risk:.1f}%")

    with c4:
        avg_mins = player_df['minutes_played'].mean()
        st.metric("Avg Minutes", f"{avg_mins:.0f}")

    with c5:
        n_high = int(player_df['high_risk'].sum())
        st.metric("High Risk Matches", f"{n_high} / {len(player_df)}")

    st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "  Season Timeline  ",
        "  Risk Explanation  ",
        "  Archetype Profile  ",
        "  Scenario Lab  ",
        "  Compare Players  ",
        "  Matchweek Alerts  "
    ])

    with tab1:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)

        latest_acwr  = latest.get('acwr', np.nan)
        latest_rest  = latest.get('rest_index', np.nan)
        latest_acute = latest.get('acute_load_7d', np.nan)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pre-match ACWR proxy",
                  f"{latest_acwr:.2f}" if pd.notna(latest_acwr) else "N/A",
                  delta="above threshold" if pd.notna(latest_acwr) and latest_acwr > 1.3 else "within range",
                  delta_color="inverse")
        m2.metric("Days Rest (Last)",
                  f"{int(latest_rest)}" if pd.notna(latest_rest) else "N/A")
        m3.metric("Acute Load 7d",
                  f"{latest_acute:.0f}" if pd.notna(latest_acute) else "N/A")
        m4.metric("Cumulative Load",
                  f"{latest.get('cumulative_load', 0):.0f}",
                  help="Cumulative workload index (MLU) accumulated across the season.")
        st.caption("High risk definition: ACWR > 1.3. Cumulative Load is the season-long workload index (MLU).")

        st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

        if 'acwr' in player_df.columns:
            fig = plot_acwr_timeline(player_df)
            st.pyplot(fig, use_container_width=True)
            plt.close()

        st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Match Log</div>', unsafe_allow_html=True)

        display_cols = ['match_date', 'minutes_played', 'acwr', 'rest_index',
                        'acute_load_7d', 'chronic_load_28d', 'performance_delta', 'high_risk']
        existing     = [c for c in display_cols if c in player_df.columns]

        log_df = (
            player_df[existing]
            .sort_values('match_date', ascending=False)
            .rename(columns={'high_risk': 'risk_flag', 'match_date': 'date',
                             'minutes_played': 'mins', 'rest_index': 'rest_days',
                             'acute_load_7d': 'acute_7d', 'chronic_load_28d': 'chronic_28d',
                             'performance_delta': 'perf_delta'})
            .reset_index(drop=True)
        )

        st.dataframe(log_df, use_container_width=True, height=280)

    with tab2:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1.6])

        with col_left:
            st.markdown('<div class="section-title">Feature Values — Pre-Match Snapshot</div>',
                        unsafe_allow_html=True)

            feat_df = pd.DataFrame({
                'Feature': FEATURES,
                'Value':   [round(latest[f], 2) if pd.notna(latest[f]) else None for f in FEATURES],
            })

            avg_df = player_df[FEATURES].mean().round(2)
            feat_df['Season Avg'] = [avg_df[f] for f in FEATURES]
            feat_df['vs Avg']     = (feat_df['Value'] - feat_df['Season Avg']).round(2)

            st.dataframe(feat_df, use_container_width=True, hide_index=True, height=320)

            st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">Key Risk Drivers</div>',
                        unsafe_allow_html=True)

            rest_val = latest.get('rest_index', np.nan)
            m28_val  = latest.get('matches_last_28d', np.nan)
            cum_val  = latest.get('cumulative_load', np.nan)

            if pd.notna(rest_val) and rest_val <= 3:
                st.markdown(f"""<div class="insight-box"><p>
                    <strong>Congestion flag:</strong> Only {int(rest_val)} days rest since last match.
                    Less than 3 days is a critical congestion threshold.
                </p></div>""", unsafe_allow_html=True)

            if pd.notna(m28_val) and m28_val >= 4:
                st.markdown(f"""<div class="insight-box"><p>
                    <strong>Volume flag:</strong> {int(m28_val)} matches in the last 28 days.
                    Schedule density is a primary injury risk driver in this model.
                </p></div>""", unsafe_allow_html=True)

            if pd.notna(cum_val) and cum_val > 5000:
                st.markdown(f"""<div class="insight-box"><p>
                    <strong>Fatigue flag:</strong> Cumulative season load of {cum_val:.0f} MLU.
                    High season-long fatigue compounds match-to-match risk.
                </p></div>""", unsafe_allow_html=True)

        with col_right:
            st.markdown('<div class="section-title">SHAP Explanation — Why This Prediction?</div>',
                        unsafe_allow_html=True)
            try:
                fig = plot_shap_waterfall(model, X_latest)
                st.pyplot(fig, use_container_width=True)
                plt.close()
            except Exception:
                st.info("SHAP explanation unavailable for this record.")

            st.markdown("""
            <div style="margin-top:12px; padding:12px 16px; background:#252836;
                        border-radius:8px; border:1px solid #2d2f3e;">
                <div style="font-size:0.72rem; color:#6b7280; text-transform:uppercase;
                            letter-spacing:0.08em; margin-bottom:6px;">How to read this</div>
                <div style="font-size:0.78rem; color:#9ca3af; line-height:1.6;">
                    Red bars push the prediction <strong style="color:#ff4d4d;">toward high risk</strong>.
                    Blue bars push <strong style="color:#3b82f6;">toward low risk</strong>.
                    Bar width = magnitude of impact. E[f(x)] is the model baseline.
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">Decision Support</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="insight-box"><p>
                    <strong>Prediction confidence:</strong> {confidence_label}.<br>
                    <strong>Data quality:</strong> {missing_features} missing feature(s) in pre-match snapshot.
                </p></div>
                """,
                unsafe_allow_html=True
            )
            for rec in generate_recommendations(latest):
                st.markdown(
                    f"""<div class="insight-box"><p><strong>Suggested action:</strong> {rec}</p></div>""",
                    unsafe_allow_html=True
                )

    with tab3:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)

        col_head, _ = st.columns([2, 1])
        with col_head:
            st.markdown(f"""
            <div style="background:{arch_color}14; border:1px solid {arch_color}44;
                        border-left: 4px solid {arch_color}; border-radius:10px;
                        padding:20px 24px; margin-bottom:24px;">
                <div style="font-size:1.1rem; font-weight:700; color:{arch_color};
                            margin-bottom:6px;">{archetype}</div>
                <div style="font-size:0.85rem; color:#9ca3af; line-height:1.6;">
                    {ARCHETYPE_DESCRIPTIONS.get(archetype, '')}
                </div>
                <div style="margin-top:12px; font-size:0.78rem; color:#6b7280;">
                    Risk rate for this archetype:&nbsp;
                    <strong style="color:{arch_color}; font-size:1rem;">
                        {ARCHETYPE_RISK_RATES.get(archetype, 0):.1f}%
                    </strong>
                    &nbsp;of match appearances in high-risk window
                </div>
            </div>
            """, unsafe_allow_html=True)

        col_radar, col_bars = st.columns([1, 1.4])

        with col_radar:
            st.markdown('<div class="section-title">Load Profile Radar</div>',
                        unsafe_allow_html=True)
            cm_named        = cm.copy()
            cm_named.index  = [arch_map[c] for c in cm_named.index]
            fig = plot_archetype_radar(archetype, cm_named)
            if fig:
                st.pyplot(fig, use_container_width=True)
                plt.close()

        with col_bars:
            st.markdown('<div class="section-title">Risk Rate vs All Archetypes</div>',
                        unsafe_allow_html=True)
            fig = plot_risk_bars(archetype)
            st.pyplot(fig, use_container_width=True)
            plt.close()

        st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">All Players in This Archetype</div>',
                    unsafe_allow_html=True)

        df_cluster_all  = df[CLUSTER_FEATURES + ['player_name', 'team_name',
                                                   'season_name', 'high_risk']].dropna()
        labels_all      = km.predict(scaler.transform(df_cluster_all[CLUSTER_FEATURES].values))
        df_cluster_all['archetype'] = [arch_map[l] for l in labels_all]

        same_arch = (
            df_cluster_all[df_cluster_all['archetype'] == archetype]
            .groupby('player_name')
            .agg(risk_rate=('high_risk', 'mean'),
                 appearances=('high_risk', 'count'),
                 team=('team_name', lambda x: x.mode()[0]))
            .sort_values('risk_rate', ascending=False)
            .head(20)
        )
        same_arch['risk_rate'] = (same_arch['risk_rate'] * 100).round(1).astype(str) + '%'
        same_arch = same_arch.rename(columns={
            'risk_rate': 'Risk Rate', 'appearances': 'Appearances', 'team': 'Team'
        })
        st.dataframe(same_arch, use_container_width=True, height=280)

    with tab4:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">What-if Risk Simulator</div>', unsafe_allow_html=True)
        st.caption("Adjust key workload inputs and estimate pre-match risk impact.")

        s1, s2, s3, s4 = st.columns(4)
        sim_minutes = s1.slider("Previous match minutes", min_value=0, max_value=120, value=int(np.clip(latest['prev_minutes_played'], 0, 120)))
        sim_rest = s2.slider("Rest days", min_value=0, max_value=14, value=int(np.clip(latest.get('rest_index', 3) if pd.notna(latest.get('rest_index', np.nan)) else 3, 0, 14)))
        sim_m28 = s3.slider("Matches last 28d", min_value=0, max_value=8, value=int(np.clip(latest.get('matches_last_28d', 2), 0, 8)))
        sim_cum = s4.slider("Cumulative load", min_value=0, max_value=9000, value=int(np.clip(latest.get('cumulative_load', 0), 0, 9000)), step=50)

        sim_row = latest.copy()
        sim_row['prev_minutes_played'] = sim_minutes
        sim_row['rest_index'] = sim_rest
        sim_row['matches_last_28d'] = sim_m28
        sim_row['cumulative_load'] = sim_cum

        current_prob = predict_risk(model, latest)
        sim_prob = predict_risk(model, sim_row)
        delta = sim_prob - current_prob
        delta_text = f"{delta:+.1%}"
        delta_color = "#ff4d4d" if delta > 0 else "#22c55e"
        sim_label, sim_color = get_risk_level(sim_prob)

        r1, r2, r3 = st.columns(3)
        r1.metric("Current risk", f"{current_prob:.1%}")
        r2.metric("Scenario risk", f"{sim_prob:.1%}", delta=delta_text)
        r3.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Scenario level</div>
                <div class="kpi-value" style="color:{sim_color};">{sim_label}</div>
                <div class="kpi-sub" style="color:{delta_color};">Change vs current: {delta_text}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with tab5:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Side-by-Side Risk Comparison</div>', unsafe_allow_html=True)
        st.caption("Compare pre-match risk and load profile between two players in the same season.")

        cmp_col1, cmp_col2 = st.columns(2)
        with cmp_col1:
            p1 = st.selectbox("Player A", all_players, index=all_players.index(player_name))
        with cmp_col2:
            p2_default = 0 if all_players[0] != p1 else min(1, len(all_players) - 1)
            p2 = st.selectbox("Player B", all_players, index=p2_default)

        def latest_player_row(pname):
            pdf = df[(df['player_name'] == pname) & (df['season_name'] == season)].sort_values('match_date')
            pdf = pdf.dropna(subset=FEATURES)
            if len(pdf) == 0:
                return None
            return pdf.iloc[-1]

        row_a = latest_player_row(p1)
        row_b = latest_player_row(p2)

        if row_a is None or row_b is None:
            st.info("At least one selected player has insufficient data in this season.")
        else:
            prob_a = predict_risk(model, row_a)
            prob_b = predict_risk(model, row_b)
            label_a, color_a = get_risk_level(prob_a)
            label_b, color_b = get_risk_level(prob_b)

            cpa, cpb = st.columns(2)
            with cpa:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{p1}</div>
                        <div class="kpi-value" style="color:{color_a};">{prob_a:.1%}</div>
                        <div class="kpi-sub">{label_a} · {get_confidence_level(prob_a)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with cpb:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{p2}</div>
                        <div class="kpi-value" style="color:{color_b};">{prob_b:.1%}</div>
                        <div class="kpi-sub">{label_b} · {get_confidence_level(prob_b)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            compare_df = pd.DataFrame({
                'Feature': FEATURES,
                p1: [round(row_a[f], 3) for f in FEATURES],
                p2: [round(row_b[f], 3) for f in FEATURES],
            })
            compare_df['Delta (A-B)'] = (compare_df[p1] - compare_df[p2]).round(3)
            st.dataframe(compare_df, use_container_width=True, hide_index=True, height=330)

    with tab6:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Automated Matchweek Risk Board</div>', unsafe_allow_html=True)
        st.caption("Ranks players by pre-match predicted risk in the selected season and provides first-action guidance.")

        season_df = df[df['season_name'] == season].copy()
        alert_df = build_matchweek_alerts(season_df, model)

        if len(alert_df) == 0:
            st.info("No complete player feature rows available for alerts in this season.")
        else:
            threshold = st.slider("Alert threshold", min_value=0.30, max_value=0.90, value=0.60, step=0.01)
            high_alerts = alert_df[alert_df['risk_probability'] >= threshold].copy()
            high_alerts['risk_pct'] = (high_alerts['risk_probability'] * 100).round(1).astype(str) + '%'

            a1, a2, a3 = st.columns(3)
            a1.metric("Players monitored", f"{len(alert_df)}")
            a2.metric("Alerts above threshold", f"{len(high_alerts)}")
            a3.metric("Highest risk", f"{alert_df['risk_probability'].max():.1%}")

            display_cols = [
                'player_name', 'team_name', 'risk_pct', 'risk_level',
                'confidence', 'prev_minutes_played', 'rest_index', 'matches_last_28d', 'recommendation'
            ]
            table_df = high_alerts.rename(columns={
                'player_name': 'Player',
                'team_name': 'Team',
                'risk_level': 'RiskLevel',
                'confidence': 'Confidence',
                'prev_minutes_played': 'PrevMinutes',
                'rest_index': 'RestDays',
                'matches_last_28d': 'MatchesLast28d',
                'recommendation': 'FirstAction'
            })
            table_df = table_df.rename(columns={'risk_pct': 'Risk'})

            if len(table_df) == 0:
                st.success("No players currently exceed the selected threshold.")
            else:
                st.dataframe(
                    table_df[['Player', 'Team', 'Risk', 'RiskLevel', 'Confidence', 'PrevMinutes', 'RestDays', 'MatchesLast28d', 'FirstAction']],
                    use_container_width=True,
                    height=320
                )

            export_df = alert_df.copy()
            export_df['risk_probability'] = (export_df['risk_probability'] * 100).round(2)
            export_df = export_df[[
                'player_name', 'team_name', 'season_name', 'risk_probability',
                'risk_level', 'confidence', 'prev_minutes_played', 'rest_index',
                'matches_last_28d', 'recommendation'
            ]]
            csv_bytes = export_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "Download full risk board (CSV)",
                data=csv_bytes,
                file_name=f"athleteiq_risk_board_{season.replace('/', '-')}.csv",
                mime="text/csv"
            )

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Export Briefing</div>', unsafe_allow_html=True)
    coach_brief = build_coach_brief_text(
        player_name=player_name,
        season=season,
        risk_prob=risk_prob,
        risk_label=risk_label,
        confidence_label=confidence_label,
        recs=generate_recommendations(latest)
    )
    st.download_button(
        "Download player coach briefing (TXT)",
        data=coach_brief,
        file_name=f"athleteiq_brief_{player_name.replace(' ', '_')}_{season.replace('/', '-')}.txt",
        mime="text/plain"
    )

    st.markdown("""
    <div class="footer-bar">
        <div class="footer-text">
            AthleteIQ &nbsp;·&nbsp; StatsBomb Open Data La Liga 2015–2020
            &nbsp;·&nbsp; IE University — AI: Machine Learning Foundations
        </div>
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <span class="badge">XGBoost ROC-AUC 0.929 (Temporal)</span>
            <span class="badge">Decision Support + Scenario Lab</span>
            <span class="badge">Matchweek Alerts + Exports</span>
            <span class="badge">ACWR · Murray et al. 2017</span>
            <span class="badge">SHAP · Lundberg & Lee 2017</span>
            <span class="badge">SMOTE · Chawla et al. 2002</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()