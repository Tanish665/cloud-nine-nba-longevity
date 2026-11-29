"""Rookie Longevity Scout — CIS 412 Team Cloud Nine.

Streamlit app that predicts whether an NBA rookie will last 5+ years in the league.
It rebuilds the exact pipeline from our notebook (same cleaning, features, split and
GridSearchCV-tuned hyperparameters read from model_config.json).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score, recall_score,
                             roc_auc_score, roc_curve)

import model_utils as mu

ROOT = Path(__file__).parent
BLUE, ORANGE, TEAL, INK, MUTED = "#1F5AA6", "#E8762C", "#2E9E8F", "#1B2333", "#5B6577"
TIER_STYLE = {
    "High confidence": ("#1F5AA6", "Invest: prioritize for a second contract and long-term development spend."),
    "Monitor": ("#C9A227", "Develop: keep on the roster with a targeted development plan; re-evaluate next season."),
    "At risk": ("#E8762C", "Caution: avoid long-term guarantees; consider short or non-guaranteed deals."),
}

st.set_page_config(page_title="Rookie Longevity Scout · Cloud Nine", page_icon="🏀", layout="wide")

st.markdown(f"""
<style>
  .block-container {{padding-top: 1.6rem; max-width: 1250px;}}
  .hero {{background: linear-gradient(120deg, #0E1E3A 0%, #1F5AA6 100%); color: white; padding: 1.4rem 1.8rem;
          border-radius: 14px; margin-bottom: 1.2rem;}}
  .hero h1 {{color: white; font-size: 2.0rem; margin: 0 0 .25rem 0;}}
  .hero p {{color: #D6E2F5; margin: 0; font-size: 1.02rem;}}
  .hero .accent {{color: {ORANGE}; font-weight: 700;}}
  .card {{border: 1px solid #E6E9EF; border-radius: 12px; padding: 1rem 1.1rem; background: #FFFFFF;}}
  .kpi-label {{color: {MUTED}; font-size: .82rem; text-transform: uppercase; letter-spacing: .04em;}}
  .kpi-value {{color: {INK}; font-size: 1.9rem; font-weight: 700; line-height: 1.2;}}
  .kpi-note {{color: {MUTED}; font-size: .8rem;}}
  .tier {{border-radius: 12px; padding: 1rem 1.2rem; color: white;}}
  .tier h3 {{color: white; margin: 0 0 .3rem 0;}}
  section[data-testid="stSidebar"] {{background: #0E1E3A;}}
  section[data-testid="stSidebar"] * {{color: #E9EEF7 !important;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & model
@st.cache_data
def load_data():
    raw = mu.load_raw(ROOT / "data" / "nba_logreg.csv")
    df, log = mu.clean(raw)
    return mu.add_features(df), log


@st.cache_resource
def train_model():
    df, _ = load_data()
    cfg = mu.load_config(ROOT / "model_config.json")
    X_train, X_test, y_train, y_test = mu.split(df)
    model = mu.build_final_model(cfg["params"]).fit(X_train, y_train)
    return model, cfg, (X_train, X_test, y_train, y_test)


df, clean_log = load_data()
model, cfg, (X_train, X_test, y_train, y_test) = train_model()
p_test = model.predict_proba(X_test)[:, 1]
BASE_RATE = cfg["baseline_rate"]


def kpi(col, label, value, note=""):
    col.markdown(f"<div class='card'><div class='kpi-label'>{label}</div>"
                 f"<div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>",
                 unsafe_allow_html=True)


def contributions(row):
    """Per-feature contribution to the log-odds (coefficient x standardized value)."""
    scaler, lr = model.named_steps["scale"], model.named_steps["model"]
    z = (row[mu.MODEL_FEATURES].values.astype(float) - scaler.mean_) / scaler.scale_
    return pd.Series(lr.coef_[0] * z, index=mu.MODEL_FEATURES)


def gauge(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "font": {"size": 46, "color": INK}},
        gauge={"axis": {"range": [0, 100], "tickcolor": MUTED},
               "bar": {"color": INK, "thickness": 0.28},
               "steps": [{"range": [0, 50], "color": "#FBE3D3"}, {"range": [50, 75], "color": "#F6ECC8"},
                         {"range": [75, 100], "color": "#D5E2F4"}],
               "threshold": {"line": {"color": ORANGE, "width": 3}, "value": BASE_RATE * 100}}))
    fig.update_layout(height=250, margin=dict(l=35, r=45, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def predict_frame(base_df):
    feats = mu.add_features(base_df)
    probs = model.predict_proba(feats[mu.MODEL_FEATURES])[:, 1]
    out = base_df.copy()
    out["P(5+ yrs)"] = probs.round(3)
    out["Tier"] = [mu.tier(p) for p in probs]
    return out


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("## 🏀 Rookie Longevity Scout")
page = st.sidebar.radio("Navigate", ["Scout a rookie", "Model performance", "Data explorer",
                                     "Batch scoring", "About the project"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model:** Tuned Logistic Regression  \n**Test ROC-AUC:** {roc_auc_score(y_test, p_test):.3f}  \n"
                    f"**Trained on:** {len(X_train):,} rookies  \n**Team:** Cloud Nine · CIS 412")

st.markdown("<div class='hero'><h1>Rookie Longevity Scout</h1>"
            "<p>Will this rookie last <span class='accent'>5+ years</span> in the NBA? "
            "A decision-support tool for front offices, built on 1,288 rookie seasons.</p></div>",
            unsafe_allow_html=True)

# ---------------------------------------------------------------- page: scout
if page == "Scout a rookie":
    names = ["League-median rookie"] + sorted(df["Name"].unique())
    pick = st.selectbox("Start from a real player in the dataset, or edit the numbers to scout a new rookie",
                        names, index=0)
    if pick == "League-median rookie":
        src = df[mu.BASE_FEATURES].median()
    else:
        src = df.loc[df["Name"] == pick, mu.BASE_FEATURES].iloc[0]

    def num(col, feat, lo, hi, step, fmt="%.1f"):
        return col.number_input(mu.FEATURE_LABELS[feat], min_value=float(lo), max_value=float(hi),
                                value=float(np.clip(src[feat], lo, hi)), step=step, format=fmt, key=f"{pick}-{feat}")

    result_box = st.container()
    inputs = st.expander("Rookie-season stats (per game unless noted): edit any value", expanded=True)
    c1, c2, c3 = inputs.columns(3)
    with c1:
        st.markdown("**Availability & role**")
        gp = c1.slider("Games played (of 82)", 1, 82, int(src["GP"]), key=f"{pick}-GP")
        vals = {"GP": gp, "MIN": num(c1, "MIN", 1, 48, 0.5), "PTS": num(c1, "PTS", 0, 40, 0.5),
                "AST": num(c1, "AST", 0, 15, 0.1), "TOV": num(c1, "TOV", 0, 6, 0.1)}
    with c2:
        st.markdown("**Shooting**")
        vals.update({"FGA": num(c2, "FGA", 0, 30, 0.1), "FG%": num(c2, "FG%", 0, 100, 0.5),
                     "3PA": num(c2, "3PA", 0, 12, 0.1), "3P%": num(c2, "3P%", 0, 100, 0.5),
                     "FTA": num(c2, "FTA", 0, 15, 0.1), "FT%": num(c2, "FT%", 0, 100, 0.5)})
    with c3:
        st.markdown("**Rebounding & defense**")
        vals.update({"OREB": num(c3, "OREB", 0, 8, 0.1), "DREB": num(c3, "DREB", 0, 15, 0.1),
                     "STL": num(c3, "STL", 0, 4, 0.1), "BLK": num(c3, "BLK", 0, 5, 0.1)})

    row = mu.add_features(pd.DataFrame([vals])[mu.BASE_FEATURES]).iloc[0]
    prob = float(model.predict_proba(pd.DataFrame([row[mu.MODEL_FEATURES]]))[0, 1])
    t = mu.tier(prob)
    color, action = TIER_STYLE[t]

    g1, g2 = result_box.columns([1.1, 1])
    with g1:
        st.markdown("#### Probability of a 5+ year career")
        st.plotly_chart(gauge(prob), width="stretch")
        st.caption(f"Orange marker = league base rate ({BASE_RATE:.0%}). Bands: At risk < 50% · Monitor 50–75% · High confidence ≥ 75%.")
    with g2:
        rate = cfg["tiers_test"][t]["rate"]
        st.markdown(f"<div class='tier' style='background:{color}'><h3>{t}</h3>{action}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"""
<div class='card' style='margin-top:.8rem'>
<div class='kpi-label'>How this tier performed on unseen players</div>
<div class='kpi-value'>{rate:.0%}</div>
<div class='kpi-note'>of test-set rookies in the <b>{t}</b> tier actually lasted 5+ years (league average {BASE_RATE:.0%}).</div>
</div>""", unsafe_allow_html=True)
        if pick != "League-median rookie":
            actual = int(df.loc[df["Name"] == pick, mu.TARGET].iloc[0])
            st.info(f"Recorded outcome for {pick}: **{'5+ years' if actual else 'under 5 years'}**"
                    + (" — note that players drafted 2013–16 may be labelled under 5 years only because their careers were still in progress." if not actual else ""))

    st.markdown("#### What is driving this prediction?")
    contrib = contributions(row).sort_values()
    top = pd.concat([contrib.head(5), contrib.tail(5)]).drop_duplicates()
    fig = go.Figure(go.Bar(x=top.values, y=[mu.FEATURE_LABELS[i] for i in top.index], orientation="h",
                           marker_color=[BLUE if v > 0 else ORANGE for v in top.values],
                           hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=30), plot_bgcolor="white",
                      xaxis=dict(title="Pushes toward < 5 years  ←   contribution   →  pushes toward 5+ years",
                                 gridcolor="#E6E9EF", zeroline=True, zerolinecolor=MUTED))
    st.plotly_chart(fig, width="stretch")
    st.caption("Contributions are relative to the average rookie in our training data. Features overlap "
               "(e.g. minutes and total minutes), so read them together rather than one at a time.")

    with st.expander("Compare with typical rookies"):
        comp_cols = ["GP", "MIN", "PTS", "TOTAL_MIN", "TS%", "REB_PER36", "AST", "STL", "BLK"]
        comp = pd.DataFrame({
            "This rookie": row[comp_cols].astype(float),
            "Median 5+ yr rookie": df.loc[df[mu.TARGET] == 1, comp_cols].median(),
            "Median < 5 yr rookie": df.loc[df[mu.TARGET] == 0, comp_cols].median(),
        })
        comp.index = [mu.FEATURE_LABELS[c] for c in comp_cols]
        st.dataframe(comp.style.format("{:.1f}"), width="stretch")

# ---------------------------------------------------------------- page: performance
elif page == "Model performance":
    pred = (p_test >= 0.5).astype(int)
    k = st.columns(4)
    kpi(k[0], "Test ROC-AUC", f"{roc_auc_score(y_test, p_test):.3f}", "Baseline = 0.500 · CV = 0.767")
    kpi(k[1], "Precision · 5+ yrs", f"{precision_score(y_test, pred):.1%}", "Predicted 5+ yrs that were right")
    kpi(k[2], "Recall · < 5 yrs", f"{recall_score(y_test, pred, pos_label=0):.1%}", "Short careers flagged early")
    kpi(k[3], "Accuracy", f"{accuracy_score(y_test, pred):.1%}", f"Baseline = {BASE_RATE:.1%}")
    st.write("")

    a, b = st.columns(2)
    with a:
        fpr, tpr, _ = roc_curve(y_test, p_test)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=BLUE, width=3),
                                 name=f"Logistic Regression (AUC {roc_auc_score(y_test, p_test):.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#AAB2C0", dash="dash"),
                                 name="Random guess (AUC 0.500)"))
        fig.update_layout(title="ROC curve · held-out test set", height=420, plot_bgcolor="white",
                          xaxis=dict(title="False positive rate", gridcolor="#E6E9EF"),
                          yaxis=dict(title="True positive rate", gridcolor="#E6E9EF"),
                          legend=dict(x=0.35, y=0.08), margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        cm = confusion_matrix(y_test, pred)
        labels = [["True negative", "False positive"], ["False negative", "True positive"]]
        text = [[f"<b>{cm[i][j]}</b><br>{labels[i][j]}" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=cm, x=["Pred < 5 yrs", "Pred 5+ yrs"], y=["Actual < 5 yrs", "Actual 5+ yrs"],
                                   text=text, texttemplate="%{text}", textfont=dict(size=16),
                                   colorscale="Blues", showscale=False))
        fig.update_layout(title=f"Confusion matrix · test set (n={len(y_test)})", height=420,
                          yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Decision tiers on unseen players")
    tiers = pd.DataFrame(cfg["tiers_test"]).T.rename(columns={"players": "Players", "rate": "Actually lasted 5+ yrs"})
    fig = go.Figure(go.Bar(x=tiers.index, y=tiers["Actually lasted 5+ yrs"] * 100,
                           marker_color=[TIER_STYLE[t][0] for t in tiers.index],
                           text=[f"{v:.0%}<br>({int(n)} players)" for v, n in zip(tiers.iloc[:, 1], tiers.iloc[:, 0])],
                           textposition="outside"))
    fig.add_hline(y=BASE_RATE * 100, line_dash="dash", line_color=ORANGE,
                  annotation_text=f"League base rate {BASE_RATE:.0%}", annotation_position="top right")
    fig.update_layout(height=380, plot_bgcolor="white", yaxis=dict(range=[0, 110], title="%", gridcolor="#E6E9EF"),
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### All models on the test set")
    tm = ROOT / "figures" / "test_metrics.csv"
    if tm.exists():
        st.dataframe(pd.read_csv(tm, index_col=0).style.format("{:.3f}").highlight_max(axis=0, color="#D5E2F4"),
                     width="stretch")
    st.caption("Logistic Regression was chosen for the highest ROC-AUC, highest precision on 5+ yr players and "
               "highest recall on short careers: the two errors that matter most to a front office.")

# ---------------------------------------------------------------- page: explorer
elif page == "Data explorer":
    k = st.columns(4)
    kpi(k[0], "Rookies (clean)", f"{clean_log['clean_rows']:,}", f"from {clean_log['raw_rows']:,} raw rows")
    kpi(k[1], "Lasted 5+ years", f"{df[mu.TARGET].mean():.0%}", "Moderate class imbalance")
    kpi(k[2], "Rows removed", f"{clean_log['exact_duplicates_removed'] + clean_log['conflicting_label_rows_removed']}",
        "Duplicates + contradictory labels")
    kpi(k[3], "Features used", f"{len(mu.MODEL_FEATURES)}", "15 box-score + 6 engineered")
    st.write("")

    opts = {mu.FEATURE_LABELS[c]: c for c in mu.MODEL_FEATURES}
    e1, e2 = st.columns(2)
    with e1:
        f = opts[st.selectbox("Distribution of", list(opts), index=list(opts).index("Total season minutes"))]
        fig = go.Figure()
        for lab, val, c in [("< 5 yrs", 0, ORANGE), ("5+ yrs", 1, BLUE)]:
            fig.add_trace(go.Box(y=df.loc[df[mu.TARGET] == val, f], name=lab, marker_color=c, boxmean=True))
        fig.update_layout(height=420, plot_bgcolor="white", showlegend=False,
                          yaxis=dict(title=mu.FEATURE_LABELS[f], gridcolor="#E6E9EF"), margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
    with e2:
        xa = opts[st.selectbox("Scatter: x-axis", list(opts), index=list(opts).index("Games played"))]
        ya = opts[st.selectbox("Scatter: y-axis", list(opts), index=list(opts).index("Points per game"))]
        fig = go.Figure()
        for lab, val, c in [("< 5 yrs", 0, ORANGE), ("5+ yrs", 1, BLUE)]:
            s = df[df[mu.TARGET] == val]
            fig.add_trace(go.Scatter(x=s[xa], y=s[ya], mode="markers", name=lab, text=s["Name"],
                                     marker=dict(color=c, size=7, opacity=0.6, line=dict(color="white", width=1)),
                                     hovertemplate="%{text}<br>%{x}, %{y}<extra></extra>"))
        fig.update_layout(height=340, plot_bgcolor="white", margin=dict(t=20),
                          xaxis=dict(title=mu.FEATURE_LABELS[xa], gridcolor="#E6E9EF"),
                          yaxis=dict(title=mu.FEATURE_LABELS[ya], gridcolor="#E6E9EF"))
        st.plotly_chart(fig, width="stretch")

    q = st.text_input("Search players")
    view = df[["Name"] + mu.BASE_FEATURES + [mu.TARGET]]
    if q:
        view = view[view["Name"].str.contains(q, case=False)]
    st.dataframe(view, width="stretch", height=320)

# ---------------------------------------------------------------- page: batch
elif page == "Batch scoring":
    st.markdown("Score an entire draft class at once. Upload a CSV with these 15 columns "
                "(per-game rookie stats; `Name` is optional):")
    st.code(", ".join(mu.BASE_FEATURES))
    template = df[["Name"] + mu.BASE_FEATURES].sample(10, random_state=1)
    st.download_button("Download a sample CSV", template.to_csv(index=False), "rookie_template.csv", "text/csv")
    up = st.file_uploader("Upload rookies CSV", type="csv")
    if up is not None:
        new = pd.read_csv(up)
        missing = [c for c in mu.BASE_FEATURES if c not in new.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            new[mu.BASE_FEATURES] = new[mu.BASE_FEATURES].apply(pd.to_numeric, errors="coerce")
            bad = new[mu.BASE_FEATURES].isna().any(axis=1) | (new["MIN"] <= 0)
            if bad.any():
                st.warning(f"{int(bad.sum())} row(s) skipped because of missing/invalid values.")
            scored = predict_frame(new[~bad].reset_index(drop=True)).sort_values("P(5+ yrs)", ascending=False)
            c = st.columns(3)
            for col, t in zip(c, ["High confidence", "Monitor", "At risk"]):
                kpi(col, t, f"{(scored['Tier'] == t).sum()}", "players")
            st.write("")
            st.dataframe(scored, width="stretch")
            st.download_button("Download predictions", scored.to_csv(index=False), "rookie_predictions.csv", "text/csv")

# ---------------------------------------------------------------- page: about
else:
    st.markdown(f"""
### The business problem
NBA teams commit millions to every rookie. A rookie-scale deal runs about four years, so the real question is
whether a player earns a **second contract**, i.e. lasts **5+ years**. This tool turns rookie-season stats into a
probability and a decision tier, so front offices can prioritize investment and flag risk early.

### How we built it (CRISP-DM)
1. **Data:** {clean_log['raw_rows']:,} NBA rookie seasons, 19 box-score stats, binary target `TARGET_5Yrs`.
2. **Preparation:** removed {clean_log['exact_duplicates_removed']} duplicate and {clean_log['conflicting_label_rows_removed']} contradictory-label rows,
   imputed missing 3P% with 0 (no attempts), dropped 4 redundant columns, engineered 6 features (total minutes, true shooting %, per-36 stats…).
3. **Modeling:** compared a majority baseline, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and SVM with 5-fold stratified CV.
4. **Evaluation:** tuned with GridSearchCV; the tuned **Logistic Regression** won (test ROC-AUC {roc_auc_score(y_test, p_test):.3f}).
5. **Deployment:** this app.

### Responsible use
- **Decision support, not decision maker.** Combine with scouting, medicals and character evaluation.
- **Known limitations:** the data has no draft year, so some recent players are labelled "< 5 years" only because their careers were still in progress; the model ignores injuries, age, draft position and team context.
- **Fairness and players' interests:** predictions should never be the sole basis for releasing a player or lowering an offer; the model uses only on-court statistics (no demographic data).
- **Monitoring:** retrain every season and track calibration as the game evolves (e.g. the 3-point era).

### Team Cloud Nine
Taran Srinivasan · Rubin Bobbili · Victor Garcia · Tanish Valecha · William Huang · Pranith Molakalapalli — CIS 412, Fall 2026
""")
