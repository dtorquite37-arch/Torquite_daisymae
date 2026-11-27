import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from statsmodels.tsa.arima.model import ARIMA

st.set_page_config(page_title="SF Public Market Price Intelligence", layout="wide")
NAVY = "#1F3A5F"
st.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>Agricultural Commodity Price Intelligence Dashboard</h2>"
            "<p style='color:#5b6675'>San Francisco Public Market, Agusan del Sur</p>", unsafe_allow_html=True)

# ---------- data ----------
src = st.sidebar.radio("Data source", ["Demo data (synthetic)", "Upload weekly CSV"])
if src.startswith("Upload"):
    up = st.sidebar.file_uploader("CSV with: date, commodity_group, commodity, unit, prevailing_price", type="csv")
    if up is None: st.info("Upload a weekly price CSV to begin."); st.stop()
    df = pd.read_csv(up); st.sidebar.caption("Needs at least ~60 weekly rows per commodity for the models.")
else:
    df = pd.read_csv("data/demo_weekly_prices_SYNTHETIC.csv")
    st.warning("DEMO MODE: weekly history below is SYNTHETIC, anchored on the real June 18, 2026 prices. "
               "It shows how the system works and is NOT an actual finding.")
df["date"] = pd.to_datetime(df["date"]); df = df.sort_values(["commodity", "date"])

groups = st.sidebar.multiselect("Commodity group", sorted(df.commodity_group.unique()), default=sorted(df.commodity_group.unique()))
pool = df[df.commodity_group.isin(groups)]
coms = st.sidebar.multiselect("Commodity", sorted(pool.commodity.unique()), default=sorted(pool.commodity.unique())[:5])
dmin, dmax = df.date.min().date(), df.date.max().date()
rng_ = st.sidebar.slider("Week range", dmin, dmax, (dmin, dmax))
view = pool[pool.commodity.isin(coms) & df.date.between(pd.Timestamp(rng_[0]), pd.Timestamp(rng_[1]))]
if view.empty: st.error("No data for the current filters."); st.stop()
UP, DOWN = 0.02, -0.02  # trend threshold: weekly change > +2% rising, < -2% falling

def label(x): return "Rising" if x > UP else ("Falling" if x < DOWN else "Stable")

@st.cache_data
def run_models(sub: pd.DataFrame, horizon=4, holdout=12):
    """Classification (next-week trend) + forecasting (ARIMA vs naive) per commodity."""
    feats = []
    for c, g in sub.groupby("commodity"):
        g = g.sort_values("date").copy(); p = g.prevailing_price
        g["chg"] = p.pct_change(); g["lag1"] = g.chg.shift(1); g["lag2"] = g.chg.shift(2)
        g["ma4"] = p.rolling(4).mean() / p - 1; g["vol4"] = g.chg.rolling(4).std(); g["woy"] = g.date.dt.isocalendar().week.astype(int)
        g["target"] = g.chg.shift(-1).map(lambda v: np.nan if pd.isna(v) else label(v)); feats.append(g)
    f = pd.concat(feats).dropna(subset=["chg","lag1","lag2","ma4","vol4"])
    X = ["chg","lag1","lag2","ma4","vol4","woy"]; tr = f.dropna(subset=["target"])
    cut = tr.date.quantile(0.8); a, b = tr[tr.date <= cut], tr[tr.date > cut]
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced").fit(a[X], a.target)
    pred = clf.predict(b[X]); labs = ["Falling","Stable","Rising"]
    cls = dict(acc=accuracy_score(b.target, pred), f1=f1_score(b.target, pred, average="macro"),
               cm=confusion_matrix(b.target, pred, labels=labs), labs=labs, imp=dict(zip(X, clf.feature_importances_)))
    latest = f.sort_values("date").groupby("commodity").tail(1); latest = latest.assign(next_trend=clf.predict(latest[X]))
    fc, errs = {}, []
    for c, g in sub.groupby("commodity"):
        s = g.sort_values("date").set_index("date").prevailing_price.astype(float)
        if len(s) < holdout + 20: continue
        tr_s, te_s = s[:-holdout], s[-holdout:]
        try:
            m = ARIMA(tr_s.values, order=(1,1,1)).fit(); p_ = m.forecast(holdout)
            full = ARIMA(s.values, order=(1,1,1)).fit().forecast(horizon)
        except Exception: continue
        naive = np.repeat(tr_s.iloc[-1], holdout)
        for name, pp in (("ARIMA(1,1,1)", p_), ("Naive", naive)):
            e = te_s.values - pp
            errs.append(dict(commodity=c, model=name, MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()), MAPE=(np.abs(e)/te_s.values).mean()*100))
        fc[c] = (s.index[-1] + pd.to_timedelta(7*np.arange(1, horizon+1), "D"), full)
    return cls, latest, fc, pd.DataFrame(errs)

cls, latest, fc, errs = run_models(view)

# priority rule (decision support)
def priority(r):
    c = r.commodity; last = r.prevailing_price
    chg = (fc[c][1][-1]/last - 1) if c in fc else 0
    if r.next_trend == "Rising" and chg > 0.05: return "High", chg
    if r.next_trend == "Rising" or chg > 0.03: return "Watch", chg
    return "Low", chg
pri = latest.copy(); out = pri.apply(priority, axis=1, result_type="expand"); pri["priority"], pri["forecast_4wk_change"] = out[0], out[1]
pri = pri[["commodity","commodity_group","unit","prevailing_price","next_trend","forecast_4wk_change","priority"]]
nH, nW, nL = [int((pri.priority == s).sum()) for s in ("High","Watch","Low")]

# ---------- KPI cards ----------
k = st.columns(5)
k[0].metric("Records", f"{len(view):,}"); k[1].metric("Commodities", view.commodity.nunique())
k[2].metric("Weeks", view.date.nunique()); k[3].metric("High priority", nH); k[4].metric("Classifier F1 (macro)", f"{cls['f1']:.2f}")

t1, t2, t3, t4, t5, t6 = st.tabs(["1 Data exploration","2 Data mining analysis","3 Interactive visualization","4 Interpretation and insights","5 Decision support","6 Reporting"])

with t1:
    a, b = st.columns(2)
    a.subheader("Summary statistics"); a.dataframe(view.groupby("commodity").prevailing_price.describe().round(2), width="stretch")
    b.subheader("Missing values"); b.dataframe(view.isna().sum().rename("missing").to_frame(), width="stretch")
    st.subheader("Price distribution"); st.plotly_chart(px.box(view, x="commodity", y="prevailing_price", color_discrete_sequence=[NAVY]), width="stretch")

with t2:
    st.subheader("Trend classification (Random Forest, time-based split)")
    a, b = st.columns(2); a.metric("Accuracy", f"{cls['acc']:.2f}"); b.metric("F1 (macro)", f"{cls['f1']:.2f}")
    st.plotly_chart(px.imshow(cls["cm"], x=cls["labs"], y=cls["labs"], text_auto=True, labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues"), width="stretch")
    st.plotly_chart(px.bar(pd.Series(cls["imp"]).sort_values().rename("importance"), orientation="h", color_discrete_sequence=[NAVY], title="Feature importance"), width="stretch")
    st.subheader("Forecast evaluation (last 12 weeks held out)")
    if errs.empty: st.info("Not enough weekly history to evaluate forecasts.")
    else: st.dataframe(errs.round(2), width="stretch")

with t3:
    c = st.selectbox("Commodity", sorted(view.commodity.unique())); s = view[view.commodity == c].sort_values("date")
    fig = go.Figure(go.Scatter(x=s.date, y=s.prevailing_price, name="Prevailing price", line=dict(color=NAVY)))
    if c in fc: fig.add_trace(go.Scatter(x=fc[c][0], y=fc[c][1], name="4-week forecast", line=dict(color="#D1495B", dash="dash")))
    fig.update_layout(yaxis_title=f"PHP per {s.unit.iloc[0]}", margin=dict(t=20)); st.plotly_chart(fig, width="stretch")
    base = view.copy(); base["index"] = base.groupby("commodity").prevailing_price.transform(lambda x: x/x.iloc[0]*100)
    st.subheader("Compare commodities (index, first week = 100)"); st.plotly_chart(px.line(base, x="date", y="index", color="commodity"), width="stretch")

with t4:
    st.subheader("What the results say")
    for _, r in pri.sort_values("forecast_4wk_change", ascending=False).iterrows():
        d = "rise" if r.forecast_4wk_change > 0 else "fall"
        st.write(f"- **{r.commodity}**: latest ₱{r.prevailing_price:,.2f}/{r.unit}; model expects a next-week **{r.next_trend.lower()}** trend and a {abs(r.forecast_4wk_change)*100:.1f}% {d} over 4 weeks.")
    top = max(cls["imp"], key=cls["imp"].get); st.write(f"- The classifier relies most on **{top}**. Treat results as decision aids; validate with market staff.")

with t5:
    st.subheader("Priority commodities")
    st.dataframe(pri.sort_values("priority").style.format({"forecast_4wk_change":"{:+.1%}","prevailing_price":"{:,.2f}"}), width="stretch")
    st.markdown("#### Recommendation panel")
    st.write(f"- **High ({nH})**: rising trend and forecast increase above 5%. Notify the Market Administrator/LPCC, check supply and consider price advisories.")
    st.write(f"- **Watch ({nW})**: rising signal or forecast increase above 3%. Monitor weekly.")
    st.write(f"- **Low ({nL})**: stable or falling. Continue routine monitoring.")
    st.caption("Rule thresholds (±2% weekly trend, 5% and 3% forecast) are adjustable and should be validated with the MAO.")

with t6:
    st.subheader("Download reports")
    st.download_button("Priority table (CSV)", pri.to_csv(index=False), "priority_commodities.csv", "text/csv")
    summ = [f"Price intelligence summary - San Francisco Public Market", f"Source: {src}", f"High: {nH} | Watch: {nW} | Low: {nL}", ""]
    summ += [f"{r.commodity}: {r.next_trend}, 4-wk forecast {r.forecast_4wk_change:+.1%}, priority {r.priority}" for _, r in pri.iterrows()]
    st.download_button("Summary (TXT)", "\n".join(summ), "summary.txt")
