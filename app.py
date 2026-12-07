"""Energy Consumption Forecasting System - Streamlit application.

Run:  streamlit run app.py     (after `python -m src.train`)
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.data import load_raw, outlier_analysis, preprocess
from src.features import build_features, feature_groups
from src.train import slug

st.set_page_config(page_title="Energy Consumption Forecasting", page_icon="⚡", layout="wide")
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BLUE, ORANGE = "#2a6fbb", "#e07b39"


# --------------------------------------------------------------------------- #
# cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data
def load_data():
    raw = load_raw()
    return raw, preprocess(raw, verbose=False)


@st.cache_data
def load_features():
    _, df = load_data()
    return build_features(df)


@st.cache_data
def load_artifacts():
    need = [C.OUT_DIR / f for f in ("meta.json", "model_results.csv", "test_predictions.csv")]
    if not all(p.exists() for p in need):
        return None
    meta = json.loads(need[0].read_text())
    res = pd.read_csv(need[1])
    preds = pd.read_csv(need[2], index_col=0, parse_dates=True)
    params = json.loads((C.OUT_DIR / "best_params.json").read_text())
    return meta, res, preds, params


@st.cache_resource
def load_model(name):
    return joblib.load(C.MODEL_DIR / f"{slug(name)}.joblib")


def read_csv_safe(name):
    p = C.OUT_DIR / name
    return pd.read_csv(p) if p.exists() else None


def metric_row(y, p):
    err = y - p
    return {"MAE": np.abs(err).mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()}


# --------------------------------------------------------------------------- #
# sidebar
# --------------------------------------------------------------------------- #
art = load_artifacts()
st.sidebar.title("⚡ Energy Forecasting")
page = st.sidebar.radio("Navigate", ["Home / Dashboard", "EDA", "Energy Forecast",
                                     "Model Comparison", "Explainability", "About Project"])
st.sidebar.caption("Appliances Energy Prediction · UCI · 10-min resolution")

if art is None:
    st.error("Model artifacts not found. Run `python -m src.train` first, then reload this app.")
    st.stop()
meta, results, preds, best_params = art
raw, df = load_data()
X, y = load_features()
best = meta["best_model"]
final_results = results[results["Variant"].isin(["Tuned", "Default (no tuning)"])].copy()
model_names = list(final_results["Model"])

# --------------------------------------------------------------------------- #
# Home / Dashboard
# --------------------------------------------------------------------------- #
if page == "Home / Dashboard":
    st.title("⚡ Energy Consumption Forecasting System")
    st.markdown("Short-term (next 10 minutes) appliance energy forecasting with machine learning, "
                "built on the UCI *Appliances Energy Prediction* dataset.")
    b = final_results[final_results["Model"] == best].iloc[0]
    naive = results[results["Model"] == "Persistence (naive)"].iloc[0]
    c = st.columns(5)
    c[0].metric("Records", f"{len(df):,}")
    c[1].metric("Period", f"{(df.index.max() - df.index.min()).days} days")
    c[2].metric("Best model", best)
    c[3].metric("Test RMSE (Wh)", f"{b['RMSE']:.1f}",
                f"{b['RMSE'] - naive['RMSE']:+.1f} vs naive", delta_color="inverse")
    c[4].metric("Test R²", f"{b['R2']:.3f}")

    st.subheader("Appliance energy use over time")
    res_opt = st.radio("Resolution", ["10 min (raw)", "Hourly mean", "Daily mean"],
                       index=1, horizontal=True)
    s = df[C.TARGET]
    s = {"10 min (raw)": s, "Hourly mean": s.resample("h").mean(), "Daily mean": s.resample("D").mean()}[res_opt]
    fig = px.line(s, labels={"value": "Wh", "date": ""}, color_discrete_sequence=[BLUE])
    fig.update_layout(showlegend=False, height=380, xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, width="stretch")

    l, r = st.columns(2)
    with l:
        st.subheader("Average daily profile")
        hp = df.groupby(df.index.hour)[C.TARGET].mean()
        f = px.bar(x=hp.index, y=hp.values, labels={"x": "Hour of day", "y": "Mean Wh"},
                   color_discrete_sequence=[BLUE])
        f.update_layout(height=300); st.plotly_chart(f, width="stretch")
    with r:
        st.subheader("Model leaderboard (test RMSE, lower = better)")
        lb = final_results.sort_values("RMSE")[["Model", "MAE", "RMSE", "R2"]].round(3)
        st.dataframe(lb, hide_index=True, width="stretch")
    st.info(f"**{best}** was selected by time-series cross-validation RMSE on the training period, "
            f"then scored once on the held-out last {int(C.TEST_FRAC * 100)}% of the timeline "
            f"({meta['test_start'][:10]} onwards).")

# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
elif page == "EDA":
    st.title("📊 Exploratory Data Analysis")
    tabs = st.tabs(["Data understanding", "Distribution", "Hourly", "Daily", "Weekly",
                    "Temperature", "Humidity", "Correlation", "Outliers"])
    y0 = df[C.TARGET]
    with tabs[0]:
        c = st.columns(5)
        c[0].metric("Rows", f"{raw.shape[0]:,}"); c[1].metric("Columns", raw.shape[1])
        c[2].metric("Missing values", int(raw.isna().sum().sum()))
        c[3].metric("Duplicate rows", int(raw.duplicated().sum()))
        c[4].metric("Sampling", "10 min")
        ci = read_csv_safe("column_info.csv")
        if ci is not None:
            st.dataframe(ci.rename(columns={"Unnamed: 0": "column"}), hide_index=True, width="stretch")
        st.caption("`rv1` and `rv2` are random-noise columns and are dropped in preprocessing.")
        st.dataframe(raw.describe().T.round(2), width="stretch")
    with tabs[1]:
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(y0, nbins=80, title="Appliances (Wh)",
                                     color_discrete_sequence=[BLUE]).update_layout(showlegend=False),
                        width="stretch")
        c2.plotly_chart(px.histogram(np.log1p(y0), nbins=80, title="log(1 + Appliances)",
                                     color_discrete_sequence=[ORANGE]).update_layout(showlegend=False),
                        width="stretch")
        st.write(f"Mean **{y0.mean():.1f} Wh**, median **{y0.median():.0f} Wh**, max **{y0.max():.0f} Wh**, "
                 f"skewness **{y0.skew():.2f}** – a right-skewed distribution with rare high-usage spikes.")
    with tabs[2]:
        g = df.groupby(df.index.hour)[C.TARGET].agg(["mean", "median", "std"]).reset_index()
        f = go.Figure()
        f.add_bar(x=g["date"], y=g["mean"], name="Mean", marker_color=BLUE,
                  error_y=dict(type="data", array=g["std"] / 2, visible=True))
        f.add_scatter(x=g["date"], y=g["median"], name="Median", mode="lines+markers", line_color=ORANGE)
        f.update_layout(xaxis_title="Hour of day", yaxis_title="Wh", height=400)
        st.plotly_chart(f, width="stretch")
        st.plotly_chart(px.box(x=df.index.hour, y=y0, labels={"x": "Hour", "y": "Wh"}), width="stretch")
    with tabs[3]:
        d = (y0.resample("D").sum() / 1000).rename("kWh")
        f = px.line(d, labels={"value": "kWh/day", "date": ""}, color_discrete_sequence=[BLUE])
        f.add_scatter(x=d.index, y=d.rolling(7, center=True).mean(), name="7-day mean",
                      line=dict(color="red", width=3))
        st.plotly_chart(f, width="stretch")
        dm = df.groupby(df.index.day)[C.TARGET].mean()
        st.plotly_chart(px.bar(x=dm.index, y=dm.values, title="Mean consumption by day of month",
                               labels={"x": "Day of month", "y": "Wh"},
                               color_discrete_sequence=[BLUE]), width="stretch")
    with tabs[4]:
        dw = df.groupby(df.index.dayofweek)[C.TARGET].mean()
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(x=DOW, y=dw.values, title="Mean by day of week",
                               labels={"x": "", "y": "Wh"}, color_discrete_sequence=[BLUE]),
                        width="stretch")
        heat = df.pivot_table(index=df.index.dayofweek, columns=df.index.hour, values=C.TARGET, aggfunc="mean")
        heat.index = DOW
        c2.plotly_chart(px.imshow(heat, color_continuous_scale="YlOrRd", aspect="auto",
                                  title="Weekday × hour (Wh)", labels=dict(x="Hour", color="Wh")),
                        width="stretch")
        wk = np.where(df.index.dayofweek >= 5, "Weekend", "Weekday")
        st.write(df.groupby(wk)[C.TARGET].agg(["mean", "median", "max"]).round(1).T)
    with tabs[5]:
        tc = [c for c in df.columns if c.startswith("T") and c not in ("Tdewpoint",)]
        sel = st.selectbox("Temperature variable", tc, index=tc.index("T_out"))
        smp = df.sample(5000, random_state=1)
        f = px.scatter(smp, x=sel, y=C.TARGET, opacity=.4, trendline="ols" if False else None,
                       color_discrete_sequence=[BLUE])
        st.plotly_chart(f, width="stretch")
        st.write(f"Pearson r (full data) = **{df[sel].corr(y0):.3f}** – {C.COLUMN_DESCRIPTIONS.get(sel, '')}")
    with tabs[6]:
        hc = [c for c in df.columns if c.startswith("RH_")]
        sel = st.selectbox("Humidity variable", hc, index=hc.index("RH_out"))
        smp = df.sample(5000, random_state=1)
        st.plotly_chart(px.scatter(smp, x=sel, y=C.TARGET, opacity=.4, color_discrete_sequence=[ORANGE]),
                        width="stretch")
        st.write(f"Pearson r (full data) = **{df[sel].corr(y0):.3f}** – {C.COLUMN_DESCRIPTIONS.get(sel, '')}")
    with tabs[7]:
        corr = df.corr()
        st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  aspect="auto", height=700), width="stretch")
        top = corr[C.TARGET].drop(C.TARGET).sort_values(key=np.abs, ascending=False).head(10)
        st.subheader("Strongest linear correlations with Appliances")
        st.dataframe(top.rename("r").round(3), width="stretch")
        st.caption("All individual correlations are weak (|r| < 0.2) – linear relationships alone explain "
                   "little, which is why lag/rolling features and non-linear models matter.")
    with tabs[8]:
        st.dataframe(outlier_analysis(df).round(2), hide_index=True, width="stretch")
        st.caption("IQR rule (1.5×). Outliers are analysed but retained: spikes in Appliances are real usage events.")

# --------------------------------------------------------------------------- #
# Energy Forecast
# --------------------------------------------------------------------------- #
elif page == "Energy Forecast":
    st.title("🔮 Energy Forecast")
    st.markdown(f"Each forecast predicts appliance energy use for the **next {C.HORIZON * 10} minutes** "
                "from the conditions at the chosen moment.")
    name = st.selectbox("Forecasting model", model_names, index=model_names.index(best),
                        help="Default is the model selected by cross-validation.")
    model = load_model(name)
    tab1, tab2 = st.tabs(["Next-step forecast (what-if)", "Backtest: actual vs predicted"])

    test_idx = X.index[X.index >= pd.Timestamp(meta["test_start"])]
    with tab1:
        c1, c2 = st.columns(2)
        day = c1.date_input("Date (held-out test period)", value=test_idx[200].date(),
                            min_value=test_idx.min().date(), max_value=test_idx.max().date())
        times = [t for t in test_idx if t.date() == day]
        if not times:
            st.warning("No data for this date."); st.stop()
        ts = c2.selectbox("Time", times, index=min(len(times) // 2, len(times) - 1),
                          format_func=lambda t: t.strftime("%H:%M"))
        row = X.loc[[ts]].copy()

        st.markdown("**Input parameters** (pre-filled from the recorded data – edit to run a what-if)")
        a, b_, c_, d_ = st.columns(4)
        cur = a.number_input("Current consumption (Wh)", 0.0, 1100.0, float(row[C.TARGET].iloc[0]), 10.0)
        lights = b_.number_input("Lights (Wh)", 0.0, 100.0, float(row["lights"].iloc[0]), 10.0)
        t_out = c_.number_input("Outside temp (°C)", -10.0, 40.0, round(float(row["T_out"].iloc[0]), 1), 0.5)
        rh_out = d_.number_input("Outside humidity (%)", 0.0, 100.0, round(float(row["RH_out"].iloc[0]), 1), 1.0)
        a, b_, c_, d_ = st.columns(4)
        t1 = a.number_input("Kitchen temp T1 (°C)", 10.0, 35.0, round(float(row["T1"].iloc[0]), 1), 0.5)
        rh1 = b_.number_input("Kitchen humidity RH_1 (%)", 10.0, 100.0, round(float(row["RH_1"].iloc[0]), 1), 1.0)
        hour = c_.slider("Hour of day", 0, 23, int(row["hour"].iloc[0]))
        dow = d_.selectbox("Day of week", range(7), index=int(row["day_of_week"].iloc[0]),
                           format_func=lambda i: DOW[i])

        row[C.TARGET], row["lights"], row["T_out"], row["RH_out"] = cur, lights, t_out, rh_out
        row["T1"], row["RH_1"], row["hour"], row["day_of_week"] = t1, rh1, hour, dow
        row["is_weekend"] = int(dow >= 5)
        row["hour_sin"], row["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        feats = meta["model_features"][name]
        row = row[feats]
        pred = float(model.predict(row)[0])
        actual = float(y.loc[ts])
        edited = not np.allclose(row.values, X.loc[[ts], feats].values)
        inputs = {"Current consumption": [C.TARGET], "Lights": ["lights"], "Outside temp": ["T_out"],
                  "Outside humidity": ["RH_out"], "Kitchen temp": ["T1"], "Kitchen humidity": ["RH_1"],
                  "Hour of day": ["hour", "hour_sin", "hour_cos"], "Day of week": ["day_of_week", "is_weekend"]}
        ignored = [k for k, v in inputs.items() if not any(c in feats for c in v)]
        if ignored:
            st.info(f"The selected model (`{name}`) does not use: {', '.join(ignored)}. "
                    "Changing those inputs has no effect on its forecast.")

        m1, m2, m3 = st.columns(3)
        m1.metric(f"Predicted next-{C.HORIZON * 10}-min consumption", f"{pred:.1f} Wh")
        if edited:
            m2.metric("Recorded actual (original conditions)", f"{actual:.1f} Wh")
            m3.info("Inputs edited – this is a what-if scenario; compare against the original recording.")
        else:
            m2.metric("Actual recorded", f"{actual:.1f} Wh", f"{pred - actual:+.1f} Wh error", delta_color="off")
            m3.metric("Absolute error", f"{abs(pred - actual):.1f} Wh")
        st.caption("Lag and rolling features (past 10 min – 24 h) are kept from the recorded history; "
                   "time features are recomputed from the hour / weekday you choose.")

        ctx = df[C.TARGET].loc[ts - pd.Timedelta(hours=12): ts + pd.Timedelta(minutes=10 * C.HORIZON + 60)]
        f = go.Figure()
        f.add_scatter(x=ctx.index, y=ctx.values, name="Recorded", line_color=BLUE)
        f.add_scatter(x=[ts + pd.Timedelta(minutes=10 * C.HORIZON)], y=[pred], mode="markers",
                      marker=dict(size=14, color="red", symbol="star"), name="Forecast")
        f.add_vline(x=ts, line_dash="dash", annotation_text="forecast origin")
        f.update_layout(height=360, yaxis_title="Wh", margin=dict(t=30))
        st.plotly_chart(f, width="stretch")

    with tab2:
        lo, hi = test_idx.min().date(), test_idx.max().date()
        d1, d2 = st.slider("Date range", lo, hi, (lo, lo + pd.Timedelta(days=3)))
        mask = (preds.index.date >= d1) & (preds.index.date <= d2)
        sub = preds[mask]
        if sub.empty:
            st.warning("No data in range.")
        else:
            col = name if name in sub.columns else best
            f = go.Figure()
            f.add_scatter(x=sub.index, y=sub["actual"], name="Actual", line=dict(color=BLUE, width=1.5))
            f.add_scatter(x=sub.index, y=sub[col], name=f"Predicted ({col})", line=dict(color=ORANGE, width=1.5))
            f.update_layout(height=420, yaxis_title="Wh per 10 min", xaxis_rangeslider_visible=True)
            st.plotly_chart(f, width="stretch")
            mm = metric_row(sub["actual"], sub[col])
            c = st.columns(3)
            c[0].metric("MAE (Wh)", f"{mm['MAE']:.2f}"); c[1].metric("RMSE (Wh)", f"{mm['RMSE']:.2f}")
            c[2].metric("R²", f"{mm['R2']:.3f}")
            sc = px.scatter(sub, x="actual", y=col, opacity=.5, labels={"actual": "Actual", col: "Predicted"},
                            color_discrete_sequence=[BLUE])
            mx = float(max(sub["actual"].max(), sub[col].max()))
            sc.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color="red", dash="dash"), name="ideal")
            st.plotly_chart(sc, width="stretch")

# --------------------------------------------------------------------------- #
# Model Comparison
# --------------------------------------------------------------------------- #
elif page == "Model Comparison":
    st.title("🏁 Model Comparison")
    st.markdown("All models are scored on the **same chronological hold-out set** (never seen in training "
                "or tuning). Tuning used `TimeSeriesSplit` cross-validation on the training period only.")
    show = results.copy()
    st.dataframe(show.round(3), hide_index=True, width="stretch")
    fr = final_results.sort_values("RMSE")
    naive = results[results["Model"] == "Persistence (naive)"]
    c = st.columns(3)
    for col, m in zip(c, ["MAE", "RMSE", "R2"]):
        f = px.bar(fr, x=m, y="Model", orientation="h", color="Feature_Set", title=m,
                   color_discrete_map={"robust": BLUE, "full": ORANGE},
                   category_orders={"Model": list(fr["Model"])})
        if not naive.empty:
            f.add_vline(x=float(naive[m].iloc[0]), line_dash="dash", line_color="red",
                        annotation_text="naive")
        f.update_layout(height=420, yaxis_title=None, showlegend=(m == "R2"),
                        legend=dict(orientation="h", y=-0.15))
        col.plotly_chart(f, width="stretch")
    st.caption("**full** = every engineered feature (as in the synopsis). **robust** = target lags/rolling stats + "
               "time-of-day/week + lights; no `month`/`day` and no raw temperature/humidity sensors.")
    ab = read_csv_safe("ablation.csv")
    if ab is not None:
        st.subheader("Why two feature sets? Feature-group ablation")
        st.markdown("The same default XGBoost model, trained on progressively richer feature groups and scored on the "
                    "held-out test period. Look at `mean_prediction` vs `mean_actual`.")
        st.dataframe(ab.round(2), hide_index=True, width="stretch")
        st.plotly_chart(px.bar(ab, x="RMSE", y="feature_set", orientation="h", color_discrete_sequence=[BLUE],
                               category_orders={"feature_set": list(ab["feature_set"])})
                        .update_layout(height=320, yaxis_title=None, yaxis_autorange="reversed"), width="stretch")
        st.caption("Raw indoor temperature/humidity sensors drift between the training months (Jan–Apr) and the "
                   "test month (May). Trees tie them to date-specific consumption levels and then mis-predict "
                   "systematically on unseen conditions. This is a distribution-shift effect, not a bug.")

    st.subheader("Effect of hyper-parameter tuning (test RMSE)")
    piv = results[results["Variant"].isin(["Default", "Tuned"])].pivot(index="Model", columns="Variant", values="RMSE")
    if {"Default", "Tuned"} <= set(piv.columns):
        piv["Improvement (Wh)"] = piv["Default"] - piv["Tuned"]
        st.dataframe(piv.round(3), width="stretch")
        st.caption("Linear Regression has no hyper-parameters, so it is not listed as tuned. "
                   "A negative improvement means the CV-selected setting generalised slightly worse to the test period.")
    st.subheader("Cross-validated RMSE (training period, TimeSeriesSplit)")
    cv = final_results.dropna(subset=["CV_RMSE"]).sort_values("CV_RMSE")
    st.plotly_chart(px.bar(cv, x="Model", y="CV_RMSE", color_discrete_sequence=[ORANGE]).update_layout(height=320),
                    width="stretch")
    st.success(f"Selected model (lowest CV RMSE): **{best}**")
    st.subheader("Best hyper-parameters")
    for k, v in best_params.items():
        with st.expander(k, expanded=(k == best)):
            st.json(v if v else {"info": "no hyper-parameters tuned"})
    st.subheader("Residual analysis – best model")
    res_ = preds["actual"] - preds[best]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(res_, nbins=80, title="Residual distribution (Wh)",
                                 color_discrete_sequence=[BLUE]).update_layout(showlegend=False),
                    width="stretch")
    h = res_.abs().groupby(res_.index.hour).mean()
    c2.plotly_chart(px.bar(x=h.index, y=h.values, title="Mean absolute error by hour",
                           labels={"x": "Hour", "y": "MAE (Wh)"}, color_discrete_sequence=[ORANGE]),
                    width="stretch")

# --------------------------------------------------------------------------- #
# Explainability
# --------------------------------------------------------------------------- #
elif page == "Explainability":
    st.title("🔍 Explainability")
    st.markdown(f"What drives the predictions of the selected model (**{best}**)?")
    fi, pi, sh = (read_csv_safe(n) for n in ("feature_importance.csv", "permutation_importance.csv",
                                             "shap_importance.csv"))
    n_top = st.slider("Features shown", 5, 30, 15)
    t1, t2, t3, t4 = st.tabs(["Feature importance", "Permutation importance", "SHAP", "Interpretation"])
    with t1:
        d = fi.head(n_top).iloc[::-1]
        st.plotly_chart(px.bar(d, x="importance", y="feature", orientation="h",
                               color_discrete_sequence=[BLUE], height=120 + 24 * n_top), width="stretch")
        st.caption(f"Type: {fi['kind'].iloc[0]}. Built-in importances can favour high-cardinality features; "
                   "cross-check with permutation importance and SHAP.")
    with t2:
        d = pi.head(n_top).iloc[::-1]
        f = go.Figure(go.Bar(x=d["rmse_increase"], y=d["feature"], orientation="h", marker_color=ORANGE,
                             error_x=dict(type="data", array=d["std"])))
        f.update_layout(height=120 + 24 * n_top, xaxis_title="RMSE increase when shuffled (Wh) – measured on test set")
        st.plotly_chart(f, width="stretch")
    with t3:
        if sh is None:
            st.warning("SHAP outputs not available.")
        else:
            d = sh.head(n_top).iloc[::-1]
            st.plotly_chart(px.bar(d, x="mean_abs_shap", y="feature", orientation="h",
                                   color_discrete_sequence=["#2ca02c"], height=120 + 24 * n_top),
                            width="stretch")
            img = C.FIG_DIR / "explain_04_shap_beeswarm.png"
            if img.exists():
                st.image(str(img), caption="SHAP summary: each dot is one test observation; "
                                           "colour = feature value, x = effect on predicted Wh")
            npz = C.OUT_DIR / "shap_values.npz"
            if npz.exists():
                z = np.load(npz, allow_pickle=True)
                feats = list(z["features"])
                pick = st.selectbox("SHAP dependence plot for feature", list(sh["feature"].head(15)))
                j = feats.index(pick)
                st.plotly_chart(px.scatter(x=z["data"][:, j], y=z["values"][:, j], opacity=.5,
                                           labels={"x": pick, "y": f"SHAP value of {pick} (Wh)"},
                                           color_discrete_sequence=["#2ca02c"]), width="stretch")
    with t4:
        g = feature_groups(pi["feature"])
        pos = pi.assign(v=pi["rmse_increase"].clip(lower=0))
        tot = pos["v"].sum() or 1.0
        share = {"Current consumption & lags/rolling stats": g["target"], "Hour / weekday": g["time"],
                 "Calendar position (month, day)": g["calendar"], "Lights": g["lights"],
                 "Indoor temp/humidity": g["indoor"], "Outdoor weather": g["outdoor"]}
        tbl = pd.DataFrame({"Feature group": list(share),
                            "Share of permutation importance (%)": [round(100 * pos[pos["feature"].isin(v)]["v"].sum() / tot, 1)
                                                                    for v in share.values()]})
        tbl = tbl[tbl["Share of permutation importance (%)"] > 0].sort_values(
            "Share of permutation importance (%)", ascending=False)
        st.markdown(f"**Top drivers for `{best}`:** " + ", ".join(f"`{f}`" for f in pi.head(5)["feature"]))
        st.dataframe(tbl, hide_index=True, width="stretch")
        st.markdown("""
Computed from the saved permutation importances (test set), so it always matches the selected model.
Short-term forecasting of household appliances is dominated by persistence: what the house is using
*now* (and a few steps ago) says most about the next 10 minutes. Weak contributions from time-of-day and
weather mean those factors explain comparatively little *beyond* recent consumption – consistent with the weak
linear correlations seen in the EDA.
        """)

# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
else:
    st.title("ℹ️ About the Project")
    st.subheader("Machine Learning-Based Energy Consumption Forecasting and Demand Analysis")
    st.markdown("""
**Authors:** Rishab Y Sanil (Reg. 240968488, Roll 52) · Chinmay G Shet (Reg. 240968526, Roll 61)  
Department of Data Science · FML Mini-Project, Academic Year 2026-27

**Problem.** Forecast short-term appliance energy consumption from historical consumption, temporal and
environmental information, compare several regression algorithms and explain which factors drive the forecast.

**Dataset.** UCI *Appliances Energy Prediction* (Candanedo et al., 2017): 19,735 records × 29 attributes at
10-minute intervals over ~4.5 months from a low-energy house (ZigBee temperature/humidity sensors + airport weather station).
Target: `Appliances` (Wh).
""")
    st.subheader("Pipeline")
    st.markdown(f"""
1. **Data understanding** – shape, dtypes, missing values, duplicates, sampling regularity.
2. **EDA** – distribution, hourly / daily / weekly patterns, temperature & humidity vs energy, correlation.
3. **Preprocessing** – datetime index, duplicate & missing handling, outlier analysis (retained), drop noise columns `rv1`, `rv2`.
4. **Feature engineering** – hour, day, day-of-week, month, weekend flag, cyclic hour; lags {C.LAGS}; rolling mean/std over {C.ROLL_WINDOWS} steps (1 h / 6 h / 24 h).
5. **Chronological split** – first {int((1 - C.TEST_FRAC) * 100)}% train, last {int(C.TEST_FRAC * 100)}% test (no shuffling).
6. **Models** – Linear, Decision Tree, Random Forest, Gradient Boosting, XGBoost (+ naive persistence benchmark), each trained on a *full* and a *robust* feature set.
7. **Tuning** – grid / randomised search with `TimeSeriesSplit` (expanding window) cross-validation.
8. **Evaluation** – MAE, RMSE, R².
9. **Explainability** – feature importance, permutation importance, SHAP.
""")
    st.subheader("Design notes & limitations")
    st.markdown(f"""
- **No leakage:** every feature is computed from data available at time *t*; the target is the consumption at
  *t + {C.HORIZON * 10} min*.
- **Persistence benchmark:** because consumption is autocorrelated, the "next = current" forecast is a strong
  baseline; reporting it shows how much the ML models truly add.
- **Distribution shift:** raw indoor sensors drift between the training months and the May test period; the
  *robust* feature set (and the ablation on the Model Comparison page) documents this.
- **Single house, 4.5 months:** results may not generalise to other buildings or seasons; the test period is
  late April–May only.
- **Heavy-tailed target:** RMSE is dominated by rare spikes; MAE gives a more typical-error view.
""")
    st.subheader("References")
    st.markdown("""
1. L. M. Candanedo, "Appliances Energy Prediction [Dataset]," UCI ML Repository, 2017. DOI 10.24432/C5VC8G
2. L. M. Candanedo, V. Feldheim, D. Deramaix, "Data driven prediction models of energy use of appliances in a low-energy house," *Energy and Buildings*, 140, 81–97, 2017.
3. See the project synopsis for the full 2024–2026 literature survey (refs [3]–[8]).
""")
