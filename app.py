"""
AEP Critical Peak Day Predictor: BDAA ML Track, Fall 2026 (Ameya Agarwala & Aaryan Gupta)
ONE-FILE VERSION: downloads the data, trains the models, and runs the Streamlit app.

HOW TO RUN (VS Code terminal):
    pip install streamlit pandas numpy scikit-learn xgboost plotly "qrcode[pil]" requests
    streamlit run app.py

The first run downloads the data (~3 MB) and trains the models (~30 s); after that it's instant.
The downloaded CSVs are saved next to this file so later runs work offline.

TO PUT IT ONLINE (Streamlit Community Cloud), make a public GitHub repo with two files:
    app.py            <- this file
    requirements.txt  <- these 7 lines:
        streamlit
        pandas
        numpy
        scikit-learn
        xgboost
        plotly
        qrcode[pil]
Then go to share.streamlit.io -> Create app -> pick the repo, main file app.py, set a custom URL -> Deploy.
Paste the app's URL into the "Poster QR code" box in the sidebar to download the QR for the poster.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score
from xgboost import XGBRegressor

st.set_page_config(page_title="AEP Critical Peak Day Predictor", page_icon="⚡", layout="wide")

HERE = Path(__file__).parent
# Kaggle: Rob Mulla, "Hourly Energy Consumption" (PJM). This is a public GitHub copy of AEP_hourly.csv.
AEP_URL = "https://raw.githubusercontent.com/panambY/Hourly_Energy_Consumption/master/data/AEP_hourly.csv"
# Open-Meteo Historical Weather API: daily high/low temperature for Columbus, OH
WEATHER_URL = ("https://archive-api.open-meteo.com/v1/archive?latitude=39.96&longitude=-83.0"
               "&start_date=2004-10-01&end_date=2018-08-03"
               "&daily=temperature_2m_max,temperature_2m_min&timezone=America%2FNew_York")
TRAIN_END, TEST_START = "2016-12-31", "2017-01-01"
APP_URL = "https://aep-peak-predictor.streamlit.app"

# ---------------------------------------------------------------- palette (validated categorical slots, light mode)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK, MUTED, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
SEASON_COLORS = {"Winter": BLUE, "Summer": ORANGE, "Spring / fall": AQUA}
FEATURES = ["peak_today", "mean_today", "min_today", "peak_yday", "peak_same_dow_last_wk", "peak_roll7",
            "tavg_today", "dow", "weekend", "holiday", "month", "doy_sin", "doy_cos", "tmax_f_tmrw",
            "tmin_f_tmrw", "tavg_f_tmrw", "cdd_tmrw", "hdd_tmrw", "temp_change"]
LIN_FEATURES = ["peak_today", "peak_yday", "peak_same_dow_last_wk", "peak_roll7", "mean_today", "weekend",
                "holiday", "cdd_tmrw", "hdd_tmrw", "temp_change", "doy_sin", "doy_cos"]
FRIENDLY = {
    "peak_today": "Today's peak load", "mean_today": "Today's average load", "min_today": "Today's lowest load",
    "peak_yday": "Yesterday's peak", "peak_same_dow_last_wk": "Same weekday last week", "peak_roll7": "7-day average peak",
    "tavg_today": "Today's average temp", "dow": "Day of week", "weekend": "Weekend or weekday", "holiday": "Holiday",
    "month": "Month", "doy_sin": "Time of year (sin)", "doy_cos": "Time of year (cos)", "tmax_f_tmrw": "Tomorrow's high temp",
    "tmin_f_tmrw": "Tomorrow's low temp", "tavg_f_tmrw": "Tomorrow's average temp", "cdd_tmrw": "Tomorrow's cooling need",
    "hdd_tmrw": "Tomorrow's heating need", "temp_change": "Temp change, today to tomorrow",
}


def style(fig, height=420, legend=True):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Arial, Helvetica, sans-serif", size=14, color=INK),
        hoverlabel=dict(font_size=13), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    return fig


# ================================================================ DATA + MODELS
def _local_or_download(name, fetch):
    """Use a saved copy if there is one (next to this file or in data/), otherwise download and save it."""
    for p in (HERE / name, HERE / "data" / name):
        if p.exists():
            return pd.read_csv(p)
    df = fetch()
    try:
        df.to_csv(HERE / name, index=False)
    except OSError:
        pass
    return df


def _fetch_aep():
    r = requests.get(AEP_URL, timeout=120)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def _fetch_weather():
    r = requests.get(WEATHER_URL, timeout=120)
    r.raise_for_status()
    j = r.json()["daily"]
    half_up = lambda v: np.floor(np.array(v, dtype=float) + 0.5)   # whole °C, rounding .5 up (matches the poster data)
    return pd.DataFrame({"date": j["time"], "tmax_c": half_up(j["temperature_2m_max"]),
                         "tmin_c": half_up(j["temperature_2m_min"])})


def build_daily():
    raw = _local_or_download("AEP_hourly.csv", _fetch_aep)
    n_hours = len(raw)
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    s = raw.sort_values("Datetime").drop_duplicates("Datetime").set_index("Datetime").AEP_MW.astype(float)
    # isolated one-hour spikes: differ from BOTH neighbours by > 3,000 MW in the same direction -> bad readings
    prev, nxt = s.shift(1), s.shift(-1)
    spike = ((s - prev).abs() > 3000) & ((s - nxt).abs() > 3000) & (np.sign(s - prev) == np.sign(s - nxt))
    s[spike] = ((prev + nxt) / 2)[spike]

    df = s.to_frame("mw").reset_index()
    df["date"] = (df.Datetime - pd.Timedelta(hours=1)).dt.normalize()   # timestamps are hour-ending
    d = df.groupby("date").agg(peak=("mw", "max"), mean=("mw", "mean"), mn=("mw", "min"), n=("mw", "size"))
    d = d[d.n >= 20].drop(columns="n")

    w = _local_or_download("columbus_weather_daily.csv", _fetch_weather)
    w["date"] = pd.to_datetime(w["date"])
    d = d.join(w.set_index("date"), how="inner")
    d["tmax_f"] = d.tmax_c * 9 / 5 + 32
    d["tmin_f"] = d.tmin_c * 9 / 5 + 32
    d["tavg_f"] = (d.tmax_f + d.tmin_f) / 2
    # critical-day line: 95th percentile of the previous 365 days' peaks (known in advance)
    d["threshold"] = d.peak.rolling(365, min_periods=300).quantile(0.95).shift(1)
    d["critical"] = d.peak >= d.threshold
    d.index.name = "date"
    return d, n_hours


def make_features(d):
    """One row per day t; target = peak on day t+1. Features = what's known the night before + tomorrow's temp."""
    dd = d.asfreq("D")
    hol = USFederalHolidayCalendar().holidays(dd.index.min(), dd.index.max() + pd.Timedelta(days=1))
    X = pd.DataFrame(index=dd.index)
    X["peak_today"] = dd.peak
    X["mean_today"] = dd["mean"]
    X["min_today"] = dd.mn
    X["peak_yday"] = dd.peak.shift(1)
    X["peak_same_dow_last_wk"] = dd.peak.shift(6)          # target is t+1, so t-6 = same weekday last week
    X["peak_roll7"] = dd.peak.rolling(7, min_periods=5).mean()
    X["tavg_today"] = dd.tavg_f
    tgt = dd.index + pd.Timedelta(days=1)
    X["dow"] = tgt.day_of_week
    X["weekend"] = (tgt.day_of_week >= 5).astype(int)
    X["holiday"] = tgt.isin(hol).astype(int)
    X["month"] = tgt.month
    doy = tgt.day_of_year
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    for c in ["tmax_f", "tmin_f", "tavg_f"]:                # ACTUAL temps stand in for a day-ahead forecast
        X[c + "_tmrw"] = dd[c].shift(-1)
    X["cdd_tmrw"] = (dd.tavg_f.shift(-1) - 65).clip(lower=0)
    X["hdd_tmrw"] = (65 - dd.tavg_f.shift(-1)).clip(lower=0)
    X["temp_change"] = dd.tavg_f.shift(-1) - dd.tavg_f
    X["y"] = dd.peak.shift(-1)
    X["thr"] = dd.peak.rolling(365, min_periods=300).quantile(0.95)
    X.index = tgt
    X.index.name = "target_date"
    return X.dropna()


def lin_X(df):
    o = df[LIN_FEATURES].copy()
    for i in range(7):
        o[f"dow_{i}"] = (df.dow == i).astype(int)
    return o


@st.cache_resource(show_spinner="First run: downloading the data and training the models (about 30 seconds)…")
def run_pipeline():
    d, n_hours = build_daily()
    X = make_features(d)
    tr, te = X.loc[:TRAIN_END], X.loc[TEST_START:]

    # 2,000 trees: the count chosen by early stopping on a 2015-16 validation split (test years never used for tuning)
    xgb_trees = 2000
    preds = {"Naive (tomorrow = today)": te.peak_today.values}
    preds["Linear regression"] = LinearRegression().fit(lin_X(tr), tr.y).predict(lin_X(te))
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, n_jobs=2, random_state=0).fit(tr[FEATURES], tr.y)
    preds["Random forest"] = rf.predict(te[FEATURES])
    xgb = XGBRegressor(n_estimators=xgb_trees, learning_rate=0.02, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                       min_child_weight=3, random_state=0, n_jobs=2).fit(tr[FEATURES], tr.y)
    preds["XGBoost"] = xgb.predict(te[FEATURES])

    y, actual = te.y.values, te.y.values >= te.thr.values
    rows = []
    for name, p in preds.items():
        flag = p >= te.thr.values
        rows.append(dict(model=name, mae=mean_absolute_error(y, p), rmse=mean_squared_error(y, p) ** 0.5,
                         r2=r2_score(y, p), mape=float(np.mean(np.abs(p - y) / y) * 100),
                         precision=precision_score(actual, flag), recall=recall_score(actual, flag),
                         caught=int((flag & actual).sum()), critical_days=int(actual.sum()),
                         false_alarms=int((flag & ~actual).sum())))
    metrics = pd.DataFrame(rows)
    test_preds = pd.DataFrame({"actual": te.y, "threshold": te.thr, **preds}, index=te.index)
    gain = pd.Series(xgb.get_booster().get_score(importance_type="gain"))
    imp = (gain / gain.sum()).sort_values(ascending=False).rename("share").rename_axis("feature").reset_index()

    hot, cold = d[d.tavg_f >= 65], d[d.tavg_f <= 50]
    wk = d.index.day_of_week < 5
    ym = d.groupby(d.index.year).peak.mean()
    crit = d[d.critical]
    facts = dict(
        hours=n_hours, days=len(d), start=str(d.index.min().date()), end=str(d.index.max().date()),
        slope_hot=float(np.polyfit(hot.tavg_f, hot.peak, 1)[0]), slope_cold=float(-np.polyfit(cold.tavg_f, cold.peak, 1)[0]),
        weekday_mean=float(d[wk].peak.mean()), weekend_mean=float(d[~wk].peak.mean()), lag1=float(d.peak.autocorr(1)),
        mean_2007=float(ym[2007]), mean_2017=float(ym[2017]),
        crit_share_peak_seasons=float(crit.index.month.isin([6, 7, 8, 9, 12, 1, 2]).mean()),
        n_train=len(tr), n_test=len(te), train_start=str(tr.index.min().date()), train_end=str(tr.index.max().date()),
        test_start=str(te.index.min().date()), test_end=str(te.index.max().date()),
        n_features=len(FEATURES), xgb_trees=xgb_trees,
    )
    return d, X, test_preds, metrics, imp, facts, xgb


daily, feats, preds, metrics, imp, facts, model = run_pipeline()

xgb_row = metrics.set_index("model").loc["XGBoost"]
naive_row = metrics.set_index("model").loc["Naive (tomorrow = today)"]
within5 = float(((preds.XGBoost - preds.actual).abs() / preds.actual < 0.05).mean())

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    for logo in (HERE / "bdaa_logo.png", HERE / "assets" / "bdaa_logo.png"):   # optional: put the BDAA logo next to app.py
        if logo.exists():
            st.image(str(logo), width=220)
            break
    st.markdown("### BDAA ML Track · Fall 2026")
    st.markdown("**Ameya Agarwala** · CSE  \n**Aaryan Gupta** · ECE")
    st.markdown("[Ameya on LinkedIn](https://www.linkedin.com/in/ameya-agarwala-b0208437a)  \n"
                "[Aaryan on LinkedIn](https://www.linkedin.com/in/aaryanvengupta)")
    st.divider()
    st.caption(f"Data: {facts['hours']:,} hourly AEP load readings, {facts['start'][:4]}–{facts['end'][:4]}, "
               "plus Columbus daily temperatures.")
    st.divider()
    st.markdown("**Open this app on your phone**")
    try:
        import qrcode
        buf = io.BytesIO()
        qrcode.make(APP_URL, box_size=20, border=2).save(buf, format="PNG")
        st.image(buf.getvalue(), width=180)
    except ImportError:
        pass
    st.markdown(f"[{APP_URL.removeprefix('https://')}]({APP_URL})")

# ---------------------------------------------------------------- header
st.title("⚡ AEP Critical Peak Day Predictor")
st.markdown("##### Forecasting tomorrow’s peak electricity demand, and flagging the days that matter most, one day ahead")

tabs = st.tabs(["Overview", "How it works", "Explore the data", "Results", "Try a forecast", "Why it matters", "Team & sources"])

# ================================================================ 1. OVERVIEW (Intro)
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average forecast error", f"{xgb_row.mape:.1f}%", help=f"{xgb_row.mae:,.0f} MW mean absolute error on 2017–18 days the model never saw")
    c2.metric("Critical peak days caught", f"{int(xgb_row.caught)} of {int(xgb_row.critical_days)}", help="Flagged a day ahead in the 2017–18 test period")
    c3.metric("Less error than a naive guess", f"{1 - xgb_row.mae / naive_row.mae:.0%}",
              help=f"Naive guess = tomorrow’s peak equals today’s ({naive_row.mae:,.0f} MW average error)")
    c4.metric("Data behind it", f"{facts['days']:,} days", help=f"{facts['start']} to {facts['end']}")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("What is this project?")
        st.markdown(
            "Every power grid has to be ready for its **few highest-demand days** of the year: the hottest summer "
            "afternoons and the coldest winter mornings. Those peaks decide how many power plants and power lines a "
            "utility needs, so they drive a large share of everyone’s electricity costs.\n\n"
            "**Critical peak pricing (CPP)** is a way to shrink those peaks: on a handful of announced *event days*, "
            "electricity costs much more during peak hours, so people pre-cool their homes, delay laundry or let smart "
            "thermostats adjust. But CPP only works if the utility can warn customers **the day before**.\n\n"
            "**Our goal:** use 14 years of data from American Electric Power (AEP) to\n"
            "1. predict **tomorrow’s peak load** (in megawatts), and\n"
            "2. flag days likely to be **critical peak days** (above the top 5% of the past year) in time to call a CPP event."
        )
    with right:
        st.subheader("Forecast vs. reality: winter 2017–18")
        win = preds.loc["2017-12-15":"2018-02-15"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=win.index, y=win.actual, name="Actual peak", line=dict(color=BLUE, width=2),
                                 hovertemplate="%{x|%b %d, %Y}<br>Actual: %{y:,.0f} MW<extra></extra>"))
        fig.add_trace(go.Scatter(x=win.index, y=win.XGBoost, name="Our forecast (made the day before)",
                                 line=dict(color=ORANGE, width=2), hovertemplate="%{x|%b %d, %Y}<br>Forecast: %{y:,.0f} MW<extra></extra>"))
        fig.add_trace(go.Scatter(x=win.index, y=win.threshold, name="Critical-day line", line=dict(color=GRAY, width=2, dash="dash"),
                                 hovertemplate="Critical-day line: %{y:,.0f} MW<extra></extra>"))
        fig.update_yaxes(title="Daily peak (MW)", tickformat=",")
        st.plotly_chart(style(fig, 380), width="stretch")
        w_crit = win.actual >= win.threshold
        w_flag = win.XGBoost >= win.threshold
        st.caption(f"During the January 2018 cold snap the forecast tracked the real peaks closely. In this window it flagged "
                   f"{int((w_crit & w_flag).sum())} of {int(w_crit.sum())} critical days, with {int((~w_crit & w_flag).sum())} "
                   f"false alarm{'' if int((~w_crit & w_flag).sum()) == 1 else 's'}.")

# ================================================================ 2. HOW IT WORKS (Methodology, plain language)
with tabs[1]:
    st.subheader("How we built it, step by step")
    steps = [
        ("Collect the data", f"We used {facts['hours']:,} hourly readings of how much electricity AEP’s customers used "
         f"({facts['start'][:4]}–{facts['end'][:4]}), plus the daily high and low temperature in Columbus."),
        ("Find each day’s peak", "We kept the single highest hour of each day: the number a utility has to be ready for. "
         f"That gave us {facts['days']:,} daily peaks."),
        ("Clean it up", "One “record” hour (25,695 MW on Oct 20, 2008) turned out to be a one-hour glitch on a mild "
         "66°F day, so we replaced it with the average of the hours around it."),
        ("Give the model clues", "For each day, the model sees what a utility would know the night before: today’s and "
         "recent peaks, the day of the week, whether it’s a holiday, and tomorrow’s temperature."),
        ("Learn from the past", f"We trained the models on {facts['train_start'][:4]}–{facts['train_end'][:4]} only."),
        ("Test on the future", f"Then we asked them to forecast every day of {facts['test_start'][:4]}–{facts['test_end'][:4]}, "
         "data they had never seen, and compared each forecast with what really happened."),
        ("Flag critical days", "If the forecast is above the top 5% of the past year’s peaks, that day gets flagged "
         "as a likely critical peak day."),
    ]
    for i, (title, text) in enumerate(steps, 1):
        st.markdown(f"**{i}. {title}.** {text}")

    st.subheader("Four models, from simple to smart")
    cols = st.columns(4)
    blurbs = [
        ("Naive guess", "“Tomorrow will look like today.” The baseline every model has to beat."),
        ("Linear regression", "Draws the best straight-line relationship between the clues and the peak."),
        ("Random forest", "Hundreds of decision trees vote on the answer, which can capture curves and combinations."),
        ("XGBoost", "Builds trees one after another, each fixing the last one’s mistakes. Best at the U-shaped temperature effect."),
    ]
    for col, (t, b) in zip(cols, blurbs):
        with col.container(border=True):
            st.markdown(f"**{t}**")
            st.write(b)

    with st.expander("Technical details"):
        st.markdown(
            f"- **Problem type:** supervised regression on tabular time-series data; one row per day, target = next day’s peak MW.\n"
            f"- **{facts['n_features']} features:** today’s peak, average and minimum load; yesterday’s peak; the peak on the same weekday last week; "
            "the 7-day average peak; today’s average temperature; tomorrow’s day of week, weekend and federal-holiday flags, month, and "
            "time of year (sine/cosine); tomorrow’s high, low and average temperature; cooling and heating degree days (vs 65°F); "
            "and the temperature change from today to tomorrow.\n"
            f"- **Chronological split:** train {facts['train_start']} → {facts['train_end']} ({facts['n_train']:,} days; it starts in "
            "mid-2005 because the critical-day line needs about a year of history), "
            f"test {facts['test_start']} → {facts['test_end']} ({facts['n_test']:,} days). No shuffling, so no information leaks from the future.\n"
            f"- **XGBoost:** {facts['xgb_trees']:,} trees, depth 4, learning rate 0.02. The tree count was chosen on a 2015–16 validation split, never on the test years.\n"
            "- **Critical day:** daily peak ≥ the 95th percentile of the previous 365 days’ peaks. A rolling threshold is used because AEP’s load "
            "fell over the decade, so a fixed cutoff would flag almost nothing in recent years.\n"
            "- **Tools:** Python, pandas, NumPy, scikit-learn, XGBoost, Plotly, Streamlit."
        )

# ================================================================ 3. EXPLORE THE DATA (EDA)
with tabs[2]:
    m = daily.index.month
    season = np.where(m.isin([12, 1, 2]), "Winter", np.where(m.isin([6, 7, 8]), "Summer", "Spring / fall"))
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Temperature drives the peak, in a U shape")
        fig = go.Figure()
        for rank, s in [(3, "Spring / fall"), (1, "Winter"), (2, "Summer")]:   # spring/fall drawn first, listed last
            g = daily[season == s]
            fig.add_trace(go.Scattergl(x=g.tavg_f, y=g.peak, mode="markers", name=s, legendrank=rank,
                                       marker=dict(color=SEASON_COLORS[s], size=5, opacity=0.55),
                                       customdata=g.index.strftime("%b %d, %Y"),
                                       hovertemplate="%{customdata}<br>Avg temp: %{x:.0f}°F<br>Peak: %{y:,.0f} MW<extra></extra>"))
        b = daily.groupby((daily.tavg_f // 4) * 4 + 2).peak.agg(["mean", "size"])
        b = b[b["size"] >= 15]
        fig.add_trace(go.Scatter(x=b.index, y=b["mean"], name="Average per 4°F", mode="lines", line=dict(color=INK, width=3), legendrank=4,
                                 hovertemplate="%{x:.0f}°F: %{y:,.0f} MW average<extra></extra>"))
        fig.update_xaxes(title="Daily average temperature, Columbus (°F)")
        fig.update_yaxes(title="Daily peak load (MW)", tickformat=",")
        st.plotly_chart(style(fig, 460), width="stretch")
    with right:
        st.subheader("What we found")
        st.markdown(
            f"- **Weather is the biggest driver.** Peaks are lowest around **56–60°F**. Above 65°F each extra degree adds about "
            f"**{facts['slope_hot']:,.0f} MW**; below 50°F each degree colder adds about **{facts['slope_cold']:,.0f} MW**. "
            "Heat pushes the grid more than twice as hard as cold.\n"
            f"- **Two peak seasons.** {facts['crit_share_peak_seasons']:.0%} of critical days fall in June–September or "
            "December–February. Summer peaks come around 5 pm (air conditioning); winter peaks around 8 am or 7 pm (heating).\n"
            f"- **Weekdays run hotter.** Weekday peaks average {facts['weekday_mean'] / facts['weekend_mean'] - 1:.0%} "
            f"(~{facts['weekday_mean'] - facts['weekend_mean']:,.0f} MW) above weekends.\n"
            f"- **Today predicts tomorrow.** Consecutive days’ peaks are strongly correlated (r = {facts['lag1']:.2f}).\n"
            f"- **Demand is falling.** The average daily peak dropped {1 - facts['mean_2017'] / facts['mean_2007']:.0%} "
            "from 2007 to 2017, so we define critical days relative to the *past year*.\n"
            "- **One bad reading.** The dataset’s “record” of 25,695 MW (Oct 20, 2008) was a single-hour spike on a 66°F day. We fixed it."
        )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average daily peak by month")
        mm = daily.groupby(daily.index.month).peak.mean()
        names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig = go.Figure(go.Bar(x=names, y=mm.values, marker_color=BLUE, marker_cornerradius=4,
                               hovertemplate="%{x}: %{y:,.0f} MW<extra></extra>"))
        fig.update_yaxes(title="MW", tickformat=",", range=[12000, 20500])
        st.plotly_chart(style(fig, 340, legend=False), width="stretch")
    with c2:
        st.subheader("Average daily peak by year")
        yy = daily.groupby(daily.index.year).peak.mean()
        yy = yy[(yy.index >= 2005) & (yy.index <= 2017)]   # 2004 and 2018 are partial years
        fig = go.Figure(go.Scatter(x=yy.index, y=yy.values, mode="lines+markers", line=dict(color=BLUE, width=2),
                                   marker=dict(size=8), hovertemplate="%{x}: %{y:,.0f} MW<extra></extra>"))
        fig.update_yaxes(title="MW", tickformat=",")
        fig.update_xaxes(dtick=2)
        st.plotly_chart(style(fig, 340, legend=False), width="stretch")
        st.caption("Full years only (2004 and 2018 are partial).")

# ================================================================ 4. RESULTS
with tabs[3]:
    st.subheader("How close were the forecasts?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average error (XGBoost)", f"{xgb_row.mae:,.0f} MW", f"{xgb_row.mae - naive_row.mae:,.0f} MW vs naive", delta_color="inverse")
    c2.metric("Average % error", f"{xgb_row.mape:.1f}%")
    c3.metric("Days within ±5%", f"{within5:.0%}")
    c4.metric("R² (variance explained)", f"{xgb_row.r2:.2f}")

    st.markdown("**Forecast vs. actual, every day of the 2017–18 test period.** Drag the slider under the chart to zoom in.")
    tp = preds.copy()
    act_crit = tp.actual >= tp.threshold
    flag = tp.XGBoost >= tp.threshold
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tp.index, y=tp.actual, name="Actual peak", line=dict(color=BLUE, width=2),
                             hovertemplate="%{x|%a %b %d, %Y}<br>Actual: %{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=tp.index, y=tp.XGBoost, name="XGBoost forecast", line=dict(color=ORANGE, width=2),
                             hovertemplate="Forecast: %{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=tp.index, y=tp.threshold, name="Critical-day line", line=dict(color=GRAY, width=2, dash="dash"),
                             hovertemplate="Critical-day line: %{y:,.0f} MW<extra></extra>"))
    for mask, name, sym, col in [(act_crit & flag, "Critical day: caught", "circle", INK),
                                 (act_crit & ~flag, "Critical day: missed", "x", INK),
                                 (~act_crit & flag, "False alarm", "triangle-up", MUTED)]:
        sub = tp[mask]
        y = sub.actual if name != "False alarm" else sub.XGBoost
        fig.add_trace(go.Scatter(x=sub.index, y=y, mode="markers", name=name,
                                 marker=dict(symbol=sym, size=10, color=col, line=dict(width=2, color="white") if sym != "x" else None),
                                 hovertemplate=f"{name}<br>%{{x|%b %d, %Y}}<extra></extra>"))
    fig.update_yaxes(title="Daily peak (MW)", tickformat=",")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08))
    st.plotly_chart(style(fig, 520), width="stretch")

    st.subheader("Model comparison (2017–18, never seen in training)")
    left, right = st.columns([1.35, 1])
    with left:
        tbl = pd.DataFrame({
            "Model": metrics.model.str.replace(" (tomorrow = today)", "", regex=False),
            "Error (MW)": metrics.mae.map("{:,.0f}".format),
            "Error %": metrics.mape.map("{:.1f}%".format),
            "R²": metrics.r2.map("{:.2f}".format),
            "Caught": metrics.caught.astype(str) + "/" + metrics.critical_days.astype(str),
            "False alarms": metrics.false_alarms.astype(str),
        })
        st.dataframe(tbl, hide_index=True, width="stretch")
        st.caption("Error = average distance between forecast and actual peak. Caught = critical days flagged a day ahead. "
                   "Naive = “tomorrow’s peak equals today’s.”")
    with right:
        fig = go.Figure(go.Bar(x=metrics.mae, y=metrics.model, orientation="h",
                               marker_color=[BLUE if m == "XGBoost" else "#b8b8b8" for m in metrics.model], marker_cornerradius=4,
                               text=[f"{v:,.0f} MW" for v in metrics.mae], textposition="outside",
                               hovertemplate="%{y}: %{x:,.0f} MW average error<extra></extra>"))
        fig.update_xaxes(title="Average error (MW), lower is better", range=[0, metrics.mae.max() * 1.32], showgrid=True, gridcolor=GRID)
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(style(fig, 230, legend=False), width="stretch")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Did it catch the critical days?")
        caught, total, fa = int(xgb_row.caught), int(xgb_row.critical_days), int(xgb_row.false_alarms)
        missed = tp[act_crit & ~flag]
        near = int(((missed.actual - missed.threshold) / missed.threshold < 0.01).sum())
        st.markdown(
            f"- ✅ **Caught {caught} of {total}** real critical peak days a day ahead ({xgb_row.recall:.0%} recall).\n"
            f"- ❌ **Missed {total - caught}.** {near} of them were less than 1% above the line.\n"
            f"- ⚠️ **{fa} false alarms**: {caught} of {caught + fa} flags were real ({xgb_row.precision:.0%} precision).\n\n"
            "A false alarm costs customers a little inconvenience; a missed day costs the utility the full peak. "
            "So a utility could lower the flag line to catch more days if it’s willing to accept more false alarms."
        )
        lin_row = metrics.set_index("model").loc["Linear regression"]
        st.markdown(
            f"**Why XGBoost over linear regression?** Linear regression also caught {int(lin_row.caught)} of {total}, but with "
            f"{int(lin_row.false_alarms)} false alarms instead of {fa}, and XGBoost’s error was {1 - xgb_row.mae / lin_row.mae:.0%} lower "
            f"({xgb_row.mae:,.0f} vs {lin_row.mae:,.0f} MW)."
        )
    with right:
        st.subheader("What the model relied on")
        top = imp.head(8).iloc[::-1]
        fig = go.Figure(go.Bar(x=top.share, y=[FRIENDLY.get(f, f) for f in top.feature], orientation="h",
                               marker_color=BLUE, marker_cornerradius=4, text=[f"{v:.0%}" for v in top.share], textposition="outside",
                               hovertemplate="%{y}: %{x:.1%} of the model’s gain<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", range=[0, top.share.max() * 1.25], title="Share of importance (gain)", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(style(fig, 330, legend=False), width="stretch")
        st.caption("Today’s peak and tomorrow’s temperature (cooling or heating need) carry most of the signal; weekday vs weekend is next.")

    # Stress test: numbers from a separate run (200 simulated forecasts, seed 42), not recomputed when the app starts
    st.subheader("Stress test: what if tomorrow’s temperature is only a forecast?")
    st.markdown("The model is given tomorrow’s actual temperature, but a real utility only has a forecast. So we added random "
                "error (standard deviation 3°F) to every high and low in 2017–18 and re-scored the same model, 200 times.")
    s1, s2, s3 = st.columns(3)
    s1.metric("Average error", "3.7%", help="3.1% with the real temperatures")
    s2.metric("Critical days caught", "21 of 29", help="Between 19 and 23 in 9 of 10 trials; 23 with the real temperatures")
    s3.metric("False alarms", "8", help="Between 5 and 11 in 9 of 10 trials; 6 with the real temperatures")
    st.caption("Medians of 200 simulated forecasts. With the real temperatures it was 3.1%, 23 of 29 and 6 false alarms. "
               "Linear regression under the same test: 4.2% error, 22 of 29 caught, 10 false alarms. "
               "With ±2°F of error XGBoost’s average error is 3.5%; with ±5°F, 4.3%.")

    with st.expander("Limitations"):
        st.markdown(
            "- The model was given tomorrow’s **actual** temperature in place of a weather forecast. With simulated ±3°F forecast "
            "error its average error rises from 3.1% to about 3.7% (see the stress test above).\n"
            "- One weather location (Columbus) stands in for a system that spans several states.\n"
            f"- The test period had only {total} critical days, so precision and recall would move a lot with a few more hits or misses.\n"
            "- Tree models can’t predict above the highest load they saw in training, which matters if a record heat wave arrives."
        )

# ================================================================ 5. TRY A FORECAST (interactive)
with tabs[4]:
    st.subheader("Pick a day and play forecaster")
    st.markdown("Choose any day in 2017–18 (days the model never trained on). You’ll see what the model predicted the night "
                "before and what actually happened. Then change tomorrow’s weather and watch the forecast move.")
    test_feats = feats.loc[facts["test_start"]:]
    default = pd.Timestamp("2018-01-02")
    c1, c2 = st.columns([1, 2])
    with c1:
        day = st.date_input("Day to forecast", value=default.date(), min_value=test_feats.index.min().date(),
                            max_value=test_feats.index.max().date())
    day = pd.Timestamp(day)
    if day not in test_feats.index:
        st.warning("No data for that day (a gap in the source data). Try a neighboring day.")
    else:
        row = test_feats.loc[day]
        with c2:
            st.markdown(f"**{day:%A, %B %d, %Y}** · Today’s peak (the day before): **{row.peak_today:,.0f} MW** · "
                        f"Critical-day line: **{row.thr:,.0f} MW**")
        a, b, c = st.columns(3)
        hi = a.slider("Tomorrow’s high (°F)", -10.0, 105.0, float(round(row.tmax_f_tmrw, 1)), step=0.1, format="%.1f")
        lo = b.slider("Tomorrow’s low (°F)", -25.0, 85.0, float(round(row.tmin_f_tmrw, 1)), step=0.1, format="%.1f")
        hol = c.toggle("Treat tomorrow as a holiday", value=bool(row.holiday))
        if lo > hi:
            st.info("The low is above the high, so they were swapped.")
            hi, lo = lo, hi

        def predict(r, hi_f, lo_f, holiday):
            r = r.copy()
            tavg = (hi_f + lo_f) / 2
            r["tmax_f_tmrw"], r["tmin_f_tmrw"], r["tavg_f_tmrw"] = hi_f, lo_f, tavg
            r["cdd_tmrw"], r["hdd_tmrw"] = max(tavg - 65, 0), max(65 - tavg, 0)
            r["temp_change"] = tavg - r["tavg_today"]
            r["holiday"] = int(holiday)
            return float(model.predict(pd.DataFrame([r[FEATURES]]).astype(float))[0])

        base = predict(row, row.tmax_f_tmrw, row.tmin_f_tmrw, row.holiday)
        what_if = predict(row, hi, lo, hol)
        changed = abs(what_if - base) >= 0.5

        k1, k2, k3 = st.columns(3)
        k1.metric("Model’s forecast", f"{what_if:,.0f} MW", f"{what_if - base:+,.0f} MW from your changes" if changed else None,
                  delta_color="off")
        k2.metric("What actually happened", f"{row.y:,.0f} MW")
        is_crit = what_if >= row.thr
        k3.metric("Critical peak day? (call a CPP event)", "Yes, likely" if is_crit else "Not likely")
        actually = "was" if row.y >= row.thr else "was not"
        st.markdown(
            f"With the real temperatures, the model forecast **{base:,.0f} MW**, off by **{base - row.y:+,.0f} MW** "
            f"({(base - row.y) / row.y:+.1%}). Your forecast is **{abs(what_if - row.thr):,.0f} MW "
            f"{'above' if is_crit else 'below'}** the critical-day line. In reality this day **{actually}** a critical peak day.")
        st.caption("The sliders start at the real temperatures; the model uses them the way it would use a weather forecast.")

        # sensitivity curve: forecast vs tomorrow's average temperature (keeping the high/low spread)
        spread = hi - lo
        temps = np.arange(-5, 96, 2)
        curve = [predict(row, t + spread / 2, t - spread / 2, hol) for t in temps]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=temps, y=curve, name="Forecast at that temperature", line=dict(color=ORANGE, width=2),
                                 hovertemplate="Avg %{x}°F → %{y:,.0f} MW<extra></extra>"))
        fig.add_hline(y=row.thr, line=dict(color=GRAY, dash="dash", width=2), annotation_text="Critical-day line",
                      annotation_position="top left")
        fig.add_trace(go.Scatter(x=[(hi + lo) / 2], y=[what_if], mode="markers", name="Your setting",
                                 marker=dict(size=13, color=ORANGE, line=dict(width=2, color="white")),
                                 hovertemplate="Your setting: %{y:,.0f} MW<extra></extra>"))
        fig.update_xaxes(title="Tomorrow’s average temperature (°F)", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title="Forecast peak (MW)", tickformat=",")
        st.plotly_chart(style(fig, 380), width="stretch")
        st.caption("Everything else about the day stays fixed; only tomorrow’s temperature changes along this curve.")

# ================================================================ 6. WHY IT MATTERS (Bonus: real-world benefit)
with tabs[5]:
    st.subheader("The real-world benefit")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**For the utility.** A grid has to be built for its peak. Power plants that run only on the year’s busiest hours are among "
            "the most expensive to keep around. If customers trim usage on the few critical days, the utility can rely on less "
            "of that standby capacity, and those savings flow into everyone’s rates.\n\n"
            "**For the grid.** Lower peaks mean less strain on transformers and power lines on the hottest and coldest days, "
            "when the risk of problems is highest.\n\n"
            "**For customers.** Critical peak pricing rewards people who shift usage on event days, by pre-cooling, running the "
            "dishwasher later or letting a smart thermostat adjust, with lower prices the rest of the time."
        )
    with c2:
        st.markdown(
            "**Where our model fits in.** None of that works without warning. Customers and smart thermostats need to know "
            "*the day before*. In our 2017–18 test the model would have given that notice for "
            f"**{int(xgb_row.caught)} of {int(xgb_row.critical_days)}** critical days, with **{int(xgb_row.false_alarms)}** false alarms, "
            "using only data a utility already has every evening.\n\n"
            "**Choosing the trade-off.** A utility could lower the flag line to catch more critical days at the cost of more "
            "false alarms, or raise it to bother customers less often. The model gives them a forecast in megawatts, not just a "
            "yes/no, so they can make that call."
        )
    st.info("Next steps: use real day-ahead weather forecasts instead of actual temperatures, add humidity and weather from "
            "more cities across AEP’s territory, and test on 2019–2025 load data.")

# ================================================================ 7. TEAM & SOURCES
with tabs[6]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Team")
        st.markdown("**Ameya Agarwala**, Computer Science & Engineering · "
                    "[LinkedIn](https://www.linkedin.com/in/ameya-agarwala-b0208437a)\n\n"
                    "**Aaryan Gupta**, Electrical & Computer Engineering · "
                    "[LinkedIn](https://www.linkedin.com/in/aaryanvengupta)\n\n"
                    "Big Data & Analytics Association (BDAA), Machine Learning Track, The Ohio State University, Fall 2026.")
    with c2:
        st.subheader("Data sources")
        st.markdown(
            "- **Load:** Rob Mulla, *Hourly Energy Consumption* (PJM hourly load, AEP zone), Kaggle: "
            "[kaggle.com/datasets/robikscube/hourly-energy-consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)\n"
            "- **Weather:** Open-Meteo Historical Weather API, Columbus, OH (39.96°N, 83.00°W): "
            "[open-meteo.com](https://open-meteo.com/en/docs/historical-weather-api)"
        )
    st.caption("Built with Python, pandas, scikit-learn, XGBoost, Plotly and Streamlit.")
