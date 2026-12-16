"""IRL MRMS explorer: discharge of the UMN HLM CRB3 simulation of the Indian River Lagoon basin, 2019-2026.

Run with:  streamlit run app.py
Data in ./data (written by MRMS_2019_2026/scripts/make_webapp_data.py):
  q_raw.parquet  hourly simulated discharge of the 33 output links [m3/s], before the volume correction
  rain.parquet   hourly MRMS rain averaged over each link's drainage basin [mm/h]
  obs.parquet    hourly USGS discharge at the 5 gauge links [m3/s]
  links.csv      link names, gauges, drainage areas, volume factors and positions
  meta.json      run description
The destandardized (volume-corrected) series is Q_raw x factor (links.csv); the factor is 1 where there is no gauge.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

DATA = Path(__file__).resolve().parent / "data"
ALL_YEARS = "All years"
PROBS = np.linspace(0.0005, 0.9995, 600)          # quantile grid of the FDC and Q-Q plots
PLOT_HEIGHT = 470
OBS_C, SIM_C, RAIN_C = "#000000", "#d62728", "#8c8c8c"
BEST_STYLE = "font-weight: bold; color: #0a7d32"
LINK_TRACE = 1                                    # index of the clickable links trace in the map figure
PERIODS = {"2019 (spin-up year)": ("2019-01-01", "2019-12-31 23:00"),
           "2020–2025 (fit)": ("2020-01-01", "2025-12-31 23:00"),
           "2026 (to Dec 8)": ("2026-01-01", "2026-12-08 23:00"),
           "2019–2026": ("2019-01-01", "2026-12-08 23:00")}

st.set_page_config(page_title="IRL MRMS explorer", layout="wide")


# --------------------------------------------------------------------------- data


@st.cache_data
def load():
    meta = json.loads((DATA / "meta.json").read_text())
    links = pd.read_csv(DATA / "links.csv", dtype={"usgs_site": str}).set_index("IDlink")
    links.index = links.index.astype(str)
    links = pd.concat([links[links.gauge == 1], links[links.gauge == 0]])        # gauges first
    raw = pd.read_parquet(DATA / "q_raw.parquet")
    rain = pd.read_parquet(DATA / "rain.parquet")
    obs = pd.read_parquet(DATA / "obs.parquet")
    return meta, links, raw, rain, obs


def metrics(sim: pd.Series, obs: pd.Series) -> dict:
    d = pd.DataFrame({"s": sim, "o": obs}).dropna()
    if len(d) < 10 or d["o"].std() == 0:
        return {}
    s, o = d["s"].to_numpy(float), d["o"].to_numpy(float)
    r = float(np.corrcoef(s, o)[0, 1])
    alpha, beta = s.std() / o.std(), s.mean() / o.mean()
    p = (s > 0) & (o > 0)
    lo = np.log(o[p])
    return {"NSE": 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2),
            "KGE": 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2),
            "r": r, "Volume ratio": beta, "PBIAS %": 100 * (beta - 1),
            "log NSE": 1 - np.sum((np.log(s[p]) - lo) ** 2) / np.sum((lo - lo.mean()) ** 2), "Hours": len(d)}


@st.cache_data
def gauge_scores(link: str) -> pd.DataFrame:
    """Metrics of the destandardized and raw series at a gauge, by period and by calendar year."""
    _, links, raw, _, obs = load()
    destd = raw[link] * links.at[link, "factor"]
    rows = []
    spans = dict(PERIODS)
    spans.update({str(y): (f"{y}-01-01", f"{y}-12-31 23:00") for y in range(2019, 2027)})
    for name, (a, b) in spans.items():
        for series, s in (("destandardized", destd), ("raw", raw[link])):
            m = metrics(s.loc[a:b], obs[link].loc[a:b])
            if m:
                rows.append({"Period": name, "Series": series, **m})
    return pd.DataFrame(rows)


def quantiles(s: pd.Series) -> np.ndarray:
    v = s.dropna().to_numpy(float)
    return np.quantile(v, PROBS) if len(v) else np.full(PROBS.shape, np.nan)


meta, links, raw, rain, obs = load()
YEARS = sorted(set(raw.index.year))

# --------------------------------------------------------------------------- state (map click -> link)

if st.session_state.get("link") not in links.index:
    st.session_state.link = links.index[0]
_map_state = st.session_state.get("map")
_points = _map_state["selection"]["points"] if _map_state else []
_sel = tuple((p.get("curve_number"), p.get("point_index")) for p in _points)
if _sel and _sel != st.session_state.get("_last_map_sel"):
    st.session_state._last_map_sel = _sel
    curve, idx = _sel[0]
    if curve == LINK_TRACE and idx is not None:
        st.session_state.link = links.index[idx]

# --------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.selectbox("Link", list(links.index), key="link", format_func=lambda l: links.at[l, "label"],
                 help="The 5 USGS gauges first, then the other output links. Or click a point on the map.")
    year_choice = st.select_slider("Year", [ALL_YEARS, *YEARS], value=ALL_YEARS,
                                   help="One calendar year (UTC), or the whole run (2019-01-01 to 2026-12-08).")
    year = None if year_choice == ALL_YEARS else int(year_choice)
    step = st.radio("Time step", ["Daily", "Hourly"], index=0 if year is None else 1, horizontal=True,
                    help="Daily means (rain: daily totals) or hourly values.")
    show_raw = st.checkbox("Show raw simulation (before the volume correction)", value=True)
    log_y = st.toggle("Log scale (discharge)", value=False)
    st.header("Map")
    map_metric = st.selectbox("Color gauges by", ["NSE", "KGE", "Volume ratio", "log NSE"],
                              help="Metric of the destandardized series at each gauge, in the year chosen above "
                                   "(all years: 2019–2026). Links without a gauge are grey.")

link = st.session_state.link
info = links.loc[link]
is_gauge = bool(info["gauge"])
factor = float(info["factor"])
span = (f"{year}-01-01", f"{year}-12-31 23:00") if year else PERIODS["2019–2026"]
q_raw = raw[link].loc[span[0]:span[1]].astype(float)
q_cor = q_raw * factor
q_obs = obs[link].loc[span[0]:span[1]].astype(float) if is_gauge else None
p_rain = rain[link].loc[span[0]:span[1]].astype(float)

# --------------------------------------------------------------------------- header + map

st.title("IRL MRMS explorer")
st.caption(
    f"{meta['model']}. Parameters: {meta['parameters']}. Forcing: {meta['forcing']}. "
    f"Run {meta['run'][0]} to {meta['run'][1]} (UTC). Volume correction at the 5 gauges: "
    f"{meta['standardization']['destandardize']} with {meta['standardization']['standardize']}, means of "
    f"{meta['fit_period']['start'][:4]}–{meta['fit_period']['end'][:4]}; other links as simulated."
)

map_vals = []
for l in links.index:
    if links.at[l, "gauge"]:
        sc = gauge_scores(l)
        row = sc[(sc.Period == (str(year) if year else "2019–2026")) & (sc.Series == "destandardized")]
        map_vals.append(float(row[map_metric].iloc[0]) if len(row) else np.nan)
    else:
        map_vals.append(np.nan)
map_vals = np.array(map_vals)
fin = map_vals[np.isfinite(map_vals)]
if map_metric == "Volume ratio":
    d = float(np.max(np.abs(fin - 1))) if fin.size else 1.0
    color_kw = dict(colorscale="RdBu", cmin=1 - (d or 1), cmax=1 + (d or 1))
else:
    color_kw = dict(colorscale="Viridis", cmin=float(fin.min()) if fin.size else 0, cmax=float(fin.max()) if fin.size else 1)
gauge_mask = links["gauge"].to_numpy() == 1
_lo, _hi = color_kw["cmin"], color_kw["cmax"]
_scale = color_kw["colorscale"]


def _hex(v):
    if not np.isfinite(v):
        return "#8c8c8c"
    t = 0.5 if _hi == _lo else min(max((v - _lo) / (_hi - _lo), 0.0), 1.0)
    return sample_colorscale(_scale, [t])[0]


map_fig = go.Figure()
map_fig.add_trace(go.Scattermap(  # halo + label of the selected link (drawn first, below)
    lat=[info["lat"]], lon=[info["lon"]], mode="markers+text", marker=dict(size=30, color="black", opacity=0.35),
    text=[info["label"]], textposition="top right", textfont=dict(size=13, color="black"),
    hoverinfo="skip", showlegend=False))
map_fig.add_trace(go.Scattermap(  # LINK_TRACE: every link, clickable; gauges colored, others grey
    lat=links["lat"], lon=links["lon"], mode="markers",
    marker=dict(size=np.where(gauge_mask, 18, 10), color=[_hex(v) for v in map_vals]),
    unselected=dict(marker=dict(opacity=1)),
    customdata=[[links.at[l, "label"], links.at[l, "network_area_km2"],
                 ("USGS " + links.at[l, "usgs_site"]) if links.at[l, "gauge"] else "no gauge",
                 f"{v:.3f}" if np.isfinite(v) else "—"] for l, v in zip(links.index, map_vals)],
    hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[2]}<br>Drainage area %{customdata[1]:.1f} km²"
                  f"<br>{map_metric}: " + "%{customdata[3]}<extra></extra>",
    showlegend=False))
map_fig.add_trace(go.Scattermap(  # colorbar only (one invisible point)
    lat=[float(links["lat"].mean())], lon=[float(links["lon"].mean())], mode="markers", hoverinfo="skip",
    marker=dict(size=0, opacity=0, color=[_lo], showscale=True,
                colorbar=dict(title=dict(text=map_metric, side="right"), thickness=14), **color_kw),
    showlegend=False))
map_fig.update_layout(map=dict(style="carto-positron", center=dict(lat=float(links["lat"].mean()),
                                                                   lon=float(links["lon"].mean())), zoom=7.6),
                      margin=dict(l=0, r=0, t=0, b=0), height=430, clickmode="event+select")

map_col, info_col = st.columns([3, 1])
with map_col:
    st.caption(f"Gauges colored by {map_metric} of the destandardized series ({year or '2019–2026'}); "
               "grey: links without a gauge. Click a point to select it.")
    st.plotly_chart(map_fig, key="map", on_select="rerun", selection_mode="points", config={"scrollZoom": True})
with info_col:
    st.subheader(info["label"])
    if is_gauge:
        st.markdown(f"**USGS [{info['usgs_site']}](https://waterdata.usgs.gov/monitoring-location/USGS-{info['usgs_site']}/)**")
        st.metric("Drainage area: USGS / network link", f"{info['usgs_area_km2']:.1f} / {info['network_area_km2']:.1f} km²")
        st.metric("Volume factor", f"× {factor:.2f}")
        if isinstance(info["flag"], str) and info["flag"]:
            st.warning(info["flag"])
    else:
        st.metric("Drainage area (network)", f"{info['network_area_km2']:.1f} km²")
        st.caption("No gauge: the series is the simulation as it is (no volume correction).")
    if info["position"] != "gpkg point":
        st.caption(f"Position: {info['position']}.")
    st.metric("Mean simulated discharge" + ("" if year is None else f" ({year})"), f"{q_cor.mean():.3f} m³/s")

# --------------------------------------------------------------------------- hydrograph + FDC / Q-Q


def resample(s: pd.Series, how: str) -> pd.Series:
    return s if step == "Hourly" else (s.resample("D").sum() if how == "sum" else s.resample("D").mean())


st.divider()
hydro_col, dist_col = st.columns([2, 1])
with hydro_col:
    unit = "mm/day" if step == "Daily" else "mm/h"
    pr = resample(p_rain, "sum")
    hfig = make_subplots(specs=[[{"secondary_y": True}]])
    hfig.add_trace(go.Bar(x=pr.index, y=pr.values, marker=dict(color=RAIN_C, line=dict(width=0)), opacity=0.85,
                          name=f"Basin rain ({unit})"), secondary_y=True)
    qc = resample(q_cor, "mean")
    if show_raw and is_gauge:
        qr = resample(q_raw, "mean")
        hfig.add_trace(go.Scattergl(x=qr.index, y=qr.values, mode="lines", line=dict(color=SIM_C, dash="dash", width=1.3),
                                    name="Simulated, raw"), secondary_y=False)
    hfig.add_trace(go.Scattergl(x=qc.index, y=qc.values, mode="lines", line=dict(color=SIM_C, width=1.6),
                                name="Simulated, destandardized" if is_gauge else "Simulated"), secondary_y=False)
    top = float(np.nanmax(qc.values)) if len(qc) else 1.0
    if is_gauge:
        qo = resample(q_obs, "mean")
        hfig.add_trace(go.Scattergl(x=qo.index, y=qo.values, mode="lines+markers", line=dict(color=OBS_C, width=0.8),
                                    marker=dict(color=OBS_C, size=3), name="Observed (USGS)"), secondary_y=False)
        top = max(top, float(np.nanmax(qo.values)) if qo.notna().any() else 0.0)
    rmax = max(float(pr.max()) if len(pr) else 1.0, 1.0)
    hfig.update_yaxes(title_text="Discharge (m³/s)", secondary_y=False, type="log" if log_y else "linear",
                      **({} if log_y else {"range": [0, top * 1.55]}))
    hfig.update_yaxes(title_text=f"Rain ({unit})", secondary_y=True, range=[rmax * 3.0, 0], showgrid=False)
    hfig.update_layout(height=PLOT_HEIGHT, margin=dict(l=10, r=10, t=30, b=10), bargap=0, hovermode="x unified",
                       title=dict(text=f"{info['label']}: {step.lower()} discharge and basin rain"
                                       + ("" if year is None else f", {year}"), font=dict(size=14)),
                       legend=dict(orientation="h", yanchor="top", y=-0.12, font=dict(size=11)))
    st.plotly_chart(hfig, key="hydro")

with dist_col:
    views = ["Duration curve", "Q-Q plot"] if is_gauge else ["Duration curve"]
    view = st.segmented_control("View", views, default="Duration curve", label_visibility="collapsed") or "Duration curve"
    dfig = go.Figure()
    curves = [("Simulated, destandardized" if is_gauge else "Simulated", q_cor, dict(color=SIM_C, width=1.8))]
    if show_raw and is_gauge:
        curves.append(("Simulated, raw", q_raw, dict(color=SIM_C, dash="dash", width=1.6)))
    if is_gauge:                                  # FDC and Q-Q on the hours where the observation exists
        ok = q_obs.notna()
        curves = [(n, s[ok], ln) for n, s, ln in curves]
        qobs_q = quantiles(q_obs[ok])
    if view == "Duration curve":
        ex = (1 - PROBS) * 100
        if is_gauge:
            dfig.add_trace(go.Scatter(x=ex, y=qobs_q, mode="lines+markers", line=dict(color=OBS_C, width=0.8),
                                      marker=dict(color=OBS_C, size=3), name="Observed"))
        for n, s, ln in curves:
            dfig.add_trace(go.Scatter(x=ex, y=quantiles(s), mode="lines", line=ln, name=n))
        dfig.update_layout(xaxis=dict(title="Exceedance probability (%)"), yaxis=dict(title="Discharge (m³/s)", type="log"),
                           title=dict(text="Flow duration curve (hourly)", font=dict(size=14)))
    else:
        pos = qobs_q[qobs_q > 0]
        lo, hi = (float(pos.min()) if pos.size else 1e-3), float(np.nanmax(qobs_q))
        for n, s, ln in curves:
            qs = quantiles(s)
            dfig.add_trace(go.Scatter(x=qobs_q, y=qs, mode="lines", line=ln, name=n))
            lo, hi = min(lo, float(np.nanmin(qs[qs > 0], initial=lo))), max(hi, float(np.nanmax(qs)))
        dfig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#999999", dash="dot", width=1),
                                  name="1:1"))
        dfig.update_layout(xaxis=dict(title="Observed discharge (m³/s)", type="log"),
                           yaxis=dict(title="Simulated discharge (m³/s)", type="log"),
                           title=dict(text="Q-Q plot (hourly)", font=dict(size=14)))
    dfig.update_layout(height=PLOT_HEIGHT, margin=dict(l=10, r=10, t=30, b=10),
                       legend=dict(orientation="h", yanchor="top", y=-0.15, font=dict(size=11)))
    st.plotly_chart(dfig, key="dist")

# download of the selected link and period
out = pd.DataFrame({"rain_mm": resample(p_rain, "sum"), "q_sim_destd_cms": resample(q_cor, "mean")})
if is_gauge:
    out["q_sim_raw_cms"] = resample(q_raw, "mean")
    out["q_obs_cms"] = resample(q_obs, "mean")
st.download_button(f"Download this series ({step.lower()}, CSV)", out.rename_axis("time_utc").to_csv().encode(),
                   file_name=f"IRL_MRMS_{link}_{year or '2019_2026'}_{step.lower()}.csv", mime="text/csv")

# --------------------------------------------------------------------------- performance

st.divider()
st.subheader("Performance at the gauges")


def style(df: pd.DataFrame, higher: list, ratio: list):
    sty = df.style.format(precision=3, na_rep="—")
    if higher:
        sty = sty.highlight_max(subset=higher, props=BEST_STYLE)
    for c in ratio:
        dist = (df[c] - 1).abs()
        sty = sty.apply(lambda s, d=dist: np.where(d == d.min(), BEST_STYLE, ""), subset=[c])
    return sty


tab_g, tab_y, tab_all = st.tabs([f"{info['label']}" if is_gauge else "Selected link", "By year", "All gauges"])
with tab_g:
    if not is_gauge:
        st.info("This link has no gauge. Pick one of the 5 USGS gauges to see its metrics.")
    else:
        sc = gauge_scores(link)
        t = sc[sc.Period.isin(PERIODS)].copy()
        t["Hours"] = t["Hours"].astype(int)
        st.dataframe(style(t[["Period", "Series", "NSE", "KGE", "r", "log NSE", "Volume ratio", "PBIAS %", "Hours"]],
                           [], []), hide_index=True)
        st.caption("Hourly metrics where the observation exists. 2020–2025 is the period of the volume factor, so the "
                   "destandardized volume ratio is 1 there by construction; 2019 and 2026 are outside it. A constant "
                   "factor does not change r or the timing.")
with tab_y:
    if not is_gauge:
        st.info("This link has no gauge.")
    else:
        ym = st.segmented_control("Metric", ["NSE", "KGE", "Volume ratio"], default="NSE", key="year_metric") or "NSE"
        sc = gauge_scores(link)
        yr = sc[sc.Period.str.fullmatch(r"\d{4}")]
        yfig = go.Figure()
        yfig.add_vrect(x0=2019.5, x1=2025.5, fillcolor="gray", opacity=0.10, line_width=0)
        if ym == "Volume ratio":
            yfig.add_hline(y=1, line=dict(color="gray", dash="dot", width=1))
        for series, dash in (("destandardized", "solid"), ("raw", "dash")):
            v = yr[yr.Series == series]
            if series == "raw" and not show_raw:
                continue
            yfig.add_trace(go.Scatter(x=v.Period.astype(int), y=v[ym], mode="lines+markers", name=f"Simulated, {series}",
                                      line=dict(color=SIM_C, dash=dash, width=2), marker=dict(color=SIM_C, size=8),
                                      hovertemplate="%{y:.3f}"))
        yfig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                           title=dict(text=f"{info['label']}: {ym} by year (shaded: fit period)", font=dict(size=14)),
                           xaxis=dict(title="Year", dtick=1, showgrid=False), yaxis=dict(title=ym),
                           legend=dict(orientation="h", yanchor="top", y=-0.2))
        st.plotly_chart(yfig, key="by_year")
with tab_all:
    per = st.segmented_control("Period", list(PERIODS), default="2026 (to Dec 8)", key="all_period") or "2026 (to Dec 8)"
    rows = []
    for l in links.index[links.gauge == 1]:
        sc = gauge_scores(l)
        for series in ("destandardized", "raw"):
            r = sc[(sc.Period == per) & (sc.Series == series)]
            if len(r):
                rows.append({"Gauge": links.at[l, "label"], "Series": series,
                             **r[["NSE", "KGE", "r", "Volume ratio", "PBIAS %"]].iloc[0].to_dict()})
    st.dataframe(style(pd.DataFrame(rows), [], []), hide_index=True)

with st.expander("About this simulation and its caveats"):
    st.markdown(f"""
- **Model:** {meta['model']}; spin-up: {meta['spinup']}.
- **Parameters:** {meta['parameters']}. They were calibrated on Q/mean(Q), so the raw simulation has the right shape
  but not the volume; at the 5 gauges it is corrected with a constant factor (mean observed / mean simulated, {meta['fit_period']['start'][:4]}–{meta['fit_period']['end'][:4]}).
  Links without a gauge are **not** corrected.
- **Drainage areas:** at several gauges the network link drains a different area than USGS reports (Turkey Creek
  10.9 vs 272 km², Crane Creek 16.6 vs 32.6 km², South Prong 172.6 vs 90.7 km²), which explains most of the volume factors.
  Turkey's ×41 factor makes its November 2026 peak far too high.
- **Rain:** {meta['rain']}. **Observations:** {meta['observations']}.
- **Time:** {meta['time']}.
""")
