# IRL MRMS explorer

Interactive explorer of the discharge simulated by the UMN HLM CRB3 model over the whole Indian River Lagoon (IRL)
drainage network (45,976 links), forced with hourly MRMS rain from 2019-01-01 to 2026-12-08.

- **Parameters:** best set of experiment Exp13_TF (transfer functions calibrated at 5 USGS gauges, 2017–2022, on Q/mean(Q)).
- **Output links:** 33 links, the 32 points of `IDlink_IRL_Delf3D.gpkg` plus link 597892.
- **Volume correction:** because the calibration fitted the shape (Q/mean(Q)) and not the volume, the series at the
  5 gauge links are destandardized: `Q_corr = Q_sim / mean_sim(2020–2025) × mean_obs(2020–2025)`. Links without a gauge are shown
  as simulated.
- **Observations:** USGS hourly discharge; 2026 from
  [Model_validation_tool](https://github.com/nicolas998/Model_validation_tool) and USGS NWIS (Turkey Creek).

## What the app shows

- Map of the output links: gauges are colored by a metric (NSE, KGE, volume ratio, log NSE); click a point to select it.
- Hydrograph: observed (black line and dots), destandardized simulation (red), raw simulation (red dashed), and basin rain
  (grey bars on a second, inverted axis). The view is daily or hourly, for one year or for the whole run.
- Flow duration curve and Q-Q plot.
- Metrics at the gauges by period (2019, 2020–2025 fit, 2026) and by year.
- CSV download of the selected series.

## Caveats

- At several gauges the network link drains a different area than USGS reports (Turkey Creek 10.9 vs 272 km²), so the
  volume factors are large there (Turkey ×41) and its 2026 peaks are overestimated.
- 2020–2025 is the period of the volume factor; 2019 and 2026 are independent of it.

## Data (`data/`)

| File | Content |
|---|---|
| `q_raw.parquet` | hourly simulated discharge, before the volume correction (m³/s), one column per link |
| `rain.parquet` | hourly MRMS rain averaged over each link's drainage basin (mm/h) |
| `obs.parquet` | hourly USGS discharge at the 5 gauge links (m³/s) |
| `links.csv` | link names, gauges, drainage areas, volume factors, positions |
| `meta.json` | run description |

Times are UTC; a row labelled h is the mean over [h, h+1h).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
