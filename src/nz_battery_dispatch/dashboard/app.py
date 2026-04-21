"""Streamlit dashboard for the NZ Battery Dispatch Decision Support System.

Run with::

    streamlit run src/nz_battery_dispatch/dashboard/app.py

Reads the CSV / JSON artefacts the pipeline produces under ``data/outputs``,
plus the DuckDB warehouse and any trained forecaster, and presents five tabs:

    1. **Overview** — system snapshot, latest backtest metrics, pipeline status.
    2. **Dispatch** — hourly price / forecast band / action trail on the test set.
    3. **Scenarios & Ablation** — scenario breakdown + ablation comparison chart.
    4. **Monitoring** — drift metrics, retraining triggers, forecast calibration.
    5. **Forecast drivers** — top features per quantile.

The dashboard degrades gracefully: each tab displays a friendly message if the
required artefact isn't present yet.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

st.set_page_config(page_title="NZ Battery Dispatch", layout="wide")

# ----------------------------- helpers ----------------------------- #


@st.cache_data(show_spinner=False)
def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner=False)
def _read_csv_if_exists(path: str) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def _read_json_if_exists(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data[0] if isinstance(data, list) and data else data


def _kv(label: str, value: str) -> None:
    st.metric(label=label, value=value)


# ----------------------------- sidebar ----------------------------- #

st.sidebar.title("NZ Battery Dispatch")
config_path = st.sidebar.text_input("Config path", value="configs/base.yaml")
cfg = _load_config(config_path) if Path(config_path).exists() else None

if cfg is None:
    st.error(f"Config not found: {config_path}")
    st.stop()

output_dir = Path(cfg["paths"]["output_dir"])
region = cfg["data"]["default_region"]
backend = cfg["forecast"].get("backend", "gbr")

st.sidebar.markdown(f"**Region:** `{region}`")
st.sidebar.markdown(f"**Forecast backend:** `{backend}`")
st.sidebar.markdown(f"**Output dir:** `{output_dir}`")
st.sidebar.markdown("---")
st.sidebar.caption("Tip: regenerate artefacts with `make all` or the individual CLI commands.")

# ----------------------------- data ----------------------------- #

backtest_df = _read_csv_if_exists(output_dir / "backtest_results.csv")
backtest_metrics = _read_json_if_exists(output_dir / "backtest_metrics.json")
backtest_dsac_df = _read_csv_if_exists(output_dir / "backtest_results_dsac.csv")
backtest_dsac_metrics = _read_json_if_exists(output_dir / "backtest_metrics_dsac.json")
scenarios = _read_json_if_exists(output_dir / "scenario_summary.json")
monitoring = _read_json_if_exists(output_dir / "monitoring_report.json")
ablation_df = _read_csv_if_exists(output_dir / "ablation_results.csv")
feature_importance_df = _read_csv_if_exists(output_dir / "feature_importance.csv")
rolling_df = _read_csv_if_exists(output_dir / "rolling_retrain.csv")

# ----------------------------- tabs ----------------------------- #

tab_overview, tab_dispatch, tab_scenarios, tab_monitoring, tab_drivers = st.tabs(
    ["Overview", "Dispatch", "Scenarios & Ablation", "Monitoring", "Forecast drivers"]
)

# --- Overview --- #

with tab_overview:
    st.subheader(f"System snapshot · {region}")
    if backtest_metrics is None:
        st.info("No backtest artefacts yet. Run `python -m nz_battery_dispatch.cli backtest`.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            _kv("Realised P&L (NZD)", f"{backtest_metrics['realised_pnl']:,.0f}")
        with c2:
            _kv("Equivalent cycles", f"{backtest_metrics['equivalent_cycles']:.1f}")
        with c3:
            _kv("P&L / vol (ann.)", f"{backtest_metrics['pnl_vol_ratio_annualised']:.2f}")
        with c4:
            _kv("Avg. confidence", f"{backtest_metrics['average_confidence']:.2f}")
        with c5:
            _kv("Guardrail hits", int(backtest_metrics["guardrail_violations"]))

        action_cols = {
            "Charge": backtest_metrics["action_share_charge"],
            "Hold": backtest_metrics["action_share_hold"],
            "Discharge": backtest_metrics["action_share_discharge"],
        }
        st.markdown("**Action mix (rule-based)**")
        st.bar_chart(pd.Series(action_cols))

    if backtest_dsac_metrics is not None:
        st.markdown("---")
        st.subheader("DSAC policy vs rule-based")
        comp = pd.DataFrame(
            {
                "rule_based": backtest_metrics or {},
                "dsac": backtest_dsac_metrics,
            }
        ).T
        metric_cols = ["realised_pnl", "equivalent_cycles", "pnl_vol_ratio_annualised",
                       "action_share_charge", "action_share_hold", "action_share_discharge"]
        st.dataframe(comp[[c for c in metric_cols if c in comp.columns]], use_container_width=True)

# --- Dispatch --- #

with tab_dispatch:
    st.subheader("Price · forecast band · dispatch action")
    if backtest_df is None:
        st.info("No backtest results yet.")
    else:
        backtest_df = backtest_df.copy()
        backtest_df["timestamp"] = pd.to_datetime(backtest_df["timestamp"])
        n_rows = len(backtest_df)
        default_window = min(240, n_rows)
        max_start = max(0, n_rows - default_window)
        start = st.slider("Start index", 0, max_start, 0, 24)
        window = st.slider("Window (hours)", 24, 480, default_window, 24)
        view = backtest_df.iloc[start : start + window]

        band = alt.Chart(view).mark_area(opacity=0.25, color="#1f77b4").encode(
            x=alt.X("timestamp:T", title="Time"),
            y=alt.Y("pred_p10:Q", title="NZD/MWh"),
            y2="pred_p90:Q",
        )
        median_line = alt.Chart(view).mark_line(color="#1f77b4").encode(
            x="timestamp:T", y="pred_p50:Q"
        )
        actual = alt.Chart(view).mark_line(color="#2ca02c").encode(
            x="timestamp:T", y=alt.Y("price:Q", title="NZD/MWh")
        )
        layer = alt.layer(band, median_line, actual).resolve_scale(y="shared")
        st.altair_chart(layer, use_container_width=True)

        st.markdown("**SoC and dispatch actions**")
        dispatch = alt.Chart(view).mark_bar().encode(
            x="timestamp:T",
            y=alt.Y("signed_energy_mw:Q", title="Dispatch (MW)"),
            color=alt.Color("action:N"),
        )
        soc_line = alt.Chart(view).mark_line(color="#d62728").encode(
            x="timestamp:T", y=alt.Y("soc:Q", title="SoC")
        )
        st.altair_chart(dispatch, use_container_width=True)
        st.altair_chart(soc_line, use_container_width=True)

        recent = view[["timestamp", "price", "pred_p10", "pred_p50", "pred_p90",
                       "action", "signed_energy_mw", "soc", "confidence",
                       "risk_level", "reason_codes"]].tail(25)
        st.markdown("**Recent decisions**")
        st.dataframe(recent, use_container_width=True)

# --- Scenarios & Ablation --- #

with tab_scenarios:
    st.subheader("Operational scenarios")
    if scenarios is None:
        st.info("No scenario artefact yet.")
    else:
        scen_df = pd.DataFrame(scenarios).T.reset_index().rename(columns={"index": "scenario"})
        st.dataframe(scen_df, use_container_width=True)

    st.markdown("---")
    st.subheader("Ablation — design choices")
    if ablation_df is None:
        st.info("No ablation artefact yet. Run `python -m nz_battery_dispatch.cli ablate`.")
    else:
        st.dataframe(ablation_df, use_container_width=True)
        bar = (
            alt.Chart(ablation_df)
            .mark_bar()
            .encode(
                x=alt.X("variant:N", sort="-y"),
                y="realised_pnl:Q",
                color="variant:N",
                tooltip=list(ablation_df.columns),
            )
        )
        st.altair_chart(bar, use_container_width=True)
        if "realised_pnl" in ablation_df.columns and "full" in ablation_df["variant"].values:
            full_pnl = float(ablation_df.loc[ablation_df["variant"] == "full", "realised_pnl"].iloc[0])
            point_pnl = float(ablation_df.loc[ablation_df["variant"] == "point_forecast", "realised_pnl"].iloc[0])
            if full_pnl > 0:
                delta = (full_pnl - point_pnl) / full_pnl
                st.metric(
                    "Quantile-forecast uplift over point forecast",
                    f"{delta:.1%}",
                    help="Share of full-system P&L that would be lost by collapsing to a point forecast.",
                )

# --- Monitoring --- #

with tab_monitoring:
    st.subheader("Drift + forecast + policy monitoring")
    if monitoring is None:
        st.info("No monitoring artefact yet.")
    else:
        fc = monitoring.get("forecast_metrics", {})
        pol = monitoring.get("policy_metrics", {})
        c1, c2, c3 = st.columns(3)
        with c1:
            _kv("Test MAE", f"{fc.get('mae', 0):.2f}")
            _kv("Test RMSE", f"{fc.get('rmse', 0):.2f}")
        with c2:
            _kv("Pinball (p10)", f"{fc.get('pinball_p10', 0):.2f}")
            _kv("Pinball (p90)", f"{fc.get('pinball_p90', 0):.2f}")
        with c3:
            _kv("Interval coverage", f"{fc.get('interval_coverage', 0):.1%}")
            _kv("Retrain recommended", str(monitoring.get("retrain_recommended", False)))

        st.markdown("**Feature drift (PSI / KS)**")
        drift = monitoring.get("data_drift", {})
        drift_df = (
            pd.DataFrame({f: {"psi": v["psi"], "ks": v["ks_like"]} for f, v in drift.items()})
            .T.reset_index()
            .rename(columns={"index": "feature"})
            .sort_values("psi", ascending=False)
        )
        st.dataframe(drift_df, use_container_width=True)

    if rolling_df is not None:
        st.markdown("---")
        st.subheader("Rolling-origin retraining log")
        line = (
            alt.Chart(rolling_df.assign(test_end=pd.to_datetime(rolling_df["test_end"])))
            .mark_line(point=True)
            .encode(x="test_end:T", y="mae:Q", tooltip=list(rolling_df.columns))
        )
        st.altair_chart(line, use_container_width=True)
        st.dataframe(rolling_df, use_container_width=True)

# --- Forecast drivers --- #

with tab_drivers:
    st.subheader("Top forecast drivers")
    if feature_importance_df is None:
        st.info("No feature-importance artefact yet.")
    else:
        st.dataframe(feature_importance_df.head(25), use_container_width=True)
        if "quantile" in feature_importance_df.columns:
            chart = (
                alt.Chart(feature_importance_df.head(50))
                .mark_bar()
                .encode(
                    x=alt.X("importance:Q"),
                    y=alt.Y("feature:N", sort="-x"),
                    color="quantile:N",
                )
            )
        else:
            chart = (
                alt.Chart(feature_importance_df.head(15))
                .mark_bar()
                .encode(x="importance:Q", y=alt.Y("feature:N", sort="-x"))
            )
        st.altair_chart(chart, use_container_width=True)
