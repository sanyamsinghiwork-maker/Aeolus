"""Upload OMNI files, score candidate anomalies, and compare earlier intervals."""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import detect  # noqa: E402
from aeolus import build_catalogue  # noqa: E402
from clean_omni import clean, clean_dataframe  # noqa: E402
from detect_ml import MLDetector  # noqa: E402
from event_probability import fit_calibrated_probabilities  # noqa: E402
from intervals import evaluate as evaluate_dst_proxy  # noqa: E402
from literature_events import detect_events  # noqa: E402
from period_report import analyze_period, compare_interval_to_references  # noqa: E402

st.set_page_config(page_title="Aeolus | Solar wind monitor", layout="wide")
NEEDED = ["Vsw", "Np", "Tp", "B_avg", "Bz_gsm", "Dst"]
ANALOG_FEATURES = ["duration_h", "Vsw_max", "Np_max", "Tp_max", "B_max", "Bz_min"]
PROB_COLS = [
    ("prob_icme_mc_pct", "ICME / Magnetic Cloud", "#c0392b"),
    ("prob_shock_sheath_pct", "IP Shock / Sheath", "#e67e22"),
    ("prob_cir_sir_pct", "CIR / SIR (Corotating)", "#2980b9"),
    ("prob_nrf_pct", "Nearly Radial Field (NRF)", "#16a085"),
    ("prob_hcs_pct", "HCS / Sector Boundary", "#8e44ad"),
    ("prob_subalfvenic_pct", "Sub-Alfvenic Depletion", "#2c3e50"),
    ("prob_background_pct", "Background / Unknown", "#95a5a6"),
]


def _file_fingerprint(upload) -> tuple[str, str]:
    if upload is None:
        return ("", "")
    raw = upload.getvalue()
    return (upload.name, hashlib.sha256(raw).hexdigest())


def load_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(raw_bytes))
    time_col = "time" if "time" in frame.columns else frame.columns[0]
    frame[time_col] = pd.to_datetime(frame[time_col], errors="coerce")
    frame = frame.dropna(subset=[time_col]).set_index(time_col)
    frame.index.name = "time"
    cleaned, _, _ = clean_dataframe(frame)
    return cleaned


def load_dat_bytes(raw_bytes: bytes) -> pd.DataFrame:
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as tmp:
            tmp.write(raw_bytes)
            path = tmp.name
        frame, _ = clean(path)
        return frame
    finally:
        if path and Path(path).exists():
            Path(path).unlink()


@st.cache_data(show_spinner=False)
def load_uploads_cached(file_payloads: tuple[tuple[str, bytes], ...]) -> pd.DataFrame:
    """Parse and validate uploaded OMNI .dat/.csv files once per unique file set."""
    frames = []
    for name, raw_bytes in file_payloads:
        suffix = Path(name).suffix.lower()
        if suffix == ".dat":
            frame = load_dat_bytes(raw_bytes)
        elif suffix == ".csv":
            frame = load_csv_bytes(raw_bytes)
        else:
            raise ValueError(f"Unsupported file type for {name}; upload .dat or .csv files.")
        missing = [c for c in NEEDED if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")
        for col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frames.append(frame)
    data = pd.concat(frames).sort_index()
    if data.index.has_duplicates:
        duplicate_rows = int(data.index.duplicated(keep=False).sum())
        duplicate_extra = int(data.index.duplicated().sum())
        duplicate_groups = int(data.index[data.index.duplicated(keep=False)].nunique())
        duplicate_pct = 100 * duplicate_extra / max(len(data), 1)
        examples = data.index[data.index.duplicated(keep=False)].unique()[:5].astype(str).tolist()
        raise ValueError(
            f"Uploads contain {duplicate_groups} duplicate timestamps ({duplicate_rows} affected rows; "
            f"{duplicate_extra} extra rows, {duplicate_pct:.2f}% of uploaded rows). "
            f"Remove overlapping files or resolve the duplicates. Examples: {examples}"
        )
    return data


def validate_reference_table(frame: pd.DataFrame, id_column: str, required: list[str],
                             date_columns: tuple[str, str] | None = None) -> pd.DataFrame:
    """Validate a reference catalogue before it is written into the project."""
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    result = frame.copy()
    ids = result[id_column].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError(f"Every row needs a {id_column} value.")
    if ids.duplicated().any():
        raise ValueError(f"Each {id_column} must be unique.")
    result[id_column] = ids
    for column in required:
        if column == id_column:
            continue
        values = result[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Every row needs a value for {column}.")
    if date_columns:
        start_col, end_col = date_columns
        starts = pd.to_datetime(result[start_col], errors="coerce")
        ends = pd.to_datetime(result[end_col], errors="coerce")
        if starts.isna().any() or ends.isna().any():
            raise ValueError(f"Enter valid dates in {start_col} and {end_col}.")
        if (ends < starts).any():
            raise ValueError("End dates must be on or after start dates.")
        result[start_col] = starts.dt.strftime("%Y-%m-%d")
        result[end_col] = ends.dt.strftime("%Y-%m-%d")
    for flag_column in ("earth_omni_comparable", "omni_proxy_supported"):
        if flag_column in result:
            flag = result[flag_column].astype("string").str.strip().str.lower()
            invalid = ~flag.isin(["true", "false", "1", "0", "yes", "no"])
            if invalid.any():
                raise ValueError(f"{flag_column} values must be true or false.")
            result[flag_column] = flag.isin(["true", "1", "yes"])
    for low_column, high_column in (("vsw_min_kms", "vsw_max_kms"),
                                   ("dst_abs_min_nt", "dst_abs_max_nt"),
                                   ("speed_min_kms", "speed_max_kms"),
                                   ("density_min_cm3", "density_max_cm3"),
                                   ("bmag_min_nt", "bmag_max_nt")):
        if low_column in result and high_column in result:
            low = pd.to_numeric(result[low_column], errors="coerce")
            high = pd.to_numeric(result[high_column], errors="coerce")
            if (low.notna() & high.notna() & (low > high)).any():
                raise ValueError(f"{low_column} cannot be greater than {high_column}.")
    return result


def append_reference_csv(upload, destination: Path, id_column: str, required: list[str],
                         date_columns: tuple[str, str] | None = None) -> int:
    if upload is None:
        raise ValueError("Choose a CSV file to import first.")
    existing = pd.read_csv(destination)
    incoming = pd.read_csv(io.BytesIO(upload.getvalue()))
    missing = [column for column in required if column not in incoming.columns]
    if missing:
        raise ValueError(f"The CSV is missing required columns: {', '.join(missing)}")
    incoming = incoming.reindex(columns=existing.columns)
    combined = pd.concat([existing, incoming], ignore_index=True)
    validated = validate_reference_table(combined, id_column, required, date_columns)
    temp_path = destination.with_name(destination.name + ".tmp")
    validated.to_csv(temp_path, index=False)
    temp_path.replace(destination)
    return len(incoming)


@st.cache_data(show_spinner=False)
def find_analogs(catalogue: pd.DataFrame) -> pd.DataFrame:
    """Rank each interval against earlier detected intervals by robust feature distance."""
    if catalogue.empty:
        return pd.DataFrame()
    ordered = catalogue.sort_values("start").reset_index(drop=True)
    feat_df = ordered[ANALOG_FEATURES].apply(pd.to_numeric, errors="coerce").copy()
    if "Tp_max" in feat_df.columns:
        feat_df["Tp_max"] = np.log10(feat_df["Tp_max"].where(feat_df["Tp_max"] > 0))
    rows = []
    for i, event in ordered.iterrows():
        if i < 3:
            continue
        x = feat_df.iloc[i]
        ref = feat_df.iloc[:i]
        med = ref.median()
        scale = ((ref - med).abs().median() * 1.4826)
        scale = scale.where(scale > 1e-6, ref.std().replace(0, 1.0)).fillna(1.0)
        ref = ref.fillna(med)
        x = x.fillna(med)
        distance = (((ref - x) / scale) ** 2).mean(axis=1) ** 0.5
        j = int(distance.idxmin())
        match = ordered.iloc[j]
        rows.append({
            "interval_id": int(event["id"]), "start": event["start"],
            "closest_past_interval": int(match["id"]), "past_start": match["start"],
            "feature_distance": round(float(distance.loc[j]), 2),
            "similarity_estimate_pct": round(100 * float(np.exp(-0.5 * distance.loc[j] ** 2)), 1),
            "past_Dst_min": match["Dst_min"],
            "past_type": match.get("most_likely_type", match["type_guess"]),
            "past_detected_by": match["detected_by"],
        })
    return pd.DataFrame(rows)


def dst_proxy_evaluation(scored: pd.DataFrame, train_years: tuple[int, ...]) -> pd.DataFrame:
    """Summarize hourly Dst proxy metrics by train/held-out split and detector."""
    if "flag_any" not in scored or "Dst" not in scored:
        return pd.DataFrame()
    years = sorted(int(year) for year in scored.index.year.unique())
    train = set(train_years)
    held_out = set(years) - train if train else set()
    definitions = []
    if train:
        definitions.append(("Training years (in sample)", sorted(train & set(years))))
    else:
        definitions.append(("All uploaded years (trained in sample)", years))
    if held_out:
        definitions.append(("Held-out years", sorted(held_out)))
        definitions.extend((f"Held-out {year}", [year]) for year in sorted(held_out))

    detectors = [
        ("Combined", "flag_any"),
        ("Statistical", "flag"),
        ("Isolation Forest", "flag_ml"),
    ]
    rows = []
    year_values = scored.index.year
    for split_name, split_years in definitions:
        subset = scored.loc[year_values.isin(split_years)]
        for detector_name, flag_col in detectors:
            if flag_col not in subset:
                continue
            metrics = evaluate_dst_proxy(subset, flag_col)
            rows.append({
                "Evaluation split": split_name,
                "Years": ", ".join(map(str, split_years)),
                "Detector": detector_name,
                "Valid Dst hours": metrics["dst_valid_hours"],
                "Storm hours (Dst ≤ −50 nT)": metrics["dst_storm_hours"],
                "Flagged hours": metrics["dst_flagged_hours"],
                "Accuracy %": metrics["dst_accuracy_pct"],
                "Balanced accuracy %": metrics["dst_balanced_accuracy_pct"],
                "Precision %": metrics["dst_precision_pct"],
                "Recall %": metrics["dst_recall_pct"],
                "F1 %": metrics["dst_f1_pct"],
                "Storm event recall % (48 h lead)": round(100 * metrics["storm_recall"], 1)
                if pd.notna(metrics["storm_recall"]) else np.nan,
            })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def analyze(data_sig: tuple, _data: pd.DataFrame, mode: str, threshold: float,
            bz_limit: float, flag_rate: float, train_years: tuple[int, ...]):
    scored = detect.score(_data, mode, z_threshold=threshold, bz_limit=bz_limit)
    years = scored.index.year
    training = scored.loc[years.isin(train_years)] if train_years else scored
    if int(training["z_Vsw"].notna().sum()) < 24:
        scored["ml_score"] = np.nan
        scored["flag_ml"] = False
        scored["flag_any"] = scored["flag"]
    else:
        model = MLDetector(flag_rate=flag_rate).fit(training)
        scored = model.score(scored)
        scored.loc[scored["flag_ml"] & ~scored["flag"], "driver"] = "ML (multivariate)"
        scored["flag_any"] = scored["flag"] | scored["flag_ml"]
    return scored, build_catalogue(scored)


@st.cache_data(show_spinner=False)
def cached_literature_events(data_sig: tuple, history_sig: tuple,
                             _data: pd.DataFrame, history_bytes: bytes | None):
    prior = pd.read_csv(io.BytesIO(history_bytes)) if history_bytes is not None else None
    return detect_events(_data, history=prior)


@st.cache_data(show_spinner=False)
def cached_event_probabilities(data_sig: tuple, labels_sig: tuple, cov_sig: tuple,
                               _data: pd.DataFrame, labels_bytes: bytes, cov_bytes: bytes):
    labels = pd.read_csv(io.BytesIO(labels_bytes))
    coverage = pd.read_csv(io.BytesIO(cov_bytes))
    return fit_calibrated_probabilities(_data, labels, coverage)


@st.cache_data(show_spinner=False)
def cached_period_analysis(cache_key: tuple, _data: pd.DataFrame, period_start, period_end,
                           _catalogue: pd.DataFrame, _literature_catalogue: pd.DataFrame,
                           ref_mtime: int, routine_mtime: int):
    references = pd.read_csv(ROOT / "data" / "events" / "historical_solar_wind_events.csv")
    routine_rules = pd.read_csv(ROOT / "data" / "events" / "solar_wind_routines.csv")
    return analyze_period(
        _data, period_start, period_end, _catalogue, _literature_catalogue, references, routine_rules
    )


def make_chart(scored: pd.DataFrame, catalogue: pd.DataFrame, view: str,
               highlight_periodic: bool = True) -> go.Figure:
    """Build observed or marked solar-wind chart without triggering re-analysis."""
    panels = [("Vsw", "Speed (km/s)"), ("Np", "Density (cm⁻³)"),
              ("B_avg", "|B| (nT)"), ("Bz_gsm", "Bz GSM (nT)"), ("Dst", "Dst (nT)")]
    colors = {"stat": "rgba(220,50,50,0.20)", "ml": "rgba(50,90,220,0.20)",
              "both": "rgba(130,50,190,0.26)"}
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.025)
    types = pd.Series("", index=scored.index, dtype="object")
    types.loc[scored["flag"] & ~scored["flag_ml"]] = "stat"
    types.loc[~scored["flag"] & scored["flag_ml"]] = "ml"
    types.loc[scored["flag"] & scored["flag_ml"]] = "both"

    show_lines = view in ("Original (unmarked)", "Marked anomalies")
    show_marks = view in ("Marked anomalies", "Anomalies only")

    for row, (col, label) in enumerate(panels, start=1):
        if show_lines:
            fig.add_trace(
                go.Scattergl(
                    x=scored.index, y=scored[col], mode="lines",
                    line={"width": 1, "color": "#333333" if view == "Original (unmarked)" else "#666666"},
                    name=label, showlegend=False,
                ),
                row=row, col=1,
            )
        if show_marks:
            for kind, color in [("stat", "#dc3232"), ("ml", "#325adc"), ("both", "#8232be")]:
                keep = (types == kind) & scored[col].notna()
                fig.add_trace(
                    go.Scattergl(
                        x=scored.index[keep], y=scored.loc[keep, col],
                        mode="markers", marker={"size": 5, "color": color},
                        name={"stat": "Statistical", "ml": "ML", "both": "Both"}[kind],
                        showlegend=(row == 1),
                    ),
                    row=row, col=1,
                )
        fig.update_yaxes(title_text=label, row=row, col=1)

    shapes = []
    if show_marks and catalogue is not None and not catalogue.empty:
        for _, event in catalogue.iterrows():
            is_periodic = (
                highlight_periodic
                and "periodicity_flag" in catalogue.columns
                and ("Significant" in str(event.periodicity_flag) or "Periodic" in str(event.periodicity_flag))
            )
            fill = "rgba(243,156,18,0.28)" if is_periodic else colors.get(event.detected_by, "rgba(130,50,190,0.22)")
            line_cfg = {"color": "#d35400", "width": 1.2, "dash": "dot"} if is_periodic else {"width": 0}
            x0 = pd.Timestamp(event.start).isoformat()
            x1 = (pd.Timestamp(event.end) + pd.Timedelta(hours=1)).isoformat()
            shapes.append({
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": x0,
                "x1": x1,
                "y0": 0.0,
                "y1": 1.0,
                "fillcolor": fill,
                "line": line_cfg,
                "layer": "below",
            })
    if shapes:
        fig.update_layout(shapes=shapes)

    fig.add_hline(y=0, line_color="black", line_width=0.5, row=4, col=1)
    fig.add_hline(y=-50, line_dash="dot", line_color="orange", row=5, col=1)
    fig.update_layout(height=780, margin={"l": 10, "r": 10, "t": 20, "b": 10},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0})
    return fig


def make_probability_chart(intervals: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of heuristic anomaly-type scores per interval."""
    fig = go.Figure()
    labels = [f"#{int(r.id)} ({pd.Timestamp(r.start):%m-%d %H:%M})" for _, r in intervals.iterrows()]
    for col, name, color in PROB_COLS:
        if col in intervals.columns:
            fig.add_trace(go.Bar(
                name=name, x=labels, y=intervals[col], marker_color=color,
                hovertemplate=f"{name}: %{{y:.1f}}%<extra></extra>",
            ))
    fig.update_layout(
        barmode="stack", height=400,
        yaxis={"title": "Physics attribution score (%)", "range": [0, 100]},
        xaxis={"title": "Detected interval"},
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0, "font": {"size": 11}},
    )
    return fig


def _render_chart_section(scored_period: pd.DataFrame, period_candidates: pd.DataFrame):
    st.subheader("Solar wind and candidate intervals")
    c_view, c_per = st.columns([3, 2])
    view = c_view.radio(
        "Graph view",
        ["Original (unmarked)", "Marked anomalies", "Anomalies only"],
        index=1,
        horizontal=True,
        key="aeolus_graph_view",
    )
    highlight_periodic = c_per.checkbox(
        "Highlight periodic anomalies (~27d CR, similar profile) in amber",
        value=True,
        key="aeolus_highlight_periodic",
    )
    saved_charts = st.session_state.get("aeolus_charts", {})
    chart_key = (view, highlight_periodic if view != "Original (unmarked)" else False)
    if chart_key not in saved_charts:
        saved_charts[chart_key] = make_chart(
            scored_period, period_candidates, view, highlight_periodic=highlight_periodic
        )
        st.session_state["aeolus_charts"] = saved_charts
    st.plotly_chart(saved_charts[chart_key], use_container_width=True)
    st.caption(
        "Red = statistical only · Blue = Isolation Forest only · Purple = both · "
        "Amber dotted band = periodic anomaly flagged for investigation · Orange line = Dst −50 nT"
    )


# Use @st.fragment when available (Streamlit >= 1.37) so switching graph views
# only reruns the chart block and never touches the rest of the page.
if hasattr(st, "fragment"):
    render_chart_section = st.fragment(_render_chart_section)
else:
    render_chart_section = _render_chart_section


# ----------------------------------------------------------------------- UI
st.title("Aeolus · Solar wind anomaly monitor")
st.caption("Upload NASA OMNI hourly files, select a period, and review data quality, anomaly intervals, and historical comparisons.")
uploads = st.file_uploader("Upload one or more OMNI files", type=["dat", "csv"], accept_multiple_files=True)
if not uploads:
    st.info("Upload .dat files or a CSV with time, Vsw, Np, Tp, B_avg, Bz_gsm, and Dst.")
    st.stop()

history_upload = st.file_uploader(
    "Optional: upload a saved paper-based event catalogue for historical comparisons",
    type=["csv"], key="literature_history")
st.subheader("Optional calibrated event-class model")
st.caption("By default, the dashboard uses the included NASA OMNI Dst storm proxy catalogue. Upload both files below to replace it with a reviewed event catalogue; the proxy only labels geomagnetic storms, not all solar-wind event types.")
event_labels_upload = st.file_uploader("Labeled event intervals CSV", type=["csv"], key="event_labels")
event_coverage_upload = st.file_uploader("Catalog coverage CSV", type=["csv"], key="event_coverage")

event_reference_path = ROOT / "data" / "events" / "historical_solar_wind_events.csv"
routine_reference_path = ROOT / "data" / "events" / "solar_wind_routines.csv"
default_event_labels_path = ROOT / "data" / "events" / "event_labels_dst_proxy.csv"
default_event_coverage_path = ROOT / "data" / "events" / "catalog_coverage_dst_proxy.csv"

try:
    file_payloads = tuple((u.name, u.getvalue()) for u in uploads)
    data_sig = tuple(_file_fingerprint(u) for u in uploads)
    data = load_uploads_cached(file_payloads)

    year_options = sorted(int(y) for y in data.index.year.unique())
    with st.sidebar:
        st.header("Detector settings")
        mode = st.radio("Baseline", ["retrospective", "realtime"], index=0, horizontal=True)
        threshold = st.slider("Robust z-score threshold", 2.0, 6.0, 3.5, 0.1)
        bz_limit = st.slider("Southward Bz limit (nT)", -20.0, -4.0, -10.0, 1.0)
        flag_rate = st.slider("Isolation Forest flag rate", 0.01, 0.10, 0.035, 0.005)
        train_years = tuple(st.multiselect("Isolation Forest training years", year_options, default=year_options[:1]))
        if not train_years or set(train_years) == set(year_options):
            st.warning("The Isolation Forest is trained on all uploaded years. There is no held-out year for evaluation.")
        else:
            held_out = sorted(set(year_options) - set(train_years))
            st.success(f"Held-out years for Dst proxy comparison: {', '.join(map(str, held_out))}")
        st.caption("Training years set the Isolation Forest threshold; they do not provide event labels.")
        if mode == "retrospective":
            st.warning("Retrospective mode uses a centered rolling baseline that includes future readings around each hour. Use realtime mode to assess a past-only baseline.")
        period_choice = st.date_input(
            "Report time period", value=(data.index.min().date(), data.index.max().date()),
            min_value=data.index.min().date(), max_value=data.index.max().date())
    if isinstance(period_choice, (tuple, list)):
        period_start, period_end = period_choice if len(period_choice) == 2 else (period_choice[0], period_choice[0])
    else:
        period_start = period_end = period_choice

    history_sig = _file_fingerprint(history_upload)
    if event_labels_upload is not None or event_coverage_upload is not None:
        if event_labels_upload is None or event_coverage_upload is None:
            raise ValueError("Upload both the event-label CSV and the catalog-coverage CSV.")
        event_labels_bytes = event_labels_upload.getvalue()
        event_coverage_bytes = event_coverage_upload.getvalue()
        event_labels_name = event_labels_upload.name
        calibration_source = "uploaded event catalogue"
    elif default_event_labels_path.is_file() and default_event_coverage_path.is_file():
        event_labels_bytes = default_event_labels_path.read_bytes()
        event_coverage_bytes = default_event_coverage_path.read_bytes()
        event_labels_name = default_event_labels_path.name
        calibration_source = "included NASA OMNI Dst storm proxy catalogue"
    else:
        event_labels_bytes = event_coverage_bytes = None
        event_labels_name = ""
        calibration_source = ""
    labels_sig = (event_labels_name, hashlib.sha256(event_labels_bytes).hexdigest()) if event_labels_bytes else ("", "")
    cov_sig = hashlib.sha256(event_coverage_bytes).hexdigest() if event_coverage_bytes else ""
    ref_mtime = event_reference_path.stat().st_mtime_ns
    routine_mtime = routine_reference_path.stat().st_mtime_ns

    run_key = (data_sig, mode, threshold, bz_limit, flag_rate, train_years,
               period_start, period_end, history_sig, labels_sig, cov_sig,
               ref_mtime, routine_mtime)

    # Only run/show status spinner when inputs or detector settings actually change
    if st.session_state.get("aeolus_run_key") != run_key:
        with st.status("Running anomaly detection and probabilistic attribution…", expanded=True) as status:
            st.write("1/4 Running statistical & Isolation Forest detectors…")
            scored, catalogue = analyze(data_sig, data, mode, threshold, bz_limit, flag_rate, train_years)
            calibrated_probabilities = pd.DataFrame()
            calibration_metrics = pd.DataFrame()
            calibration_status = pd.DataFrame()
            calibration_reliability = pd.DataFrame()
            calibration_error = None
            if event_labels_bytes is not None and event_coverage_bytes is not None:
                try:
                    (calibrated_probabilities, calibration_metrics, calibration_status,
                     calibration_reliability) = cached_event_probabilities(
                        data_sig, labels_sig, cov_sig, data,
                        event_labels_bytes, event_coverage_bytes,
                    )
                except Exception as exc:
                    calibration_error = str(exc)
            literature_catalogue = cached_literature_events(
                data_sig, history_sig, data,
                history_upload.getvalue() if history_upload is not None else None,
            )
            (period_data, period_stats, quality_report, routine_matches, reference_matches,
             period_candidates, period_literature) = cached_period_analysis(
                run_key, data, period_start, period_end, catalogue, literature_catalogue,
                ref_mtime, routine_mtime,
            )
            analogs_all = find_analogs(catalogue)
            st.write("4/4 Pre-rendering original and marked anomaly plots…")
            p_first = pd.Timestamp(period_start)
            p_last = pd.Timestamp(period_end) + pd.Timedelta(days=1) - pd.Timedelta(hours=1)
            scored_p = scored.loc[(scored.index >= p_first) & (scored.index <= p_last)]
            st.session_state["aeolus_charts"] = {
                ("Original (unmarked)", False): make_chart(
                    scored_p, period_candidates, "Original (unmarked)", highlight_periodic=False
                ),
                ("Marked anomalies", True): make_chart(
                    scored_p, period_candidates, "Marked anomalies", highlight_periodic=True
                ),
            }
            st.session_state["aeolus_run_key"] = run_key
            st.session_state["aeolus_results"] = {
                "scored": scored,
                "catalogue": catalogue,
                "calibrated_probabilities": calibrated_probabilities,
                "calibration_metrics": calibration_metrics,
                "calibration_status": calibration_status,
                "calibration_reliability": calibration_reliability,
                "calibration_error": calibration_error,
                "calibration_source": calibration_source,
                "literature_catalogue": literature_catalogue,
                "period_data": period_data,
                "period_stats": period_stats,
                "quality_report": quality_report,
                "routine_matches": routine_matches,
                "reference_matches": reference_matches,
                "period_candidates": period_candidates,
                "period_literature": period_literature,
                "analogs_all": analogs_all,
            }
            status.update(label="Analysis complete", state="complete", expanded=False)

    res = st.session_state["aeolus_results"]
    scored = res["scored"]
    catalogue = res["catalogue"]
    calibrated_probabilities = res["calibrated_probabilities"]
    calibration_metrics = res["calibration_metrics"]
    calibration_status = res["calibration_status"]
    calibration_reliability = res["calibration_reliability"]
    calibration_error = res["calibration_error"]
    calibration_source = res.get("calibration_source", calibration_source)
    period_stats = res["period_stats"]
    quality_report = res["quality_report"]
    routine_matches = res["routine_matches"]
    reference_matches = res["reference_matches"]
    period_candidates = res["period_candidates"]
    period_literature = res["period_literature"]
    analogs_all = res["analogs_all"]
except Exception as exc:
    st.error(str(exc))
    st.stop()

period_first = pd.Timestamp(period_start)
period_last = pd.Timestamp(period_end) + pd.Timedelta(days=1) - pd.Timedelta(hours=1)
scored_period = scored.loc[(scored.index >= period_first) & (scored.index <= period_last)]

n_periodic = (
    int(period_candidates["periodicity_flag"].str.contains("Significant|Periodic", na=False).sum())
    if period_candidates is not None and not period_candidates.empty and "periodicity_flag" in period_candidates.columns
    else 0
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Selected period", f"{period_start} to {period_end}")
c2.metric("Hourly coverage", f"{period_stats['coverage_pct']:.1f}%")
c3.metric("Missing hours", f"{period_stats['missing_timestamps']:,} / {period_stats['expected_hours']:,}")
c4.metric("Anomalous hours", f"{int(scored_period['flag_any'].sum()):,}")
c5.metric("Candidate intervals", len(period_candidates) if period_candidates is not None else 0)
c6.metric("Periodic / flagged", n_periodic)

st.subheader("Selected-period data quality")
st.dataframe(quality_report.round({"percent": 2}), use_container_width=True, hide_index=True)
st.caption("A missing hour is a timestamp absent from the selected time range; missing measurements are counted separately for each variable.")

st.subheader("Selected-period event statistics")
stat_cols = st.columns(6)
for col, label, key, fmt in [
    (stat_cols[0], "Peak speed", "peak_speed_kms", "{:.0f} km/s"),
    (stat_cols[1], "Minimum density", "minimum_density_cm3", "{:.2f} cm⁻³"),
    (stat_cols[2], "Peak |B|", "peak_field_nt", "{:.1f} nT"),
    (stat_cols[3], "Minimum Bz GSM", "minimum_bz_gsm_nt", "{:.1f} nT"),
    (stat_cols[4], "Minimum Dst", "minimum_dst_nt", "{:.0f} nT"),
    (stat_cols[5], "Candidates in period", "candidate_intervals", "{:d}"),
]:
    value = period_stats.get(key)
    col.metric(label, "—" if pd.isna(value) else fmt.format(int(value) if key == "candidate_intervals" else value))

st.subheader("Validation against Dst storm proxy")
proxy_metrics = dst_proxy_evaluation(scored, train_years)
if proxy_metrics.empty:
    st.info("No Dst-based proxy metrics are available for these uploads.")
else:
    st.caption(
        "This compares detector flags with observed Dst ≤ −50 nT storm hours. Dst is not a label for every "
        "solar-wind anomaly, so these are proxy metrics, not definitive anomaly accuracy. Prioritize balanced "
        "accuracy, precision, recall, F1, and storm-event recall over raw accuracy."
    )
    st.dataframe(
        proxy_metrics.round({
            "Accuracy %": 1, "Balanced accuracy %": 1, "Precision %": 1,
            "Recall %": 1, "F1 %": 1, "Storm event recall % (48 h lead)": 1,
        }),
        use_container_width=True, hide_index=True,
    )
    st.download_button(
        "Download Dst proxy evaluation CSV",
        proxy_metrics.to_csv(index=False),
        "aeolus_dst_proxy_evaluation.csv",
        "text/csv",
    )
    if mode == "retrospective":
        st.info("These comparisons use a retrospective centered baseline. They are suitable for historical analysis, not an operational real-time performance claim.")

# Interactive chart section (does NOT trigger re-analysis when switching views)
render_chart_section(scored_period, period_candidates)

st.subheader("Physics-based anomaly-type attribution (Li et al. 2021 + reference archetypes)")
if period_candidates is None or period_candidates.empty:
    st.info("No intervals met the current detector settings.")
else:
    only_flagged = st.checkbox(
        "Show only periodic or investigation-flagged intervals",
        value=False,
        key="filter_investigation_only",
    )
    display_df = period_candidates.copy()
    if only_flagged and "needs_investigation" in display_df.columns:
        display_df = display_df.loc[display_df["needs_investigation"].fillna(False)]

    if display_df.empty:
        st.info("No intervals match the current filter.")
    else:
        st.plotly_chart(make_probability_chart(display_df.head(30)), use_container_width=True)
        prob_cols_present = [c for c, _, _ in PROB_COLS if c in display_df.columns]
        attr_cols = [
            c for c in [
                "id", "start", "end", "duration_h", "most_likely_type", "top_probability_pct",
                "periodicity_flag", "recurrence_p_value", "nearest_recurrence_days", "needs_investigation",
                "evidence_summary", *prob_cols_present,
            ]
            if c in display_df.columns
        ]
        st.dataframe(display_df[attr_cols], use_container_width=True, hide_index=True)
        st.caption(
            "These are normalized, hand-tuned rule scores, not calibrated probabilities. They combine "
            "OMNI-observable criteria from Li et al. (2021) "
            "(low Tp/Tex <= 0.5, low beta <= 0.1, nearly radial field |Bx/B| >= 0.9) with shock/sheath, "
            "CIR/SIR, HCS, and sub-Alfvenic depletion signatures. Sunward strahls (Qs), CSEs, and SEDs "
            "require suprathermal electron (SWEA) data not included in hourly OMNI2."
        )

st.subheader("Candidate anomaly intervals (full summary)")
if period_candidates is None or period_candidates.empty:
    st.info("No intervals met the current detector settings.")
else:
    show = [c for c in ["id", "start", "end", "duration_h", "Vsw_max", "Np_max", "B_max",
                        "Bz_min", "Dst_min", "most_likely_type", "top_probability_pct",
                        "periodicity_flag", "needs_investigation", "type_guess",
                        "detected_by", "main_driver"]
            if c in period_candidates.columns]
    st.dataframe(period_candidates[show], use_container_width=True, hide_index=True)
    st.download_button("Download interval catalogue", period_candidates.to_csv(index=False),
                       f"aeolus_candidate_intervals_{period_start}_{period_end}.csv", "text/csv")

st.subheader("Paper-based solar-wind anomaly episodes (Li et al. 2021)")
if period_literature is None or period_literature.empty:
    st.info("No low-temperature, low-beta, or nearly radial field (NRF) episodes met the Li et al. (2021) criteria.")
else:
    paper_cols = [c for c in ["event_id", "event_type", "start", "end", "duration_h", "criterion",
                              "relatedness_probability_pct", "nearest_prior_event_id", "nearest_feature_distance"]
                  if c in period_literature.columns]
    st.dataframe(period_literature[paper_cols], use_container_width=True, hide_index=True)
    st.download_button("Download paper-based event catalogue", period_literature.to_csv(index=False),
                       f"aeolus_literature_events_{period_start}_{period_end}.csv", "text/csv")
st.caption("Implements Li et al. (2021) OMNI-compatible criteria: low Tp (Tp/Tex <= 0.5), low plasma beta (<= 0.1), and nearly radial field (|Bx/B| >= 0.9 when Bx is present). Relatedness is a smoothed nearest-neighbor vote among earlier episodes, not a calibrated probability.")

st.subheader("Routine-pattern comparisons")
if routine_matches.empty:
    st.info("No routine patterns could be evaluated for this period.")
else:
    st.dataframe(routine_matches.round({"match_pct": 1}), use_container_width=True, hide_index=True)
st.caption("Routine percentages show how often the period overlaps the supplied summary ranges. CIR is a screening proxy, not a validated event probability.")

def _render_historical_comparison(full_data: pd.DataFrame, candidates: pd.DataFrame, ref_path: Path):
    st.subheader("Similarity to historical event references (per detected interval)")
    refs = pd.read_csv(ref_path)
    if candidates is None or candidates.empty:
        st.info("No detected intervals in this period to compare against historical storms.")
        return
    ordered = candidates.sort_values("Dst_min", ascending=True, na_position="last").reset_index(drop=True)
    options = [
        f"#{int(r.id)} | {pd.Timestamp(r.start):%Y-%m-%d %H:%M} ({int(r.duration_h)}h) | "
        f"{r.get('most_likely_type', r.get('type_guess', ''))} | Dst min {r.Dst_min:.0f} nT"
        for _, r in ordered.iterrows()
    ]
    choice = st.selectbox(
        "Select a detected interval to compare against historical storms (sorted by strongest Dst)",
        options, index=0, key="hist_interval_selector",
    )
    sel_row = ordered.iloc[options.index(choice)]
    iv_matches = compare_interval_to_references(full_data, sel_row["start"], sel_row["end"], refs)
    if iv_matches.empty:
        st.info("No historical reference records are available.")
    else:
        st.dataframe(iv_matches.round({"similarity_estimate_pct": 1}), use_container_width=True, hide_index=True)
    st.caption(
        "Compares the single selected event interval (not the entire multi-year window) against historical storm "
        "summaries. These are signature resemblance scores, not calibrated probabilities of event identity."
    )


if hasattr(st, "fragment"):
    st.fragment(_render_historical_comparison)(data, period_candidates, event_reference_path)
else:
    _render_historical_comparison(data, period_candidates, event_reference_path)

st.subheader("Similarity to earlier detected intervals")
if period_candidates is None or period_candidates.empty or analogs_all.empty:
    analogs = pd.DataFrame()
else:
    analogs = analogs_all[analogs_all["interval_id"].isin(period_candidates["id"])]
if analogs.empty:
    st.info("Upload multiple years with earlier detected intervals to compare past patterns.")
else:
    st.dataframe(analogs, use_container_width=True, hide_index=True)
st.caption("Matches are nearest feature comparisons among earlier uploaded intervals, not confirmed event identifications.")

st.subheader("Calibrated event-class probabilities (supervised catalog model)")
if not calibration_source:
    st.info("Upload both an event-label CSV and a catalog-coverage CSV to train this model. See data/events/README.md for their formats and completeness requirements.")
elif calibration_error:
    st.warning(f"The calibrated model could not be trained: {calibration_error}")
elif not calibration_status.empty:
    st.caption(f"Catalogue: {calibration_source}. The included catalogue labels Dst ≤ −50 nT storm intervals only; it does not label all solar-wind event types.")
    st.dataframe(calibration_status, use_container_width=True, hide_index=True)
if not calibration_metrics.empty:
    st.caption("Evaluation uses a later, held-out time period. Probabilities refer to whether an hourly reading falls within the named catalogued event class; they do not identify a specific historical event.")
    st.dataframe(calibration_metrics.round({"test_prevalence_pct": 3, "brier_score": 4,
                                              "training_climatology_pct": 3,
                                              "brier_skill_vs_training_climatology": 3,
                                              "log_loss": 4, "average_precision": 4,
                                              "expected_calibration_error": 4}),
                 use_container_width=True, hide_index=True)
    if not calibration_reliability.empty:
        reliability_figure = go.Figure()
        reliability_figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                                line={"dash": "dash", "color": "gray"},
                                                name="Perfect calibration"))
        for event_type, group in calibration_reliability.groupby("event_type"):
            reliability_figure.add_trace(go.Scatter(
                x=group["mean_probability"], y=group["observed_frequency"],
                mode="lines+markers", name=str(event_type),
                text=group["samples"].astype(str) + " test hours",
                hovertemplate="%{fullData.name}<br>Predicted %{x:.1%}<br>Observed %{y:.1%}<br>%{text}<extra></extra>"))
        reliability_figure.update_layout(xaxis={"title": "Mean predicted probability", "range": [0, 1]},
                                         yaxis={"title": "Observed event frequency", "range": [0, 1]},
                                         height=400, margin={"l": 10, "r": 10, "t": 20, "b": 10})
        st.plotly_chart(reliability_figure, use_container_width=True)
if not calibrated_probabilities.empty:
    period_probabilities = calibrated_probabilities.loc[
        (calibrated_probabilities["time"] >= period_first)
        & (calibrated_probabilities["time"] <= period_last)]
    if period_probabilities.empty:
        st.info("The selected dates precede the model's calibration cutoff or have no scored hourly readings. Select later dates to view out-of-sample probabilities.")
    else:
        probability_wide = period_probabilities.pivot(index="time", columns="event_type",
                                                       values="event_probability_pct")
        st.line_chart(probability_wide, y_label="Calibrated hourly event probability (%)")
        st.dataframe(period_probabilities.sort_values("event_probability_pct", ascending=False).head(30),
                     use_container_width=True, hide_index=True)
        st.download_button("Download selected-period event probabilities",
                           period_probabilities.to_csv(index=False),
                           f"aeolus_calibrated_probabilities_{period_start}_{period_end}.csv", "text/csv")

with st.expander("How to interpret results"):
    st.markdown("""
    - The statistical detector finds values unusual relative to a rolling 27-day local baseline.
    - Isolation Forest finds unusual multivariate combinations of measurements.
    - **Periodic anomalies** are flagged in amber when statistically significant recurrence near the 27.3-day Carrington rotation is detected.
    - **Rule-based anomaly-type attribution** scores each interval against Li et al. (2021) OMNI-compatible signatures (low Tp/Tex, low plasma beta, nearly radial IMF) and reference archetypes (ICME/MC, IP shock/sheath, CIR/SIR, HCS, sub-Alfvenic depletion). These normalized scores are not calibrated probabilities.
    - **Calibrated event-class probabilities** are trained from user-supplied catalog labels and shown only after the temporal calibration cutoff.
    - Dst is shown as a response check; it is not a detector input.
    """)

with st.expander("Manage historical events and solar-wind routines"):
    st.caption("Your earlier PDF summaries are already included in these catalogues. Add records in the editable tables or import CSV rows; changes are saved in this project's data/events folder and reused on the next dashboard run.")
    event_tab, routine_tab = st.tabs(["Historical events", "Solar-wind routines"])

    with event_tab:
        event_table = pd.read_csv(event_reference_path)
        st.download_button("Download historical event CSV", event_table.to_csv(index=False),
                           "historical_solar_wind_events.csv", "text/csv", key="download_hist_catalogue")
        event_import = st.file_uploader("Import event rows from CSV", type=["csv"], key="import_hist_catalogue")
        if st.button("Import event rows", key="import_hist_button"):
            try:
                added = append_reference_csv(
                    event_import, event_reference_path, "reference_id",
                    ["reference_id", "event_name", "start_date", "end_date", "event_class",
                     "earth_omni_comparable", "reported_summary", "source_file"],
                    ("start_date", "end_date"))
                st.session_state["catalogue_notice"] = f"Imported {added} event row(s)."
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        event_edit = st.data_editor(
            event_table, num_rows="dynamic", use_container_width=True, height=360,
            key=f"historical_event_editor_{event_reference_path.stat().st_mtime_ns}")
        if st.button("Save historical event catalogue", key="save_hist_catalogue"):
            try:
                event_edit = validate_reference_table(
                    event_edit, "reference_id",
                    ["reference_id", "event_name", "start_date", "end_date", "event_class",
                     "earth_omni_comparable", "reported_summary", "source_file"],
                    ("start_date", "end_date"))
                temp_path = event_reference_path.with_name(event_reference_path.name + ".tmp")
                event_edit.to_csv(temp_path, index=False)
                temp_path.replace(event_reference_path)
                st.session_state["catalogue_notice"] = "Historical event catalogue saved."
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    with routine_tab:
        routine_table = pd.read_csv(routine_reference_path)
        st.download_button("Download solar-wind routine CSV", routine_table.to_csv(index=False),
                           "solar_wind_routines.csv", "text/csv", key="download_routine_catalogue")
        routine_import = st.file_uploader("Import routine rows from CSV", type=["csv"], key="import_routine_catalogue")
        if st.button("Import routine rows", key="import_routine_button"):
            try:
                added = append_reference_csv(
                    routine_import, routine_reference_path, "routine_id",
                    ["routine_id", "routine_name", "omni_proxy_supported", "reference_note", "source_file"])
                st.session_state["catalogue_notice"] = f"Imported {added} routine row(s)."
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        routine_edit = st.data_editor(
            routine_table, num_rows="dynamic", use_container_width=True, height=360,
            key=f"routine_editor_{routine_reference_path.stat().st_mtime_ns}")
        if st.button("Save solar-wind routine catalogue", key="save_routine_catalogue"):
            try:
                routine_edit = validate_reference_table(
                    routine_edit, "routine_id",
                    ["routine_id", "routine_name", "omni_proxy_supported", "reference_note", "source_file"])
                temp_path = routine_reference_path.with_name(routine_reference_path.name + ".tmp")
                routine_edit.to_csv(temp_path, index=False)
                temp_path.replace(routine_reference_path)
                st.session_state["catalogue_notice"] = "Solar-wind routine catalogue saved."
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

if notice := st.session_state.pop("catalogue_notice", None):
    st.toast(notice, icon="✅")
