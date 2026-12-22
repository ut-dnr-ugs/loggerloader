from typing import Optional, Tuple, Iterable, Union, Dict, Sequence, Literal
import numpy as np
import re
import pandas as pd
import plotly.graph_objects as go
import logging

logger = logging.getLogger(__name__)

from loggerloader.barometric_correction import hourly_resample

TimestampLike = Union[str, pd.Timestamp]
DateRangeLike = Tuple[Optional[TimestampLike], Optional[TimestampLike]]
DateSelection = Union[
    TimestampLike,
    DateRangeLike,
    Sequence[Union[TimestampLike, DateRangeLike]],
]

METERS_TO_FEET = 3.28084
SOLINST_ZERO_OFFSET_FT = 31.17


DEFAULT_SPIKE_THRESHOLDS = {
    "level": 0.5,
    "temperature": 1.0,
    "specific_conductivity": 50.0
}

DEFAULT_RANGE_BOUNDS: Dict[str, Dict[str, Tuple[Optional[float], Optional[float]]]] = {
    "temperature": {
        "reject": (-2.0, 30.0),
        "warn": (-0.1, 25.0),
    },
    "temp": {
        "reject": (-2.0, 30.0),
        "warn": (-0.1, 25.0),
    },
    "level": {
        "reject": (-5.0, 500.0),
        "warn": (None, None),
    },
    "measuredlevel": {
        "reject": (25.0, 38.0),
        "warn": (27.0, 36.0),
    },
    "specific_conductivity": {
        "reject": (0.0, 100000.0),
        "warn": (20.0, 10000.0),
    },
    "spcond": {
        "reject": (0.0, 100000.0),
        "warn": (20.0, 10000.0),
    },
    "conductivity": {
        "reject": (0.0, 100000.0),
        "warn": (20.0, 10000.0),
    }
}

DEFAULT_FLATLINE_DURATIONS: Dict[str, Dict[str, Optional[str]]] = {
    "level": {
        "warn": "10h",
        "reject": "15h",
    },
    "measuredlevel": {
        "warn": "6h",
        "reject": "12h",
    },
    "temperature": {
        "warn": "20h",
        "reject": "30d",
    },
    "temp": {
        "warn": "20h",
        "reject": "30d",
    },
    "specific_conductivity": {
        "warn": "30h",
        "reject": "60h",
    },
    "spcond": {
        "warn": "30h",
        "reject": "60h",
    },
    "conductivity": {
        "warn": "30h",
        "reject": "60h",
    },
}

#################################################################
### NEW FUNCTIONS
#################################################################

#### QAQC Process Functions

def init_qc_columns(
    df: pd.DataFrame,
    value_col: str,
    default_status: str = "Accepted",
) -> pd.DataFrame:
    """Initialize raw backup and standardized QA/QC tracking columns for a variable.

    Creates ``{var_name}_raw`` (if not already present) as a float copy of
    ``value_col``, alongside ``{var_name}_result_status`` and
    ``{var_name}_result_comment``.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        default_status: Initial status for unflagged rows. Defaults to
            ``'Accepted'``.

    Returns:
        Sorted copy of ``df`` with initialized raw and QA/QC metadata columns.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"

    series = pd.to_numeric(data[value_col], errors="coerce").astype(float)
    data[value_col] = series

    if raw_col not in data.columns:
        data[raw_col] = series.copy()
    if status_col not in data.columns:
        data[status_col] = default_status
    if comment_col not in data.columns:
        data[comment_col] = pd.NA

    return data

def summarize_qc_flags(
    df: pd.DataFrame,
    value_col: str,
    max_gap: str = "1d",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Group all QA/QC flags and adjustments into numbered `segment_id` episodes for review.

    Includes both `'Rejected'` rows and non-rejecting adjustments/warnings (any row
    with a non-empty `{var_name}_result_status` or `{var_name}_result_comment`).
    When `{var_name}_raw` is present, `min_value` and `max_value` are computed
    from `{var_name}_raw` so episodes whose values were set to `NaN` on
    rejection still report their original measurement bounds.

    Args:
        df: DataFrame with a ``pd.DatetimeIndex`` and QA/QC flag columns.
        value_col: Sensor measurement column name.
        max_gap: Maximum time gap before splitting two adjacent flagged rows into
            separate ``segment_id`` episodes. Defaults to ``'1d'``.

    Returns:
        Tuple of ``(annotated_df, review_df)`` where ``annotated_df`` is a sorted
        copy of ``df`` with ``{var_name}_segment_id`` populated on all flagged/adjusted
        rows, and ``review_df`` summarizes each episode (``segment_id``, ``status``,
        ``start``, ``end``, ``duration``, ``point_count``, ``min_value``,
        ``max_value``, ``comments``).

    Raises:
        TypeError: If ``df.index`` is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is not in ``df``.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"
    segment_id_col = f"{var_name}_segment_id"

    review_cols = [
        "segment_id",
        "status",
        "start",
        "end",
        "duration",
        "point_count",
        "min_value",
        "max_value",
        "comments",
    ]

    data[segment_id_col] = pd.Series(pd.NA, index=data.index, dtype="Int64")

    has_status = (
        data[status_col].notna() & (data[status_col].astype(str).str.strip() != "")
        if status_col in data.columns
        else pd.Series(False, index=data.index)
    )
    has_comment = (
        data[comment_col].notna() & (data[comment_col].astype(str).str.strip() != "")
        if comment_col in data.columns
        else pd.Series(False, index=data.index)
    )

    is_flagged = has_status | has_comment
    if not is_flagged.any():
        return data, pd.DataFrame(columns=review_cols)

    max_gap_td = pd.to_timedelta(max_gap)
    prev_flagged = is_flagged.shift(1, fill_value=False)
    time_break = data.index.to_series().diff() > max_gap_td

    status_str = (
        data[status_col].fillna("")
        if status_col in data.columns
        else pd.Series("", index=data.index)
    )
    comment_str = (
        data[comment_col].fillna("")
        if comment_col in data.columns
        else pd.Series("", index=data.index)
    )

    status_break = status_str != status_str.shift(1, fill_value="")
    comment_break = comment_str != comment_str.shift(1, fill_value="")

    new_episode = is_flagged & (~prev_flagged | time_break | status_break | comment_break)
    episode_nums = new_episode.cumsum()
    data.loc[is_flagged, segment_id_col] = episode_nums[is_flagged].astype("Int64")

    bounds_col = raw_col if raw_col in data.columns else value_col

    flagged_subset = data.loc[is_flagged].copy()
    flagged_subset["_ts"] = flagged_subset.index
    flagged_subset["_status"] = status_str[is_flagged]
    flagged_subset["_comment"] = comment_str[is_flagged]

    review_df = (
        flagged_subset.groupby(segment_id_col)
        .agg(
            status=(
                "_status",
                lambda s: "; ".join(dict.fromkeys(x for x in s if x)) or "Accepted with Flags",
            ),
            start=("_ts", "min"),
            end=("_ts", "max"),
            point_count=("_ts", "count"),
            min_value=(bounds_col, "min"),
            max_value=(bounds_col, "max"),
            comments=("_comment", lambda s: "; ".join(dict.fromkeys(x for x in s if x))),
        )
        .reset_index()
        .rename(columns={segment_id_col: "segment_id"})
    )
    review_df["duration"] = review_df["end"] - review_df["start"]

    return data, review_df[review_cols]

def plot_qc_review(
    df: pd.DataFrame,
    value_col: str,
    manual_line_dates: Optional[
        Union[pd.DatetimeIndex, pd.Series, Iterable[Union[str, pd.Timestamp]]]
    ] = None,
    title: Optional[str] = None,
    label_segment_ids: bool = True,
    show: bool = True,
) -> go.Figure:
    """Plot raw vs. QA/QC-filtered transducer data with hoverable `segment_id` markers.

    Displays the full unedited series (from ``{var_name}_raw`` if present, else
    ``value_col``) in light gray, the accepted series
    (``{var_name}_result_status != 'Rejected'``) in blue, rejected points in red
    (plotted at their raw values so ``NaN``-nulled rejections remain visible),
    and ``'Accepted with Flags'`` points in orange—all with hover details
    (``segment_id`` and ``{var_name}_result_comment``) to guide interactive review.

    Args:
        df: Input time-series DataFrame with a ``pd.DatetimeIndex`` and QA/QC flag
            columns (``{var_name}_result_status``, ``{var_name}_result_comment``,
            optional ``{var_name}_raw``, and optional ``{var_name}_segment_id``
            from ``summarize_qc_flags``).
        value_col: Column name of the sensor measurement to plot.
        manual_line_dates: Optional list, Series, or DatetimeIndex of timestamps
            or date strings to draw as vertical dashed lines. Defaults to
            ``None``.
        title: Plot title. Defaults to a descriptive title using ``value_col``.
        label_segment_ids: If ``True`` and ``{var_name}_segment_id`` exists, places
            episode ID labels directly above each flagged/adjusted cluster on
            the plot. Defaults to ``True``.
        show: If ``True``, calls ``fig.show()`` before returning the figure.
            Defaults to ``True``.

    Returns:
        Interactive Plotly ``Figure`` for QA/QC review.

    Raises:
        TypeError: If ``df.index`` is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df``.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"
    segment_id_col = f"{var_name}_segment_id"

    has_raw = raw_col in data.columns
    raw_series = data[raw_col] if has_raw else data[value_col]

    is_rejected = (
        (data[status_col] == "Rejected").fillna(False).to_numpy()
        if status_col in data.columns
        else np.zeros(len(data), dtype=bool)
    )
    has_flag_status = (
        (data[status_col] == "Accepted with Flags").fillna(False).to_numpy()
        if status_col in data.columns
        else np.zeros(len(data), dtype=bool)
    )

    is_flagged_accepted = has_flag_status

    accepted_series = data[value_col].where(~is_rejected, np.nan)
    rejected_df = data.loc[is_rejected]
    flagged_df = data.loc[is_flagged_accepted]

    fig = go.Figure()

    # 1. Raw/unedited series (shows underlying trace across rejected and adjusted intervals)
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=raw_series,
            mode="lines",
            name="Raw (unedited)" if has_raw else "All readings (unmasked)",
            line=dict(color="rgba(150, 150, 150, 0.55)", width=1.2),
            hovertemplate="<b>Raw</b><br>Time: %{x}<br>Value: %{y:.4f}<extra></extra>",
        )
    )

    # 2. Accepted series (Rejected rows masked out)
    # Build segment_id labels aligned with the full sorted DataFrame
    all_segment_ids = (
        data[segment_id_col].astype("Int64").astype(str).replace("<NA>", "None")
        if segment_id_col in data.columns
        else pd.Series("N/A", index=data.index)
    )

    # 2. Accepted series (Rejected rows masked out)
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=accepted_series,
            mode="lines",
            name="Accepted",
            line=dict(color="#1f77b4", width=1.8),
            connectgaps=False,
            customdata=all_segment_ids.to_numpy(),
            hovertemplate=(
                "<b>Accepted</b><br>"
                "Time: %{x}<br>"
                "Value: %{y:.4f}<br>"
                "segment_id: %{customdata}<extra></extra>"
            ),
        )
    )

    # 3. Accepted with Flags (e.g., fixed offset, repaired plateau, uncorrected offset)
    if not flagged_df.empty:
        segment_ids = (
            flagged_df[segment_id_col].astype("Int64").astype(str).replace("<NA>", "None")
            if segment_id_col in flagged_df.columns
            else pd.Series("N/A", index=flagged_df.index)
        )
        flag_comments = (
            flagged_df[comment_col].fillna("Accepted with Flags").astype(str)
            if comment_col in flagged_df.columns
            else pd.Series("Accepted with Flags", index=flagged_df.index)
        )
        flag_custom = np.column_stack([segment_ids.to_numpy(), flag_comments.to_numpy()])

        fig.add_trace(
            go.Scatter(
                x=flagged_df.index,
                y=flagged_df[value_col],
                mode="markers",
                name="Accepted with Flags",
                marker=dict(color="#ff7f0e", size=6, symbol="diamond-open"),
                customdata=flag_custom,
                hovertemplate=(
                    "<b>Accepted with Flags (segment_id: %{customdata[0]})</b><br>"
                    "Time: %{x}<br>"
                    "Value: %{y:.4f}<br>"
                    "Note: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # 4. Rejected points (plotted at raw_series height so NaN-dropped points stay visible)
    if not rejected_df.empty:
        rej_y = raw_series.loc[is_rejected]
        rej_ids = (
            rejected_df[segment_id_col].astype("Int64").astype(str).replace("<NA>", "None")
            if segment_id_col in rejected_df.columns
            else pd.Series("N/A", index=rejected_df.index)
        )
        rej_comments = (
            rejected_df[comment_col].fillna("Rejected").astype(str)
            if comment_col in rejected_df.columns
            else pd.Series("Rejected", index=rejected_df.index)
        )

        customdata = np.column_stack([rej_ids.to_numpy(), rej_comments.to_numpy()])

        fig.add_trace(
            go.Scatter(
                x=rejected_df.index,
                y=rej_y,
                mode="markers",
                name="Rejected",
                marker=dict(color="#d62728", size=7, symbol="circle"),
                customdata=customdata,
                hovertemplate=(
                    "<b>Rejected (segment_id: %{customdata[0]})</b><br>"
                    "Time: %{x}<br>"
                    "Raw Value: %{y:.4f}<br>"
                    "Reason: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # 5. Optional direct text badges at each episode's peak point for fast scanning
    if label_segment_ids and segment_id_col in data.columns:
        plot_height = data[value_col].combine_first(raw_series)
        data["_plot_y"] = plot_height
        valid_episodes = data.dropna(subset=[segment_id_col, "_plot_y"])
        if not valid_episodes.empty:
            ep_peaks = []
            for fid, grp in valid_episodes.groupby(segment_id_col):
                peak_idx = grp["_plot_y"].idxmax()
                ep_peaks.append(
                    {
                        "x": peak_idx,
                        "y": grp.loc[peak_idx, "_plot_y"],
                        "label": f"ID {int(fid)}",
                    }
                )
            peaks_df = pd.DataFrame(ep_peaks)
            fig.add_trace(
                go.Scatter(
                    x=peaks_df["x"],
                    y=peaks_df["y"],
                    mode="text",
                    name="Episode IDs",
                    text=peaks_df["label"],
                    textposition="top center",
                    textfont=dict(color="#333333", size=11),
                    hoverinfo="skip",
                )
            )

    
   # 6. Optional dynamic vertical dashed lines for manual measurement dates
    if manual_line_dates is not None:
        line_idx = (
            pd.DatetimeIndex(pd.to_datetime(list(manual_line_dates), errors="coerce"))
            .dropna()
            .unique()
        )
        if len(line_idx) > 0:
            for i, ts in enumerate(line_idx):
                fig.add_shape(
                    type="line",
                    x0=ts,
                    x1=ts,
                    y0=0,
                    y1=1,
                    xref="x",
                    yref="paper",
                    line=dict(
                        color="rgba(44, 160, 44, 0.75)",
                        width=1.8,
                        dash="dash",
                    ),
                    legendgroup="manual_visit",
                    name="Manual visit",
                    showlegend=(i == 0),  # Show only one entry in the legend
                )

    fig.update_layout(
        title=title or f"QA/QC Review: {value_col}",
        xaxis_title="Timestamp",
        yaxis_title=value_col,
        hovermode="closest",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    if show:
        fig.show()

    return fig

def _apply_qc_flag(
    df: pd.DataFrame,
    mask: pd.Series,
    var_name: str,
    status: str,
    comment: str,
    value_col: Optional[str] = None,
    set_rejected_nan: bool = True,
    default_status: str = "Accepted",
) -> pd.DataFrame:
    """Apply QA/QC status and comment to masked rows and null out rejected values."""
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"

    if status_col not in df.columns:
        df[status_col] = default_status
    if comment_col not in df.columns:
        df[comment_col] = pd.NA

    if not mask.any():
        return df

    df.loc[mask, status_col] = status

    clean_comment = comment.strip()
    existing = df.loc[mask, comment_col]

    def _merge_comment(val: object) -> str:
        if pd.isna(val) or not str(val).strip():
            return clean_comment
        parts = [p.strip() for p in str(val).split(";") if p.strip()]
        if clean_comment not in parts:
            parts.append(clean_comment)
        return "; ".join(parts)

    df.loc[mask, comment_col] = existing.map(_merge_comment)

    if status == "Rejected" and set_rejected_nan:
        target = value_col if value_col and value_col in df.columns else None
        if target is None:
            matches = [c for c in df.columns if c.strip().lower() == var_name]
            target = matches[0] if matches else None
        if target is not None:
            df.loc[mask, target] = np.nan

    return df

def _match_summary_segments(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    segment_ids: Union[int, Iterable[int]],
    value_col: str,
) -> tuple[pd.Series, list[int]]:
    """Build a boolean mask in `df` matching `segment_ids` from `summary_df`."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")

    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"

    for col in (value_col, raw_col, status_col, comment_col):
        if col not in df.columns:
            raise KeyError(f"Required column '{col}' not found in `df`.")

    ids = (
        [int(segment_ids)]
        if isinstance(segment_ids, (int, np.integer))
        else [int(i) for i in segment_ids]
    )

    if summary_df is None or summary_df.empty:
        logger.warning("Empty `summary_df` provided; no rows matched.")
        return pd.Series(False, index=df.index), ids

    required_summary_cols = {"segment_id", "start", "end"}
    if not required_summary_cols.issubset(summary_df.columns):
        raise KeyError(
            f"`summary_df` must contain columns {sorted(required_summary_cols)}."
        )

    matched = summary_df[summary_df["segment_id"].isin(ids)]
    missing_ids = set(ids) - set(matched["segment_id"].dropna().astype(int))
    if missing_ids:
        logger.warning("segment_id(s) %s not found in `summary_df`.", sorted(missing_ids))

    mask = pd.Series(False, index=df.index)
    for _, row in matched.iterrows():
        ep_mask = (df.index >= row["start"]) & (df.index <= row["end"])
        if "status" in matched.columns and pd.notna(row["status"]):
            ep_mask &= df[status_col] == row["status"]
        if "comment" in matched.columns:
            if pd.isna(row["comment"]) or str(row["comment"]) == "":
                ep_mask &= df[comment_col].isna() | (df[comment_col].astype(str) == "")
            else:
                ep_mask &= df[comment_col].astype(str) == str(row["comment"])
        mask |= ep_mask

    return mask, ids

def _append_comment(series: pd.Series, note: str) -> pd.Series:
    """Append `note` to existing comments without overwriting them."""
    return pd.Series(
        np.where(
            series.isna() | (series.astype(str).str.strip() == ""),
            note,
            series.astype(str) + "; " + note,
        ),
        index=series.index,
    )

def revert_to_raw(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    segment_ids: Union[int, Iterable[int]],
    value_col: str = "Level",
    target_status: str = "Accepted",
    comment: Optional[str] = None,
) -> pd.DataFrame:
    """Restore `{var_name}_raw` into `value_col` for selected `segment_id`s.

    Always preserves existing comments and appends `"reverted"` (plus `comment`
    if provided). Use this to undo an automated repair or reinstate raw values.
    """
    allowed_targets = {"Accepted", "Accepted with Flags"}
    if target_status not in allowed_targets:
        raise ValueError(
            f"`target_status` must be one of {sorted(allowed_targets)}, got {target_status!r}."
        )

    mask, ids = _match_summary_segments(df, summary_df, segment_ids, value_col)
    data = df.copy()
    n_rows = int(mask.sum())
    if n_rows == 0:
        logger.warning("Matched 0 rows in `df` for segment_id(s) %s.", ids)
        return data

    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"

    data.loc[mask, value_col] = data.loc[mask, raw_col]
    data.loc[mask, status_col] = target_status

    note = f"reverted ({comment})" if comment else "reverted"
    data.loc[mask, comment_col] = _append_comment(data.loc[mask, comment_col], note)

    segment_id_col = f"{var_name}_segment_id"
    if segment_id_col in data.columns:
        data = data.drop(columns=[segment_id_col])

    logger.info(
        "Reverted %d '%s' row(s) across segment_id(s) %s to raw -> '%s'.",
        n_rows,
        value_col,
        ids,
        target_status,
    )
    return data

def update_qc_status(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    segment_ids: Union[int, Iterable[int]],
    target_status: str,
    value_col: str = "Level",
    comment: Optional[str] = None,
) -> pd.DataFrame:
    """Update `{var_name}_result_status` for selected `segment_id`s while preserving comments.

    - Keeps current `value_col` values (so automated repairs stay intact).
    - Moving out of `"Rejected"` restores `{var_name}_raw` so values are not left as `NaN`.
    - Moving into `"Rejected"` masks `value_col` to `np.nan`.
    """
    allowed_targets = {"Accepted", "Accepted with Flags", "Rejected"}
    if target_status not in allowed_targets:
        raise ValueError(
            f"`target_status` must be one of {sorted(allowed_targets)}, got {target_status!r}."
        )

    mask, ids = _match_summary_segments(df, summary_df, segment_ids, value_col)
    data = df.copy()
    n_rows = int(mask.sum())
    if n_rows == 0:
        logger.warning("Matched 0 rows in `df` for segment_id(s) %s.", ids)
        return data

    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"

    if target_status == "Rejected":
        data.loc[mask, value_col] = np.nan
    else:
        was_rejected = mask & (data[status_col] == "Rejected")
        if was_rejected.any():
            data.loc[was_rejected, value_col] = data.loc[was_rejected, raw_col]

    data.loc[mask, status_col] = target_status
    if comment is not None:
        data.loc[mask, comment_col] = _append_comment(data.loc[mask, comment_col], comment)

    segment_id_col = f"{var_name}_segment_id"
    if segment_id_col in data.columns:
        data = data.drop(columns=[segment_id_col])

    logger.info(
        "Updated %d '%s' row(s) across segment_id(s) %s -> '%s'.",
        n_rows,
        value_col,
        ids,
        target_status,
    )
    return data

#### QAQC Functions

def flag_missing_baro_dates(
    df: pd.DataFrame,
    baro_df: Optional[pd.DataFrame],
    level_col: str = "Level",
    baro_col: str = "measuredlevel",
    max_baro_gap: Optional[str] = "2h",
) -> pd.DataFrame:
    """Flag transducer rows that have no matching barometric reading within `max_baro_gap`.

    Uses standardized `loggerloader` QA/QC flagging (`_apply_qc_flag`): rows
    without barometric coverage are marked ``"Accepted with Flags"`` with comment
    ``"missing barometric data"``.

    Args:
        df: Transducer DataFrame with a ``pd.DatetimeIndex``.
        baro_df: Barometric DataFrame with a ``pd.DatetimeIndex``. If ``None``
            or empty, all valid rows in ``level_col`` are flagged.
        level_col: Water level column name in ``df``. Defaults to ``"Level"``.
        baro_col: Barometric pressure/level column name in ``baro_df``.
            Defaults to ``"measuredlevel"``.
        max_baro_gap: Maximum allowed time difference to count as a match
            (e.g., ``"30min"``, ``"1h"``, ``"2h"``), applied to both internal
            gaps and record edges. If ``None``, internal gaps are allowed but
            points outside the barometric record bounds are still flagged so
            edge points cannot match indefinitely. Defaults to ``"2h"``.

    Returns:
        Sorted copy of ``df`` with standardized QA/QC status and comment flags
        applied to rows lacking barometric coverage.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if level_col not in df.columns:
        raise KeyError(f"Column '{level_col}' not found in `df`.")

    data = df.copy().sort_index()
    var_name = level_col.strip().lower()
    valid_level_mask = data[level_col].notna()

    if baro_df is None or baro_df.empty:
        logger.warning(
            "No barometric DataFrame provided; flagging %d '%s' row(s).",
            int(valid_level_mask.sum()),
            level_col,
        )
        return _apply_qc_flag(
            data,
            mask=valid_level_mask,
            var_name=var_name,
            status="Accepted with Flags",
            comment="missing barometric data",
            value_col=level_col,
        )

    if not isinstance(baro_df.index, pd.DatetimeIndex):
        raise TypeError("Input `baro_df` must have a pd.DatetimeIndex.")
    if baro_col not in baro_df.columns:
        raise KeyError(f"Column '{baro_col}' not found in `baro_df`.")

    baro_series = pd.to_numeric(baro_df[baro_col], errors="coerce").sort_index().dropna()
    if baro_series.empty:
        logger.warning(
            "Barometric column '%s' contains only NaNs; flagging %d '%s' row(s).",
            baro_col,
            int(valid_level_mask.sum()),
            level_col,
        )
        return _apply_qc_flag(
            data,
            mask=valid_level_mask,
            var_name=var_name,
            status="Accepted with Flags",
            comment="missing barometric data",
            value_col=level_col,
        )

    tolerance = pd.to_timedelta(max_baro_gap) if max_baro_gap is not None else None
    nearest_idx = baro_series.index.get_indexer(
        data.index, method="nearest", tolerance=tolerance
    )

    if tolerance is not None:
        # `tolerance` already bounds both internal gaps and record edges.
        has_baro_mask = pd.Series(nearest_idx != -1, index=data.index)
    else:
        # Without a tolerance, enforce record bounds so edge points can't match indefinitely.
        in_bounds = (data.index >= baro_series.index.min()) & (
            data.index <= baro_series.index.max()
        )
        has_baro_mask = pd.Series(in_bounds & (nearest_idx != -1), index=data.index)

    missing_baro_mask = valid_level_mask & (~has_baro_mask)

    if missing_baro_mask.any():
        logger.warning(
            "Flagging %d '%s' row(s) with no barometric coverage.",
            int(missing_baro_mask.sum()),
            level_col,
        )
        return _apply_qc_flag(
            data,
            mask=missing_baro_mask,
            var_name=var_name,
            status="Accepted with Flags",
            comment="missing barometric data",
            value_col=level_col,
        )

    logger.info(
        "Barometric coverage check passed (all '%s' rows matched within %s).",
        level_col,
        max_baro_gap,
    )
    return data

def detect_transducer_spikes(
    df: pd.DataFrame,
    value_col: str,
    threshold: Optional[float] = None,
    window: Union[int, str] = 5,
    manual_measurements: Optional[
        Union[pd.Index, pd.Series, Iterable[Union[str, pd.Timestamp]]]
    ] = None,
    manual_window: str = "4h",
) -> pd.DataFrame:
    """Detect and flag anomalous spikes in continuous transducer data.

    Calculates local baseline variation using a centered rolling median.
    Points deviating from the median by more than ``threshold`` are flagged in
    ``{var_name}_result_status`` as ``'Rejected'`` and are dropped. Cross-references 
    spike timestamps against manual measurements to populate 
    ``{var_name}_result_comment``.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        threshold: Absolute deviation threshold. If ``None``, inferred from
            ``DEFAULT_SPIKE_THRESHOLDS`` using ``value_col.strip().lower()``.
            Defaults to ``None``.
        window: Centered rolling window size (integer observation count or
            time offset string such as ``'2h'``). Defaults to ``5``.
        manual_measurements: Optional manual site-visit timestamps (such as
            ``manual_df.index``) used to distinguish manual-visit disturbances
            from isolated sensor spikes. Defaults to ``None``.
        manual_window: Proximity window around manual measurements (e.g.,
            ``'2h'``, ``'4h'``, or ``'1D'``). Defaults to ``'2h'``.

    Returns:
        Sorted copy of ``df`` with original values intact and populated
        ``{var_name}_result_status`` and ``{var_name}_result_comment`` columns.

    Raises:
        TypeError: If ``df.index`` is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df``.
        ValueError: If ``threshold`` is ``None`` and no default threshold exists
            for ``value_col``.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()

    if threshold is None:
        threshold = DEFAULT_SPIKE_THRESHOLDS.get(var_name)
        if threshold is None:
            raise ValueError(
                f"No default spike threshold found for '{var_name}'. "
                f"Available defaults: {list(DEFAULT_SPIKE_THRESHOLDS.keys())}. "
                "Please provide an explicit numeric `threshold`."
            )
        logger.info(
            "Using default spike threshold of %s for parameter '%s'.",
            threshold,
            var_name,
        )
    else:
        logger.info("Using user-defined spike threshold of %s.", threshold)

    series = pd.to_numeric(data[value_col], errors="coerce")
    rolling_median = series.rolling(
        window=window, center=True, min_periods=1
    ).median()

    spike_mask = ((series - rolling_median).abs() > threshold).fillna(False)
    total_spikes = int(spike_mask.sum())

    if total_spikes == 0:
        logger.info(
            "No spikes detected in column '%s' using threshold %s.",
            value_col,
            threshold,
        )
        return _apply_qc_flag(
            data,
            mask=spike_mask,
            var_name=var_name,
            status="Rejected",
            comment="spike",
        )

    near_manual_mask = pd.Series(False, index=data.index)
    has_manual_data = False

    if manual_measurements is not None:
        if isinstance(manual_measurements, pd.DatetimeIndex):
            manual_idx = manual_measurements
        elif isinstance(manual_measurements, (pd.Series, pd.Index)):
            manual_idx = pd.DatetimeIndex(
                pd.to_datetime(manual_measurements, errors="coerce")
            )
        else:
            manual_idx = pd.DatetimeIndex(
                pd.to_datetime(list(manual_measurements), errors="coerce")
            )
        manual_idx = manual_idx.dropna()

        if not manual_idx.empty:
            if data.index.tz is not None and manual_idx.tz is None:
                manual_idx = manual_idx.tz_localize(data.index.tz)
            elif data.index.tz is None and manual_idx.tz is not None:
                manual_idx = manual_idx.tz_convert("UTC").tz_localize(None)
            elif data.index.tz is not None and manual_idx.tz is not None:
                manual_idx = manual_idx.tz_convert(data.index.tz)

            manual_idx = manual_idx.sort_values().unique()
            manual_delta_limit = pd.to_timedelta(manual_window)
            has_manual_data = True

            spike_pos = np.flatnonzero(spike_mask.to_numpy())
            spike_times = data.index[spike_pos]
            nearest_locs = manual_idx.get_indexer(spike_times, method="nearest")
            time_diffs = abs(spike_times - manual_idx[nearest_locs])
            near_manual_mask.iloc[spike_pos] = np.asarray(
                time_diffs <= manual_delta_limit, dtype=bool
            )

    if has_manual_data:
        manual_correlated_count = int((spike_mask & near_manual_mask).sum())
        logger.warning(
            "Detected %d spike(s) in '%s' exceeding threshold %s "
            "(%d/%d occurred within %s of manual site visits).",
            total_spikes,
            value_col,
            threshold,
            manual_correlated_count,
            total_spikes,
            manual_window,
        )
    else:
        logger.warning(
            "Detected %d spike(s) in '%s' exceeding threshold %s "
            "(not evaluated against manual data).",
            total_spikes,
            value_col,
            threshold,
        )

    data = _apply_qc_flag(
        data,
        mask=spike_mask & ~near_manual_mask,
        var_name=var_name,
        status="Rejected",
        comment="spike",
    )
    data = _apply_qc_flag(
        data,
        mask=spike_mask & near_manual_mask,
        var_name=var_name,
        status="Rejected",
        comment="spike adjacent to manual measurement",
    )

    return data

def detect_transducer_flatlines(
    df: pd.DataFrame,
    value_col: str,
    tolerance: float = 0.0,
    warn_min_duration: Optional[str] = None,
    reject_min_duration: Optional[str] = None,
    min_consecutive: Optional[int] = None,
    max_gap: str = "2h",
) -> pd.DataFrame:
    """Detect and flag suspect (Accepted with Flags) and gross (Rejected) flatlines.

    Identifies contiguous runs of non-null observations (broken across missing
    values or time gaps exceeding ``max_gap``) whose total value spread stays
    within ``tolerance``. Evaluates each run against two optional duration thresholds:
      1. ``reject_min_duration`` (Gross / Fail): Sets ``{var_name}_result_status = 'Rejected'``,
         masks ``value_col`` to ``np.nan`` (preserving ``{var_name}_raw``), and records
         a flatline comment in ``{var_name}_result_comment``.
      2. ``warn_min_duration`` (Suspect): Sets ``{var_name}_result_status = 'Accepted with Flags'``
         and leaves original values intact for runs not already rejected.

    If both ``warn_min_duration`` and ``reject_min_duration`` are ``None``,
    per-variable defaults are looked up from ``DEFAULT_FLATLINE_DURATIONS``.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        tolerance: Maximum allowed value range (``max - min``) within a flatline
            run. Use ``0.0`` for exact repeated readings or a small positive
            value (e.g., ``0.001``) to capture stuck sensors with bit-level noise.
            Defaults to ``0.0``.
        warn_min_duration: Minimum elapsed time to flag as ``'Accepted with Flags'``
            (e.g., ``'12h'``). Pass ``None`` to disable warning flags when
            ``reject_min_duration`` is provided. Defaults to ``None``.
        reject_min_duration: Minimum elapsed time to flag as ``'Rejected'``
            (e.g., ``'48h'``). Pass ``None`` to disable rejection when
            ``warn_min_duration`` is provided. Defaults to ``None``.
        min_consecutive: Optional minimum number of consecutive observations
            required in addition to the duration threshold. Defaults to ``None``.
        max_gap: Maximum time step allowed between consecutive points before
            splitting a run across a data gap. Defaults to ``'2h'``.

    Returns:
        Sorted copy of ``df`` with standardized QA/QC status and comment columns.

    Raises:
        TypeError: If ``df.index`` is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df``.
        ValueError: If ``tolerance`` is negative, no defaults exist when both
            thresholds are ``None``, or ``warn_min_duration > reject_min_duration``.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")
    if tolerance < 0:
        raise ValueError("`tolerance` must be non-negative.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"

    # Ensure raw backup and standardized tracking columns exist without overwriting existing _raw
    if raw_col not in data.columns:
        data = init_qc_columns(data, value_col)

    if warn_min_duration is None and reject_min_duration is None:
        defaults = DEFAULT_FLATLINE_DURATIONS.get(var_name)
        if defaults is None:
            raise ValueError(
                f"No default flatline durations found for '{var_name}'. "
                f"Available defaults: {list(DEFAULT_FLATLINE_DURATIONS.keys())}. "
                "Please provide explicit `warn_min_duration` and/or `reject_min_duration`."
            )
        warn_min_duration = defaults.get("warn")
        reject_min_duration = defaults.get("reject")
        logger.info(
            "Using default flatline durations for '%s' (warn=%s, reject=%s).",
            var_name,
            warn_min_duration,
            reject_min_duration,
        )

    if warn_min_duration is None and reject_min_duration is None:
        raise ValueError(
            f"Default flatline durations for '{var_name}' have both 'warn' and 'reject' set to None. "
            "Please provide at least one threshold."
        )

    warn_dur_td = (
        pd.to_timedelta(warn_min_duration) if warn_min_duration is not None else None
    )
    reject_dur_td = (
        pd.to_timedelta(reject_min_duration) if reject_min_duration is not None else None
    )

    if (
        warn_dur_td is not None
        and reject_dur_td is not None
        and warn_dur_td > reject_dur_td
    ):
        raise ValueError(
            f"`warn_min_duration` ({warn_min_duration}) > `reject_min_duration` ({reject_min_duration})."
        )

    series = pd.to_numeric(data[value_col], errors="coerce")
    reject_mask = pd.Series(False, index=data.index)
    warn_mask = pd.Series(False, index=data.index)

    valid_mask = series.notna()
    if not valid_mask.any():
        logger.info("No non-null values in '%s'; skipping flatline check.", value_col)
        return data

    max_gap_td = pd.to_timedelta(max_gap)
    min_check_td = min(d for d in (warn_dur_td, reject_dur_td) if d is not None)

    valid_series = series.loc[valid_mask]
    vals = valid_series.to_numpy(dtype=float)
    times = valid_series.index

    # Pre-split into gap-free blocks so runs never bridge NaNs or gaps > max_gap
    time_diffs = times.to_series().diff()
    gap_breaks = (time_diffs > max_gap_td).to_numpy()
    orig_positions = np.flatnonzero(valid_mask.to_numpy())
    index_jumps = np.diff(orig_positions, prepend=orig_positions[0]) > 1
    block_ids = np.cumsum(gap_breaks | index_jumps)

    reject_valid = np.zeros(len(vals), dtype=bool)
    warn_valid = np.zeros(len(vals), dtype=bool)
    reject_episodes = 0
    warn_episodes = 0

    block_starts = np.flatnonzero(np.r_[True, block_ids[1:] != block_ids[:-1]])
    block_ends = np.r_[block_starts[1:], len(vals)]

    for b_start, b_end in zip(block_starts, block_ends):
        i = b_start
        while i < b_end:
            run_min = vals[i]
            run_max = vals[i]
            j = i + 1
            while j < b_end:
                next_min = min(run_min, vals[j])
                next_max = max(run_max, vals[j])
                if (next_max - next_min) <= tolerance:
                    run_min = next_min
                    run_max = next_max
                    j += 1
                else:
                    break

            run_len = j - i
            run_dur = times[j - 1] - times[i]
            meets_count = (
                True if min_consecutive is None else (run_len >= min_consecutive)
            )

            if run_len >= 2 and meets_count and run_dur >= min_check_td:
                if reject_dur_td is not None and run_dur >= reject_dur_td:
                    reject_valid[i:j] = True
                    reject_episodes += 1
                elif warn_dur_td is not None and run_dur >= warn_dur_td:
                    warn_valid[i:j] = True
                    warn_episodes += 1
                i = j
            else:
                i += 1

    reject_mask.iloc[orig_positions] = reject_valid
    warn_mask.iloc[orig_positions] = warn_valid & ~reject_valid

    if reject_mask.any():
        data = _apply_qc_flag(
            data,
            mask=reject_mask,
            var_name=var_name,
            status="Rejected",
            comment=f"flatline (>= {reject_min_duration})",
            value_col=value_col,
        )

    if warn_mask.any():
        data = _apply_qc_flag(
            data,
            mask=warn_mask,
            var_name=var_name,
            status="Accepted with Flags",
            comment=f"suspect flatline (>= {warn_min_duration})",
            value_col=value_col,
        )

    if reject_mask.any() or warn_mask.any():
        logger.warning(
            "Flatline check on '%s': %d episode(s) (%d rows) flagged 'Rejected', "
            "%d episode(s) (%d rows) flagged 'Accepted with Flags'.",
            value_col,
            reject_episodes,
            int(reject_mask.sum()),
            warn_episodes,
            int(warn_mask.sum()),
        )
    else:
        logger.info(
            "No flatline episodes detected in '%s' "
            "(tolerance=%s, warn_min_duration=%s, reject_min_duration=%s).",
            value_col,
            tolerance,
            warn_min_duration,
            reject_min_duration,
        )

    return data

def detect_out_of_range(
    df: pd.DataFrame,
    value_col: str,
    reject_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    warn_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    inclusive: bool = True,
) -> pd.DataFrame:
    """Detect and flag gross (Rejected) and suspect (Accepted with Flags) range exceedances.

    Evaluates ``value_col`` against two optional threshold pairs:
      1. ``reject_bounds`` (Gross / Fail): Sets ``{var_name}_result_status = 'Rejected'``,
         masks ``value_col`` to ``np.nan`` (preserving ``{var_name}_raw``), and records
         the exceeded bound in ``{var_name}_result_comment``.
      2. ``warn_bounds`` (Suspect): Sets ``{var_name}_result_status = 'Accepted with Flags'``
         and appends a suspect-range comment to ``{var_name}_result_comment`` for rows
         not already rejected by ``reject_bounds``.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"

    # Ensure raw backup and standardized tracking columns exist without overwriting existing _raw
    if raw_col not in data.columns:
        data = init_qc_columns(data, value_col)

    if reject_bounds is None and warn_bounds is None:
        defaults = DEFAULT_RANGE_BOUNDS.get(var_name)
        if defaults is None:
            raise ValueError(
                f"No default range bounds found for '{var_name}'. "
                f"Available defaults: {list(DEFAULT_RANGE_BOUNDS.keys())}. "
                "Please provide explicit `reject_bounds` and/or `warn_bounds`."
            )
        reject_bounds = defaults.get("reject", (None, None))
        warn_bounds = defaults.get("warn", (None, None))
        logger.info(
            "Using default range bounds for '%s' (reject=%s, warn=%s).",
            var_name,
            reject_bounds,
            warn_bounds,
        )

    rej_min, rej_max = reject_bounds if reject_bounds is not None else (None, None)
    warn_min, warn_max = warn_bounds if warn_bounds is not None else (None, None)

    if rej_min is not None and rej_max is not None and rej_min > rej_max:
        raise ValueError(f"`reject_bounds` min ({rej_min}) > max ({rej_max}).")
    if warn_min is not None and warn_max is not None and warn_min > warn_max:
        raise ValueError(f"`warn_bounds` min ({warn_min}) > max ({warn_max}).")

    series = pd.to_numeric(data[value_col], errors="coerce")

    def _bound_masks(
        low: Optional[float], high: Optional[float]
    ) -> Tuple[pd.Series, pd.Series]:
        below = pd.Series(False, index=data.index)
        above = pd.Series(False, index=data.index)
        if low is not None:
            below = ((series < low) if inclusive else (series <= low)).fillna(False)
        if high is not None:
            above = ((series > high) if inclusive else (series >= high)).fillna(False)
        return below, above

    rej_below, rej_above = _bound_masks(rej_min, rej_max)
    rejected_mask = rej_below | rej_above

    warn_below_raw, warn_above_raw = _bound_masks(warn_min, warn_max)
    warn_below = warn_below_raw & ~rejected_mask
    warn_above = warn_above_raw & ~rejected_mask
    warned_mask = warn_below | warn_above

    if rej_below.any():
        offending_min = float(series.loc[rej_below].min())
        data = _apply_qc_flag(
            data,
            mask=rej_below,
            var_name=var_name,
            status="Rejected",
            comment=f"below gross range (< {rej_min}; min={offending_min:.4g})",
            value_col=value_col,
        )
    if rej_above.any():
        offending_max = float(series.loc[rej_above].max())
        data = _apply_qc_flag(
            data,
            mask=rej_above,
            var_name=var_name,
            status="Rejected",
            comment=f"above gross range (> {rej_max}; max={offending_max:.4g})",
            value_col=value_col,
        )

    if warn_below.any():
        data = _apply_qc_flag(
            data,
            mask=warn_below,
            var_name=var_name,
            status="Accepted with Flags",
            comment=f"below suspect range ({warn_min})",
            value_col=value_col,
        )
    if warn_above.any():
        data = _apply_qc_flag(
            data,
            mask=warn_above,
            var_name=var_name,
            status="Accepted with Flags",
            comment=f"above suspect range ({warn_max})",
            value_col=value_col,
        )

    if rejected_mask.any() or warned_mask.any():
        logger.warning(
            "Range check on '%s': %d row(s) flagged 'Rejected' (gross), "
            "%d row(s) flagged 'Accepted with Flags' (suspect).",
            value_col,
            int(rejected_mask.sum()),
            int(warned_mask.sum()),
        )
    else:
        logger.info("No gross or suspect range exceedances detected in '%s'.", value_col)

    return data

def detect_transducer_offsets(
    df: pd.DataFrame,
    value_col: str,
    manual_dates: Optional[Union[pd.DatetimeIndex, pd.Series, Iterable]] = None,
    jumptol: float = 0.5,
    window: int = 3,
    min_duration: str = "30D",
    manual_days_only: Optional[bool] = None,
    apply_after: bool = True,
    max_gap: str = "12h",
) -> pd.DataFrame:
    """Detect and remove long-term step/datum offsets in continuous transducer data.

    Identifies persistent step shifts exceeding ``jumptol`` where BOTH the
    pre-jump regime (``[ts - min_duration, ts)``) and post-jump regime
    (``[ts, ts + min_duration]``) remain separated by more than ``jumptol``.
    Delegates each verified shift to ``correct_step_offset`` and writes
    corrected values to ``value_col`` (preserving ``{var_name}_raw``).

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        manual_dates: Optional timestamps or dates of manual field measurements.
            Used to identify whether a detected offset occurred on a field-visit
            day. Defaults to ``None``.
        jumptol: Minimum persistent step change threshold (in ``value_col``
            units) required to flag/correct an offset. Defaults to ``0.5``.
        window: Number of non-null readings immediately before and after a step
            used to compute the exact step magnitude. Defaults to ``3``.
        min_duration: Minimum elapsed time that both the pre-jump baseline and
            post-jump datum must persist without returning to the prior level.
            Defaults to ``'30D'``.
        manual_days_only: If ``True``, only corrects offsets occurring on a
            calendar day in ``manual_dates`` (leaving non-visit offsets flagged
            across the full shifted range as ``'Accepted with Flags'`` /
            ``'uncorrected offset'``). Defaults to ``True`` when
            ``manual_dates`` is provided, and ``False`` when ``manual_dates``
            is ``None``.
        apply_after: If ``True``, shifts/flags readings at and after the offset
            timestamp (``>= offset_ts``). If ``False``, shifts/flags readings
            before the offset timestamp (``< offset_ts``). Defaults to ``True``.
        max_gap: Maximum elapsed time allowed between consecutive points when
            evaluating step jumps; jumps across larger gaps are always ignored
            (not flagged or corrected), regardless of manual visits. Defaults
            to ``'12h'``.

    Returns:
        Sorted copy of ``df`` with offset-corrected values in ``value_col`` and
        populated ``{var_name}_result_status`` and ``{var_name}_result_comment``
        columns.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")
    if jumptol < 0:
        raise ValueError("`jumptol` must be non-negative.")
    if window < 1:
        raise ValueError("`window` must be at least 1.")

    if manual_days_only is None:
        manual_days_only = manual_dates is not None
    if manual_days_only and manual_dates is None:
        raise ValueError("`manual_dates` must be provided when `manual_days_only=True`.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    series = pd.to_numeric(data[value_col], errors="coerce").astype(float)
    data[value_col] = series.copy()

    uncorrected_offset_mask = pd.Series(False, index=data.index)

    valid_mask = series.notna()
    if valid_mask.sum() < 2:
        return _apply_qc_flag(
            data,
            mask=uncorrected_offset_mask,
            var_name=var_name,
            status="Accepted with Flags",
            comment="uncorrected offset",
            value_col=value_col,
        )

    manual_day_set = set()
    if manual_dates is not None:
        parsed_manual = pd.to_datetime(pd.Index(manual_dates)).dropna()
        if parsed_manual.tz is not None:
            parsed_manual = parsed_manual.tz_localize(None)
        manual_day_set = set(parsed_manual.normalize())

    max_gap_td = pd.to_timedelta(max_gap)
    min_dur_td = pd.to_timedelta(min_duration)

    valid_series = series.loc[valid_mask]
    vals = valid_series.to_numpy(dtype=float)
    times = valid_series.index

    # 1. Identify candidate step jumps on the unmutated series
    diffs = np.abs(np.diff(vals))
    time_diffs = times[1:] - times[:-1]
    raw_jump_indices = np.flatnonzero(diffs > jumptol) + 1

    candidates = []
    for idx in raw_jump_indices:
        if not candidates or (idx - candidates[-1]) >= window:
            candidates.append(idx)

    # 2. Validate each candidate against symmetric pre/post min_duration windows
    verified_offsets = []  # list of (ts, step, is_manual_day)
    skipped_unexplained = 0

    for idx in candidates:
        ts = times[idx]

        if time_diffs[idx - 1] > max_gap_td:
            continue

        ts_day = pd.Timestamp(ts)
        if ts_day.tz is not None:
            ts_day = ts_day.tz_localize(None)
        is_manual_day = (
            (ts_day.normalize() in manual_day_set)
            if manual_dates is not None
            else False
        )

        pre_dur_start_ts = ts - min_dur_td
        post_dur_end_ts = ts + min_dur_td
        if times[0] > pre_dur_start_ts or times[-1] < post_dur_end_ts:
            logger.debug(
                "Insufficient pre/post record around %s for min_duration='%s'; skipped.",
                ts,
                min_duration,
            )
            continue

        pre_dur_start_idx = int(times.searchsorted(pre_dur_start_ts, side="left"))
        post_dur_end_idx = int(times.searchsorted(post_dur_end_ts, side="right"))

        # Guard against gaps inside the window reducing the actual elapsed span
        if pre_dur_start_idx >= idx or post_dur_end_idx <= idx:
            logger.debug(
                "Actual pre/post span around %s is shorter than min_duration='%s'; skipped.",
                ts,
                min_duration,
            )
            continue

        long_pre_vals = vals[pre_dur_start_idx:idx]
        long_post_vals = vals[idx:post_dur_end_idx]
        head_pre_vals = vals[pre_dur_start_idx : min(idx, pre_dur_start_idx + window)]
        local_pre_vals = vals[max(pre_dur_start_idx, idx - window) : idx]
        local_post_vals = vals[idx : min(post_dur_end_idx, idx + window)]
        tail_post_vals = vals[max(idx, post_dur_end_idx - window) : post_dur_end_idx]

        if (
            len(long_pre_vals) == 0
            or len(long_post_vals) == 0
            or len(head_pre_vals) == 0
            or len(local_pre_vals) == 0
            or len(local_post_vals) == 0
            or len(tail_post_vals) == 0
        ):
            continue

        head_pre_med = float(np.median(head_pre_vals))
        long_pre_med = float(np.median(long_pre_vals))
        long_post_med = float(np.median(long_post_vals))
        local_pre_med = float(np.median(local_pre_vals))
        local_post_med = float(np.median(local_post_vals))
        tail_post_med = float(np.median(tail_post_vals))

        local_step = local_post_med - local_pre_med
        long_step = long_post_med - long_pre_med
        tail_step = tail_post_med - long_pre_med
        full_span_step = tail_post_med - head_pre_med

        post_shifted = (long_post_vals - long_pre_med) * np.sign(local_step)
        if np.mean(post_shifted > jumptol) < 0.8:
            continue

        if (
            abs(local_step) <= jumptol
            or abs(long_step) <= jumptol
            or abs(tail_step) <= jumptol
            or abs(full_span_step) <= jumptol
            or np.sign(local_step) != np.sign(long_step)
            or np.sign(local_step) != np.sign(tail_step)
            or np.sign(local_step) != np.sign(full_span_step)
        ):
            logger.debug(
                "Rejected non-persistent shift at %s "
                "(local=%.4f, long=%.4f, tail=%.4f, full_span=%.4f).",
                ts,
                local_step,
                long_step,
                tail_step,
                full_span_step,
            )
            continue

        if manual_days_only and not is_manual_day:
            range_mask = (
                (data.index >= ts) if apply_after else (data.index < ts)
            ) & data[value_col].notna()
            uncorrected_offset_mask |= range_mask
            skipped_unexplained += 1
            logger.warning(
                "Detected persistent offset of %+.4f at %s in '%s' on non-manual day; "
                "flagged full shifted range and left uncorrected (manual_days_only=True).",
                local_step,
                ts,
                value_col,
            )
            continue

        verified_offsets.append((ts, local_step, is_manual_day))

    # 3. Delegate verified offsets (and their flagging) to `correct_step_offset`
    manual_episodes = 0
    for ts, step, is_manual_day in verified_offsets:
        ep_status = "Accepted with Flags"
        ep_comment = "offset (manual visit)" if is_manual_day else "offset"
        if is_manual_day:
            manual_episodes += 1

        data = correct_step_offset(
            data,
            value_col=value_col,
            offset_date=ts,
            offset=step,
            window=window,
            apply_after=apply_after,
            status=ep_status,
            comment=ep_comment,
        )

    corrected_episodes = len(verified_offsets)
    if corrected_episodes == 0 and skipped_unexplained == 0:
        logger.info(
            "No persistent offsets detected in '%s' (jumptol=%s, min_duration='%s').",
            value_col,
            jumptol,
            min_duration,
        )
    else:
        logger.warning(
            "Offset summary for '%s': %d corrected (%d manual-day, %d auto), "
            "%d left uncorrected.",
            value_col,
            corrected_episodes,
            manual_episodes,
            corrected_episodes - manual_episodes,
            skipped_unexplained,
        )

    return _apply_qc_flag(
        data,
        mask=uncorrected_offset_mask,
        var_name=var_name,
        status="Accepted with Flags",
        comment="uncorrected offset",
        value_col=value_col,
    )

def detect_transducer_plateaus(
    df: pd.DataFrame,
    value_col: str,
    jumptol: float = 0.5,
    min_duration: str = "6h",
    max_duration: str = "29d",
    window: int = 5,
    transition_samples: int = 1,
    method: str = "linear_drift",
    max_gap: str = "6h",
) -> pd.DataFrame:
    """Detect and repair bounded step-up / step-down plateau anomalies.

    Identifies bounded excursions where the signal jumps sharply away from the
    local baseline by more than ``jumptol`` and steps sharply back toward the
    surrounding baseline by more than ``jumptol`` in the opposite direction
    within ``max_duration``. Gradual recoveries that drift or decay back to
    baseline without a distinct return step are ignored.

    When ``method='linear_drift'``, delegates each detected plateau interval to
    ``correct_linear_drift`` with ``comment='plateau'``.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        jumptol: Minimum step magnitude (in ``value_col`` units) required at
            both the entry edge and exit edge of the plateau. Defaults to ``0.5``.
        min_duration: Minimum elapsed duration between the entry and exit edges
            (separates multi-point plateaus from single-point spikes).
            Defaults to ``'6h'``.
        max_duration: Maximum elapsed duration between the entry and exit edges
            to classify as a temporary plateau rather than a permanent offset.
            Defaults to ``'29d'``.
        window: Number of non-null readings immediately before and after the
            plateau used to compute local baseline medians. Defaults to ``5``.
        transition_samples: Maximum number of consecutive samples allowed for
            the entry or exit step to complete. Defaults to ``1``.
        method: How to repair detected plateau intervals:
            - ``'linear_drift'``: Call ``correct_linear_drift`` on each
              detected plateau interval (status set to ``'Accepted with Flags'``).
              Defaults to ``'linear_drift'``.
            - ``'nan'``: Replace plateau readings with ``NaN`` (status set to
              ``'Rejected'``).
        max_gap: Maximum elapsed time allowed between consecutive points across
            the entry or exit step transitions. Defaults to ``'6h'``.

    Returns:
        Sorted copy of ``df`` with repaired plateau values and populated
        ``{var_name}_result_status`` and ``{var_name}_result_comment`` columns.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")
    if jumptol < 0:
        raise ValueError("`jumptol` must be non-negative.")
    if window < 1:
        raise ValueError("`window` must be at least 1.")
    if transition_samples < 1:
        raise ValueError("`transition_samples` must be at least 1.")
    if method not in {"linear_drift", "nan"}:
        raise ValueError("`method` must be one of {'linear_drift', 'nan'}.")

    min_dur_td = pd.to_timedelta(min_duration)
    max_dur_td = pd.to_timedelta(max_duration)
    if min_dur_td > max_dur_td:
        raise ValueError("`min_duration` cannot exceed `max_duration`.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    series = pd.to_numeric(data[value_col], errors="coerce").astype(float)
    data[value_col] = series.copy()

    plateau_mask = pd.Series(False, index=data.index)

    valid_mask = series.notna()
    if valid_mask.sum() < 4:
        flag_status = "Accepted with Flags" if method == "linear_drift" else "Rejected"
        return _apply_qc_flag(
            data,
            mask=plateau_mask,
            var_name=var_name,
            status=flag_status,
            comment="plateau",
            value_col=value_col,
        )

    max_gap_td = pd.to_timedelta(max_gap)
    valid_series = series.loc[valid_mask]
    vals = valid_series.to_numpy(dtype=float)
    times = valid_series.index
    orig_positions = np.flatnonzero(valid_mask.to_numpy())
    n_vals = len(vals)

    time_diffs = times[1:] - times[:-1]

    entry_candidates = []
    for i in range(1, n_vals - 1):
        if time_diffs[i - 1] > max_gap_td:
            continue
        max_step = 0.0
        for span in range(1, min(transition_samples, n_vals - i) + 1):
            step = vals[i + span - 1] - vals[i - 1]
            if abs(step) > abs(max_step):
                max_step = step
        if abs(max_step) > jumptol:
            entry_candidates.append(i)

    detected_ranges = []
    last_after_end_idx = -1

    for start_idx in entry_candidates:
        if start_idx <= last_after_end_idx or start_idx < 1:
            continue

        pre_vals = vals[max(0, start_idx - window) : start_idx]
        if len(pre_vals) == 0:
            continue
        pre_med = float(np.median(pre_vals))

        plat_probe_start = min(n_vals - 1, start_idx + transition_samples - 1)
        plat_probe_vals = vals[
            plat_probe_start : min(n_vals, plat_probe_start + max(1, min(window, 3)))
        ]
        if len(plat_probe_vals) == 0:
            continue

        entry_shift = float(np.median(plat_probe_vals)) - pre_med
        if abs(entry_shift) <= jumptol:
            continue
        entry_sign = np.sign(entry_shift)

        start_ts = times[start_idx]
        search_limit_idx = int(times.searchsorted(start_ts + max_dur_td, side="right"))
        matched_end_idx = None
        matched_after_idx = None

        for end_idx in range(plat_probe_start + 1, min(n_vals - 1, search_limit_idx)):
            if time_diffs[end_idx] > max_gap_td:
                break

            plateau_dur = times[end_idx] - start_ts
            if plateau_dur < min_dur_td:
                continue

            best_return_step = 0.0
            best_after_idx = None
            for span in range(1, min(transition_samples, n_vals - 1 - end_idx) + 1):
                cand_after = end_idx + span
                ret_step = vals[cand_after] - vals[end_idx]
                if abs(ret_step) > abs(best_return_step):
                    best_return_step = ret_step
                    best_after_idx = cand_after

            if (
                best_after_idx is not None
                and abs(best_return_step) > jumptol
                and np.sign(best_return_step) == -entry_sign
            ):
                post_vals = vals[best_after_idx : min(n_vals, best_after_idx + window)]
                if len(post_vals) == 0:
                    continue
                post_med = float(np.median(post_vals))

                if abs(post_med - pre_med) <= max(jumptol, 0.5 * abs(entry_shift)):
                    interior_vals = vals[start_idx : end_idx + 1]
                    interior_med = float(np.median(interior_vals))
                    if (
                        abs(interior_med - pre_med) > jumptol
                        and np.sign(interior_med - pre_med) == entry_sign
                    ):
                        matched_end_idx = end_idx
                        matched_after_idx = best_after_idx
                        break

        if matched_end_idx is None:
            continue

        orig_slice = orig_positions[start_idx:matched_after_idx]
        plateau_mask.iloc[orig_slice] = True
        last_after_end_idx = matched_after_idx
        detected_ranges.append((times[start_idx], times[matched_after_idx - 1]))

    if not detected_ranges:
        logger.info(
            "No bounded step plateaus detected in '%s' (jumptol=%s, min_duration='%s', max_duration='%s').",
            value_col,
            jumptol,
            min_duration,
            max_duration,
        )
        flag_status = "Accepted with Flags" if method == "linear_drift" else "Rejected"
        return _apply_qc_flag(
            data,
            mask=plateau_mask,
            var_name=var_name,
            status=flag_status,
            comment="plateau",
            value_col=value_col,
        )

    if method == "linear_drift":
        for ep_start, ep_end in detected_ranges:
            data = correct_linear_drift(
                data,
                value_col=value_col,
                start_date=ep_start,
                end_date=ep_end,
                window=window,
                comment="plateau",
            )
        logger.warning(
            "Processed %d plateau episode(s) (%d rows) in '%s' using method='linear_drift'.",
            len(detected_ranges),
            int(plateau_mask.sum()),
            value_col,
        )
        return data

    logger.warning(
        "Processed %d plateau episode(s) (%d rows) in '%s' using method='%s'.",
        len(detected_ranges),
        int(plateau_mask.sum()),
        value_col,
        method,
    )
    return _apply_qc_flag(
        data,
        mask=plateau_mask,
        var_name=var_name,
        status="Rejected",
        comment="plateau",
        value_col=value_col,
    )

def correct_linear_drift(
    df: pd.DataFrame,
    value_col: str,
    start_date: Union[str, pd.Timestamp],
    end_date: Union[str, pd.Timestamp],
    window: int = 5,
    comment: str = "linear drift correction",
) -> pd.DataFrame:
    """Apply a linear ramp correction across a user-specified date range.

    Calculates the step offset between the start of ``[start_date, end_date]``
    and the immediately preceding baseline (median of up to ``window`` valid
    readings before ``start_date``), and between the end of the interval and the
    immediately following baseline (median of up to ``window`` valid readings
    after ``end_date``). Subtracts ``np.linspace(offset_start, offset_end, n)``
    across the inclusive interval so internal fluctuations are preserved, and
    flags the corrected rows as ``'Accepted with Flags'``.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        start_date: Start timestamp/date of the affected section (inclusive).
        end_date: End timestamp/date of the affected section (inclusive).
        window: Number of non-null readings immediately before ``start_date``
            and after ``end_date`` used to compute the surrounding baselines.
            Use ``window=1`` for exact single-neighbor comparison. Defaults to
            ``5``.
        comment: QA/QC comment recorded in ``{var_name}_result_comment``.
            Defaults to ``'linear drift correction'``.

    Returns:
        Sorted copy of ``df`` with the linear ramp correction applied and
        populated ``{var_name}_result_status`` and ``{var_name}_result_comment``
        columns.

    Raises:
        TypeError: If ``df.index`` is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df``.
        ValueError: If ``window < 1``, ``start_date > end_date``, the interval
            contains no valid readings, or there are no valid readings before
            ``start_date`` or after ``end_date`` to anchor the correction.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")
    if window < 1:
        raise ValueError("`window` must be at least 1.")

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    if start_ts > end_ts:
        raise ValueError("`start_date` cannot be after `end_date`.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    series = pd.to_numeric(data[value_col], errors="coerce").astype(float)
    data[value_col] = series.copy()

    affected_mask = (data.index >= start_ts) & (data.index <= end_ts)
    affected_valid = series.loc[affected_mask].dropna()
    if affected_valid.empty:
        raise ValueError(
            f"No valid numeric readings found in '{value_col}' between {start_ts} and {end_ts}."
        )

    pre_valid = series.loc[data.index < start_ts].dropna()
    post_valid = series.loc[data.index > end_ts].dropna()
    if pre_valid.empty or post_valid.empty:
        raise ValueError(
            "Cannot compute linear drift correction: valid readings are required "
            "both before `start_date` and after `end_date`."
        )

    pre_baseline = float(np.median(pre_valid.iloc[-window:]))
    post_baseline = float(np.median(post_valid.iloc[:window]))

    offset_start = float(affected_valid.iloc[0]) - pre_baseline
    offset_end = float(affected_valid.iloc[-1]) - post_baseline

    n_points = int(affected_mask.sum())
    correction = np.linspace(offset_start, offset_end, n_points)
    data.loc[affected_mask, value_col] -= correction

    logger.info(
        "Applied linear drift correction to '%s' from %s to %s "
        "(offset_start=%+.4f, offset_end=%+.4f, window=%d).",
        value_col,
        start_ts,
        end_ts,
        offset_start,
        offset_end,
        window,
    )

    return _apply_qc_flag(
        data,
        mask=affected_mask,
        var_name=var_name,
        status="Accepted with Flags",
        comment=comment,
        value_col=value_col,
    )

def flag_readings_around_manual(
    df: pd.DataFrame,
    manual_df: pd.DataFrame,
    value_col: str,
    before_window: str = "0h",
    after_window: str = "2h",
    phrases: Optional[Iterable[str]] = None,
    notes_col: str = "notes",
    include_visit_timestamp: bool = True,
    reject_after_last_manual: bool = False,
    comment: Optional[str] = None,
) -> pd.DataFrame:
    """Flag transducer readings around manual visits and/or after final deployment.

    Identifies transducer observations falling within ``before_window`` prior to
    or ``after_window`` following qualifying manual field visits in ``manual_df``
    and marks them as ``'Rejected'`` in ``{var_name}_result_status`` via
    ``_apply_qc_flag`` while leaving original measurements intact.

    When ``reject_after_last_manual=True``, also flags all transducer readings
    occurring after the final manual measurement timestamp in ``manual_df``
    (useful when a transducer is pulled or swapped out of the well and continues
    recording in air).

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        manual_df: Manual measurements DataFrame indexed by a
            ``pd.DatetimeIndex``.
        value_col: Column name in ``df`` containing the sensor measurement to
            flag.
        before_window: Elapsed time *before* each qualifying manual timestamp
            to flag as ``'Rejected'`` (e.g., ``'0h'``, ``'30min'``, ``'1h'``).
            Defaults to ``'0h'`` (no backward flagging).
        after_window: Elapsed time *after* each qualifying manual timestamp to
            flag as ``'Rejected'`` (e.g., ``'2h'``, ``'90min'``, ``'1D'``).
            Defaults to ``'2h'``.
        phrases: Optional iterable of case-insensitive substrings/patterns to
            match against ``manual_df[notes_col]`` (e.g., ``['pump', 'plung']``).
            If ``None``, all manual measurements in ``manual_df`` are used.
            Defaults to ``None``.
        notes_col: Column name in ``manual_df`` containing visit notes. Only
            required when ``phrases`` is provided. Defaults to ``'notes'``.
        include_visit_timestamp: If ``True``, also flags any reading falling
            exactly on ``visit_ts`` when at least one of ``before_window`` or
            ``after_window`` is positive. Defaults to ``True``.
        reject_after_last_manual: If ``True``, flags all transducer readings
            after the latest timestamp in ``manual_df`` as ``'Rejected'`` with
            comment ``'after last manual visit'`` (evaluated against the full
            ``manual_df`` index, independent of ``phrases``). Defaults to
            ``False``.
        comment: Optional custom value for ``{var_name}_result_comment`` on
            visit-window flags. Defaults to
            ``'manual visit disturbance (notes match)'`` when ``phrases`` is
            provided, or ``'manual visit disturbance'`` when ``phrases`` is
            ``None``.

    Returns:
        Sorted copy of ``df`` with original values intact and populated
        ``{var_name}_result_status`` and ``{var_name}_result_comment`` columns.

    Raises:
        TypeError: If ``df.index`` or ``manual_df.index`` is not a
            ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df``, or ``notes_col`` is
            missing from ``manual_df`` when ``phrases`` is provided.
        ValueError: If ``before_window`` or ``after_window`` is negative, or
            ``phrases`` is empty.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if not isinstance(manual_df.index, pd.DatetimeIndex):
        raise TypeError("Input `manual_df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    before_td = pd.to_timedelta(before_window)
    after_td = pd.to_timedelta(after_window)
    if before_td < pd.Timedelta(0) or after_td < pd.Timedelta(0):
        raise ValueError("`before_window` and `after_window` must be non-negative.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    flag_comment = comment or (
        "near manual visit (notes match)"
        if phrases is not None
        else "near manual visit"
    )
    visit_mask = pd.Series(False, index=data.index)
    post_deploy_mask = pd.Series(False, index=data.index)

    man = manual_df[manual_df.index.notna()].sort_index()

    if man.empty or data.empty:
        logger.info(
            "Empty input or manual record for '%s'; no manual flags applied.",
            value_col,
        )
        data = _apply_qc_flag(
            data,
            mask=visit_mask,
            var_name=var_name,
            status="Rejected",
            comment=flag_comment,
        )
        return _apply_qc_flag(
            data,
            mask=post_deploy_mask,
            var_name=var_name,
            status="Rejected",
            comment="after last manual visit",
        )

    if phrases is not None:
        phrase_list = [p for p in phrases if p]
        if not phrase_list:
            raise ValueError("`phrases` must contain at least one non-empty string.")
        if notes_col not in man.columns:
            raise KeyError(f"Column '{notes_col}' not found in `manual_df`.")

        pattern = "|".join(re.escape(p) for p in phrase_list)
        matches = man[notes_col].astype(str).str.contains(
            pattern, case=False, na=False
        ) & man[notes_col].notna()
        qualifying_times = man.index[matches]
    else:
        qualifying_times = man.index

    if len(qualifying_times) > 0 and (
        before_td > pd.Timedelta(0) or after_td > pd.Timedelta(0)
    ):
        for ts in qualifying_times:
            in_window = pd.Series(False, index=data.index)
            if before_td > pd.Timedelta(0):
                in_window |= (data.index >= ts - before_td) & (data.index < ts)
            if after_td > pd.Timedelta(0):
                in_window |= (data.index > ts) & (data.index <= ts + after_td)
            if include_visit_timestamp:
                in_window |= data.index == ts
            visit_mask |= in_window

    if reject_after_last_manual:
        last_manual_ts = man.index.max()
        cutoff_ts = last_manual_ts - before_td if before_td > pd.Timedelta(0) else last_manual_ts
        post_deploy_mask = data.index > cutoff_ts
        # Avoid overlapping comments on rows already flagged by the visit window
        post_deploy_mask &= ~visit_mask

    total_visit_flagged = int(visit_mask.sum())
    total_post_flagged = int(post_deploy_mask.sum())

    if total_visit_flagged > 0:
        logger.warning(
            "Flagged %d row(s) as 'Rejected' (%s) within [-%s, +%s] around %d manual event(s) in '%s'.",
            total_visit_flagged,
            flag_comment,
            before_window,
            after_window,
            len(qualifying_times),
            value_col,
        )
    else:
        logger.info(
            "No transducer rows fell within [-%s, +%s] around %d manual event(s) in '%s'.",
            before_window,
            after_window,
            len(qualifying_times),
            value_col,
        )

    if reject_after_last_manual:
        if total_post_flagged > 0:
            logger.warning(
                "Flagged %d trailing row(s) after last manual measurement (%s) as 'Rejected' in '%s'.",
                total_post_flagged,
                man.index.max(),
                value_col,
            )
        else:
            logger.info(
                "No trailing transducer rows found after last manual measurement (%s) in '%s'.",
                man.index.max(),
                value_col,
            )

    data = _apply_qc_flag(
        data,
        mask=visit_mask,
        var_name=var_name,
        status="Rejected",
        comment=flag_comment,
    )
    return _apply_qc_flag(
        data,
        mask=post_deploy_mask,
        var_name=var_name,
        status="Rejected",
        comment="after last manual visit",
    )

def correct_step_offset(
    df: pd.DataFrame,
    value_col: str,
    offset_date: Union[str, pd.Timestamp],
    offset: Optional[float] = None,
    window: int = 3,
    apply_after: bool = True,
    status: str = "Accepted with Flags",
    comment: str = "manual offset correction",
) -> pd.DataFrame:
    """Apply a permanent datum/step offset correction at a specified timestamp.

    Snaps ``offset_date`` to the first valid observation at or after
    ``offset_date``. If ``offset`` is ``None``, computes the step magnitude as
    the difference between the post-step median (up to ``window`` valid readings
    starting at the snapped timestamp) and the pre-step median (up to ``window``
    valid readings immediately before it). Shifts readings at/after the step
    (``apply_after=True``) or before the step (``apply_after=False``), writes
    corrected values directly to ``value_col`` (preserving ``{var_name}_raw``),
    and flags all non-null shifted readings via ``_apply_qc_flag``.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        offset_date: Timestamp or date string where the step shift occurs.
        offset: Optional explicit step magnitude (``post_value - pre_value``)
            to remove. When ``apply_after=True``, subtracts ``offset`` from
            readings at and after the step; when ``apply_after=False``, adds
            ``offset`` to readings before the step. If ``None``, auto-calculates
            from ``window`` readings before and after ``offset_date``. Defaults
            to ``None``.
        window: Number of non-null readings immediately before and after the
            step used to compute ``offset`` when ``offset=None``. Defaults to
            ``5``.
        apply_after: If ``True``, shifts readings at and after the step
            (``>= snapped_ts``) to match the earlier datum. If ``False``, shifts
            readings before the step (``< snapped_ts``) to match the newer
            datum. Defaults to ``True``.
        status: QA/QC status recorded on the shifted readings. Defaults to
            ``'Accepted with Flags'``.
        comment: QA/QC comment recorded on the shifted readings. Defaults to
            ``'manual offset correction'``.

    Returns:
        Sorted copy of ``df`` with the step offset removed in ``value_col`` and
        populated ``{var_name}_result_status`` and ``{var_name}_result_comment``
        columns.

    Raises:
        TypeError: If ``df.index`` is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df``.
        ValueError: If ``window < 1``, no valid readings exist at/after
            ``offset_date``, or ``offset=None`` with no valid readings before
            ``offset_date``.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")
    if window < 1:
        raise ValueError("`window` must be at least 1.")

    target_ts = pd.Timestamp(offset_date)
    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    series = pd.to_numeric(data[value_col], errors="coerce").astype(float)
    data[value_col] = series.copy()

    post_valid = series.loc[data.index >= target_ts].dropna()
    if post_valid.empty:
        raise ValueError(
            f"No valid numeric readings found in '{value_col}' at or after {target_ts}."
        )

    snapped_ts = post_valid.index[0]

    if offset is None:
        pre_valid = series.loc[data.index < snapped_ts].dropna()
        if pre_valid.empty:
            raise ValueError(
                f"Cannot auto-calculate offset at {snapped_ts}: no valid readings exist before it."
            )
        pre_med = float(np.median(pre_valid.iloc[-window:]))
        post_med = float(np.median(post_valid.iloc[:window]))
        step = post_med - pre_med
    else:
        step = float(offset)

    if apply_after:
        affected_mask = data.index >= snapped_ts
        data.loc[affected_mask, value_col] -= step
    else:
        affected_mask = data.index < snapped_ts
        data.loc[affected_mask, value_col] += step

    flag_mask = affected_mask & data[value_col].notna()

    logger.info(
        "Applied step offset correction of %+.4f at %s in '%s' (applied %+.4f %s, %d rows flagged).",
        step,
        snapped_ts,
        value_col,
        -step if apply_after else step,
        "after" if apply_after else "before",
        int(flag_mask.sum()),
    )

    return _apply_qc_flag(
        data,
        mask=flag_mask,
        var_name=var_name,
        status=status,
        comment=comment,
        value_col=value_col,
    )

def reject_selected_dates(
    df: pd.DataFrame,
    dates: DateSelection,
    value_col: str = "Level",
    comment: str = "manual removal",
    status: str = "Rejected",
    nearest_tolerance: Optional[Union[str, pd.Timedelta]] = None,
) -> pd.DataFrame:
    """
    Flag specific timestamps and/or inclusive `(start, end)` date ranges as
    `"Rejected"` (default) with an audit comment of `"reject selected dates"`.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in `df`.")

    data = df.copy()
    var_name = value_col.strip().lower()

    if isinstance(dates, (str, pd.Timestamp)) or (
        isinstance(dates, tuple) and len(dates) == 2
    ):
        items = [dates]
    else:
        items = list(dates)

    mask = pd.Series(False, index=data.index)
    tol = pd.to_timedelta(nearest_tolerance) if nearest_tolerance is not None else None

    for item in items:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(
                    f"Date range tuple must have length 2 `(start, end)`, got {item!r}."
                )
            start_raw, end_raw = item
            start_ts = pd.Timestamp(start_raw) if start_raw is not None else data.index.min()
            end_ts = pd.Timestamp(end_raw) if end_raw is not None else data.index.max()
            if start_ts > end_ts:
                raise ValueError(f"Range start ({start_ts}) cannot be after end ({end_ts}).")
            mask |= (data.index >= start_ts) & (data.index <= end_ts)
        else:
            pt = pd.Timestamp(item)
            if tol is None:
                mask |= data.index == pt
            else:
                diffs = abs(data.index - pt)
                min_diff = diffs.min()
                if pd.notna(min_diff) and min_diff <= tol:
                    mask |= diffs == min_diff

    n_flagged = int(mask.sum())
    if n_flagged == 0:
        logger.warning(
            "flag_manual_removal matched 0 rows in '%s' for selection %r.",
            value_col,
            dates,
        )
        return data

    logger.info(
        "Manually flagging %d '%s' row(s) as '%s' (%s).",
        n_flagged,
        value_col,
        status,
        comment,
    )
    return _apply_qc_flag(
        data,
        mask=mask,
        var_name=var_name,
        status=status,
        comment=comment,
        value_col=value_col,
    )

def flag_recovery_tails(
    df: pd.DataFrame,
    visit_times: Union[pd.DatetimeIndex, pd.Series, Iterable[Union[str, pd.Timestamp]]],
    value_col: str = "Cond",
    pre_visit_window: str = "1h",
    post_visit_rejected_window: str = "2h",
    max_recovery_hours: float = 24.0,
    rate_threshold: float = 2.0,
    stable_window: str = "2h",
    baseline_window: str = "6h",
    max_baseline_dev_pct: Optional[float] = 5.0,
) -> pd.DataFrame:
    """
    Flag post-visit stabilization tails as 'Accepted with Flags' after spike rejection.

    Assumes `init_qc_columns(df, value_col)` has already been run upfront so
    `{var_name}_raw`, `{var_name}_result_status`, and `{var_name}_result_comment`
    exist on `df`.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"

    if status_col not in data.columns:
        raise KeyError(
            f"Column '{status_col}' not found. Run `init_qc_columns(df, '{value_col}')` first."
        )

    # Read from {var_name}_raw if initialized upfront, otherwise fall back to value_col
    # without creating/overwriting {var_name}_raw
    source_series = (
        pd.to_numeric(data[raw_col], errors="coerce")
        if raw_col in data.columns
        else pd.to_numeric(data[value_col], errors="coerce")
    )

    dt_hours = data.index.to_series().diff().dt.total_seconds() / 3600.0
    rate_per_hr = source_series.diff().abs() / dt_hours.replace(0, np.nan)

    pre_td = pd.to_timedelta(pre_visit_window)
    post_rej_td = pd.to_timedelta(post_visit_rejected_window)
    stable_td = pd.to_timedelta(stable_window)
    baseline_td = pd.to_timedelta(baseline_window)
    max_rec_td = pd.Timedelta(hours=max_recovery_hours)

    visits = pd.DatetimeIndex(pd.to_datetime(list(visit_times))).dropna().sort_values()
    if data.index.tz is not None:
        visits = (
            visits.tz_localize(data.index.tz)
            if visits.tz is None
            else visits.tz_convert(data.index.tz)
        )

    recovery_mask = pd.Series(False, index=data.index)
    summary_lines: list[str] = []

    for visit_ts in visits:
        visit_rej_slice = data.loc[visit_ts - pre_td : visit_ts + post_rej_td]
        rejected_in_visit = visit_rej_slice.index[
            visit_rej_slice[status_col] == "Rejected"
        ]

        if len(rejected_in_visit) > 0:
            after_rej = data.index[data.index > rejected_in_visit.max()]
            if len(after_rej) == 0:
                continue
            rec_start = after_rej[0]
        else:
            rec_start = visit_ts

        rec_end_limit = rec_start + max_rec_td
        rec_slice = rate_per_hr.loc[rec_start:rec_end_limit].dropna()
        if rec_slice.empty:
            continue

        rolling_max_rate = rec_slice.rolling(stable_td, min_periods=1).max()
        settled_candidates = rolling_max_rate[rolling_max_rate <= rate_threshold]

        if settled_candidates.empty:
            settled_ts = rec_end_limit
            reason = f"did not flatten within {max_recovery_hours:.1f}h"
        else:
            first_flat_end = settled_candidates.index[0]
            settled_ts = max(rec_start, first_flat_end - stable_td)
            reason = "settled"

            if max_baseline_dev_pct is not None:
                base_vals = source_series.loc[settled_ts : settled_ts + baseline_td].dropna()
                if not base_vals.empty:
                    baseline_med = float(base_vals.median())
                    if baseline_med > 0:
                        tail_vals = source_series.loc[rec_start:rec_end_limit]
                        pct_dev = ((tail_vals - baseline_med).abs() / baseline_med) * 100.0
                        out_of_band = pct_dev[pct_dev > max_baseline_dev_pct]
                        if not out_of_band.empty and out_of_band.index.max() > settled_ts:
                            settled_ts = out_of_band.index.max()
                            reason = f"extended (>{max_baseline_dev_pct:.1f}% baseline dev)"

        tail_idx = data.loc[rec_start:settled_ts].index
        valid_tail_idx = tail_idx[data.loc[tail_idx, status_col] != "Rejected"]
        if len(valid_tail_idx) == 0:
            continue

        recovery_mask.loc[valid_tail_idx] = True
        duration_hr = (settled_ts - rec_start).total_seconds() / 3600.0
        summary_lines.append(
            f"  - visit {visit_ts:%Y-%m-%d %H:%M}: "
            f"{rec_start:%Y-%m-%d %H:%M} to {settled_ts:%Y-%m-%d %H:%M} "
            f"({duration_hr:.1f}h, {len(valid_tail_idx)} rows; {reason})"
        )

    if summary_lines:
        logger.warning(
            "Flagged %d post-visit recovery tail(s) (%d rows) in '%s'.",
            len(summary_lines),
            int(recovery_mask.sum()),
            value_col
        )
    else:
        logger.info("No post-visit recovery tails flagged in '%s'.", value_col)

    return _apply_qc_flag(
        data,
        mask=recovery_mask,
        var_name=var_name,
        status="Accepted with Flags",
        comment="post-visit conductivity stabilization tail",
        value_col=value_col,
    )

#### SUPPLEMENTARY QAQC FUNCTIONS
# these functions don't use the typical process
def drop_duplicates_with_index(
    df: pd.DataFrame,
    subset: Optional[Iterable[str]] = None,
    keep: Literal["first", "last", False] = "first",
    include_index: bool = True,
) -> pd.DataFrame:
    """Drops duplicate rows evaluated across specified columns and the index.

    Standard pandas `drop_duplicates` ignores the DataFrame index. This function
    binds the index (e.g., DatetimeIndex) into the duplicate check so that
    records are only considered duplicates if both their timestamp and measurement
    values are identical.

    Args:
        df (pd.DataFrame): Input DataFrame (typically with a DatetimeIndex).
        subset (iterable of str, optional): Column names to evaluate. If None,
            all numeric columns in the DataFrame are evaluated alongside the
            index (falling back to all columns if no numeric columns exist).
            If some requested columns are missing, logs a warning and evaluates
            only the columns found in `df`. Defaults to None.
        keep (str or False, optional): Which duplicate record to retain:
            * 'first': Keeps the first occurrence.
            * 'last': Keeps the last occurrence.
            * False: Drops all occurrences of repeating records.
            Defaults to 'first'.
        include_index (bool, optional): Whether to include the index in the
            duplicate evaluation. Defaults to True.

    Returns:
        pd.DataFrame: Sorted copy of the DataFrame with repeating records removed.

    Raises:
        KeyError: If `subset` is provided and none of the requested columns are
            present in `df`.
    """
    if df.empty:
        return df.copy()

    initial_count = len(df)
    temp_df = df.copy()
    temp_idx_cols = []

    # 1. Bind the index into columns for evaluation
    if include_index:
        if (
            isinstance(temp_df.index, pd.RangeIndex)
            and temp_df.index.step == 1
            and temp_df.index.start == 0
        ):
            logger.warning(
                "DataFrame has a default sequential RangeIndex (0, 1, 2, ...). "
                "Evaluating this index will prevent rows from matching as duplicates. "
                "Ensure your datetime column is set as the index first."
            )

        if isinstance(temp_df.index, pd.MultiIndex):
            for i, name in enumerate(temp_df.index.names):
                col_name = f"__idx_lvl_{i}_{name or 'temp'}__"
                temp_df[col_name] = temp_df.index.get_level_values(i)
                temp_idx_cols.append(col_name)
        else:
            col_name = f"__idx_{temp_df.index.name or 'temp'}__"
            temp_df[col_name] = temp_df.index
            temp_idx_cols.append(col_name)

    # 2. Determine evaluation columns
    if subset is not None:
        requested_cols = list(subset)
        subset_cols = [col for col in requested_cols if col in df.columns]
        missing = [col for col in requested_cols if col not in df.columns]

        if missing:
            if not subset_cols:
                raise KeyError(
                    f"None of the requested subset columns were found in DataFrame: {missing}"
                )
            logger.warning(
                "Subset columns not found in DataFrame and will be ignored: %s. "
                "Evaluating across: %s.",
                missing,
                subset_cols,
            )
    else:
        subset_cols = df.select_dtypes(include="number").columns.tolist()
        if not subset_cols:
            logger.warning(
                "No numeric columns found for duplicate evaluation; falling back to all columns."
            )
            subset_cols = df.columns.tolist()

    eval_cols = subset_cols + temp_idx_cols
    eval_label = subset_cols

    # 3. Drop exact duplicates
    clean_df = temp_df.drop_duplicates(subset=eval_cols, keep=keep)

    if temp_idx_cols:
        clean_df = clean_df.drop(columns=temp_idx_cols)

    dropped_count = initial_count - len(clean_df)
    scope_label = "index and columns" if include_index else "columns only"

    if dropped_count > 0:
        logger.info(
            "Dropped %d identical repeating rows evaluated across %s: %s.",
            dropped_count,
            scope_label,
            eval_label,
        )
    else:
        logger.info("No identical repeating records found.")

    return clean_df.sort_index()

def detect_transducer_overlaps(
    df: pd.DataFrame,
    source_col: str = "filename",
    manual_dates: Optional[
        Union[pd.DatetimeIndex, pd.Series, Iterable[Union[str, pd.Timestamp]]]
    ] = None,
    manual_window: str = "2h",
    round_freq: Optional[str] = "min",
) -> pd.DataFrame:
    """Detect overlapping transducer files and classify likely swap vs. wrong-file scenarios.

    Evaluates pairwise timestamp overlaps between distinct ``source_col`` values
    (ordered by each file's earliest timestamp). A pair is classified as
    ``'transducer_swap'`` when ``older_start < newer_start`` and ``newer_start``
    falls within ``manual_window`` of a timestamp in ``manual_dates``—even if
    the outgoing logger continued recording past the end of the replacement
    logger. All other overlaps are classified as ``'ambiguous_or_wrong_file'``.

    Args:
        df: Input transducer DataFrame indexed by a ``pd.DatetimeIndex``.
        source_col: Column identifying the source logger/file. Defaults to
            ``'filename'``.
        manual_dates: Optional manual field-visit timestamps (e.g.,
            ``manual_df.index``) used to confirm transducer swaps. Defaults to
            ``None``.
        manual_window: Maximum absolute time difference allowed between
            ``newer_start`` and the nearest manual measurement to confirm a
            swap. Defaults to ``'2h'``.
        round_freq: Optional pandas offset alias used to snap timestamps when
            checking for overlaps (e.g., ``'min'``, ``'15min'``). Defaults to
            ``'min'``.

    Returns:
        Summary DataFrame with one row per overlapping file pair.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if source_col not in df.columns:
        raise KeyError(f"Column '{source_col}' not found in DataFrame.")

    summary_cols = [
        "older_file",
        "older_start",
        "older_end",
        "newer_file",
        "newer_start",
        "newer_end",
        "overlap_start",
        "overlap_end",
        "overlap_timestamps",
        "near_manual_visit",
        "nearest_manual_delta",
        "is_nested",
        "likely_scenario",
    ]

    if df.empty or df[source_col].nunique(dropna=True) < 2:
        logger.info("Fewer than 2 source files present; no file overlaps detected.")
        return pd.DataFrame(columns=summary_cols)

    data = df[[source_col]].copy().sort_index()
    ts_series = data.index.to_series()
    if round_freq:
        ts_series = ts_series.dt.round(round_freq)
    data["_ts_round"] = ts_series.to_numpy()

    # Timezone-safe manual visit index for proximity matching
    manual_idx = pd.DatetimeIndex([])
    manual_tol = pd.to_timedelta(manual_window)
    if manual_dates is not None:
        if isinstance(manual_dates, pd.DatetimeIndex):
            manual_idx = manual_dates
        else:
            manual_idx = pd.DatetimeIndex(
                pd.to_datetime(list(manual_dates), errors="coerce")
            )
        manual_idx = manual_idx.dropna()
        if not manual_idx.empty:
            if data.index.tz is not None and manual_idx.tz is None:
                manual_idx = manual_idx.tz_localize(data.index.tz)
            elif data.index.tz is None and manual_idx.tz is not None:
                manual_idx = manual_idx.tz_localize(None)
            elif data.index.tz is not None and manual_idx.tz is not None:
                manual_idx = manual_idx.tz_convert(data.index.tz)
            manual_idx = manual_idx.sort_values().unique()

    # Per-file bounds sorted chronologically by start timestamp
    file_stats = (
        data.dropna(subset=[source_col])
        .groupby(source_col)
        .agg(
            file_start=("_ts_round", "min"),
            file_end=("_ts_round", "max"),
        )
        .sort_values(["file_start", "file_end"])
    )
    files_ordered = list(file_stats.index)

    # Precompute unique rounded timestamp sets per file for fast overlap checks
    ts_sets = {
        fname: set(grp["_ts_round"].dropna())
        for fname, grp in data.groupby(source_col)
    }

    records = []
    for i in range(len(files_ordered)):
        older_file = files_ordered[i]
        older_start = file_stats.loc[older_file, "file_start"]
        older_end = file_stats.loc[older_file, "file_end"]
        older_ts = ts_sets[older_file]

        for j in range(i + 1, len(files_ordered)):
            newer_file = files_ordered[j]
            newer_start = file_stats.loc[newer_file, "file_start"]
            newer_end = file_stats.loc[newer_file, "file_end"]

            # Skip pairs whose date ranges don't overlap
            if newer_start > older_end:
                continue

            shared_ts = older_ts & ts_sets[newer_file]
            if not shared_ts:
                continue

            overlap_start = min(shared_ts)
            overlap_end = max(shared_ts)
            is_nested = newer_end < older_end

            near_manual = False
            nearest_delta = pd.NaT
            if not manual_idx.empty:
                nearest_loc = manual_idx.get_indexer([newer_start], method="nearest")[0]
                nearest_delta = abs(newer_start - manual_idx[nearest_loc])
                near_manual = bool(nearest_delta <= manual_tol)

            if older_start < newer_start and near_manual:
                scenario = "transducer_swap"
            else:
                scenario = "ambiguous_or_wrong_file"

            records.append(
                {
                    "older_file": older_file,
                    "older_start": older_start,
                    "older_end": older_end,
                    "newer_file": newer_file,
                    "newer_start": newer_start,
                    "newer_end": newer_end,
                    "overlap_start": overlap_start,
                    "overlap_end": overlap_end,
                    "overlap_timestamps": len(shared_ts),
                    "near_manual_visit": near_manual,
                    "nearest_manual_delta": nearest_delta,
                    "is_nested": is_nested,
                    "likely_scenario": scenario,
                }
            )

    if not records:
        logger.info("No overlapping transducer files detected.")
        return pd.DataFrame(columns=summary_cols)

    return pd.DataFrame(records, columns=summary_cols)

def remove_duplicate_transducers(
    df: pd.DataFrame,
    overlap_summary_df: Optional[pd.DataFrame] = None,
    source_col: str = "filename",
    drop_files: Optional[Iterable[str]] = None,
    auto_resolve_swaps: bool = True,
    manual_dates: Optional[
        Union[pd.DatetimeIndex, pd.Series, Iterable[Union[str, pd.Timestamp]]]
    ] = None,
    manual_window: str = "2h",
    round_freq: Optional[str] = "min",
) -> pd.DataFrame:
    """Remove duplicate/conflicting transducer records before QA/QC initialization.

    - Completely removes all rows whose ``source_col`` is in ``drop_files``
      (for known wrong-file uploads).
    - For each pair in ``overlap_summary_df`` classified as
      ``'transducer_swap'`` (when ``auto_resolve_swaps=True``), drops all rows
      from ``older_file`` at or after ``newer_start`` (including any
      non-overlapping trailing data recorded after the swap).
    - Logs a warning for any remaining ``'ambiguous_or_wrong_file'`` overlaps
      without deleting them so they can be reviewed and passed to ``drop_files``.

    Args:
        df: Input transducer DataFrame indexed by a ``pd.DatetimeIndex``.
        overlap_summary_df: Optional output from ``detect_transducer_overlaps``.
            If ``None``, runs ``detect_transducer_overlaps`` automatically.
        source_col: Column identifying the source logger/file. Defaults to
            ``'filename'``.
        drop_files: Optional iterable of filenames to remove completely from
            ``df``. Defaults to ``None``.
        auto_resolve_swaps: If ``True``, automatically trims ``older_file``
            starting at ``newer_start`` for ``'transducer_swap'`` pairs.
            Defaults to ``True``.
        manual_dates: Passed to ``detect_transducer_overlaps`` when
            ``overlap_summary_df`` is ``None``. Defaults to ``None``.
        manual_window: Passed to ``detect_transducer_overlaps`` when
            ``overlap_summary_df`` is ``None``. Defaults to ``'2h'``.
        round_freq: Passed to ``detect_transducer_overlaps`` when
            ``overlap_summary_df`` is ``None``. Defaults to ``'min'``.

    Returns:
        Sorted copy of ``df`` with resolved/explicitly dropped rows removed.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if source_col not in df.columns:
        raise KeyError(f"Column '{source_col}' not found in DataFrame.")

    data = df.copy().sort_index()
    initial_rows = len(data)

    # 1. Explicit full-file removal (Scenario B)
    if drop_files is not None:
        files_to_drop = set(drop_files)
        explicit_mask = data[source_col].isin(files_to_drop)
        n_explicit = int(explicit_mask.sum())
        if n_explicit > 0:
            data = data.loc[~explicit_mask]
            logger.info(
                "Dropped %d row(s) from explicitly specified bad file(s): %s.",
                n_explicit,
                sorted(files_to_drop),
            )
        else:
            logger.warning(
                "No rows matched `drop_files`=%s in column '%s'.",
                sorted(files_to_drop),
                source_col,
            )

    # 2. Detect overlaps on remaining data if summary not supplied
    if overlap_summary_df is None:
        overlaps = detect_transducer_overlaps(
            data,
            source_col=source_col,
            manual_dates=manual_dates,
            manual_window=manual_window,
            round_freq=round_freq,
        )
    else:
        overlaps = overlap_summary_df.copy()

    if overlaps.empty:
        return data

    # Re-filter summary in case explicit drop_files already resolved pairs
    remaining_files = set(data[source_col].dropna().unique())
    overlaps = overlaps[
        overlaps["older_file"].isin(remaining_files)
        & overlaps["newer_file"].isin(remaining_files)
    ]
    if overlaps.empty:
        return data

    ts_check = data.index.to_series()
    if round_freq:
        ts_check = ts_check.dt.round(round_freq)

    # 3. Auto-resolve confirmed transducer swaps (Scenario A)
    swaps = overlaps[overlaps["likely_scenario"] == "transducer_swap"]
    if auto_resolve_swaps and not swaps.empty:
        drop_swap_mask = pd.Series(False, index=data.index)
        for _, row in swaps.iterrows():
            pair_mask = (data[source_col] == row["older_file"]) & (
                ts_check >= row["newer_start"]
            )
            n_pair = int(pair_mask.sum())
            if n_pair > 0:
                drop_swap_mask |= pair_mask
                logger.warning(
                    "Resolved transducer swap: dropping %d row(s) from '%s' at/after %s "
                    "(replaced by '%s', manual visit delta=%s).",
                    n_pair,
                    row["older_file"],
                    row["newer_start"],
                    row["newer_file"],
                    row["nearest_manual_delta"],
                )
        data = data.loc[~drop_swap_mask]

    # 4. Warn on unresolved ambiguous / likely wrong-file overlaps
    unresolved = overlaps[overlaps["likely_scenario"] != "transducer_swap"]
    if not auto_resolve_swaps:
        unresolved = overlaps

    for _, row in unresolved.iterrows():
        reason = (
            "auto_resolve_swaps=False"
            if row["likely_scenario"] == "transducer_swap"
            else (
                f"newer file start ({row['newer_start']}) did not match a manual visit "
                f"within {manual_window}"
                if not row["near_manual_visit"]
                else "files share the same start timestamp"
            )
        )
        logger.warning(
            "Unresolved file overlap between '%s' (%s to %s) and '%s' (%s to %s) "
            "[%d shared timestamp(s), nested=%s]: %s. "
            "Review and pass the incorrect filename to `drop_files=[...]`.",
            row["older_file"],
            row["older_start"],
            row["older_end"],
            row["newer_file"],
            row["newer_start"],
            row["newer_end"],
            row["overlap_timestamps"],
            row["is_nested"],
            reason,
        )

    total_dropped = initial_rows - len(data)
    logger.info(
        "remove_duplicate_transducers finished: dropped %d total row(s) (%d remaining).",
        total_dropped,
        len(data),
    )
    return data

def deduplicate_transducer_data(
    df: pd.DataFrame,
    manual_dates: Optional[Union[pd.DatetimeIndex, pd.Series, Iterable]] = None,
    drop_files: Optional[Iterable[str]] = None,
    source_col: str = "filename",
    manual_window: str = "2h",
    round_freq: str = "min",
    subset: Optional[Iterable[str]] = None,
    keep: Literal["first", "last", False] = "first",
    include_index: bool = True,
    return_overlaps: bool = True,
):
    """Run exact-duplicate removal, overlap detection, and duplicate-file removal.

    Args:
        df: Input transducer DataFrame (typically with a DatetimeIndex).
        manual_dates: Optional timestamps/dates of manual field visits.
        drop_files: Optional filenames to explicitly drop in
            ``remove_duplicate_transducers``.
        source_col: Column containing the source logger filename.
        manual_window: Window around manual visit dates for overlap matching.
        round_freq: Rounding frequency used when comparing timestamps for overlaps.
        subset: Optional column subset for ``drop_duplicates_with_index``.
        keep: Duplicate retention strategy for ``drop_duplicates_with_index``.
        include_index: Whether to include the index in exact-duplicate detection.
        return_overlaps: If True, returns ``(clean_df, overlaps)``. Defaults to False.

    Returns:
        Cleaned DataFrame, or ``(clean_df, overlaps)`` if ``return_overlaps=True``.
    """
    clean_df = drop_duplicates_with_index(
        df,
        subset=subset,
        keep=keep,
        include_index=include_index,
    )

    overlaps = detect_transducer_overlaps(
        clean_df,
        source_col=source_col,
        manual_dates=manual_dates,
        manual_window=manual_window,
        round_freq=round_freq,
    )

    clean_df = remove_duplicate_transducers(
        clean_df,
        overlaps,
        source_col=source_col,
        manual_dates=manual_dates,
        drop_files=drop_files,
    )

    if return_overlaps:
        return clean_df, overlaps
    return clean_df
#################################################################
###   OLD FUNCTIONS

def drop_by_value_and_daterange(df, start_date, end_date, drop_value, drop_type):
    """Drops records during a set date range that are either above or below a given drop_value
    Useful for cleaning duplicates after examining on a plot.

    Args:
    df (Pandas dataframe): Pandas dataframe with unprocessed transducer data
    start_date (timestamp): Start date range for dropping data
    end_date (timestamp): End date range for dropping data
    drop_value (int): Value above or below which all values should be dropped within given date range
    drop_type (str): GT or LT to indicate whether values greater than or less than drop_value should be dropped

    Returns:
        Pandas dataframe
    """
    if drop_type =='LT':
        df_clean = df[~((df.index>=start_date) & (df.index<=end_date) & (df.Level<drop_value))]
    elif drop_type == 'GT':
        df_clean = df[~((df.index>=start_date) & (df.index<=end_date) & (df.Level>drop_value))]
    else: 
        print('Drop type incorrect')
    return(df_clean)

def detect_sectional_offsets_indexed(
    df1,
    df2,
    value_col1,
    value_col2,
    freq="h",
    max_lag=24,
    window_size="7D",
    min_coverage=0.7,
    ffill_limit=None,
):
    """
    Evaluates time offsets between two datetime-indexed time series DataFrames
    in rolling sections. Returns the best lag and correlation for each window.

    Parameters:
    - df1, df2: DataFrames with DatetimeIndex.
    - value_col1: name of the column with numerical values to compare for df1.
    - value_col2: name of the column with numerical values to compare for df2.
    - freq: resampling frequency (e.g., 'h' for hourly).
    - max_lag: maximum lag (in units of freq) to test.
    - window_size: time window for sectional comparison (e.g., '7D' or '12h').
    - min_coverage: minimum fraction (0 to 1) of non-null paired observations
      required within a window to compute lags. Defaults to 0.7.
    - ffill_limit: optional maximum number of consecutive missing steps to
      forward-fill after resampling. Defaults to None (no forward-filling).

    Returns:
    - DataFrame with lag information per window.
    """
    # Resample both series to ensure regular intervals
    s1 = pd.to_numeric(df1[value_col1], errors="coerce").resample(freq).mean()
    s2 = pd.to_numeric(df2[value_col2], errors="coerce").resample(freq).mean()

    # Align both series to ensure same timestamps
    s1, s2 = s1.align(s2, join="inner")
    if s1.empty:
        return pd.DataFrame(columns=["window_start", "best_lag", "correlation"])

    if ffill_limit is not None:
        s1 = s1.ffill(limit=ffill_limit)
        s2 = s2.ffill(limit=ffill_limit)

    # Expected number of steps in a full window
    window_td = pd.to_timedelta(window_size)
    freq_td = pd.to_timedelta(pd.tseries.frequencies.to_offset(freq))
    expected_points = max(1, int(round(window_td / freq_td)))
    min_valid_points = max(max_lag * 2, int(np.ceil(expected_points * min_coverage)))

    # Create window start times
    window_starts = pd.date_range(s1.index.min(), s1.index.max(), freq=window_size)
    results = []

    for start in window_starts:
        end = start + window_td
        seg1 = s1[start:end]
        seg2 = s2[start:end]

        if len(seg1) < max_lag * 2 or len(seg2) < max_lag * 2:
            continue

        # Require sufficient paired non-null data in the window
        valid_pairs = seg1.notna() & seg2.notna()
        if valid_pairs.sum() < min_valid_points:
            continue

        # Skip flat/constant segments
        if seg1.std() == 0 or seg2.std() == 0:
            continue

        lags = np.arange(-max_lag, max_lag + 1)
        correlations = []
        for lag in lags:
            shifted = seg2.shift(lag)
            pair_count = (seg1.notna() & shifted.notna()).sum()
            if pair_count < max(3, int(min_valid_points * 0.5)):
                correlations.append(np.nan)
            else:
                correlations.append(seg1.corr(shifted))

        if all(pd.isna(correlations)):
            continue

        best_lag = lags[np.nanargmax(correlations)]
        best_corr = np.nanmax(correlations)

        results.append({
            "window_start": start,
            "best_lag": best_lag,
            "correlation": best_corr,
        })

    return pd.DataFrame(results, columns=["window_start", "best_lag", "correlation"])

def plot_sectional_lags_plotly(corr_check, height=400):
    """
    Plots the results of the detect_sectional_offsets_indexed function,
    showing the best lag for each timeperiod
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=corr_check['window_start'],
        y=corr_check['best_lag'],
        mode='lines+markers',
        name='Best Lag',
        line=dict(color='royalblue'),
        marker=dict(size=6)
    ))

    # Add zero-lag reference line
    fig.add_trace(go.Scatter(
        x=[corr_check['window_start'].min(), corr_check['window_start'].max()],
        y=[0, 0],
        mode='lines',
        name='Zero Lag',
        line=dict(color='gray', dash='dash')
    ))

    fig.update_layout(
        title='Sectional Time Lag Detection',
        xaxis_title='Window Start Time',
        yaxis_title=f'Best Time Lag',
        template='plotly_white',
        hovermode='x unified',
        height=height
    )

    fig.show()