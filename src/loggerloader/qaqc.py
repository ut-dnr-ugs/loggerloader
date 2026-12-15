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
    max_gap: str = "2h",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Group all QA/QC flags and adjustments into numbered `flag_id` episodes for review.

    Includes both `'Rejected'` rows and non-rejecting adjustments/warnings (any row
    with a non-empty `{var_name}_result_status` or `{var_name}_result_comment`).
    When `{var_name}_raw` is present, `min_value` and `max_value` are computed
    from `{var_name}_raw` so episodes whose values were set to `NaN` on
    rejection still report their original measurement bounds.

    Args:
        df: DataFrame with a ``pd.DatetimeIndex`` and QA/QC flag columns.
        value_col: Sensor measurement column name.
        max_gap: Maximum time gap before splitting two adjacent flagged rows into
            separate ``flag_id`` episodes. Defaults to ``'2h'``.

    Returns:
        Tuple of ``(annotated_df, review_df)`` where ``annotated_df`` is a sorted
        copy of ``df`` with ``{var_name}_flag_id`` populated on all flagged/adjusted
        rows, and ``review_df`` summarizes each episode (``flag_id``, ``status``,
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
    flag_id_col = f"{var_name}_flag_id"

    review_cols = [
        "flag_id",
        "status",
        "start",
        "end",
        "duration",
        "point_count",
        "min_value",
        "max_value",
        "comments",
    ]

    data[flag_id_col] = pd.Series(pd.NA, index=data.index, dtype="Int64")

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
    data.loc[is_flagged, flag_id_col] = episode_nums[is_flagged].astype("Int64")

    bounds_col = raw_col if raw_col in data.columns else value_col

    flagged_subset = data.loc[is_flagged].copy()
    flagged_subset["_ts"] = flagged_subset.index
    flagged_subset["_status"] = status_str[is_flagged]
    flagged_subset["_comment"] = comment_str[is_flagged]

    review_df = (
        flagged_subset.groupby(flag_id_col)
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
        .rename(columns={flag_id_col: "flag_id"})
    )
    review_df["duration"] = review_df["end"] - review_df["start"]

    return data, review_df[review_cols]

def plot_qc_review(
    df: pd.DataFrame,
    value_col: str,
    manual_df: Optional[pd.DataFrame] = None,
    manual_col: Optional[str] = None,
    title: Optional[str] = None,
    label_flag_ids: bool = True,
    show: bool = True,
) -> go.Figure:
    """Plot raw vs. QA/QC-filtered transducer data with hoverable `flag_id` markers.

    Displays the full unedited series (from ``{var_name}_raw`` if present, else
    ``value_col``) in light gray, the accepted series
    (``{var_name}_result_status != 'Rejected'``) in blue, rejected points in red
    (plotted at their raw values so ``NaN``-nulled rejections remain visible),
    and ``'Accepted with Flags'`` points in orange—all with hover details
    (``flag_id`` and ``{var_name}_result_comment``) to guide interactive review.

    Args:
        df: Input time-series DataFrame with a ``pd.DatetimeIndex`` and QA/QC flag
            columns (``{var_name}_result_status``, ``{var_name}_result_comment``,
            optional ``{var_name}_raw``, and optional ``{var_name}_flag_id``
            from ``summarize_qc_flags``).
        value_col: Column name of the sensor measurement to plot.
        manual_df: Optional manual measurement DataFrame with a ``pd.DatetimeIndex``
            to overlay as reference points. Defaults to ``None``.
        manual_col: Column name in ``manual_df`` containing manual readings.
            Defaults to ``value_col`` if ``manual_df`` is provided.
        title: Plot title. Defaults to a descriptive title using ``value_col``.
        label_flag_ids: If ``True`` and ``{var_name}_flag_id`` exists, places
            episode ID labels directly above each flagged/adjusted cluster on
            the plot. Defaults to ``True``.
        show: If ``True``, calls ``fig.show()`` before returning the figure.
            Defaults to ``True``.

    Returns:
        Interactive Plotly ``Figure`` for QA/QC review.

    Raises:
        TypeError: If ``df.index`` (or ``manual_df.index``) is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df`` (or ``manual_col`` from ``manual_df``).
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
    flag_id_col = f"{var_name}_flag_id"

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
    has_comment = (
        (data[comment_col].notna() & (data[comment_col].astype(str).str.strip() != ""))
        .fillna(False)
        .to_numpy()
        if comment_col in data.columns
        else np.zeros(len(data), dtype=bool)
    )
    is_flagged_accepted = (~is_rejected) & (has_flag_status | has_comment)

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
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=accepted_series,
            mode="lines",
            name="Accepted",
            line=dict(color="#1f77b4", width=1.8),
            connectgaps=False,
            hovertemplate="<b>Accepted</b><br>Time: %{x}<br>Value: %{y:.4f}<extra></extra>",
        )
    )

    # 3. Accepted with Flags (e.g., fixed offset, repaired plateau, uncorrected offset)
    if not flagged_df.empty:
        flag_ids = (
            flagged_df[flag_id_col].astype("Int64").astype(str).replace("<NA>", "None")
            if flag_id_col in flagged_df.columns
            else pd.Series("N/A", index=flagged_df.index)
        )
        flag_comments = (
            flagged_df[comment_col].fillna("Accepted with Flags").astype(str)
            if comment_col in flagged_df.columns
            else pd.Series("Accepted with Flags", index=flagged_df.index)
        )
        flag_custom = np.column_stack([flag_ids.to_numpy(), flag_comments.to_numpy()])

        fig.add_trace(
            go.Scatter(
                x=flagged_df.index,
                y=flagged_df[value_col],
                mode="markers",
                name="Accepted with Flags",
                marker=dict(color="#ff7f0e", size=6, symbol="diamond-open"),
                customdata=flag_custom,
                hovertemplate=(
                    "<b>Accepted with Flags (flag_id: %{customdata[0]})</b><br>"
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
            rejected_df[flag_id_col].astype("Int64").astype(str).replace("<NA>", "None")
            if flag_id_col in rejected_df.columns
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
                    "<b>Rejected (flag_id: %{customdata[0]})</b><br>"
                    "Time: %{x}<br>"
                    "Raw Value: %{y:.4f}<br>"
                    "Reason: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # 5. Optional direct text badges at each episode's peak point for fast scanning
    if label_flag_ids and flag_id_col in data.columns:
        plot_height = data[value_col].combine_first(raw_series)
        data["_plot_y"] = plot_height
        valid_episodes = data.dropna(subset=[flag_id_col, "_plot_y"])
        if not valid_episodes.empty:
            ep_peaks = []
            for fid, grp in valid_episodes.groupby(flag_id_col):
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

    # 6. Optional manual field visit overlay
    if manual_df is not None:
        if not isinstance(manual_df.index, pd.DatetimeIndex):
            raise TypeError("`manual_df` index must be a pd.DatetimeIndex.")
        m_col = manual_col or value_col
        if m_col not in manual_df.columns:
            raise KeyError(f"Manual column '{m_col}' not found in `manual_df`.")

        m_sorted = manual_df.sort_index().dropna(subset=[m_col])
        fig.add_trace(
            go.Scatter(
                x=m_sorted.index,
                y=m_sorted[m_col],
                mode="markers",
                name="Manual measurement",
                marker=dict(
                    color="#2ca02c",
                    size=9,
                    symbol="diamond",
                    line=dict(color="black", width=1),
                ),
                hovertemplate="<b>Manual Visit</b><br>Time: %{x}<br>Value: %{y:.4f}<extra></extra>",
            )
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

def revert_qc_flags(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    flag_ids: Union[int, Iterable[int]],
    value_col: str = "Level",
    target_status: str = "Accepted",
    comment: Optional[str] = None,
) -> pd.DataFrame:
    """
    Revert or downgrade selected QA/QC flag episodes by `flag_id`.

    - Always restores `{var_name}_raw` into `value_col` so previously rejected
      (`NaN`) values become active again.
    - When `target_status == "Accepted"`: sets `{var_name}_result_status` to
      `"Accepted"` and clears `{var_name}_result_comment` to `pd.NA` (unless a
      custom `comment` is explicitly passed).
    - When `target_status == "Accepted with Flags"`: sets `{var_name}_result_status`
      to `"Accepted with Flags"` and preserves the original comment (appending
      `comment` if provided, or `"reinstated after review"` by default).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")

    allowed_targets = {"Accepted", "Accepted with Flags"}
    if target_status not in allowed_targets:
        raise ValueError(
            f"`target_status` must be one of {sorted(allowed_targets)}, got {target_status!r}."
        )

    var_name = value_col.strip().lower()
    raw_col = f"{var_name}_raw"
    status_col = f"{var_name}_result_status"
    comment_col = f"{var_name}_result_comment"

    for col in (value_col, raw_col, status_col, comment_col):
        if col not in df.columns:
            raise KeyError(f"Required column '{col}' not found in `df`.")

    if summary_df is None or summary_df.empty:
        logger.warning("Empty `summary_df` provided; no flags reverted.")
        return df.copy()

    required_summary_cols = {"flag_id", "start", "end"}
    if not required_summary_cols.issubset(summary_df.columns):
        raise KeyError(
            f"`summary_df` must contain columns {sorted(required_summary_cols)}."
        )

    ids_to_revert = (
        [int(flag_ids)]
        if isinstance(flag_ids, (int, np.integer))
        else [int(i) for i in flag_ids]
    )
    matched = summary_df[summary_df["flag_id"].isin(ids_to_revert)]

    missing_ids = set(ids_to_revert) - set(matched["flag_id"].dropna().astype(int))
    if missing_ids:
        logger.warning("flag_id(s) %s not found in `summary_df`.", sorted(missing_ids))

    if matched.empty:
        return df.copy()

    data = df.copy()
    revert_mask = pd.Series(False, index=data.index)

    for _, row in matched.iterrows():
        ep_mask = (data.index >= row["start"]) & (data.index <= row["end"])
        if "status" in matched.columns and pd.notna(row["status"]):
            ep_mask &= data[status_col] == row["status"]
        if "comment" in matched.columns:
            if pd.isna(row["comment"]) or str(row["comment"]) == "":
                ep_mask &= data[comment_col].isna() | (data[comment_col].astype(str) == "")
            else:
                ep_mask &= data[comment_col].astype(str) == str(row["comment"])
        revert_mask |= ep_mask

    n_reverted = int(revert_mask.sum())
    if n_reverted == 0:
        logger.warning("Matched 0 rows in `df` for flag_id(s) %s.", ids_to_revert)
        return data

    # Restore raw measurements into value_col for both target statuses
    data.loc[revert_mask, value_col] = data.loc[revert_mask, raw_col]
    data.loc[revert_mask, status_col] = target_status

    if target_status == "Accepted":
        data.loc[revert_mask, comment_col] = comment if comment is not None else pd.NA
    else:
        note = comment if comment is not None else "reinstated after review"
        existing = data.loc[revert_mask, comment_col]
        data.loc[revert_mask, comment_col] = np.where(
            existing.isna() | (existing.astype(str).str.strip() == ""),
            note,
            existing.astype(str) + "; " + note,
        )

    logger.info(
        "Updated %d '%s' row(s) across flag_id(s) %s -> '%s'.",
        n_reverted,
        value_col,
        ids_to_revert,
        target_status,
    )
    return data

#### QAQC Function Helper Functions

def _find_best_lag(
    lvl_diff: pd.Series,
    baro_diff: pd.Series,
    max_lag_steps: int,
    step_hours: float,
    min_overlap: int,
    min_corr: float,
    min_corr_gain: float,
    min_peak_sharpness: float = 0.08,
) -> Optional[Tuple[int, float, float, float]]:
    """Return (best_lag, best_lag_hours, best_r, r_zero) if a sharp global offset is detected, else None.
    Helper funtcion for baro alignment
    """
    lag_corrs: dict[int, float] = {}
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        shifted_baro = baro_diff.shift(lag)
        valid = pd.concat([lvl_diff, shifted_baro], axis=1, sort=False).dropna()
        if len(valid) >= min_overlap:
            r = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
            if np.isfinite(r):
                lag_corrs[lag] = r

    if not lag_corrs:
        return None

    r_zero = lag_corrs.get(0, np.nan)
    best_lag = max(lag_corrs, key=lambda k: lag_corrs[k])
    best_r = lag_corrs[best_lag]
    best_lag_hours = best_lag * step_hours

    if best_lag == 0 or best_r < min_corr:
        return None
    if not (np.isnan(r_zero) or (best_r - r_zero) >= min_corr_gain):
        return None

    # Require a sharp correlation peak vs adjacent lags (filters smooth diurnal/vadose phase lags)
    neighbors = [lag_corrs[k] for k in (best_lag - 1, best_lag + 1) if k in lag_corrs]
    if neighbors and (best_r - max(neighbors)) < min_peak_sharpness:
        return None

    return best_lag, best_lag_hours, best_r, r_zero

def _append_qc_comment(
    df: pd.DataFrame,
    mask: pd.Series,
    var_name: str,
    comment: str,
) -> pd.DataFrame:
    """Append a non-duplicate QA/QC comment to rows matching ``mask``.

    Leaves ``{var_name}_result_status`` untouched (suitable for valid adjustments
    such as ``jumpfix`` or informational warnings like clock offsets).

    Args:
        df: Working DataFrame with a ``pd.DatetimeIndex``.
        mask: Boolean Series aligned with ``df.index`` indicating rows to annotate.
        var_name: Normalized parameter prefix (e.g., ``'level'``, ``'corrwl'``).
        comment: Descriptive reason string to append (e.g., ``'fixed offset'``).

    Returns:
        The updated DataFrame with ``{var_name}_result_comment`` populated.
    """
    comment_col = f"{var_name}_result_comment"
    if comment_col not in df.columns:
        df[comment_col] = pd.Series(pd.NA, index=df.index, dtype="string")
    else:
        df[comment_col] = df[comment_col].astype("string")

    target_mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
    if not target_mask.any() or not comment or not comment.strip():
        return df

    clean_comment = comment.strip()
    existing = df.loc[target_mask, comment_col]

    def _merge_comment(val: object) -> str:
        if pd.isna(val) or not str(val).strip():
            return clean_comment
        parts = [p.strip() for p in str(val).split(";") if p.strip()]
        if clean_comment not in parts:
            parts.append(clean_comment)
        return "; ".join(parts)

    df.loc[target_mask, comment_col] = existing.map(_merge_comment).astype("string")
    return df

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
    existing = df.loc[mask, comment_col]
    df.loc[mask, comment_col] = np.where(
        existing.isna() | (existing.astype(str).str.strip() == ""),
        comment,
        existing.astype(str) + "; " + comment,
    )

    if status == "Rejected" and set_rejected_nan:
        target = value_col if value_col and value_col in df.columns else None
        if target is None:
            matches = [c for c in df.columns if c.strip().lower() == var_name]
            target = matches[0] if matches else None
        if target is not None:
            df.loc[mask, target] = np.nan

    return df

def _estimate_baro_slope(
    level_series: pd.Series,
    baro_series: pd.Series,
    diff_periods: int = 6,
    min_points: int = 10,
    min_baro_delta: float = 0.02,
) -> float:
    """Estimate the barometric response slope (`d_level / d_baro`) via multi-step differences.

    For unvented pressure transducers in feet against a barometer in feet, a 1:1
    barometric pressure change produces a slope near 1.0 (even when a constant
    Solinst zero-point offset has been subtracted). When the transducer was
    recorded in meters instead of feet, the slope drops to ~0.3048 (1 / 3.28084).

    Args:
        level_series: Candidate segment of water-level readings.
        baro_series: Aligned barometric readings on the same index.
        diff_periods: Step lag for differencing (default 6 steps to capture
            synoptic pressure changes over logger resolution noise).
        min_points: Minimum valid paired differences required to compute a slope.
        min_baro_delta: Minimum absolute barometric change (in baro units, e.g. ft)
            to include a pair, avoiding division/regression on flat pressure noise.

    Returns:
        Estimated `d_level / d_baro` slope as a float, or `np.nan` if insufficient
        barometric variation exists in the segment.
    """
    paired = pd.DataFrame({"lvl": level_series, "baro": baro_series}).dropna()
    if len(paired) <= diff_periods + min_points:
        return np.nan

    d_lvl = paired["lvl"].diff(diff_periods)
    d_baro = paired["baro"].diff(diff_periods)

    valid = (
        d_lvl.notna()
        & d_baro.notna()
        & np.isfinite(d_lvl)
        & np.isfinite(d_baro)
        & (d_baro.abs() >= min_baro_delta)
    )
    if int(valid.sum()) < min_points:
        return np.nan

    x = d_baro.loc[valid].to_numpy(dtype=float)
    y = d_lvl.loc[valid].to_numpy(dtype=float)

    # Zero-intercept least-squares slope: sum(x * y) / sum(x^2)
    denom = float(np.dot(x, x))
    if denom <= 0.0:
        return np.nan

    return float(np.dot(x, y) / denom)

#### QAQC Functions

def check_baro_alignment(
    df: pd.DataFrame,
    baro_df: Optional[pd.DataFrame],
    level_col: str = "Level",
    baro_col: str = "barolevel",
    freq: str = "60min",
    max_lag_hours: int = 3,
    min_corr: float = 0.70,
    min_corr_gain: float = 0.20,
    min_peak_sharpness: float = 0.08,
    max_r0: float = 0.50,
    min_overlap: int = 168,
    max_baro_gap: Optional[str] = "2h",
    window_days: int = 21,
    min_shifted_hours: int = 72,
    merge_gap_days: int = 3,
) -> pd.DataFrame:
    """
    Check barometric coverage and clock alignment between a water level DataFrame
    and a separate barometric pressure DataFrame.

    - Rows lacking barometric coverage are flagged as `"Rejected"` and masked to
      `np.nan` in `level_col` (preserving `{var_name}_raw`).
    - Checks whole-record alignment first, then runs a conservative rolling
      correlation across `window_days` requiring sustained runs (`>= min_shifted_hours`),
      degraded zero-lag correlation (`r0 <= max_r0`), strong shifted correlation
      (`r >= min_corr` and `r - r0 >= min_corr_gain`), and a sharp correlation
      peak (`r[best_lag] - r[best_lag +/- 1] >= min_peak_sharpness`) to ignore
      smooth diurnal/vadose phase lags.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if level_col not in df.columns:
        raise KeyError(f"Column '{level_col}' not found in `df`.")

    data = df.copy().sort_index()
    var_name = level_col.strip().lower()
    valid_level_mask = data[level_col].notna()

    # 1. Reject all valid level rows if no barometer DataFrame or valid baro readings exist
    if baro_df is None or baro_df.empty:
        logger.warning(
            "No barometric DataFrame provided; rejecting %d '%s' row(s).",
            int(valid_level_mask.sum()),
            level_col,
        )
        return _apply_qc_flag(
            data,
            mask=valid_level_mask,
            var_name=var_name,
            status="Rejected",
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
            "Barometric column '%s' contains only NaNs; rejecting %d '%s' row(s).",
            baro_col,
            int(valid_level_mask.sum()),
            level_col,
        )
        return _apply_qc_flag(
            data,
            mask=valid_level_mask,
            var_name=var_name,
            status="Rejected",
            comment="missing barometric data",
            value_col=level_col,
        )

    # 2. Prepare differenced grid series from raw/source series BEFORE rejecting edge rows
    raw_col = f"{var_name}_raw"
    source_series = data[raw_col] if raw_col in data.columns else data[level_col]
    lvl_grid = pd.to_numeric(source_series, errors="coerce").resample(freq).mean()
    baro_grid = baro_series.resample(freq).mean()

    step_td = pd.to_timedelta(freq)
    step_hours = step_td.total_seconds() / 3600.0
    max_lag_steps = int(round(max_lag_hours / step_hours))

    lvl_diff = lvl_grid.diff()
    baro_diff = baro_grid.diff()

    # 3. Reject rows lacking barometric coverage on the current index
    tolerance = pd.to_timedelta(max_baro_gap) if max_baro_gap is not None else None
    nearest_idx = baro_series.index.get_indexer(data.index, method="nearest", tolerance=tolerance)
    in_bounds = (data.index >= baro_series.index.min()) & (data.index <= baro_series.index.max())
    has_baro_mask = pd.Series(in_bounds & (nearest_idx != -1), index=data.index)
    missing_baro_mask = data[level_col].notna() & (~has_baro_mask)

    if missing_baro_mask.any():
        logger.warning(
            "Rejecting %d '%s' row(s) with no barometric coverage.",
            int(missing_baro_mask.sum()),
            level_col,
        )
        data = _apply_qc_flag(
            data,
            mask=missing_baro_mask,
            var_name=var_name,
            status="Rejected",
            comment="missing barometric data",
            value_col=level_col,
        )

    if lvl_diff.dropna().count() < min_overlap or baro_diff.dropna().count() < min_overlap:
        logger.info(
            "Insufficient overlapping points (< %d) between '%s' and '%s' for clock-offset correlation.",
            min_overlap,
            level_col,
            baro_col,
        )
        return data

    # 4a. Check whole-record alignment first
    global_offset = _find_best_lag(
        lvl_diff=lvl_diff,
        baro_diff=baro_diff,
        max_lag_steps=max_lag_steps,
        step_hours=step_hours,
        min_overlap=min_overlap,
        min_corr=min_corr,
        min_corr_gain=min_corr_gain,
        min_peak_sharpness=min_peak_sharpness,
    )
    if global_offset is not None:
        _, best_lag_hours, best_r, r_zero = global_offset
        recommended_shift = -best_lag_hours
        msg = (
            f"baro clock offset detected: {best_lag_hours:+.1f}h "
            f"(apply shift {recommended_shift:+.1f}h; r={best_r:.3f} vs r0={r_zero:.3f})"
        )
        logger.warning("Barometric misalignment in '%s' - %s", level_col, msg)
        surviving_mask = data[level_col].notna() & has_baro_mask
        return _apply_qc_flag(
            data,
            mask=surviving_mask,
            var_name=var_name,
            status="Accepted with Flags",
            comment=msg,
            value_col=level_col,
        )

    # 4b. Conservative rolling-correlation scan for sustained partial-record shifts
    if window_days and window_days > 0:
        win_steps = max(min_overlap, int(round((window_days * 24.0) / step_hours)))
        min_run_steps = max(1, int(round(min_shifted_hours / step_hours)))
        aligned = pd.DataFrame({"lvl": lvl_diff, "baro": baro_diff})
        roll_corrs: dict[int, pd.Series] = {}

        # Compute +/- (max_lag_steps + 1) so boundary lags still have both neighbors for sharpness check
        for lag in range(-(max_lag_steps + 1), max_lag_steps + 2):
            roll_corrs[lag] = aligned["lvl"].rolling(win_steps, min_periods=min_overlap).corr(
                aligned["baro"].shift(lag)
            )

        corr_df = pd.DataFrame(roll_corrs)
        r0_series = corr_df[0]
        candidate_cols = [c for c in range(-max_lag_steps, max_lag_steps + 1) if c != 0]

        if candidate_cols:
            sub_corr = corr_df[candidate_cols]
            valid_rows = sub_corr.notna().any(axis=1)
            if not valid_rows.any():
                logger.info(
                    "Barometric alignment check passed (%s grid, no clock offsets detected).",
                    freq,
                )
                return data

            best_lag_series = pd.Series(0, index=corr_df.index, dtype=int)
            best_lag_series.loc[valid_rows] = sub_corr.loc[valid_rows].idxmax(axis=1).astype(int)
            best_r_series = sub_corr.max(axis=1)

            # Neighboring lag correlations (best_lag - 1 and best_lag + 1) for peak-sharpness test
            lag_vals = best_lag_series.to_numpy()
            row_idx = np.arange(len(corr_df))
            col_lookup = {c: i for i, c in enumerate(corr_df.columns)}
            corr_mat = corr_df.to_numpy()

            left_col_idx = np.array([col_lookup[k - 1] for k in lag_vals])
            right_col_idx = np.array([col_lookup[k + 1] for k in lag_vals])
            left_r = corr_mat[row_idx, left_col_idx]
            right_r = corr_mat[row_idx, right_col_idx]
            neighbor_max = pd.Series(np.fmax(left_r, right_r), index=corr_df.index)

            sharp_peak = (best_r_series - neighbor_max) >= min_peak_sharpness
            r0_degraded = r0_series.isna() | (r0_series <= max_r0)
            shifted_mask = (
                r0_degraded
                & sharp_peak
                & (best_r_series >= min_corr)
                & (r0_series.isna() | ((best_r_series - r0_series) >= min_corr_gain))
            )
            active_lag = best_lag_series.where(shifted_mask, 0)

            # Filter out transient blips shorter than min_shifted_hours before expanding windows
            run_id = (active_lag != active_lag.shift()).cumsum()
            raw_spans: list[tuple[pd.Timestamp, pd.Timestamp, int, float, float]] = []
            half_win = pd.Timedelta(hours=(win_steps * step_hours) / 2.0)

            for _, grp in active_lag.groupby(run_id):
                lag_val = int(grp.iloc[0])
                if lag_val == 0 or len(grp) < min_run_steps:
                    continue

                approx_start = max(data.index.min(), grp.index.min() - half_win)
                approx_end = min(data.index.max(), grp.index.max())
                med_r = float(best_r_series.loc[grp.index].median())
                med_r0 = float(r0_series.loc[grp.index].median())
                raw_spans.append((approx_start, approx_end, lag_val, med_r, med_r0))

            merge_gap = pd.Timedelta(days=max(0, merge_gap_days))
            merged_spans: list[tuple[pd.Timestamp, pd.Timestamp, int, list[float], list[float]]] = []
            for s_start, s_end, lag_val, med_r, med_r0 in sorted(raw_spans, key=lambda x: x[0]):
                if (
                    merged_spans
                    and merged_spans[-1][2] == lag_val
                    and s_start <= merged_spans[-1][1] + merge_gap
                ):
                    prev_s, prev_e, prev_lag, r_list, r0_list = merged_spans[-1]
                    merged_spans[-1] = (
                        prev_s,
                        max(prev_e, s_end),
                        prev_lag,
                        r_list + [med_r],
                        r0_list + [med_r0],
                    )
                else:
                    merged_spans.append((s_start, s_end, lag_val, [med_r], [med_r0]))

            summary_lines: list[str] = []
            for approx_start, approx_end, lag_val, r_list, r0_list in merged_spans:
                lag_h = lag_val * step_hours
                recommended_shift = -lag_h
                med_r = float(np.nanmedian(r_list))
                med_r0 = float(np.nanmedian(r0_list))

                msg = (
                    f"partial baro clock offset detected (~{approx_start:%Y-%m-%d} to {approx_end:%Y-%m-%d}): "
                    f"{lag_h:+.1f}h (apply shift {recommended_shift:+.1f}h; median r={med_r:.3f} vs r0={med_r0:.3f})"
                )
                span_mask = (
                    data[level_col].notna()
                    & has_baro_mask
                    & (data.index >= approx_start)
                    & (data.index <= approx_end)
                )
                if not span_mask.any():
                    continue

                data = _apply_qc_flag(
                    data,
                    mask=span_mask,
                    var_name=var_name,
                    status="Accepted with Flags",
                    comment=msg,
                    value_col=level_col,
                )
                summary_lines.append(
                    f"  - ~{approx_start:%Y-%m-%d} to {approx_end:%Y-%m-%d}: "
                    f"offset {lag_h:+.1f}h (apply {recommended_shift:+.1f}h; median r={med_r:.3f} vs r0={med_r0:.3f}, "
                    f"{int(span_mask.sum())} rows)"
                )

            if summary_lines:
                logger.warning(
                    "Partial barometric misalignment in '%s' (%d approximate period(s) detected):\n%s",
                    level_col,
                    len(summary_lines),
                    "\n".join(summary_lines),
                )
                return data

    logger.info("Barometric alignment check passed (%s grid, no clock offsets detected).", freq)
    return data

def check_level_units(
    df: pd.DataFrame,
    value_col: str = "Level",
    baro_df: Optional[pd.DataFrame] = None,
    baro_col: str = "measuredlevel",
    is_vented: bool = False,
    window: str = "24h",
    min_duration: str = "6h",
    max_gap: str = "2h",
    auto_convert: bool = False,
) -> pd.DataFrame:
    """Identify intervals (or full records) where transducer levels were left in meters instead of feet.

    Handles both modern absolute transducers/barologgers (~28-34 ft baro) and older
    Solinst zero-point-offset loggers (~31.17 ft offset subtracted), verifying
    candidate segments via first-difference barometric response slope (`d_level / d_baro`).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")

    data = init_qc_columns(df, value_col)
    var_name = value_col.strip().lower()
    series = data[value_col]

    if series.dropna().empty:
        return data

    roll_med = series.rolling(window, min_periods=1, center=True).median()
    raw_suspect = pd.Series(False, index=data.index)
    point_is_meter_scale = pd.Series(True, index=data.index)
    baro_aligned = None
    has_baro = False

    if not is_vented:
        if baro_df is not None:
            if not isinstance(baro_df.index, pd.DatetimeIndex):
                raise TypeError("Input `baro_df` must have a pd.DatetimeIndex.")
            if baro_col not in baro_df.columns:
                raise KeyError(f"Column '{baro_col}' not found in barometric DataFrame.")

            baro_series = (
                pd.to_numeric(baro_df[baro_col], errors="coerce").dropna().sort_index()
            )
            baro_series = baro_series[~baro_series.index.duplicated(keep="first")]

            if not baro_series.empty:
                baro_med = float(baro_series.median())

                # Older Solinst zero-offset Barologgers in feet sit near 0 (-6 to +6 ft)
                if -6.0 <= baro_med <= 6.0:
                    logger.info(
                        "Detected likely zero-offset Barologger in '%s' (median=%.2f ft); "
                        "adding %.2f ft reference offset for unit ratio comparison.",
                        baro_col,
                        baro_med,
                        SOLINST_ZERO_OFFSET_FT,
                    )
                    baro_series = baro_series + SOLINST_ZERO_OFFSET_FT
                elif baro_med <= 15.0:
                    logger.warning(
                        "Skipping unvented unit check for '%s': `baro_df['%s']` median is %.2f "
                        "(expected ~25-35 ft absolute or -6 to +6 ft zero-offset).",
                        value_col,
                        baro_col,
                        baro_med,
                    )
                    return data

                has_baro = True
                target_idx = data.index.unique()
                baro_aligned = (
                    baro_series.reindex(baro_series.index.union(target_idx))
                    .interpolate(method="time", limit_area="inside")
                    .reindex(target_idx)
                    .reindex(data.index)
                )

                valid_pair = (
                    roll_med.notna() & baro_aligned.notna() & (baro_aligned > 15.0)
                )
                ratio = roll_med / baro_aligned
                raw_suspect = valid_pair & (ratio < 0.75)

                point_ratio = series / baro_aligned
                point_is_meter_scale = point_ratio.isna() | (point_ratio < 0.78)

        if not has_baro:
            logger.warning(
                "Skipping unvented unit check for '%s': `baro_df` is required to distinguish "
                "meter readings from older Solinst zero-point offsets without file headers.",
                value_col,
            )
            return data
    else:
        upper_ref = float(roll_med.quantile(0.75))
        if upper_ref > 5.0:
            scale = roll_med / upper_ref
            raw_suspect = roll_med.notna() & scale.between(0.24, 0.36)
            point_scale = series / upper_ref
            point_is_meter_scale = point_scale.isna() | point_scale.between(0.20, 0.42)

    candidate_mask = raw_suspect & point_is_meter_scale & series.notna()
    if not candidate_mask.any():
        return data

    max_gap_td = pd.to_timedelta(max_gap)
    min_dur_td = pd.to_timedelta(min_duration)

    true_idx = data.index[candidate_mask]
    gap_breaks = true_idx.to_series().diff() > max_gap_td
    run_ids = gap_breaks.cumsum()

    verified_mask = pd.Series(False, index=data.index)
    segments_found = 0

    for _, grp_ts in true_idx.to_series().groupby(run_ids):
        seg_start = grp_ts.min()
        seg_end = grp_ts.max()
        if (seg_end - seg_start) >= min_dur_td:
            seg_slice = (
                (data.index >= seg_start)
                & (data.index <= seg_end)
                & series.notna()
                & point_is_meter_scale
            )

            # Veto segments whose barometric response slope is ~1.0 (confirming feet).
            # Note: adding a constant offset to baro_series leaves diff(6) unchanged,
            # so _estimate_baro_slope works identically for zero-offset barologgers.
            if not is_vented and has_baro and baro_aligned is not None:
                seg_slope = _estimate_baro_slope(
                    series.loc[seg_slice], baro_aligned.loc[seg_slice]
                )
                if pd.notna(seg_slope) and (0.75 <= seg_slope <= 1.25):
                    continue

            verified_mask |= seg_slice
            segments_found += 1

    if not verified_mask.any():
        return data

    if auto_convert:
        data.loc[verified_mask, value_col] = series.loc[verified_mask] * METERS_TO_FEET
        logger.warning(
            "Converted %d segment(s) (%d rows) of '%s' from suspected meters to feet (* %.5f).",
            segments_found,
            int(verified_mask.sum()),
            value_col,
            METERS_TO_FEET,
        )
        return _apply_qc_flag(
            data,
            mask=verified_mask,
            var_name=var_name,
            status="Accepted with Flags",
            comment="converted suspected meters to feet",
            value_col=value_col,
        )

    logger.warning(
        "Detected %d segment(s) (%d rows) of '%s' with suspected units in meters instead of feet; flagging as 'Rejected'.",
        segments_found,
        int(verified_mask.sum()),
        value_col,
    )
    return _apply_qc_flag(
        data,
        mask=verified_mask,
        var_name=var_name,
        status="Rejected",
        comment="suspected units in meters instead of feet",
        value_col=value_col,
    )

def detect_transducer_spikes(
    df: pd.DataFrame,
    value_col: str,
    threshold: Optional[float] = None,
    window: Union[int, str] = 5,
    manual_measurements: Optional[
        Union[pd.Index, pd.Series, Iterable[Union[str, pd.Timestamp]]]
    ] = None,
    manual_window: str = "2h",
) -> pd.DataFrame:
    """Detect and flag anomalous spikes in continuous transducer data.

    Calculates local baseline variation using a centered rolling median.
    Points deviating from the median by more than ``threshold`` are flagged in
    ``{var_name}_result_status`` as ``'Rejected'`` without modifying or dropping
    the original measurement values. Cross-references spike timestamps against
    manual measurements to populate ``{var_name}_result_comment``.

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
    min_duration: str = "12h",
    min_consecutive: Optional[int] = None,
    max_gap: str = "2h",
) -> pd.DataFrame:
    """Detect and flag stuck or flatlined intervals in continuous transducer data.

    Identifies contiguous runs of non-null observations (broken across missing
    values or time gaps exceeding ``max_gap``) whose total value spread stays
    within ``tolerance``. Runs meeting ``min_duration`` (and ``min_consecutive``,
    if provided) are flagged in ``{var_name}_result_status`` as ``'Rejected'``
    with comment ``'flatline'`` while leaving original measurements intact.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        tolerance: Maximum allowed value range (``max - min``) within a flatline
            run. Use ``0.0`` for exact repeated readings or a small positive
            value (e.g., ``0.001``) to capture stuck sensors with bit-level noise.
            Defaults to ``0.0``.
        min_duration: Minimum elapsed time between the first and last point of a
            run required to flag it as a flatline. Defaults to ``'24h'``.
        min_consecutive: Optional minimum number of consecutive observations
            required in addition to ``min_duration``. Defaults to ``None``.
        max_gap: Maximum time step allowed between consecutive points before
            splitting a run across a data gap. Defaults to ``'2h'``.

    Returns:
        Sorted copy of ``df`` with original values intact and populated
        ``{var_name}_result_status`` and ``{var_name}_result_comment`` columns.

    Raises:
        TypeError: If ``df.index`` is not a ``pd.DatetimeIndex``.
        KeyError: If ``value_col`` is missing from ``df``.
        ValueError: If ``tolerance`` is negative.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input `df` must have a pd.DatetimeIndex.")
    if value_col not in df.columns:
        raise KeyError(f"Column '{value_col}' not found in DataFrame.")
    if tolerance < 0:
        raise ValueError("`tolerance` must be non-negative.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    series = pd.to_numeric(data[value_col], errors="coerce")

    flatline_mask = pd.Series(False, index=data.index)

    valid_mask = series.notna()
    if not valid_mask.any():
        return _apply_qc_flag(
            data,
            mask=flatline_mask,
            var_name=var_name,
            status="Rejected",
            comment="flatline",
        )

    max_gap_td = pd.to_timedelta(max_gap)
    min_dur_td = pd.to_timedelta(min_duration)

    valid_series = series.loc[valid_mask]
    vals = valid_series.to_numpy(dtype=float)
    times = valid_series.index

    # Pre-split into gap-free blocks so runs never bridge NaNs or gaps > max_gap
    time_diffs = times.to_series().diff()
    gap_breaks = (time_diffs > max_gap_td).to_numpy()
    # Also break whenever an intervening NaN occurred in the original index
    orig_positions = np.flatnonzero(valid_mask.to_numpy())
    index_jumps = np.diff(orig_positions, prepend=orig_positions[0]) > 1
    block_ids = np.cumsum(gap_breaks | index_jumps)

    flagged_valid = np.zeros(len(vals), dtype=bool)
    episodes_found = 0

    # Partition each gap-free block into maximal bounded-range runs (max - min <= tolerance)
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
            meets_dur = run_dur >= min_dur_td
            meets_count = (
                True if min_consecutive is None else (run_len >= min_consecutive)
            )

            if run_len >= 2 and meets_dur and meets_count:
                flagged_valid[i:j] = True
                episodes_found += 1
                i = j
            else:
                # Advance past the first element that violated the tolerance bound
                i += 1

    flatline_mask.iloc[orig_positions] = flagged_valid
    total_flagged = int(flatline_mask.sum())

    if total_flagged == 0:
        logger.info(
            "No flatline episodes detected in '%s' (tolerance=%s, min_duration='%s').",
            value_col,
            tolerance,
            min_duration,
        )
    else:
        logger.warning(
            "Detected %d flatline episode(s) (%d rows) in '%s' "
            "(tolerance=%s, min_duration='%s'); flagging as 'Rejected'.",
            episodes_found,
            total_flagged,
            value_col,
            tolerance,
            min_duration,
        )

    return _apply_qc_flag(
        data,
        mask=flatline_mask,
        var_name=var_name,
        status="Rejected",
        comment="flatline",
    )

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

def fix_transducer_offsets(
    df: pd.DataFrame,
    value_col: str,
    manual_dates: Optional[Union[pd.DatetimeIndex, pd.Series, Iterable]] = None,
    jumptol: float = 0.2,
    window: int = 5,
    min_duration: str = "30D",
    manual_days_only: Optional[bool] = None,
    apply_after: bool = True,
    inplace_col: bool = True,
    max_gap: str = "6h",
) -> pd.DataFrame:
    """Detect and remove long-term step/datum offsets in continuous transducer data.

    Identifies persistent step shifts exceeding ``jumptol`` where BOTH the
    pre-jump regime (``[ts - min_duration, ts)``) and post-jump regime
    (``[ts, ts + min_duration]``) remain separated by more than ``jumptol``.
    Delegates each verified shift to ``correct_step_offset``.

    Args:
        df: Input time-series DataFrame indexed by a ``pd.DatetimeIndex``.
        value_col: Column name containing the sensor measurement.
        manual_dates: Optional timestamps or dates of manual field measurements.
            Used to identify whether a detected offset occurred on a field-visit
            day. Defaults to ``None``.
        jumptol: Minimum persistent step change threshold (in ``value_col``
            units) required to flag/correct an offset. Defaults to ``0.2``.
        window: Number of non-null readings immediately before and after a step
            used to compute the exact step magnitude. Defaults to ``5``.
        min_duration: Minimum elapsed time that both the pre-jump baseline and
            post-jump datum must persist without returning to the prior level.
            Defaults to ``'30D'``.
        manual_days_only: If ``True``, only corrects offsets occurring on a
            calendar day in ``manual_dates`` (leaving non-visit offsets flagged
            as ``'Accepted with Flags'`` / ``'uncorrected offset'``). Defaults to
            ``True`` when ``manual_dates`` is provided, and ``False`` when
            ``manual_dates`` is ``None``.
        apply_after: If ``True``, shifts readings at and after the offset
            timestamp (``>= offset_ts``) to match the earlier datum. If
            ``False``, shifts readings before the offset timestamp
            (``< offset_ts``) to match the newer datum. Defaults to ``True``.
        inplace_col: If ``True``, overwrites ``value_col`` in the returned copy
            with the offset-corrected series. If ``False``, leaves ``value_col``
            intact and writes corrected values to
            ``{var_name}_offset_corrected``. Defaults to ``True``.
        max_gap: Maximum elapsed time allowed between consecutive points when
            evaluating step jumps; jumps across larger gaps are ignored unless
            they occur on a manual visit day. Defaults to ``'6h'``.

    Returns:
        Sorted copy of ``df`` with offset-corrected values and populated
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

    if manual_days_only is None:
        manual_days_only = manual_dates is not None
    if manual_days_only and manual_dates is None:
        raise ValueError("`manual_dates` must be provided when `manual_days_only=True`.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    series = pd.to_numeric(data[value_col], errors="coerce").astype(float)

    target_col = value_col if inplace_col else f"{var_name}_offset_corrected"
    data[target_col] = series.copy()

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
        manual_day_set = set(parsed_manual.normalize())

    max_gap_td = pd.to_timedelta(max_gap)
    min_dur_td = pd.to_timedelta(min_duration)

    valid_series = series.loc[valid_mask]
    vals = valid_series.to_numpy(dtype=float)
    times = valid_series.index
    orig_positions = np.flatnonzero(valid_mask.to_numpy())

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
        is_manual_day = (
            (pd.Timestamp(ts).normalize() in manual_day_set)
            if manual_dates is not None
            else False
        )

        if (time_diffs[idx - 1] > max_gap_td) and not is_manual_day:
            continue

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

        long_pre_vals = vals[pre_dur_start_idx:idx]
        long_post_vals = vals[idx:post_dur_end_idx]

        local_pre_vals = vals[max(pre_dur_start_idx, idx - window) : idx]
        local_post_vals = vals[idx : min(post_dur_end_idx, idx + window)]
        tail_post_vals = vals[max(idx, post_dur_end_idx - window) : post_dur_end_idx]

        if (
            len(long_pre_vals) == 0
            or len(long_post_vals) == 0
            or len(local_pre_vals) == 0
            or len(local_post_vals) == 0
            or len(tail_post_vals) == 0
        ):
            continue

        long_pre_med = float(np.median(long_pre_vals))
        long_post_med = float(np.median(long_post_vals))
        local_pre_med = float(np.median(local_pre_vals))
        local_post_med = float(np.median(local_post_vals))
        tail_post_med = float(np.median(tail_post_vals))

        local_step = local_post_med - local_pre_med
        long_step = long_post_med - long_pre_med
        tail_step = tail_post_med - long_pre_med

        if (
            abs(local_step) <= jumptol
            or abs(long_step) <= jumptol
            or abs(tail_step) <= jumptol
            or np.sign(local_step) != np.sign(long_step)
            or np.sign(local_step) != np.sign(tail_step)
        ):
            logger.debug(
                "Rejected non-persistent shift at %s (local=%.4f, long=%.4f, tail=%.4f).",
                ts,
                local_step,
                long_step,
                tail_step,
            )
            continue

        orig_pos = orig_positions[idx]

        if manual_days_only and not is_manual_day:
            uncorrected_offset_mask.iloc[orig_pos] = True
            skipped_unexplained += 1
            logger.warning(
                "Detected persistent offset of %+.4f at %s in '%s' on non-manual day; "
                "left uncorrected (manual_days_only=True).",
                local_step,
                ts,
                value_col,
            )
            continue

        verified_offsets.append((ts, local_step, is_manual_day))

    # 3. Delegate verified offsets to `correct_step_offset`
    manual_episodes = 0
    for ts, step, is_manual_day in verified_offsets:
        ep_status = "Accepted" if is_manual_day else "Accepted with Flags"
        ep_comment = "offset (manual visit)" if is_manual_day else "offset"
        if is_manual_day:
            manual_episodes += 1

        data = correct_step_offset(
            data,
            value_col=target_col,
            offset_date=ts,
            offset=step,
            window=window,
            apply_after=apply_after,
            inplace_col=True,
            status=ep_status,
            comment=ep_comment,
        )

        # Ensure flag columns map to `var_name` when `inplace_col=False`
        if not inplace_col:
            ep_mask = data.index == ts
            data = _apply_qc_flag(
                data,
                mask=ep_mask,
                var_name=var_name,
                status=ep_status,
                comment=ep_comment,
                value_col=value_col,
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

def fix_transducer_plateaus(
    df: pd.DataFrame,
    value_col: str,
    jumptol: float = 0.2,
    min_duration: str = "2h",
    max_duration: str = "14D",
    window: int = 5,
    transition_samples: int = 1,
    method: str = "linear_drift",
    inplace_col: bool = True,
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
            both the entry edge and exit edge of the plateau. Defaults to ``0.2``.
        min_duration: Minimum elapsed duration between the entry and exit edges
            (separates multi-point plateaus from single-point spikes).
            Defaults to ``'2h'``.
        max_duration: Maximum elapsed duration between the entry and exit edges
            to classify as a temporary plateau rather than a permanent offset.
            Defaults to ``'14D'``.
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
            - ``'flag_only'``: Leave values untouched and only flag the
              interval as ``'Rejected'``.
        inplace_col: If ``True``, overwrites ``value_col`` in the returned copy
            with the repaired series. If ``False``, leaves ``value_col`` intact
            and writes repaired values to ``{var_name}_plateau_fixed``.
            Defaults to ``True``.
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
    if method not in {"linear_drift", "nan", "flag_only"}:
        raise ValueError("`method` must be one of {'linear_drift', 'nan', 'flag_only'}.")

    min_dur_td = pd.to_timedelta(min_duration)
    max_dur_td = pd.to_timedelta(max_duration)
    if min_dur_td > max_dur_td:
        raise ValueError("`min_duration` cannot exceed `max_duration`.")

    data = df.copy().sort_index()
    var_name = value_col.strip().lower()
    series = pd.to_numeric(data[value_col], errors="coerce").astype(float)

    target_col = value_col if inplace_col else f"{var_name}_plateau_fixed"
    data[target_col] = series.copy()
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
                value_col=target_col,
                start_date=ep_start,
                end_date=ep_end,
                window=window,
                inplace_col=True,
                comment="plateau",
            )
            # Ensure flag columns map to `var_name` if `inplace_col=False`
            if not inplace_col:
                ep_mask = (data.index >= ep_start) & (data.index <= ep_end)
                data = _apply_qc_flag(
                    data,
                    mask=ep_mask,
                    var_name=var_name,
                    status="Accepted with Flags",
                    comment="plateau",
                    value_col=value_col,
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
        set_rejected_nan=(method == "nan"),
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
        "manual visit disturbance (notes match)"
        if phrases is not None
        else "manual visit disturbance"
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

def correct_linear_drift(
    df: pd.DataFrame,
    value_col: str,
    start_date: Union[str, pd.Timestamp],
    end_date: Union[str, pd.Timestamp],
    window: int = 5,
    inplace_col: bool = True,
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
        inplace_col: If ``True``, overwrites ``value_col`` in the returned copy
            with the corrected series. If ``False``, leaves ``value_col`` intact
            and writes corrected values to ``{var_name}_drift_corrected``.
            Defaults to ``True``.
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

    target_col = value_col if inplace_col else f"{var_name}_drift_corrected"
    data[target_col] = series.copy()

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
    data.loc[affected_mask, target_col] -= correction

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

def correct_step_offset(
    df: pd.DataFrame,
    value_col: str,
    offset_date: Union[str, pd.Timestamp],
    offset: Optional[float] = None,
    window: int = 5,
    apply_after: bool = True,
    inplace_col: bool = True,
    status: str = "Accepted with Flags",
    comment: str = "manual offset correction",
) -> pd.DataFrame:
    """Apply a permanent datum/step offset correction at a specified timestamp.

    Snaps ``offset_date`` to the first valid observation at or after
    ``offset_date``. If ``offset`` is ``None``, computes the step magnitude as
    the difference between the post-step median (up to ``window`` valid readings
    starting at the snapped timestamp) and the pre-step median (up to ``window``
    valid readings immediately before it). Shifts readings at/after the step
    (``apply_after=True``) or before the step (``apply_after=False``) and flags
    the transition point via ``_apply_qc_flag``.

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
        inplace_col: If ``True``, overwrites ``value_col`` in the returned copy
            with the corrected series. If ``False``, leaves ``value_col`` intact
            and writes corrected values to ``{var_name}_offset_corrected``.
            Defaults to ``True``.
        status: QA/QC status recorded on the transition point. Defaults to
            ``'Accepted with Flags'``.
        comment: QA/QC comment recorded on the transition point. Defaults to
            ``'manual offset correction'``.

    Returns:
        Sorted copy of ``df`` with the step offset removed and populated
        ``{var_name}_result_status`` and ``{var_name}_result_comment`` columns.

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

    target_col = value_col if inplace_col else f"{var_name}_offset_corrected"
    data[target_col] = series.copy()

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
        data.loc[affected_mask, target_col] -= step
    else:
        affected_mask = data.index < snapped_ts
        data.loc[affected_mask, target_col] += step

    flag_mask = data.index == snapped_ts

    logger.info(
        "Applied step offset correction of %+.4f at %s in '%s' (applied %+.4f %s).",
        step,
        snapped_ts,
        value_col,
        -step if apply_after else step,
        "after" if apply_after else "before",
    )

    return _apply_qc_flag(
        data,
        mask=flag_mask,
        var_name=var_name,
        status=status,
        comment=comment,
        value_col=value_col,
    )

def flag_manual_removal(
    df: pd.DataFrame,
    dates: DateSelection,
    value_col: str = "Level",
    comment: str = "manual removal",
    status: str = "Rejected",
    nearest_tolerance: Optional[Union[str, pd.Timedelta]] = None,
) -> pd.DataFrame:
    """
    Flag specific timestamps and/or inclusive `(start, end)` date ranges as
    `"Rejected"` (default) with an audit comment of `"manual removal"`.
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
            logger.warning(
                "Post-visit '%s' after %s did not flatten within %.1f h (rate_threshold=%.2f/hr).",
                value_col,
                visit_ts,
                max_recovery_hours,
                rate_threshold,
            )
        else:
            first_flat_end = settled_candidates.index[0]
            settled_ts = max(rec_start, first_flat_end - stable_td)

            if max_baseline_dev_pct is not None:
                base_vals = source_series.loc[settled_ts : settled_ts + baseline_td].dropna()
                if not base_vals.empty:
                    baseline_med = float(base_vals.median())
                    if baseline_med > 0:
                        tail_vals = source_series.loc[rec_start:rec_end_limit]
                        pct_dev = ((tail_vals - baseline_med).abs() / baseline_med) * 100.0
                        out_of_band = pct_dev[pct_dev > max_baseline_dev_pct]
                        if not out_of_band.empty:
                            settled_ts = max(settled_ts, out_of_band.index.max())

        tail_idx = data.loc[rec_start:settled_ts].index
        valid_tail_idx = tail_idx[data.loc[tail_idx, status_col] != "Rejected"]
        recovery_mask.loc[valid_tail_idx] = True

    return _apply_qc_flag(
        data,
        mask=recovery_mask,
        var_name=var_name,
        status="Accepted with Flags",
        comment="post-visit conductivity stabilization tail",
        value_col=value_col,
    )
#################################################################
###   OLD FUNCTIONS

def drop_duplicates_with_index(
    df: pd.DataFrame,
    subset: Optional[Iterable[str]] = ['Level', 'Temperature'],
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
            all columns in the DataFrame are evaluated alongside the index.
            Defaults to None.
        keep (str or False, optional): Which duplicate record to retain:
            * 'first': Keeps the first occurrence.
            * 'last': Keeps the last occurrence.
            * False: Drops all occurrences of repeating records.
            Defaults to 'first'.
        include_index (bool, optional): Whether to include the index in the
            duplicate evaluation. Defaults to True.

    Returns:
        pd.DataFrame: Cleaned DataFrame with repeating records removed.

    Raises:
        KeyError: If any column in `subset` is not present in `df`.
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
        subset_cols = list(subset)
        missing = set(subset_cols) - set(df.columns)
        if missing:
            raise KeyError(f"Columns not found in DataFrame: {missing}")
        eval_cols = subset_cols + temp_idx_cols
    else:
        eval_cols = None 

    # 3. Drop exact duplicates
    clean_df = temp_df.drop_duplicates(subset=eval_cols, keep=keep)

    if temp_idx_cols:
        clean_df = clean_df.drop(columns=temp_idx_cols)

    dropped_count = initial_count - len(clean_df)

    if dropped_count > 0:
        logger.info(
            f"Dropped {dropped_count} identical repeating rows evaluated across "
            f"index and columns: {list(subset) if subset else 'all columns'}."
        )
    else:
        logger.info("No identical repeating records found.")

    return clean_df

def resolve_duplicate_transducer_records(
    df: pd.DataFrame,
    source_col: str = "filename",
    datetime_col: Optional[str] = None,
    round_freq: Optional[str] = "min",
    episode_gap_threshold: str = "1D",
    action: Literal["report", "flag", "drop"] = "drop",
    keep: Literal["first", "last", False] = "last",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Detects, logs, and resolves overlapping duplicate transducer records.

    Groups non-contiguous overlap periods into distinct episodes, identifies
    which loggers were involved in each episode, and resolves them based on
    deployment start dates.

    Args:
        df (pd.DataFrame): Transducer DataFrame (indexed or column).
        source_col (str, optional): Column name identifying the source file or
            logger. Defaults to 'filename'.
        datetime_col (str, optional): Name of the timestamp column. If None,
            checks index, then 'DateTime', then 'readingdate'. Defaults to None.
        round_freq (str, optional): Pandas offset alias to snap timestamps (e.g.,
            'min', '15min'). Defaults to 'min'.
        episode_gap_threshold (str, optional): Inactivity gap used to split
            overlaps into separate episodes (e.g., '1D', '12h'). Defaults to '1D'.
        action (str, optional): 'report', 'flag', or 'drop'. Defaults to 'drop'.
        keep (str or False, optional): 'last' (replacement logger), 'first'
            (outgoing logger), or False (drop all). Defaults to 'last'.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            * clean_df: Processed DataFrame.
            * summary_df: Table listing every distinct overlap episode.
    """
    data = df.copy()
    had_datetime_index = isinstance(data.index, pd.DatetimeIndex)

    # 1. Resolve timestamp series
    if datetime_col is not None:
        if datetime_col not in data.columns:
            raise KeyError(f"Column '{datetime_col}' not found in DataFrame.")
        ts_series = pd.to_datetime(data[datetime_col])
    elif had_datetime_index:
        ts_series = data.index.to_series()
    elif "DateTime" in data.columns:
        datetime_col = "DateTime"
        ts_series = pd.to_datetime(data["DateTime"])
    elif "readingdate" in data.columns:
        datetime_col = "readingdate"
        ts_series = pd.to_datetime(data["readingdate"])
    else:
        raise ValueError(
            "Could not identify datetime values. Provide `datetime_col` "
            "or ensure the DataFrame has a DatetimeIndex."
        )

    # 2. Align timestamps via rounding
    if round_freq:
        logger.info(
            f"Rounding timestamps to nearest '{round_freq}' for duplicate alignment."
        )
        ts_series = ts_series.dt.round(round_freq)

    data["_ts_temp"] = ts_series.values
    dup_mask = data["_ts_temp"].duplicated(keep=False)
    total_dup_rows = dup_mask.sum()

    summary_columns = [
        "episode",
        "overlap_start",
        "overlap_end",
        "total_rows_involved",
        "unique_timestamps",
        "sources_involved",
        "files_by_start_date",
    ]

    if total_dup_rows == 0:
        data.drop(columns=["_ts_temp"], inplace=True)
        if action == "flag":
            data["is_duplicate_timestamp"] = False
        logger.info("No duplicate timestamps detected.")
        return data, pd.DataFrame(columns=summary_columns)

    # 3. Determine overall file deployment order
    has_source = source_col in data.columns
    if has_source:
        file_start_dates = data.groupby(source_col)["_ts_temp"].min()
        data["_file_start"] = data[source_col].map(file_start_dates)
    else:
        logger.warning(
            f"Column '{source_col}' not found. Cannot determine deployment order; "
            "falling back to current row sequence."
        )
        data["_file_start"] = 0

    # 4. Cluster duplicate timestamps into distinct episodes
    dup_rows = data[dup_mask].copy()
    unique_dup_ts = dup_rows["_ts_temp"].drop_duplicates().sort_values()

    gap_delta = pd.to_timedelta(episode_gap_threshold)
    # New episode starts when the jump between duplicate timestamps exceeds threshold
    episode_ids = (unique_dup_ts.diff() > gap_delta).cumsum() + 1
    ts_to_episode = pd.Series(episode_ids.values, index=unique_dup_ts)
    dup_rows["_episode"] = dup_rows["_ts_temp"].map(ts_to_episode)

    # 5. Build multi-episode summary table
    episode_records = []
    for ep_id, group in dup_rows.groupby("_episode"):
        ep_sources = list(group[source_col].unique()) if has_source else []
        if has_source:
            ordered_files = file_start_dates.loc[ep_sources].sort_values()
            ep_file_order = [
                f"{fname} (started {start})"
                for fname, start in ordered_files.items()
            ]
        else:
            ep_file_order = []

        record = {
            "episode": ep_id,
            "overlap_start": group["_ts_temp"].min(),
            "overlap_end": group["_ts_temp"].max(),
            "total_rows_involved": len(group),
            "unique_timestamps": group["_ts_temp"].nunique(),
            "sources_involved": ep_sources,
            "files_by_start_date": ep_file_order,
        }
        episode_records.append(record)
        logger.warning(
            f"Episode {ep_id}: Overlap from {record['overlap_start']} to {record['overlap_end']} "
            f"({record['total_rows_involved']} rows, {record['unique_timestamps']} unique timestamps) "
            f"involving: {ep_sources}."
        )

    summary_df = pd.DataFrame(episode_records)

    # 6. Execute action
    if action == "flag":
        data["is_duplicate_timestamp"] = dup_mask
        data.drop(
            columns=["_ts_temp", "_file_start"], inplace=True, errors="ignore"
        )
        return data, summary_df

    elif action == "drop":
        # Sort so older logger is first, replacement logger is last
        data = data.sort_values(
            by=["_ts_temp", "_file_start"], ascending=[True, True]
        )
        data = data.drop_duplicates(subset=["_ts_temp"], keep=keep)

        rows_dropped = (
            total_dup_rows - len(unique_dup_ts)
            if keep in ("first", "last")
            else total_dup_rows
        )
        data.drop(
            columns=["_ts_temp", "_file_start"], inplace=True, errors="ignore"
        )

        if had_datetime_index:
            data = data.sort_index()
        elif datetime_col:
            data = data.sort_values(by=datetime_col)

        logger.info(
            f"Dropped {rows_dropped} rows across {len(summary_df)} overlap episode(s) using keep='{keep}'."
        )
        return data, summary_df

    data.drop(
        columns=["_ts_temp", "_file_start"], inplace=True, errors="ignore"
    )
    return data, summary_df



def jump_matching(old_data, new_data, old_value='measuredlevel', new_value="Level"):
    '''Finds value to correct major jumps between old dataset and new dataset by finding the most 
    recent old_value in the old_data and the oldest new_value in the new_data and returning
    the difference between the two values. This is essentially a specific case of jumpfix, where
    we are only trying to fix a jump where two separate records will meet'''
    old_value = old_data.loc[old_data.index.max(), old_value]
    new_value = new_data.loc[new_data.index.max(), new_value]
    add_value = (old_value-new_value).round(3)
    return(add_value)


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

def linear_drift_correction(df: pd.DataFrame, 
                            column: str, 
                            start_date: pd.Timestamp, 
                            end_date: pd.Timestamp,
                            subtract: bool):
    """
    Correct a linear drift in a DataFrame column between two dates by calculating the offset
    between the start date and the previous day, and the end date and the next day and then
    correcting the value of the given column using a linear function.

    Parameters:
        df (pd.DataFrame): DataFrame with a DatetimeIndex.
        column (str): Column name to apply the correction to; data must be numeric.
        start_date (pd.Timestamp): Start of the affected section.
        end_date (pd.Timestamp): End of the affected section (inclusive).

    Returns:
        pd.DataFrame: A new DataFrame with the correction applied to the specified column.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")

    # Copy to avoid modifying the original
    corrected_df = df.copy()
    ts = corrected_df[column]

    # Ensure dates are in the index
    if start_date not in ts.index or end_date not in ts.index:
        raise ValueError("Start and end dates must be in the time series index.")
    
    try:
        before_start = ts.index[ts.index.get_loc(start_date) - 1]
        after_end = ts.index[ts.index.get_loc(end_date) + 1]
    except IndexError:
        raise IndexError("Start or end date is at the edge of the series; can't compare with neighbors.")

    # Calculate offsets
    offset_start = ts.loc[start_date] - ts.loc[before_start]
    offset_end = ts.loc[end_date] - ts.loc[after_end]

    # Create correction vector
    affected_range = ts.loc[start_date:end_date]
    n_points = len(affected_range)
    correction = np.linspace(offset_start, offset_end, n_points)

    # Apply correction
    if subtract == True:
        corrected_df.loc[start_date:end_date, column] -= correction
    else:
        corrected_df.loc[start_date:end_date, column] += correction

    return corrected_df

def drop_reading_after_pumping(manual_data, transducer_data, hours_to_drop, phrases=["pump", "plung"]):
    '''
    manual_data: should be data pulled from database with index set on reading date and notes field
    transducer_data: should be data from combined transducers; does not need to be cleaned but index on timestamp
    hours_to_drop: number of records after the pumping that should be dropped (2 would equal the two readings after pumping)
    phrases: phrases to search for notes to identify pumping events
    '''
    pattern = "|".join(phrases)
    pump_dates = list(manual_data.index[manual_data['notes'].str.contains(pattern, case=False, na=False)].round('h'))
    if len(pump_dates)>0:
        hours_to_drop = hours_to_drop
        after_pump_dates = []
        # Loop over each timestamp and create new timestamps for 1 to x hours later
        for ts in pump_dates:
            # Add 1 to x hours to the timestamp and append to the list
            new_timestamps = [ts + pd.Timedelta(hours=i) for i in range(1, hours_to_drop + 1)]
            after_pump_dates.extend([ts.round('h') for ts in new_timestamps])
        new_transducer_data = transducer_data[~transducer_data.index.isin(after_pump_dates)]
        logging.info(f"Dropping {len(transducer_data) - len(new_transducer_data)} records total due to pumping")
        return(new_transducer_data)
    else:
        print("No pumping recorded")
        return(transducer_data)

def detect_sectional_offsets_indexed(
    df1, df2, value_col1, value_col2,
    freq='h', max_lag=24, window_size='7D'
):
    """
    Evaluates time offsets between two time series data frames ((datetime-indexed) in
    rolling sections. Returns the best lag with the best offset for each time window.

    Parameters:
    - df1, df2: DataFrames with datetime index.
    - value_col1: name of the column with numerical values to compare for df1
    - value__col2: name of the column with numerical values to compare for df2
    - freq: resampling frequency (e.g., 'h' for hourly).
    - max_lag: maximum lag (in units of freq) to test.
    - window_size: time window for sectional comparison (e.g., '7D' or '12H').

    Returns:
    - DataFrame with lag information per window.
    """

    # Resample both series to ensure regular intervals
    s1 = df1[value_col1].resample(freq).mean()
    s2 = df2[value_col2].resample(freq).mean()

    # Align both series to ensure same timestamps
    s1, s2 = s1.align(s2, join='inner')
    s1 = s1.ffill()
    s2 = s2.ffill()

    # Create window start times
    window_starts = pd.date_range(s1.index.min(), s1.index.max(), freq=window_size)
    results = []

    for start in window_starts:
        end = start + pd.to_timedelta(window_size)
        seg1 = s1[start:end]
        seg2 = s2[start:end]

        if len(seg1) < max_lag * 2 or len(seg2) < max_lag * 2:
            continue  # Skip short or empty windows

        lags = np.arange(-max_lag, max_lag + 1)
        correlations = [seg1.corr(seg2.shift(lag)) for lag in lags]

        if all(pd.isna(correlations)):
            continue

        best_lag = lags[np.nanargmax(correlations)]
        best_corr = np.nanmax(correlations)

        results.append({
            'window_start': start,
            'best_lag': best_lag,
            'correlation': best_corr
        })

    result_df = pd.DataFrame(results)

    return result_df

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

# from loader

def jumpfix(
    df: pd.DataFrame, meas: str, threshold: float = 0.005, return_jump: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Removes jumps or jolts in time series data where offset is lasting.

    Args:
        df: DataFrame to manipulate. Must have datetime index.
        meas: Name of field with jolts to correct
        threshold: Size of jolt to search for
        return_jump: If True, returns tuple of (corrected_data, jumps)

    Returns:
        If return_jump is False:
            DataFrame with corrected data
        If return_jump is True:
            Tuple of (corrected_DataFrame, jumps_DataFrame)

    Example:
        >>> dates = pd.date_range('2024-01-01', periods=5)
        >>> df = pd.DataFrame({
        ...     'level': [10, 10.1, 15.1, 15.2, 15.3]
        ... }, index=dates)
        >>> corrected = jumpfix(df, 'level', threshold=1)
        >>> corrected['level'].tolist()
        [10.0, 10.1, 10.1, 10.2, 10.3]

    Notes:
        - The function detects sudden changes (jumps) in the data that exceed
          the threshold value
        - Each jump is corrected by subtracting the cumulative jump amount
          from all subsequent values
        - The original time ordering is preserved
        - NaN values are preserved in their original positions
    """
    # Input validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if meas not in df.columns:
        raise ValueError(f"Column '{meas}' not found in DataFrame")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be DatetimeIndex")

    # Create copy and ensure it's sorted
    df_temp = df.copy(deep=True).sort_index()
    df1 = df_temp[~df_temp.index.duplicated(keep='first')]
    if df1.shape[0] != df_temp.shape[0]:
        print(f'Dropped {df_temp.shape[0]-df1.shape[0]} records')


    # Calculate differences between consecutive values
    df1["delta"] = df1[meas].diff()

    # Find jumps exceeding threshold
    jump_mask = df1["delta"].abs() > threshold
    jumps = df1[jump_mask].copy()

    if len(jumps) == 0:
        if return_jump:
            return df1, pd.DataFrame()
        return df1

    # Calculate cumulative sum of jumps
    jumps["cumul"] = jumps["delta"].cumsum()

    # Initialize new values column
    df1["newVal"] = df1[meas].copy()

    # Apply corrections
    for idx in range(len(jumps.index)):
        jump_time = jumps.index[idx]
        jump_amount = jumps["cumul"].iloc[
            idx
        ]  # Using iloc instead of [] for position access

        # Create mask for all timestamps after the jump
        mask = df1.index >= jump_time

        # Apply correction
        df1.loc[mask, "newVal"] = df1.loc[mask, meas] - jump_amount

    # Update original measurement column
    df1[meas] = df1["newVal"]

    # Clean up temporary columns
    df1 = df1.drop(columns=["delta", "newVal"])

    if return_jump:
        # Clean up jumps DataFrame
        jumps = jumps.drop(columns=["newVal"])
        jumps = jumps.rename(columns={"delta": "jump_size"})
        return df1, jumps

    return df1

def detect_jumps(
        df: pd.DataFrame, meas : str = 'Level', threshold: float = 0.1) -> pd.DataFrame:
    """
    Detect jumps in time series data without applying corrections.

    Args:
        df: DataFrame with time series data
        meas: Name of measurement column
        threshold: Size of jump to detect

    Returns:
        DataFrame containing only the detected jumps with their properties
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if meas not in df.columns:
        raise ValueError(f"Column '{meas}' not found in DataFrame")

    # Calculate differences
    diffs = df[meas].diff()

    # Find jumps
    jumps = df[abs(diffs) > threshold].copy()
    jumps["jump_size"] = diffs[abs(diffs) > threshold]
    jumps["cumulative_effect"] = jumps["jump_size"].cumsum()
    jumps = jumps[[meas, 'jump_size', 'cumulative_effect']]

    return jumps
