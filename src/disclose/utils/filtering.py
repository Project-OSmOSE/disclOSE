"""Functions used to load, filter and reshape lists of OSEkit ``Detection``."""

from __future__ import annotations

import bisect
import csv
import datetime
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
import pytz
from osekit.config import TIMESTAMP_FORMAT_AUDIO_FILE
from osekit.core.detection import (
    Detection,
    DetectionMetaData,
    FrequencyBounds,
    DetectorInfo,
)
from osekit.utils.timestamp import strptime_from_text
from pandas import (
    DataFrame,
    Index,
    Timedelta,
    Timestamp,
    read_csv,
    to_datetime,
)

from disclose.utils.core import build_time_vector, get_count

if TYPE_CHECKING:
    from pathlib import Path

    from disclose.dataclass.detection_config import DetectionConfig


def find_delimiter(file: Path) -> str:
    """Find the proper delimiter for a csv file."""
    allowed_delimiters = {",", ";", "\t", "|"}
    try:
        with file.open("r", encoding="utf-8") as f:
            # Read first few lines to detect delimiter
            sample = f.read(4096)

            if not sample.strip():
                msg = f"Could not determine delimiter for '{file}': file is empty"
                raise ValueError(msg)

            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(sample)

            if dialect.delimiter not in allowed_delimiters:
                msg = (
                    f"Could not determine delimiter for '{file}': "
                    f"unsupported delimiter '{dialect.delimiter}'"
                )
                raise ValueError(msg)

            return dialect.delimiter

    except csv.Error as e:
        msg = f"Could not determine delimiter for '{file}': {e}"
        raise ValueError(msg) from e


def filter_by_type(
    detections: list[Detection],
    type: str | None = None,
) -> list[Detection]:
    """Return detections filtered based on specified type."""
    if not type:
        return detections
    elif type in {"WEAK", "BOX"}:
        return [d for d in detections if d.type == type]
    else:
        msg = f"Unsupported type '{type}'"
        raise ValueError(msg)


def filter_by_time(
    detections: list[Detection],
    begin: Timestamp | None,
    end: Timestamp | None,
) -> list[Detection]:
    """Return detections within provided time range."""
    if begin is not None:
        detections = [d for d in detections if d.begin >= begin]

    if end is not None:
        detections = [d for d in detections if d.begin <= end]

    return detections


def filter_by_freq(
    detections: list[Detection],
    f_min: int | None,
    f_max: int | None,
) -> list[Detection]:
    """Return detections within provided frequency range."""

    if f_min is not None:
        detections = [d for d in detections if d.frequency_bounds.min >= f_min]

    if f_max is not None:
        detections = [d for d in detections if d.frequency_bounds.max <= f_max]

    return detections


def filter_by_annotator(
    detections: list[Detection],
    annotator: str | list[str] | None,
) -> list[Detection]:
    """Return detections based on annotator selection."""
    if annotator is None:
        return detections

    list_annotators = get_annotators(detections)

    if isinstance(annotator, str):
        ensure_in_list(annotator, list_annotators, "annotator")
        return [d for d in detections if d.detector_info.name == annotator]

    invalid = [a for a in annotator if a not in list_annotators]
    ensure_no_invalid(invalid, "annotators")

    return [d for d in detections if d.detector_info.name in annotator]


def filter_by_label(
    detections: list[Detection],
    label: str | list[str] | None,
) -> list[Detection]:
    """Return detections based on label selection."""

    if label is None:
        return detections

    list_labels = get_labels(detections)

    if isinstance(label, str):
        ensure_in_list(label, list_labels, "label")
        return [d for d in detections if d.label == label]

    invalid = [lbl for lbl in label if lbl not in list_labels]
    ensure_no_invalid(invalid, "labels")

    return [d for d in detections if d.label in label]


def filter_by_confidence(
    detections: list[Detection],
    confidence: float | None,
) -> list[Detection]:
    """Return detections whose normalized confidence is at least ``confidence``.

    Parameters
    ----------
    detections : list[Detection]
        Input detections.
    confidence : float | None
        Minimum normalized confidence threshold (inclusive, in [0, 1]).
        ``None`` (or ``0``) disables filtering.

    Returns
    -------
    list[Detection]
        Detections with ``confidence_indicator.level / maximum_level >= confidence``.
        Returns a shallow copy of the input when filtering is disabled.
    """
    if confidence is None or confidence == 0:
        return list(detections)

    if not 0 < confidence <= 1:
        msg = f"`confidence` must be between 0 and 1, got {confidence}."
        raise ValueError(msg)

    filtered: list[Detection] = []
    for d in detections:
        indicator = d.confidence_indicator
        if indicator is None or not indicator.maximum_level:
            continue

        conf = indicator.level / indicator.maximum_level
        if not 0 <= conf <= 1:
            msg = f"confidence must be between 0 and 1, got {conf}."
            raise ValueError(msg)

        if conf >= confidence:
            filtered.append(d)

    return filtered


def drop_legacy_if_new_exists(df: DataFrame, legacy: str, new: str) -> DataFrame:
    if legacy in df.columns and new in df.columns:
        df = df.drop(columns=legacy)
    return df


def update_legacy_dataframe(file: Path, rows: int | None = None) -> DataFrame:
    """Read and normalize an APLOSE CSV file.

    Legacy frequency, annotation, score, and box-type columns are renamed to
    their current equivalents, duplicate rows are removed, and rows without a
    label are dropped.
    """
    delimiter = find_delimiter(file)

    df = read_csv(
        filepath_or_buffer=file,
        sep=delimiter,
        parse_dates=["start_datetime", "end_datetime"],
        nrows=rows,
    )

    # Handle legacy columns
    if "is_box" in df.columns and "type" not in df.columns:
        df["is_box"] = df["is_box"].map({0: "WEAK", 1: "BOX"})

    df = drop_legacy_if_new_exists(df, legacy="is_box", new="type")
    df = drop_legacy_if_new_exists(df, legacy="min_frequency", new="start_frequency")
    df = drop_legacy_if_new_exists(df, legacy="max_frequency", new="end_frequency")

    df = df.rename(
        columns={
            "start_frequency": "min_frequency",
            "end_frequency": "max_frequency",
            "annotation": "label",
            "is_box": "type",
            "score": "confidence",
        },
    )

    return (
        df
        .drop_duplicates()
        .dropna(subset=["label"])
        .sort_values(by=["start_datetime", "end_datetime"])
        .reset_index(drop=True)
    )


def drop_duplicates(
    detections: list[Detection], subset: str | list[str]
) -> list[Detection]:
    """Return unique ``Detection`` list based on provided subset(s)."""
    subset = [subset] if isinstance(subset, str) else subset
    unique: dict[tuple, Detection] = {}
    for d in detections:
        key = tuple(getattr(d, attr) for attr in subset)
        unique.setdefault(key, d)
    return list(unique.values())


def get_annotators(detections: list[Detection]) -> str | list[str]:
    """Return the sorted annotator name(s)."""
    if not detections:
        return None
    annotators = sorted(set([d.detector_info.name for d in detections]))
    return annotators if len(annotators) > 1 else annotators[0]


def get_labels(detections: list[Detection]) -> str | list[str]:
    """Return the sorted annotator name(s)."""
    if not detections:
        return None
    labels = sorted(set([d.label for d in detections]))
    return labels if len(labels) > 1 else labels[0]


def get_max_freq(detections: list[Detection]) -> float | None:
    """Return the maximum ``max_frequency`` value."""
    if not detections:
        return None
    return max(d.frequency_bounds.max for d in detections)


def get_max_duration(detections: list[Detection]) -> Timedelta | None:
    """Return the longest duration of ``detections``."""
    if not detections:
        return None
    return max(d.duration for d in detections)


def get_dataset(detections: list[Detection]) -> str | list[str] | None:
    """Return the sorted dataset name(s), or ``None`` when ``detections`` is empty."""
    if not detections:
        return None
    datasets = sorted(set([d.metadata.project for d in detections]))
    return datasets if len(datasets) > 1 else datasets[0]


def get_canonical_tz(tz: datetime.tzinfo) -> pytz.tzinfo.BaseTzInfo:
    """Convert a timezone object to its canonical pytz representation.

    This function ensures compatibility between different timezone implementations
    (pytz, zoneinfo) by converting them to pytz timezone objects.

    Parameters
    ----------
    tz : datetime.tzinfo
        Timezone object (can be pytz timezone or ZoneInfo).

    Returns
    -------
    pytz.tzinfo.BaseTzInfo
        Canonical pytz timezone object.

    """
    if isinstance(tz, datetime.timezone):
        if tz == datetime.UTC:
            return pytz.utc
        offset_minutes = int(tz.utcoffset(None).total_seconds() / 60)
        return pytz.FixedOffset(offset_minutes)
    if hasattr(tz, "zone") and tz.zone:
        return pytz.timezone(tz.zone)
    if hasattr(tz, "key"):
        return pytz.timezone(tz.key)
    msg = f"Unknown timezone: {tz}"
    raise TypeError(msg)


def get_timezone(
    detections: list[Detection],
) -> pytz.tzinfo.BaseTzInfo | list[pytz.tzinfo.BaseTzInfo]:
    """Return timezone(s) from Detection list.

    Parameters
    ----------
    detections: list[Detection]
        ``Detection`` list.

    Returns
    -------
    pytz.tzinfo.BaseTzInfo | list[pytz.tzinfo.BaseTzInfo]
        The single canonical timezone if there is one, otherwise a list of
        canonical timezones found in the detections.

    """
    timezones = {get_canonical_tz(d.begin.tzinfo) for d in detections}

    if len(timezones) == 1:
        return next(iter(timezones))
    return list(timezones)


def check_timestamp(
    detections: list[Detection], timestamp_audio: list[Timestamp] | None
) -> None:
    """Check that audio-start timestamps are provided and match the row count.

    Parameters
    ----------
    detections: list[Detection]
        ``Detections`` list.
    timestamp_audio: list[Timestamp] | None
        Audio-file start timestamp corresponding to each detection row.

    Raises
    ------
    ValueError
        If timestamps are ``None`` or their count differs from the number of rows.

    """
    if timestamp_audio is None:
        msg = "`timestamp_wav` is empty"
        raise ValueError(msg)
    if len(timestamp_audio) != len(detections):
        msg = "`timestamp_audio` is not the same length as `detections`"
        raise ValueError(msg)


def _to_naive_utc_ns(ts_list):
    idx = to_datetime(Index(ts_list), utc=True)
    return idx.tz_localize(None).values


def _build_filename_vector(
    time_vector: list[Timestamp],
    ts_detect_beg: list[Timestamp],
    timestamp_audio: list[Timestamp],
    filenames: list[str],
) -> list[str]:
    """Build the filename vector for each time bin."""
    time_arr = _to_naive_utc_ns(time_vector)
    detect_beg_arr = _to_naive_utc_ns(ts_detect_beg)
    audio_arr = _to_naive_utc_ns(timestamp_audio)
    filenames_arr = np.asarray(filenames)

    idx = np.searchsorted(detect_beg_arr, time_arr, side="left")

    n = len(detect_beg_arr)
    idx_clipped = np.clip(idx, 0, n - 1)

    use_idx = audio_arr[idx_clipped] <= time_arr
    chosen = np.where(use_idx, idx_clipped, idx_clipped - 1)

    chosen = np.where(idx == 0, 0, chosen)
    chosen = np.where(idx == n, n - 1, chosen)

    return filenames_arr[chosen].tolist()


def _build_detection_vector(
    time_vector: list[Timestamp],
    ts_detect_beg: list[Timestamp],
    ts_detect_end: list[Timestamp],
) -> list[int]:
    """Build a binary detection vector indicating presence in each time bin."""
    detect_vec = [0] * len(time_vector)

    for start, end in zip(ts_detect_beg, ts_detect_end, strict=False):
        idx = bisect.bisect_left(time_vector, start)
        idx = idx if start in time_vector else max(0, idx - 1)

        while idx < len(time_vector) and time_vector[idx] < end:
            detect_vec[idx] = 1
            idx += 1

    return detect_vec


def _create_result_detections(
    file_vector: list[str],
    start_datetime: list[Timestamp],
    timebin_new: Timedelta,
    max_freq: float,
    dataset: str,
    label: str,
    annotator: str,
) -> list[Detection]:
    """Create the resulting detections for one annotator-label combination."""
    detections: list[Detection] = []
    for f, beg in zip(file_vector, start_datetime):
        detections.append(
            Detection(
                begin=beg,
                end=beg + timebin_new,
                frequency_bounds=FrequencyBounds(0, max_freq),
                metadata=DetectionMetaData(project=dataset, filename=f),
                label=label,
                detector_info=DetectorInfo(name=annotator),
                detection_type="WEAK",
            )
        )
    return detections


def _normalize_timezones(detections: list[Detection]) -> list[Detection]:
    """Convert all timestamps to UTC if multiple timezones are present."""
    if isinstance(get_timezone(detections), list):
        for d in detections:
            d.begin = d.begin.tz_convert("UTC")
            d.end = d.end.tz_convert("UTC")

    return detections


def _process_detection_combination(
    detections: list[Detection],
    annotator: str,
    label: str,
    timebin_new: Timedelta,
    timestamp_audio: list[Timestamp],
    max_freq: float,
    dataset: str,
) -> list[Detection] | None:
    """Process detections for one annotator-label-dataset combination."""
    detections_subset = [
        d
        for d in detections
        if (d.detector_info.name == annotator)
        & (d.label == label)
        & (d.metadata.project == dataset)
    ]

    if not detections_subset:
        return detections_subset

    # Create a time vector
    time_vector = build_time_vector(detections_subset, timebin_new)

    # Extract detection data
    ts_detect_beg = [d.begin for d in detections_subset]
    ts_detect_end = [d.end for d in detections_subset]
    filenames = [d.metadata.filename for d in detections_subset]

    # Build vectors
    filename_vector = _build_filename_vector(
        time_vector,
        ts_detect_beg,
        timestamp_audio,
        filenames,
    )
    detect_vec = _build_detection_vector(time_vector, ts_detect_beg, ts_detect_end)

    # Filter to only detected time bins
    start_datetime = [
        time_vector[i] for i, detected in enumerate(detect_vec) if detected
    ]
    file_vector = [
        filename_vector[i] for i, detected in enumerate(detect_vec) if detected
    ]

    if not start_datetime:
        return None

    return _create_result_detections(
        file_vector,
        start_datetime,
        timebin_new,
        max_freq,
        dataset,
        label,
        annotator,
    )


def reshape_timebin(
    detections: list[Detection],
    timebin_new: Timedelta | None,
    timestamp_audio: list[Timestamp],
) -> list[Detection]:
    """Reshape detections according to a new time bin.

    Parameters
    ----------
    detections: list[Detection]
       ``Detection`` list.
    timebin_new: Timedelta
        The size of the new time bin.
    timestamp_audio: list[Timestamp]
        A list of Timestamp objects corresponding to the start of each wav
         that corresponds to a detection

    Returns
    -------
    list[Detection]
        The reshaped detections.

    """
    if not detections:
        return detections

    if not timebin_new:
        return detections

    check_timestamp(detections, timestamp_audio)

    # Extract metadata
    annotators = get_annotators(detections)
    labels = get_labels(detections)
    max_freq = get_max_freq(detections)
    dataset = get_dataset(detections)

    # Normalize timezones if needed
    detections = _normalize_timezones(detections)

    # Process each annotator-label-dataset combination
    annotators = [annotators] if isinstance(annotators, str) else annotators
    labels = [labels] if isinstance(labels, str) else labels
    dataset = [dataset] if isinstance(dataset, str) else dataset

    results = []
    for ds in dataset:
        for ant in annotators:
            for lbl in labels:
                result = _process_detection_combination(
                    detections,
                    ant,
                    lbl,
                    timebin_new,
                    timestamp_audio,
                    max_freq,
                    ds,
                )
                if result is not None:
                    results.append(result)

    detections = [d for result in results for d in result]
    return sorted(detections, key=lambda d: (d.begin, d.label, d.detector_info.name))


def parse_timestamp(values: list[str], datetime_template: str) -> list[Timestamp]:
    """Parse text timestamps.

    Parameters
    ----------
    values : list[str]
        Text containing timestamps (e.g. filenames).
    datetime_template : str
        strptime-like template used to parse each value.

    Returns
    -------
    list[Timestamp]
        Parsed timestamps.

    """
    parsed = []
    for value in values:
        try:
            parsed.append(
                strptime_from_text(value, datetime_template=datetime_template)
            )
        except Exception:
            raise ValueError(
                f"Failed to parse {value!r} with template {datetime_template!r}"
            ) from None
    return sorted(parsed)


def get_filename_timestamps(
    detections: list[Detection], date_parser: str
) -> list[Timestamp]:
    """Parse audio-file start timestamps from each detection's filename.

    Parameters
    ----------
    detections: list[Detection]
        Detections instance.
    date_parser: str
        Format string used to parse timestamps from the filenames.

    Returns
    -------
    list[Timestamp]
        Sorted audio-file start times, localized to the detections'
        timezone when the parsed values are naive.

    """
    tz = get_timezone(detections)
    timestamps = parse_timestamp(
        values=[d.metadata.filename for d in detections], datetime_template=date_parser
    )

    if all(t.tz is None for t in timestamps):
        timestamps = [t.tz_localize(tz) for t in timestamps]

    return timestamps


def ensure_in_list(value: str, candidates: list[str], label: str) -> None:
    """Raise ``ValueError`` if ``value`` is not in ``candidates``."""
    if value not in candidates:
        msg = f"'{value}' not present in {label}, upload aborted"
        raise ValueError(msg)


def ensure_no_invalid(invalid: list[str], label: str) -> None:
    """Raise ``ValueError`` if ``invalid`` contains any values."""
    if invalid:
        msg = f"'{invalid}' not present in {label}, upload aborted"
        raise ValueError(msg)


def load_detections(config: DetectionConfig) -> list[Detection]:
    """Load and filter an APLOSE-formatted detection file.

    Parameters
    ----------
    config : DetectionConfig
        Data configuration for loading and filtering detections.

    Returns
    -------
    list[Detection]
        Detections matching the selected filters.

    """
    detections = Detection.from_csv(config.detection_file)

    if not detections:
        return detections

    if config.type == "WEAK":
        detections = filter_by_type(detections, "WEAK")
    detections = filter_by_time(detections, config.start_datetime, config.end_datetime)
    detections = filter_by_annotator(detections, annotator=config.annotator)
    detections = filter_by_label(detections, label=config.label)
    detections = filter_by_freq(detections, config.min_frequency, config.max_frequency)
    detections = filter_by_confidence(detections, config.confidence)
    filename_ts = get_filename_timestamps(detections, config.filename_format)
    detections = reshape_timebin(
        detections=detections,
        timebin_new=config.timebin_new,
        timestamp_audio=filename_ts,
    )

    return detections


def add_weak_detection(
    detections: list[Detection],
    datetime_format: str = TIMESTAMP_FORMAT_AUDIO_FILE,
    max_time: Timedelta | None = None,
    max_freq: float | None = None,
) -> list[Detection]:
    """Add one weak detection per file/label/annotator to a ``Detection`` list.

    The input list is not modified. Weak detections are added for file/label
    pairs that already have at least one detection in the input.

    Parameters
    ----------
    detections: list[Detection]
        ``Detection`` list.
    datetime_format: str
        A string corresponding to the datetime format in the audio filenames
    max_time: Timedelta
        Size of the weak detections
    max_freq: float
        Height of the weak detections

    Returns
    -------
    list[Detection]
        The original detections plus the generated weak detections.

    """
    det = detections.copy()
    annotators = get_annotators(det)
    annotators = [annotators] if isinstance(annotators, str) else annotators
    labels = get_labels(det)
    labels = [labels] if isinstance(labels, str) else labels
    dataset_id = get_dataset(det)
    tz = get_timezone(det)

    if not max_freq:
        max_freq = get_max_freq(det)
    if not max_time:
        max_time = get_max_duration(det)

    for ant in annotators:
        for lbl in labels:
            filtered_det = [
                d for d in det if (d.label == lbl and d.detector_info.name == ant)
            ]
            filenames = set(d.metadata.filename for d in filtered_det)
            for f in filenames:
                test = [
                    d.type
                    for d in filtered_det
                    if (d.metadata.filename == f and d.label == lbl)
                ]
                if len(test) > 0:
                    start_datetime = strptime_from_text(
                        text=f,
                        datetime_template=datetime_format,
                    )

                    if not start_datetime.tz:
                        start_datetime = tz.localize(start_datetime)

                    end_datetime = start_datetime + max_time

                    det.append(
                        Detection(
                            begin=start_datetime,
                            end=end_datetime,
                            frequency_bounds=FrequencyBounds(0, max_freq),
                            metadata=DetectionMetaData(project=dataset_id, filename=f),
                            label=lbl,
                            detector_info=DetectorInfo(name=ant),
                            detection_type="WEAK",
                        )
                    )

    return sorted(det, key=lambda d: (d.begin, d.label, d.detector_info.name))


def intersection_or_union(
    detections: list[Detection],
    user_sel: str,
    effort: Any | None = None,
) -> list[Detection]:
    """Select time bins detected by all annotators or by at least one.

    At least two annotators are required for every selection. ``user_sel`` may
    be ``"intersection"``, ``"union"``, or ``"all"``; ``"all"`` returns the
    input unchanged after the annotator check.

    Parameters
    ----------
    detections: list[Detection]
        APLOSE-formatted detections from multiple annotators.
    user_sel: str
        Selection to apply: ``"intersection"``, ``"union"``, or ``"all"``.
    effort: Any | None
        Optional recording effort used to restrict the compared time bins.

    Returns
    -------
    list[Detection]
        Selected detections. For intersection/union, annotator, label, and
        dataset values identify the combined selection.

    Raises
    ------
    ValueError
        If fewer than two annotators are present or ``user_sel`` is unsupported.
    """
    annotators = get_annotators(detections)
    annotators = [annotators] if isinstance(annotators, str) else annotators
    if annotators is None or len(annotators) <= 1:
        msg = "Not enough annotators detected"
        raise ValueError(msg)

    datasets = get_dataset(detections)
    labels = get_labels(detections)
    end_frequency = get_max_freq(detections)

    annotators = [annotators] if isinstance(annotators, str) else annotators
    datasets = [datasets] if isinstance(datasets, str) else datasets
    labels = [labels] if isinstance(labels, str) else labels

    if user_sel == "all":
        return detections

    if user_sel not in {"intersection", "union"}:
        msg = "'user_sel' must be either 'intersection' or 'union'"
        raise ValueError(msg)

    timebin = get_max_duration(detections)

    df_count = get_count(
        detections=detections,
        bin_size=timebin,
        effort=effort,
    )

    if user_sel == "intersection":
        # Keep only time bins where ALL annotators detected something
        annotator_name = " ∩ ".join(annotators)
        dataset_name = " ∩ ".join(datasets)
        label_name = " ∩ ".join(labels)
        mask = (df_count > 0).all(axis=1)
    else:
        # Keep only time bins where AT LEAST ONE annotator detected something
        annotator_name = " ∪ ".join(annotators)  # ruff: ignore[ambiguous-unicode-character-string]
        dataset_name = " ∪ ".join(datasets)  # ruff: ignore[ambiguous-unicode-character-string]
        label_name = " ∪ ".join(labels)  # ruff: ignore[ambiguous-unicode-character-string]
        mask = (df_count > 0).any(axis=1)

    # Get the selected timestamps
    selected_times = df_count.index[mask]

    # Filter original detections to rows whose start_time falls in selected_times
    result = [d for d in detections if d.begin in selected_times]

    # Drop duplicates keeping one row per timebin
    # (copied so that the input detections are left untouched)
    result = deepcopy(drop_duplicates(result, "begin"))

    for d in result:
        d.detector_info.name = annotator_name
        d.frequency_bounds.max = end_frequency
        d.label = label_name
        d.metadata.project = dataset_name

    return result
