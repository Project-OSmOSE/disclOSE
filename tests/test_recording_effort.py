import json
from pathlib import Path

import pytest
from pandas import DataFrame, IntervalIndex, Timedelta, Timestamp, read_csv, to_datetime

from disclose.dataclass.detection_config import DetectionConfig
from disclose.dataclass.recording_effort import RecordingEffort


def test_recording_period_with_gaps(
    sample_csv_result: Path,
    recording_planning_csv: Path,
) -> None:
    """RecordingPeriod correctly represents long gaps with no recording effort.

    The planning contains two recording blocks separated by ~3 weeks with no
    recording at all. Weekly aggregation must reflect:
    - weeks with full effort,
    - weeks with partial effort,
    - weeks with zero effort.
    """
    dict_test = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S_%f%z",
        "recording_file": recording_planning_csv,
    }
    config = DetectionConfig(**dict_test)
    histo_x_bin_size = Timedelta("7D")

    recording_period = RecordingEffort.from_config(
        config=config,
        bin_size=histo_x_bin_size,
    )

    counts = recording_period.counts
    origin = config.timebin_origin
    nb_timebin_origin_per_histo_x_bin_size = int(histo_x_bin_size / origin)

    # Computes effective recording intervals from recording planning csv
    df_planning = read_csv(
        recording_planning_csv,
        parse_dates=[
            "start_recording",
            "end_recording",
            "start_deployment",
            "end_deployment",
        ],
    )
    for col in [
        "start_recording",
        "end_recording",
        "start_deployment",
        "end_deployment",
    ]:
        df_planning[col] = to_datetime(df_planning[col], utc=True)

    df_planning["start"] = df_planning[["start_recording", "start_deployment"]].max(
        axis=1,
    )
    df_planning["end"] = df_planning[["end_recording", "end_deployment"]].min(axis=1)

    planning = df_planning.loc[df_planning["start"] < df_planning["end"]]

    # Structural checks
    assert not counts.empty
    assert isinstance(counts.index, IntervalIndex)
    assert counts.min() >= 0
    assert counts.max() <= nb_timebin_origin_per_histo_x_bin_size

    # Find overlap (number of timebin_origin) within each effective recording period
    for interval in counts.index:
        bin_start = interval.left
        bin_end = interval.right

        # Compute overlap with all recording intervals
        overlap_start = planning["start"].clip(lower=bin_start, upper=bin_end)
        overlap_end = planning["end"].clip(lower=bin_start, upper=bin_end)

        overlap = (overlap_end - overlap_start).clip(lower=Timedelta(0))
        expected_minutes = int(overlap.sum() / config.timebin_origin)

        assert counts.loc[interval] == expected_minutes, (
            f"Mismatch for bin {interval}: "
            f"expected {expected_minutes}, got {counts.loc[interval]}"
        )


def test_recording_effort_includes_zero_effort_deployment_edges(
    sample_csv_result: Path,
    tmp_path: Path,
) -> None:
    recording_file = tmp_path / "recording.csv"
    DataFrame([
        {
            "start_recording": "2025-01-01 02:00:00",
            "end_recording": "2025-01-01 06:00:00",
            "start_deployment": "2025-01-01 00:00:00",
            "end_deployment": "2025-01-01 08:00:00",
        },
    ]).to_csv(recording_file, index=False)
    config = DetectionConfig(
        detection_file=sample_csv_result,
        recording_file=recording_file,
        timebin_origin=Timedelta("1h"),
    )

    counts = RecordingEffort.from_config(
        config=config,
        bin_size=Timedelta("1h"),
    ).counts

    assert counts.tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0]


def test_no_recording_file_provided(
    sample_csv_result: DataFrame,
    recording_planning_csv: DataFrame,
) -> None:
    dict_test = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "recording_file": None,
    }
    config = DetectionConfig(**dict_test)

    with pytest.raises(ValueError, match=r"No recording file provided."):
        RecordingEffort.from_config(config=config, bin_size=Timedelta("1h"))


def test_no_recording_wrong_file(
    sample_csv_result: DataFrame,
    recording_planning_csv: DataFrame,
) -> None:
    dict_test = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "recording_file": Path("fake_file.csv"),
    }
    config = DetectionConfig(**dict_test)

    with pytest.raises(FileNotFoundError, match=r"File not found"):
        RecordingEffort.from_config(config=config, bin_size=Timedelta("1h"))


def test_from_json(tmp_path: Path):
    json_file = tmp_path / "recordings.json"

    data = [
        {
            "deployment_date": "2025-01-01T00:00:00Z",
            "recovery_date": "2025-01-02T00:00:00Z",
            "channel_configurations": [
                {
                    "record_start_date": "2025-01-01T00:00:00Z",
                    "record_end_date": "2025-01-01T01:00:00Z",
                },
            ],
        },
    ]

    json_file.write_text(json.dumps(data))
    df = RecordingEffort.from_json(json_file)

    expected = DataFrame([
        {
            "start_recording": "2025-01-01T00:00:00Z",
            "end_recording": "2025-01-01T01:00:00Z",
            "start_deployment": "2025-01-01T00:00:00Z",
            "end_deployment": "2025-01-02T00:00:00Z",
        },
    ])

    assert df.equals(expected)


def test_recording_period_from_csv_empty(
    sample_csv_result: Path,
    tmp_path: Path,
) -> None:
    empty_file = tmp_path / "recordings.csv"
    data = DataFrame(
        [],
        columns=[
            "start_recording",
            "end_recording",
            "start_deployment",
            "end_deployment",
        ],
    )
    data.to_csv(empty_file, index=False)

    with pytest.raises(ValueError, match=r"CSV is empty."):
        RecordingEffort.from_csv(empty_file)


def test_recording_period_from_csv_missing_column(
    sample_csv_result: Path,
    tmp_path: Path,
) -> None:
    missing_col_file = tmp_path / "recordings.csv"
    data = DataFrame(
        data=[
            [
                Timestamp("2025-01-01T00:00:00+0000"),
                Timestamp("2026-01-01T00:00:00+0000"),
            ],
        ],
        columns=["start_recording", "end_recording"],
    )
    data.to_csv(missing_col_file, index=False)

    with pytest.raises(ValueError, match=r"Missing column provided"):
        RecordingEffort.from_csv(missing_col_file)


def test_recording_from_config_empty_file(
    tmp_path: Path,
    sample_csv_result: DataFrame,
    recording_planning_csv: DataFrame,
) -> None:
    empty_file = tmp_path / "recordings.csv"
    data = DataFrame(
        [],
        columns=[
            "start_recording",
            "end_recording",
            "start_deployment",
            "end_deployment",
        ],
    )
    data.to_csv(empty_file, index=False)
    dict_test = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "recording_file": empty_file,
    }
    config = DetectionConfig(**dict_test)

    with pytest.raises(ValueError, match=r"CSV is empty."):
        RecordingEffort.from_config(config=config, bin_size=Timedelta("1h"))
