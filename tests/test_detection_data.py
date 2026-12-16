import logging
import re
from contextlib import nullcontext
from copy import copy
from dataclasses import fields
from pathlib import Path
from typing import ContextManager

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pytest
import pytz
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.ticker import MultipleLocator
from osekit.core.detection import Detection
from pandas import DataFrame, Timedelta, Timestamp
from pandas.tseries import frequencies

from disclose.dataclass.detection_config import DetectionConfig
from disclose.dataclass.detection_data import (
    DetectionData,
    PlotAccessor,
    _get_locator_from_offset,
)
from disclose.utils.filtering import get_timezone


def test_empty_DataAplose() -> None:
    data = DetectionData()
    assert data.detections == list()
    assert data.annotator is None
    assert data.label is None
    assert data.dataset is None
    assert data.start_datetime is None
    assert data.end_datetime is None
    assert data.lat is None
    assert data.lon is None


def test_data_aplose_str(sample_detections: list[Detection]) -> None:
    obj = DetectionData(sample_detections)

    expected = (
        f"start_datetime: {obj.start_datetime}\n"
        f"end_datetime: {obj.end_datetime}\n"
        f"annotator: {obj.annotator}\n"
        f"label: {obj.label}\n"
        f"dataset: {obj.dataset}"
    )
    assert str(obj) == expected
    assert repr(obj) == str(obj)


def test_data_aplose_init(sample_detections: list[Detection]) -> None:
    data = DetectionData(sample_detections)
    assert isinstance(data.detections, list) and all(
        isinstance(d, Detection) for d in data.detections
    )
    assert sorted(data.annotator) == ["ann1", "ann2", "ann3", "ann4", "ann5", "ann6"]
    assert sorted(data.label) == ["lbl1", "lbl2", "lbl3"]
    assert data.dataset == "sample_dataset"
    assert data.start_datetime == min(d.begin for d in sample_detections)
    assert data.end_datetime == max(d.end for d in sample_detections)


def test_config_inference_preserves_explicit_values(
    sample_detections: list[Detection],
) -> None:
    explicit = {
        "annotator": "selected_annotator",
        "label": "selected_label",
        "min_frequency": 100,
        "max_frequency": 20_000,
        "type": "BOX",
        "timebin_origin": Timedelta("2s"),
    }

    config = DetectionConfig(**explicit)
    default_config = DetectionConfig()

    data = DetectionData(sample_detections, config=config)

    for f in fields(DetectionConfig):  # dataclasses.fields
        if f.name in explicit:
            assert getattr(data.config, f.name) == explicit[f.name], f.name
        else:
            assert getattr(data.config, f.name) == getattr(default_config, f.name), (
                f.name
            )


@pytest.mark.parametrize(
    ("value", "expected_msg"),
    [
        pytest.param((48.39, -4.49), None, id="valid"),
        pytest.param((0.0, 0.0), None, id="valid_zero"),
        pytest.param(
            [48.39, -4.49],
            re.escape("Coordinates must be a tuple of two floats: (lat, lon)."),
            id="invalid_list",
        ),
        pytest.param(
            (48.39,),
            re.escape("Coordinates must be a tuple of two floats: (lat, lon)."),
            id="invalid_missing_lon",
        ),
        pytest.param(
            (48, 5, 6),
            re.escape("Coordinates must be a tuple of two floats: (lat, lon)."),
            id="invalid_long_tuple",
        ),
    ],
)
def test_coordinates_setter(value: tuple, expected_msg: str | None) -> None:
    obj = DetectionData()
    if expected_msg is None:
        obj.coordinates = value
        assert (obj.lat, obj.lon) == value
    else:
        with pytest.raises(ValueError, match=expected_msg):
            obj.coordinates = value


def test_filter_df_single_pair(
    sample_detection_data: DetectionData, sample_detections: list[Detection]
) -> None:
    filtered_detection_data = sample_detection_data.filter(
        annotator="ann1", label="lbl1"
    )
    assert filtered_detection_data.label == "lbl1"
    assert filtered_detection_data.annotator == "ann1"
    expected = [
        d
        for d in sample_detections
        if (d.label == "lbl1" and d.detector_info.name == "ann1")
    ]
    assert all(x == y for x, y in zip(filtered_detection_data.detections, expected))


def test_change_tz(sample_detection_data: DetectionData) -> None:
    new_tz = "Etc/GMT-7"
    sample_detection_data.change_tz(new_tz)
    start_dt = [d.begin for d in sample_detection_data.detections]
    end_dt = [d.end for d in sample_detection_data.detections]
    assert all(ts.tz.key == new_tz for ts in start_dt), (
        f"The detection start timestamps have to be in {new_tz} timezone"
    )
    assert all(ts.tz.key == new_tz for ts in end_dt), (
        f"The detection end timestamps have to be in {new_tz} timezone"
    )
    assert sample_detection_data.start_datetime.tz.key == new_tz, (
        f"The begin value of the DataAplose has to be in {new_tz} timezone"
    )
    assert sample_detection_data.end_datetime.tz.key == new_tz, (
        f"The end value of the DataAplose has to be in {new_tz} timezone"
    )


def test_filter_multiple_pairs(sample_detection_data: DetectionData) -> None:
    filtered_data = sample_detection_data.filter(
        annotator=["ann1", "ann2"], label=["lbl1", "lbl2"]
    )
    assert filtered_data.label == ["lbl1", "lbl2"]
    assert filtered_data.annotator == ["ann1", "ann2"]


def test_set_ax_uses_2hour_locator(sample_detection_data: DetectionData) -> None:
    _, ax = plt.subplots()
    tick_freq = frequencies.to_offset("2h")

    ax = sample_detection_data.plot.set_ax(
        ax=ax,
        x_ticks_res=tick_freq,
        date_format="%y-%m-%d",
    )

    locator = ax.xaxis.get_major_locator()
    assert isinstance(locator, mdates.HourLocator)
    assert locator._get_interval() == 2  # ruff: ignore[magic-value-comparison]


def test_set_ax_percentage_uses_full_histogram_bin_size(
    sample_detection_data: DetectionData,
) -> None:
    for d in sample_detection_data.detections:
        d.end = d.begin + Timedelta("1h")

    _, ax = plt.subplots()

    sample_detection_data.plot.histogram(
        ax=ax,
        annotator="ann1",
        label=["lbl1", "lbl2"],
        bin_size=Timedelta("1D"),
    )
    sample_detection_data.plot.set_ax(
        ax,
        percentage=True,
    )

    formatter = ax.yaxis.get_major_formatter()

    assert formatter(12, None) == "50%"
    assert formatter(24, None) == "100%"
    assert ax.get_ylabel() == "Detections (1h) (%)"
    plt.close(ax.figure)


def test_set_ax_percentage_requires_histogram(
    sample_detection_data: DetectionData,
) -> None:
    _, ax = plt.subplots()

    with pytest.raises(
        ValueError,
        match="Y-axis options require a histogram already plotted on `ax`.",
    ):
        sample_detection_data.plot.set_ax(ax, percentage=True)

    plt.close(ax.figure)


@pytest.mark.parametrize(
    ("option", "value"),
    [("y_upper_limit", 10), ("y_ticks_res", 5)],
)
def test_set_ax_y_axis_options_require_histogram(
    sample_detection_data: DetectionData,
    option: str,
    value: float,
) -> None:
    _, ax = plt.subplots()

    with pytest.raises(
        ValueError,
        match="Y-axis options require a histogram already plotted on `ax`.",
    ):
        sample_detection_data.plot.set_ax(ax, **{option: value})

    plt.close(ax.figure)


def test_set_ax_y_upper_limit(sample_detection_data: DetectionData) -> None:
    _, ax = plt.subplots()

    sample_detection_data.plot.histogram(
        ax=ax,
        annotator="ann1",
        label="lbl1",
        bin_size=Timedelta("1D"),
    )
    sample_detection_data.plot.set_ax(ax, y_upper_limit=10)

    assert ax.get_ylim()[1] == 10
    plt.close(ax.figure)


def test_set_ax_y_ticks_res(sample_detection_data: DetectionData) -> None:
    _, ax = plt.subplots()

    sample_detection_data.plot.histogram(
        ax=ax,
        annotator="ann1",
        label="lbl1",
        bin_size=Timedelta("1D"),
    )
    sample_detection_data.plot.set_ax(ax, y_ticks_res=5)

    locator = ax.yaxis.get_major_locator()
    assert isinstance(locator, MultipleLocator)
    assert locator.tick_values(0, 20).tolist() == [-5, 0, 5, 10, 15, 20, 25]
    plt.close(ax.figure)


def test_set_ax_percentage_y_ticks_res(sample_detection_data: DetectionData) -> None:
    for d in sample_detection_data.detections:
        d.end = d.begin + Timedelta("1h")

    _, ax = plt.subplots()

    sample_detection_data.plot.histogram(
        ax=ax,
        annotator="ann1",
        label=["lbl1", "lbl2"],
        bin_size=Timedelta("1D"),
    )
    sample_detection_data.plot.set_ax(ax, percentage=True, y_ticks_res=25)

    locator = ax.yaxis.get_major_locator()
    assert isinstance(locator, MultipleLocator)
    assert locator.tick_values(0, 24).tolist() == [-6, 0, 6, 12, 18, 24, 30]
    assert ax.yaxis.get_major_formatter()(6, None) == "25%"
    plt.close(ax.figure)


@pytest.mark.parametrize("y_ticks_res", [0, -1])
def test_set_ax_rejects_invalid_y_ticks_res(
    sample_detection_data: DetectionData,
    y_ticks_res: float,
) -> None:
    _, ax = plt.subplots()

    with pytest.raises(ValueError, match="y_ticks_res"):
        sample_detection_data.plot.set_ax(ax, y_ticks_res=y_ticks_res)

    plt.close(ax.figure)


def test_set_ax_percentage_y_upper_limit(sample_detection_data: DetectionData) -> None:
    for d in sample_detection_data.detections:
        d.end = d.begin + Timedelta("1h")

    _, ax = plt.subplots()

    sample_detection_data.plot.histogram(
        ax=ax,
        annotator="ann1",
        label=["lbl1", "lbl2"],
        bin_size=Timedelta("1D"),
    )
    sample_detection_data.plot.set_ax(ax, percentage=True, y_upper_limit=50)

    assert ax.get_ylim()[1] == 12
    formatter = ax.yaxis.get_major_formatter()
    assert formatter(12, None) == "50%"
    plt.close(ax.figure)


@pytest.mark.parametrize(
    ("percentage", "y_upper_limit"),
    [(False, 0), (False, -1), (True, 0), (True, -1), (True, 101)],
)
def test_set_ax_rejects_invalid_y_upper_limit(
    sample_detection_data: DetectionData,
    percentage: bool,
    y_upper_limit: float,
) -> None:
    _, ax = plt.subplots()

    with pytest.raises(ValueError, match="y_upper_limit"):
        sample_detection_data.plot.set_ax(
            ax,
            percentage=percentage,
            y_upper_limit=y_upper_limit,
        )

    plt.close(ax.figure)


def test_histo(sample_csv_result: DataFrame, recording_planning_csv: DataFrame) -> None:
    dict_test = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "recording_file": recording_planning_csv,
    }
    data = DetectionData.from_dict(dict_test)
    _, ax = plt.subplots()
    tick_freq = frequencies.to_offset("12h")
    ax = data.plot.set_ax(
        ax=ax,
        x_ticks_res=tick_freq,
        date_format="%y-%m-%d",
    )
    data.plot.histogram(
        ax=ax,
        annotator="ann1",
        label="lbl1",
        bin_size=Timedelta("12h"),
    )
    data.plot.feature(ax=ax, effort=True, bin_size=Timedelta("12h"))


def test_histo_no_recording_file_provided(
    sample_csv_result: DataFrame,
    recording_planning_csv: DataFrame,
) -> None:
    dict_test = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "recording_file": None,
    }
    data = DetectionData.from_dict(dict_test)
    _, ax = plt.subplots()
    bin_size = Timedelta("1h")
    tick_freq = frequencies.to_offset("2h")
    ax = data.plot.set_ax(
        ax=ax,
        x_ticks_res=tick_freq,
        date_format="%y-%m-%d",
    )
    with pytest.raises(ValueError, match=r"No recording file provided."):
        data.plot.feature(ax=ax, effort=True, bin_size=bin_size)


def test_histo_no_recording_fake_file_provided(
    sample_csv_result: DataFrame,
    recording_planning_csv: DataFrame,
) -> None:
    dict_test = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "recording_file": Path("fake_file.csv"),
    }
    data = DetectionData.from_dict(dict_test)
    _, ax = plt.subplots()
    bin_size = Timedelta("1h")
    tick_freq = frequencies.to_offset("2h")
    ax = data.plot.set_ax(
        ax=ax,
        x_ticks_res=tick_freq,
        date_format="%y-%m-%d",
    )
    with pytest.raises(FileNotFoundError, match=r"File not found"):
        data.plot.feature(ax=ax, effort=True, bin_size=bin_size)


def test_heatmap_wrong_bin(sample_detection_data: DetectionData) -> None:
    _, ax = plt.subplots()
    with pytest.raises(
        ValueError,
        match=r"`bin_size` must be >= 24h for heatmap mode.",
    ):
        sample_detection_data.plot.heatmap(
            ax=ax,
            annotator="ann1",
            label="lbl1",
            bin_size=frequencies.to_offset("10s"),
        )


def test_plot_histogram_missing_bin_size(
    monkeypatch, sample_detections: list[Detection]
) -> None:
    obj = DetectionData(sample_detections)

    monkeypatch.setattr(
        "disclose.dataclass.detection_data.histo",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "disclose.dataclass.detection_data.get_count",
        lambda *args, **kwargs: None,
    )

    _, ax = plt.subplots()

    with pytest.raises(
        TypeError,
        match=r"missing 1 required positional argument: 'bin_size'",
    ):
        obj.plot.histogram(
            ax=ax,
            annotator="ann1",
            label="lbl1",
        )


def test_plot_agreement_missing_bin_size(
    sample_detections: list[Detection],
) -> None:
    obj = DetectionData(sample_detections)

    _, ax = plt.subplots()

    with pytest.raises(ValueError, match=r"'bin_size' missing for agreement plot."):
        obj.plot.agreement(
            ax=ax,
            annotator="ann1",
            label="lbl1",
            bin_size=None,
        )


def test_plot_agreement(sample_detections: list[Detection]) -> None:
    data = DetectionData(sample_detections)
    _, ax = plt.subplots()
    data.plot.agreement(
        ax=ax,
        annotator=["ann1", "ann2"],
        label="lbl1",
        bin_size=Timedelta("10s"),
    )


def test_set_ax(sample_detections: list[Detection]) -> None:
    data = DetectionData(sample_detections)
    _, ax = plt.subplots()
    ax = data.plot.set_ax(ax, Timedelta("7h"), "%Y-%m-%d")
    locator = ax.xaxis.get_major_locator()
    assert isinstance(locator, mdates.HourLocator)


def test_from_dict(
    sample_dict: dict,
    sample_detections: list[Detection],
) -> None:
    det_from_dict = DetectionData.from_dict(sample_dict).detections
    det_expected = [
        d
        for d in sample_detections
        if (d.label == "ann1" and d.detector_info.name == "lbl1")
    ]
    assert all(x == y for x, y in zip(det_from_dict, det_expected))


def test_from_dict_concat(sample_dict: dict) -> None:
    data_expected = DetectionData.from_dict(sample_dict)
    start = data_expected.start_datetime
    end = data_expected.end_datetime
    median_time = start + (end - start) / 2
    config = [
        {
            "detection_file": sample_dict["detection_file"],
            "end_datetime": median_time,
            "filename_format": sample_dict["filename_format"],
            "annotator": sample_dict["annotator"],
            "label": sample_dict["label"],
        },
        {
            "detection_file": sample_dict["detection_file"],
            "start_datetime": median_time,
            "filename_format": sample_dict["filename_format"],
            "annotator": sample_dict["annotator"],
            "label": sample_dict["label"],
        },
    ]
    data_concat = DetectionData.from_dict(config, merge=True)

    assert all(x == y for x, y in zip(data_concat.detections, data_expected.detections))
    assert repr(data_expected) == repr(data_concat)


def test_from_dict_no_concat(
    sample_dict: dict, sample_detections: list[Detection]
) -> None:
    data_expected = DetectionData.from_dict(sample_dict)
    start = data_expected.start_datetime
    end = data_expected.end_datetime
    median_time = start + (end - start) / 2
    config = [
        {
            "detection_file": sample_dict["detection_file"],
            "end_datetime": median_time,
            "filename_format": sample_dict["filename_format"],
            "annotator": sample_dict["annotator"],
            "label": sample_dict["label"],
        },
        {
            "detection_file": sample_dict["detection_file"],
            "start_datetime": median_time,
            "filename_format": sample_dict["filename_format"],
            "annotator": sample_dict["annotator"],
            "label": sample_dict["label"],
        },
    ]
    data_concat = DetectionData.from_dict(config, merge=False)

    assert isinstance(data_concat, list)
    assert len(data_concat) == len(config)
    assert [isinstance(data, DetectionData) for data in data_concat]


def test_concatenate(sample_dict: Path, sample_detections: list[Detection]) -> None:
    half = len(sample_detections) // 2
    data1 = DetectionData(sample_detections[:half])
    data2 = DetectionData(sample_detections[half:])

    data_concat = DetectionData.merge([data1, data2])
    expected = DetectionData(sample_detections)

    attrs = [
        name
        for name in dir(expected)
        if not name.startswith("_") and not callable(getattr(expected, name))
    ]

    for attr in attrs:
        got = getattr(data_concat, attr)
        exp = getattr(expected, attr)
        assert got == exp, f"Mismatch in {attr}"


def test_concatenate_change_tz(sample_detections: list[Detection], caplog) -> None:
    half = len(sample_detections) // 2
    data1 = DetectionData(sample_detections[:half])
    data1.change_tz(pytz.timezone("Etc/GMT-7"))
    data2 = DetectionData(sample_detections[half:])

    with caplog.at_level(logging.INFO):
        data_concat = DetectionData.merge([data1, data2])

    assert get_timezone(data_concat.detections) == pytz.utc
    assert (
        "Several timezones found in DataFrame, all timestamps are converted to UTC."
        in caplog.text
    )


# %% overview


def test_data_aplose_overview(sample_detection_data: DetectionData) -> None:
    expected = (
        DataFrame(
            {
                "annotator": ["ann1", "ann2", "ann3", "ann4", "ann5", "ann6"],
                "lbl1": [7, 7, 0, 0, 14, 2],
                "lbl2": [17, 15, 14, 11, 11, 7],
                "lbl3": [0, 0, 0, 0, 2, 0],
            },
        )
        .set_index("annotator")
        .T
    )
    actual = sample_detection_data.overview(sample_detection_data.annotator)

    assert expected.equals(actual)


# %% detection_perf


def test_detection_perf_multiple_timebins(sample_detections: list[Detection]) -> None:
    obj = DetectionData(sample_detections)

    with pytest.raises(ValueError, match="Multiple time bins detected"):
        obj.detection_perf(
            annotator=("ann1", "ann2"),
            label=("lbl1", "lbl2"),
        )


def test_detection_perf(sample_csv_result: Path, recording_planning_csv: Path) -> None:
    config = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "timebin_new": Timedelta("10min"),
        "recording_file": recording_planning_csv,
    }

    obj = DetectionData.from_dict(config=config)

    obj.detection_perf(
        annotator=("ann1", "ann2"),
        label=("lbl1", "lbl2"),
    )


# %% Reshape


@pytest.mark.parametrize(
    ("begin", "end", "expected"),
    [
        pytest.param(
            Timestamp("2025-01-26T06:20:09.999+00:00"),
            None,
            nullcontext(),
            id="new_begin_after_original_end",
        ),
        pytest.param(
            None,
            Timestamp("2025-01-25T06:20:00.001+00:00"),
            nullcontext(),
            id="new_end_before_original_begin",
        ),
        pytest.param(
            Timestamp("2024-12-31"),
            Timestamp("2024-01-01"),
            pytest.raises(
                ValueError,
                match=r"Begin timestamp is not anterior than end timestamp.",
            ),
            id="begin_after_end_inverted_range",
        ),
        pytest.param(
            Timestamp("2050-01-01", tz="UTC"),
            Timestamp("2050-12-31", tz="UTC"),
            nullcontext(),
            id="tz_aware_future_range_no_data",
        ),
        pytest.param(
            Timestamp("1990-01-01", tz="America/New_York"),
            Timestamp("1990-12-31", tz="America/New_York"),
            nullcontext(),
            id="tz_aware_past_range_no_data",
        ),
    ],
)
def test_reshape_errors(
    sample_detection_data: DetectionData,
    begin: Timestamp | None,
    end: Timestamp | None,
    expected: ContextManager[Exception],
) -> None:
    """Test that reshape function handles error cases appropriately."""
    with expected:
        sample_detection_data.reshape(begin, end)


@pytest.mark.parametrize(
    ("begin", "end", "should_filter"),
    [
        pytest.param(
            None,
            None,
            False,
            id="no_timestamps_provided",
        ),
        pytest.param(
            Timestamp("1990-01-01", tz="UTC"),
            None,
            True,
            id="tz_aware_begin_only",
        ),
        pytest.param(
            None,
            Timestamp("2050-12-31", tz="UTC"),
            True,
            id="tz_aware_end_only",
        ),
        pytest.param(
            Timestamp("2025-01-24", tz="Europe/Paris"),
            Timestamp("2025-01-27", tz="Europe/Paris"),
            True,
            id="tz_aware_both_timestamps",
        ),
        pytest.param(
            Timestamp("1990-01-01"),
            None,
            True,
            id="tz_naive_begin_only",
        ),
        pytest.param(
            None,
            Timestamp("2050-12-31"),
            True,
            id="tz_naive_end_only",
        ),
        pytest.param(
            Timestamp("1990-01-01"),
            Timestamp("2050-12-31"),
            True,
            id="tz_naive_both_timestamps",
        ),
        pytest.param(
            Timestamp("1990-01-01", tz="Europe/Paris"),
            Timestamp("2050-12-31", tz="America/New_York"),
            True,
            id="tz_aware_different_timezone",
        ),
        pytest.param(
            Timestamp("2025-01-26T00:00:00.000+00:00"),
            Timestamp("2025-01-26T10:00:00.000+00:00"),
            True,
            id="narrowing_detections",
        ),
    ],
)
def test_reshape_valid_cases(
    sample_detection_data: DetectionData,
    begin: Timestamp | None,
    end: Timestamp | None,
    should_filter: bool,
) -> None:
    """Test that reshape handles valid timestamp cases appropriately."""
    reshaped = copy(sample_detection_data)
    reshaped.reshape(start_datetime=begin, end_datetime=end)

    original_tz = get_timezone(sample_detection_data.detections)

    # Check timestamps were updated
    if begin is not None:
        if begin.tz is None:
            begin = begin.tz_localize(original_tz)
        assert reshaped.start_datetime != sample_detection_data.start_datetime
        assert reshaped.start_datetime == begin

    if end is not None:
        if end.tz is None:
            end = end.tz_localize(original_tz)
        assert reshaped.end_datetime != sample_detection_data.end_datetime
        assert reshaped.end_datetime == end

    # Check timezone was applied for tz-naive timestamps
    assert reshaped.start_datetime.tz is not None
    assert reshaped.end_datetime.tz is not None

    # Check filtering behavior
    if should_filter:
        assert all(d.begin >= reshaped.start_datetime for d in reshaped.detections)
        assert all(d.end <= reshaped.end_datetime for d in reshaped.detections)


# %%


def test_get_locator_from_offset(monkeypatch) -> None:
    class FakeSecond:
        def __init__(self, interval) -> None:
            self.interval = interval

    class FakeMinute:
        def __init__(self, interval) -> None:
            self.interval = interval

    monkeypatch.setattr(mdates, "SecondLocator", FakeSecond)
    monkeypatch.setattr(mdates, "MinuteLocator", FakeMinute)

    @pytest.mark.parametrize(
        "offset, expected, interval",
        [
            (5, FakeSecond, 5),
            (Timedelta("45s"), FakeSecond, 45),
            (Timedelta("120s"), FakeMinute, 2),
        ],
    )
    def check_valid(offset, expected, interval):
        loc = _get_locator_from_offset(offset)
        assert isinstance(loc, expected)
        assert loc.interval == interval

    for offset, expected, interval in [
        (5, FakeSecond, 5),
        (Timedelta("45s"), FakeSecond, 45),
        (Timedelta("120s"), FakeMinute, 2),
    ]:
        loc = _get_locator_from_offset(offset)
        assert isinstance(loc, expected)
        assert loc.interval == interval


def test_get_locator_from_offset_unsupported() -> None:
    with pytest.raises(ValueError, match="Unsupported offset type"):
        _get_locator_from_offset(3.14)


# %% polar


@pytest.mark.parametrize(
    ("features", "message"),
    [
        pytest.param({"season": True}, "Latitude must be provided.", id="season"),
        pytest.param(
            {"rise_set": True}, "Coordinates must be provided.", id="rise_set"
        ),
    ],
)
def test_feature_requires_coordinates(
    sample_detections: list[Detection],
    features: dict[str, bool],
    message: str,
) -> None:
    data = DetectionData(sample_detections)
    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError, match=message):
            data.plot.feature(ax=ax, **features)
    finally:
        plt.close(fig)


def test_polar_plot(sample_csv_result: Path, polar_ax: Axes) -> None:
    config = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "timebin_new": Timedelta(seconds=60),
    }

    obj = DetectionData.from_dict(config=config)
    obj.coordinates = (0, 0)

    obj.plot.polar(
        annotator="ann1",
        label="lbl1",
        ax=polar_ax,
    )
    initial_patch_count = len(polar_ax.patches)
    obj.plot.feature(ax=polar_ax, rise_set=True)
    assert len(polar_ax.patches) > initial_patch_count

    with pytest.raises(ValueError, match="not supported on polar plots"):
        obj.plot.feature(ax=polar_ax, season=True)


# %% scatter


def test_scatter_plot(sample_csv_result: Path, recording_planning_csv: Path) -> None:
    config = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "timebin_new": Timedelta("1D"),
        "recording_file": recording_planning_csv,
    }

    obj = DetectionData.from_dict(config=config)
    obj.coordinates = (0, 0)
    _, ax = plt.subplots()

    obj.plot.scatter(
        annotator="ann1",
        label="lbl1",
        ax=ax,
    )
    assert len(ax.lines) == 0
    assert not isinstance(ax.xaxis.get_major_formatter(), mdates.DateFormatter)

    obj.plot.set_ax(ax, x_ticks_res=Timedelta("12h"), date_format="%b %y")
    assert isinstance(ax.xaxis.get_major_formatter(), mdates.DateFormatter)

    obj.plot.feature(
        ax=ax,
        rise_set=True,
        effort=True,
    )
    assert len(ax.lines) == 2


# %% timeline


def test_timeline_plot(sample_csv_result: Path) -> None:
    config = {
        "detection_file": sample_csv_result,
        "filename_format": "%Y_%m_%d_%H_%M_%S",
        "timebin_new": Timedelta(seconds=60),
    }

    obj = DetectionData.from_dict(config=config)
    obj.coordinates = (0, 0)
    _, ax = plt.subplots()

    obj.plot.timeline(
        annotator="ann1",
        label="lbl1",
        ax=ax,
    )
    obj.plot.feature(ax=ax, season=True)


# %% __post_init__ / _localize


def test_localize_keeps_aware_timestamp(sample_detections: list[Detection]) -> None:
    data = DetectionData(sample_detections)
    aware = Timestamp("2025-01-01 00:00:00", tz="Etc/GMT-7")
    assert data._localize(aware) == aware


def test_localize_uses_data_timezone(sample_detections: list[Detection]) -> None:
    data = DetectionData(sample_detections)
    data.change_tz(pytz.timezone("Etc/GMT-7"))
    localized = data._localize(Timestamp("2025-01-01 00:00:00"))
    assert localized == Timestamp("2025-01-01 00:00:00", tz="Etc/GMT-7")


def test_localize_several_timezones(
    sample_detections: list[Detection], monkeypatch
) -> None:
    data = DetectionData(sample_detections)
    monkeypatch.setattr(
        "disclose.dataclass.detection_data.get_timezone",
        lambda _: [pytz.utc, pytz.timezone("Etc/GMT-7")],
    )

    with pytest.raises(TypeError, match="several timezones"):
        data._localize(Timestamp("2025-01-01 00:00:00"))


def test_reshape_naive_bounds_with_several_timezones(
    sample_detections: list[Detection],
    monkeypatch,
) -> None:
    data = DetectionData(sample_detections)
    monkeypatch.setattr(
        "disclose.dataclass.detection_data.get_timezone",
        lambda _: [pytz.utc, pytz.timezone("Etc/GMT-7")],
    )

    with pytest.raises(TypeError, match="several timezones"):
        data.reshape(start_datetime=Timestamp("2025-01-25 06:20:00"))


# %% merge / copy / reshape / filter


@pytest.mark.parametrize(
    ("coordinates", "expected"),
    [
        pytest.param([(48.39, -4.49), None], (48.39, -4.49), id="only_one_has_some"),
        pytest.param(
            [(48.39, -4.49), (48.39, -4.49)],
            (48.39, -4.49),
            id="all_agree",
        ),
        pytest.param([(48.39, -4.49), (43.0, 5.0)], (None, None), id="conflict"),
        pytest.param([None, None], (None, None), id="none_set"),
    ],
)
def test_merge_coordinates(
    sample_detections: list[Detection],
    coordinates: list[tuple[float, float] | None],
    expected: tuple[float | None, float | None],
) -> None:
    half = len(sample_detections) // 2
    data1 = DetectionData(sample_detections[:half])
    data2 = DetectionData(sample_detections[half:])
    for data, coord in zip((data1, data2), coordinates, strict=True):
        if coord is not None:
            data.coordinates = coord

    merged = DetectionData.merge([data1, data2])

    assert merged.coordinates == expected


def test_merge_empty_list() -> None:
    with pytest.raises(ValueError, match="No ``DetectionData`` instance to merge."):
        DetectionData.merge([])


def test_copy_is_independent(sample_detection_data: DetectionData) -> None:
    sample_detection_data.coordinates = (48.39, -4.49)
    sample_detection_data.reshape(
        start_datetime=Timestamp("2025-01-25 06:20:00", tz="UTC"),
        end_datetime=Timestamp("2025-01-25 06:40:00", tz="UTC"),
    )

    clone = sample_detection_data.copy()

    assert clone is not sample_detection_data
    assert clone.detections is not sample_detection_data.detections
    assert all(
        x == y for x, y in zip(clone.detections, sample_detection_data.detections)
    )
    assert clone.config is not sample_detection_data.config
    assert clone.coordinates == (48.39, -4.49)
    assert clone.start_datetime == sample_detection_data.start_datetime
    assert clone.end_datetime == sample_detection_data.end_datetime

    clone.detections[0].label = "changed"
    clone.change_tz("Etc/GMT-7")

    assert "changed" not in set([d.label for d in sample_detection_data.detections])
    assert get_timezone(sample_detection_data.detections) == pytz.utc


def test_reshape_empty_dataframe_is_noop() -> None:
    data = DetectionData()

    result = data.reshape(
        start_datetime=Timestamp("2025-01-01", tz="UTC"),
        end_datetime=Timestamp("2025-01-02", tz="UTC"),
    )

    assert result is data
    assert data.detections == []
    assert data.start_datetime is None
    assert data.end_datetime is None


def test_reshape_without_bounds_is_noop(sample_detection_data: DetectionData) -> None:
    result = sample_detection_data.reshape()
    assert result is sample_detection_data
    assert all(
        x == y for x, y in zip(sample_detection_data.detections, result.detections)
    )


def test_filter_returns_independent_filtered_instance(
    sample_detection_data: DetectionData,
) -> None:
    sample_detection_data.coordinates = (48.39, -4.49)
    filtered = sample_detection_data.filter("ann1", "lbl1")
    assert filtered is not sample_detection_data
    assert filtered.annotator == "ann1"
    assert filtered.label == "lbl1"
    assert filtered.coordinates == (48.39, -4.49)
    assert filtered.config == sample_detection_data.config


def test_filter_unknown_annotator(sample_detection_data: DetectionData) -> None:
    empty_detections = sample_detection_data.filter("nobody", "lbl1")
    assert empty_detections.detections == []


# %% PlotAccessor


@pytest.mark.parametrize("kind", ["histogram", "polar", "heatmap"])
def test_plot_call_dispatches_to_method(
    sample_detection_data: DetectionData,
    monkeypatch,
    kind: str,
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        type(sample_detection_data.plot),
        kind,
        lambda self, *args, **kwargs: calls.append((args, kwargs)) or "result",
    )

    result = sample_detection_data.plot(kind, "ann1", "lbl1", bin_size=Timedelta("1D"))

    assert result == "result"
    assert calls == [(("ann1", "lbl1"), {"bin_size": Timedelta("1D")})]


def test_plot_call_unknown_kind(sample_detection_data: DetectionData) -> None:
    with pytest.raises(ValueError, match="Unknown plot kind 'pie'"):
        sample_detection_data.plot("pie")


def test_get_ax_returns_provided_axes(ax: Axes) -> None:
    assert PlotAccessor._get_ax(ax) is ax


def test_get_ax_creates_axes() -> None:
    created = PlotAccessor._get_ax()
    assert isinstance(created, Axes)
    assert created.name == "rectilinear"
    plt.close("all")


def test_get_ax_creates_polar_axes() -> None:
    created = PlotAccessor._get_ax(polar=True)
    assert created.name == "polar"
    plt.close("all")


@pytest.mark.parametrize(
    "coordinates",
    [
        pytest.param((None, None), id="none_none"),
        pytest.param((48.39, None), id="lat_only"),
        pytest.param((None, -4.49), id="lon_only"),
    ],
)
def test_coordinates_required_but_missing(
    sample_detection_data: DetectionData,
    coordinates: tuple[float | None, float | None],
) -> None:
    sample_detection_data.lat, sample_detection_data.lon = coordinates
    with pytest.raises(ValueError, match="Coordinates are required"):
        sample_detection_data.plot._coordinates(None, required=True)


def test_coordinates_not_required_returns_unset(
    sample_detection_data: DetectionData,
) -> None:
    assert sample_detection_data.plot._coordinates(None, required=False) == (
        None,
        None,
    )


def test_coordinates_override_takes_precedence(
    sample_detection_data: DetectionData,
) -> None:
    sample_detection_data.coordinates = (48.39, -4.49)
    assert sample_detection_data.plot._coordinates((43.0, 5.0), required=True) == (
        43.0,
        5.0,
    )
    assert sample_detection_data.plot._coordinates(None, required=True) == (
        48.39,
        -4.49,
    )


# %% uncovered plot / constructor branches


def test_from_config_sets_coordinates(sample_csv_result: Path) -> None:
    config = DetectionConfig(
        detection_file=sample_csv_result,
        filename_format="%Y_%m_%d_%H_%M_%S",
    )
    data = DetectionData.from_config(config, coordinates=(48.39, -4.49))
    assert data.coordinates == (48.39, -4.49)


def test_add_dpm_requires_timebin(sample_detections: list[Detection]) -> None:
    with pytest.raises(ValueError, match="A time bin is required"):
        DetectionData(sample_detections).add_dpm()


@pytest.mark.parametrize(
    ("annotator", "label", "expected"),
    [
        pytest.param("ann1", ["lbl1", "lbl2"], ["lbl1", "lbl2"], id="labels"),
        pytest.param(["ann1", "ann2"], "lbl1", ["ann1", "ann2"], id="annotators"),
        pytest.param(
            ["ann1", "ann2"],
            ["lbl1", "lbl2"],
            ["ann1 - lbl1", "ann1 - lbl2", "ann2 - lbl1", "ann2 - lbl2"],
            id="all_pairs",
        ),
        pytest.param(
            ["ann1", "ann5"],
            ["lbl1", "lbl3"],
            ["ann1 - lbl1", "ann5 - lbl1", "ann5 - lbl3"],
            id="pair_without_detection_is_skipped",
        ),
    ],
)
def test_histogram_legend_labels(
    sample_detections: list[Detection],
    ax: Axes,
    annotator: str | list[str],
    label: str | list[str],
    expected: list[str],
) -> None:
    DetectionData(sample_detections).plot.histogram(
        annotator=annotator,
        label=label,
        bin_size=Timedelta("1D"),
        ax=ax,
    )
    assert sorted(ax.get_legend_handles_labels()[1]) == expected


def test_histogram_colors(sample_detections: list[Detection], ax: Axes) -> None:
    DetectionData(sample_detections).plot.histogram(
        annotator=["ann1", "ann2"],
        label="lbl1",
        bin_size=Timedelta("1D"),
        ax=ax,
        color=["red", "blue"],
    )
    facecolors = {patch.get_facecolor() for patch in ax.patches}
    assert facecolors == {to_rgba("red"), to_rgba("blue")}


def test_scatter_skips_pair_without_detection(
    sample_detections: list[Detection], ax: Axes
) -> None:
    DetectionData(sample_detections).plot.scatter(
        annotator=["ann1", "ann5"],
        label="lbl3",
        ax=ax,
    )
    assert len(ax.collections) == 1


def test_feature_effort_requires_detections(ax: Axes) -> None:
    with pytest.raises(ValueError, match="Detection data are required"):
        DetectionData().plot.feature(ax=ax, effort=True)


def test_feature_rise_set_rejects_several_timezones(
    sample_detections: list[Detection], ax: Axes
) -> None:
    sample_detections[0].begin = sample_detections[0].begin.tz_convert("Etc/GMT-7")
    data = DetectionData(sample_detections)
    data.coordinates = (48.39, -4.49)
    with pytest.raises(ValueError, match="Several timezones not supported"):
        data.plot.feature(ax=ax, rise_set=True)


def test_feature_removes_legend(sample_detections: list[Detection], ax: Axes) -> None:
    ax.plot([0, 1], [0, 1], label="line")
    plot = DetectionData(sample_detections).plot

    plot.feature(ax=ax)
    assert ax.get_legend() is not None

    plot.feature(ax=ax, legend=False)
    assert ax.get_legend() is None
