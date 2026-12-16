from __future__ import annotations

import csv
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import pytz
from osekit.core.detection import (
    Detection,
    DetectorInfo,
    DetectionMetaData,
    FrequencyBounds,
)
from osekit.utils.timestamp import strptime_from_text
from pandas import Series, Timedelta, Timestamp, to_datetime

from disclose.dataclass.detection_config import DetectionConfig
from disclose.utils.filtering import (
    _normalize_timezones,
    ensure_no_invalid,
    filter_by_annotator,
    filter_by_confidence,
    filter_by_freq,
    filter_by_label,
    filter_by_time,
    filter_by_type,
    find_delimiter,
    get_annotators,
    get_canonical_tz,
    get_dataset,
    get_labels,
    get_max_freq,
    get_max_duration,
    get_timezone,
    intersection_or_union,
    load_detections,
    update_legacy_dataframe,
    reshape_timebin,
    check_timestamp,
    parse_timestamp,
)

# %% find delimiter


@pytest.mark.parametrize(
    ("delimiter", "rows"),
    [
        (",", [["a", "b", "c"], ["1", "2", "3"]]),
        (";", [["x", "y", "z"], ["4", "5", "6"]]),
    ],
)
def test_find_delimiter_valid(
    tmp_path: Path,
    delimiter: str,
    rows: list[list[str]],
) -> None:
    file = tmp_path / "test.csv"
    with file.open("w", newline="") as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerows(rows)

    detected = find_delimiter(file)
    assert detected == delimiter


def test_find_delimiter_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file = tmp_path / "bad.csv"
    file.write_text("a,b,c")

    def raise_error(*args, **kwargs):
        raise csv.Error("sniff failed")

    monkeypatch.setattr(csv.Sniffer, "sniff", raise_error)

    with pytest.raises(ValueError, match="Could not determine delimiter"):
        find_delimiter(file)


def test_find_delimiter_empty_file(tmp_path: Path) -> None:
    file = tmp_path / "empty.csv"
    file.write_text("")
    with pytest.raises(ValueError, match="Could not determine delimiter"):
        find_delimiter(file)


def test_find_delimiter_unsupported_delimiter(tmp_path: Path) -> None:
    file = tmp_path / "lame.csv"

    # '&' is consistent and sniffable, but not allowed
    file.write_text("a&b&c\n1&2&3\n")

    with pytest.raises(
        ValueError,
        match=r"unsupported delimiter '&'",
    ):
        find_delimiter(file)


# %% filter utils


# filter_by_time
@pytest.mark.parametrize(
    "begin, end",
    [
        pytest.param(
            Timestamp("2020-01-01", tz="utc"),
            None,
            id="valid_begin_only",
        ),
        pytest.param(
            None,
            Timestamp("2030-01-01", tz="utc"),
            id="valid_end_only",
        ),
        pytest.param(
            Timestamp("2020-01-01", tz="utc"),
            Timestamp("2030-01-01", tz="utc"),
            id="valid_begin_and_end",
        ),
    ],
)
def test_filter_by_time_valid(sample_detections: list[Detection], begin, end):
    result = filter_by_time(sample_detections, begin=begin, end=end)

    assert result != []
    if begin is not None:
        assert all(d.begin >= begin for d in result)
    if end is not None:
        assert all(d.end <= end for d in result)


@pytest.mark.parametrize(
    "begin, end",
    [
        pytest.param(
            Timestamp("2050-01-01", tz="utc"),
            None,
            id="out_of_range_begin",
        ),
        pytest.param(
            None,
            Timestamp("1900-01-01", tz="utc"),
            id="out_of_range_end",
        ),
    ],
)
def test_filter_by_time_out_of_range(
    sample_detections: list[Detection],
    begin: Timestamp,
    end: Timestamp,
) -> None:
    det = filter_by_time(sample_detections, begin=begin, end=end)
    assert det == []


# filter_by_annotator
def test_filter_by_annotator_string(sample_detections: list[Detection]) -> None:
    det = filter_by_annotator(sample_detections, "ann1")
    assert set(d.detector_info.name for d in det) == {"ann1"}


def test_filter_by_annotator_list(sample_detections: list[Detection]) -> None:
    det = filter_by_annotator(sample_detections, ["ann2"])
    assert set(d.detector_info.name for d in det) == {"ann2"}


def test_filter_by_annotator_invalid(sample_detections: list[Detection]) -> None:
    with pytest.raises(ValueError, match="not present in annotator, upload aborted"):
        filter_by_annotator(sample_detections, "BbJuni")


def test_filter_by_annotator_empty_annotator(
    sample_detections: list[Detection],
) -> None:
    det = filter_by_annotator(sample_detections, None)
    assert det == sample_detections


# filter_by_label
def test_filter_by_label_string(sample_detections: list[Detection]) -> None:
    det = filter_by_label(sample_detections, "lbl1")
    assert set(d.label for d in det) == {"lbl1"}


def test_filter_by_label_list(sample_detections: list[Detection]) -> None:
    det = filter_by_label(sample_detections, ["lbl2"])
    assert set(d.label for d in det) == {"lbl2"}


def test_filter_by_label_invalid(sample_detections: list[Detection]) -> None:
    with pytest.raises(ValueError, match="not present in label, upload aborted"):
        filter_by_label(sample_detections, "hihi")


def test_filter_by_annotator_empty_label(sample_detections: list[Detection]) -> None:
    det = filter_by_label(sample_detections, None)
    assert det == sample_detections


@pytest.mark.parametrize(
    "f_min, f_max",
    [
        pytest.param(
            500,  # valid lower bound
            None,
            id="valid_f_min_only",
        ),
        pytest.param(
            None,
            60000,  # valid upper bound
            id="valid_f_max_only",
        ),
        pytest.param(
            500,
            60000,
            id="valid_f_min_and_f_max",
        ),
    ],
)
def test_filter_by_freq_valid(sample_detections: list[Detection], f_min, f_max):
    result = filter_by_freq(sample_detections, f_min=f_min, f_max=f_max)

    assert result != []

    if f_min is not None:
        assert all(d.frequency_bounds.min >= f_min for d in result)
    if f_max is not None:
        assert all(d.frequency_bounds.max <= f_max for d in result)


@pytest.mark.parametrize(
    "f_min, f_max",
    [
        pytest.param(
            1e8,
            None,
            id="out_of_range_f_min",
        ),
        pytest.param(
            None,
            1,
            id="out_of_range_f_max",
        ),
    ],
)
def test_filter_by_freq_out_of_range(sample_detections: list[Detection], f_min, f_max):
    result = filter_by_freq(sample_detections, f_min=f_min, f_max=f_max)
    assert result == []


# %% filter_by_confidence


def test_filter_by_confidence_valid(sample_detections: list[Detection]) -> None:
    det = filter_by_confidence(sample_detections, 0.5)
    assert all(d.confidence >= 0.5 for d in det)


def test_filter_by_confidence_no_results(sample_detections: list[Detection]) -> None:
    det = filter_by_confidence(sample_detections, 1)
    assert det == []


def test_filter_by_confidence_empty(sample_detections: list[Detection]) -> None:
    det = filter_by_confidence(sample_detections, None)
    assert det == sample_detections


@pytest.mark.parametrize(
    "conf, expected_msg",
    [
        pytest.param(
            -0.5,
            "`confidence` must be between 0 and 1, got -0.5.",
            id="negative_conf",
        ),
        pytest.param(
            10,
            "`confidence` must be between 0 and 1, got 10.",
            id="above_one_conf",
        ),
    ],
)
def test_filter_by_confidence_wrong_value(
    sample_detections: list[Detection], conf, expected_msg
):
    with pytest.raises(ValueError, match=expected_msg):
        filter_by_confidence(sample_detections, conf)


# %% filter_weak_strong_detection


def test_filter_weak_only(sample_detections: list[Detection]) -> None:
    det = filter_by_type(sample_detections, "WEAK")
    assert set(d.type for d in det) == {"WEAK"}


def test_filter_weak_none(sample_detections: list[Detection]) -> None:
    det = filter_by_type(sample_detections)
    assert det == sample_detections


def test_filter_weak_only_invalid(
    sample_detections: list[Detection], wrong: str = "bbjuni"
) -> None:
    with pytest.raises(ValueError, match=f"Unsupported type '{wrong}'"):
        filter_by_type(sample_detections, wrong)


def test_filter_weak_empty(sample_detections: list[Detection]) -> None:
    det = [d for d in sample_detections if d.type != "BOX"]
    assert filter_by_type(det, "BOX") == []


# %% get functions


def test_get_annotators(sample_detections: list[Detection]) -> None:
    annotators = set(get_annotators(sample_detections))
    expected = set(d.detector_info.name for d in sample_detections)
    assert annotators == expected


def test_get_labels(sample_detections: list[Detection]) -> None:
    labels = set(get_labels(sample_detections))
    expected = set(d.label for d in sample_detections)
    assert labels == expected


def test_get_max_freq(sample_detections: list[Detection]) -> None:
    assert get_max_freq(sample_detections) == max(
        d.frequency_bounds.max for d in sample_detections
    )


def test_get_max_time(sample_detections: list[Detection]) -> None:
    assert get_max_duration(sample_detections) == max(
        d.duration for d in sample_detections
    )


def test_get_dataset(sample_detections: list[Detection]) -> None:
    labels = get_dataset(sample_detections)
    labels = [labels] if isinstance(labels, str) else labels
    assert set(labels) == set(d.metadata.project for d in sample_detections)


@pytest.mark.parametrize(
    "input_tz, expected",
    [
        (pytz.timezone("Europe/Samara"), pytz.timezone("Europe/Samara")),
        (ZoneInfo("Pacific/Pago_Pago"), pytz.timezone("Pacific/Pago_Pago")),
    ],
)
def test_get_canonical_tz_valid(input_tz, expected):
    result = get_canonical_tz(input_tz)
    assert result == expected


def test_get_canonical_tz_raises_on_unknown():
    class DummyTZ:
        pass

    dummy = DummyTZ()
    with pytest.raises(TypeError) as exc:
        get_canonical_tz(dummy)

    assert "Unknown timezone" in str(exc.value)


def test_get_timezone_single(sample_detections: list[Detection]) -> None:
    assert get_timezone(sample_detections) == pytz.utc


def test_get_timezone_several(sample_detections: list[Detection]) -> None:
    det = sample_detections.copy()
    det.append(
        Detection(
            begin=Timestamp("2025-01-27 06:00:00+07:00"),
            end=Timestamp("2025-01-28 06:00:00+07:00"),
            frequency_bounds=FrequencyBounds(100, 200),
            metadata=DetectionMetaData(
                project="dataset", filename="2025_01_26_06_20_00"
            ),
            label="label",
            detector_info=DetectorInfo(name="annotator"),
            detection_type="WEAK",
        )
    )
    tz = get_timezone(det)
    assert len(tz) == 2
    assert pytz.UTC in tz
    assert pytz.FixedOffset(420) in tz


# %% normalize_timezone


def test_normalize_timezone(sample_detections: list[Detection]) -> None:
    sample1 = sample_detections[:10]
    sample2 = sample_detections[10:]

    for d in sample1:
        d.begin = d.begin.tz_convert("Europe/Paris")
        d.end = d.end.tz_convert("Europe/Paris")
    for d in sample2:
        d.begin = d.begin.tz_convert("Asia/Tokyo")
        d.end = d.end.tz_convert("Asia/Tokyo")

    sample_concat = [d for samples in [sample1, sample2] for d in samples]

    expected = [(Timestamp(d.begin), Timestamp(d.end)) for d in sample_concat]
    assert isinstance(get_timezone(sample_concat), list)

    result = _normalize_timezones(sample_concat)

    assert get_timezone(result) == pytz.utc
    assert [(d.begin, d.end) for d in result] == expected


# %% read DataFrame


def test_update_legacy_dataframe(tmp_path: Path) -> None:
    csv_file = tmp_path / "test.csv"

    txt = (
        "start_datetime,end_datetime,start_frequency,end_frequency,annotation,is_box,score\n"
        "2025-01-01 12:00:00,2025-01-01 12:05:00,0,100,whale,0,.55\n"
        "2025-01-01 13:00:00,2025-01-01 13:05:00,55,80,dolphin,1,.8"
    )

    csv_file.write_text(txt)
    det = update_legacy_dataframe(csv_file)

    assert list(det.columns) == [
        "start_datetime",
        "end_datetime",
        "min_frequency",
        "max_frequency",
        "label",
        "type",
        "confidence",
    ]
    assert len(det) == len(txt.split("\n")) - 1


def test_update_legacy_dataframe_drop_duplicates_and_na(tmp_path: Path) -> None:
    csv_file = tmp_path / "test_duplicates.csv"
    csv_file.write_text(
        "start_datetime,end_datetime,label\n"
        "2025-01-01 12:00:00,2025-01-01 12:05:00,whale\n"
        "2025-01-01 12:00:00,2025-01-01 12:05:00,whale\n"  # duplicate
        "2025-01-01 13:00:00,2025-01-01 13:05:00,",  # NaN label
    )

    det = update_legacy_dataframe(csv_file)
    assert len(det) == 1


def test_update_legacy_dataframe_sorted_by_datetime(tmp_path: Path) -> None:
    csv_file = tmp_path / "test_unsorted.csv"
    csv_file.write_text(
        "start_datetime,end_datetime,label\n"
        "2025-01-01 14:00:00,2025-01-01 14:05:00,dolphin\n"
        "2025-01-01 12:00:00,2025-01-01 12:05:00,whale\n",
    )

    det = update_legacy_dataframe(csv_file)
    assert list(det["label"]) == ["whale", "dolphin"]


def test_read_dataframe_nrows(tmp_path: Path) -> None:
    csv_file = tmp_path / "test_nrows.csv"
    csv_file.write_text(
        "start_datetime,end_datetime,label\n"
        "2025-01-01 12:00:00,2025-01-01 12:05:00,whale\n"
        "2025-01-01 13:00:00,2025-01-01 13:05:00,dolphin\n",
    )

    det = update_legacy_dataframe(csv_file, rows=1)
    assert len(det) == 1
    assert det.iloc[0]["label"] in {"whale", "dolphin"}


# %% check_timestamp


def test_check_timestamp_none(sample_detections: list[Detection]) -> None:
    with pytest.raises(ValueError, match="`timestamp_wav` is empty"):
        check_timestamp(sample_detections, None)


def test_check_timestamp_valid(sample_detections: list[Detection]) -> None:
    check_timestamp(sample_detections, [d.begin for d in sample_detections])


def test_check_timestamp_wrong_length(sample_detections: list[Detection]) -> None:
    timestamp_audio = [d.begin for d in sample_detections[:-2]]
    with pytest.raises(
        ValueError,
        match="`timestamp_audio` is not the same length as `detections`",
    ):
        check_timestamp(sample_detections, timestamp_audio)


# %% reshape_timebin


def test_no_timebin_returns_original(sample_detections: list[Detection]) -> None:
    det = reshape_timebin(sample_detections, timebin_new=None, timestamp_audio=None)
    assert det == sample_detections


def test_no_timebin_several_tz(sample_detections: list[Detection]) -> None:
    new_row = {
        "project": "dataset",
        "filename": "2025_01_26_06_20_00",
        "min_frequency": 100,
        "max_frequency": 200,
        "label": "label",
        "annotator": "annotator",
        "start_datetime": Timestamp("2025-01-27 06:00:00.000000+07:00"),
        "end_datetime": Timestamp("2025-01-27 06:00:00.000000+07:00"),
        "type": "WEAK",
    }
    sample_detections.append(Detection.from_dict(new_row))

    timestamp_wav = [
        to_datetime(d.metadata.filename, format="%Y_%m_%d_%H_%M_%S").tz_localize(
            pytz.UTC
        )
        for d in sample_detections
    ]
    det = reshape_timebin(
        sample_detections, timestamp_audio=timestamp_wav, timebin_new=None
    )
    assert det == sample_detections


def test_no_timebin_original_timebin(sample_detections: list[Detection]) -> None:
    tz = get_timezone(sample_detections)

    timestamp_wav = [
        to_datetime(d.metadata.filename, format="%Y_%m_%d_%H_%M_%S").tz_localize(tz)
        for d in sample_detections
    ]

    det = reshape_timebin(
        sample_detections,
        timestamp_audio=timestamp_wav,
        timebin_new=Timedelta("1min"),
    )

    assert set(d.duration for d in det) == {Timedelta("1min")}
    assert set(d.type for d in det) == {"WEAK"}
    assert {(d.frequency_bounds.min, d.frequency_bounds.max) for d in det} == {
        (0, 72_000)
    }


def test_simple_reshape_hourly(sample_detections: list[Detection]) -> None:
    tz = get_timezone(sample_detections)
    timestamp_wav = [
        to_datetime(d.metadata.filename, format="%Y_%m_%d_%H_%M_%S").tz_localize(tz)
        for d in sample_detections
    ]

    det = reshape_timebin(
        sample_detections,
        timestamp_audio=timestamp_wav,
        timebin_new=Timedelta(hours=1),
    )

    assert det != []
    assert set(d.duration for d in det) == {Timedelta("1h")}
    assert {(d.frequency_bounds.min, d.frequency_bounds.max) for d in det} == {
        (0, 72_000)
    }
    assert set(d.label for d in det) == set(get_labels(sample_detections))
    assert set(d.detector_info.name for d in det) == set(
        get_annotators(sample_detections)
    )


def test_reshape_daily_multiple_bins(sample_detections: list[Detection]) -> None:
    tz = get_timezone(sample_detections)
    timestamp_wav = [
        to_datetime(d.metadata.filename, format="%Y_%m_%d_%H_%M_%S").tz_localize(tz)
        for d in sample_detections
    ]

    det = reshape_timebin(
        sample_detections,
        timestamp_audio=timestamp_wav,
        timebin_new=Timedelta(days=1),
    )

    assert det != []
    assert set(d.duration for d in det) == {Timedelta("1D")}
    assert {(d.frequency_bounds.min, d.frequency_bounds.max) for d in det} == {
        (0, 72_000)
    }
    assert min(d.begin for d in det) == min(d.begin for d in sample_detections).floor(
        "D"
    )
    assert max(d.end for d in det) == max(d.end for d in sample_detections).ceil("D")


def test_empty_result_when_no_matching(sample_detections: list[Detection]) -> None:
    tz = get_timezone(sample_detections)
    timestamp_wav = [
        to_datetime(d.metadata.filename, format="%Y_%m_%d_%H_%M_%S").tz_localize(tz)
        for d in sample_detections
    ]

    det = reshape_timebin(
        [],
        timestamp_audio=timestamp_wav,
        timebin_new=Timedelta(hours=1),
    )
    assert det == []


# %% ensure_no_invalid


def test_ensure_no_invalid_empty() -> None:
    try:
        ensure_no_invalid([], "label")
    except ValueError:
        pytest.fail("ensure_no_invalid raised ValueError unexpectedly.")


def test_ensure_no_invalid_with_elements() -> None:
    invalid_items = ["foo", "bar"]
    with pytest.raises(ValueError) as exc_info:
        ensure_no_invalid(invalid_items, "columns")

    assert "foo" in str(exc_info.value)
    assert "bar" in str(exc_info.value)
    assert "columns" in str(exc_info.value)


def test_ensure_no_invalid_single_element() -> None:
    invalid_items = ["baz"]
    with pytest.raises(ValueError) as exc_info:
        ensure_no_invalid(invalid_items, "features")
    assert "baz" in str(exc_info.value)
    assert "features" in str(exc_info.value)


# %% intersection / union


def test_intersection(sample_detections: list[Detection]) -> None:
    det = intersection_or_union(
        [d for d in sample_detections if d.detector_info.name in ["ann1", "ann2"]],
        user_sel="intersection",
    )

    assert set([d.label for d in det]) == {"lbl1 ∩ lbl2"}
    assert set([d.detector_info.name for d in det]) == {"ann1 ∩ ann2"}


def test_union(sample_detections: list[Detection]) -> None:
    det = intersection_or_union(
        [d for d in sample_detections if d.detector_info.name in ["ann1", "ann2"]],
        user_sel="union",
    )

    assert set([d.label for d in det]) == {"lbl1 ∪ lbl2"}
    assert set([d.detector_info.name for d in det]) == {"ann1 ∪ ann2"}


def test_intersection_and_union_select_expected_bins() -> None:
    t0 = Timestamp("2025-01-25 06:20:00", tz="UTC")
    step = Timedelta("10s")
    # bin 0: both annotators, bin 1: ann1 only, bin 2: ann2 only
    detections = [
        Detection(
            begin=t0 + i * step,
            end=t0 + (i + 1) * step,
            frequency_bounds=FrequencyBounds(0, 100),
            metadata=DetectionMetaData(project="dataset"),
            label="lbl1",
            detector_info=DetectorInfo(name=annotator),
            detection_type="WEAK",
        )
        for annotator, i in [("ann1", 0), ("ann2", 0), ("ann1", 1), ("ann2", 2)]
    ]

    # Both selections are made on the same list, which must be left untouched
    union = intersection_or_union(detections, user_sel="union")
    intersection = intersection_or_union(detections, user_sel="intersection")

    assert [d.begin for d in union] == [t0, t0 + step, t0 + 2 * step]
    assert [d.begin for d in intersection] == [t0]
    assert [d.detector_info.name for d in detections] == ["ann1", "ann2"] * 2
    assert {d.label for d in detections} == {"lbl1"}


def test_all_user_sel_returns_original(sample_detections: list[Detection]) -> None:
    det = intersection_or_union(sample_detections, user_sel="all")
    assert len(det) == len(sample_detections)


def test_invalid_user_sel_raises(sample_detections: list[Detection]) -> None:
    with pytest.raises(
        ValueError,
        match="'user_sel' must be either 'intersection' or 'union'",
    ):
        intersection_or_union(sample_detections, user_sel="invalid")


def test_not_enough_annotators_raises(sample_detections: list[Detection]) -> None:
    det = [d for d in sample_detections if d.detector_info.name == "ann1"]
    with pytest.raises(ValueError, match="Not enough annotators detected"):
        intersection_or_union(det, user_sel="intersection")


def test_intersection_or_union_single_annotator_raises(
    sample_detections: list[Detection],
) -> None:
    det = [d for d in sample_detections if d.detector_info.name == "ann1"]
    with pytest.raises(ValueError, match="Not enough annotators"):
        intersection_or_union(det, user_sel="union")


def test_parse_unique_timestamps_matches_rowwise_parsing() -> None:
    names = Series(
        ["2025_01_25_06_20_00", "2025_01_25_06_30_00", "2025_01_25_06_20_00"],
        index=[5, 6, 7],
    )

    result = parse_timestamp(names, "%Y_%m_%d_%H_%M_%S")
    expected = [strptime_from_text(n, "%Y_%m_%d_%H_%M_%S") for n in names]

    assert set(result) == set(expected)
    assert result == sorted(expected)


def test_parse_timestamp_invalid_value() -> None:
    with pytest.raises(ValueError, match="Failed to parse 'not_a_date'"):
        parse_timestamp(["not_a_date"], "%Y_%m_%d_%H_%M_%S")


def test_empty_detections_have_no_max() -> None:
    assert get_max_freq([]) is None
    assert get_max_duration([]) is None


def test_update_legacy_dataframe_drops_legacy_when_new_exists(tmp_path: Path) -> None:
    csv_file = tmp_path / "test.csv"
    csv_file.write_text(
        "start_datetime,end_datetime,label,is_box,type\n"
        "2025-01-01 12:00:00,2025-01-01 12:05:00,whale,0,BOX\n"
    )
    df = update_legacy_dataframe(csv_file)
    assert "is_box" not in df.columns
    assert df["type"].tolist() == ["BOX"]


# %% load_detections


def test_load_detections_empty(monkeypatch) -> None:
    monkeypatch.setattr(Detection, "from_csv", lambda _: [])

    assert load_detections(DetectionConfig()) == []


def test_load_detections_weak_only(
    sample_csv_result: Path, sample_detections: list[Detection]
) -> None:
    config = DetectionConfig(
        detection_file=sample_csv_result,
        filename_format="%Y_%m_%d_%H_%M_%S",
        type="WEAK",
    )
    result = load_detections(config)

    assert {d.type for d in result} == {"WEAK"}
    assert len(result) == len([d for d in sample_detections if d.type == "WEAK"])
