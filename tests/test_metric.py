from unittest.mock import patch

import pytest
from osekit.core.detection import Detection
from pandas import Series, Timedelta, Timestamp, date_range

from disclose.utils.core import get_count
from disclose.utils.filtering import get_annotators, get_labels
from disclose.utils.metric import (
    _compute_confusion_matrix,
    _compute_scores,
    _get_classification_timestamps,
    _get_f_score,
    _get_precision,
    _get_recall,
    _log_detection_results,
    _prepare_annotator_vectors,
    detection_perf,
    get_detection_timestamps,
)

# %% _get_classification_timestamps


def test_get_classification_timestamps():
    timestamps = date_range("2026-08-01", periods=10, freq="h")

    vec1 = Series([1, 0, 1, 0, 2, 0, 1, 1, 0, 1], index=timestamps)
    vec2 = Series([1, 1, 0, 0, 2, 1, 1, 1, 0, "not_a_bolean"], index=timestamps)

    result = _get_classification_timestamps(vec1, vec2)

    assert result == {
        "true_positive": [timestamps[0], timestamps[6], timestamps[7]],
        "false_positive": [timestamps[1], timestamps[5]],
        "false_negative": [timestamps[2]],
        "true_negative": [timestamps[3], timestamps[8]],
        "error": [timestamps[4], timestamps[-1]],
    }


# %% _compute_confusion_matrix


def test_compute_confusion_matrix():
    timestamps = {
        "true_positive": [
            Timestamp("2024-01-01"),
            Timestamp("2024-01-02"),
            Timestamp("2024-01-03"),
        ],
        "false_positive": [Timestamp("2024-01-04"), Timestamp("2024-01-05")],
        "false_negative": [Timestamp("2024-01-06")],
        "true_negative": [Timestamp("2024-01-07"), Timestamp("2024-01-08")],
        "error": [],
    }

    result = _compute_confusion_matrix(timestamps)

    assert result == {
        "true_positive": 3,
        "false_positive": 2,
        "false_negative": 1,
        "true_negative": 2,
        "error": 0,
    }


def test_compute_confusion_matrix_raises_on_errors():
    timestamps = {
        "true_positive": [Timestamp("2024-01-01")],
        "false_positive": [],
        "false_negative": [Timestamp("2024-01-02")],
        "true_negative": [],
        "error": [Timestamp("2024-01-03")],
    }

    with pytest.raises(ValueError, match="1 errors in metric computation."):
        _compute_confusion_matrix(timestamps)


def test_compute_confusion_matrix_raises_when_precision_impossible():
    timestamps = {
        "true_positive": [],
        "false_positive": [],
        "false_negative": [Timestamp("2024-01-01")],
        "true_negative": [Timestamp("2024-01-02")],
        "error": [],
    }

    with pytest.raises(ValueError, match="Precision/Recall computation impossible."):
        _compute_confusion_matrix(timestamps)


def test_compute_confusion_matrix_raises_when_recall_impossible():
    timestamps = {
        "true_positive": [],
        "false_positive": [Timestamp("2024-01-01")],
        "false_negative": [],
        "true_negative": [Timestamp("2024-01-02")],
        "error": [],
    }

    with pytest.raises(ValueError, match="Precision/Recall computation impossible."):
        _compute_confusion_matrix(timestamps)


# %% _prepare_annotator_vectors


def test_prepare_annotator_vectors(sample_detections: list[Detection]):
    sample_df_2_ann = [
        d
        for d in sample_detections
        if (d.detector_info.name in ["ann1", "ann2"] and d.label == "lbl1")
    ]
    df_count = get_count(detections=sample_df_2_ann, bin_size=Timedelta("10min"))

    anns = get_annotators(sample_df_2_ann)
    lbl = get_labels(sample_df_2_ann)

    vec1, vec2, selection1, selection2 = _prepare_annotator_vectors(
        sample_df_2_ann,
        df_count,
        ref=(anns[0], lbl),
    )

    assert selection1 == (anns[0], lbl)
    assert selection2 == (anns[1], lbl)
    assert all(vec1 == df_count["lbl1-ann1"])
    assert all(vec2 == df_count["lbl1-ann2"])


def test_prepare_annotator_vectors_requires_two_annotators(
    sample_detections: list[Detection],
):
    sample_df_1_ann = [d for d in sample_detections if d.detector_info.name == "ann1"]
    df_count = get_count(detections=sample_df_1_ann, bin_size=Timedelta("10min"))

    with pytest.raises(
        ValueError,
        match="Two annotators needed, DataFrame contains 1 annotators",
    ):
        _prepare_annotator_vectors(
            sample_df_1_ann,
            df_count,
            ref=("ann1", "lbl1"),
        )


def test_prepare_annotator_vectors_reference_not_found(
    sample_detections: list[Detection],
):
    sample_df_2_ann = [
        d for d in sample_detections if d.detector_info.name in ["ann1", "ann2"]
    ]
    df_count = get_count(detections=sample_df_2_ann, bin_size=Timedelta("10min"))

    with pytest.raises(
        ValueError,
        match="No detection found for ann1/laymelli",
    ):
        _prepare_annotator_vectors(
            sample_df_2_ann,
            df_count,
            ref=("ann1", "laymelli"),
        )


# %% get_detection_timestamps


def test_get_detection_timestamps(sample_detections: list[Detection]):
    sample_df_2_ann = [
        d
        for d in sample_detections
        if (d.detector_info.name in ["ann1", "ann2"] and d.label == "lbl1")
    ]

    timestamps = get_detection_timestamps(
        sample_df_2_ann,
        ref=("ann1", "lbl1"),
    )

    assert set(timestamps) == {
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
        "error",
    }

    assert all(
        isinstance(timestamp, Timestamp)
        for values in timestamps.values()
        for timestamp in values
    )


# %% _get_precision / _get_recall / _get_f_score


def test_get_precision():
    confusion_matrix = {
        "true_positive": 8,
        "false_positive": 2,
        "false_negative": 4,
        "true_negative": 10,
        "error": 0,
    }

    assert _get_precision(confusion_matrix) == 0.8


def test_get_recall():
    confusion_matrix = {
        "true_positive": 8,
        "false_positive": 2,
        "false_negative": 4,
        "true_negative": 10,
        "error": 0,
    }

    assert _get_recall(confusion_matrix) == pytest.approx(8 / 12)


def test_get_f_score():
    confusion_matrix = {
        "true_positive": 8,
        "false_positive": 2,
        "false_negative": 4,
        "true_negative": 10,
        "error": 0,
    }

    precision = 8 / 10
    recall = 8 / 12
    expected = 2 * (precision * recall) / (precision + recall)

    assert _get_f_score(confusion_matrix) == pytest.approx(expected)


# %% compute_score


def test_compute_scores():
    confusion_matrix = {
        "true_positive": 8,
        "false_positive": 2,
        "false_negative": 4,
        "true_negative": 10,
        "error": 0,
    }

    precision, recall, f_score = _compute_scores(confusion_matrix)

    assert precision == 0.8
    assert recall == pytest.approx(8 / 12)
    assert f_score == pytest.approx(2 * (0.8 * (8 / 12)) / (0.8 + (8 / 12)))


# %% _log_detection_results


def test_log_detection_results(sample_detections: list[Detection]):
    det = [
        d
        for d in sample_detections
        if (
            d.detector_info.name in ["ann1", "ann2"]
            and d.label == "lbl1"
            and d.type == "WEAK"
        )
    ]
    matrix = {
        "true_positive": 8,
        "false_positive": 2,
        "false_negative": 4,
        "true_negative": 10,
        "error": 0,
    }

    with patch("logging.info") as mock_info:
        _log_detection_results(
            selection1=("ann1", "lbl1"),
            selection2=("ann2", "lbl1"),
            matrix=matrix,
            detections=det,
        )

    log = mock_info.call_args[0][0]

    assert "Detection results" in log
    assert "ann1/lbl1" in log
    assert "ann2/lbl1" in log
    assert "True positive:" in log
    assert "8" in log
    assert "True negative:" in log
    assert "10" in log
    assert "False positive:" in log
    assert "2" in log
    assert "False negative:" in log
    assert "4" in log
    assert "Precision:" in log
    assert "0.80" in log
    assert "Recall:" in log
    assert "0.67" in log
    assert "F-score:" in log
    assert "Union:" in log
    assert "Intersection:" in log


# %% detection_perf


def test_detection_perf(sample_detections: list[Detection]):
    sample_det_2_ann = [
        d
        for d in sample_detections
        if (d.detector_info.name in ["ann1", "ann2"] and d.label == "lbl1")
    ]

    score, confusion_matrix, classification = detection_perf(
        sample_det_2_ann,
        ref=("ann1", "lbl1"),
    )

    assert set(classification) == {
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
        "error",
    }

    assert confusion_matrix == {
        "true_positive": len(classification["true_positive"]),
        "false_positive": len(classification["false_positive"]),
        "false_negative": len(classification["false_negative"]),
        "true_negative": len(classification["true_negative"]),
        "error": len(classification["error"]),
    }

    assert score[0] == 1
    assert score[1] == 1
    assert score[2] == 1


@pytest.mark.parametrize(
    ("func", "matrix"),
    [
        (
            _get_precision,
            {"true_positive": 0, "false_positive": 0, "false_negative": 3},
        ),
        (_get_recall, {"true_positive": 0, "false_positive": 3, "false_negative": 0}),
        (_get_f_score, {"true_positive": 0, "false_positive": 2, "false_negative": 3}),
    ],
)
def test_scores_without_true_positiveitive_do_not_divide_by_zero(func, matrix) -> None:
    assert func(matrix) == 0.0


def test_compute_scores_is_named_tuple() -> None:
    scores = _compute_scores({
        "true_positive": 8,
        "false_positive": 2,
        "false_negative": 4,
    })

    assert scores.precision == scores[0] == 0.8
    assert scores.recall == scores[1] == pytest.approx(8 / 12)
    assert scores.f_score == scores[2]
