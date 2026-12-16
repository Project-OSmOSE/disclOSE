from __future__ import annotations

import logging
from typing import NamedTuple, TypedDict

from osekit.core.detection import Detection
from pandas import DataFrame, DatetimeIndex, Series, Timestamp

from disclose.dataclass.recording_effort import RecordingEffort
from disclose.utils.core import get_count
from disclose.utils.filtering import (
    get_annotators,
    get_labels,
    get_max_duration,
    intersection_or_union,
)


class Classification(TypedDict):
    """Evaluation results, grouped by outcome type."""

    true_positive: list[Timestamp]
    false_positive: list[Timestamp]
    true_negative: list[Timestamp]
    false_negatives: list[Timestamp]
    error: list[Timestamp]


class ConfusionMatrix(TypedDict):
    """Counts of each classification outcome."""

    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    error: int


class Scores(NamedTuple):
    """Precision, recall, and F-score computed from the confusion matrix."""

    precision: float
    recall: float
    f_score: float


def _get_classification_timestamps(
    vec1: Series,
    vec2: Series,
) -> dict[str, list[Timestamp]]:
    """Return timestamps classified as true/false positives/negatives or errors.

    Both vectors are expected to contain binary values (0 or 1), with other
    values classified as errors.
    """
    true_positive_mask = (vec1 == 1) & (vec2 == 1)
    false_positive_mask = (vec1 == 0) & (vec2 == 1)
    false_negative_mask = (vec1 == 1) & (vec2 == 0)
    true_negative_mask = (vec1 == 0) & (vec2 == 0)
    error_mask = (~vec1.isin([0, 1])) | (~vec2.isin([0, 1]))

    return {
        "true_positive": vec1.index[true_positive_mask].tolist(),
        "false_positive": vec1.index[false_positive_mask].tolist(),
        "false_negative": vec1.index[false_negative_mask].tolist(),
        "true_negative": vec1.index[true_negative_mask].tolist(),
        "error": vec1.index[error_mask].tolist(),
    }


def _compute_confusion_matrix(timestamps: dict[str, list[Timestamp]]) -> dict[str, int]:
    """Compute the confusion matrix counts from classified timestamps.

    Parameters
    ----------
    timestamps: dict[str, list[Timestamp]]
        Lists of timestamps for each category, true/false positives/negatives or errors

    Returns
    -------
    confusion_matrix: dict[str, int]
        Counts for true_positive, false_positive, false_negative, true_negative, error

    """
    confusion_matrix = {key: len(values) for key, values in timestamps.items()}

    if confusion_matrix["error"] != 0:
        msg = f"{confusion_matrix['error']} errors in metric computation."
        raise ValueError(msg)

    if (
        confusion_matrix["true_positive"] + confusion_matrix["false_positive"] == 0
        or confusion_matrix["false_negative"] + confusion_matrix["true_positive"] == 0
    ):
        msg = "Precision/Recall computation impossible."
        raise ValueError(msg)

    return confusion_matrix


def _prepare_annotator_vectors(
    detections: list[Detection],
    df_count: DataFrame,
    ref: tuple[str, str],
) -> tuple[Series, Series, tuple[str, str], tuple[str, str]]:
    """Prepare the count vectors for the reference and second annotator/label pair.

    Parameters
    ----------
    detections: list[Detection]
        ``Detection`` list.
    df_count: DataFrame
        Detection counts per timebin, indexed by "{label}-{annotator}" columns
    ref: tuple[str, str]
        Reference annotator/label pair

    Returns
    -------
    vec1: Series
        Count vector for the reference annotator/label
    vec2: Series
        Count vector for the second annotator/label
    selection1: tuple[str, str]
        (annotator1, label1)
    selection2: tuple[str, str]
        (annotator2, label2)

    """
    annotators = get_annotators(detections)
    annotators = [annotators] if isinstance(annotators, str) else annotators
    if len(annotators) != 2:  # ruff: ignore[magic-value-comparison]
        msg = f"Two annotators needed, DataFrame contains {len(annotators)} annotators"
        raise ValueError(msg)

    labels = get_labels(detections)

    annotator1, label1 = ref
    detections1 = [
        d
        for d in detections
        if (d.detector_info.name == annotator1 and d.label == label1)
    ]
    if not detections1:
        msg = f"No detection found for {annotator1}/{label1}"
        raise ValueError(msg)
    vec1 = df_count[f"{label1}-{annotator1}"]

    annotator2 = next(ant for ant in annotators if ant != annotator1)
    label2 = (
        next(lbl for lbl in labels if lbl != label1)
        if len(labels) == 2  # ruff: ignore[magic-value-comparison]
        else label1
    )
    vec2 = df_count[f"{label2}-{annotator2}"]

    return vec1, vec2, (annotator1, label1), (annotator2, label2)


def get_detection_timestamps(
    df: DataFrame,
    *,
    ref: tuple[str, str],
    time: DatetimeIndex | None = None,
    effort: RecordingEffort | None = None,
) -> dict[str, list[Timestamp]]:
    """Retrieve the timestamps classified as true_positive/false_positive/false_negative/true_negative/error.

    Useful for verification purposes, e.g. inspecting the exact
    false-positive timebins for a given annotator/label pair.

    Parameters
    ----------
    df: DataFrame
        APLOSE formatted detection DataFrame
    ref: tuple[str, str]
        Reference annotator/label pair
    time: DatetimeIndex
        DatetimeIndex from a specified beginning to end
    effort: RecordingEffort
        Recording effort period

    Returns
    -------
    timestamps: dict[str, list[Timestamp]]
        Lists of timestamps for each category: true_positive, false_positive,
        false_negative, true_negative, error

    """
    timebin = get_max_duration(df)
    df_count = get_count(df, timebin, time, effort)

    vec1, vec2, _, _ = _prepare_annotator_vectors(df, df_count, ref)
    return _get_classification_timestamps(vec1, vec2)


def _compute_scores(
    confusion_matrix: dict[str, int],
) -> Scores:
    """Compute precision, recall and f-score from a confusion matrix.

    Parameters
    ----------
    confusion_matrix: dict[str, int]
        Counts for true_positive, false_positive, false_negative, true_negative, error

    Returns
    -------
    precision: float
    recall: float
    f_score: float

    """
    return Scores(
        precision=_get_precision(confusion_matrix),
        recall=_get_recall(confusion_matrix),
        f_score=_get_f_score(confusion_matrix),
    )


def _get_precision(confusion_matrix: dict) -> float:
    """Compute precision."""
    tp = confusion_matrix["true_positive"]
    fp = confusion_matrix["false_positive"]
    return tp / (tp + fp) if (tp + fp) else 0.0


def _get_recall(confusion_matrix: dict) -> float:
    """Compute recall."""
    tp = confusion_matrix["true_positive"]
    fn = confusion_matrix["false_negative"]
    return tp / (tp + fn) if (tp + fn) else 0.0


def _get_f_score(confusion_matrix: dict) -> float:
    """Compute F-score."""
    precision = _get_precision(confusion_matrix)
    recall = _get_recall(confusion_matrix)
    if not (precision + recall):
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def _log_detection_results(
    selection1: tuple[str, str],
    selection2: tuple[str, str],
    matrix: dict,
    detections: list[Detection],
    effort: RecordingEffort | None = None,
) -> None:
    """Log detection performance results."""
    annotator1, label1 = selection1
    annotator2, label2 = selection2
    precision = _get_precision(matrix)
    recall = _get_recall(matrix)
    f_score = _get_f_score(matrix)

    msg_result = (
        f"{' Detection results ':#^50}\n"
        f"{'Config 1:':<10}{f'{annotator1}/{label1}':>40}\n"
        f"{'Config 2:':<10}{f'{annotator2}/{label2}':>40}\n\n"
        f"{'True positive:':<25}{matrix['true_positive']:>25}\n"
        f"{'True negative:':<25}{matrix['true_negative']:>25}\n"
        f"{'False positive:':<25}{matrix['false_positive']:>25}\n"
        f"{'False negative:':<25}{matrix['false_negative']:>25}\n\n"
        f"{'Precision:':<25}{precision:>25.2f}\n"
        f"{'Recall:':<25}{recall:>25.2f}\n"
        f"{'F-score:':<25}{f_score:>25.2f}\n\n"
        f"{'Union:':<25}{len(intersection_or_union(detections, 'union', effort)):>25.0f}\n"
        f"{'Intersection:':<25}{len(intersection_or_union(detections, 'intersection', effort)):>25.0f}\n"
    )
    logging.info(msg_result)


def detection_perf(
    detections: list[Detection],
    *,
    ref: tuple[str, str],
    time: DatetimeIndex | None = None,
    effort: RecordingEffort | None = None,
) -> tuple[Scores, ConfusionMatrix, Classification]:
    """Compute the performance metrics for detection.

    Performances are computed with a reference annotator/label pair
    in comparison to a second annotator/label pair.

    Parameters
    ----------
    detections: list[Detection]
        ``Detection`` list to analyze.
    ref: tuple[str, str]
        Tuple of annotator/detector pairs.
    time: DatetimeIndex
        DatetimeIndex from a specified beginning to end
    effort: RecordingEffort
        Recording effort period

    Returns
    -------
    score: Scores
        precision, recall and f-score
    confusion_matrix: ConfusionMatrix
        Count of each category:
        true positive, false positive, true negative, false negative, error
    classification: Classification
        Lists of timestamps for each category:
        true positive, false positive, true negative, false negative, error

    """
    timebin = get_max_duration(detections)
    df_count = get_count(detections, timebin, time, effort)

    vec1, vec2, selection1, selection2 = _prepare_annotator_vectors(
        detections, df_count, ref
    )

    classification = _get_classification_timestamps(vec1, vec2)
    confusion_matrix = _compute_confusion_matrix(classification)
    score = _compute_scores(confusion_matrix)

    _log_detection_results(
        selection1=selection1,
        selection2=selection2,
        matrix=confusion_matrix,
        detections=detections,
        effort=effort,
    )

    return score, confusion_matrix, classification
