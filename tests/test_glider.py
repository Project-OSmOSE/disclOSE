import gzip

import gpxpy
import matplotlib as mpl
import matplotlib.dates as mdates
import pytest
from matplotlib import pyplot as plt
from numpy import arange, array, linspace
from osekit.core.detection import (
    Detection,
    DetectorInfo,
    DetectionMetaData,
    FrequencyBounds,
)

from disclose.instrument.glider import NAV_STATE
from disclose.utils.glider import (
    compute_acoustic_diversity,
    export_gpx,
    get_position_from_timestamp,
    load_glider_nav,
    plot_detections_with_nav_data,
    plot_nav_state,
    set_trajectory,
)

mpl.use("Agg")  # no GUI for plots

from pathlib import Path

from pandas import (
    DataFrame,
    Timedelta,
    Timestamp,
    date_range,
    to_timedelta,
)

from disclose.dataclass.trajectory import Trajectory

NAV_COLUMNS = [
    "Timestamp",
    "NavState",
    "SecurityLevel",
    "Heading",
    "Declination",
    "Pitch",
    "Roll",
    "Depth",
    "Temperature",
    "Pa",
    "Lat",
    "Lon",
    "DeadReckoning",
    "DesiredH",
    "BallastCmd",
    "BallastPos",
    "LinCmd",
    "LinPos",
    "AngCmd",
    "AngPos",
    "Voltage",
    "Altitude",
    "yo",
    "file",
]


def _to_ddmm(degrees: float) -> float:
    """Decimal degrees -> DDMM.mmmm, the format of the raw glider files."""
    sign = -1 if degrees < 0 else 1
    degrees = abs(degrees)
    return sign * (int(degrees) * 100 + (degrees - int(degrees)) * 60)


def _write_raw_nav(path: Path, nav: DataFrame) -> None:
    """Write nav as a raw glider file: ``;``-separated, gzipped, one trailing ``;``."""
    codes = {v: k for k, v in NAV_STATE.items()}
    nav["NavState"] = nav["NavState"].map(codes)
    raw = nav.drop(columns=["yo", "file"]).assign(
        Timestamp=nav["Timestamp"].dt.strftime("%d/%m/%Y %H:%M:%S"),
        NavState=nav["NavState"],
        Lat=nav["Lat"].map(_to_ddmm),
        Lon=nav["Lon"].map(_to_ddmm),
        Depth=-nav["Depth"],
    )
    lines = [";".join(raw.columns) + ";"]
    lines += [";".join(map(str, row)) + ";" for row in raw.itertuples(index=False)]
    with gzip.open(path, "wt") as f:
        f.write("\n".join(lines) + "\n")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def nav_df(sample_detections: list[Detection]) -> DataFrame:
    """Reproduce glider navigation data for several yo cycles, 10min apart."""

    nav_start = sample_detections[0].begin

    # states for a single yo, in the order the glider goes through the states
    states = (
        ["Going down"] * 4
        + ["Inflecting up"]
        + ["Going up"] * 4
        + ["Surfacing", "GPS activated", "Transmitting", "Inflecting down"]
    )
    depth = [-1, -100, -200, -300, -300, -200, -100, -20, -1, -0.5, -0.5, -0.5, -0.5]
    pitch = [-20] * 4 + [10] + [20] * 4 + [40, -50, -55, -10]
    ballast = [-200] * 4 + [250] * 5 + [500] * 3 + [-200]
    lin = [46] * 4 + [30] * 5 + [31, 100, 100, 46]
    ang = [-5] * 4 + [7] * 5 + [7, 0, 0, -5]
    dead_reckoning = [1] * 10 + [0, 0, 1]
    altitude = [0] * 4 + [-1] * 5 + [0] * 4

    n = len(states)
    n_yo = 10

    nav = DataFrame({
        "Timestamp": nav_start + to_timedelta(600 * arange(n_yo * n), unit="s"),
        "NavState": states * n_yo,
        "SecurityLevel": 0,
        "Heading": linspace(0, 360, n_yo * n).round(2),
        "Declination": -36,
        "Pitch": pitch * n_yo,
        "Roll": 0.0,
        "Depth": depth * n_yo,
        "Pa": 75300,
        "Lat": (48 + 1e-4 * arange(n_yo * n)).round(5),
        "Lon": (-5 - 1e-4 * arange(n_yo * n)).round(5),
        "DeadReckoning": dead_reckoning * n_yo,
        "DesiredH": 300,
        "BallastCmd": ballast * n_yo,
        "LinCmd": lin * n_yo,
        "AngCmd": ang * n_yo,
        "Voltage": 28.5,
        "Altitude": altitude * n_yo,
        "yo": [yo for yo in range(1, n_yo + 1) for _ in range(n)],
    })
    nav["Temperature"] = (8 + 14 * (1 + nav["Depth"] / 300)).clip(upper=21.8).round(1)
    nav["BallastPos"] = nav["BallastCmd"] + 5.0
    nav["LinPos"] = nav["LinCmd"] + 0.2
    nav["AngPos"] = nav["AngCmd"] + 0.0
    nav["file"] = "sea034.62.gli.sub." + nav["yo"].astype(str) + ".gz"
    return nav[NAV_COLUMNS]


@pytest.fixture
def tmp_nav_dir(tmp_path: Path, nav_df: DataFrame) -> Path:
    for f in nav_df["file"].unique():
        _write_raw_nav(tmp_path / f, nav_df.iloc[nav_df["file"] == f])
    return tmp_path


def test_nav_data_structure(nav_df: DataFrame, sample_detections) -> None:
    assert list(nav_df.columns) == NAV_COLUMNS
    assert nav_df["Timestamp"].dt.tz is not None
    assert nav_df["Timestamp"].is_monotonic_increasing
    assert nav_df["Timestamp"].is_unique
    assert nav_df["Timestamp"].iloc[0] == sample_detections[0].begin
    assert set(nav_df["yo"]) == set(range(1, 11))


def test_set_trajectory(nav_df: DataFrame) -> None:
    traj = set_trajectory(nav_df)
    assert isinstance(traj, Trajectory)
    assert len(traj.timestamps) == len(nav_df)


def test_get_position_from_timestamp(nav_df: DataFrame) -> None:
    traj = set_trajectory(nav_df)
    times = [
        *nav_df["Timestamp"],
        nav_df["Timestamp"].iloc[-1] + Timedelta(hours=1),
    ]
    lat, lon, ts = get_position_from_timestamp(traj, times)
    assert len(lat) == len(times) - 1
    assert all(isinstance(x, float) for x in lat)
    assert lat == pytest.approx(nav_df["Lat"].tolist())
    assert lon == pytest.approx(nav_df["Lon"].tolist())
    assert ts == [t.timestamp() for t in nav_df["Timestamp"]]


def test_plot_detections_with_nav_data(
    sample_detections: list[Detection],
    nav_df: DataFrame,
) -> None:
    plot_detections_with_nav_data(
        detections=sample_detections,
        nav=nav_df,
        criterion="Depth",
        ticks=Timedelta("10min"),
    )
    legend = plt.gca().get_legend()
    assert {t.get_text() for t in legend.get_texts()} == {
        d.label for d in sample_detections
    }


def test_load_glider_nav(tmp_nav_dir: Path) -> None:
    nav = load_glider_nav(tmp_nav_dir)
    assert not nav.empty
    assert {"Timestamp", "Lat", "Lon", "Depth", "NavState"}.issubset(
        nav.columns,
    )
    assert nav["Timestamp"].dt.tz is not None
    assert nav["Timestamp"].is_monotonic_increasing
    assert not ((nav["Lat"] == 0) & (nav["Lon"] == 0)).any()


def test_load_glider_nav_missing_dir(tmp_path: Path) -> None:
    bad_dir = tmp_path / "doesnotexist"
    with pytest.raises(FileNotFoundError):
        load_glider_nav(bad_dir)


def test_load_glider_nav_no_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_glider_nav(tmp_path)


def test_load_glider_nav_roundtrip(
    tmp_nav_dir: Path,
    nav_df: DataFrame,
) -> None:
    loaded = load_glider_nav(tmp_nav_dir)

    assert len(loaded) == len(nav_df)
    assert loaded["Timestamp"].tolist() == nav_df["Timestamp"].tolist()
    # DDMM.mmmm -> decimal degrees
    assert loaded["Lat"].astype(float).tolist() == pytest.approx(
        nav_df["Lat"].tolist(),
        abs=1e-6,
    )
    assert loaded["Lon"].astype(float).tolist() == pytest.approx(
        nav_df["Lon"].tolist(),
        abs=1e-6,
    )
    # raw depth is positive, loaded depth is negative
    assert loaded["Depth"].astype(float).tolist() == pytest.approx(
        nav_df["Depth"].tolist(),
    )
    expected_states = (
        ["Going down"] * 4
        + ["Inflecting up"]
        + ["Going up"] * 4
        + ["Surfacing", "GPS activated", "Transmitting", "Inflecting down"]
    )
    assert loaded["NavState"].tolist() == expected_states * 10


def test_load_glider_nav_adds_source_columns(tmp_nav_dir: Path) -> None:
    loaded = load_glider_nav(tmp_nav_dir)
    assert set(loaded["file"]) == {f"sea034.62.gli.sub.{yo}.gz" for yo in range(1, 11)}
    assert set(loaded["yo"]) == set(range(1, 11))
    assert (loaded["file"].str.split(".").str[-2].astype(int) == loaded["yo"]).all()


def test_load_glider_nav_drops_null_positions(
    tmp_path: Path,
    nav_df: DataFrame,
) -> None:
    nav = nav_df.iloc[:5].copy()
    nav.loc[nav.index[2], ["Lat", "Lon"]] = 0.0
    _write_raw_nav(tmp_path / "sea034.62.gli.sub.1.gz", nav)
    loaded = load_glider_nav(tmp_path)
    assert len(loaded) == 4
    assert nav["Timestamp"].iloc[2] not in loaded["Timestamp"].tolist()


def test_plot_nav_state(nav_df: DataFrame) -> None:
    timestamps = mdates.date2num(nav_df["Timestamp"].dt.tz_localize(None))
    nav = nav_df.assign(Timestamp=timestamps)
    npz = {
        "Freq": arange(4),
        "LTAS": arange(12).reshape(4, 3),
        "time": array([timestamps[0], timestamps[-1]]),
    }
    before = set(plt.get_fignums())
    try:
        plot_nav_state(nav, npz)
        assert len(plt.gcf().axes) == 3
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def _acoustic_nav(start: Timestamp) -> DataFrame:
    return DataFrame({
        "Timestamp": [start, start + Timedelta(seconds=10)],
        "Lat": [10.0, 20.0],
        "Lon": [30.0, 50.0],
        "Depth": [0, 1],
    })


def _detection(begin: Timestamp, label: str, annotator: str = "annotator") -> Detection:
    return Detection(
        begin=begin,
        end=begin + Timedelta(milliseconds=500),
        frequency_bounds=FrequencyBounds(0, 1000),
        metadata=DetectionMetaData(project="test", filename="recording"),
        label=label,
        detector_info=DetectorInfo(name=annotator),
        detection_type="BOX",
    )


def test_compute_acoustic_diversity_with_sample_detections(
    sample_detections: list[Detection],
) -> None:
    track_timestamps = date_range(
        "2025-01-25 06:20:00",
        periods=7,
        freq="10s",
        tz="UTC",
    )
    timestamps = track_timestamps[:-1]
    nav = DataFrame({
        "Timestamp": track_timestamps,
        "Lat": linspace(10, 15, len(track_timestamps)),
        "Lon": linspace(20, 25, len(track_timestamps)),
        "Depth": arange(len(track_timestamps)),
    })
    result = compute_acoustic_diversity(sample_detections, nav, list(timestamps))

    assert isinstance(result, DataFrame)
    assert "Acoustic Diversity" in result.columns
    assert result["Acoustic Diversity"].tolist() == [3, 7, 3, 3, 3, 3]


def test_compute_acoustic_diversity_deduplicates_annotation_agreement() -> None:
    start = Timestamp("2025-01-25 06:20:00", tz="UTC")
    shared_begin = start + Timedelta(milliseconds=250)
    detections = [
        _detection(shared_begin, "whale", "ann1"),
        _detection(shared_begin, "whale", "ann2"),
        _detection(shared_begin, "dolphin"),
        _detection(start + Timedelta(milliseconds=750), "whale"),
    ]

    result = compute_acoustic_diversity(
        detections,
        _acoustic_nav(start),
        [start],
    )

    assert result["Acoustic Diversity"].tolist() == [3]
    assert result["Timestamp"].tolist() == [start]
    assert result["Latitude"].tolist() == [10.0]
    assert result["Longitude"].tolist() == [30.0]


def test_compute_acoustic_diversity_includes_one_second_boundary() -> None:
    start = Timestamp("2025-01-25 06:20:00", tz="UTC")
    detections = [
        _detection(start + Timedelta(seconds=1), "at-boundary"),
        _detection(start + Timedelta(milliseconds=1001), "after-boundary"),
    ]

    result = compute_acoustic_diversity(
        detections,
        _acoustic_nav(start),
        [start],
    )

    assert result["Acoustic Diversity"].tolist() == [1]


def test_compute_acoustic_diversity_omits_times_outside_navigation() -> None:
    start = Timestamp("2025-01-25 06:20:00", tz="UTC")
    end = start + Timedelta(seconds=10)
    detections = [
        _detection(start - Timedelta(seconds=1), "before-track"),
        _detection(start + Timedelta(seconds=5), "in-track"),
        _detection(end + Timedelta(seconds=1), "after-track"),
    ]

    result = compute_acoustic_diversity(
        detections,
        _acoustic_nav(start),
        [
            start - Timedelta(seconds=1),
            start,
            start + Timedelta(seconds=5),
            end,
            end + Timedelta(seconds=1),
        ],
    )

    assert result["Timestamp"].tolist() == [start, start + Timedelta(seconds=5), end]
    assert result["Acoustic Diversity"].tolist() == [0, 1, 0]
    assert result["Latitude"].tolist() == [10.0, 15.0, 20.0]
    assert result["Longitude"].tolist() == [30.0, 40.0, 50.0]


def test_compute_acoustic_diversity_with_no_detections() -> None:
    start = Timestamp("2025-01-25 06:20:00", tz="UTC")
    timestamps = [start, start + Timedelta(seconds=5), start + Timedelta(seconds=10)]

    result = compute_acoustic_diversity([], _acoustic_nav(start), timestamps)

    assert result["Timestamp"].tolist() == timestamps
    assert result["Acoustic Diversity"].tolist() == [0, 0, 0]
    assert result["Latitude"].tolist() == [10.0, 15.0, 20.0]
    assert result["Longitude"].tolist() == [30.0, 40.0, 50.0]


def test_compute_acoustic_diversity_with_loaded_glider_nav(tmp_nav_dir: Path) -> None:
    nav = load_glider_nav(tmp_nav_dir)
    start = nav["Timestamp"].iloc[0]
    detections = [_detection(start + Timedelta(milliseconds=500), "whale")]

    result = compute_acoustic_diversity(detections, nav, [start])

    assert result["Timestamp"].tolist() == [start]
    assert result["Latitude"].tolist() == [nav["Lat"].iloc[0]]
    assert result["Longitude"].tolist() == [nav["Lon"].iloc[0]]
    assert result["Acoustic Diversity"].tolist() == [1]


def test_compute_acoustic_diversity_with_synthetic_glider_nav(
    nav_df: DataFrame,
) -> None:
    timestamps = list(nav_df["Timestamp"].iloc[:3])
    # Nav steps are >= 10 s, so only the middle timestamp sees this detection.
    detections = [_detection(timestamps[1] + Timedelta(milliseconds=500), "whale")]

    result = compute_acoustic_diversity(detections, nav_df, timestamps)

    assert result["Timestamp"].tolist() == timestamps
    assert result["Acoustic Diversity"].tolist() == [0, 1, 0]
    assert result["Latitude"].tolist() == pytest.approx(nav_df["Lat"].iloc[:3].tolist())
    assert result["Longitude"].tolist() == pytest.approx(
        nav_df["Lon"].iloc[:3].tolist()
    )


def test_export_gpx(nav_df: DataFrame, tmp_path: Path) -> None:
    out_file = tmp_path / "trace.gpx"
    export_gpx(nav_df, tmp_path / "trace.gpx")
    assert out_file.exists()
    content = out_file.read_text()
    assert "<gpx" in content


def test_export_gpx_points(nav_df: DataFrame, tmp_path: Path) -> None:
    out_file = tmp_path / "trace.gpx"
    export_gpx(nav_df, out_file)

    gpx = gpxpy.parse(out_file.read_text())
    points = gpx.tracks[0].segments[0].points

    assert len(points) == len(nav_df)
    assert points[0].latitude == pytest.approx(nav_df["Lat"].iloc[0])
    assert points[0].longitude == pytest.approx(nav_df["Lon"].iloc[0])
    assert points[-1].elevation == pytest.approx(nav_df["Depth"].iloc[-1])
    assert [w.name for w in gpx.waypoints] == ["trace_start"]
