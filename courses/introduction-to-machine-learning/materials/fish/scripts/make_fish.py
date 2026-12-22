"""
Lecture 11 (the fish PCA block): data extractor, not a figure script.
Copies ONE recording window of ONE fish out of the paper's data folder into
materials/fish/data/fish_midline.npz, as recorded (no smoothing, no angle
conversion, no PCA: those are lecture choices made in later scripts).

Data from the paper: M. Coraggioso et al., "A sensorimotor instability
drives a locomotor transition during fish development", Science Advances
12(17), 2026, doi:10.1126/sciadv.aec6922. The paper's code and data are on
Zenodo: https://doi.org/10.5281/zenodo.17650136. A larval Danionella
cerebrum (15 days post fertilisation) swimming freely in a dish, tracked by camera at 250 frames/s; every frame holds a midline of 21
points from head to tail. The source is the paper's per-run file
    <source_dir>/data_processing/data_input/fs_<age>dpf_<date>/fish_<fish>/
        postprocessed_runs/run<run>_postprocessing.h5
(raw per-run files, uncompressed HDF5, read lazily with h5py: only the
requested window of frames is ever loaded). The processed tables of the
paper (data_output/POSE.h5) hold only filtered segment angles, no
coordinates, so they are not used for the data; they are read only to
document the run (see Config.pose_file and the report).

Choice of run (see README.md): the longest run of the recordings, 15_13Jun24_3_7
(1 789 317 frames, 2 h). It is far too big to ship (about 600 MB per
midline array), so the extraction keeps a window of n_frames consecutive
frames from frame_start. The window is the most active 2-minute stretch of
that run with fewer than 1 % of frames with a missing midline (chosen once
by a scan of the run; it is a setting here, change it freely).

Stored per frame (NaN = missing; coordinates, heading and scale in float32 to
keep the file small, the time stamps in float64):
    frame_index        index of the frame in the run file (int32)
    time_s             time stamp of the run file, seconds (not exactly 1/250 s apart)
    centroid_xy_mm     (n, 2) post-processing/X, Y: tracked position, lab frame, mm
    orientation_deg    post-processing/orient: heading, degrees
    midline_body_mm    (n, 21, 2) post-processing/spline_mm_zero: midline, head at the
                       origin, body frame (tail towards +x), mm
    missing            True where a midline coordinate (lab or body frame) is NaN
plus the scalars fps (nominal frame rate) and mm_per_pixel.
The lab-frame midline (post-processing/X_spline, Y_spline, (n, 21, 2)) is NOT
stored by default: set include_lab_midline = True to add it as
midline_lab_mm (float32). The body frame is exactly the lab frame
translated to the head and rotated by -(orientation + 180 degrees), so the
lab orientation can be rebuilt from the file (see README.md); the lab head
position is only available from the source (or, to about 0.05 mm, from the
centroid).

Output: <out_dir>/fish_midline.npz (compressed; written only if absent or
identical, or OVERWRITE_DATA = True) and results/make_fish.txt (settings,
sha256 of the source files, counts, the list of time gaps). The file is reproducible byte for byte.

Randomness: none.

Notation (docs/notations.md): n = number of frames, 21 midline points
(head = point 0, tail = point 20).

Run: python materials/fish/scripts/make_fish.py (from any directory),
after setting Config.source_dir to the paper's data folder. The figure
scripts do not need it: data/fish_midline.npz is already here. Needs
h5py, which is not in requirements.txt.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import io
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError as error:  # h5py is not in requirements.txt
    raise SystemExit("make_fish.py needs h5py (not installed in this environment).") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report, file_sha256  # noqa: E402

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
OVERWRITE_DATA = False   # True: replace an existing, different fish_midline.npz


@dataclass
class Config:
    # The paper's data folder (read only), the folder that holds data_processing/.
    # None: not set; main() stops with instructions.
    source_dir: Path = None
    age_dpf: int = 15
    date: str = "13Jun24"
    fish: int = 3
    run: int = 7
    frame_start: int = 105_000     # first frame of the window (frame index in the run file)
    n_frames: int = 30_000         # window length: 120 s at 250 frames/s
    include_lab_midline: bool = False   # True: also store midline_lab_mm (float32, +5 MB)
    gap_threshold_ms: float = 7.0   # a time step above this counts as a gap (dropped frame(s))
    hash_pose_file: bool = True    # also hash POSE.h5 (2.7 GB, a few seconds) for the report
    out_dir: Path = EXAMPLE_DIR / "data"
    report_dir: Path = EXAMPLE_DIR / "results"

    @property
    def run_id(self) -> str:
        """ID of the paper: age_date_fish_run."""
        return f"{self.age_dpf}_{self.date}_{self.fish}_{self.run}"

    @property
    def run_file(self) -> Path:
        return (self.source_dir / "data_processing" / "data_input" / f"fs_{self.age_dpf}dpf_{self.date}"
                / f"fish_{self.fish}" / "postprocessed_runs" / f"run{self.run}_postprocessing.h5")

    @property
    def pose_file(self) -> Path:
        return self.source_dir / "data_processing" / "data_output" / "POSE.h5"


CONFIG = Config()


def read_window(cfg: Config) -> dict:
    """Read the window of frames from the run file (lazy slices, nothing else is loaded)."""
    window = slice(cfg.frame_start, cfg.frame_start + cfg.n_frames)
    with h5py.File(cfg.run_file, "r") as f:   # read-only
        post = f["post-processing"]
        n_run = post["tvals"].shape[0]
        if cfg.frame_start + cfg.n_frames > n_run:
            raise ValueError(f"window ends after the run ({n_run} frames)")
        midline_lab = np.stack([post["X_spline"][window], post["Y_spline"][window]], axis=-1)
        body64 = post["spline_mm_zero"][window]   # float64 as recorded
        data = dict(
            frame_index=np.arange(window.start, window.stop, dtype=np.int32),
            time_s=post["tvals"][window],
            centroid_xy_mm=np.stack([post["X"][window], post["Y"][window]], axis=-1).astype(np.float32),
            orientation_deg=post["orient"][window].astype(np.float32),
            midline_body_mm=body64.astype(np.float32),
            fps=np.array(f["exp/fps"][0], dtype=np.float32),
            mm_per_pixel=np.array(f["exp/mm_per_pix"][0], dtype=np.float32),
        )
    # A frame is missing if any midline coordinate is NaN, in either frame
    # (decided on the float64 values, before the conversion to float32).
    data["missing"] = (np.isnan(midline_lab).any(axis=(1, 2)) | np.isnan(body64).any(axis=(1, 2)))
    if cfg.include_lab_midline:
        data["midline_lab_mm"] = midline_lab.astype(np.float32)
    data["n_frames_run"] = np.array(n_run)
    return data


def npz_bytes(data: dict) -> bytes:
    """The compressed npz as bytes (numpy writes fixed zip time stamps, so the bytes are reproducible)."""
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **data)
    return buffer.getvalue()


def write_npz(payload: bytes, path: Path, overwrite: bool) -> str:
    """Write unless an existing file differs and overwrite is False (same rule as write_text_if_changed)."""
    if path.exists():
        if path.read_bytes() == payload:
            print(f"Unchanged: {path} already holds exactly this extraction (not rewritten)")
            return "unchanged"
        if not overwrite:
            print(f"NOT written: {path} exists and differs; set OVERWRITE_DATA = True to replace it")
            return "not written"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    print(f"Wrote {path}")
    return "written"


def main(cfg: Config = CONFIG, overwrite: bool = OVERWRITE_DATA) -> None:
    if cfg.source_dir is None:
        raise SystemExit(
            "make_fish.py: Config.source_dir is not set. Set it to the folder of the paper's data that holds "
            "data_processing/. The paper's code and data (Coraggioso et al. 2026) are on Zenodo: https://doi.org/10.5281/zenodo.17650136. "
            "The figure scripts do not need this: fish/data/fish_midline.npz is already in the repository.")
    data = read_window(cfg)
    n_run = int(data.pop("n_frames_run"))
    payload = npz_bytes(data)
    path = cfg.out_dir / "fish_midline.npz"
    outcome = write_npz(payload, path, overwrite)

    t, v = data["time_s"], data["missing"]
    log = Report()
    log.rule(f"Lecture 11: fish extraction, run {cfg.run_id}")
    log(f"  source run file : {cfg.run_file.name} (sha256 {file_sha256(cfg.run_file)})")
    if cfg.hash_pose_file:
        log(f"  POSE.h5         : read for documentation only (sha256 {file_sha256(cfg.pose_file)})")
    log(f"  run             : {n_run} frames; window frames {cfg.frame_start} to "
        f"{cfg.frame_start + cfg.n_frames - 1} ({cfg.n_frames} frames)")
    log(f"  time            : {t[0]:.4f} to {t[-1]:.4f} s ({t[-1] - t[0]:.2f} s); "
        f"median step {np.median(np.diff(t)) * 1e3:.3f} ms, largest {np.diff(t).max() * 1e3:.1f} ms")
    log(f"  frame rate      : {float(data['fps']):g} frames/s (nominal); {float(data['mm_per_pixel']):g} mm/pixel")
    log(f"  missing frames  : {int(v.sum())} of {len(v)} ({100 * v.mean():.3f} %)")
    body = data["midline_body_mm"].astype(np.float64)
    length = np.linalg.norm(np.diff(body, axis=1), axis=2).sum(axis=1)
    log(f"  body length     : {np.nanmean(length):.3f} mm (mean of the summed segment lengths, non-missing frames)")
    # Gaps: time steps above gap_threshold_ms (dropped frames); step k is between frames k and k + 1 of the window.
    step_ms = np.diff(t) * 1e3
    gaps = np.where(step_ms > cfg.gap_threshold_ms)[0]
    median_ms = np.median(step_ms)
    log(f"  gaps            : {len(gaps)} time steps above {cfg.gap_threshold_ms:g} ms "
        f"({int((step_ms > 10).sum())} above 10 ms, {int((step_ms > 20).sum())} above 20 ms, "
        f"{int((step_ms > 100).sum())} above 100 ms); dropped frames estimated as round(step / median step) - 1")
    log("  gap list        : frame_before, frame_after, time_before_s, step_ms, dropped_frames")
    for k in gaps:
        log(f"    {int(data['frame_index'][k])}, {int(data['frame_index'][k + 1])}, {t[k]:.4f}, "
            f"{step_ms[k]:.1f}, {int(round(step_ms[k] / median_ms)) - 1}")
    log(f"  output          : {path.relative_to(EXAMPLE_DIR.parent)} ({outcome}); {len(payload) / 1e6:.2f} MB")
    log(f"  npz sha256      : {file_sha256(path) if path.exists() else 'n/a'}")
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.report_dir / "make_fish.txt")


if __name__ == "__main__":
    main()
