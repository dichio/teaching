# Fish: the posture of a swimming larva (Lecture 11)

Posture data for PCA ("eigenshapes", scree plot, reconstruction, the PC1-PC2 ring of a swimming bout): a 2-minute window of one recording of one larval *Danionella cerebrum* (15 days post fertilisation) swimming freely, tracked by camera at 250 frames per second, one midline of 21 points per frame.

The data come from the paper M. Coraggioso et al., "A sensorimotor instability drives a locomotor transition during fish development", *Science Advances* 12(17), 2026, [doi:10.1126/sciadv.aec6922](https://doi.org/10.1126/sciadv.aec6922). The paper's code and data are on Zenodo: [doi:10.5281/zenodo.17650136](https://doi.org/10.5281/zenodo.17650136).

## Data

`data/fish_midline.npz` (5 MB). Read it with `np.load`. Every array has n = 30 000 frames along its first axis, in time order; nothing is smoothed, interpolated or rescaled (coordinates, heading and scale in float32, time stamps in float64). Missing values are NaN.

| Array | Shape | Unit | Content |
|---|---|---|---|
| `frame_index` | (n,) int32 | | index of the frame in the run file (105 000 to 134 999) |
| `time_s` | (n,) float64 | s | time stamp of the run file (421.33 to 542.03 s), the real stamps: the steps are not exactly 1/250 s (median 3.88 ms) and some frames were dropped, see "Time stamps" |
| `centroid_xy_mm` | (n, 2) | mm | tracked position (`X`, `Y`) of the fish, lab frame; on average 1.21 mm from the head, so it is a body centroid, not the head |
| `orientation_deg` | (n,) | degrees | heading of the fish (`orient`), as stored in the source; the head points along this direction in the lab frame |
| `midline_body_mm` | (n, 21, 2) | mm | midline, columns (x, y), in the body frame: head at the origin, tail towards +x (so the fish swims towards -x) (`spline_mm_zero`); this is the representation from which the paper computes its segment angles |
| `missing` | (n,) bool | | True where a midline coordinate is NaN in the body frame or in the lab frame (117 frames, 0.39 %, in 25 runs of consecutive frames); the frames are kept, drop them at analysis time |
| `fps` | () | frames/s | nominal frame rate, 250 (the effective rate over the window is 248.5) |
| `mm_per_pixel` | () | mm | camera scale, 0.079 |

Index 0 of the midline is the head (at the origin of `midline_body_mm`), index 20 the tail tip; the 20 segments between consecutive points have equal length (mean body length 4.87 mm, segment 0.243 mm). The body frame is the lab frame translated to the head and rotated: `body = R(-phi) (lab - lab_head)` with `phi = radians(orientation_deg) + pi`. The lab-frame midline is not stored; `include_lab_midline = True` in `scripts/make_fish.py` adds it.

## Posture

The posture of a frame is the 20 tangent angles of its body-frame midline minus their mean over the 20 segments. PCA is done in this angle space, on the frames without missing points (`~missing`, 29 883 frames); shapes are always drawn in the (X, Y) plane. `src/posture.py` converts between midlines and angles (`tangent_angles`, unwrapped along the body because a strongly curled tail reaches ±pi; `centre_angles`; `angles_to_midline`; `segment_length`).

## Scripts

| File | Does |
|---|---|
| `scripts/L11_fish_pca.py` | Lecture 11, slides 15-19: the PCA of the posture. Scree and cumulative PVE, eigenshapes and eigenfish, the decomposition of one frame and the reconstruction error against q, the decomposition built up q = 0..3 as a GIF (slide 18), and a swimming bout, the recorded midline next to its q = 3 reconstruction, 10 times slower, as a GIF (slide 19). Commented `FIGURE_SET` entries make the other figures (posture definition, loadings, residual against time, a tracking glitch, the bout in the PC1-PC2 plane). Report `results/L11_fish_pca.txt`, tables `L11_fish_pca_bouts.csv` and `L11_fish_pca_glitches.csv`. |
| `scripts/make_fish.py` | Copies the window out of the paper's run file into `data/fish_midline.npz`. Not needed to make the figures (the file is here); it needs h5py, which is not in `requirements.txt`, and `Config.source_dir` set to the paper's data folder. |

Shared code: `src/posture.py`, `src/analysis.py` (loading, the PCA with its sign convention, the bouts and their ranking, the frame choices) and `src/figures.py` (the analysis settings and the decomposition figure). The PCA itself is `common/pca.py`.

Main settings and results (details in `results/L11_fish_pca.txt`):

- PCA of n = 29 883 frames, p = 20 centred angles, centred, not standardised; the tail-segment loading of every v_k is positive. PVE 63.4, 21.3, 6.3 % (q = 3: 90.9 %); the last eigenvalue is zero up to round-off, because the centred angles of a frame sum to zero.
- The eigenshapes and eigenfish are drawn at x̄ ± a v_k with a = 1.2756 rad for every mode (the amplitude at which the largest tail-tip displacement is a fixed fraction of the body length; `eigenshape_amplitude = 1.0` gives a = 1 rad). The caption of slide 17 says x̄ ± v_k.
- The bout shown is frames 134 631 to 134 751 (484 ms, about 10 beats): of the three clean bouts of at least 400 ms whose PC1-PC2 trajectory is closest to a ring, the roundest to the eye (`bout_start_frame`; `None` takes the best by the ring metric, frames 134 226 to 134 361).
- The decomposition frame, 134 720, is the frame of that bout whose |z_k| / sqrt(lambda_k), k = 1..3, are closest to their 90th percentiles: a well-developed bend, not the extreme one. Its largest point error with q = 1, 2, 3 is 0.147, 0.084, 0.041 mm. Reconstructions are drawn in the recorded frame's body frame, so their errors are those of the shape.
- Residual with q = 3: median 0.015 mm, 99th percentile 0.069 mm. A scan for tracking errors finds 85 events, 81 of them flips of the tail-tip point; without them the PVE barely changes (64.7, 21.6, 5.3 %).

The GIFs are written through Pillow (`anim_video_format = "gif"`; `"auto"` writes MP4 when ffmpeg is installed).

## Time stamps

`time_s` holds the real stamps. A step larger than 7 ms is a gap (dropped frames; the steps otherwise vary between 3 and 6 ms). The window has 201 gaps (0.67 % of the steps, about 326 dropped frames), 40 of them above 10 ms; the largest is 143.4 ms between frames 123 511 and 123 512 (t = 495.43 s). The complete list is in `results/make_fish.txt`.

## Swimming bouts

A bout is a stretch of activity of the first principal component (PC1, in radians): its standard deviation over 13 consecutive frames (52 ms) above 0.2 (at rest 0.05 to 0.08); pieces closer than 60 ms are merged, bouts shorter than 100 ms dropped; start and end are approximate (about 25 ms). The window has 195 bouts (52 % of the time); 154 contain no gap and no missing frame. The 25 of those that last at least 400 ms, in time order (`src/analysis.py` `detect_bouts()`; ranked in `results/L11_fish_pca_bouts.csv`):

| start frame | end frame | start time (s) | duration (ms) | peak abs PC1 | PC1 peaks |
|---|---|---|---|---|---|
| 105068 | 105204 | 421.60 | 544 | 2.75 | 14 |
| 106489 | 106627 | 427.29 | 554 | 1.49 | 9 |
| 106654 | 106789 | 427.95 | 540 | 3.36 | 11 |
| 109505 | 109613 | 439.35 | 432 | 2.25 | 9 |
| 112056 | 112165 | 449.56 | 454 | 1.29 | 7 |
| 113073 | 113173 | 453.63 | 402 | 1.78 | 8 |
| 116368 | 116479 | 466.81 | 443 | 1.43 | 9 |
| 116810 | 116912 | 468.58 | 408 | 1.39 | 8 |
| 117023 | 117165 | 469.43 | 569 | 2.78 | 11 |
| 119883 | 119988 | 480.92 | 419 | 0.64 | 6 |
| 120018 | 120125 | 481.46 | 427 | 0.97 | 8 |
| 120500 | 120661 | 483.38 | 644 | 2.44 | 10 |
| 121935 | 122067 | 489.12 | 528 | 0.80 | 8 |
| 122379 | 122518 | 490.90 | 556 | 1.89 | 10 |
| 123624 | 123744 | 496.08 | 493 | 1.30 | 9 |
| 126077 | 126186 | 506.31 | 435 | 0.77 | 6 |
| 126443 | 126583 | 507.80 | 532 | 0.71 | 7 |
| 127546 | 127646 | 512.19 | 400 | 1.79 | 7 |
| 127709 | 127870 | 512.84 | 646 | 2.50 | 13 |
| 128831 | 128990 | 517.33 | 635 | 1.32 | 9 |
| 131274 | 131395 | 527.10 | 484 | 1.18 | 9 |
| 131513 | 131622 | 528.07 | 420 | 2.50 | 8 |
| 134000 | 134191 | 538.03 | 748 | 0.96 | 14 |
| 134226 | 134361 | 538.91 | 540 | 1.10 | 11 |
| 134631 | 134751 | 540.53 | 484 | 1.41 | 10 |

## Provenance

- Source: the run file `data_processing/data_input/fs_15dpf_13Jun24/fish_3/postprocessed_runs/run7_postprocessing.h5` of the paper's data, sha256 `73b7f7f99fcf0153619d3cdf99c7bbacea6fea85a3efa3dd642bdb3d42cf4a2d`: run `15_13Jun24_3_7` (age_date_fish_run), the longest of the paper's runs (1 789 317 frames, 2 h). Frames 105 000 to 134 999 are extracted, the most active 2-minute window with less than 1 % of frames with a missing midline (`frame_start` and `n_frames` in the `Config` take another window).
- The paper's `data_output/POSE.h5` holds filtered segment angles, not coordinates; it is read only to identify the run.
- `scripts/make_fish.py` writes `results/make_fish.txt` (settings, sha256 of the source and the output, the gaps) and reproduces the file byte for byte.
- The extraction does not apply the paper's later filters (removal of NaN, length outliers, head angles above 20 degrees, swapped points, spline re-fit, first point dropped). The paper's own PCA is run on 19 absolute segment angles of the filtered data.
