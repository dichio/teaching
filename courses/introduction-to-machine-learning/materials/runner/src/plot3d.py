"""
The 3D pace figure of Lecture 3 (pace against distance and weekly volume),
shared by scripts/L4_runner_ols.py (the OLS plane) and
scripts/L6_runner_knn_2d.py (its optional 3D figure of the k-NN surface, in
the same box, with its own camera and labels):

- the figure size in cm, the camera presets and the box style (opaque grey
  panes, thin grid lines)
- the axis limits frozen from the training points
- manual draw order (points below a surface, the surface, points above)
- the projections of the training points and of a fitted surface onto the
  two back panes of the box

Requires materials/ on sys.path (every script in ../scripts adds it).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import numpy as np

from common.plot_style import new_figure_cm

# The 3D figures are sized here, in cm (exactly, under every backend:
# common.plot_style.new_figure_cm); the 2D figures use FIGSIZE_CM in analysis.py.
FIGSIZE_3D_CM = (14.0, 12.0)

# 3D train points without terrain: all black, whatever their side of the
# plane (points below it read as tinted by the translucent plane).
POINT_3D_KWARGS = dict(color="#000000", s=40, edgecolor="white", linewidth=0.6)
# 3D box: colour of the three background panes (fully opaque), and of the
# lines where the fitted plane intersects the two back (lateral) panes.
PANE_COLOR = "#F2F2F2"
GRID_LW_3D = 0.5   # grid lines on the 3D panes (matplotlib default: 0.8)
PROJECTION_KWARGS = dict(color="#F1A226", lw=1.5)
# Projections of the train points onto the same two back panes ("shadows").
WALL_POINT_KWARGS = dict(color="#929292", s=15, linewidth=0)   # matplotlib "dimgray"
PLANE_ALPHA = 0.35          # fitted planes (plane_style="surface"); points behind them stay readable, tinted
N_GRID_3D = 25

# 3D camera presets, name -> (elev, azim) in degrees. Each 3D figure is saved
# once per preset, with the name appended to the filename. All look at the
# plane(s) slightly from above (elev > 0), which the manual draw order
# relies on.
VIEW_PRESETS = {
    "view1": (20.0, -130.0),
    "view2": (15.0, -60.0),
    "view3": (30.0, -100.0),
}


def new_figure_3d(elev: float, azim: float):
    """Create a (fig, ax) pair with a 3D axis, sized in cm, with the given camera angles."""
    fig = new_figure_cm(*FIGSIZE_3D_CM)
    # The 3D axes fill the whole figure: mplot3d leaves generous internal
    # padding around the box anyway, so no extra figure margins are needed.
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    ax.view_init(elev=elev, azim=azim)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(PANE_COLOR, alpha=1.0)   # opaque: the wall renders as exactly PANE_COLOR
        # mplot3d's ax.grid() ignores style kwargs, so the grid line width is
        # set through each axis's style dict instead.
        axis._axinfo["grid"]["linewidth"] = GRID_LW_3D
    return fig, ax


def data_limits_3d(ax, x, y, z) -> tuple:
    """
    (xlim, ylim, zlim) autoscaled from the points (x, y, z) alone: scatter
    them once, read the limits, then remove them again (the caller redraws
    the points in depth layers and freezes these limits, possibly widening
    zlim to hold a fitted surface).
    """
    probe = ax.scatter(x, y, z)
    limits = ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
    probe.remove()
    return limits


def use_manual_draw_order(ax) -> bool:
    """
    Switch the 3D axes to manual draw order (artists drawn by zorder, i.e.
    in the order the caller assigns), instead of matplotlib's automatic
    depth sorting, which handles a translucent plane crossing a point cloud
    poorly. Returns False, with a printed warning, if this matplotlib
    version has no Axes3D.computed_zorder (default ordering is then kept).
    """
    if not hasattr(ax, "computed_zorder"):
        print("WARNING: Axes3D.computed_zorder not available in this matplotlib version; "
              "falling back to default 3D depth ordering (points may be hidden by the planes).")
        return False
    ax.computed_zorder = False
    return True


def back_panes(ax, elev: float, azim: float) -> tuple:
    """
    (x_pane, y_pane): the x and y values of the two back (lateral) panes of
    the box, i.e. those farthest from the camera, on the side opposite the
    eye direction (cos(elev)cos(azim), cos(elev)sin(azim)).
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    eye_x = np.cos(np.radians(elev)) * np.cos(np.radians(azim))
    eye_y = np.cos(np.radians(elev)) * np.sin(np.radians(azim))
    x_pane = xlim[0] if eye_x > 0 else xlim[1]   # back pane perpendicular to x
    y_pane = ylim[0] if eye_y > 0 else ylim[1]   # back pane perpendicular to y
    return x_pane, y_pane


def draw_surface_projections(ax, surface, elev: float, azim: float, n_grid: int = N_GRID_3D,
                             line_kwargs: dict = PROJECTION_KWARGS) -> list:
    """
    Draw the intersection of a fitted surface z = surface(x, y) (a function
    of broadcastable arrays) with each of the two back panes of the box:

    - pane x = x_pane: z = surface(x_pane, y), a line along y (for a plane,
      its slope is the partial effect of the y regressor)
    - pane y = y_pane: z = surface(x, y_pane), a line along x

    (The floor needs no line: the z range is widened to hold the surface,
    so it never cuts through it.) Returns the line artists, so they can be
    removed when the camera moves.
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    x_pane, y_pane = back_panes(ax, elev, azim)
    x_grid = np.linspace(*xlim, n_grid)
    y_grid = np.linspace(*ylim, n_grid)

    # zorder 0: behind everything else under the manual draw order.
    z_on_x_pane = surface(x_pane, y_grid)
    z_on_y_pane = surface(x_grid, y_pane)
    lines = ax.plot(np.full_like(y_grid, x_pane), y_grid, z_on_x_pane, zorder=0, **line_kwargs)
    lines += ax.plot(x_grid, np.full_like(x_grid, y_pane), z_on_y_pane, zorder=0, **line_kwargs)
    return lines


def draw_point_projections(ax, x_points, y_points, z_points, elev: float, azim: float) -> list:
    """
    Draw the projection of each train point onto the two back panes of the
    box, i.e. the 2D scatters pace vs y (on pane x = x_pane) and pace vs x
    (on pane y = y_pane); see back_panes(). Returns the scatter artists, so
    they can be removed when the camera moves.
    """
    x_pane, y_pane = back_panes(ax, elev, azim)

    # zorder 0: behind everything else under the manual draw order.
    return [
        ax.scatter(np.full_like(y_points, x_pane), y_points, z_points, depthshade=False, zorder=0,
                   **WALL_POINT_KWARGS),
        ax.scatter(x_points, np.full_like(x_points, y_pane), z_points, depthshade=False, zorder=0,
                   **WALL_POINT_KWARGS),
    ]
