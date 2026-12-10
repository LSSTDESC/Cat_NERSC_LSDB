"""Sky plot of the localization contours with the ranked galaxies on top."""

from __future__ import annotations

import logging
from pathlib import Path

import astropy_healpix as ah
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from .skymap import GWSkymap

log = logging.getLogger(__name__)

#: A gnomonic zoom is already noticeably stretched at this radius; beyond it
#: the projection is not worth using at all.
_MAX_ZOOM_RADIUS_DEG = 30.0

#: Beyond this radius from the centre an orthographic globe is compressed into
#: its limb (the scale goes as cos of the distance from centre), so a region
#: reaching further is better off on an all-sky projection.
_MAX_GLOBE_RADIUS_DEG = 60.0

#: How much room to leave around the region inside its frame.
_FRAME_PADDING = 1.15

#: Fraction of the region's probability a frame has to contain.  Sizing on the
#: full extent instead lets one stray cell blow the frame up -- GW190814 has a
#: faint lobe 12 deg from a 2.4 deg main lobe -- while sizing on r90 cuts real
#: structure off.
_FRAME_COVERAGE = 0.99

#: Galaxy count the marker sizes below are tuned for.  A sparse field needs a
#: bigger floor or its faint galaxies render as specks; a crowded one needs a
#: smaller one or they merge.  Only the floor is scaled -- the top of the
#: range marks the best candidates and should not move with the field.
_MARKER_REFERENCE_COUNT = 7500.0
_MARKER_FLOOR_SCALE = (1.0, 2.5)

#: Margin left around the region when the frame is cropped to it, as a
#: fraction of the cropped span.
_CROP_PADDING = 0.06

#: How concentrated the region has to be before its centroid means anything.
#: The mean unit vector of cells spread over much of the sky points into the
#: sphere and comes back out as an arbitrary direction, so fall back to the
#: posterior peak below this.  Those regions get an all-sky projection, which
#: ignores the centre, so the fallback only has to be harmless.
_CENTROID_MIN_NORM = 0.2

#: Dynamic range of the galaxy colour scale.  prob_host spans many decades in
#: a large region, and stretching the colour map over all of them leaves
#: everything but the single best galaxy black.
DEFAULT_COLOR_DECADES = 3.0


def _credible_level_table(skymap: GWSkymap) -> Table:
    """Multi-order table of greedy credible levels, in per cent."""
    rank = np.empty(len(skymap.prob), dtype=np.int64)
    rank[skymap._density_order] = np.arange(len(skymap.prob))
    return Table(
        {
            "UNIQ": np.asarray(skymap.table["UNIQ"]),
            "CLS": 100.0 * skymap._cum_prob[rank],
        }
    )


def _enclosing_centre(vectors: np.ndarray, iterations: int = 64) -> np.ndarray:
    """Unit vector minimising the largest angle to any column of ``vectors``.

    The Badoiu-Clarkson step for the 1-centre: repeatedly nudge the centre a
    shrinking fraction of the way towards whatever point is currently furthest
    from it.  The plain centroid is not good enough here because multi-order
    cells differ in area by orders of magnitude, so counting cells pulls the
    centre into whichever lobe happens to be tiled most finely.
    """
    centre = vectors.mean(axis=1)
    centre /= np.linalg.norm(centre)
    for step in range(1, iterations + 1):
        furthest = vectors[:, np.argmin(centre @ vectors)]
        centre = centre + (furthest - centre) / (step + 1)
        centre /= np.linalg.norm(centre)
    return centre


def crop_to_region(ax, core, padding: float = _CROP_PADDING) -> bool:
    """Shrink a zoom frame to the region's footprint.  True if it cropped.

    The zoom frame is square because it is defined by a radius, but a
    localization rarely is -- GW190814's two lobes lie on a diagonal, leaving
    the opposite corners empty.  Cropping to the projected bounding box of the
    region buys back that space.  The axes keep an equal aspect, so the figure
    ends up the shape of the region rather than the shape of the frame.
    """
    x, y = ax.wcs.world_to_pixel_values(core.ra.deg, core.dec.deg)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 2:
        return False
    x, y = x[good], y[good]

    xlim, ylim = sorted(ax.get_xlim()), sorted(ax.get_ylim())
    span = max(x.max() - x.min(), y.max() - y.min(), 1e-6)
    pad = padding * span
    new_x = (max(xlim[0], x.min() - pad), min(xlim[1], x.max() + pad))
    new_y = (max(ylim[0], y.min() - pad), min(ylim[1], y.max() + pad))
    if new_x[1] <= new_x[0] or new_y[1] <= new_y[0]:
        return False
    ax.set_xlim(*new_x)
    ax.set_ylim(*new_y)
    return True


def region_geometry(skymap: GWSkymap, level: float) -> dict:
    """Where the credible region sits and how far it spreads.

    Returns the posterior maximum, probability-weighted percentiles of the
    angular distance from it, and the full extent.  The peak -- not the
    barycentre -- is the useful centre: the barycentre of a three-lobed
    all-sky arc lands in empty sky between the lobes.
    """
    sel = skymap._density_order[: skymap._n_cells_for(level)]
    peak_idx = sel[0]
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[sel].astype(np.int64),
        ah.level_to_nside(skymap.level[sel]),
        order="nested",
    )
    peak = SkyCoord(lon[0], lat[0])
    sep = peak.separation(SkyCoord(lon, lat)).to_value(u.deg)

    weight = skymap.prob[sel]
    order = np.argsort(sep)
    sorted_sep = sep[order]
    cumulative = np.cumsum(weight[order]) / weight.sum()

    def index_for(fraction: float) -> int:
        return min(int(np.searchsorted(cumulative, fraction)), len(sorted_sep) - 1)

    def radius_for(fraction: float) -> float:
        """Distance from the peak enclosing ``fraction`` of the region."""
        return float(sorted_sep[index_for(fraction)])

    # Frame the part of the region that carries the probability, centred on
    # that part rather than on the peak.  The peak is the right centre only
    # when it is also the middle: GW190814's peak sits in one lobe with a
    # second 12 deg away, and centring there wastes three quarters of a frame
    # wide enough to hold both.
    core = SkyCoord(lon, lat)[order[: index_for(_FRAME_COVERAGE) + 1]]
    vectors = np.asarray(core.cartesian.xyz.value, dtype=float).reshape(3, -1)
    if np.linalg.norm(vectors.mean(axis=1)) >= _CENTROID_MIN_NORM:
        x, y, z = _enclosing_centre(vectors)
        centre = SkyCoord(
            ra=np.rad2deg(np.arctan2(y, x)) * u.deg,
            dec=np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0))) * u.deg,
        )
        frame_radius = float(centre.separation(core).to_value(u.deg).max())
    else:
        centre, frame_radius = peak, radius_for(_FRAME_COVERAGE)

    return {
        "peak": peak,
        "peak_index": int(peak_idx),
        "centre": centre,
        "core": core,
        "r50_deg": radius_for(0.5),
        "r90_deg": radius_for(0.9),
        "r_frame_deg": frame_radius,
        "extent_deg": float(sep.max()),
    }


#: Units for the right-ascension axis.  ligo.skymap registers an "astro
#: <units> <projection>" variant for each; without the units it falls back to
#: hourangle, which is why this is always spelled out below.
RA_UNITS = ("degrees", "hours")


def choose_projection(
    skymap: GWSkymap,
    level: float,
    projection: str = "auto",
    ra_units: str = "degrees",
) -> dict:
    """Axes arguments for a projection that actually fits the region."""
    if ra_units not in RA_UNITS:
        raise ValueError(f"ra_units must be one of {RA_UNITS}, not {ra_units!r}")
    geom = region_geometry(skymap, level)
    extent, r90, peak = geom["extent_deg"], geom["r90_deg"], geom["peak"]
    centre = geom["centre"]
    # The radius the frame has to hold, which is what decides the projection.
    # Choosing on the raw extent instead sends a compact region to a globe as
    # soon as one faint cell sits far from the rest, and a globe is a whole
    # hemisphere: GW190814's 19 deg^2 filled 3% of its width.
    needed = max(_FRAME_PADDING * geom["r_frame_deg"], 0.5)

    if projection == "auto":
        if needed <= _MAX_ZOOM_RADIUS_DEG:
            projection = "zoom"
        elif needed <= _MAX_GLOBE_RADIUS_DEG:
            projection = "globe"
        else:
            projection = "mollweide"

    args = {"projection": f"astro {ra_units} {projection}"}
    if projection in ("globe", "zoom"):
        args["center"] = centre
    if projection == "zoom":
        radius = float(np.clip(needed, 0.5, _MAX_ZOOM_RADIUS_DEG))
        args["radius"] = radius * u.deg
        if radius < geom["r_frame_deg"]:
            log.warning(
                "The %.0f%% region needs a %.1f deg radius to show %.0f%% of its "
                "probability, but a zoom frame caps at %.1f deg; part of it will be "
                "off-frame -- use --plot-projection globe or mollweide to see all of it",
                100 * level,
                geom["r_frame_deg"],
                100 * _FRAME_COVERAGE,
                radius,
            )
    log.info(
        "Localization peaks at (%.3f, %+.3f), framed on (%.3f, %+.3f); "
        "%.0f%% of it within %.1f deg "
        "(90%% within %.1f deg of the peak, full extent %.1f deg); using '%s'",
        peak.ra.deg,
        peak.dec.deg,
        centre.ra.deg,
        centre.dec.deg,
        100 * _FRAME_COVERAGE,
        geom["r_frame_deg"],
        r90,
        extent,
        args["projection"],
    )
    return args


def orient_axes(ax) -> bool:
    """Name and pin the sky axes of a zoom frame.  True if it took effect.

    WCSAxes chooses each coordinate's spine automatically, and on the
    rectangular zoom frame it runs right ascension along the *top* -- straight
    through the title.  Pin it to the bottom instead.

    A globe's frame is elliptical: it has no bottom or left spine, so asking
    for one silently drops its tick labels rather than moving them, and an axis
    label placed on it lands in the middle of the sphere on top of the data.
    Leave that frame alone -- its tick labels along the meridians already say
    which axis is which.
    """
    if "b" not in ax.coords.frame:
        return False
    lon, lat = ax.coords[0], ax.coords[1]
    lon.set_axislabel("Right ascension", minpad=0.8)
    lon.set_ticklabel_position("b")
    lon.set_axislabel_position("b")
    lat.set_axislabel("Declination", minpad=0.8)
    lat.set_ticklabel_position("l")
    lat.set_axislabel_position("l")
    return True


def freest_offset(fx, fy, placed, offsets, axes_w_pt, axes_h_pt, min_clearance=0.02):
    """Where to put a label, in points, given the labels already placed.

    ``fx``/``fy`` are the anchor in axes fractions and ``placed`` holds the
    label centres already chosen, in the same units, so the decision does not
    depend on the save dpi.  ``min_clearance`` is how much room a rank number
    needs, also as a fraction of the axes -- roughly 8 pt on a 540 pt axis.
    """

    def clearance(offset):
        cx, cy = fx + offset[0] / axes_w_pt, fy + offset[1] / axes_h_pt
        return min((np.hypot(cx - ox, cy - oy) for ox, oy in placed), default=np.inf)

    # Every label keeps the same position relative to its own ring unless it
    # would actually collide with another: maximising clearance unconditionally
    # lets a label on the far side of the frame shunt an isolated one into some
    # arbitrary quadrant, which reads as noise.
    if clearance(offsets[0]) >= min_clearance:
        return offsets[0]
    return max(offsets, key=clearance)


def plot_ranking(
    skymap: GWSkymap,
    table,
    output: str | Path,
    contour_levels=(0.5, 0.9),
    projection: str = "auto",
    ra_units: str = "degrees",
    prob_column: str = "prob_host",
    cmap: str = "plasma",
    color_decades: float = DEFAULT_COLOR_DECADES,
    label_top: int = 5,
    plot_top: int | None = None,
    dpi: int = 200,
    figsize: tuple[float, float] | None = None,
    subtitle: str = "",
):
    """Plot the localization contours with the ranked galaxies coloured by probability.

    Parameters
    ----------
    skymap
        The event localization.
    table
        The ranked table from :func:`gwhost.ranking.output_columns`; needs
        ``ra``, ``dec`` and ``prob_column``.
    output
        Where to write the figure.  Format follows the file extension.
    contour_levels
        Sky credible levels to outline, as fractions.
    projection
        ``auto`` picks between an all-sky Mollweide, a globe and a zoom based
        on how far the credible region actually spreads.  Otherwise one of
        ``mollweide``, ``aitoff``, ``globe``, ``zoom``.
    ra_units
        Units for the right-ascension axis: ``degrees`` by default, or
        ``hours`` for the sexagesimal convention.
    prob_column
        Which column to colour by -- ``prob_host`` by default, or
        ``prob_host_3d_only`` to see the ranking without the weights.
    color_decades
        Decades of probability spanned by the colour scale, below the best
        galaxy.  Galaxies fainter than that are clipped to the bottom colour.
    label_top
        Annotate this many top-ranked galaxies by name.  0 disables.
    plot_top
        Plot only this many top-ranked galaxies.  ``None`` plots all of them.
    """
    import matplotlib.patheffects as path_effects
    import matplotlib.pyplot as plt
    from ligo.skymap import plot as ligo_plot  # noqa: F401  registers projections
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    output = Path(output)
    for col in ("ra", "dec", prob_column):
        if col not in table.columns:
            raise ValueError(
                f"Column {col!r} is not in the ranked table (have: {list(table.columns)})"
            )

    galaxies = table
    if plot_top is not None:
        galaxies = galaxies.head(plot_top)
    # Draw faint galaxies first so the best candidates end up on top.
    galaxies = galaxies.sort_values(prob_column, ascending=True)

    ra = galaxies["ra"].to_numpy(dtype=float)
    dec = galaxies["dec"].to_numpy(dtype=float)
    prob = galaxies[prob_column].to_numpy(dtype=float)
    good = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(prob) & (prob > 0)
    if not good.any():
        raise ValueError(f"No galaxies with a positive {prob_column} to plot")
    ra, dec, prob = ra[good], dec[good], prob[good]

    widest = max(contour_levels)
    axes_args = choose_projection(skymap, widest, projection, ra_units=ra_units)

    all_sky = "mollweide" in axes_args["projection"] or "aitoff" in axes_args["projection"]
    if figsize is None:
        figsize = (11.0, 6.0) if all_sky else (8.0, 7.5)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(**axes_args)
    ax.grid(color="0.85", linewidth=0.4)
    if "zoom" in axes_args["projection"]:
        crop_to_region(ax, region_geometry(skymap, widest)["core"])
    # AutoScaledWCSAxes autoscales to the data, and a multi-modal localization
    # puts galaxies far outside a globe or zoom frame -- left alone, the axes
    # grow to contain them and the saved figure balloons to hundreds of
    # megapixels.  Freeze the frame at what the projection defines.
    frame_xlim, frame_ylim = ax.get_xlim(), ax.get_ylim()
    ax.set_autoscale_on(False)

    def in_frame(world_ra, world_dec):
        """Which of these coordinates the projection frame actually shows."""
        if all_sky:
            return np.ones(np.shape(world_ra), dtype=bool)
        x, y = ax.wcs.world_to_pixel_values(world_ra, world_dec)
        return (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= min(frame_xlim))
            & (x <= max(frame_xlim))
            & (y >= min(frame_ylim))
            & (y <= max(frame_ylim))
        )

    if not all_sky:
        orient_axes(ax)

    # --- localization -------------------------------------------------
    # Shade the credible regions so the localization reads as an area even
    # where no catalogue galaxy landed, then outline it.  Both go *under* the
    # galaxies, but the outlines are re-drawn on top further down: with tens of
    # thousands of markers the region is otherwise completely papered over.
    levels_pct = [100.0 * lv for lv in sorted(contour_levels)]
    cls_table = _credible_level_table(skymap)
    ax.contourf_hpx(
        (cls_table, "ICRS"),
        order="nearest-neighbor",
        levels=[0.0, *levels_pct],
        # Light enough that a dark low-probability marker still reads against
        # it: the galaxies carry the colour information, the shading only has
        # to show the region's shape where no galaxy landed.
        colors=["0.83", "0.92", "0.96", "0.98"][: len(levels_pct)],
        zorder=0,
    )

    # --- galaxies -----------------------------------------------------
    vmax = float(prob.max())
    vmin = vmax / 10.0**color_decades
    norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
    # Size tracks probability too: colour alone does not make the best
    # candidates findable among tens of thousands of markers.
    scaled = np.clip((np.log10(prob) - np.log10(vmin)) / color_decades, 0.0, 1.0)
    s_min, s_max = (1.2, 34.0) if all_sky else (4.0, 85.0)
    s_min *= float(
        np.clip(np.sqrt(_MARKER_REFERENCE_COUNT / max(len(prob), 1)), *_MARKER_FLOOR_SCALE)
    )
    sizes = s_min + (s_max - s_min) * scaled**2.5

    points = ax.scatter(
        ra,
        dec,
        transform=ax.get_transform("world"),
        c=prob,
        norm=norm,
        cmap=cmap,
        s=sizes,
        linewidths=0.0,
        edgecolors="none",
        zorder=5,
    )

    # Outlines last, over the galaxies, so the credible boundary stays legible.
    styles = ["-", "--", ":", "-."][: len(levels_pct)]
    ax.contour_hpx(
        (cls_table, "ICRS"),
        order="nearest-neighbor",
        levels=levels_pct,
        colors="black",
        linewidths=0.9,
        linestyles=styles,
        zorder=8,
    )
    # A legend rather than inline contour labels: a ragged multi-modal MOC has
    # many contour segments, and clabel puts a label on every one of them.
    handles = [
        Line2D(
            [], [], color="black", linewidth=0.9, linestyle=st,
            label=f"{lv:g}% credible region",
        )
        for lv, st in zip(levels_pct, styles, strict=True)
    ]

    if all_sky:
        cbar = fig.colorbar(
            points, ax=ax, orientation="horizontal", shrink=0.55, pad=0.07,
            aspect=40, extend="min",
        )
    else:
        cbar = fig.colorbar(
            points, ax=ax, orientation="vertical", shrink=0.55, pad=0.02,
            aspect=16, extend="min",
        )
    # A distance-free catalogue is ranked on the sky posterior, and the
    # colourbar must not claim otherwise.
    cbar.set_label(_prob_label(prob_column, "dp_dv" in table.columns), fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    # --- the best candidates ------------------------------------------
    # Ring + rank number on the sky, names in a key under the figure.  Putting
    # the names on the sky collides as soon as two top candidates are close,
    # which is exactly what happens in a multi-modal localization.
    if label_top:
        skipped = 0
        # The top candidates of a well-localized event sit on top of each
        # other, so a fixed label offset stacks the rank numbers into an
        # illegible blob.  Place each one in the free-est of eight directions.
        pos = ax.get_position()
        fig_w_pt, fig_h_pt = (72.0 * s for s in fig.get_size_inches())
        axes_w_pt = max(pos.width * fig_w_pt, 1.0)
        axes_h_pt = max(pos.height * fig_h_pt, 1.0)
        span_x = abs(frame_xlim[1] - frame_xlim[0]) or 1.0
        span_y = abs(frame_ylim[1] - frame_ylim[0]) or 1.0
        nudge = 9.0 if all_sky else 12.0
        offsets = [
            (nudge, 0.4 * nudge), (nudge, -1.1 * nudge),
            (-1.6 * nudge, 0.4 * nudge), (-1.6 * nudge, -1.1 * nudge),
            (0.0, 1.2 * nudge), (0.0, -1.9 * nudge),
            (1.5 * nudge, 1.1 * nudge), (-2.0 * nudge, 1.1 * nudge),
        ]
        placed: list[tuple[float, float]] = []

        def place(world_ra, world_dec):
            """Label offset, in points, that sits furthest from earlier labels."""
            px, py = ax.wcs.world_to_pixel_values(world_ra, world_dec)
            # Work in axes fractions so the choice does not depend on the
            # save dpi: a rank number is roughly 8 pt on a ~540 pt axis.
            fx = (float(px) - min(frame_xlim)) / span_x
            fy = (float(py) - min(frame_ylim)) / span_y
            best = freest_offset(fx, fy, placed, offsets, axes_w_pt, axes_h_pt)
            placed.append((fx + best[0] / axes_w_pt, fy + best[1] / axes_h_pt))
            return best

        for _, row in table.head(label_top).iterrows():
            if not (np.isfinite(row["ra"]) and np.isfinite(row["dec"])):
                continue
            if not in_frame(np.array([row["ra"]]), np.array([row["dec"]]))[0]:
                # Listing a candidate the frame cannot show is worse than
                # omitting it: the reader looks for a ring that is not there.
                skipped += 1
                continue
            rank = int(row["rank"])
            ax.plot_coord(
                SkyCoord(row["ra"] * u.deg, row["dec"] * u.deg),
                marker="o",
                markersize=8 if all_sky else 13,
                markerfacecolor="none",
                markeredgecolor="#00c2c2",
                markeredgewidth=1.2,
                zorder=10,
                clip_on=True,
            )
            ax.annotate(
                str(rank),
                xy=(row["ra"], row["dec"]),
                xycoords=ax.get_transform("world"),
                xytext=place(row["ra"], row["dec"]),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                color="black",
                zorder=11,
                # Without clipping, a label for a galaxy outside a zoom or globe
                # frame lands far off-canvas, and bbox_inches="tight" then grows
                # the saved figure to match it.
                annotation_clip=True,
                clip_on=True,
                path_effects=[
                    path_effects.withStroke(linewidth=2.2, foreground="white")
                ],
            )
            name = (
                " ".join(str(row["name"]).split())
                if "name" in row
                else f"({row['ra']:.3f}, {row['dec']:+.3f})"
            )
            entry = f"{rank}. {name}"
            if "dist" in row and np.isfinite(row["dist"]):
                entry += f" — {row['dist']:.0f} Mpc"
            if prob_column in row and np.isfinite(row[prob_column]):
                entry += f", p = {row[prob_column]:.3g}"
            handles.append(
                Line2D(
                    [], [], color="#00c2c2", marker="o", markerfacecolor="none",
                    markeredgewidth=1.2, markersize=6, linestyle="none", label=entry,
                )
            )

        if skipped:
            log.info(
                "%d of the top %d galaxies are off-frame and left out of the legend",
                skipped,
                label_top,
            )

    ax.set_xlim(frame_xlim)
    ax.set_ylim(frame_ylim)

    legend_style = {
        "handles": handles,
        "fontsize": 7,
        "framealpha": 0.92,
        "borderpad": 0.55,
        "labelspacing": 0.4,
        "handlelength": 2.2,
    }
    # An all-sky projection leaves the corners of its bounding box empty, so the
    # legend fits inside; a zoom or globe fills its frame, so it goes underneath.
    if all_sky:
        ax.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.04), **legend_style)
    else:
        # Measure where the axis labels actually end rather than guessing an
        # offset: a hard-coded gap leaves a whitespace band under one
        # projection and overlaps the tick labels under another.
        fig.canvas.draw()
        below = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
            fig.transFigure.inverted()
        )
        fig.legend(
            loc="upper left",
            # Aligned to the plot frame, not to the tight bbox: the latter
            # includes the "Declination" label and pushes the legend off to
            # the left of everything else.
            bbox_to_anchor=(ax.get_position().x0, below.y0 - 0.012),
            bbox_transform=fig.transFigure,
            **legend_style,
        )
    if not all_sky:
        # Say what the frame actually shows, so a zoom on a wide localization
        # does not quietly look like the whole ranking.
        visible = in_frame(ra, dec)
        if not visible.all():
            log.warning(
                "%d of %d galaxies fall outside the %s frame; "
                "use --plot-projection mollweide to see all of them",
                int((~visible).sum()),
                len(ra),
                axes_args["projection"].split()[-1],
            )

    # --- annotation ---------------------------------------------------
    header = [f"{skymap.event_id}", f"{len(ra):,} candidate hosts"]
    if skymap.instruments:
        header.insert(1, skymap.instruments)
    subhead = [
        f"D = {skymap.dist_mean:.0f} ± {skymap.dist_std:.0f} Mpc",
        f"{levels_pct[-1]:.0f}% area = {skymap.credible_area_deg2(widest):,.0f} deg²",
    ]
    if subtitle:
        subhead.append(subtitle)
    ax.set_title(
        "   |   ".join(header) + "\n" + "   |   ".join(subhead),
        fontsize=10.5,
        pad=12,
        linespacing=1.5,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote plot to %s", output)
    return output


def _prob_label(column: str, in_3d: bool = True) -> str:
    localization = "3D localization" if in_3d else "sky position"
    return {
        "prob_host": f"P(host)  [{localization} × weights]",
        "prob_host_3d_only": "P(host)  [3D localization only]",
        "prob_host_2d_only": "P(host)  [sky position only]",
        "dp_dv": r"dP/dV  [Mpc$^{-3}$]",
        "prob_density_2d": r"dP/d$\Omega$  [sr$^{-1}$]",
    }.get(column, column)
