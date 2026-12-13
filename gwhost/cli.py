"""Command-line interface: ``gwhost``."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .catalogs import (
    DEFAULT_VIZIER_SERVER,
    DEFAULT_XGB_CLASS,
    REGISTRY,
    get_spec,
    open_region_catalog,
)
from .plotting import RA_UNITS
from .ranking import (
    DISTANCE_ONLY_COLUMNS,
    MAX_PHYSICAL_LOGMASS,
    WEIGHT_PRESETS,
    RankingConfig,
    area_vs_volume_counts,
    output_columns,
    rank_galaxies,
)
from .skymap import GWSkymap, default_cache_dir

log = logging.getLogger("gwhost")

EPILOG = f"""\
examples:
  # default: REGALADE inside the 90% sky region, ranked on 3D localization alone
  gwhost rank S251112cm

  # add stellar mass as a host prior, keep the 100 best, write a CSV
  gwhost rank S251112cm --weight mass --top 100 -o hosts.csv

  # 50% region, K-band luminosity weighting (GLADE+ carries 2MASS K)
  gwhost rank S251112cm --catalog glade+ --contour 0.5 --weight lum_K

  # an arbitrary expression over any catalogue or derived column
  gwhost rank S251112cm --weight "mass**0.6" --weight "where(z < 0.05, 1.0, 0.5)"

  # use a HATS catalogue instead of VizieR (the NERSC route)
  gwhost rank S251112cm --catalog-path /global/cfs/.../hats/regalade

weight presets: {", ".join(sorted(WEIGHT_PRESETS))}
catalogues:     {", ".join(sorted(set(s.name for s in REGISTRY.values())))}
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gwhost",
        description=(
            "Rank galaxies as candidate hosts of a gravitational-wave source, "
            "using the 3D localization and a galaxy catalogue queried through LSDB."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"gwhost {__version__}")
    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="repeat for debug logging"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors")
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------- rank
    rank = sub.add_parser(
        "rank",
        help="rank catalogue galaxies in an event's localization region",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    rank.add_argument(
        "event",
        help="confirmed detection (e.g. GW190814), GraceDB superevent id "
        "(e.g. S251112cm), or a path to a local skymap FITS file",
    )
    rank.add_argument(
        "--skymap-file",
        help="specific GraceDB filename to use, e.g. bayestar.multiorder.fits "
        "(default: the best available parameter-estimation map)",
    )

    loc = rank.add_argument_group("localization")
    loc.add_argument(
        "-c",
        "--contour",
        type=_credible,
        default=0.90,
        metavar="LEVEL",
        help="sky credible level to search, as a fraction or a percentage (default: 0.90)",
    )
    loc.add_argument(
        "--sky-only",
        action="store_true",
        help=(
            "rank on coincidence with the credible *area* rather than the "
            "credible volume: the sky posterior alone, with no distance "
            "pre-filter, so a galaxy on the right patch of sky counts even if "
            "it is at the wrong distance"
        ),
    )
    loc.add_argument(
        "--volume-contour",
        type=_credible,
        default=None,
        metavar="LEVEL",
        help="additionally require galaxies inside this 3D credible volume "
        "(default: no 3D cut, only the sky contour)",
    )
    loc.add_argument(
        "--dist-prob",
        type=_credible,
        default=0.9973,
        metavar="LEVEL",
        help="credible level of the marginal distance posterior used to pre-filter the "
        "catalogue on distance (default: 0.9973)",
    )
    loc.add_argument(
        "--dist-range",
        nargs=2,
        type=float,
        metavar=("MIN", "MAX"),
        help="override the distance pre-filter, in Mpc",
    )
    loc.add_argument(
        "--no-volume-level",
        action="store_true",
        help="skip the 3D credible-volume calculation (faster for very large samples)",
    )

    cat = rank.add_argument_group("catalogue")
    cat.add_argument(
        "--catalog",
        default="regalade",
        help="registered catalogue name (default: regalade)",
    )
    cat.add_argument(
        "--catalog-path",
        help="path or URL of a HATS catalogue/collection to use instead of VizieR",
    )
    cat.add_argument("--margin-cache", help="HATS margin cache path, if not part of a collection")
    cat.add_argument(
        "--max-tiles",
        type=int,
        default=96,
        help="maximum number of VizieR cone queries used to cover the region (default: 96)",
    )
    cat.add_argument(
        "--mag-limit",
        action="append",
        default=None,
        metavar="BAND:MAG",
        help=(
            "keep only sources brighter than MAG in BAND, e.g. 'r:19'. "
            "Repeat for several bands; all of them must be satisfied, and a "
            "source with no measurement in a named band is dropped. Pushed "
            "into the catalogue query, so it is also what makes a deep "
            "catalogue like DES tractable"
        ),
    )
    cat.add_argument(
        "--xgboost",
        default=None,
        metavar="CLASS",
        help=(
            "minimum DES XGBoost star/galaxy class to keep, 0 (high-confidence "
            f"star) to 4 (high-confidence galaxy); default {DEFAULT_XGB_CLASS} "
            "for a catalogue that has the classifier. Unclassified sources "
            "(EXT_XGB = -9) are dropped by any cut. 'none' keeps every source "
            "type, unclassified included"
        ),
    )
    cat.add_argument(
        "--vizier-server",
        default=None,
        metavar="HOST",
        help=(
            "VizieR mirror to try first for the cone-search route "
            f"(default: $GWHOST_VIZIER_SERVER, else {DEFAULT_VIZIER_SERVER}); "
            "if it is unreachable, every other known mirror is tried in turn"
        ),
    )
    cat.add_argument(
        "--refresh", action="store_true", help="ignore cached skymaps and VizieR results"
    )
    cat.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"cache location (default: {default_cache_dir()})",
    )

    wgt = rank.add_argument_group("ranking")
    wgt.add_argument(
        "-w",
        "--weight",
        action="append",
        default=[],
        metavar="EXPR",
        help="preset name or Python/numpy expression over catalogue and derived columns; "
        "repeat to multiply several terms together",
    )
    wgt.add_argument(
        "--weight-clip",
        type=float,
        default=None,
        metavar="PCT",
        help="cap each weight term at this percentile, e.g. 99 -- keeps a handful of "
        "very massive or very luminous galaxies from dominating the list "
        "(default: no clipping, weights are used as given)",
    )
    wgt.add_argument(
        "--max-logmass",
        type=float,
        default=None,
        metavar="LOGM",
        help=f"treat log10(M*/Msun) above this as a bad catalogue entry rather than a "
        f"galaxy mass (default: {MAX_PHYSICAL_LOGMASS}; pass a large value to disable)",
    )
    wgt.add_argument(
        "--peculiar-velocity",
        type=float,
        default=500.0,
        metavar="KM/S",
        help="peculiar-velocity distance-error floor, in km/s (default: 500)",
    )
    wgt.add_argument(
        "--dist-err-frac",
        type=float,
        default=0.0,
        help="extra fractional distance error added in quadrature (default: 0)",
    )

    cos = rank.add_argument_group("cosmology")
    cos.add_argument("-H", "--hubble", type=float, default=0.7, metavar="h", help="default: 0.7")
    cos.add_argument("--omega-m", type=float, default=0.3, metavar="Om0", help="default: 0.3")

    out = rank.add_argument_group("output")
    out.add_argument("-n", "--top", type=int, default=None, help="keep only the N best galaxies")
    out.add_argument(
        "-o",
        "--output",
        type=Path,
        help="write the ranked table to this file, honouring --top "
        "(.csv, .ecsv, .parquet, .fits, .vot, .html; format from the extension)",
    )
    out.add_argument(
        "--columns",
        default=None,
        help="comma-separated extra columns to include in the output",
    )
    plot = rank.add_argument_group("plot")
    plot.add_argument(
        "--plot",
        type=Path,
        metavar="PATH",
        help="write a sky plot of the credible contours with the galaxies coloured by "
        "probability (.png, .pdf, .svg -- format from the extension)",
    )
    plot.add_argument(
        "--plot-contours",
        type=_parse_levels,
        default=_parse_levels("50,90"),
        metavar="LEVELS",
        help="comma-separated credible levels to outline (default: 50,90)",
    )
    plot.add_argument(
        "--plot-projection",
        default="auto",
        choices=("auto", "mollweide", "aitoff", "globe", "zoom"),
        help="auto picks between all-sky, globe and zoom from how far the region "
        "actually spreads (default: auto)",
    )
    plot.add_argument(
        "--plot-color",
        default="prob_host",
        choices=(
            "prob_host",
            "prob_host_3d_only",
            "dp_dv",
            "prob_host_2d_only",
            "prob_density_2d",
        ),
        help="quantity the galaxies are coloured by (default: prob_host)",
    )
    plot.add_argument(
        "--plot-decades",
        type=float,
        default=3.0,
        help="decades of probability spanned by the colour scale, below the best "
        "galaxy (default: 3)",
    )
    plot.add_argument(
        "--plot-top",
        type=int,
        default=None,
        metavar="N",
        help="plot only the N best galaxies (default: every galaxy in the output table)",
    )
    plot.add_argument(
        "--plot-label-top",
        type=int,
        default=5,
        metavar="N",
        help="annotate the N best galaxies by name; 0 to disable (default: 5)",
    )
    plot.add_argument("--plot-dpi", type=int, default=200, help="default: 200")
    plot.add_argument(
        "--plot-cmap", default="plasma", help="matplotlib colour map (default: plasma)"
    )
    plot.add_argument(
        "--plot-ra-units",
        choices=RA_UNITS,
        default="degrees",
        help="units for the right-ascension axis (default: degrees)",
    )

    out.add_argument(
        "--print-rows",
        type=int,
        default=20,
        help="rows to print to the terminal (default: 20, 0 to suppress)",
    )

    # ------------------------------------------------------------- info
    info = sub.add_parser("info", help="show an event's localization summary and exit")
    info.add_argument(
        "event", help="GW name, GraceDB superevent id, or a local skymap FITS file"
    )
    info.add_argument("--skymap-file")
    info.add_argument("--cache-dir", type=Path, default=None)
    info.add_argument("--refresh", action="store_true")
    info.add_argument(
        "--dist-quantiles",
        type=_parse_quantiles,
        default=_parse_quantiles("5,50,95"),
        metavar="LIST",
        help=(
            "comma-separated quantiles of the marginal distance posterior, as "
            "percentages or fractions (default: 5,50,95)"
        ),
    )

    # ------------------------------------------------------------- catalogs
    sub.add_parser("catalogs", help="list the registered galaxy catalogues")

    # ------------------------------------------------------------- import
    imp = sub.add_parser(
        "import-catalog",
        help="write an all-sky distance shell of a catalogue out as HATS, for --catalog-path",
        description=(
            "Pull a distance-limited slice of a VizieR catalogue through TAP and write it "
            "as a HATS collection.  This is a full-table scan on the VizieR side and takes "
            "minutes (REGALADE 20-200 Mpc is ~614k rows in ~13 min), but it only has to be "
            "done once: afterwards every ranking run is a local moc_search."
        ),
    )
    imp.add_argument("catalog", help="registered catalogue name, e.g. regalade")
    imp.add_argument("-o", "--out", type=Path, required=True, help="output HATS directory")
    imp.add_argument("--min-dist", type=float, default=0.0, help="Mpc (default: 0)")
    imp.add_argument(
        "--max-dist",
        type=float,
        default=None,
        help="Mpc; strongly recommended -- the full catalogue is far larger than any "
        "single event needs",
    )
    imp.add_argument("--overwrite", action="store_true")

    return parser


def _parse_levels(text: str) -> tuple[float, ...]:
    """Parse a comma-separated list of credible levels, e.g. "50,90"."""
    levels = tuple(sorted({_credible(part) for part in text.split(",") if part.strip()}))
    if not levels:
        raise argparse.ArgumentTypeError(f"no usable credible levels in {text!r}")
    return levels


def _area_vs_volume_lines(ranked, level, spec, dist_range=None) -> list[str]:
    """Summary of how the credible area and the credible volume differ."""
    counts = area_vs_volume_counts(ranked, level)
    pct = 100 * level
    # The headline count is only the credible *area* when nothing has already
    # cut on distance; by default a generous shell has.
    where = f"the {pct:.0f}% credible area"
    if dist_range is not None:
        where += f", within the {dist_range[0]:.0f}-{dist_range[1]:.0f} Mpc pre-filter"
    lines = [f"# {counts['area']} {spec.name} sources in {where}"]
    if counts["volume"] is None:
        if spec.has_distance:
            lines.append(
                "#   (volume membership not computed -- --no-volume-level was given)"
            )
        else:
            lines.append(f"#   ({spec.name} has no distances, so the volume is unknowable)")
        return lines

    share = 100 * counts["volume"] / counts["area"] if counts["area"] else 0.0
    lines.append(
        f"#   {counts['volume']} of them ({share:.1f}%) are also inside the "
        f"{pct:.0f}% credible volume"
    )
    if counts["no_volume_level"]:
        lines.append(
            f"#   {counts['no_volume_level']} could not be placed in the volume "
            "(no usable distance)"
        )
    return lines


def _parse_xgb(value, spec):
    """Minimum XGBoost class to keep, or None for no cut."""
    if not spec.xgb_col:
        if value is not None:
            raise SystemExit(
                f"--xgboost needs a catalogue with the DES XGBoost classifier, and "
                f"{spec.name} has none. Try --catalog des-y6."
            )
        return None
    if value is None:
        return DEFAULT_XGB_CLASS  # a host search wants galaxies, not stars
    if str(value).strip().lower() in {"none", "off", "all"}:
        return None
    try:
        level = float(value)
    except ValueError:
        raise SystemExit(f"--xgboost {value!r}: expected 0-4 or 'none'") from None
    if not 0 <= level <= 4:
        raise SystemExit(f"--xgboost {value!r}: the class runs 0 (star) to 4 (galaxy)")
    return level


def _columns_named_in(exprs, spec) -> list[str]:
    """Catalogue columns mentioned by a weight expression or --columns.

    The HATS route reads only the columns the spec declares, so a weight
    written against a raw catalogue column -- ``-w "ClCoad >= 2"`` -- has to
    pull that column in too, or it would not be there to evaluate.
    """
    wanted = []
    for expr in exprs:
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(expr)):
            if name in spec.mag_cols.values() or name in spec.extra_cols:
                continue  # already in the spec's own set
            wanted.append(name)
    return wanted


def _parse_mag_limits(items, spec) -> dict[str, float]:
    """Turn ``["r:19", "i:20"]`` into ``{"r": 19.0, "i": 20.0}``."""
    limits: dict[str, float] = {}
    for item in items or []:
        band, sep, value = str(item).rpartition(":")
        if not sep or not band:
            raise SystemExit(
                f"--mag-limit wants BAND:MAG, e.g. 'r:19', not {item!r}. "
                f"{spec.name} has: {', '.join(sorted(spec.mag_cols)) or 'no magnitudes'}"
            )
        try:
            limits[band] = float(value)
        except ValueError:
            raise SystemExit(f"--mag-limit {item!r}: {value!r} is not a magnitude") from None
        try:
            spec.mag_column(band)
        except KeyError as exc:
            raise SystemExit(str(exc)) from None
    return limits


def _parse_quantiles(text: str) -> tuple[float, ...]:
    """Parse a comma-separated list of distance-posterior quantiles.

    Accepts percentages (``1,50,99``) or fractions (``0.01,0.5,0.99``).  A
    quantile of exactly 1 is not a finite distance, so any value >= 1 is read
    as a percentage, and the whole list is taken to be in the same units.
    """
    try:
        values = [float(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {exc}") from exc
    if not values:
        raise argparse.ArgumentTypeError(f"no usable quantiles in {text!r}")
    if max(values) >= 1.0:
        values = [value / 100.0 for value in values]
    for value in values:
        if not 0.0 < value < 1.0:
            raise argparse.ArgumentTypeError(
                f"quantile outside the open interval (0, 1): {text!r}"
            )
    return tuple(sorted(set(values)))


def _credible(text: str) -> float:
    """Accept both ``0.9`` and ``90`` for a credible level."""
    value = float(text)
    if value > 1.0:
        value /= 100.0
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"credible level out of range: {text}")
    return value


def _setup_logging(verbose: int, quiet: bool) -> None:
    level = logging.WARNING if quiet else (logging.DEBUG if verbose else logging.INFO)
    logging.basicConfig(
        level=level, format="%(levelname)-7s %(name)s: %(message)s", stream=sys.stderr
    )
    if not verbose:
        # Deliberately excludes astroquery and astropy: both install a custom
        # logger class on import, and creating their logger by name first
        # would leave them with a plain Logger and break them.
        for noisy in ("urllib3", "hats", "lsdb", "dask", "distributed", "fsspec"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def write_table(df: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix in (".csv", ".txt"):
        df.to_csv(path, index=False)
    elif suffix == ".html":
        df.to_html(path, index=False)
    elif suffix in (".ecsv", ".fits", ".vot", ".xml"):
        from astropy.table import Table

        Table.from_pandas(df).write(path, overwrite=True)
    else:
        raise SystemExit(f"Unsupported output format {suffix!r} for {path}")
    log.info("Wrote %d rows to %s", len(df), path)


def _format_table(df: pd.DataFrame, n: int) -> str:
    show = df.head(n).copy()
    float_fmt = {
        "ra": "{:.5f}",
        "dec": "{:+.5f}",
        "dist": "{:.1f}",
        "dist_err": "{:.1f}",
        "z": "{:.5f}",
        "logmass": "{:.2f}",
        "dp_dv": "{:.3e}",
        "weight": "{:.3f}",
        "prob_host": "{:.4f}",
        "cum_prob_host": "{:.4f}",
        "credible_level_2d": "{:.3f}",
        "credible_level_3d": "{:.3f}",
        "dist_offset_sigma": "{:+.2f}",
    }
    for col, fmt in float_fmt.items():
        if col in show.columns:
            show[col] = [fmt.format(v) if np.isfinite(v) else "--" for v in show[col]]
    return show.to_string(index=False, max_colwidth=26)


def cmd_catalogs(_args) -> int:
    seen = {}
    for alias, spec in REGISTRY.items():
        seen.setdefault(spec.name, {"spec": spec, "aliases": []})["aliases"].append(alias)
    for name, entry in seen.items():
        spec = entry["spec"]
        print(f"{name}")
        print(f"  {spec.description}")
        print(f"  aliases      : {', '.join(sorted(entry['aliases']))}")
        print(f"  VizieR table : {spec.vizier_table or '-'}")
        print(f"  HATS         : {spec.hats_url or '- (use --catalog-path)'}")
        if spec.has_distance:
            distance = f"{spec.dist_col} (+/- {spec.dist_err_col}), redshift {spec.z_col}"
        else:
            distance = "none -- ranked on sky position only"
        print(f"  distance     : {distance}")
        mass = spec.log_mass_col or spec.mass_col or "-"
        print(f"  stellar mass : {mass}")
        print(f"  magnitudes   : {', '.join(f'{b}={c}' for b, c in spec.mag_cols.items()) or '-'}")
        print()
    return 0


def cmd_info(args) -> int:
    skymap = GWSkymap.load(
        args.event, cache_dir=args.cache_dir, refresh=args.refresh, filename=args.skymap_file
    )
    s = skymap.summary()
    print(f"event         : {s['event_id']}")
    print(f"skymap        : {s['source']}")
    print(f"instruments   : {s['instruments'] or '-'}")
    print(f"MOC cells     : {s['n_moc_cells']} (max order {s['max_level']})")
    print(f"distance      : {s['dist_mean_mpc']:.1f} +/- {s['dist_std_mpc']:.1f} Mpc")
    print(f"50% sky area  : {s['area_50_deg2']:.1f} deg^2")
    print(f"90% sky area  : {s['area_90_deg2']:.1f} deg^2")
    quantiles = args.dist_quantiles
    for q, dist in zip(quantiles, skymap.distance_quantiles(quantiles), strict=True):
        print(f"distance {f'{100 * q:g}%':<5}: {dist:>6.1f} Mpc")
    return 0


def cmd_import(args) -> int:
    from .catalogs import import_to_hats

    spec = get_spec(args.catalog)
    if args.max_dist is None:
        log.warning(
            "No --max-dist given: importing all of %s (%s). This will be slow.",
            spec.name,
            spec.vizier_table,
        )
    import_to_hats(
        spec,
        args.out,
        dist_min=args.min_dist,
        dist_max=args.max_dist,
        overwrite=args.overwrite,
    )
    print(f"HATS collection written to {args.out}")
    print(f"Use it with:  gwhost rank <event> --catalog-path {args.out}")
    return 0


def cmd_rank(args) -> int:
    if args.volume_contour is not None and args.no_volume_level:
        raise SystemExit(
            "--volume-contour needs the 3D credible volume, which --no-volume-level skips. "
            "Pick one."
        )
    if args.volume_contour is not None and args.sky_only:
        raise SystemExit(
            "--sky-only ranks on coincidence with the credible area, and --volume-contour "
            "restricts to the credible volume. Pick one."
        )
    spec = get_spec(args.catalog)
    mag_limits = _parse_mag_limits(args.mag_limit, spec)
    xgb_min = _parse_xgb(args.xgboost, spec)
    # Checked before anything is fetched: a DES query is minutes of work to
    # throw away at the plotting step.
    if args.plot and not spec.has_distance and args.plot_color in DISTANCE_ONLY_COLUMNS:
        raise SystemExit(
            f"--plot-color {args.plot_color} needs distances, and {spec.name} has none. "
            "Use prob_host, prob_host_2d_only or prob_density_2d."
        )
    cache_dir = args.cache_dir or default_cache_dir()

    skymap = GWSkymap.load(
        args.event, cache_dir=cache_dir, refresh=args.refresh, filename=args.skymap_file
    )
    log.info(
        "%s: %s, D = %.1f +/- %.1f Mpc",
        skymap.event_id,
        skymap.instruments or "unknown instruments",
        skymap.dist_mean,
        skymap.dist_std,
    )

    moc = skymap.credible_moc(args.contour)
    log.info(
        "%.0f%% sky region: %.1f deg^2",
        100 * args.contour,
        skymap.credible_area_deg2(args.contour),
    )

    if args.sky_only:
        dist_range = None
        if args.dist_range:
            raise SystemExit("--dist-range and --sky-only contradict each other. Pick one.")
        log.info(
            "Sky-only: no distance pre-filter, so the result is every %s source in the "
            "%.0f%% credible area",
            spec.name,
            100 * args.contour,
        )
    elif not spec.has_distance:
        dist_range = None
        if args.dist_range:
            raise SystemExit(
                f"--dist-range needs a catalogue with distances, and {spec.name} has none."
            )
        log.info("No distance pre-filter: %s carries no distance or redshift", spec.name)
        if not mag_limits:
            log.warning(
                "%s is a deep survey (~120k sources per deg^2) and nothing is filtering "
                "it. This region will return millions of rows -- pass --mag-limit, "
                "e.g. --mag-limit r:19",
                spec.name,
            )
    elif args.dist_range:
        dist_range = (float(args.dist_range[0]), float(args.dist_range[1]))
        log.info("Distance pre-filter: %.1f - %.1f Mpc", *dist_range)
    else:
        dist_range = skymap.distance_range(args.dist_prob)
        log.info("Distance pre-filter: %.1f - %.1f Mpc", *dist_range)

    catalog = open_region_catalog(
        spec,
        moc,
        dist_range=dist_range,
        hats_path=args.catalog_path,
        margin_cache=args.margin_cache,
        max_tiles=args.max_tiles,
        cache_dir=cache_dir,
        refresh=args.refresh,
        server=args.vizier_server,
        mag_limits=mag_limits,
        extra_columns=_columns_named_in(
            [*(args.weight or []), *(args.columns or "").split(",")], spec
        ),
        xgb_min=xgb_min,
    )
    df = catalog.compute()
    if hasattr(df, "reset_index"):
        df = pd.DataFrame(df).reset_index(drop=True)
    log.info("%d galaxies from %s in the region", len(df), spec.name)
    if df.empty:
        raise SystemExit("No catalogue galaxies in the localization region")

    config = RankingConfig(
        credible_level=args.contour,
        volume_credible_level=args.volume_contour,
        weights=tuple(args.weight),
        peculiar_velocity=args.peculiar_velocity,
        dist_err_frac=args.dist_err_frac,
        max_logmass=(
            MAX_PHYSICAL_LOGMASS if args.max_logmass is None else args.max_logmass
        ),
        h=args.hubble,
        om0=args.omega_m,
        top=None,
        compute_volume_level=not args.no_volume_level,
        weight_clip_percentile=args.weight_clip,
        sky_only=args.sky_only,
    )
    ranked = rank_galaxies(df, skymap, spec, config)

    extra = [c.strip() for c in args.columns.split(",")] if args.columns else []
    if args.plot and args.plot_color not in extra:
        # Whatever the plot colours by has to survive into the output table.
        extra.append(args.plot_color)
    table = output_columns(ranked, spec, extra=extra)
    # What the ranking actually rests on when no weight is given.  Keyed on
    # the "localization alone" column rather than on dp_dv: a sky-only run of
    # a catalogue with distances still reports dp_dv, it just does not rank
    # on it.
    unweighted = (
        "3D localization only"
        if "prob_host_3d_only" in table.columns
        else "sky position only"
    )
    if args.top:
        table = table.head(args.top).copy()

    if args.print_rows:
        n = min(args.print_rows, len(table))
        print()
        print(
            f"# {skymap.event_id}: top {n} of {len(table)} {spec.name} galaxies "
            f"in the {100 * args.contour:.0f}% region"
        )
        weights = args.weight or [f"uniform ({unweighted})"]
        print(f"# weights: {' x '.join(weights)}")
        print(_format_table(table, n))
        print()
        head = table["prob_host"].to_numpy()
        for k in (10, 50, 100):
            if len(head) >= k:
                print(f"# top {k:>3d} galaxies carry {100 * head[:k].sum():5.1f}% of the ranking")

    # A summary of the whole ranked set, not of the printed rows, so it is
    # worth having even when the table itself is suppressed.
    for line in _area_vs_volume_lines(ranked, args.contour, spec, dist_range):
        print(line)

    if args.output:
        write_table(table, args.output)

    if args.plot:
        # Keep matplotlib headless unless the user has asked for something else.
        os.environ.setdefault("MPLBACKEND", "Agg")
        from .plotting import plot_ranking

        weights = " x ".join(args.weight) if args.weight else unweighted
        plot_ranking(
            skymap,
            table,
            args.plot,
            contour_levels=args.plot_contours,
            projection=args.plot_projection,
            ra_units=args.plot_ra_units,
            prob_column=args.plot_color,
            cmap=args.plot_cmap,
            color_decades=args.plot_decades,
            label_top=args.plot_label_top,
            plot_top=args.plot_top,
            dpi=args.plot_dpi,
            subtitle=f"{spec.name}, weights: {weights}",
        )
        print(f"Wrote plot to {args.plot}")
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose, args.quiet)
    handlers = {
        "rank": cmd_rank,
        "info": cmd_info,
        "catalogs": cmd_catalogs,
        "import-catalog": cmd_import,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
