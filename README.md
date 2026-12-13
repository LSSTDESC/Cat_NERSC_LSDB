# Cat_NERSC_LSDB

Scripts and resources for importing catalogs to NERSC using LSDB.

## `gwhost` — ranked host-galaxy candidates for a GW event

`gwhost` takes a gravitational-wave event, pulls its 3D localization, queries a
galaxy catalogue (REGALADE by default) inside the localization region through
LSDB, and returns the galaxies as a ranked list of candidate hosts.

```bash
gwhost rank S251112cm --weight mass --top 100 -o hosts.csv
```

```
# S251112cm: top 6 of 100 regalade galaxies in the 90% region
# weights: mass
 rank       name        ra       dec  dist dist_err       z logmass     dp_dv  weight prob_host cum_prob_host credible_level_2d credible_level_3d dist_offset_sigma  rank_3d_only
    1 AGC 208589 154.08530 +16.51129 115.6     61.6 0.02687   12.23 4.148e-06 127.100    0.0200        0.0200             0.170             0.434             +0.59           867
    2    PGC4149  17.48149 -45.93113  93.6      9.6 0.02355   11.81 7.862e-06  48.304    0.0144        0.0344             0.195             0.165             +0.29           192
    3     PGC634   2.14394 -33.85846 104.5     13.6 0.02223   11.72 6.032e-06  38.656    0.0088        0.0433             0.095             0.263             +0.47           376
    4   IC 1464B 345.79602  -8.98912 103.8     17.3 0.02419   11.54 8.591e-06  25.515    0.0083        0.0516             0.061             0.149             +0.86           150
    5  NGC  3070 149.52895 +10.35977  60.2     16.9 0.01685   11.33 1.021e-05  15.903    0.0062        0.0578             0.287             0.088             -0.39            81
    6   PGC28033 146.58777  +3.07139  84.5      9.0 0.01992   11.09 1.739e-05   9.051    0.0060        0.0637             0.033             0.040             +0.85            10

# top  10 galaxies carry   8.4% of the ranking
# top  50 galaxies carry  18.9% of the ranking
# top 100 galaxies carry  27.0% of the ranking
```

34 761 REGALADE galaxies fall in the 1681 deg² 90% region of S251112cm
(D = 94 ± 29 Mpc). `rank_3d_only` shows where each galaxy sat on 3D
localization alone, so you can see exactly how much the mass prior moved it.

### Naming an event

Three forms are accepted wherever an event is asked for:

| Form | Example | Where the localization comes from |
| --- | --- | --- |
| Confirmed detection | `GW190814`, `GW230529_181500` | GWOSC resolves the name, then GraceDB or the GWTC-1 release |
| GraceDB superevent | `S251112cm` | GraceDB |
| Local file | `./run/bayestar.multiorder.fits` | read directly |

A `GW` name is looked up in the [GWOSC event
catalogue](https://gwosc.org/eventapi/), which maps it to a GraceDB id. From O3
on that is a superevent and the map comes from GraceDB — generally the
`PublicationSamples` map released with the GWTC paper. O1/O2 detections predate
superevents and map to a GraceDB *event* id, whose files need credentials, so
those come from the public [GWTC-1 data
release](https://dcc.ligo.org/P1800381/public) instead.

Give the name as GWOSC publishes it. The UTC-time suffix is only used where
two detections share a date, so it is `GW190814` but `GW230529_181500`; if you
include a suffix that the catalogue does not use, it is dropped and retried.

As a check that the whole chain works, GW170817 puts its real host first:

```bash
gwhost rank GW170817 --weight mass --top 10
```

```
 rank          name        ra       dec dist dist_err       z logmass     dp_dv weight prob_host  rank_3d_only
    1       NGC4993 197.44878 -23.38383 40.8     10.1 0.00979   10.79 6.169e-03  3.807    0.3837             2
    2        IC4197 197.01800 -23.79684 46.1      9.0 0.01015   10.96 1.514e-03  5.622    0.1391            12
    3       NGC4830 194.36626 -19.69130 41.9      7.9 0.01124   10.95 9.333e-04  5.437    0.0829            18
```

Only ten REGALADE galaxies sit in the 16 deg² 90% region, and NGC 4993 carries
38% of the ranking. On 3D localization alone it is second; the stellar-mass
prior lifts it to first.


### Plot

`--plot` writes a sky map of the credible contours with the galaxies coloured
by probability.

```bash
gwhost rank S251112cm --weight mass --plot S251112cm_sky.png
```

![Ranked host candidates for S251112cm](docs/S251112cm_sky.png)

`--plot-projection` defaults to `auto`. It sizes the frame first — the radius
needed to hold 99% of the region's probability — and picks the projection from
that: a zoom while the frame stays under 30°, a globe out to 60°, an all-sky
Mollweide beyond.

Both the radius and the centre come from the **covered region**, not from the
posterior maximum or the full extent, and this matters more than it sounds.
Sizing on the full extent lets one faint cell decide the projection: GW190814
is a 19 deg² localization with a secondary lobe 12° from a 2.4° main lobe, and
on extent it was sent to a globe — a whole hemisphere, with the data filling
3% of the width. Centring on the peak is just as bad once a region has more
than one lobe, because the peak sits inside one of them and the frame has to
grow to reach the other; the centre is instead the one that minimises the
enclosing radius. A plain centroid will not do either, since multi-order cells
differ in area by orders of magnitude and counting them drags the centre into
whichever lobe is tiled most finely.

A zoom frame is then cropped to the region's footprint, so an elongated or
two-lobed localization does not sit inside a square of empty sky. A frame that
still cannot hold the region says so, and galaxies and labels that fall
off-frame are counted in the log rather than silently dropped.

![Ranked host candidates for GW190814](docs/GW190814_sky.png)

GW190814 framed this way — both lobes, 1 346 candidates, and the top five
ringed in the main lobe.

The right-ascension axis is in **degrees**. `--plot-ra-units hours` switches it
to the sexagesimal convention.

Other knobs: `--plot-contours 50,90,99`, `--plot-color prob_host_3d_only` (to
see the ranking without the weights) or `dp_dv`, `--plot-top N`,
`--plot-label-top N`, `--plot-cmap`, `--plot-dpi`, and `--plot-decades` for how
many decades of probability the colour scale spans below the best galaxy
(default 3 — over a large region `prob_host` covers more decades than any
colour map can show).

The grey bands are the credible regions themselves. They are mostly hidden
under the galaxies in a nearby, well-catalogued event like this one, but they
are what shows the localization for a distant event where the catalogue is
sparse.

### Installation

```bash
micromamba create -f environment.yml -p ./envs/gwhost
micromamba run -p ./envs/gwhost pip install -e .
```

`ligo.skymap` on conda-forge still imports a numpy internal that numpy 2.4
removed, so `environment.yml` pins `numpy<2.4`.

### How the ranking works

The primary quantity is the **posterior probability per unit volume** at the
galaxy's position, `dp_dv`, in Mpc⁻³.

The LVK 3D localization ([Singer et al. 2016](https://arxiv.org/abs/1603.07333))
gives, along each line of sight `n`, a conditional distance posterior

```
p(r | n) = DISTNORM(n) · r² · N(r; DISTMU(n), DISTSIGMA(n)),   r > 0
```

so the volumetric density `dP/dV = ρ(n) · p(r|n) / r²` reduces to

```
dP/dV = PROBDENSITY(n) · DISTNORM(n) · N(r; DISTMU, DISTSIGMA)
```

with the `r²` cancelling exactly. `PROBDENSITY` is the posterior per steradian
in the multi-order skymap cell containing the galaxy.

The galaxy's **own distance uncertainty is marginalised over** analytically:
the galaxy distance is treated as a Gaussian likelihood truncated to `r > 0`,
and the product of two Gaussians is a third, so

```
⟨dP/dV⟩ = PROBDENSITY · DISTNORM · N(D; DISTMU, √(σ_los² + σ_gal²)) · Φ(m/s) / Φ(D/σ_gal)
```

with `s⁻² = σ_los⁻² + σ_gal⁻²` and `m = s²(DISTMU/σ_los² + D/σ_gal²)`. The two
`Φ` factors are the `r > 0` truncation; they reach the ten-per-cent level on
sightlines whose distance posterior is broad compared with its mean, so they
are not dropped. `tests/test_skymap_math.py` checks the closed form against
brute-force quadrature and against `ligo.skymap`'s own `conditional_pdf`.

`σ_gal` combines the catalogue's own distance error, a peculiar-velocity floor
(`--peculiar-velocity`, 500 km/s by default, so ≈7 Mpc at h = 0.7) and an
optional fractional term (`--dist-err-frac`).

The final score is `dp_dv × weight`, normalised so that `prob_host` sums to one
over the returned galaxies — i.e. the probability that a given galaxy is the
host *conditional on the host being one of them*. Catalogue incompleteness is
not corrected for, so `prob_host` is a ranking, not an absolute probability.

`prob_host_3d_only` and `rank_3d_only` are always carried alongside, so the
effect of any weighting can be read off directly.

### Localization region

`--contour` (default `0.90`; accepts `0.9` or `90`) sets the **greedy sky
credible region**: multi-order cells are added in order of decreasing posterior
density until the enclosed probability first reaches the requested level. The
region is turned into a MOC and handed to LSDB as the spatial query.

`--volume-contour` additionally requires galaxies to lie inside a **3D credible
volume**, computed by `ligo.skymap.postprocess.crossmatch`, so the numbers are
directly comparable to the "searched volume" figures quoted in LVK papers.
Both credible levels are reported per galaxy as `credible_level_2d` and
`credible_level_3d`.

The catalogue is also pre-filtered in distance, using the marginal distance
posterior (`--dist-prob`, default 0.9973) padded by 10%. This is what makes the
VizieR route tractable: REGALADE has 79.9M rows all-sky, but only ~614k between
20 and 200 Mpc.

#### Credible area vs credible volume

These are not the same set, and for a well-localized distant event they are not
close. Every run ends with the comparison:

```
# 1346 regalade sources in the 90% credible area, within the 134-339 Mpc pre-filter
#   623 of them (46.3%) are also inside the 90% credible volume
```

`--sky-only` gives the honest area count by dropping the distance pre-filter
entirely and ranking on the sky posterior alone, so a galaxy on the right patch
of sky counts whatever its distance:

```bash
gwhost rank GW190814 --weight mass --sky-only
```

```
# 60834 regalade sources in the 90% credible area
#   620 of them (1.0%) are also inside the 90% credible volume
```

Ninety-nine percent of the galaxies coincident with GW190814's 19 deg² patch of
sky are nowhere near it: the line of sight runs out to 2 Gpc, and the event is
at 241 Mpc. This is the whole reason the ranking is driven by `dP/dV` rather
than by sky position.

In `--sky-only` mode `prob_host` is the 2D posterior times the weights, and
`prob_host_2d_only`/`rank_2d_only` replace the 3D pair — but the distance
columns and `credible_level_3d` are still reported, since they are what the
comparison is made of. Pass `--no-volume-level` to skip the volume rendering
if you only want the area count.

One caveat on the volume number: `crossmatch` reads the volume density off a
radial grid built from the distances it is given, so a galaxy's
`credible_level_3d` shifts by ~0.005 depending on the span of the rest of the
query. It only matters for galaxies sitting on the threshold — 3 of 620 moved
across it between the two runs above.

### Weights

`--weight` takes either a preset name or a numpy expression over any catalogue
or derived column. Repeat it to multiply several terms together; each term is
normalised to unit mean before multiplying, so the terms are commensurate.

| preset | expression |
| --- | --- |
| `uniform` | `1` |
| `mass`, `stellar_mass` | `mass` (linear M⊙) |
| `logmass` | `logmass` |
| `sqrt_mass` | `sqrt(mass)` |
| `lum_K`, `lum_W1`, `lum_B` | band luminosity in L⊙ |
| `bns_rate` | `logRate` (GLADE+ only) |

Derived columns available to expressions: `dist`, `dist_err`, `z`, `mass`,
`logmass`, and `absmag_<band>` / `lum_<band>` for every magnitude the
catalogue carries. Absolute magnitudes use the adopted cosmology and, where
the catalogue provides `E(B-V)`, a Schlafly & Finkbeiner (2011) extinction
correction. Band luminosities use the solar absolute magnitudes of
Willmer (2018).

```bash
gwhost rank S251112cm --weight "mass**0.6"
gwhost rank S251112cm --weight lum_K --weight "where(z < 0.05, 1.0, 0.3)"
```

Three behaviours matter for real catalogues:

* Galaxies **missing** a weight's input keep their place in the ranking with
  the sample median weight, rather than being silently dropped to zero —
  dropping them would mean ranking a different sample than the one asked for.
  How many that is gets logged every run, and it can be most of the sample:
  8% of REGALADE in a typical region has no `logM`, but GLADE+ only has
  `Kmag` for its 2MASS subset, so `--weight lum_K` there ran on 138 of 451
  galaxies in the 10% region of S251112cm. Read the log line before reading
  the ranking.
* Entries with **`log10(M*/M⊙) > 12.5`** are treated as having no stellar mass
  (`--max-logmass`). The most massive brightest-cluster galaxies reach ~12.3
  and REGALADE's 99.9th percentile is 11.75, so above that the entry is a
  blend, a cluster, or a bad distance. This is not cosmetic: in the 90% region
  of S251112cm, 3 of 28 165 entries with masses exceed 12.5, and the single
  `logM = 15.1` entry — 14 672nd of 30 511 on 3D localization alone — otherwise
  takes **58%** of a linear mass-weighted ranking on its own.
* Weights are otherwise used exactly as given. A linear stellar-mass weight
  still spans three decades, so `--weight-clip 99` caps each term at its 99th
  percentile if you want a further rail, and `--weight "mass**0.5"` is the
  gentler alternative. The `w_<term>` columns show what each term contributed.

Expressions are evaluated with `eval` against a namespace of numpy functions
and the catalogue columns. They are your own input, not remote data, but it is
still `eval` — do not pass in an expression you have not read.

### Catalogues

```bash
gwhost catalogs        # what is registered, with the column mapping
```

**REGALADE** (default; [Tranin et al. 2026, A&A 706, A284](https://doi.org/10.1051/0004-6361/202556896),
VizieR `J/A+A/706/A284/regalade`) — 79.9M galaxies to 2 Gpc, stellar masses
(`logM`) for 88%, ellipse fits for 80%. It carries no K magnitude; `W1mag` is
its near-infrared stellar-mass tracer, and `logM` is a more direct mass proxy
than any single band.

**GLADE+** ([Dalya et al. 2022](https://doi.org/10.1093/mnras/stac1443),
VizieR `VII/291/gladep`) — 22.5M galaxies, with real 2MASS `Kmag`, so
`--weight lum_K` is meaningful there — but only for the 2MASS subset (see
above), and it also carries `M*` and a per-galaxy BNS rate (`--weight
bns_rate`).

**DES DR2** ([Abbott et al. 2021](https://doi.org/10.3847/1538-4365/abeb66),
VizieR `II/371/des_dr2`) — 691M sources in *grizY* over 5 000 deg² of the
southern sky, to i ≈ 24.

DES is a different kind of entry from the other two, in two ways that change
what you get out of it.

*It has no redshifts.* DES measures photometry, not distance, so there is no
`dP/dV` to rank on. A catalogue registered as `distance_free` is instead
ranked on the **sky posterior alone** — `prob_host` becomes the 2D posterior
density times the weights, `prob_host_2d_only` and `rank_2d_only` replace the
3D pair, and the distance columns are left out of the table rather than
written as a column of NaN. The run says so in the log. This is a weaker
statement than a 3D ranking: it says a source sits where the event probably
is on the sky, not that it sits at the event's distance. `--volume-contour`
and `--dist-range` are refused rather than silently ignored.

*It is deep, and slow through VizieR.* DES runs at roughly 120 000 sources per
deg², so the 19 deg² region of GW190814 holds about 2.3 million of them. A
magnitude limit is in practice required — `--mag-limit r:19` takes that to
~24 000.

**Three DES entries.** `des-y6` is the one to reach for — it is the only
release with the XGBoost star/galaxy classifier, so it is the only one that
can be cut down to galaxies. `des` and `des-hats` are both DES DR2 and differ
only in how the rows are fetched, which matters enormously:

| | `des` (VizieR cones) | `des-hats` (data.lsdb.io) |
| --- | --- | --- |
| GW190814, 19 deg², `r < 19` | **failed after 690 s** (20% done) | **48 s**, 29 624 sources |
| column names | VizieR's (`RA_ICRS`, `rmag`) | DES's own (`RA`, `MAG_AUTO_R_DERED`) |
| needs `--catalog-path` | — | no, the URL is in the spec |

```bash
gwhost rank GW190814 --catalog des-hats --mag-limit r:19
```

The cone route is slow for a reason worth knowing: VizieR applies a column
filter only when *every* column is requested, and DES has 173 of them, so each
row moves two orders of magnitude more data than a REGALADE row. Requesting a
narrow column set is not a shortcut — VizieR then returns the rows
**unfiltered**, with the filtered column zeroed (38 062 rows instead of 421,
`rmag` all `0.00`). So `des` stays on all columns, drops to 4 cones per request
instead of 24, and still tends to lose the connection partway
(`ChunkedEncodingError`) on a region this size.

HATS has no such constraint: it is columnar, so the read is narrowed to the
~15 columns the ranking uses out of 215, and the spatial cut is a `moc_search`
over a partitioned catalogue with a margin cache instead of 37 overlapping
cones. `des` is kept for the bands VizieR exposes and for consistency with the
other entries, but `des-hats` is the one to use.

*It contains stars.* DES is a source catalogue, not a galaxy catalogue. In
GW190814's region at r < 19, **56% of DES sources are high-confidence stars**
and only 38% are high-confidence galaxies. See `--xgboost` below.

Both VizieR and HATS routes have been checked against each other: the same
30 511 REGALADE galaxies in the 90% region of S251112cm, with `dp_dv`, both
credible levels, the weights and `prob_host` agreeing to zero relative
difference.

### Star/galaxy separation: `--xgboost`

**DES Y6 Gold** (`--catalog des-y6`) carries DES's XGBoost star/galaxy
classifier, `EXT_XGB`, which DR2 does not. It runs 0 to 4 on the same scale as
`EXT_MASH`:

| `EXT_XGB` | meaning | share at r < 19 |
| --- | --- | --- |
| 0 | high-confidence star | 56.0% |
| 1 | likely star | 3.3% |
| 2 | ambiguous | 0.7% |
| 3 | likely galaxy | 2.4% |
| 4 | high-confidence galaxy | 37.6% |
| −9 | unclassified | 0.05% |

`--xgboost` sets the minimum class to keep and **defaults to 4**, so a DES Y6
run returns galaxies rather than a field dominated by stars:

```bash
gwhost rank GW190814 --catalog des-y6 --mag-limit r:19          # 13 091 galaxies
gwhost rank GW190814 --catalog des-y6 --mag-limit r:19 --xgboost none   # 34 833 sources
```

The cut is `>=`, so `--xgboost 3` keeps likely *and* high-confidence galaxies.
`none` disables it. Unclassified sources (`EXT_XGB = −9`, written alongside
`XGB_PRED = −1`) are dropped by any cut, and counted separately in the log
from sources that were classified into a lower class. `EXT_XGB` is written
into the output table, since the default cut turns on it.

Note that the companion `XGB_PRED` runs the **other way** — it is the
probability of being a *star*, with a median of 0.9999 at `EXT_XGB = 0` and
0.00005 at `EXT_XGB = 4`. Do not read it as a galaxy probability.

`--xgboost` on a catalogue without the classifier is an error rather than a
silent no-op, so a run that you believe is cutting on it always is.

### Magnitude limits

`--mag-limit BAND:MAG` keeps only sources brighter than `MAG` in `BAND`:

```bash
gwhost rank GW190814 --catalog des --mag-limit r:19
gwhost rank S251112cm --mag-limit W1:14 --weight lum_w1
```

Repeat it for several bands — every limit must be satisfied. The band names
are the catalogue's own, as `gwhost catalogs` lists them.

A source with **no measurement** in a named band is dropped, not kept: an
unmeasured source is not a source known to be bright. The log says how many
went each way, so a catalogue that simply does not carry that band for most
of its rows is visible rather than silent.

The cut is pushed into the query — a VizieR `column_filters` entry, or a HATS
`query` — rather than applied to the rows on the way out, which is what makes
a deep catalogue usable at all. It is part of the cache key, so changing the
limit re-queries instead of returning the previous cut.

### Catalogue access: VizieR vs HATS

Neither REGALADE nor GLADE+ is currently available in HATS form — not on
[data.lsdb.io](https://data.lsdb.io/hats/) and not in the CDS
[VizieR HATS service](https://vizcat.cds.unistra.fr/hats), whose list is
survey catalogues (Gaia, 2MASS, SDSS, Pan-STARRS, …). So there are two routes,
and both end in an LSDB `Catalog`, identical downstream:

**VizieR (default, no setup).** The localization MOC is degraded to the finest
HEALPix order that fits in `--max-tiles` cones, each cell is wrapped in its
circumscribed cone, and the cones are sent to VizieR's indexed cone search in
batches — with the distance range as a column filter. The cover is a superset,
so the exact MOC cut is applied to the returned rows afterwards. Results are
cached under `$GWHOST_CACHE` (default `~/.cache/gwhost`), keyed on the region
and distance range, so re-ranking with different weights costs nothing.

For the 90% region of S251112cm (1681 deg²) that is 82 cones covering
14 400 deg² — 8.6× over-coverage — which is the price of tracking a ragged MOC
with circles. Raise `--max-tiles` to trade more requests for less
over-coverage.

*Batch size.* Cones go out in batches, and VizieR answers a batch whose
response would be too large with an **empty result rather than an error** —
12 of GW190814's cones return 61 000 rows, 24 return nothing at all. Left
alone, such a batch contributes no rows, so a run where only some batches were
oversized would quietly undercount. An empty multi-cone response is therefore
treated as "too big": the batch is halved and retried, and the reduced size is
kept for the rest of the run rather than rediscovered each time. Only a
single-cone response is allowed to be genuinely empty.

*Mirror.* Queries go to **`vizier.cfa.harvard.edu`** by default. Strasbourg is
VizieR's primary, but it is also the one that goes down, and the mirrors carry
the same catalogues — two of them return byte-identical results for GW170817.
Pick another per run with `--vizier-server`, or for good by exporting
`GWHOST_VIZIER_SERVER`:

```bash
export GWHOST_VIZIER_SERVER=vizier.cds.unistra.fr
```

Known live mirrors: `vizier.cfa.harvard.edu`, `vizier.cds.unistra.fr`,
`vizier.idia.ac.za`.

*Failover.* The chosen mirror is only the first one tried. Before querying,
gwhost asks it for one row of the catalogue, and moves on to the next known
mirror if it does not answer with a VOTable: a timeout, an HTTP error, or a
"page unavailable" served with status 200 all count as down. The order is the
chosen mirror, then CfA, Strasbourg, IDIA, NAO, IUCAA and China-VO. A mirror
that fails part-way through a run is replaced the same way, and the failed
batch is asked again at the new one. `GWHOST_VIZIER_SERVER` may list several
hosts, comma-separated, to set your own order. Only when none answers does the
run stop, with an error naming every mirror and why it failed.
`query_vizier_region(..., failover=False)` sticks to the one mirror.

This covers the cone-search route only. `import-catalog` uses TAP, and only
Strasbourg runs a TAP service, so it cannot be pointed at a mirror.

Setting the mirror for *every* astroquery program on the machine, not just
`gwhost`, is a separate thing — `~/.astropy/config/astroquery.cfg`:

```ini
[vizier]
server = vizier.cfa.harvard.edu
```

**HATS (recommended for repeated use, and the NERSC route).**

```bash
gwhost rank S251112cm --catalog-path /global/cfs/cdirs/.../hats/regalade
```

`--catalog-path` accepts a HATS collection or stand-alone catalogue, local or
over https, and uses `moc_search` for the spatial cut — no over-coverage, no
network round-trips per tile. Use `--margin-cache` if the margin is not part of
the collection.

To build one, `import-catalog` pulls a distance-limited slice through VizieR's
TAP service and writes it out with `lsdb.from_dataframe(...).write_catalog()`:

```bash
gwhost import-catalog regalade --max-dist 500 -o ./hats/regalade_d500
gwhost rank S251112cm --catalog-path ./hats/regalade_d500
```

That is a full-table scan on the VizieR side, so it takes minutes — REGALADE
20–200 Mpc is 614k rows in ~13 min, then ~1 min to partition and write the
HATS collection with its margin cache — but it only has to be done once, and
the result is what you would stage on `$CFS` at NERSC. Pick `--max-dist` from
the events you care about: a 500 Mpc shell covers most BNS/NSBH alerts.

Please do not use either route to bulk-harvest CDS; the VizieR HATS service
asks the same.

### Other commands

```bash
gwhost info S251112cm     # skymap summary: instruments, distance, credible areas
gwhost catalogs           # registered catalogues and their column mapping
```

`info` reports quantiles of the sky-marginalised luminosity-distance posterior.
`--dist-quantiles` sets which ones, as percentages or fractions:

```bash
gwhost info S251112cm --dist-quantiles 1,50,99
```

```
distance      : 94.3 +/- 28.6 Mpc
distance 1%   :   34.6 Mpc
distance 50%  :   93.0 Mpc
distance 99%  :  166.2 Mpc
```

The default is `5,50,95`, the conventional 90% central interval. Because a
quantile of exactly 1 is not a finite distance, a list containing any value
`>= 1` is read as percentages — so `1,50,99` means 1%/50%/99%, and
`0.01,0.5,0.99` is the same request written as fractions.

Plot format follows the file extension (`.png`, `.pdf`, `.svg`).

As noted above, `gwhost rank` also accepts a **local skymap file** in place of
an event name, which is how to rank against a map that is not published:

```bash
gwhost rank ./my_run/bayestar.multiorder.fits
```

Output goes to `--output` in `.csv`, `.parquet`, `.ecsv`, `.fits`, `.vot` or
`.html`, chosen by extension.

### Cosmology

`h = 0.7`, `Ωm = 0.3`, flat ΛCDM by default (`--hubble`, `--omega-m`). It
enters through redshift↔distance conversion, absolute magnitudes and
luminosities, and the peculiar-velocity distance floor. It does **not** enter
`dp_dv`, which uses catalogue distances and the skymap's luminosity distances
directly.

### Tests

```bash
pytest tests/
```

The tests are offline — they use a checked-in S251112cm skymap and synthetic
catalogue tables — and are mostly cross-checks of the 3D maths against
`ligo.skymap`'s own routines and against numerical quadrature.
