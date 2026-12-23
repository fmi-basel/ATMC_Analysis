# ATMC_Analysis

A notebook-driven pipeline for extracting morphology and intensity features from segmented objects stored as **OME-Zarr plates**, and exporting results as `.csv` and `.h5ad` (AnnData) for downstream QC, filtering, and analysis.

---

## Workflow Overview

The pipeline is organized into a series of Jupyter notebooks, each handling a specific stage of the analysis:

| Notebook | Description |
|---|---|
| `1_FeatureExtraction.ipynb` | Loads plate layout Excel files and OME-Zarr data, estimates thresholds, and extracts features from segmented objects. **Main entry point.** |
| `1_FeatureLoading.ipynb` | Use *instead of* notebook 1 when features were already computed elsewhere (e.g. by a Fractal task) and are stored as feature tables inside the OME-Zarr (AnnData, Parquet, CSV or JSON). Loads and merges them rather than measuring anything. |
| `1b_Match1to1.ipynb` | Matches and merges objects between two runs by centroid proximity (e.g. pairing cells with nuclei). |
| `2_Filtering.ipynb` | Removes debris, computes outgrowth per well, then removes organoids cut off at the image border, optionally blurred ones, and outlier organoids. Every removal is recorded with its reason. |
| `3_QualityControl.ipynb` | Flags problematic wells, position effects and saturated channels, transforms and normalizes features per group, then checks batch effects, label consistency and phenotypic activity. |
| `4_DM.ipynb` | Downstream analysis: dimensionality reduction (PCA, diffusion map, UMAP, t-SNE), the features that shape an embedding, clustering, cluster profiles, naming the clusters as phenotypes and testing their shares per condition. Can run on one plate at a time and transfer the phenotype names from an already named plate. |
| `5_Plotting.ipynb` | Work in progress: currently only loads the output of notebook 4. |

Notebooks 2 → 5 each take the `.h5ad` written by the previous one, so run them in order.
Notebook 3 also tests which features change in each condition; see [Condition Statistics](#condition-statistics).

---

## Function Modules (`Functions/`)

| Module | Description |
|---|---|
| `Fcts_FE.py` | Feature extraction primitives and experiment setup parsing. |
| `Fcts_Base.py` | I/O helpers, Excel layout parsing, barcode↔folder resolution, and saving utilities. |
| `Fcts_DimRed.py` | Dimensionality reduction, clustering and phenotype shares. |
| `Fcts_Filtering.py` | Filtering functions, the galleries that show what a filter removed, and the outgrowth calculation. |
| `Fcts_Matching.py` | Matching and merging of datasets. |
| `Fcts_Plotting.py` | Plotting and visualization utilities. |
| `Fcts_QC.py` | Plate, well and staining quality control, feature transformation and normalization, batch-effect and phenotypic-activity checks, effect per feature. |

---

## Plate Layout Files (`Layout_96.xlsx`, `Layout_384.xlsx`)

Excel-based plate layout files define experimental metadata and well conditions. Exactly one
`Layout*.xlsx` must sit in the experiment folder; it is required for correct feature extraction
and annotation. Templates for both plate formats are in `PlateLayout_Templates/`.

Each file contains four plate-grid sheets plus one immunostaining table.

### The four plate-grid sheets

| Sheet | Becomes | Typical use |
|---|---|---|
| `MediumLayout` | `Medium` | Treatment / medium condition |
| `StainingLayout` | `ABs` | Which antibody mix the well was stained with — must match an **Antibody Mix** name in the immunostaining table |
| `LineLayout` | `Cell_line` | Cell line or donor |
| `OtherLayout` | `Other` | Any remaining condition. Threshold estimation and the QC plots group by this column, so this is where a **timepoint / day** belongs |

Each sheet holds one grid per plate, introduced by a `Barcode:` label cell. A well is included
in the analysis only if **all four sheets** give it a value; a well left empty everywhere is
skipped silently, and a well filled in some sheets but not others raises an error naming the
well. Wells present in the OME-Zarr but absent from the layout are never processed.

### Linking a barcode to its OME-Zarr folder

Each plate block starts with a `Barcode:` label cell followed by the barcode. Optionally add a
`Folder:` label and value on the same row to declare which OME-Zarr folder that plate lives in:

```
| Barcode: | 260429LG001ACAajACAakD10 | Folder: | acaak_d10 |
```

The hint only has to be a substring that **uniquely** identifies one OME-Zarr folder; it is
matched case-, `_`- and `-`-insensitively against the folder name first and then against the
full path (so e.g. `output/2` can disambiguate identical folder names in different parent
directories). It needs to appear in only one sheet, but repeating it is harmless as long as the
hints agree.

If no `Folder:` cell is given, the barcode itself is matched against the folder name, which is
enough whenever your OME-Zarr folders are named after their barcode. Barcodes are **never**
paired with folders by sort order: anything that cannot be resolved to exactly one folder raises
an error listing the barcodes and the available folders. `make_experiment` prints the resolved
pairing — check it before continuing.

### The immunostaining table (in `StainingLayout`)

To the right of the plate grid, a small table maps each antibody mix to the stains it carries
and the channel each stain was imaged on:

| Target | Imaging Channel | Round | Antibody Mix |
|---|---|---|---|
| DAPI | 1 | 0 | AB1 |
| KRT7 | 2 | 0 | AB1 |
| AQP5 | 3 | 0 | AB1 |

- **`Imaging Channel` is 1-based and is the channel's real position in the image**, not a rank.
  Channel 1 is the first channel of the OME-Zarr channel axis. If a channel carries no stain of
  its own — brightfield and secondary-antibody rows are filtered out, and a layout may simply
  skip a number — leave the gap: the remaining stains keep their true channel. `get_stainings`
  prints which channels were left empty.
- **The number is relative to that round's own channel axis.** In a multiplexed (4i)
  acquisition, rounds routinely differ in how many channels they carry and in which order, so
  the same fluorophore sits at a different index in different rounds. For example, a round
  imaged as `DAPI, FITC, Texas Red, Cy5` puts Cy5 on channel 4, while a round imaged as
  `DAPI, Cy5` puts Cy5 on channel **2**. Number each row for the round it belongs to, not by a
  fixed fluorophore slot. If a number exceeds the channels the round actually has, extraction
  stops and names the stain and round rather than reading the wrong channel.
- **A stain must sit on the same channel in every mix of a round.** Thresholds are stored per
  stain, so a conflict raises rather than silently using one mix's channel for the other's images.
- **`Antibody Mix`** may list several mixes separated by commas to share one row.
- **`Round`** is optional. Omit the column (or leave it at `0`) for a single-round experiment;
  give a numeric round per row for multiplexed experiments, and the stains are stored per round.
- Rows whose `Target` contains *brightfield* are ignored, as are rows whose `Type` column says
  *secondary* when that legacy column is present.

---

## Data Requirements

### OME-Zarr Plates

Your experiment folder should contain one or more OME-Zarr plate folders. They may sit in
subdirectories; `find_zarr_dirs` searches breadth-first and takes every match at the shallowest
depth where it finds any.

**Assumptions:**
- The ROI table and the label image exist in the segmentation round (commonly `0`).
- Additional rounds may be intensity-only — no labels or tables of their own. Segmentation is
  assumed identical across rounds, and all rounds must be registered onto the same pixel grid;
  a mismatch between a round's image and the segmentation mask raises an error naming the object.
- When `1_FeatureLoading` merges tables of several rounds, an object missing in one round keeps its
  metadata (plate, well, condition) and gets `NaN` for that round's features.
- A **round id is the `image_name` group inside each well**, i.e. the pipeline reads round `1`
  from `<plate>.zarr/<row>/<col>/1/`. Rounds are loaded with `ez_zarr.import_plate(..., image_name="1")`.

**Round ids need not be contiguous.** A plate whose wells contain image groups
`0, 1, 2, 3, 4, 8, 14, ... 28` is handled as-is; list exactly the ones you want in
`rounds_to_extract`.

**Scale warning for many rounds.** `compute_cross_round_pearson=True` correlates every pair of
(round, stain) intensity vectors, which grows quadratically: an 18-round panel with 57 stains
produces 1,653 correlation columns, about 40% of a ~4,000-column table. The same holds for
`double_positive_pairs = "all"` with 4 columns per pair, so list the pairs you need instead. Set
`compute_cross_round_pearson` to `False` unless you need the cross-round correlations, and expect the merged `.csv` to reach tens of GB
at that width — the `.h5ad` is the practical output.

**`file_ending`** selects which folders count as plates. It defaults to `.zarr`, which picks up
every plate. Narrow it when a folder holds several variants of the same plates and you want only
one — for example `_mip.zarr` to analyse maximum-intensity projections only.

### Excel Layout (`Layout*.xlsx`)

Place exactly one `Layout*.xlsx` in the experiment folder alongside the plates. If several are
found the pipeline warns and uses the first in natural-sort order, which is rarely what you want.

---

## Getting Started

### 1. Install uv

Choose the instructions for your operating system.

**macOS / Linux**
```bash
curl -LsSf https://astral.sh/uv/0.13.4/install.sh | sh
```

**Windows (PowerShell)**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/0.13.4/install.ps1 | iex"
```

After installation, restart your terminal and verify it worked (it should report `uv 0.13.4`):
```bash
uv --version
```

If you already have a different uv version installed, switch to the pinned one with `uv self update 0.13.4`.

### 2. Clone the Repository

```bash
git clone <your-repo-url>
cd <project-folder>
```

Make sure `pyproject.toml`, `uv.lock`, and `.python-version` are present in this folder before continuing.

### 3. Create the Environment and Install Dependencies

Run this single command on **any** OS — uv reads `.python-version`, downloads that Python version if it's not already installed, creates a `.venv` folder, and installs the exact package versions from `uv.lock`.

```bash
uv sync
```

> **On a shared Linux server (e.g. via SSH)**, where installing into the base Python is not
> permitted, use a personal conda environment instead of `.venv` — this replaces steps 3–5:
>
> ```bash
> conda create -n atmc_hcs_env python=3.13 -c conda-forge --override-channels
> conda activate atmc_hcs_env
> python -m pip install pip==26.2.2
> pip install uv==0.13.4
> export UV_PROJECT_ENVIRONMENT=$CONDA_PREFIX
> uv sync
> python -m ipykernel install --user --name=ATMC_HCS_Analysis --display-name="ATMC HCS Analysis"
> ```
>
> If `conda create` fails with a `403 FORBIDDEN` error on the `pkgs/main` channel, this is due to
> Anaconda's default channel access restrictions — using `-c conda-forge --override-channels` as
> shown above resolves this.

### 4. Activate the Environment

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
.venv\Scripts\activate
```

**Windows (Command Prompt)**
```cmd
.venv\Scripts\activate.bat
```

### 5. Register the Jupyter Kernel

With the environment activated, run:

```bash
python -m ipykernel install --user --name=ATMC_HCS_Analysis --display-name="ATMC HCS Analysis"
```

Then open the notebooks in VS Code or an existing JupyterLab and select the *ATMC HCS Analysis*
kernel. The environment itself does not include JupyterLab; if you need one, run
`uvx --from jupyterlab jupyter lab`.

### 6. Run `1_FeatureExtraction.ipynb`

Set the parameters in the user-input cells, then execute top to bottom.

**Paths and data**

```python
source              # experiment folder containing the .zarr plate(s) + Layout*.xlsx
analysis_dir        # where results go; None = same as source
file_ending         # ".zarr" — narrow it to select a subset of plates
experiment_ID       # free-text label stored on every object
table_name          # name of the ROI table inside the OME-Zarr (e.g. "organoid_ROI_table")
label_name          # name of the label image (e.g. "organoid")
```

`table_name` and `label_name` must match what is actually in your plates. If no layout well of a
plate has the table, loading stops and lists the tables that plate does contain. To see both the
table and label names of a well, run `print(ome_zarr_dict["<barcode>"].images[0])` after loading.

**Measurement settings**

```python
pyramid_level       # resolution level used for measuring; 0 = full resolution
quantiles_to_calc   # intensity quantiles computed per stain
segmentation_round  # round holding the ROI table + labels (typically 0)
rounds_to_extract   # rounds to measure intensities in, e.g. [0] or [0, 1, 2]
do_moments_features / do_skeleton_features /
do_thresholded_features / do_substructure_features /
do_crypt_intensity_features /
do_edge_intensity_features / do_focus_scores         # feature groups on/off
double_positive_pairs                                # stain pairs, e.g. [("R0__KI67", "R0__OLFM4")]; "all" or None
```

**Thresholds.** The threshold cells estimate one value per stain per round and show the
distributions plus example crops. Override any of them in the *Manual change* cell, keyed as
`"R{round}__{stain}"`:

```python
thresholds_to_change = {"R0__DAPI": 1000, "R1__EPCAM": 750}
```

List only stains that were estimated, i.e. from rounds in `rounds_to_extract`; any other key stops
the cell with a `KeyError`.

Every stain in `rounds_to_extract` needs a finite threshold before extraction starts. A missing
or `NaN` threshold would make each thresholded feature silently zero, so extraction refuses and
names the offenders instead. Either fix the value, or switch off `do_thresholded_features` and
`do_substructure_features`.

**Crypt (skeleton) settings.** Tune these in the *Test of crypt features extraction* cell and
the same values are used for the real extraction:

```python
sigma_skeleton          # smoothing of the mask before skeletonization
n_angle_determination   # pixels used to estimate each branch direction
radius_multiplier       # fraction of the max-inscribed-circle radius treated as crypt-free
```

Set `staining` (e.g. `"R0__DAPI"`) in that cell to also see each sampled organoid's staining
inside its mask, with the crypt skeleton (cyan), the crypt-free circle (green) and the organoid
outline (white) drawn on top. Only organoids from wells imaged for that staining are sampled;
`staining_cmap` and `staining_range` control how the staining is displayed.

**Staining along the crypts.** With `do_crypt_intensity_features` (needs `do_skeleton_features`),
every stain is measured along each crypt, over the full crypt width and by distance from the tip.
A crypt runs from its tip to the neck, where it enters the largest circle that fits into the
organoid. It follows the skeleton above, so tune those settings first.

```python
crypt_tip_zone    # length (µm) of the tip zone that is compared with the rest of the crypt
crypt_step        # step size (µm) of the profiles; crypts shorter than this are skipped
crypt_peak_blur   # sigma (µm) of the Gaussian blur used to find the peak area
```

The last cell plots the profiles per condition (`plot_crypt_profiles`). It also works on the
AnnData of later notebooks and then only uses the organoids that are still in it.

**Staining from the edge to the center.** With `do_edge_intensity_features`, every stain is also
measured by distance from the outer edge of the organoid, and plotted with `plot_edge_profiles`.

```python
edge_zone         # width (µm) of the edge zone that is compared with the center
edge_step         # step size (µm) of the profiles
```

---

## Outputs

`analysis_dir` gets a four-folder structure, and results land in `2_Tables/`:

```
<analysis_dir>/
├── 1_Scripts/
├── 2_Tables/     <- .csv and .h5ad outputs
├── 3_Plots/
└── 4_Results/
```

- **Per-plate `.csv`**, one per barcode, plus a merged `.csv` over all plates. Filenames carry a
  timestamp; nothing is ever overwritten.
- **Crypt profiles (`1_FeatureExtraction_CryptProfiles_*.csv`)**, one row per organoid, crypt and
  distance step: `Organoid_ID` (the row name in the feature table), `Crypt`, `crypt_length_um`,
  `distance_from_tip_um` (center of the step), `n_pixels` and one column per stain with the mean
  intensity above background. Not written if no organoid has a crypt.
- **Edge profiles (`1_FeatureExtraction_EdgeProfiles_*.csv`)**, one row per organoid and distance
  step: `Organoid_ID`, `distance_from_edge_um` (center of the step), `n_pixels` and one column per
  stain with the mean intensity above background.
- **AnnData (`.h5ad`)**, the input to notebook 2:
  - `X` — the numerical feature matrix
  - `obs` — per-object metadata: `Organoid_ID`, `Barcode`, `Well`, `Object`, `Medium`, `ABs`,
    `Cell_line`, `Other`, `PATH`, `Experiment_ID`, the ROI bounding box and centroid in µm, and
    the `Staining_R{r}_Ch{n}` columns recording which stain sat on which channel, and one
    `<stain>_focus` score per stain
  - `uns` — the configuration needed to re-open the images later: `stainings`,
    `thresholds_by_round`, `experiment_setup`, `folders` (the resolved `{barcode: folder}` map),
    `source_dir`, `table_name`, `label_name`, `pixel_spacing`, `pyramid_level`,
    `rounds_to_extract`, `segmentation_round`, `table_dir`, `plot_dir`, and `crypt_profiles` and
    `edge_profiles` (path and settings of the profile tables)
  - `layers` — added by notebook 3: `transformed` (log1p or Yeo-Johnson, applied to the features in
    `uns["transformed_features"]`), and `z_scaled`, `robust_scaled`, `minmax_scaled` computed from it

Notebooks 2 to 4 save `2_FeaturesFiltered.h5ad`, `3_QC.h5ad` and `4_DM.h5ad` (`4_DM_<plate>.h5ad`
for a single plate) to the same folder, append a number if the file exists, and add their results
to the AnnData:

| Notebook | Main additions |
|---|---|
| 2 | `uns`: `removed_organoids` (step and reason per removed organoid), `Outgrowth_DF`, `image_size` |
| 3 | `layers` as above; `uns`: `well_qc`, `position_effects`, `saturation`, `saturated_features`, `well_positions`, `radial_effects`, `batch_effects`, `label_consistency`, `phenotypic_activity`, `feature_effects` (also as `3_FeatureEffects.csv`) |
| 4 | `obsm`: embeddings such as `X_pca` and `X_umap`; `obs`: cluster labels and `phenotype`; `uns`: `feature_selection`, `phenotype_shares` (also as `4_PhenotypeShares.csv`) and `phenotype_shares_by_well` |

Each plate's extraction prints how many objects it produced and, if any were dropped, why —
for example an ROI whose mask is not a single connected component.

---

## Feature Reference

**Units.** Every length is in µm and every area in µm², derived from the pixel size at the
`pyramid_level` you measured at. The only exception is `StraightEdge_longest`, which is a pixel
count and therefore depends on `pyramid_level`. Ratios, such as the asymmetry features (distance
between centroids / √area) and `StraightEdge_longest_fraction` (share of the side of the object's
bounding box), have no unit.

**Naming.** Intensity features are prefixed with the round and stain: `R0__DAPI_mean`.
Morphology features have no prefix, because they are measured once from the segmentation round.

| Group | Features |
|---|---|
| Size / shape | `area`, `area_bbox`, `area_convex`, `axis_major_length`, `axis_minor_length`, `eccentricity`, `equivalent_diameter_area`, `extent`, `feret_diameter_max`, `perimeter`, `solidity`, `circularity`, `AxisRatio`, `aspectRatio_equivalentDiameter` |
| Convexity | `concavity`, `concavity_count`, `asymmetry` |
| Edge artefacts | `StraightEdge_longest`, `StraightEdge_longest_fraction` — high values flag objects clipped by a field border |
| Crypts | `crypt_count`, `crypt_length_total`, `crypt_length_max`, `crypt_width_middle` and `crypt_width_neck` (mean µm over the crypts), `crypt_width_ratio` (middle / neck) |
| Staining along the crypts (per stain) | `_mean_crypt` and `_mean_crypt_tip` (all crypt pixels / tip zone, minus background), `_crypt_tip_vs_rest` and `_crypt_vs_body` (-1 to 1, 0 = equal), `_crypt_peak_distance` (µm from the tip) |
| Intensity (per stain) | `_min`, `_mean`, `_max`, `_std`, `_Q{q}` over all pixels in the mask |
| Thresholded (per stain) | `_T_min/_T_mean/_T_max/_T_std/_T_Q{q}` over pixels above the stain threshold, plus `_area_T` (µm²), `_area_T_ratio`, `_asymmetry`, `_potency` (mean × thresholded area). All are 0 if no pixel is above the threshold |
| Substructure (per stain) | `_substructures_count`, `_substructures_size` (mean µm²), `_substructures_intensity` — connected components of the thresholded signal **inside** the object |
| Edge vs. center (per stain) | `_mean_edge` (edge zone, minus background), `_edge_vs_center` (-1 to 1, 0 = equal), `_relative_depth` (1 = even, below 1 = towards the edge, above 1 = towards the center) |
| Double-positive (per stain pair) | `A--B_area_T_both` (µm²), `A--B_area_T_both_ratio` (share of the organoid), `A_share_in_B` (share of the A-positive area that is also B-positive) and `B_share_in_A` |
| Focus (per stain, in `obs`) | `_focus` — sharpness, lower = more blurred. A quality measure, so not used for PCA, clustering or statistics |
| Moments | `moments-*` and `{stain}_moments_weighted-*` from `regionprops` |
| Co-localization | `R0__DAPI--R1__EPCAM_PearsonR` — Pearson correlation between every pair of (round, stain) intensity vectors within the mask |

**Staining along the crypts.** The background is the median of the pixels outside all segmented
objects in the organoid's crop. Every crypt counts equally in the organoid's value. Two regions are
compared as (A - B) / (A + B), which stays finite if a stain is absent from one of them, and is 0 if
both are within the background noise. For the peak, the staining is blurred (Gaussian,
`crypt_peak_blur`); the peak area is the connected part of the crypt around the blurred maximum that
reaches at least half of it, and its distance is the intensity-weighted mean distance of its pixels.
A uniform stain has no distinct peak and gives about half the crypt length.

These features are `NaN` for organoids without crypts, `_crypt_tip_vs_rest` also if every crypt is
shorter than the tip zone, and `_crypt_peak_distance` also if the stain is not above the noise.
Therefore `select_dimred_features` leaves them out of PCA, UMAP and clustering unless every organoid
has a value. If no control organoid of a plate has a crypt, they cannot be normalized and stay `NaN`
in the scaled layers of that plate; the raw values remain in `X`. `1_FeatureLoading` does not have
them.

**Crypt width.** The width at a point of the crypt is the diameter of the largest circle that fits into
the organoid there. `crypt_width_middle` is the median over the middle third of the crypt,
`crypt_width_neck` the narrowest place in the third next to the body. A ratio of about 1 is a tube,
above 1 a swollen crypt with a narrow neck, below 1 a crypt that widens towards the body. The width is
`NaN` without crypts, with the same consequences as above.

**Edge vs. center.** Background and (A - B) / (A + B) as for the crypts. The edge zone is `edge_zone`
wide, but at most half of the organoid's depth, so small organoids also have a center. Crypts narrower
than twice `edge_zone` belong completely to the edge. `_relative_depth` compares the mean distance of the
staining from the edge with that of all pixels and does not depend on `edge_zone`.

**Double-positive area.** Uses the stain thresholds (needs `do_thresholded_features`). If
`A_share_in_B` equals `B_area_T_ratio`, the overlap is what two independent stainings would give.
`A_share_in_B` is `NaN` if nothing is A-positive.

**Focus.** Contrast of structures of 1-2 µm relative to structures of 4-8 µm, corrected for pixel noise,
so it does not depend on the brightness. It depends on the staining pattern: compare it within one
staining only, and choose the threshold from the images in `2_Filtering`. It is `NaN` if the staining is
too weak or too even to assess.

**Maximum intensity projections.** These features describe the projected image, not the tissue in 3D:
- Cells above and below the center are projected onto it. A marker of all outer cells therefore gives an
  even profile (`_edge_vs_center` about 0) and not a bright edge, and a dim lumen marker can be hidden.
  Light loss in the depth makes the center look brighter. Compare conditions with organoids of
  similar size.
- Two markers in different cells above each other count as double-positive, so the overlap is an upper
  limit.
- Crypts pointing up or down are missed, and crypts lying above each other merge into one wider crypt.
- A sharp plane hides blurred ones, so a low focus score means that no plane was in focus.

`centroid-0` / `centroid-1` are the object's position inside its own crop. They carry no
phenotype, so they are kept in `obs` as metadata rather than fed to PCA/UMAP/clustering.

---

## Condition Statistics

| Question | Where | Result |
|---|---|---|
| Does a condition differ from the control at all? | `phenotypic_activity`, notebook 3 | `uns["phenotypic_activity"]` |
| Which features change, and how much? | `feature_effects`, notebook 3 | `uns["feature_effects"]`: effect in SDs of the control organoids with 95% confidence interval, and the means in original units |
| Does the share of a phenotype change? | `phenotype_shares`, notebook 4 | `uns["phenotype_shares"]`: shares in % and their difference |

**Test.** The replicates are the wells, not the organoids. A condition is compared with the control wells
on its plate that match in all other condition columns, and needs 2 wells and 2 such control wells. To
work with triplicates, both tests pool the spread between replicate wells over all conditions and
stabilize it over the features or phenotypes (as in limma). `changed` means FDR < 5% over all
comparisons of the table.

**Limits.**
- `plate_based` = False: the condition was only tested against the spread between wells, because it is on
  one plate or there are too few plates. A difference specific to that plate then also counts as an effect.
- A condition whose wells vary much more than the others gets too many false calls.
- With triplicates on one plate, only clear changes in phenotype shares are found (about half of the
  simulated ones, where a phenotype dropped from 50% to 20%). "Not changed" is no proof of no effect.
- Phenotype shares add up to 100% per well: if one goes up, others go down even if their number stays the
  same. Phenotypes named from clusters of the same data are fine to compare, but name them without
  looking at the conditions.
- Crypt features are compared between the organoids that have crypts.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `Could not resolve barcode -> OME-Zarr folder unambiguously` | Add a `Folder:` cell next to the listed barcode, or make an existing hint more specific. The error lists every available folder. |
| `No directories ending in '.zarr' found under ...` | Check `source` and `file_ending`. The search stops at the shallowest depth that contains any match. |
| `... have no usable threshold` | A stain has a missing or `NaN` threshold. Re-run the threshold estimation cell, set the value in `thresholds_to_change`, or disable `do_thresholded_features` and `do_substructure_features`. |
| `Stain 'X' is on imaging channel A in mix ... but on channel B in mix ...` | The same stain sits on different channels in two antibody mixes of one round. Thresholds are keyed by stain, so align the channels in the layout. |
| `declares stain '...' on imaging channel N, but the image has only M channel(s)` | An `Imaging Channel` number in the layout exceeds the channels present. Remember the numbering is 1-based. |
| `round R image has shape ... but the segmentation-round mask has shape ...` | The rounds are at different pixel sizes or are not registered onto a common grid. |
| `KeyError` in the *Manual change* cell | `thresholds_to_change` names a round that is not in `rounds_to_extract`, or a stain that round does not have. Remove that entry. |
| Wells flagged as `undecided` in notebook 3 | With 2 wells per condition, or without a majority of agreeing wells, plate QC cannot tell which well is the problem. These wells are never removed automatically; check them by eye and remove them yourself if needed. |
| `conditions not tested, no control wells with the same ...` in notebook 3 | Phenotypic activity compares a condition only with control wells on its plate that match in all other condition columns. To compare e.g. every cell line with one control line, add the column to the control: `{"Medium": "Ctrl", "Cell_line": "WT"}`. |
| `conditions have too few wells to reach p < 0.05 by mAP` in notebook 3 | The permutation test has too few possible labelings, e.g. with 3 condition and 3 control wells on one plate. Use the distance to the control instead (`distance_active` in `uns["phenotypic_activity"]`). It works from 2 wells and 2 matched control wells per condition because it pools the replicate spread over all conditions, but a condition that varies much more than the others can come out active without an effect. |
| `conditions tested by distance against the spread between wells only` in notebook 3 | These conditions are on one plate (or there are too few plates and conditions to estimate the variation between plates), so a difference specific to that plate, e.g. from its preparation, cannot be told from an effect. Repeat them on further plates to confirm hits. |
| `nothing to test` or `conditions not tested, fewer than 2 wells ...` in notebooks 3 and 4 | The condition or its matched control has fewer than 2 usable wells. Wells with few organoids do not count (`min_organoids`), and the control must match in all other condition columns (see `conditions not tested, no control wells with the same ...`). |
| Some wells are skipped | Only wells annotated in **all four** layout sheets are processed. The per-plate summary printed during extraction says how many wells and objects were dropped and why. |
| Fewer objects than expected | Objects whose mask is not a single connected component are skipped by design. The count appears in the per-plate summary. |
| `Image size estimated from the organoid positions` in notebook 2 | The OME-Zarr plates could not be opened (moved, or not mounted), so the image size is taken from the outermost organoids of each plate. An organoid at the right or bottom border is then only removed if at least 2 of the plate end there. |
| `outlier check and its plots skipped` in notebook 2 | The outlier check needs at least 10 organoids per plate and condition. Smaller groups are not assessed and their organoids are kept. |
| A stain-specific filter removes everything | Objects stained with a different antibody mix have `NaN` for that feature. `filter_organoids_by` keeps them by default (`keep_na=True`); pass `keep_na=False` to drop them deliberately. |
| `subsample_anndata_geosketch needs the optional 'geosketch' package` | Geometric sketching is not part of the pinned dependency set. Add it with `uv add geosketch`, or use `random_subset_anndata_frac` instead. |
| Saving `.h5ad` fails with `"dict key is int"` | Something you added to `adata.uns` has non-string dict keys. Convert them to strings before writing; the pipeline's own round-indexed dicts are already converted. |

---

## License

The ATMC_Analysis workflow was created for the **Applied Tissue Models Center (ATMC)** at the **Friedrich Miescher Institute for Biomedical Research (FMI)** and is released under the [MIT License](LICENSE). All copyright belongs to the FMI.
