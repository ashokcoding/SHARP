# SHARP -- Switchback Hunting with an Automated logistic Regression Pipeline

A physics-informed logistic regression classifier for identifying magnetic
switchbacks in Parker Solar Probe (PSP) magnetic field and plasma
measurements.

Training labels are drawn directly from the highest-confidence events in the
[Huang et al. (2023)](https://sprg.ssl.berkeley.edu/data/psp/data/sci/sweap/lists/Switchbacks_PSP/)
switchback catalog rather than from a rule defined on the model's own input
features, avoiding the circularity of self-referential labeling. The
independent [Pecora et al. (2022)](http://astroplasmas.unical.it/SBDB/)
catalog is withheld from training entirely and used only as an out-of-sample
evaluation benchmark (available through PSP Encounter 8).

## What's in this repo

This is the **pipeline code only** -- not a turnkey reproducible bundle. Not
included, either for size or licensing reasons:
- Raw PSP FIELDS/SWEAP data (available from
  [CDAWeb](https://cdaweb.gsfc.nasa.gov/))
- The Huang et al. and Pecora et al. catalog files themselves (see links
  above)
- The frozen trained model artifact (`sharp_model_v1.joblib`) -- retrain
  using `sharp_lr.model.train_once` on your own pooled feature table
- Any pre-merged MAG+SPC data bundles or the Pecora `SignalROI` catalog
  files used during development -- point the loading/plotting scripts at
  your own copies of the raw CDAWeb and catalog data instead

### `sharp_lr/` -- pipeline modules

| Module | Role |
|---|---|
| `catalogs.py` | Parses the Huang et al. (training labels) and Pecora et al. (evaluation only) catalogs into a common interval representation; labels arbitrary time windows by catalog overlap |
| `data_quality.py` | Detects forward-filled (instrument-artifact) stretches in SPC velocity data and flags windows to exclude |
| `features.py` | Windowing (20s window / 10s hop) and the 9 physics-based features (rotation fraction, cross-helicity, Alfven speed, etc.), including a rolling-background-field fix for the rotation metric |
| `model.py` | Trains the logistic regression classifier once on pooled training data, with grouped cross-validation and out-of-fold threshold tuning |
| `evaluate.py` | Applies a frozen model to new data (inference only, no retraining) and merges positive windows into discrete events |
| `load_later_encounters.py` | Loads MAG + SPAN-I data for encounters beyond the training set directly via `pyspedas`/`cdflib` |
| `plot_comparison.py`, `plot_comparison_2panel.py`, `plot_prc_e6.py` | Figure-generation scripts (3-panel Huang/Pecora/SHARP comparison, 2-panel Huang/SHARP comparison, precision-recall curve) |
| `build_encounter_table.py`, `build_figure_notebook.py` | Batch-processing / notebook-generation scripts used to produce manuscript tables and figures |

### `Figure.ipynb`

Notebook reproducing the manuscript's comparison figures, with each
encounter's plotting code written out individually (not behind a shared
function) for easy restyling.

## A note on solver choice

`model.py` explicitly uses scikit-learn's `liblinear` solver rather than the
default `lbfgs`: in scikit-learn 1.9.0, `lbfgs` throws spurious numerical
warnings (divide-by-zero / overflow) when fitting this data, even though it
converges to coefficients identical to `liblinear` to within numerical
precision. `liblinear` converges without those warnings.

## Requirements

See `requirements.txt`. Data loading additionally requires network access
to CDAWeb via `pyspedas`.
