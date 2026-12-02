# Extent of Visual Field Defect as a Predictor of Neglect Severity and Outcome After Stroke

Analysis code for the regression analyses in:

> Pastore-Wapp M\*, Ignat A-G\*, Cazzoli D, Kaufmann BC, Job O, Nyffeler J, Baumgartner CF\*, Nyffeler T\*.
> *Extent of Visual Field Defect as a Predictor of Neglect Severity and Outcome After Stroke.*

## Contents

| Script | Paper |
|---|---|
| `linreg-with-bootstrap.py` | Theil-Sen regression of CBS at admission and CBS at discharge with standardized predictors and outcomes; 95% percentile bootstrap CIs (10'000 resamples); bootstrap comparisons of \|β_VFD\| − \|β_other\| with Bonferroni correction (Results, Figure 5). Sensitivity analysis in patients with neglect at admission, CBS > 0, n = 99 (Supplementary Material S3). |
| `ols-gfd-comparison.py` | OLS comparison of each full model with the same model without VFD extent: ΔR², partial R², partial F-test (Results, "additional OLS analyses"). |

In the code, `GFD` (German *Gesichtsfelddefekt*) is the VFD extent, computed as the reference temporal hemifield area (9530) minus the preserved temporal hemifield area for the I/4 target (`Area T1`).

The following parts of the study were not done in Python and are not included here: lesion segmentation and registration (nnU-Net, MRIcron, FSL), voxel-based lesion-symptom mapping (NPM), and the figures.

## Data

The data cannot be shared publicly (see the Data Availability statement in the paper). They are available on reasonable request from the corresponding author under a data sharing agreement.

The scripts expect a CSV file `N193_volume_261022_corr.csv` in the working directory, with one row per patient and these columns:

| Column | Variable |
|---|---|
| `Code` | Patient ID (index) |
| `CBS_Total_ESN` | Catherine Bergego Scale (CBS) at admission |
| `CBS_Total_ASN` | CBS at discharge |
| `Area T1` | Preserved temporal hemifield area, Goldmann I/4 |
| `Alter` | Age (years) |
| `Geschlecht_SN` | Sex (1 = male, 2 = female) |
| `NIHSS nach Lyse/MTE` | NIHSS at admission to neurorehabilitation |
| `Lesion_Volume_mm3` | Lesion volume (mm³, MNI space) |
| `Length_stay_SN` | Length of stay (days) |
| `time_poststroke` | Time from stroke to admission CBS (days) |
| `_y_n` | Neglect at admission (1 = CBS > 0) |

## Usage

```bash
pip install -r requirements.txt
python linreg-with-bootstrap.py
python ols-gfd-comparison.py
```

Results are printed to the console. The analyses in the paper were run with Python 3.10.
