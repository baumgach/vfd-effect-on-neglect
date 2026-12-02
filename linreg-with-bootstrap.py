"""Theil-Sen regression with bootstrap CIs, as reported in the paper.

Produces:
  - Standardised Theil-Sen coefficients with 95% percentile bootstrap CIs for
    CBS at admission and CBS at discharge (all patients, N = 193; Results, Figure 5).
  - Bootstrap comparisons |beta_GFD| - |beta_other| with Bonferroni correction
    within each model (all patients; Results, Figure 5).
  - The same regressions in patients with neglect at admission
    (CBS > 0, n = 99; Supplementary Material S3).
"""
import pandas as pd
import numpy as np

from sklearn.linear_model import TheilSenRegressor
from sklearn import preprocessing
from sklearn.utils import resample


def fmt_p(p, at_floor):
    """Bootstrap p-values at the resolution limit (1/n_bootstraps) are reported as '<'."""
    return f'<{p:.4g}' if at_floor else f'{p:.4f}'


if __name__ == '__main__':
    from tqdm import tqdm
    from statsmodels.stats.multitest import multipletests

    SEED = 0
    # Outcomes that are z-standardised (mean 0, SD 1) before fitting
    standardise_outcomes = ['CBS at Discharge', 'CBS at Admission']
    n_bootstraps = 10000

    df = pd.read_csv('N193_volume_261022_corr.csv', delimiter=',', index_col='Code', encoding='utf-8-sig')

    # GFD (VFD extent) = reference temporal hemifield area (9530) - preserved area ('Area T1')
    df['GFD'] = 9530 - df['Area T1']

    df.rename(columns={
        'CBS_Total_ESN': 'CBS at Admission',
        'CBS_Total_ASN': 'CBS at Discharge',
        'Alter': 'Age',
        'Geschlecht_SN': 'Sex',
        'NIHSS nach Lyse/MTE': 'NIHSS',
        'Lesion_Volume_mm3': 'Lesion Volume',
        'Length_stay_SN': 'Length of Stay',
        'time_poststroke': 'Time Post-Stroke',
    }, inplace=True)

    reference = 'GFD'   # predictor compared against all others in the bootstrap comparisons

    # Subsets: 'all' = whole sample (main analyses);
    # 'neglect' = _y_n == 1, i.e. CBS at admission > 0 (sensitivity analysis, Supplement S3)
    subsets = {
        'all':     lambda d: d,
        'neglect': lambda d: d[d['_y_n'] == 1],
    }

    predictors_discharge = ['CBS at Admission', 'GFD', 'Age', 'Sex', 'NIHSS', 'Lesion Volume', 'Length of Stay']
    predictors_admission = ['GFD', 'Age', 'Sex', 'NIHSS', 'Lesion Volume', 'Time Post-Stroke']

    experiments = []
    for outcome, preds in [('CBS at Discharge', predictors_discharge),
                           ('CBS at Admission', predictors_admission)]:
        for subset in ['all', 'neglect']:
            experiments.append({'name': str(len(experiments) + 1), 'outcome': outcome,
                                'subset': subset, 'predictors': preds})

    for experiment in experiments:

        print(f"*** Running Experiment {experiment['name']} with:")
        print(f" - Outcome: {experiment['outcome']}")
        exp_predictors = experiment['predictors']
        print(f" - Predictors: {exp_predictors}")
        print(f" - Patients: {experiment['subset']}")

        d = subsets[experiment['subset']](df)
        df_sub = d[[experiment['outcome']] + exp_predictors]

        # Drop any rows with NaNs.
        N_before = len(df_sub)
        df_sub = df_sub.dropna()
        N_after = len(df_sub)
        if not N_before == N_after:
            print(f' - Dropped {N_before - N_after} NaNs.')

        y = df_sub[experiment['outcome']]
        X = df_sub[exp_predictors]

        # Scaling
        scaler = preprocessing.StandardScaler().fit(X)
        Xs = scaler.transform(X)

        standardise_y = experiment['outcome'] in standardise_outcomes
        if standardise_y:
            y = (y - y.mean()) / y.std(ddof=0)

        reg = TheilSenRegressor(random_state=SEED)
        reg.fit(Xs, y)
        df_coef = pd.DataFrame({"Coefficients": reg.coef_}, index=X.columns)

        # Fit bootstrap
        coefs = np.zeros((n_bootstraps, X.shape[1]))
        for i in tqdm(range(n_bootstraps)):
            X_resampled, y_resampled = resample(Xs, y, random_state=SEED + i)
            reg.fit(X_resampled, y_resampled)
            coefs[i, :] = reg.coef_

        # 95% percentile confidence intervals
        lower_bound = np.percentile(coefs, 2.5, axis=0)
        upper_bound = np.percentile(coefs, 97.5, axis=0)

        scaling = 'standardised predictors and outcome' if standardise_y else 'standardised predictors'
        print(f"THEIL-SEN REGRESSION COEFFICIENTS ({scaling}) AND 95% BOOTSTRAP CI "
              f"{experiment['outcome']} (N={N_after})")
        for i, (low, high) in enumerate(zip(lower_bound, upper_bound)):
            print(f"{X.columns[i]}: {df_coef.loc[X.columns[i], 'Coefficients']:.3f} [{low:.3f}, {high:.3f}]")

        # Bootstrap comparisons are only reported for the full sample
        if experiment['subset'] != 'all':
            print()
            continue

        # Bootstrap comparisons |beta_ref| - |beta_other|
        bootstrap_coefs = {n: np.abs(coefs[:, i]) for i, n in enumerate(X.columns)}
        comparisons = []
        for key in bootstrap_coefs:
            if key != reference:
                diff = bootstrap_coefs[reference] - bootstrap_coefs[key]
                p_emp = np.mean(diff <= 0)
                p_raw = max(p_emp, 1.0 / n_bootstraps)
                ci_low, ci_high = np.percentile(diff, [2.5, 97.5])
                comparisons.append({'key': key, 'p_raw': p_raw, 'at_floor': p_emp == 0,
                                    'mean_d': np.mean(diff), 'ci': (ci_low, ci_high)})

        p_raw_list = [c['p_raw'] for c in comparisons]
        reject, p_adj, _, _ = multipletests(p_raw_list, alpha=0.05, method='bonferroni')

        print('BOOTSTRAP COMPARISONS (Bonferroni-corrected within experiment):')
        for c, p_a, rej in zip(comparisons, p_adj, reject):
            sig = "significant" if rej else "n.s."
            print(f"|{reference}| - |{c['key']}|: {c['mean_d']:+.3f} "
                  f"[{c['ci'][0]:.3f}, {c['ci'][1]:.3f}] "
                  f"p_raw={fmt_p(c['p_raw'], c['at_floor'])}  p_adj={fmt_p(p_a, c['at_floor'])}  ({sig})")

        print()
