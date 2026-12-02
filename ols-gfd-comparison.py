"""Does GFD (VFD extent) improve model fit? OLS nested-model comparison.

For each outcome, the full OLS model (all predictors incl. GFD) is compared with an
otherwise identical model without GFD, fitted on the same patients (N = 193).
Reported (paper, "Statistical Modeling" and "Results"): in-sample R^2 of both models,
Delta R^2, partial R^2 of GFD, and the partial F-test.
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

# ---------------- Data ----------------
df = pd.read_csv('N193_volume_261022_corr.csv', delimiter=',', index_col='Code', encoding='utf-8-sig')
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

experiments = [
    {'name': 'A', 'outcome': 'CBS at Discharge',
     'predictors': ['CBS at Admission', 'GFD', 'Age', 'Sex', 'NIHSS', 'Lesion Volume', 'Length of Stay']},
    {'name': 'B', 'outcome': 'CBS at Admission',
     'predictors': ['GFD', 'Age', 'Sex', 'NIHSS', 'Lesion Volume', 'Time Post-Stroke']},
]
TEST_VAR = 'GFD'


for exp in experiments:
    full = exp['predictors']
    reduced = [p for p in full if p != TEST_VAR]
    d = df[[exp['outcome']] + full].dropna()
    y = d[exp['outcome']].to_numpy(dtype=float)
    N = len(y)

    print(f"*** Experiment {exp['name']}: outcome {exp['outcome']} (all patients, N={N})")
    print(f" - Full model:    {full}")
    print(f" - Reduced model: {reduced}")

    # ---------- OLS nested-model comparison (in-sample) ----------
    Xs_full = sm.add_constant(StandardScaler().fit_transform(d[full]))
    Xs_red = sm.add_constant(StandardScaler().fit_transform(d[reduced]))
    ols_full = sm.OLS(y, Xs_full).fit()
    ols_red = sm.OLS(y, Xs_red).fit()
    f, p_f, df_diff = ols_full.compare_f_test(ols_red)
    print("OLS NESTED-MODEL COMPARISON (in-sample)")
    print(f"R2 with GFD: {ols_full.rsquared:.3f}, without GFD: {ols_red.rsquared:.3f}, "
          f"Delta R2: {ols_full.rsquared - ols_red.rsquared:+.3f}")
    # Partial R^2: share of the variance left unexplained by the other predictors that GFD explains
    partial_r2 = (ols_red.ssr - ols_full.ssr) / ols_red.ssr
    print(f"Partial R2 of GFD: {partial_r2:.3f}")
    print(f"Partial F-test: F(1, {int(ols_full.df_resid)}) = {f:.2f}, p = {p_f:.3g}")
    print()
