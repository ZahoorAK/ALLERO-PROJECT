# ==============================================================================
# ALLERO PROJECT — FULL ANALYSIS PIPELINE
# ==============================================================================
# Author: Zahoor Ahmad Khan, Paris 1 Panthéon-Sorbonne
#
# INSTRUCTIONS:
#   1. Place this script in the same folder as your 8 clean CSV files
#   2. On Windows PowerShell run:  python allero_full_analysis.py
#   3. All outputs (figures, CSVs) will be saved in a subfolder called "outputs"
#
# TO USE FULL CONTROL SAMPLE (recommended if you have 8GB+ RAM):
#   Change N_CONTROL_SAMPLE = 3000  →  N_CONTROL_SAMPLE = 8335
#   If it crashes, try 5000 instead
# ==============================================================================

# ---- CHANGE THIS NUMBER IF YOU HAVE ENOUGH RAM ----
N_CONTROL_SAMPLE = 8335
# ---------------------------------------------------

import subprocess, sys

# ==============================================================================
# STEP 0: AUTO-INSTALL REQUIRED PACKAGES
# ==============================================================================
REQUIRED = ['pandas', 'numpy', 'scipy', 'matplotlib', 'pyfixest', 'Pillow']

print("Checking and installing required packages...")
for pkg in REQUIRED:
    try:
        __import__(pkg.lower().replace('-', '_'))
        print(f"  {pkg}: already installed")
    except ImportError:
        print(f"  {pkg}: installing...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '--quiet'])
        print(f"  {pkg}: installed")

print("All packages ready.\n")

# ==============================================================================
# IMPORTS
# ==============================================================================
import os
import warnings
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pyfixest as pf
warnings.filterwarnings('ignore')

# ==============================================================================
# PATHS
# ==============================================================================
# All input CSVs must be in the same folder as this script
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(BASE_DIR, 'outputs')
FIG_DIR    = os.path.join(OUT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

def out(fname):
    return os.path.join(OUT_DIR, fname)

def fig(fname):
    return os.path.join(FIG_DIR, fname)

# ==============================================================================
# RANDOM SEED
# ==============================================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("="*65)
print("ALLERO FULL ANALYSIS PIPELINE")
print("="*65)

# ==============================================================================
# PHASE 1: LOAD CLEAN DATA
# ==============================================================================
print("\n[PHASE 1] Loading clean data files...")

allero_individuals  = pd.read_csv(os.path.join(BASE_DIR, 'allero_individuals.csv'))
allero_schemes      = pd.read_csv(os.path.join(BASE_DIR, 'allero_schemes.csv'))
allero_situations   = pd.read_csv(os.path.join(BASE_DIR, 'allero_situations.csv'))
mlp_individuals     = pd.read_csv(os.path.join(BASE_DIR, 'mlp_individuals.csv'))
mlp_situations      = pd.read_csv(os.path.join(BASE_DIR, 'mlp_situations.csv'))

print(f"  ALLERO individuals: {len(allero_individuals):,}")
print(f"  MLP individuals:    {mlp_individuals['id_dossier'].nunique():,}")

# ==============================================================================
# PHASE 1A: EXTRACT ALLERO ENTRY DATES
# ==============================================================================
print("\n[PHASE 1A] Extracting ALLERO entry dates...")

allero_schemes['scheme_entry_date'] = pd.to_datetime(
    allero_schemes['scheme_entry_date'], errors='coerce')

allero_entry = (
    allero_schemes[allero_schemes['scheme_name'] == 'ALLERO_support']
    .dropna(subset=['scheme_entry_date'])
    .sort_values('scheme_entry_date')
    .drop_duplicates(subset=['id_dossier'], keep='first')
    [['id_dossier', 'scheme_entry_date']]
    .rename(columns={'scheme_entry_date': 'allero_entry_date'})
)
allero_entry['cohort'] = allero_entry['allero_entry_date'].dt.to_period('M').astype(str)

BASE_PERIOD = pd.Period('2019-01', freq='M')  # kept for cohort_int only
allero_entry['cohort_int'] = allero_entry['cohort'].apply(
    lambda c: float((pd.Period(c, freq='M') - BASE_PERIOD).n))

print(f"  Treated individuals with entry date: {len(allero_entry)}")
print(f"  Cohorts: {allero_entry['cohort'].nunique()} monthly")
print(f"  Date range: {allero_entry['allero_entry_date'].min().date()} "
      f"to {allero_entry['allero_entry_date'].max().date()}")

# ==============================================================================
# PHASE 1B: BUILD MONTHLY EMPLOYMENT STATUS
# ==============================================================================
print("\n[PHASE 1B] Building monthly employment status...")

allero_sit = allero_situations.copy()
mlp_sit    = mlp_situations.copy()
sit = pd.concat([allero_sit, mlp_sit], ignore_index=True)
sit = sit.drop_duplicates(subset=['id_situation', 'id_dossier'], keep='last')
sit['date_start'] = pd.to_datetime(sit['date_start'], errors='coerce')
sit['date_end']   = pd.to_datetime(sit['date_end'],   errors='coerce')
sit = sit.dropna(subset=['date_start'])

PANEL_END = pd.Timestamp('2024-03-31')
sit['date_end'] = sit['date_end'].fillna(PANEL_END)

EMPLOYED_TYPES = {
    'permanent_contract_fulltime', 'permanent_contract_parttime',
    'fixed_term_fulltime', 'fixed_term_parttime',
    'fixed_term_interim', 'fixed_term_insertion',
}
sit['is_employed'] = (
    (sit['situation_category'] == 'employment') |
    (sit['situation_type'].isin(EMPLOYED_TYPES))
).astype(int)

employed_spells = sit[sit['is_employed'] == 1][
    ['id_dossier', 'date_start', 'date_end']].copy()
employed_spells['id_dossier'] = employed_spells['id_dossier'].astype(int)

PANEL_MONTHS = pd.period_range(start='2019-01', end='2024-03', freq='M')

print(f"  Expanding {len(employed_spells):,} employment spells to monthly records...")
records = []
for _, row in employed_spells.iterrows():
    months = pd.period_range(
        start=row['date_start'].to_period('M'),
        end=min(row['date_end'], PANEL_END).to_period('M'),
        freq='M'
    )
    for m in months:
        records.append({'id_dossier': int(row['id_dossier']), 'month': m, 'employed': 1})

employed_monthly = pd.DataFrame(records).drop_duplicates()
print(f"  Person-months with employment=1: {len(employed_monthly):,}")

# ==============================================================================
# PHASE 1C: BUILD FULL PANEL
# ==============================================================================
print("\n[PHASE 1C] Building individual × month panel...")

mlp_j_latest = (
    mlp_individuals
    .sort_values('snapshot_year')
    .drop_duplicates(subset=['id_dossier'], keep='last')
)
all_ids = mlp_j_latest['id_dossier'].unique()

panel_rows = [{'id_dossier': id_, 'month': m} for id_ in all_ids for m in PANEL_MONTHS]
panel = pd.DataFrame(panel_rows)

panel['month_str']           = panel['month'].astype(str)
employed_monthly['month_str'] = employed_monthly['month'].astype(str)
panel = panel.merge(
    employed_monthly[['id_dossier', 'month_str', 'employed']],
    on=['id_dossier', 'month_str'], how='left')
panel['employed'] = panel['employed'].fillna(0).astype(int)
panel.drop(columns='month_str', inplace=True)

panel = panel.merge(allero_entry[['id_dossier', 'allero_entry_date', 'cohort', 'cohort_int']],
                    on='id_dossier', how='left')

allero_ids = set(allero_entry['id_dossier'].unique())
panel['treated']    = panel['id_dossier'].isin(allero_ids).astype(int)
panel['cohort_cs']  = panel['cohort'].fillna('never_treated')
panel['cohort_int'] = panel['cohort_int'].fillna(0.0).astype(float)

def get_event_time(row):
    if pd.isna(row['allero_entry_date']):
        return np.nan
    return (row['month'] - pd.to_datetime(row['allero_entry_date']).to_period('M')).n

panel['event_time'] = panel.apply(get_event_time, axis=1)

print(f"  Panel shape: {panel.shape}")
print(f"  Treated: {panel[panel['treated']==1]['id_dossier'].nunique():,} | "
      f"Control: {panel[panel['treated']==0]['id_dossier'].nunique():,}")

# ==============================================================================
# PHASE 1D: ADD CHARACTERISTICS
# ==============================================================================
print("\n[PHASE 1D] Merging baseline characteristics...")

chars = mlp_j_latest[[
    'id_dossier', 'gender', 'country_of_birth', 'birth_year',
    'first_reception_year', 'education_level', 'n_children',
    'marital_status', 'housing_type', 'nationality'
]].copy()
chars['age_approx'] = 2021 - chars['birth_year']

allero_site = (
    allero_individuals[['id_dossier', 'site_name',
                         'programme_entry_year', 'programme_entry_month']]
    .drop_duplicates('id_dossier')
)
chars = chars.merge(allero_site, on='id_dossier', how='left')
panel = panel.merge(chars, on='id_dossier', how='left')

panel.to_csv(out('panel_final.csv'), index=False)
print(f"  Saved: panel_final.csv")

# ==============================================================================
# PHASE 2: SUMMARY STATISTICS TABLE
# ==============================================================================
print("\n[PHASE 2] Descriptive analysis...")

indiv    = panel.drop_duplicates(subset=['id_dossier']).copy().reset_index(drop=True)
treated  = indiv[indiv['treated']==1].copy().reset_index(drop=True)
control  = indiv[indiv['treated']==0].copy().reset_index(drop=True)

def pct(series, val):
    return (series == val).mean() * 100

def ttest_p(s1, s2):
    _, p = stats.ttest_ind(s1.dropna().values, s2.dropna().values)
    return p

def chi2_p(col, t_df, c_df):
    vals = list(set(t_df[col].dropna().unique()) | set(c_df[col].dropna().unique()))
    t_counts = t_df[col].value_counts().reindex(vals, fill_value=0)
    c_counts = c_df[col].value_counts().reindex(vals, fill_value=0)
    ct = np.array([t_counts.values, c_counts.values])
    _, p, _, _ = stats.chi2_contingency(ct)
    return p

treated_pre = panel[(panel['treated']==1) & (panel['event_time'] < 0)].groupby('id_dossier')['employed'].mean()
control_pre = panel[(panel['treated']==0) & (panel['month'].astype(str) <= '2019-12')].groupby('id_dossier')['employed'].mean()

rows = [
    {'Variable': 'DEMOGRAPHICS', 'Treated (N=372)': '', 'Control (N=8,335)': '', 'p-value': ''},
    {'Variable': 'Age (mean, SD)',
     'Treated (N=372)': f"{treated['age_approx'].mean():.1f} ({treated['age_approx'].std():.1f})",
     'Control (N=8,335)': f"{control['age_approx'].mean():.1f} ({control['age_approx'].std():.1f})",
     'p-value': f"{ttest_p(treated['age_approx'], control['age_approx']):.3f}"},
    {'Variable': 'Male (%)',
     'Treated (N=372)': f"{pct(treated['gender'],'Male'):.1f}",
     'Control (N=8,335)': f"{pct(control['gender'],'Male'):.1f}",
     'p-value': f"{chi2_p('gender', treated, control):.3f}"},
    {'Variable': 'Children (mean, SD)',
     'Treated (N=372)': f"{treated['n_children'].mean():.2f} ({treated['n_children'].std():.2f})",
     'Control (N=8,335)': f"{control['n_children'].mean():.2f} ({control['n_children'].std():.2f})",
     'p-value': f"{ttest_p(treated['n_children'], control['n_children']):.3f}"},
    {'Variable': 'Single (%)',
     'Treated (N=372)': f"{pct(treated['marital_status'],'single'):.1f}",
     'Control (N=8,335)': f"{pct(control['marital_status'],'single'):.1f}",
     'p-value': f"{chi2_p('marital_status', treated, control):.3f}"},
    {'Variable': 'EDUCATION', 'Treated (N=372)': '', 'Control (N=8,335)': '', 'p-value': ''},
    {'Variable': 'No validated qualification (%)',
     'Treated (N=372)': f"{pct(treated['education_level'],'no_validated_qualification'):.1f}",
     'Control (N=8,335)': f"{pct(control['education_level'],'no_validated_qualification'):.1f}",
     'p-value': f"{chi2_p('education_level', treated, control):.3f}"},
    {'Variable': 'HOUSING', 'Treated (N=372)': '', 'Control (N=8,335)': '', 'p-value': ''},
    {'Variable': 'No housing (%)',
     'Treated (N=372)': f"{pct(treated['housing_type'],'no_housing'):.1f}",
     'Control (N=8,335)': f"{pct(control['housing_type'],'no_housing'):.1f}", 'p-value': ''},
    {'Variable': 'Hosted by friends (%)',
     'Treated (N=372)': f"{pct(treated['housing_type'],'hosted_by_friends'):.1f}",
     'Control (N=8,335)': f"{pct(control['housing_type'],'hosted_by_friends'):.1f}", 'p-value': ''},
    {'Variable': 'Precarious housing (%)',
     'Treated (N=372)': f"{treated['housing_type'].isin(['hotel','no_housing','nomadic_housing','other_shelter']).mean()*100:.1f}",
     'Control (N=8,335)': f"{control['housing_type'].isin(['hotel','no_housing','nomadic_housing','other_shelter']).mean()*100:.1f}",
     'p-value': f"{chi2_p('housing_type', treated, control):.3f}"},
    {'Variable': 'MLP HISTORY', 'Treated (N=372)': '', 'Control (N=8,335)': '', 'p-value': ''},
    {'Variable': 'Year of first reception at MLP (mean)',
     'Treated (N=372)': f"{treated['first_reception_year'].mean():.1f}",
     'Control (N=8,335)': f"{control['first_reception_year'].mean():.1f}",
     'p-value': f"{ttest_p(treated['first_reception_year'], control['first_reception_year']):.3f}"},
    {'Variable': 'Pre-treatment employment rate',
     'Treated (N=372)': f"{treated_pre.mean():.3f}",
     'Control (N=8,335)': f"{control_pre.mean():.3f}",
     'p-value': f"{ttest_p(treated_pre, control_pre):.3f}"},
    {'Variable': 'COUNTRY OF BIRTH', 'Treated (N=372)': '', 'Control (N=8,335)': '', 'p-value': ''},
]
for country in ['Afghanistan', "Cote D'Ivoire", 'Mali', 'Soudan', 'Bangladesh', 'Somalie', 'Guinee']:
    ct = (treated['country_of_birth'].str.title() == country.title()).mean()*100
    cc = (control['country_of_birth'].str.title() == country.title()).mean()*100
    rows.append({'Variable': f'  {country} (%)',
                 'Treated (N=372)': f"{ct:.1f}",
                 'Control (N=8,335)': f"{cc:.1f}", 'p-value': ''})

table1 = pd.DataFrame(rows)
table1.to_csv(out('table1_summary_stats.csv'), index=False)
print("  Saved: table1_summary_stats.csv")

# --- Figure 1: Employment trends ---
panel['month_str'] = panel['month'].astype(str)
trend   = panel.groupby(['month_str','treated'])['employed'].mean().reset_index()
trend_t = trend[trend['treated']==1].sort_values('month_str')
trend_c = trend[trend['treated']==0].sort_values('month_str')
months  = list(trend_t['month_str'])

fig1, ax = plt.subplots(figsize=(12, 5))
ax.plot(range(len(trend_t)), trend_t['employed']*100,
        color='#1f77b4', linewidth=2, label='ALLERO (Treatment)', marker='o', markersize=3)
ax.plot(range(len(trend_c)), trend_c['employed']*100,
        color='#d62728', linewidth=2, label='MLP (Control)', marker='s', markersize=3)
s_idx = months.index('2020-11') if '2020-11' in months else 0
e_idx = months.index('2023-04') if '2023-04' in months else len(months)-1
ax.axvspan(s_idx, e_idx, alpha=0.08, color='grey', label='ALLERO programme period')
ax.set_xticks(range(0, len(months), 6))
ax.set_xticklabels([months[i] for i in range(0, len(months), 6)], rotation=45, ha='right', fontsize=9)
ax.set_xlabel('Calendar Month', fontsize=11)
ax.set_ylabel('Employment Rate (%)', fontsize=11)
ax.set_title('Figure 1: Average Monthly Employment Rate — Treatment vs Control (2019–2024)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 45)
plt.tight_layout()
plt.savefig(fig('fig1_employment_trends.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- Figure 2: Cohort sizes ---
cohort_sizes = allero_entry['cohort'].value_counts().sort_index()
fig2, ax = plt.subplots(figsize=(12, 4))
bars = ax.bar(range(len(cohort_sizes)), cohort_sizes.values,
              color='#1f77b4', alpha=0.8, edgecolor='white')
for i, n in enumerate(cohort_sizes.values):
    if n <= 5:
        bars[i].set_color('#d62728')
ax.set_xticks(range(len(cohort_sizes)))
ax.set_xticklabels(cohort_sizes.index, rotation=45, ha='right', fontsize=8)
ax.axhline(y=5, color='#d62728', linestyle='--', alpha=0.5, linewidth=1)
ax.set_xlabel('Entry Cohort (Year-Month)', fontsize=11)
ax.set_ylabel('Number of Individuals', fontsize=11)
ax.set_title('Figure 2: ALLERO Monthly Cohort Sizes\nRed bars = cohorts with ≤5 individuals',
             fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate(cohort_sizes.values):
    ax.text(i, v+0.3, str(v), ha='center', va='bottom', fontsize=7)
plt.tight_layout()
plt.savefig(fig('fig2_cohort_sizes.png'), dpi=150, bbox_inches='tight')
plt.close()

print("  Saved: fig1_employment_trends.png, fig2_cohort_sizes.png")

# ==============================================================================
# PHASE 3: PREPARE ESTIMATION PANELS
# ==============================================================================
print("\n[PHASE 3] Preparing estimation panels...")

# Build lean panel for estimation (minimal columns, optimised dtypes)
lean = panel[['id_dossier','event_time','employed']].copy()
lean['time_int']   = panel['month'].apply(lambda m: float((pd.Period(str(m), freq='M') - BASE_PERIOD).n))
lean['cohort_int'] = panel['cohort_int'].astype(float)
lean['id_dossier'] = lean['id_dossier'].astype(np.int32)
lean['time_int']   = lean['time_int'].astype(float)
lean['cohort_int'] = lean['cohort_int'].astype(float)
lean['employed']   = lean['employed'].astype(np.int8)

# Encode covariates
panel['male'] = (panel['gender'] == 'Male').astype(int)
panel['first_reception_year'] = pd.to_numeric(panel['first_reception_year'], errors='coerce')
panel['reception_year_norm']  = panel['first_reception_year'] - 2019
panel['precarious_housing']   = panel['housing_type'].isin(
    ['hotel', 'no_housing', 'nomadic_housing', 'other_shelter']).astype(int)
top_countries = ['Afghanistan', 'Soudan', 'Bangladesh', 'Somalie',
                 "Cote D'Ivoire", 'Mali', 'Guinee']
for c in top_countries:
    col = 'country_' + c.lower().replace(' ','_').replace("'","")
    panel[col] = (panel['country_of_birth'].str.title() == c.title()).astype(int)

COVARIATE_COLS = (
    ['male', 'reception_year_norm', 'precarious_housing'] +
    ['country_' + c.lower().replace(' ','_').replace("'","") for c in top_countries]
)

cov_panel = lean.copy()
for col in COVARIATE_COLS:
    cov_panel[col] = panel[col].fillna(0).astype(np.float32).values

# Sample control group
np.random.seed(RANDOM_SEED)
control_ids = lean[lean['cohort_int']==0]['id_dossier'].unique()
n_sample    = min(N_CONTROL_SAMPLE, len(control_ids))
sample_ids  = np.random.choice(control_ids, size=n_sample, replace=False)
treated_ids = lean[lean['cohort_int']>0]['id_dossier'].unique()
keep_ids    = np.concatenate([treated_ids, sample_ids])

p_lean = lean[lean['id_dossier'].isin(keep_ids)].copy()
p_cov  = cov_panel[cov_panel['id_dossier'].isin(keep_ids)].copy()

print(f"  Estimation sample — Treated: {p_lean[p_lean['cohort_int']>0]['id_dossier'].nunique()} | "
      f"Control: {p_lean[p_lean['cohort_int']==0]['id_dossier'].nunique()}")

xfml = ' + '.join(COVARIATE_COLS)

# ==============================================================================
# HELPER: Run LP-DiD and return tidy results
# ==============================================================================
def run_lpdid(data, pre, post, xfml_str=None, label=""):
    print(f"  Running LP-DiD: {label}...")
    kwargs = dict(
        data=data, yname="employed", idname="id_dossier",
        tname="time_int", gname="cohort_int",
        vcov={"CRV1": "id_dossier"},
        pre_window=pre, post_window=post,
        never_treated=0, att=False
    )
    if xfml_str:
        kwargs['xfml'] = xfml_str
    fit = pf.lpdid(**kwargs)
    res = fit.tidy().reset_index()
    res.columns = ['Coefficient','Estimate','Std_Error','t_value',
                   'p_value','CI_lower','CI_upper','N']
    res['event_time'] = res['Coefficient'].apply(lambda s: int(float(s.split('::')[1])))
    return res.sort_values('event_time').reset_index(drop=True)

# ==============================================================================
# HELPER: Event study plot
# ==============================================================================
def plot_event_study(res, title, fname, pre_label=None):
    pre  = res[res['event_time'] < 0]
    post = res[res['event_time'] >= 0]
    sig  = len(pre[pre['p_value'] < 0.05])
    label = pre_label or f'{sig}/{len(pre)} significant at 5%'

    f, ax = plt.subplots(figsize=(13, 6))
    ax.errorbar(pre['event_time'], pre['Estimate']*100,
                yerr=1.96*pre['Std_Error']*100, fmt='o',
                color='#7f7f7f', ecolor='#b0b0b0', capsize=4,
                markersize=6, linewidth=1.5,
                label=f'Pre-treatment placebo ({label})')
    ax.errorbar(post['event_time'], post['Estimate']*100,
                yerr=1.96*post['Std_Error']*100, fmt='s',
                color='#1f77b4', ecolor='#aec7e8', capsize=4,
                markersize=6, linewidth=1.5, label='Post-treatment effect')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7,
               label='ALLERO entry (t=0)')
    ax.axvline(x=4, color='grey', linestyle=':', linewidth=1.2, alpha=0.6,
               label='Programme end (t=4)')
    peak = post.loc[post['Estimate'].idxmax()]
    ax.annotate(f"Peak: {peak['Estimate']*100:.1f}pp (t={int(peak['event_time'])})",
                xy=(peak['event_time'], peak['Estimate']*100),
                xytext=(peak['event_time']-5, peak['Estimate']*100+3),
                arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=1.2),
                fontsize=9, color='#1f77b4', fontweight='bold')
    ax.set_xlabel('Months Relative to ALLERO Entry', fontsize=12)
    ax.set_ylabel('Effect on Employment Probability (pp)', fontsize=12)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.basename(fname)}")

# ==============================================================================
# PHASE 4: APPENDIX A1 — Wide window, no covariates
# ==============================================================================
print("\n[PHASE 4] Appendix A1: Wide window, no covariates (t=-12 to t=+18)...")
res_a1 = run_lpdid(p_lean, pre=-12, post=18, label="A1 wide/no-cov")
res_a1.to_csv(out('results_A1_wide_no_covariates.csv'), index=False)
plot_event_study(res_a1,
    'Figure A1: Event Study — Baseline Model, Wide Window (No Covariates)\n'
    'LP-DiD, not-yet-treated controls, window t=−12 to t=+18',
    fig('figA1_wide_no_covariates.png'))

# ==============================================================================
# PHASE 5: APPENDIX A2 — Wide window, with covariates
# ==============================================================================
print("\n[PHASE 5] Appendix A2: Wide window, with covariates (t=-12 to t=+18)...")
res_a2 = run_lpdid(p_cov, pre=-12, post=18, xfml_str=xfml, label="A2 wide/cov")
res_a2.to_csv(out('results_A2_wide_with_covariates.csv'), index=False)
plot_event_study(res_a2,
    'Figure A2: Event Study — Covariate-Adjusted Model, Wide Window\n'
    'LP-DiD, not-yet-treated controls, window t=−12 to t=+18',
    fig('figA2_wide_with_covariates.png'))

# ==============================================================================
# PHASE 6: NARROW WINDOW — Baseline (no covariates) — Appendix A3 left panel
# ==============================================================================
print("\n[PHASE 6] Narrow window, no covariates (t=-5 to t=+12)...")
res_narrow_base = run_lpdid(p_lean, pre=-5, post=12, label="narrow/no-cov")
res_narrow_base.to_csv(out('results_narrow_no_covariates.csv'), index=False)

# ==============================================================================
# PHASE 7: MAIN SPECIFICATION — Narrow window, with covariates
# ==============================================================================
print("\n[PHASE 7] MAIN SPECIFICATION: Narrow window, with covariates (t=-5 to t=+12)...")
res_main = run_lpdid(p_cov, pre=-5, post=12, xfml_str=xfml, label="MAIN narrow/cov")
res_main.to_csv(out('results_main_narrow_with_covariates.csv'), index=False)

# Main event study figure
plot_event_study(res_main,
    'Figure 3: Effect of ALLERO on Employment Probability (Main Specification)\n'
    'LP-DiD, not-yet-treated controls, with covariates, window t=−5 to t=+12',
    fig('fig3_main_event_study.png'))

# ==============================================================================
# PHASE 8: APPENDIX A3 — Comparison figure (narrow, both models side by side)
# ==============================================================================
print("\n[PHASE 8] Appendix A3: Side-by-side comparison figure...")

pre_b  = res_narrow_base[res_narrow_base['event_time'] < 0]
post_b = res_narrow_base[res_narrow_base['event_time'] >= 0]
pre_m  = res_main[res_main['event_time'] < 0]
post_m = res_main[res_main['event_time'] >= 0]

fig_a3, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
for ax, pre, post, label, color in zip(
    axes,
    [pre_b, pre_m],
    [post_b, post_m],
    ['Model 1: No Covariates', 'Model 2: With Covariates (Main)'],
    ['#d62728', '#1f77b4']
):
    sig = len(pre[pre['p_value'] < 0.05])
    ax.errorbar(pre['event_time'], pre['Estimate']*100,
                yerr=1.96*pre['Std_Error']*100, fmt='o',
                color='#7f7f7f', ecolor='#c0c0c0', capsize=4,
                markersize=5, linewidth=1.5,
                label=f'Pre-treatment ({sig}/{len(pre)} sig.)')
    ax.errorbar(post['event_time'], post['Estimate']*100,
                yerr=1.96*post['Std_Error']*100, fmt='s',
                color=color, ecolor='#aaaaaa', capsize=4,
                markersize=5, linewidth=1.5, label='Post-treatment')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1.5, alpha=0.6)
    ax.axvline(x=4, color='grey', linestyle=':', linewidth=1.2, alpha=0.6)
    ax.set_xlabel('Months Relative to ALLERO Entry', fontsize=11)
    ax.set_ylabel('Effect on Employment Probability (pp)', fontsize=11)
    ax.set_title(label, fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    ax.set_xlim(-6, 13)

plt.suptitle('Figure A3: Robustness — Model Without vs With Covariates (Window: t=−5 to t=+12)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(fig('figA3_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: figA3_comparison.png")

# ==============================================================================
# PHASE 9: PRINT FINAL RESULTS SUMMARY
# ==============================================================================
print("\n" + "="*65)
print("FINAL RESULTS SUMMARY")
print("="*65)

for label, res, win in [
    ("A1 — Wide, no covariates",  res_a1,         "t=-12 to t=+18"),
    ("A2 — Wide, with covariates",res_a2,         "t=-12 to t=+18"),
    ("Narrow, no covariates",     res_narrow_base,"t=-5 to t=+12"),
    ("MAIN — Narrow, with cov",   res_main,       "t=-5 to t=+12"),
]:
    pre  = res[res['event_time'] < 0]
    post = res[res['event_time'] >= 0]
    print(f"\n{label} ({win}):")
    print(f"  Pre-trends significant at 5%: {len(pre[pre['p_value']<0.05])} of {len(pre)}")
    for t in [1, 4, 9, 12]:
        row = post[post['event_time']==t]
        if len(row):
            print(f"  t+{t:2d}: {row['Estimate'].values[0]*100:.1f}pp  "
                  f"[{row['CI_lower'].values[0]*100:.1f}, "
                  f"{row['CI_upper'].values[0]*100:.1f}]  "
                  f"p={row['p_value'].values[0]:.4f}")

print("\n" + "="*65)
print("ALL OUTPUTS SAVED TO:", OUT_DIR)
print("="*65)
print("\nOutput files:")
for f_name in sorted(os.listdir(OUT_DIR)):
    if not os.path.isdir(os.path.join(OUT_DIR, f_name)):
        print(f"  {f_name}")
print("\nFigures:")
for f_name in sorted(os.listdir(FIG_DIR)):
    print(f"  figures/{f_name}")

