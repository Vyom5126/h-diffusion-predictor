"""Fit the models once and save everything the app needs into artifacts/.

Run from the App folder:  python build_models.py
Reads the kMC data in ../Vyom/hop_data (training runs, hop tables, off-grid blind-test runs)
and the frozen blind-test predictions in ../Vyom/task4_outputs. Takes a few minutes (the GPs).

Models are rebuilt exactly as in the project notebooks:
  * Phase 2 GP on log10 D  (Vyom/Task4_Blind_Test.ipynb, cell 6): all 2,592 runs, seed-averaged.
  * Phase 1 trap model + GP (Notebooks/Dataset_Analysis_Final.ipynb, cells 37-39): Zr 0 and 0.1 at.% only.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', category=UserWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'Vyom', 'hop_data')
TASK4 = os.path.join(HERE, '..', 'Vyom', 'task4_outputs')
OUT = os.path.join(HERE, 'artifacts')
os.makedirs(OUT, exist_ok=True)

K_B = 8.617333e-5
LN10 = np.log(10)
COND = ['mg_at', 'zr_at', 'vac_at', 'T_K']

runs = pd.read_csv(os.path.join(DATA, 'runs.csv'))
runs['log_D'] = np.log10(runs.D_m2_s)


# ---------------------------------------------------------------- Phase 2 GP (final model)
def phase2_inputs(rows):
    return np.c_[rows.mg_at > 0, np.log10(rows.mg_at + 0.25), rows.zr_at > 0, np.log10(rows.zr_at + 0.05),
                 rows.vac_at > 0, rows.vac_at, 1000 / rows.T_K].astype(float)


mean = runs.groupby(COND, as_index=False).log_D.mean()
scaler2 = StandardScaler().fit(phase2_inputs(mean))
kernel = (ConstantKernel(1.0, (1e-2, 1e3)) * Matern(length_scale=np.ones(7), length_scale_bounds=(1e-2, 1e3), nu=2.5)
          + WhiteKernel(1e-2, (1e-5, 1.0)))
gp2 = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0)
gp2.fit(scaler2.transform(phase2_inputs(mean)), mean.log_D)
joblib.dump({'gp': gp2, 'scaler': scaler2}, os.path.join(OUT, 'gp_phase2.joblib'))
print('Phase 2 GP fitted:', gp2.kernel_)


# ---------------------------------------------------------------- Phase 1 trap model + GP
def trap_model(theta, rows):
    (lnD0, Em, a0, a1, e0, e1, b0, b1, f0, f1, cV, kV, EV, cZ, kZ, EZ) = theta
    beta = 1.0 / (K_B * rows['T_K'].to_numpy())
    mg = rows['mg_at'].to_numpy()
    has_mg, has_zr = mg > 0, rows['zr_at'].to_numpy() > 0
    ln_mg = np.log(np.where(has_mg, mg, 1.0))
    mg_alone = np.exp(a0 + a1 * ln_mg + (e0 + e1 * ln_mg) * beta)
    mg_with_zr = np.exp(b0 + b1 * ln_mg + (f0 + f1 * ln_mg) * beta)
    mg_term = np.where(has_mg, np.where(has_zr, mg_with_zr, mg_alone), 0.0)
    vac_term = cV * (rows['vac_at'].to_numpy() / 0.05) / (1 + kV * np.exp(-EV * beta))
    zr_term = np.where(has_zr, cZ / (1 + kZ * np.exp(-EZ * beta)), 0.0)
    return (lnD0 - Em * beta - np.log(1 + mg_term + vac_term + zr_term)) / LN10


THETA_START = np.array([-15.35, 0.14, -3, 0.5, 0.20, -0.02, -2, 0.3, 0.28, -0.01, 2.9, 50, 0.3, 17, 50, 0.3])
THETA_LOW = np.array([-25, 0.0, -15, -3, 0, -0.2, -15, -3, 0, -0.2, 0, 0, 0, 0, 0, 0])
THETA_HIGH = np.array([-5, 1.0, 10, 3, 1, 0.2, 10, 3, 1, 0.2, 1e3, 1e6, 2, 1e4, 1e6, 2])


def phase1_inputs(rows):
    return np.c_[rows['mg_at'] > 0, np.log10(rows['mg_at'] + 0.25), rows['zr_at'] > 0,
                 rows['vac_at'] > 0, rows['vac_at'], 1000.0 / rows['T_K']].astype(float)


rel = mean[mean.zr_at.isin([0.0, 0.1])].reset_index(drop=True)
theta = least_squares(lambda t: trap_model(t, rel) - rel.log_D.to_numpy(), THETA_START,
                      bounds=(THETA_LOW, THETA_HIGH), loss='soft_l1', f_scale=0.1, max_nfev=3000).x
scaler1 = StandardScaler().fit(phase1_inputs(rel))
k1 = (ConstantKernel(1.0, (1e-2, 1e3)) * Matern(length_scale=np.ones(6), length_scale_bounds=(1e-2, 1e3), nu=2.5)
      + WhiteKernel(1e-2, (1e-5, 1.0)))
gp1 = GaussianProcessRegressor(kernel=k1, normalize_y=True, n_restarts_optimizer=1, random_state=0)
gp1.fit(scaler1.transform(phase1_inputs(rel)), rel.log_D.to_numpy() - trap_model(theta, rel))
joblib.dump({'theta': theta, 'gp': gp1, 'scaler': scaler1}, os.path.join(OUT, 'phase1_trap_gp.joblib'))
check = pd.DataFrame({'mg_at': [4.43], 'zr_at': [0.1], 'vac_at': [0.0], 'T_K': [300]})
print('Phase 1 trap model: Em = %.3f eV, lnD0 = %.2f; target at 300 K = %.2f' %
      (theta[1], theta[0], trap_model(theta, check)[0] + gp1.predict(scaler1.transform(phase1_inputs(check)))[0]))

# ---------------------------------------------------------------- training runs (seed-averaged, with spread)
piv = runs.pivot_table(index=COND, columns='seed', values='log_D')
train = piv.mean(axis=1).rename('log_D').to_frame()
train['seed_gap'] = (piv[1] - piv[2]).abs()
train = train.reset_index().merge(runs.groupby(COND, as_index=False).alpha.first(), on=COND)
train.to_csv(os.path.join(OUT, 'runs_train.csv'), index=False)

# ---------------------------------------------------------------- blind test (frozen predictions from Task 4)
blind = pd.read_csv(os.path.join(TASK4, 'blind_test_predictions.csv'))
blind = blind[COND + ['seed', 'log_D', 'alloy_type', 'pred_gp', 'sd_gp', 'pred_hops', 'pred_rf']]
blind.to_csv(os.path.join(OUT, 'blind_test.csv'), index=False)

# ---------------------------------------------------------------- escape rates per kind of site
esc = pd.read_csv(os.path.join(DATA, 'escape_rates.csv'))
esc['lattice'] = np.where(esc.zr_at > 0, 'Zr in lattice (alpha 1.19)',
                          np.where(esc.mg_at > 0, 'Mg only (alpha 0.58)', 'no Mg or Zr (alpha 1.0)'))
esc['wait'] = esc.n_hops * esc.mean_dt_s
agg = esc.groupby(['env_from', 'lattice', 'T_K']).agg(hops=('n_hops', 'sum'), wait=('wait', 'sum')).reset_index()
agg['rate'] = agg.hops / agg.wait
agg = agg[agg.hops >= 20]
agg[['env_from', 'lattice', 'T_K', 'rate', 'hops']].to_csv(os.path.join(OUT, 'escape_rates.csv'), index=False)

fits = []
for (site, lat), d in agg.groupby(['env_from', 'lattice']):
    if d.T_K.nunique() < 4:
        continue
    slope, icpt = np.polyfit(1 / (K_B * d.T_K), np.log(d.rate), 1, w=np.sqrt(d.hops))
    fits.append({'env_from': site, 'lattice': lat, 'E_eV': -slope, 'nu_per_s': np.exp(icpt), 'hops': int(d.hops.sum())})
pd.DataFrame(fits).to_csv(os.path.join(OUT, 'barriers.csv'), index=False)

# ---------------------------------------------------------------- exits per 3,000-hop run from each trap region
trans = pd.read_csv(os.path.join(DATA, 'transitions.csv'))
REGIONS = {'Mg shell': lambda s: s.str.contains('Mg1'),
           'Zr shell': lambda s: s.str.contains('Zr1'),
           'Vacancy': lambda s: s.str.endswith('|vac')}
rows = []
for name, inside in REGIONS.items():
    a, b = inside(trans.env_from), inside(trans.env_to)
    t = trans[a].groupby(COND).n_hops.sum().rename('inside').to_frame()
    t['exits'] = trans[a & ~b].groupby(COND).n_hops.sum()
    t['all'] = trans.groupby(COND).n_hops.sum()
    t = t.fillna(0).reset_index()
    t['region'] = name
    t['exits_per_run'] = 3000 * t.exits / t.inside
    t['share_inside'] = t.inside / t['all']
    rows.append(t)
pd.concat(rows)[COND + ['region', 'exits_per_run', 'share_inside']].to_csv(os.path.join(OUT, 'exits.csv'), index=False)

# ---------------------------------------------------------------- metadata
noise = pd.read_csv(os.path.join(DATA, 'offgrid', 'noise_floor.csv'))
meta = {
    'ranges': {'mg_at': [0, 5], 'zr_at': [0, 2], 'vac_at': [0, 0.25], 'T_K': [250, 850]},
    'grid': {c: sorted(float(v) for v in runs[c].unique()) for c in COND},
    'offgrid': {c: sorted(float(v) for v in blind[c].unique()) for c in COND},
    'noise_median_percent': float(noise.spread_percent.median()),
    'cell_sites': 2048,
    'phase2_kernel': str(gp2.kernel_),
    'phase1_theta': [float(x) for x in theta],
}
with open(os.path.join(OUT, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=1)
print('artifacts written to', OUT)
