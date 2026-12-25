"""
GI40-RI: additional robustness analyses (Tables 2-5 of the manuscript)
======================================================================

Green Industry 4.0 Readiness Index (GI40-RI) for Polish enterprises,
built from Flash Eurobarometer 486 (European Commission; GESIS ZA7637,
doi:10.4232/1.13639).

This script reproduces the four robustness analyses added in the second
revision:

  Table 2  Main results for all enterprises, manufacturing and other sectors
  Table 3  Six-dimension index vs. alternative dimensional structures
  Table 4  Sensitivity of predictive / classification performance to the
           assumed measurement error (noise SD)
  Table 5  Readiness classes under sample, EU27 and fixed thresholds
           (+ class-stability statistics used in the text)

Usage
-----
    python gi40ri_robustness.py --data data.csv \
        --eu data_EU27_manufacturing.csv --out results

Inputs are the processed files of the Zenodo record (see README). The main
index, Figs. 2-9 and all other results of the paper are produced by the
authors' MATLAB code, archived on Zenodo (doi:10.5281/zenodo.23369742).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

D = ['D1_Digital', 'D2_Green', 'D3_Organizational',
     'D4_HumanCapital', 'D5_CircularEconomy', 'D6_SupplyChain']
Y = ['Y_ProductInnovation', 'Y_ProcessInnovation', 'Y_Patent', 'Y_FinanceAccess',
     'Y_ExpectedTurnoverGrowth', 'Y_TurnoverGrowth_2016_2019',
     'Y_EmploymentGrowth_2016_2019']


# ----------------------------------------------------------------- helpers
def items(df, dim):
    """Item columns of a dimension, e.g. 'D2' -> D2_Q1..D2_Q3."""
    return [c for c in df.columns if c.startswith(dim + '_Q')]


def alpha(X):
    """Cronbach's alpha of the columns of X."""
    X = np.asarray(X, float)
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1))


def qclass(v, q=None):
    """Quartile classes 1 = Low ... 4 = Advanced (sample quartiles unless q given)."""
    q = np.quantile(v, [.25, .5, .75]) if q is None else q
    return 1 + (v > q[0]).astype(int) + (v > q[1]) + (v > q[2])


def wkappa(a, b, K=4):
    """Quadratic-weighted kappa between two class vectors (1..K)."""
    O = np.zeros((K, K))
    for i, j in zip(a, b):
        O[i - 1, j - 1] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    I, J = np.indices((K, K))
    W = ((I - J) / (K - 1)) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


def cohend(x, g):
    """Cohen's d (pooled SD) of x between g == 1 and g == 0."""
    a, b = x[g == 1], x[g == 0]
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s


def boot_rho(x, y, B=2000, seed=1):
    """Percentile bootstrap 95% interval of Spearman's rho."""
    r = np.random.default_rng(seed)
    n = len(x)
    out = [stats.spearmanr(x[i], y[i]).statistic
           for i in (r.integers(0, n, n) for _ in range(B))]
    return np.nanpercentile(out, [2.5, 97.5])


def pc1(X):
    """Share of variance of the first principal component (correlation matrix)."""
    ev = np.linalg.eigvalsh(np.corrcoef(np.asarray(X, float).T))[::-1]
    return ev[0] / ev.sum()


# ----------------------------------------------------------------- Table 2
def summarize(df, label):
    X = df[D].values
    gi = X.mean(1)
    dig = df[[D[0], D[3]]].mean(axis=1).values          # digital pillar: D1, D4
    grn = df[[D[1], D[4], D[5]]].mean(axis=1).values    # green pillar: D2, D5, D6
    row = dict(sample=label, n=len(df), mean=gi.mean(), sd=gi.std(ddof=1),
               skew=stats.skew(gi),
               ks_p=stats.kstest((gi - gi.mean()) / gi.std(ddof=1), 'norm').pvalue,
               alpha_dims=alpha(X), pc1=pc1(X),
               r_D1D2=stats.pearsonr(X[:, 0], X[:, 1]).statistic,
               p_D1D2=stats.pearsonr(X[:, 0], X[:, 1]).pvalue,
               r_pillars=stats.pearsonr(dig, grn).statistic)
    for y in Y:
        ok = df[y].notna().values
        r = stats.spearmanr(gi[ok], df[y].values[ok])
        ci = boot_rho(gi[ok], df[y].values[ok])
        row['rho_' + y[2:]] = r.statistic
        row['p_' + y[2:]] = r.pvalue
        row['ci_' + y[2:]] = f'{ci[0]:.2f} to {ci[1]:.2f}'
    pt = df['Y_Patent'].values
    ok = ~np.isnan(pt)
    row['patent_d'] = cohend(gi[ok], pt[ok])
    row['patent_mean_yes'] = gi[ok][pt[ok] == 1].mean()
    row['patent_mean_no'] = gi[ok][pt[ok] == 0].mean()
    row['n_patent'] = int((pt[ok] == 1).sum())
    for nm, y in [('prod', 'Y_ProductInnovation'), ('proc', 'Y_ProcessInnovation')]:
        v = df[y].values
        ok = ~np.isnan(v)
        row[nm + '_d'] = cohend(gi[ok], v[ok])
        row[nm + '_p'] = stats.mannwhitneyu(gi[ok][v[ok] == 1], gi[ok][v[ok] == 0]).pvalue
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    _, V = np.linalg.eigh(np.corrcoef(Z.T))
    wp = np.abs(V[:, -1])
    wp /= wp.sum()
    row['rho_PCAweights'] = stats.spearmanr(gi, X @ wp).statistic
    for j, c in enumerate(D):
        row['mean_' + c.split('_')[0]] = X[:, j].mean()
    return row


def table2(d, out):
    man = d[d.Sector == 'Manufacturing']
    non = d[d.Sector != 'Manufacturing']
    S = pd.DataFrame([summarize(df, lab) for df, lab in
                      [(d, 'All enterprises'), (man, 'Manufacturing'),
                       (non, 'Non-manufacturing')]])
    S.to_csv(os.path.join(out, 'table2_manufacturing_subsample.csv'), index=False)

    print('\n== Table 2: manufacturing subsample ==')
    print(S.set_index('sample').T.to_string())
    gm, gn = man[D].mean(axis=1), non[D].mean(axis=1)
    print('Mann-Whitney manufacturing vs. other sectors: p = %.3f'
          % stats.mannwhitneyu(gm, gn).pvalue)
    for c in D:
        print('  %-20s %5.1f vs %5.1f  p = %.3g' % (
            c, man[c].mean(), non[c].mean(), stats.mannwhitneyu(man[c], non[c]).pvalue))
    # representativeness against the survey's post-stratification weights
    for lab, df in [('Manufacturing', man), ('All enterprises', d)]:
        unw = df.Size.value_counts(normalize=True) * 100
        wtd = df.groupby('Size').Weight.sum() / df.Weight.sum() * 100
        gi = df[D].mean(axis=1)
        print('%s size mix (%%) unweighted %s | weighted %s' % (
            lab, unw.round(1).to_dict(), wtd.round(1).to_dict()))
        print('%s mean index unweighted %.2f, weighted %.2f' % (
            lab, gi.mean(), np.average(gi, weights=df.Weight)))


# ----------------------------------------------------------------- Table 3
def table3(d, out):
    d = d.copy()
    d['D25_GreenCircular'] = d[items(d, 'D2') + items(d, 'D5')].mean(axis=1) * 100
    specs = {
        'S6 Reference (six dimensions)': D,
        'S5a D2 and D5 merged': ['D1_Digital', 'D25_GreenCircular', 'D3_Organizational',
                                 'D4_HumanCapital', 'D6_SupplyChain'],
        'S5b Without D4': [c for c in D if c != 'D4_HumanCapital'],
        'S5c Without D6': [c for c in D if c != 'D6_SupplyChain'],
        'S3 D2+D5 merged, without D4 and D6': ['D1_Digital', 'D25_GreenCircular',
                                               'D3_Organizational'],
    }
    ref = d[D].mean(axis=1).values
    cref = qclass(ref)
    rows = []
    for k, cols in specs.items():
        X = d[cols].values
        gi = X.mean(axis=1)
        c = qclass(gi)
        r = dict(structure=k, n_dims=len(cols), alpha=alpha(X), pc1=pc1(X),
                 rho_vs_ref=stats.spearmanr(gi, ref).statistic,
                 same_class_pct=100 * (c == cref).mean(), wkappa=wkappa(cref, c))
        for y in Y[:5]:
            ok = d[y].notna().values
            r['rho_' + y[2:]] = stats.spearmanr(gi[ok], d[y].values[ok]).statistic
        r['patent_d'] = cohend(gi, d['Y_Patent'].values)
        r['mean_abs_rho_criteria'] = np.mean([abs(r['rho_' + y[2:]]) for y in Y[:4]])
        rows.append(r)
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(out, 'table3_alternative_structures.csv'), index=False)
    print('\n== Table 3: alternative structures ==')
    print(A.round(3).to_string())
    print('r(D2, D5) = %.3f' % stats.pearsonr(d.D2_Green, d.D5_CircularEconomy).statistic)


# ----------------------------------------------------------------- Table 4
def table4(d, out, reps=10):
    Xt = d[D].values
    y = Xt.mean(axis=1)
    ycls = qclass(y)
    sd_dims = Xt.std(0, ddof=1)
    a_dims = np.array([alpha(d[items(d, c.split('_')[0])].values) for c in D])
    sem = sd_dims * np.sqrt(1 - a_dims)          # reliability-based SEM per dimension
    print('\n== Table 4: noise sensitivity ==')
    print('dimension SD', sd_dims.round(1), '| alpha', a_dims.round(2), '| SEM', sem.round(1))
    iqr = np.subtract(*np.percentile(y, [75, 25]))

    def reg_models():
        return {'LR': make_pipeline(StandardScaler(), LinearRegression()),
                'RF': RandomForestRegressor(n_estimators=150, max_features=None,
                                            min_samples_leaf=5, n_jobs=-1, random_state=0),
                'SVR': make_pipeline(StandardScaler(),
                                     SVR(kernel='rbf', gamma=1.0, C=iqr / 1.349,
                                         epsilon=iqr / 13.49))}

    def cls_models():
        return {'kNN': make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
                'Tree': DecisionTreeClassifier(min_samples_split=10, random_state=0),
                'SVM': SVC(kernel='linear', C=1.0)}

    levels = [('0', 0), ('2', 2), ('3', 3), ('5 (paper)', 5), ('8', 8), ('10', 10),
              ('15', 15), ('Reliability-based SEM', None)]
    out_rows = []
    for lab, s in levels:
        res = {k: [] for k in ['LR', 'RF', 'SVR', 'kNN', 'Tree', 'SVM']}
        for rep in range(reps):
            r = np.random.default_rng(1000 + rep)
            noise = r.standard_normal(Xt.shape) * (sem if s is None else s)
            Xo = np.clip(Xt + noise, 0, 100)
            for tr, te in KFold(5, shuffle=True, random_state=rep).split(Xo):
                for k, m in reg_models().items():
                    p = m.fit(Xo[tr], y[tr]).predict(Xo[te])
                    res[k].append(1 - ((y[te] - p) ** 2).sum()
                                  / ((y[te] - y[te].mean()) ** 2).sum())
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(Xo, ycls):
                for k, m in cls_models().items():
                    res[k].append((m.fit(Xo[tr], ycls[tr]).predict(Xo[te]) == ycls[te]).mean())
        row = {'noise_SD': lab}
        for k, v in res.items():
            row[('CV_R2_' if k in ['LR', 'RF', 'SVR'] else 'CV_acc_') + k] = np.mean(v)
        for k, v in res.items():
            row['sd_' + k] = np.std(v)
        out_rows.append(row)
        print('%-22s' % lab, {k: round(np.mean(v), 3) for k, v in res.items()})
    pd.DataFrame(out_rows).to_csv(os.path.join(out, 'table4_noise_sensitivity.csv'), index=False)


# ----------------------------------------------------------------- Table 5
def table5(d, e, out):
    gi = d[D].mean(axis=1).values
    man = (d.Sector == 'Manufacturing').values
    qPL = np.quantile(gi, [.25, .5, .75])
    qEU = np.quantile(e[D].mean(axis=1).values, [.25, .5, .75])
    rows = []
    for lab, q in [('Sample quartiles (paper)', qPL), ('EU27 manufacturing quartiles', qEU),
                   ('Fixed scale points 25/50/75', np.array([25, 50, 75]))]:
        for grp, mask in [('All Polish enterprises', np.ones(len(gi), bool)),
                          ('Polish manufacturing', man)]:
            c = qclass(gi[mask], q)
            sh = [100 * (c == k).mean() for k in [1, 2, 3, 4]]
            rows.append(dict(thresholds=lab, cut_points=' / '.join(f'{x:.1f}' for x in q),
                             group=grp, Low=sh[0], Medium=sh[1], High=sh[2], Advanced=sh[3]))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, 'table5_threshold_alternatives.csv'), index=False)
    print('\n== Table 5: thresholds ==')
    print(T.round(1).to_string())
    r = np.random.default_rng(5)
    B = np.array([np.quantile(gi[r.integers(0, len(gi), len(gi))], [.25, .5, .75])
                  for _ in range(2000)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    print('Bootstrap 95% CI of sample cut-points:', [f'{a:.1f}-{b:.1f}' for a, b in zip(lo, hi)])
    print('Mean index: EU27 manufacturing %.1f, Polish manufacturing %.1f'
          % (e[D].mean(axis=1).mean(), gi[man].mean()))


# ----------------------------------------------------------------- class stability
def class_stability(d, out, R=2000):
    """Monte Carlo bands (Gamma weights, noise SD = 3) and class agreement
    under linear, geometric and Mazziotta-Pareto (MPI) aggregation."""
    X = d[D].values
    n = len(X)
    w0 = np.ones(6) / 6
    gi = X @ w0
    q = np.quantile(gi, [.25, .5, .75])
    rr = np.random.default_rng(7)
    sim = np.empty((n, R))
    for i in range(R):
        w = rr.gamma(w0 * 50, 1)
        w /= w.sum()
        sim[:, i] = np.clip(X + 3 * rr.standard_normal(X.shape), 0, 100) @ w
    lo, hi = np.percentile(sim, [2.5, 97.5], axis=1)
    cross = np.zeros(n, bool)
    for t in q:
        cross |= (lo < t) & (hi > t)
    geo = np.exp(np.log(np.maximum(X, 1)) @ w0)
    Z = 100 + 10 * (X - X.mean(0)) / X.std(0, ddof=1)
    M = Z @ w0
    S = np.sqrt(((Z - M[:, None]) ** 2) @ w0)
    mpi = M - S * (S / M)
    cl = np.vstack([qclass(gi), qclass(geo), qclass(mpi)])
    agree = (cl == cl[0]).all(0)
    adj = (np.abs(cl - cl[0]).max(0) <= 1)
    wl = qclass(X.min(1))
    res = pd.DataFrame(dict(metric=[
        'MC 95% band crosses a cut-point (%)',
        'Same class under linear, geometric and MPI (%)',
        'At most one class apart across the three (%)',
        'Same class among firms whose band lies in one class (%)',
        'Same class among boundary firms (%)',
        'Same class under linear and weakest-link (%)'],
        value=[100 * cross.mean(), 100 * agree.mean(), 100 * adj.mean(),
               100 * agree[~cross].mean(), 100 * agree[cross].mean(),
               100 * (wl == cl[0]).mean()]))
    res.to_csv(os.path.join(out, 'class_stability.csv'), index=False)
    print('\n== Class stability ==')
    print(res.round(1).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data.csv', help='Polish enterprises (n = 426)')
    ap.add_argument('--eu', default='data_EU27_manufacturing.csv',
                    help='EU27 manufacturing firms (n = 1,989)')
    ap.add_argument('--out', default='results', help='output folder for CSV tables')
    ap.add_argument('--reps', type=int, default=10, help='noise draws per level (Table 4)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.data)
    e = pd.read_csv(a.eu)
    print('Polish enterprises: n = %d; GI40-RI mean %.2f (SD %.2f)'
          % (len(d), d[D].mean(axis=1).mean(), d[D].mean(axis=1).std()))
    table2(d, a.out)
    table3(d, a.out)
    table5(d, e, a.out)
    class_stability(d, a.out)
    table4(d, a.out, reps=a.reps)
    print('\nCSV tables written to', os.path.abspath(a.out))


if __name__ == '__main__':
    main()
