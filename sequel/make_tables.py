"""Main and supplementary tables generated directly from runs/results/*.json (no hand-typed numbers).
Outputs paper/tables/*.md and *.csv."""
import os, json, numpy as np, pandas as pd
R = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); RES = f'{R}/runs/results'; OUT = f'{R}/paper/tables'; os.makedirs(OUT, exist_ok=True)
L = lambda n: json.load(open(f'{RES}/{n}.json')) if os.path.exists(f'{RES}/{n}.json') else {}
M = {'TRACE': 'trace_trace_main', 'ECGFounder': 'ecgfounder12', 'MERL': 'merl_res18', 'HuBERT-ECG': 'hubert_base'}
BENCH = {m: L(f'bench_{k}_state+trait' if m == 'TRACE' else f'bench_{k}_feat') for m, k in M.items()}
INT = {m: L(f'internal_{k}') for m, k in M.items()}
EXT = {m: L(f'external_{k}') for m, k in M.items()}
HAR = {m: L(f'harmonized_{k}') for m, k in M.items()}
MZS = L('bench_merl_zeroshot')
f3 = lambda x: '–' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.3f}'
g = lambda d, k, f='auc': d.get(k, {}).get(f, np.nan)
ci = lambda d, k: (f"{g(d, k):.3f} ({d[k]['lo']:.3f}–{d[k]['hi']:.3f})" if k in d and 'lo' in d[k] else f3(g(d, k)))


def save(df, name):
    df.to_csv(f'{OUT}/{name}.csv', index=False); open(f'{OUT}/{name}.md', 'w').write(df.to_markdown(index=False)); print(f'== {name}\n', df.to_markdown(index=False), '\n')


# Table 2: diagnosis benchmark (12-lead) + lead I
TASKS = [('ptbxl_super', 'PTB-XL super'), ('ptbxl_sub', 'PTB-XL sub'), ('ptbxl_form', 'PTB-XL form'), ('ptbxl_rhythm', 'PTB-XL rhythm'), ('cpsc2018', 'CPSC2018'), ('chapman', 'Chapman')]
rows = []
for cfg in ['12', 'I']:
    for m in M:
        for fr, lab in [('0.01', '1%'), ('0.1', '10%'), ('1.0', '100%')]:
            r = {'Leads': cfg, 'Model': m, 'Setting': f'Linear probe {lab}'}
            vals = [g(BENCH[m], f'{t}|{cfg}|lp{fr}') for t, _ in TASKS]
            r.update({n: f3(v) for (t, n), v in zip(TASKS, vals)}); r['Mean'] = f3(np.nanmean(vals) if not all(np.isnan(vals)) else np.nan); rows.append(r)
    for m, d, key in [('TRACE', BENCH['TRACE'], 'zs'), ('MERL', MZS, 'zs')]:
        r = {'Leads': cfg, 'Model': m, 'Setting': 'Zero-shot'}; vals = [g(d, f'{t}|{cfg}|{key}') for t, _ in TASKS]
        r.update({n: f3(v) for (t, n), v in zip(TASKS, vals)}); r['Mean'] = f3(np.nanmean(vals)); rows.append(r)
save(pd.DataFrame(rows), 'table2_diagnosis')

# Table 3: serial comparison, incident AF, prognosis
F = ['atrial_fibrillation', 'lbbb', 'rbbb', 'first_degree_av_block', 'acute_mi_stemi', 'st_t_ischemia', 'prolonged_qt', 'lvh',
     'paced_rhythm', 'left_axis_deviation', 'inferior_infarct', 'anterior_infarct']
rows = []
for m in M:
    d, e = INT[m], EXT[m]
    nov = lambda cfg, kind: np.nanmean([g(d, f'novelty|{cfg}|{f}|{kind}') for f in F]) if any(f'novelty|{cfg}|{f}|{kind}' in d for f in F) else np.nan
    rows.append({'Model': m,
                 'Novelty 12-lead, current only': f3(nov('12', 'single')), 'Novelty 12-lead, pair': f3(nov('12', 'pair')),
                 'Novelty lead I vs prior 12-lead, pair': f3(nov('I', 'pair')),
                 'Novelty, change head (no labels)': f3(nov('12', 'zeroshot_head')) if m == 'TRACE' else '–',
                 'PTB-XL serial novelty, pair': ci(e, 'ptbxl_serial|novelty|pair'),
                 'PTB-XL any-new, pair': ci(e, 'ptbxl_serial|anynew|pair'),
                 'PTB-XL any-new, change head (no labels)': ci(e, 'ptbxl_serial|anynew|zeroshot_head') if m == 'TRACE' else '–'})
save(pd.DataFrame(rows), 'table3a_serial')
rows = []
for m in M:
    d, e = INT[m], EXT[m]
    mo = lambda k: (f"{e[k]['cindex']:.3f} ({e[k]['lo']:.3f}–{e[k]['hi']:.3f})" if k in e else '–')
    rows.append({'Model': m, 'Incident AF, all labels': ci(d, 'incAF|12|all_ci'),
                 'Incident AF, 10 positives': f3(g(d, 'incAF|12|npos10')), 'Incident AF, 100 positives': f3(g(d, 'incAF|12|npos100')),
                 'Incident AF serial cohort, index': ci(d, 'incAF_ser|12|index'), 'Incident AF serial cohort, +prior': ci(d, 'incAF_ser|12|index+prior'),
                 'CinC2017 AF lead I, 10 positives': f3(g(e, 'cinc2017|AF|lp_npos10')), 'CinC2017 AF, all': f3(g(e, 'cinc2017|AF|lp_nposNone')),
                 'CinC2017 AF zero-shot': ci(e, 'cinc2017|AF|zeroshot') if m == 'TRACE' else '–',
                 'CODE-15% mortality C (ECG)': mo('code15|mortality|ecg'), 'CODE-15% mortality C (ECG+age+sex)': mo('code15|mortality|ecg+agesex')})
save(pd.DataFrame(rows), 'table3b_prediction')

# Table S: harmonised multinational deployment (mean of six labels)
SITES = [('mimic_test', 'MIMIC (held-out)'), ('ptbxl', 'PTB-XL'), ('cpsc2018', 'CPSC2018'), ('ecgarr', 'Chapman–Ningbo'), ('georgia', 'Georgia'), ('code15', 'CODE-15%')]
LB = ['AF', '1dAVb', 'RBBB', 'LBBB', 'SB', 'ST']
rows = []
for cfg in ['12', 'I', 'II']:
    for m in M:
        h = HAR[m]
        if not h: continue
        r = {'Leads': cfg, 'Model': m}
        for s, n in SITES:
            r[n] = f3(np.nanmean([g(h, f'{s}|{cfg}|{l}|auc') for l in LB if f'{s}|{cfg}|{l}|auc' in h]) if any(f'{s}|{cfg}|{l}|auc' in h for l in LB) else np.nan)
        rows.append(r)
        if m == 'TRACE':
            r = {'Leads': cfg, 'Model': 'TRACE zero-shot'}
            for s, n in SITES: r[n] = f3(np.nanmean([g(h, f'{s}|{cfg}|{l}|zs') for l in LB if f'{s}|{cfg}|{l}|zs' in h]))
            rows.append(r)
save(pd.DataFrame(rows), 'tableS_harmonized_auc')
rows = []
for m in M:
    h = HAR[m]
    if not h: continue
    for cfg in ['12', 'I']:
        for s, n in SITES:
            t = [h.get(f'{s}|{cfg}|{l}|trust', {}) for l in LB]; tl = [h.get(f'{s}|{cfg}|{l}|trust_local200', {}) for l in LB]
            mean = lambda xs, k: np.nanmean([x.get(k, np.nan) for x in xs]) if xs else np.nan
            mn = lambda xs, k: np.nanmin([x.get(k, np.nan) for x in xs]) if xs else np.nan
            rows.append({'Model': m, 'Leads': cfg, 'Site': n, 'ECE': f3(mean(t, 'ece')), 'Coverage (mean)': f3(mean(t, 'coverage')), 'Coverage (worst label)': f3(mn(t, 'coverage')),
                         'Abstention': f3(mean(t, 'abstain')), 'Accuracy when decisive': f3(mean(t, 'acc_decisive')),
                         'Local-200 coverage (mean)': f3(mean(tl, 'coverage')), 'Local-200 coverage (worst)': f3(mn(tl, 'coverage'))})
save(pd.DataFrame(rows), 'tableS_trust')
rows = []
for m in M:
    h = HAR[m]
    for s, n in SITES[1:]:
        for grp in ['female', 'male', 'age<50', 'age50-69', 'age>=70']:
            k = f'{s}|12|AF|sub|{grp}'
            if k in h: rows.append({'Model': m, 'Site': n, 'Subgroup': grp, 'AF AUROC': f3(h[k]['auc']), 'n': h[k]['n'], 'AF cases': h[k]['pos'], 'ECE': f3(h[k]['ece'])})
save(pd.DataFrame(rows), 'tableS_subgroups')
rows = []
for m in M:
    d = INT[m]
    for cfg in ['12', 'limb6', 'II', 'I']:
        key = 'measridge' if m == 'TRACE' else 'meas'
        rows.append({'Model': m, 'Leads': cfg, **{n.upper(): f3(g(d, f'{key}|{cfg}|{n}', 'mae')) for n in ['pr', 'qrs', 'qt', 'qtc']},
                     **({f'{n.upper()} (pretrained head)': f3(g(d, f'meas|{cfg}|{n}', 'mae')) for n in ['qtc']} if m == 'TRACE' else {})})
save(pd.DataFrame(rows).rename(columns={'QTC': 'QTc', 'QTC (pretrained head)': 'QTc (pretrained head)'}).fillna('–').replace('nan', '–'), 'tableS_intervals')
# ablations
rows = []
for n in ['full', 'no_serial', 'no_trait', 'hard_clip', 'no_distill']:
    b, e = L(f'bench_trace_abl_{n}_state+trait'), L(f'external_trace_abl_{n}')
    if not b: continue
    rows.append({'Variant': n, **{f'{t} {c} {s}': f3(g(b, f'{t}|{c}|{s}')) for t in ['ptbxl_super', 'cpsc2018'] for c in ['12', 'I'] for s in ['lp0.01', 'zs']},
                 'PTB-XL serial novelty (pair)': f3(g(e, 'ptbxl_serial|novelty|pair')), 'PTB-XL any-new (head)': f3(g(e, 'ptbxl_serial|anynew|zeroshot_head')),
                 'CinC AF zero-shot': f3(g(e, 'cinc2017|AF|zeroshot'))})
if rows: save(pd.DataFrame(rows), 'tableS_ablation')
