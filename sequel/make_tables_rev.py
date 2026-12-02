"""Supplementary tables for the revision analyses (S12 incident AF utility/robustness, S13 native-500 Hz check,
S14 computational cost, S15 Chagas/SaMi-Trop, S16 serial novelty vs conventional measurements)."""
import os, json, numpy as np, pandas as pd
R = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); RES = f'{R}/runs/results'; OUT = f'{R}/paper/tables'
L = lambda n: json.load(open(f'{RES}/{n}.json'))
M = ['TRACE', 'ECGFounder', 'MERL', 'HuBERT-ECG']
f3 = lambda x: f'{x:.3f}'
ri = L('rev_internal'); rows = []
for m in M:
    u = ri[f'incAF_utility|{m}']; o = u['operating']
    r = {'Model': m, 'Brier score': f"{u['brier']:.4f}"}
    for sp in ['spec0.8', 'spec0.9']:
        s = sp.replace('spec', 'Spec ')
        r[f'{s}: sensitivity'] = f3(o[sp]['sens']); r[f'{s}: PPV'] = f3(o[sp]['ppv']); r[f'{s}: NPV'] = f3(o[sp]['npv'])
    thr = np.array(u['thresholds']); nb = np.array(u['net_benefit'])
    for t in [0.05, 0.10, 0.20]: r[f'Net benefit at {int(t * 100)}%'] = f"{nb[np.argmin(abs(thr - t))]:.4f}"
    rows.append(r)
ta = np.array(ri['incAF_utility|TRACE']['treat_all']); thr = np.array(ri['incAF_utility|TRACE']['thresholds'])
rows.append({'Model': 'Treat all', **{f'Net benefit at {int(t * 100)}%': f"{ta[np.argmin(abs(thr - t))]:.4f}" for t in [0.05, 0.10, 0.20]}})
s12a = pd.DataFrame(rows).fillna('–')
names = {'h180': '6-month horizon', 'h730': '2-year horizon', 'washout30': '30-day washout', 'min2later': '≥2 follow-up ECGs'}
rows = []
for k, nm in names.items():
    d = ri[f'incAF_sens|{k}']
    rows.append({'Outcome definition': nm, 'n': d['n'], 'Events': d['pos'], **{f'{m} (all labels)': f3(d[m]) for m in M}, **{f'{m} (10 positives)': f3(d[m + '_npos10']) for m in M}})
s12b = pd.DataFrame(rows)
n5 = L('rev_native500'); rows = []
for k, v in n5.items():
    mdl, task, fr = k.split('|')
    rows.append({'Model': {'ecgfounder12': 'ECGFounder', 'merl_res18': 'MERL'}[mdl], 'Task': task.replace('ptbxl_', 'PTB-XL '), 'Labels': fr.replace('lp', '').replace('0.01', '1%').replace('1.0', '100%'),
                 'Native 500 Hz': f3(v['native500']), 'Standardised 100 Hz (main analysis)': f3(v['standardised100']), 'Difference': f"{v['native500'] - v['standardised100']:+.3f}"})
s13 = pd.DataFrame(rows)
ef = L('rev_efficiency')
s14 = pd.DataFrame([{'Model': m, 'Encoder parameters (millions)': f"{ef[m]['params_M']:.1f}", 'CPU latency per 12-lead ECG (ms)': f"{ef[m]['ms']:.1f}",
                     'Lead I only (ms)': (f"{ef[m]['ms_lead_I']:.1f}" if 'ms_lead_I' in ef[m] else '–'), 'Input': ef[m]['input']} for m in M])
ch = L('rev_chagas'); rows = []
for m in M:
    c = ch[f'chagas_cv|{m}']; t = ch[f'chagas_samitrop|{m}']
    rows.append({'Model': m, 'CODE-15% Chagas, all labels': f"{c['auc']:.3f} ({c['lo']:.3f}–{c['hi']:.3f})",
                 **{f'{n} positives': f3(ch[f'chagas_cv_npos{n}|{m}']) for n in [10, 50, 100, 500]},
                 'SaMi-Trop transfer': f"{t['auc']:.3f} ({t['lo']:.3f}–{t['hi']:.3f})",
                 'SaMi-Trop mortality, ECG': (lambda e: f"{e['cindex']:.3f} ({e['lo']:.3f}–{e['hi']:.3f})")(ch[f'samitrop_mortality|ecg|{m}']),
                 'SaMi-Trop mortality, ECG + age + sex': (lambda e: f"{e['cindex']:.3f} ({e['lo']:.3f}–{e['hi']:.3f})")(ch[f'samitrop_mortality|ecg+agesex|{m}'])})
s15 = pd.DataFrame(rows)
nm_ = ri['novelty_meas']
s16 = pd.DataFrame([{'Finding': k.replace('_', ' '), 'Conventional measurements': f3(v['meas']), 'TRACE': f3(v['trace'])} for k, v in nm_['per_finding'].items()]
                   + [{'Finding': 'Pooled (12 findings)', 'Conventional measurements': f3(nm_['measurements']), 'TRACE': f3(nm_['trace'])},
                      {'Finding': 'Pooled, TRACE + measurements', 'Conventional measurements': '–', 'TRACE': f3(nm_['trace_plus_meas'])}])
for name, df in [('tableS12a_incaf_utility', s12a), ('tableS12b_incaf_sensitivity', s12b), ('tableS13_native500', s13), ('tableS14_efficiency', s14),
                 ('tableS15_chagas', s15), ('tableS16_novelty_measurements', s16)]:
    df.to_csv(f'{OUT}/{name}.csv', index=False); open(f'{OUT}/{name}.md', 'w').write(df.to_markdown(index=False)); print('==', name, df.shape)
# S19 complementarity: ECGFounder + TRACE feature fusion
if os.path.exists(f'{RES}/rev_fusion.json'):
    fu = L('rev_fusion'); be = L('bench_ecgfounder12_feat'); bt = L('bench_trace_trace_main_state+trait'); rows = []
    TN = {'ptbxl_super': 'PTB-XL super', 'ptbxl_sub': 'PTB-XL sub', 'ptbxl_form': 'PTB-XL form', 'ptbxl_rhythm': 'PTB-XL rhythm', 'cpsc2018': 'CPSC2018', 'chapman': 'Chapman'}
    for cfg in ['12', 'I']:
        for t, tn in TN.items():
            r = {'Leads': '12-lead' if cfg == '12' else 'Lead I', 'Task': tn}
            for fr, fl in [('0.01', '1%'), ('0.1', '10%'), ('1.0', '100%')]:
                k = f'{t}|{cfg}|lp{fr}'
                if k not in fu: continue
                r[f'{fl}: TRACE'] = f3(bt[k]['auc']); r[f'{fl}: ECGFounder'] = f3(be[k]['auc']); r[f'{fl}: fusion'] = f3(fu[k]['auc'])
                if fr == '1.0' and 'delta' in fu[k]: r['100%: fusion − ECGFounder (95% CI)'] = f"{fu[k]['delta']:+.3f} ({fu[k]['lo']:+.3f} to {fu[k]['hi']:+.3f})"
            rows.append(r)
    s19 = pd.DataFrame(rows)
    if os.path.exists(f'{RES}/rev_fusion_inc.json'):
        fi = L('rev_fusion_inc')
        s19b = pd.DataFrame([{'Training positives': {'10': '10', '100': '100', 'None': 'all'}[n], **{nm: (f"{fi[f'incAF|{v}|npos{n}']['auc']:.3f}" + (f" ± {fi[f'incAF|{v}|npos{n}']['sd']:.3f}" if n != 'None' else ''))
                              for v, nm in [('trace', 'TRACE'), ('ecgfounder', 'ECGFounder'), ('fusion', 'Fusion')]}} for n in ['10', '100', 'None']])
        s19b.to_csv(f'{OUT}/tableS19b_fusion_incaf.csv', index=False); open(f'{OUT}/tableS19b_fusion_incaf.md', 'w').write(s19b.to_markdown(index=False))
    s19.to_csv(f'{OUT}/tableS19_fusion.csv', index=False); open(f'{OUT}/tableS19_fusion.md', 'w').write(s19.to_markdown(index=False)); print('== tableS19_fusion', s19.shape)
