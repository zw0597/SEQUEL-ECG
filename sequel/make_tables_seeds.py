"""Two-seed ablation tables (pretraining seeds 0 and 1; 4,000-step models).
Writes paper/tables/tableS_ablation_2seed.md|csv (benchmark/external) and tableS_ablation_internal_2seed.md|csv."""
import os, json, numpy as np, pandas as pd
R = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); RES = f'{R}/runs/results'; OUT = f'{R}/paper/tables'
L = lambda n: json.load(open(f'{RES}/{n}.json')) if os.path.exists(f'{RES}/{n}.json') else {}
VARS = ['full', 'no_serial', 'no_trait', 'hard_clip', 'no_distill']
NAME = {'full': 'Full model', 'no_serial': 'No serial-change objective', 'no_trait': 'No trait contrast', 'hard_clip': 'Hard (CLIP) targets', 'no_distill': 'No lead-subset distillation'}
def g(d, k, f='auc'): return d[k][f] if k in d and isinstance(d[k], dict) and f in d[k] else np.nan
def cell(a, b): return '–' if np.isnan(a) or np.isnan(b) else f'{(a + b) / 2:.3f} ({a:.3f}, {b:.3f})'
rows = []
for v in VARS:
    b0, b1 = L(f'bench_trace_abl_{v}_state+trait'), L(f'bench_trace_abl_{v}_s1_state+trait')
    e0, e1 = L(f'external_trace_abl_{v}'), L(f'external_trace_abl_{v}_s1')
    r = {'Variant': NAME[v]}
    for t, tn in [('ptbxl_super', 'PTB-XL super'), ('cpsc2018', 'CPSC2018')]:
        for c in ['12', 'I']:
            r[f'{tn} {"12-lead" if c == "12" else "lead I"} 1% LP'] = cell(g(b0, f'{t}|{c}|lp0.01'), g(b1, f'{t}|{c}|lp0.01'))
            r[f'{tn} {"12-lead" if c == "12" else "lead I"} zero-shot'] = cell(g(b0, f'{t}|{c}|zs'), g(b1, f'{t}|{c}|zs'))
    r['PTB-XL serial novelty (pair probe)'] = cell(g(e0, 'ptbxl_serial|novelty|pair'), g(e1, 'ptbxl_serial|novelty|pair'))
    r['PTB-XL any new finding (change head, no labels)'] = cell(g(e0, 'ptbxl_serial|anynew|zeroshot_head'), g(e1, 'ptbxl_serial|anynew|zeroshot_head'))
    r['CinC 2017 AF zero-shot (lead I)'] = cell(g(e0, 'cinc2017|AF|zeroshot'), g(e1, 'cinc2017|AF|zeroshot'))
    rows.append(r)
A = pd.DataFrame(rows)
i0, i1 = L('ablation_internal'), L('ablation_internal_s1'); rows = []
for v in VARS:
    r = {'Variant': NAME[v]}
    for k, kn in [('novelty_12', 'Novelty 12-lead'), ('novelty_I', 'Novelty lead I vs prior 12-lead'), ('newX_head', 'New-finding detection, change head (no labels)'),
                  ('incAF', 'Incident AF, all labels'), ('incAF_npos10', 'Incident AF, 10 positives')]:
        r[kn] = cell(i0.get(f'{v}|{k}', np.nan), i1.get(f'{v}|{k}', np.nan))
    if v != 'full':
        for k, kn in [('novelty_12', 'novelty 12-lead'), ('novelty_I', 'novelty lead I'), ('incAF', 'incident AF')]:
            d0, d1 = i0.get(f'full-{v}|{k}', {}), i1.get(f'full-{v}|{k}', {})
            r[f'Δ full − variant, {kn}: seed 0 / seed 1 (p_Holm)'] = (f"{d0['delta']:+.3f} ({d0['p_holm']:.3f}) / {d1['delta']:+.3f} ({d1['p_holm']:.3f})" if d0 and d1 else '–')
    rows.append(r)
B = pd.DataFrame(rows).fillna('–')
for name, df in [('tableS_ablation_2seed', A), ('tableS_ablation_internal_2seed', B)]:
    df.to_csv(f'{OUT}/{name}.csv', index=False); open(f'{OUT}/{name}.md', 'w').write(df.to_markdown(index=False)); print('==', name, df.shape)
