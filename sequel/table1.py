"""Table 1: characteristics of development and validation datasets (computed from the processed metadata)."""
import os, json, ast, numpy as np, pandas as pd
R = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); P = f'{R}/data/proc'
rows = []


def fmt_age(a):
    a = pd.to_numeric(a, errors='coerce'); a = a[(a > 0) & (a < 110)]
    return f'{a.median():.0f} ({a.quantile(.25):.0f}–{a.quantile(.75):.0f})' if len(a) else 'NA'


# MIMIC (age/sex not in open ECG release -> NA)
d = np.load(f'{P}/mimic/derived.npz'); C = np.load(f'{P}/text/ecg_concepts.npy'); voc = json.load(open(f'{P}/text/vocab.json'))['concepts']
for sp in ['train', 'val', 'test']:
    m = d['split'] == sp
    rows.append(dict(dataset=f'MIMIC-IV-ECG ({sp})', country='USA', role={'train': 'pretraining', 'val': 'validation', 'test': 'internal evaluation'}[sp],
                     ecgs=int(m.sum()), patients=int(len(np.unique(d['subj'][m]))), age='NA', female='NA',
                     af=f"{100 * C[m, voc.index('atrial_fibrillation')].mean():.1f}", labels='machine statements (46 concepts)'))
pt = pd.read_parquet(f'{P}/ptbxl/meta.parquet'); codes = pt.scp_codes.apply(ast.literal_eval)
rows.append(dict(dataset='PTB-XL', country='Germany', role='external: diagnosis, serial', ecgs=len(pt), patients=pt.patient_id.nunique(),
                 age=fmt_age(pt.age), female=f'{100 * (pt.sex == 1).mean():.1f}', af=f"{100 * codes.apply(lambda c: 'AFIB' in c).mean():.1f}", labels='71 SCP statements (cardiologist)'))
for ds, ctry, role in [('cpsc2018', 'China', 'external: diagnosis'), ('georgia', 'USA', 'external: diagnosis'), ('ecgarr', 'China', 'external: diagnosis (Chapman–Ningbo)')]:
    if not os.path.exists(f'{P}/{ds}/meta.parquet'): continue
    m = pd.read_parquet(f'{P}/{ds}/meta.parquet')
    af = m.dx.astype(str).str.contains('164889003').mean()
    fem = m.sex.astype(str).str.lower().str.startswith('f').mean()
    rows.append(dict(dataset=ds, country=ctry, role=role, ecgs=len(m), patients='NA', age=fmt_age(m.age), female=f'{100 * fem:.1f}', af=f'{100 * af:.1f}', labels='SNOMED-CT diagnoses'))
if os.path.exists(f'{P}/code15/meta.parquet'):
    m = pd.read_parquet(f'{P}/code15/meta.parquet')
    rows.append(dict(dataset='CODE-15%', country='Brazil', role='external: abnormalities, mortality', ecgs=len(m), patients=m.patient_id.nunique(), age=fmt_age(m.age),
                     female=f'{100 * (1 - m.is_male.astype(float)).mean():.1f}', af=f'{100 * m.AF.astype(float).mean():.1f}', labels='6 abnormalities; death (follow-up)'))
if os.path.exists(f'{P}/samitrop/meta.parquet'):
    m = pd.read_parquet(f'{P}/samitrop/meta.parquet')
    rows.append(dict(dataset='SaMi-Trop', country='Brazil', role='external: Chagas cardiomyopathy, mortality', ecgs=len(m), patients=len(m), age=fmt_age(m.age),
                     female=f'{100 * (1 - m.is_male.astype(str).str.lower().eq("true").astype(float)).mean():.1f}', af='NA', labels='serology-confirmed Chagas; death (follow-up)'))
m = pd.read_parquet(f'{P}/cinc2017/meta.parquet')
rows.append(dict(dataset='CinC 2017 (AliveCor)', country='USA', role='external: real single-lead', ecgs=len(m), patients='NA', age='NA', female='NA',
                 af=f"{100 * (m.label == 'A').mean():.1f}", labels='N / AF / other / noisy (expert)'))
T = pd.DataFrame(rows); T.to_csv(f'{R}/paper/table1.csv', index=False); print(T.to_markdown(index=False))
