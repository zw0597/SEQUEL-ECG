"""External diagnostic benchmark following the MERL protocol (Liu et al., ICML 2024; official train/val/test csv splits):
PTB-XL super/sub/form/rhythm, CPSC2018 (icbeb), Chapman-Shaoxing (CSN). Linear probe with 1/10/100% of the training split
(3 seeds for 1% and 10%) and zero-shot (TRACE; CKEPE prompts). Metric: macro AUROC on the official test split.
usage: eval_benchmark.py MODEL [--configs 12,I] [--zeroshot]
Writes runs/results/bench_<model>.json"""
import os, sys, json, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import featcache, evalkit

ROOT = (os.environ.get('TRACE_ROOT') or os.path.expanduser('~/trace_work')) + ('')
SPL = f'{ROOT}/baselines/src_MERL-ICML2024/MERL-ICML2024-HEAD/finetune/data_split'
TASKS = {'ptbxl_super': ('ptbxl', 'ptbxl/super_class/ptbxl_super_class'), 'ptbxl_sub': ('ptbxl', 'ptbxl/sub_class/ptbxl_sub_class'),
         'ptbxl_form': ('ptbxl', 'ptbxl/form/ptbxl_form'), 'ptbxl_rhythm': ('ptbxl', 'ptbxl/rhythm/ptbxl_rhythm'),
         'cpsc2018': ('cpsc2018', 'icbeb/icbeb'), 'chapman': ('ecgarr', 'chapman/chapman')}
_rowmap = {}


def rows_for(ds, df):
    """map split-csv rows to row indices of our standardised arrays"""
    if ds not in _rowmap:
        m = pd.read_parquet(f'{ROOT}/data/proc/{ds}/meta.parquet')
        key = m.ecg_id.astype(int) if ds == 'ptbxl' else m.record.astype(str)
        _rowmap[ds] = {k: i for i, k in enumerate(key)}
    rm = _rowmap[ds]
    if ds == 'ptbxl': keys = df.ecg_id.astype(int)
    elif ds == 'cpsc2018': keys = df.filename.astype(str)
    else: keys = df.ecg_path.apply(lambda p: os.path.basename(p).replace('.mat', ''))
    return np.array([rm.get(k, -1) for k in keys])


def label_cols(df, task):
    skip = {'ecg_id', 'patient_id', 'strat_fold', 'filename_lr', 'filename_hr', 'super_class', 'sub_class', 'form', 'rhythm',
            'ecg_path', 'age', 'diagnose', 'filename', 'validation', 'sex', 'scp_codes', 'all_diag'}
    return [c for c in df.columns if c not in skip]


def load_task(task):
    ds, pre = TASKS[task]
    sp = {s: pd.read_csv(f'{SPL}/{pre}_{s}.csv') for s in ['train', 'val', 'test']}
    cols = label_cols(sp['train'], task)
    out = {}
    for s, df in sp.items():
        r = rows_for(ds, df); ok = r >= 0
        out[s] = (r[ok], df.loc[ok, cols].values.astype(int))
        if (~ok).sum(): print(f'  {task}/{s}: {(~ok).sum()} rows not found', flush=True)
    return ds, cols, out


def features(model, ds, cfg, kind):
    f = featcache.get(model, ds, cfg)
    if 'feat' in f: return f['feat']
    return {'state': f['state'], 'state+trait': np.concatenate([f['state'], f['trait']], 1)}[kind]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--configs', default='12')
    ap.add_argument('--kind', default='state+trait'); ap.add_argument('--zeroshot', action='store_true')
    ap.add_argument('--tasks', default=','.join(TASKS)); ap.add_argument('--fracs', default='0.01,0.1,1.0')
    a = ap.parse_args()
    os.makedirs(f'{ROOT}/runs/results', exist_ok=True)
    outp = f'{ROOT}/runs/results/bench_{a.model.replace(":", "_")}_{a.kind}.json'
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    prompts = json.load(open(f'{ROOT}/baselines/src_MERL-ICML2024/MERL-ICML2024-HEAD/zeroshot/CKEPE_prompt.json'))
    for task in a.tasks.split(','):
        ds, cols, sp = load_task(task)
        for cfg in a.configs.split(','):
            F = features(a.model, ds, cfg, a.kind)
            (itr, ytr), (iva, yva), (ite, yte) = sp['train'], sp['val'], sp['test']
            for frac in map(float, a.fracs.split(',')):
                key = f'{task}|{cfg}|lp{frac}'
                if key in res: continue
                vals = []
                for seed in ([0] if frac == 1.0 else [0, 1, 2]):
                    r = np.random.default_rng(seed); n = max(int(round(len(itr) * frac)), 1)
                    sel = r.choice(len(itr), n, replace=False)
                    P = evalkit.linear_probe(F[itr[sel]], ytr[sel], F[iva], yva, F[ite])
                    vals.append(evalkit.macro_auc(yte, P))
                    if frac == 1.0: np.save(f'{ROOT}/runs/results/pred_{a.model.replace(":", "_")}_{a.kind}_{task}_{cfg}.npy', P)
                res[key] = {'auc': float(np.mean(vals)), 'sd': float(np.std(vals)), 'runs': vals}
                print(key, round(res[key]['auc'], 4), flush=True)
                json.dump(res, open(outp, 'w'), indent=1)
            if a.zeroshot and a.model.startswith('trace:'):
                key = f'{task}|{cfg}|zs'
                if key in res: continue
                parts = a.model.split(':'); m = evalkit.load_trace(parts[1], parts[2] if len(parts) > 2 else 'model_final.pt')
                U = featcache.get(a.model, ds, cfg)['u'][ite]
                cp = {c: [p.strip() for p in prompts.get(c, c).split(',') if p.strip()] or [c] for c in cols}
                names, S = evalkit.zero_shot_scores(m, U, cp)
                res[key] = {'auc': evalkit.macro_auc(yte, S)}
                print(key, round(res[key]['auc'], 4), flush=True)
                json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
