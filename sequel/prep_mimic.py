"""MIMIC-IV-ECG v1.0 -> data/proc/mimic/{x.npy (N,12,1000) float16, meta.parquet}
Reads WFDB records directly from the (deflated) zip, no extraction."""
import os, sys, zipfile, io, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from ecgprep import standardize

ROOT = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data')
ZIP = f'{ROOT}/raw/mimic_ecg/mimic-iv-ecg-1.0.zip'
PFX = 'mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/'
OUT = f'{ROOT}/proc/mimic'
_z = None


def parse_hea(txt):
    lines = [l for l in txt.splitlines() if l.strip() and not l.startswith('#')]
    rec = lines[0].split(); nsig, fs, nsamp = int(rec[1]), float(rec[2].split('/')[0]), int(rec[3])
    gains, base, names = [], [], []
    for l in lines[1:1 + nsig]:
        p = l.split(); assert p[1] == '16', p
        g = p[2].split('/')[0]
        if '(' in g:
            g, b = g.split('('); b = float(b.rstrip(')'))
        else:
            b = float(p[4]) if len(p) > 4 else 0.0
        gains.append(float(g) or 200.0); base.append(b); names.append(p[-1])
    return nsig, fs, nsamp, np.array(gains), np.array(base), names


def work(args):
    global _z
    i, path = args
    if _z is None:
        _z = zipfile.ZipFile(ZIP)
    try:
        hea = _z.read(PFX + path + '.hea').decode()
        nsig, fs, nsamp, g, b, names = parse_hea(hea)
        raw = np.frombuffer(_z.read(PFX + path + '.dat'), dtype='<i2')[:nsig * nsamp].reshape(-1, nsig).T
        x = (raw.astype(np.float64) - b[:, None]) / g[:, None]
        x[raw == -32768] = np.nan
        nanfrac = np.isnan(x).mean()
        y, m = standardize(x, fs, names)
        return i, y.astype(np.float16), m, nanfrac
    except Exception as e:
        print('ERR', path, e, flush=True)
        return i, np.zeros((12, 1000), np.float16), np.zeros(12, bool), 1.0


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f'{OUT}/PREP_DONE'):
        print('already done; delete PREP_DONE to rebuild'); return
    z = zipfile.ZipFile(ZIP)
    rl = pd.read_csv(z.open(PFX + 'record_list.csv'))
    mm = pd.read_csv(z.open(PFX + 'machine_measurements.csv'), low_memory=False)
    rl = rl.merge(mm, on=['subject_id', 'study_id'], how='left', suffixes=('', '_mm'))
    rl = rl.sort_values(['subject_id', 'ecg_time']).reset_index(drop=True)
    N = len(rl); print('records', N, flush=True)
    x = np.lib.format.open_memmap(f'{OUT}/x.npy', mode='w+', dtype=np.float16, shape=(N, 12, 1000))
    masks = np.zeros((N, 12), bool); nanf = np.zeros(N, np.float32)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as pool:
        for k, (i, y, m, nf) in enumerate(pool.imap_unordered(work, list(enumerate(rl.path)), chunksize=256)):
            x[i] = y; masks[i] = m; nanf[i] = nf
            if k % 20000 == 0: print(k, flush=True)
    x.flush()
    rl['nan_frac'] = nanf; rl['n_leads'] = masks.sum(1)
    np.save(f'{OUT}/lead_mask.npy', masks)
    for c in rl.columns:
        if rl[c].dtype == object: rl[c] = rl[c].astype(str)
    rl.to_parquet(f'{OUT}/meta.parquet')
    open(f'{OUT}/PREP_DONE', 'w').write('ok')
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
