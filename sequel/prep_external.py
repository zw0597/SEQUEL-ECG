"""Standardise external datasets -> data/proc/<name>/{x.npy, mask.npy, meta.parquet}
usage: prep_external.py ptbxl|cinc2017|ecgarr|code15 [workers]"""
import os, sys, glob, ast, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from ecgprep import standardize

ROOT = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data')
W = int(sys.argv[2]) if len(sys.argv) > 2 else 12


def save(name, xs, ms, meta):
    out = f'{ROOT}/proc/{name}'; os.makedirs(out, exist_ok=True)
    np.save(f'{out}/x.npy', np.stack(xs).astype(np.float16))
    np.save(f'{out}/mask.npy', np.stack(ms))
    for c in meta.columns:
        if meta[c].dtype == object: meta[c] = meta[c].astype(str)
    meta.to_parquet(f'{out}/meta.parquet'); print(name, len(meta), 'saved', flush=True)


def _wfdb(path):
    import wfdb
    r = wfdb.rdrecord(path)
    return standardize(r.p_signal.T, r.fs, r.sig_name)


def ptbxl():
    D = f'{ROOT}/raw/ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
    m = pd.read_csv(f'{D}/ptbxl_database.csv')
    with Pool(W) as p:
        res = p.map(_wfdb, [f'{D}/{f}' for f in m.filename_hr], chunksize=64)
    save('ptbxl', [r[0] for r in res], [r[1] for r in res], m)


def _cinc(path):
    import scipy.io as sio
    x = sio.loadmat(path)['val'].astype(np.float64) / 1000.0  # AliveCor, gain 1000/mV, 300 Hz, lead I-like
    y, m = standardize(x, 300, ['I'], center=True)
    return y, m, x.shape[1] / 300.0


def cinc2017():
    D = f'{ROOT}/raw/cinc2017'
    ref = pd.read_csv(f'{D}/REFERENCE-v3.csv', header=None, names=['record', 'label'])
    with Pool(W) as p:
        res = p.map(_cinc, [f'{D}/training2017/{r}.mat' for r in ref.record], chunksize=64)
    ref['dur_s'] = [r[2] for r in res]
    save('cinc2017', [r[0] for r in res], [r[1] for r in res], ref)


def _arr(path):
    import wfdb
    try:
        r = wfdb.rdrecord(path)
        y, m = standardize(r.p_signal.T, r.fs, r.sig_name)
        dx = [c.split(':', 1)[1].strip() for c in r.comments if c.startswith('Dx')]
        age = [c.split(':', 1)[1].strip() for c in r.comments if c.startswith('Age')]
        sex = [c.split(':', 1)[1].strip() for c in r.comments if c.startswith('Sex')]
        return y, m, os.path.basename(path), dx[0] if dx else '', age[0] if age else '', sex[0] if sex else ''
    except Exception as e:
        print('ERR', path, e, flush=True)
        return None


def ecgarr():
    D = f'{ROOT}/raw/ecgarr/WFDBRecords'
    recs = sorted(p[:-4] for p in glob.glob(f'{D}/*/*/*.hea'))
    with Pool(W) as p:
        res = [r for r in p.map(_arr, recs, chunksize=64) if r is not None]
    meta = pd.DataFrame([r[2:] for r in res], columns=['record', 'dx', 'age', 'sex'])
    save('ecgarr', [r[0] for r in res], [r[1] for r in res], meta)


def _c21(path):
    import scipy.io as sio
    try:
        h = open(path + '.hea').read().splitlines()
        fs = float(h[0].split()[2]); names = [l.split()[-1] for l in h[1:13]]
        gains = [float(l.split()[2].split('/')[0].split('(')[0]) for l in h[1:13]]
        x = sio.loadmat(path + '.mat')['val'].astype(np.float64) / np.array(gains)[:, None]
        y, m = standardize(x, fs, names)
        g = lambda k: ([l.split(':', 1)[1].strip() for l in h if l.lstrip('#').strip().startswith(k + ':')] or [''])[0]
        return y, m, os.path.basename(path), g('Dx'), g('Age'), g('Sex'), x.shape[1] / fs
    except Exception as e:
        print('ERR', path, e, flush=True); return None


def cinc21():
    for ds in ['cpsc_2018', 'georgia']:
        recs = sorted(p[:-4] for p in glob.glob(f'{ROOT}/raw/cinc2021/{ds}/*/*.hea'))
        with Pool(W) as p:
            res = [r for r in p.map(_c21, recs, chunksize=32) if r is not None]
        meta = pd.DataFrame([r[2:] for r in res], columns=['record', 'dx', 'age', 'sex', 'dur_s'])
        save('cpsc2018' if ds == 'cpsc_2018' else 'georgia', [r[0] for r in res], [r[1] for r in res], meta)


def code15():
    import pyarrow.parquet as pq
    D = f'{ROOT}/raw/code15'
    xs, ms, metas = [], [], []
    for f in sorted(glob.glob(f'{D}/train-*.parquet')):
        t = pq.ParquetFile(f)
        for b in t.iter_batches(batch_size=2000):
            df = b.to_pandas()
            for s, a, e in zip(df.signal, df.active_start, df.active_end):
                x = np.stack(s).astype(np.float64) if not isinstance(s, np.ndarray) or s.dtype == object else s
                x = x.reshape(12, -1)
                if a >= 0: x = x[:, a:e + 1]
                y, m = standardize(x, 400, None)  # CODE lead order = standard 12-lead order, units mV
                xs.append(y.astype(np.float16)); ms.append(m)
            metas.append(df.drop(columns=['signal']))
        print(f, len(xs), flush=True)
    save('code15', xs, ms, pd.concat(metas, ignore_index=True))


def samitrop():
    import h5py, zipfile
    D = f'{ROOT}/raw/samitrop'
    if not os.path.exists(f'{D}/exams.hdf5'):
        zipfile.ZipFile(f'{D}/exams.zip').extractall(D)
    h5 = [f for f in glob.glob(f'{D}/**/*.hdf5', recursive=True)][0]
    f = h5py.File(h5, 'r'); T = f['tracings']; ids = f['exam_id'][:] if 'exam_id' in f else None
    xs, ms = [], []
    for i in range(T.shape[0]):
        x = np.asarray(T[i], dtype=np.float64).T          # (12, 4096) at 400 Hz, zero-padded
        nz = np.where(np.abs(x).sum(0) > 0)[0]
        if len(nz): x = x[:, nz[0]:nz[-1] + 1]
        y, m = standardize(x, 400, None); xs.append(y.astype(np.float16)); ms.append(m)
    meta = pd.read_csv(f'{D}/exams.csv')
    if ids is not None:
        meta = meta.set_index('exam_id').loc[[int(v) for v in ids[:len(xs)]]].reset_index()
    save('samitrop', xs, ms, meta)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
