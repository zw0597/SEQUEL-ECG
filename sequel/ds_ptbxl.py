"""PTB-XL benchmark label sets (Strodthoff et al. 2021 protocol): folds 1-8 train, 9 val, 10 test."""
import ast, numpy as np, pandas as pd, os
D = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data/raw/ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3')


def labels(task):
    meta = pd.read_parquet(((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data/proc/ptbxl/meta.parquet'))
    st = pd.read_csv(f'{D}/scp_statements.csv', index_col=0)
    codes = meta.scp_codes.apply(ast.literal_eval)
    if task == 'all': cls = st.index.tolist(); f = lambda c: set(c)
    elif task == 'diagnostic': cls = st[st.diagnostic == 1].index.tolist(); f = lambda c: set(k for k in c if k in cls)
    elif task == 'subdiagnostic':
        m = st[st.diagnostic == 1].diagnostic_subclass; cls = sorted(m.dropna().unique()); f = lambda c: set(m[k] for k in c if k in m.index)
    elif task == 'superdiagnostic':
        m = st[st.diagnostic == 1].diagnostic_class; cls = sorted(m.dropna().unique()); f = lambda c: set(m[k] for k in c if k in m.index)
    elif task == 'form': cls = st[st.form == 1].index.tolist(); f = lambda c: set(k for k in c if k in cls)
    elif task == 'rhythm': cls = st[st.rhythm == 1].index.tolist(); f = lambda c: set(k for k in c if k in cls)
    sets = codes.apply(f)
    Y = np.array([[c in s for c in cls] for s in sets], bool)
    keep = Y[:, :].sum(0) > 0; Y, cls = Y[:, keep], [c for c, k in zip(cls, keep) if k]
    has = Y.sum(1) > 0   # benchmark keeps records with >=1 label in the task
    fold = meta.strat_fold.values
    return Y, cls, has, fold, meta
