"""Print a compact comparison of all available results (runs/results/*.json) across models."""
import os, json, glob, re, collections
R = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/runs/results')
tabs = collections.defaultdict(dict)
for f in sorted(glob.glob(f'{R}/*.json')):
    name = os.path.basename(f)[:-5]
    kind, model = name.split('_', 1)
    for k, v in json.load(open(f)).items():
        val = v.get('auc', v.get('cindex', v.get('mae')))
        ci = f" [{v['lo']:.3f}-{v['hi']:.3f}]" if 'lo' in v else (f" ±{v['sd']:.3f}" if v.get('sd') else '')
        tabs[(kind, k)][model.replace('_feat', '').replace('_state+trait', '')] = f'{val:.3f}{ci}' if isinstance(val, float) else str(val)
models = sorted({m for d in tabs.values() for m in d})
cur = None
for (kind, k), d in sorted(tabs.items()):
    if kind != cur: print(f'\n=== {kind} ===   ' + ' | '.join(models)); cur = kind
    print(f'{k:45s} ' + ' | '.join(d.get(m, '-').ljust(10) for m in models))
