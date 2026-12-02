"""Result figures 2-5 from runs/results/*.json.  usage: make_figs.py [TRACE_TAG]  (default trace_main)"""
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); RES = f'{R}/runs/results'; OUT = f'{R}/paper/figs'; os.makedirs(OUT, exist_ok=True)
TAG = sys.argv[1] if len(sys.argv) > 1 else 'trace_main'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False})
MODELS = [('trace', 'SEQUEL (ours)', '#c2410c'), ('ecgfounder12', 'ECGFounder', '#374151'), ('merl_res18', 'MERL', '#2563eb'),
          ('hubert_base', 'HuBERT-ECG', '#0f766e')]


def load(kind, m):
    name = {'bench': f'bench_{"trace_" + TAG + "_state+trait" if m == "trace" else m + "_feat"}',
            'internal': f'internal_{"trace_" + TAG if m == "trace" else m}', 'external': f'external_{"trace_" + TAG if m == "trace" else m}',
            'harmonized': f'harmonized_{"trace_" + TAG if m == "trace" else m}'}[kind]
    p = f'{RES}/{name}.json'
    return json.load(open(p)) if os.path.exists(p) else {}


def v(d, k, f='auc'):
    return d[k][f] if k in d and f in d[k] else np.nan


def fig2():
    tasks = [('ptbxl_super', 'PTB-XL super'), ('ptbxl_sub', 'PTB-XL sub'), ('ptbxl_form', 'PTB-XL form'), ('ptbxl_rhythm', 'PTB-XL rhythm'),
             ('cpsc2018', 'CPSC2018'), ('chapman', 'Chapman')]
    fig = plt.figure(figsize=(7.2, 3.8)); gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.15, 1.7], hspace=0.6, wspace=0.45)
    axs = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(6)]
    for ax, (t, name) in zip(axs, tasks):
        for m, lab, c in MODELS:
            d = load('bench', m); y = [v(d, f'{t}|12|lp{f}') for f in ('0.01', '0.1', '1.0')]
            e = [d.get(f'{t}|12|lp{f}', {}).get('sd', 0) or 0 for f in ('0.01', '0.1', '1.0')]
            ax.errorbar([0, 1, 2], y, yerr=e, fmt='-o', color=c, ms=2.5, lw=1.1, capsize=1.5, elinewidth=0.6, label=lab)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['1%', '10%', '100%'], fontsize=6); ax.set_title(name, fontsize=7)
    axs[0].set_ylabel('Macro AUROC'); axs[3].set_ylabel('Macro AUROC'); axs[4].set_xlabel('Training labels (linear probe, 12-lead)', fontsize=6)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=4, fontsize=6, bbox_to_anchor=(0.36, 1.0))
    fig.text(0.01, 0.97, 'a', weight='bold', fontsize=9); fig.text(0.68, 0.97, 'b', weight='bold', fontsize=9)
    ax = fig.add_subplot(gs[:, 4]); d = load('bench', 'trace')
    mz = json.load(open(f'{RES}/bench_merl_zeroshot.json')) if os.path.exists(f'{RES}/bench_merl_zeroshot.json') else {}
    yy = np.arange(len(tasks))
    for k, (src, lab, c, cfg) in enumerate([(d, 'SEQUEL, 12-lead', '#c2410c', '12'), (mz, 'MERL, 12-lead', '#2563eb', '12'),
                                            (d, 'SEQUEL, lead I', '#fdba74', 'I'), (mz, 'MERL, lead I', '#93c5fd', 'I')]):
        ax.plot([v(src, f'{t}|{cfg}|zs') for t, _ in tasks], yy + (k - 1.5) * 0.18, 'o' if cfg == '12' else 's', color=c, ms=4, mfc=c if cfg == '12' else 'white', label=lab)
    ax.set_yticks(yy); ax.set_yticklabels([n for _, n in tasks], fontsize=6.5); ax.invert_yaxis(); ax.set_xlim(0.5, 0.9); ax.grid(axis='y', color='#e5e7eb', lw=0.5)
    ax.set_title('Zero-shot diagnosis (no task labels)', fontsize=7); ax.set_xlabel('Macro AUROC'); ax.legend(fontsize=5.5, loc='upper center', bbox_to_anchor=(0.45, -0.1), ncol=2)
    fig.savefig(f'{OUT}/fig2_diagnosis.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig2_diagnosis.png', dpi=300, bbox_inches='tight')


def fig3():
    finds = ['atrial_fibrillation', 'lbbb', 'rbbb', 'first_degree_av_block', 'acute_mi_stemi', 'st_t_ischemia', 'prolonged_qt', 'lvh',
             'paced_rhythm', 'left_axis_deviation', 'inferior_infarct', 'anterior_infarct']
    nice = ['AF', 'LBBB', 'RBBB', '1° AV block', 'Acute MI/STEMI', 'ST–T ischaemia', 'Long QT', 'LVH', 'Paced', 'LAD', 'Inferior infarct', 'Anterior infarct']
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.6, 1, 1.05]))
    ax = axs[0]; y = np.arange(len(finds))
    for k, (m, lab, c) in enumerate(MODELS):
        d = load('internal', m)
        ax.scatter([v(d, f'novelty|12|{f}|pair') for f in finds], y + (k - 1.5) * 0.16, s=9, color=c, label=f'{lab} (pair)', zorder=3)
    d = load('internal', 'ecgfounder12')
    ax.scatter([v(d, f'novelty|12|{f}|single') for f in finds], y, s=12, marker='|', color='#9ca3af', label='ECGFounder (current ECG only)')
    dt = load('internal', 'trace')
    ax.set_yticks(y); ax.set_yticklabels(nice, fontsize=6); ax.invert_yaxis(); ax.axvline(0.5, color='#d1d5db', lw=0.6)
    ax.set_xlabel('AUROC: new vs pre-existing finding'); ax.set_title('a  Serial comparison (held-out MIMIC patients)', loc='left', fontsize=7)
    ax.legend(fontsize=5, loc='upper left', bbox_to_anchor=(0.0, -0.2), ncol=3)
    ax = axs[1]; cfgs = ['12', 'limb6', 'II', 'I']
    for m, lab, c in MODELS:
        d = load('internal', m); yy = [np.nanmean([v(d, f'novelty|{g}|{f}|pair') for f in finds]) for g in cfgs]
        ax.plot(range(4), yy, '-o', color=c, ms=3, lw=1.1, label=lab)
    ax.set_xticks(range(4)); ax.set_xticklabels(['12', 'limb-6', 'II', 'I'], fontsize=6.5); ax.set_xlabel('Leads in current ECG'); ax.set_ylabel('Mean AUROC (12 findings)')
    ax.set_title('b  Cross-device: reduced-lead current\nvs 12-lead prior ECG', loc='left', fontsize=7)
    ax = axs[2]
    for k, (m, lab, c) in enumerate(MODELS):
        d = load('external', m)
        for j, (key, mk) in enumerate([('ptbxl_serial|novelty|pair', 'o'), ('ptbxl_serial|anynew|pair', 's')]):
            e = d.get(key)
            if e: ax.errorbar(k + (j - 0.5) * 0.3, e['auc'], yerr=[[e['auc'] - e['lo']], [e['hi'] - e['auc']]], fmt=mk, color=c, mfc=c if j == 0 else 'white', ms=3, lw=0.8)
    e = load('external', 'trace').get('ptbxl_serial|anynew|zeroshot_head')
    if e: ax.errorbar(-0.45, e['auc'], yerr=[[e['auc'] - e['lo']], [e['hi'] - e['auc']]], fmt='*', color='#c2410c', ms=6, lw=0.8)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#374151', ms=3, label='new vs pre-existing (pair probe)'),
                       Line2D([], [], marker='s', ls='', color='#374151', mfc='white', ms=3, label='any new finding (pair probe)'),
                       Line2D([], [], marker='*', ls='', color='#c2410c', ms=6, label='SEQUEL change head, no labels')], fontsize=4.8, loc='lower left')
    ax.set_xticks(range(4)); ax.set_xticklabels([l.split(' ')[0] for _, l, _ in MODELS], fontsize=6, rotation=35, ha='right', rotation_mode='anchor'); ax.set_ylim(0.58, 0.76); ax.set_xlim(-0.7, 3.4)
    ax.set_ylabel('AUROC'); ax.set_title('c  External serial (PTB-XL)', loc='left', fontsize=7)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig3_serial.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig3_serial.png', dpi=300, bbox_inches='tight')


def fig4():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2))
    ax = axs[0]; cfgs = ['12', 'limb6', 'I+II', 'II', 'I']
    for m, lab, c in MODELS:
        d = load('bench', m); yy = [np.nanmean([v(d, f'{t}|{g}|lp1.0') for t in ('ptbxl_super', 'ptbxl_rhythm', 'cpsc2018', 'chapman')]) for g in cfgs]
        ax.plot(range(5), yy, '-o', color=c, ms=3, lw=1.1, label=lab)
    ax.set_xticks(range(5)); ax.set_xticklabels(['12', 'limb-6', 'I+II', 'II', 'I'], fontsize=6); ax.set_ylabel('Mean macro AUROC (4 tasks)')
    ax.set_title('a  Diagnosis vs lead configuration', loc='left', fontsize=7); ax.legend(fontsize=5)
    ax = axs[1]
    for m, lab, c in MODELS + [('ecgfounder1', 'ECGFounder 1-lead', '#9ca3af')]:
        d = load('external', m); yy = [v(d, f'cinc2017|AF|lp_npos{n}') for n in ('10', '25', '50', '100', 'None')]
        ee = [d.get(f'cinc2017|AF|lp_npos{n}', {}).get('sd', 0) or 0 for n in ('10', '25', '50', '100', 'None')]
        ax.errorbar(range(5), yy, yerr=ee, fmt='-o', color=c, ms=3, lw=1.1, capsize=1.5, elinewidth=0.6, label=lab)
    zs = v(load('external', 'trace'), 'cinc2017|AF|zeroshot'); ax.axhline(zs, color='#c2410c', ls='--', lw=0.8, label='SEQUEL zero-shot (no labels)')
    h, l = ax.get_legend_handles_labels(); keep = [i for i, x in enumerate(l) if x in ('ECGFounder 1-lead', 'SEQUEL zero-shot (no labels)')]
    ax.legend([h[i] for i in keep], [l[i] for i in keep], fontsize=5.5, loc='lower right')
    ax.set_xticks(range(5)); ax.set_xticklabels(['10', '25', '50', '100', 'all'], fontsize=6); ax.set_xlabel('AF training positives')
    ax.set_ylabel('AUROC'); ax.set_title('b  Real single-lead AliveCor (CinC 2017)', loc='left', fontsize=7)
    ax = axs[2]; names = ['pr', 'qrs', 'qtc']; cf = ['12', 'limb6', 'II', 'I']
    for k, (m, lab, c) in enumerate(MODELS[:2]):
        d = load('internal', m)
        for j, nm in enumerate(names):
            yy = [v(d, f'meas|{g}|{nm}', 'mae') for g in cf]
            ax.plot(np.arange(4) + j * 5, yy, '-o', color=c, ms=2.5, lw=1, label=lab if j == 0 else None)
    ax.set_xticks([1.5, 6.5, 11.5]); ax.set_xticklabels(['PR', 'QRS', 'QTc']); ax.set_ylabel('MAE (ms) — 12 / limb-6 / II / I')
    ax.set_title('c  Interval estimation', loc='left', fontsize=7); ax.legend(fontsize=5)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig4_leads.pdf'); fig.savefig(f'{OUT}/fig4_leads.png', dpi=300)


def fig5():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0)); axs = axs.ravel()
    ax = axs[0]
    for m, lab, c in MODELS:
        d = load('internal', m); yy = [v(d, f'incAF|12|npos{n}') for n in ('10', '25', '50', '100', '250', 'None')]
        ee = [d.get(f'incAF|12|npos{n}', {}).get('sd', 0) or 0 for n in ('10', '25', '50', '100', '250', 'None')]
        ax.errorbar(range(6), yy, yerr=ee, fmt='-o', color=c, ms=3, lw=1.1, capsize=1.5, elinewidth=0.6, label=lab)
    ax.set_xticks(range(6)); ax.set_xticklabels(['10', '25', '50', '100', '250', 'all'], fontsize=6); ax.set_xlabel('Training positives')
    ax.set_ylabel('AUROC'); ax.set_title('a  One-year incident AF: label efficiency', loc='left', fontsize=7); ax.legend(fontsize=6, loc='lower right')
    ax = axs[1]; vs = ['index', 'index+prior', 'index+prior+change']
    for k, (m, lab, c) in enumerate(MODELS):
        d = load('internal', m)
        for j, vn in enumerate(vs):
            val = v(d, f'incAF_ser|12|{vn}')
            e_ = d.get(f'incAF_ser|12|{vn}', {})
            if not np.isnan(val): ax.errorbar(k * 4 + j, val, yerr=[[val - e_.get('lo', val)], [e_.get('hi', val) - val]], fmt=['o', 's', 'D'][j], color=c, mfc=c if j != 1 else 'white', ms=3.5, lw=0.8, capsize=1.5)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#374151', ms=3.5, label='index ECG'), Line2D([], [], marker='s', ls='', color='#374151', mfc='white', ms=3.5, label='+ prior ECG'),
                       Line2D([], [], marker='D', ls='', color='#c2410c', ms=3.5, label='+ change representation (SEQUEL)')], fontsize=6, loc='upper right')
    ax.set_ylim(0.6, 0.82); ax.set_xticks([0.5, 4.5, 8.5, 12.5]); ax.set_xticklabels([l.split(' ')[0] for _, l, _ in MODELS], fontsize=6.5); ax.set_ylabel('AUROC')
    ax.set_title('b  One-year incident AF: adding the prior ECG', loc='left', fontsize=7)
    ax = axs[2]
    for k, (m, lab, c) in enumerate(MODELS):
        d = load('external', m)
        for j, nm in enumerate(['ecg', 'ecg+agesex']):
            e = d.get(f'code15|mortality|{nm}')
            if e: ax.errorbar(k + j * 0.3, e['cindex'], yerr=[[e['cindex'] - e['lo']], [e['hi'] - e['cindex']]], fmt='o', color=c, mfc=c if j else 'white', ms=3, lw=0.8)
    e = load('external', 'ecgfounder12').get('code15|mortality|agesex')
    if e: ax.axhline(e['cindex'], color='#9ca3af', ls=':', lw=0.8); ax.text(3.45, e['cindex'] + 0.002, 'age + sex only', fontsize=6, color='#6b7280', ha='right')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#374151', mfc='white', ms=3.5, label='ECG only'), Line2D([], [], marker='o', ls='', color='#374151', ms=3.5, label='ECG + age + sex')], fontsize=6, loc='lower center')
    ax.set_xticks(np.arange(4) + 0.15); ax.set_xticklabels([l.split(' ')[0] for _, l, _ in MODELS], fontsize=6.5); ax.set_ylabel("Harrell's C"); ax.set_xlim(-0.4, 3.6)
    ax.set_title('c  All-cause mortality (CODE-15%)', loc='left', fontsize=7)
    ax = axs[3]; sites = ['mimic_test', 'ptbxl', 'cpsc2018', 'ecgarr', 'georgia', 'code15']; labs = ['AF', '1dAVb', 'RBBB', 'LBBB', 'SB', 'ST']
    d = load('harmonized', 'trace')
    def cov(kind, agg): return [agg([d[f'{s}|12|{l}|{kind}']['coverage'] for l in labs if f'{s}|12|{l}|{kind}' in d] or [np.nan]) for s in sites]
    ax.plot(range(6), cov('trust', np.nanmean), 'o', color='#9ca3af', ms=3, label='mean, source-calibrated')
    ax.plot(range(6), cov('trust_local200', np.nanmean), 'o', color='#c2410c', ms=3, label='mean, +200 local ECGs')
    ax.plot(range(6), cov('trust', np.nanmin), 'v', color='#9ca3af', mfc='white', ms=3.5, label='worst label, source')
    ax.plot(range(6), cov('trust_local200', np.nanmin), 'v', color='#c2410c', mfc='white', ms=3.5, label='worst label, +200 local')
    ax.axhline(0.9, color='k', lw=0.5, ls='--'); ax.set_xticks(range(6)); ax.set_xticklabels(['MIMIC', 'PTB-XL', 'CPSC', 'Chapman', 'Georgia', 'CODE'], fontsize=6.5)
    ax.set_ylabel('Conformal coverage (target 0.90)'); ax.set_title('d  Coverage of calibrated abstention across sites', loc='left', fontsize=7); ax.legend(fontsize=6, loc='lower left', ncol=2)
    ax.set_ylim(0.45, 0.95)
    fig.tight_layout(h_pad=2.0, w_pad=2.5); fig.savefig(f'{OUT}/fig5_prognosis_trust.pdf'); fig.savefig(f'{OUT}/fig5_prognosis_trust.png', dpi=300)


if __name__ == '__main__':
    for f in (fig2, fig3, fig4, fig5):
        try: f(); print(f.__name__, 'ok')
        except Exception as e: print(f.__name__, 'ERR', repr(e))
