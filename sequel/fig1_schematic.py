"""Figure 1: study design and SEQUEL architecture (schematic, matplotlib)."""
import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/paper/figs'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8})
C = dict(ink='#1f2937', mute='#6b7280', blue='#2563eb', teal='#0f766e', orange='#c2410c', purple='#7c3aed', grey='#e5e7eb', bg='#f8fafc')
X = np.load(((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data/proc/ptbxl/x.npy'), mmap_mode='r')


def box(ax, x, y, w, h, title, body='', col=C['blue'], fc='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.015', fc=fc, ec=col, lw=1.1))
    ax.text(x + 0.012, y + h - 0.022, title, color=col, weight='bold', va='top', fontsize=8)
    if body: ax.text(x + 0.012, y + h - 0.055, body, color=C['ink'], va='top', fontsize=6.6, linespacing=1.35)


def arrow(ax, p, q, col=C['mute']):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, color=col, lw=1.0))


def ecg(ax, x, y, w, h, rec, leads, col):
    t = np.linspace(0, w, 400)
    for k, l in enumerate(leads):
        s = X[rec, l, 300:700].astype(float); s = s / (np.abs(s).max() + 1e-6) * h / (2.4 * len(leads))
        ax.plot(x + t, y + h - (k + 0.5) * h / len(leads) + s, color=col, lw=0.6)


fig = plt.figure(figsize=(7.2, 3.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0.2, 1); ax.axis('off')
ax.text(0.01, 0.985, 'a  Open pretraining data', weight='bold', va='top', fontsize=8.5)
box(ax, 0.01, 0.60, 0.30, 0.36, '', col=C['grey'], fc=C['bg'])
ax.text(0.025, 0.925, 'Prior ECG (t)', color=C['mute'], fontsize=7); ecg(ax, 0.025, 0.80, 0.13, 0.11, 10, [0, 1, 6], C['ink'])
ax.text(0.165, 0.925, 'Current ECG (t + Δt)', color=C['mute'], fontsize=7); ecg(ax, 0.165, 0.80, 0.13, 0.11, 25, [0, 1, 6], C['ink'])
ax.text(0.025, 0.785, '"Sinus rhythm.\n Normal ECG."', va='top', fontsize=6.4, style='italic', color=C['teal'])
ax.text(0.165, 0.785, '"Atrial fibrillation.\n Left bundle branch block."', fontsize=6.4, style='italic', color=C['teal'], va='top')
ax.text(0.025, 0.715, 'MIMIC-IV-ECG: 640,757 ECGs, ~129,000 patients\nMeasurements: RR, PR, QRS, QT/QTc, axes\nAcquisition time → Δt between recordings\nReport → 46 clinical concepts (rule-based ontology)',
        fontsize=6.4, color=C['ink'], va='top', linespacing=1.4)

ax.text(0.34, 0.985, 'b  SEQUEL encoder (any lead subset)', weight='bold', va='top', fontsize=8.5)
box(ax, 0.34, 0.60, 0.30, 0.36, '', col=C['grey'], fc=C['bg'])
for k, (lab, yy) in enumerate([('I', 0.89), ('II', 0.85), ('V1', 0.81), ('…', 0.77)]):
    ax.text(0.35, yy + 0.01, lab, fontsize=6.5, color=C['mute'], va='center')
    for j in range(8):
        ax.add_patch(plt.Rectangle((0.37 + j * 0.016, yy - 0.002), 0.013, 0.024, fc=C['blue'] if lab != '…' else C['grey'], alpha=0.25 + 0.08 * j % 0.6, ec='none'))
ax.text(0.35, 0.748, '0.5-s patch tokens\n+ lead/time emb.', ha='left', va='top', fontsize=6.3, color=C['ink'])
box(ax, 0.51, 0.76, 0.12, 0.17, 'Factorised\nattention ×6', '', col=C['blue'])
ax.text(0.518, 0.82, '• time within lead\n• across present\n  leads (masked)', fontsize=6.0, va='top')
arrow(ax, (0.50, 0.83), (0.51, 0.83))
box(ax, 0.36, 0.615, 0.12, 0.085, 'Trait  z_trait', 'patient-stable', col=C['purple'])
box(ax, 0.50, 0.615, 0.13, 0.085, 'State  z_state', 'current phenotype', col=C['orange'])
arrow(ax, (0.53, 0.76), (0.44, 0.70)); arrow(ax, (0.59, 0.76), (0.59, 0.70))

ax.text(0.67, 0.985, 'c  Pretraining objectives', weight='bold', va='top', fontsize=8.5)
objs = [('Masked patch reconstruction', C['mute']), ('Concept-soft report contrast (state)', C['teal']),
        ('Measurement grounding (trait ‖ state)', C['ink']), ('Trait contrast: same patient across time', C['purple']),
        ('Δt-conditioned report-change head:\n new / resolved findings (prior → current)', C['orange']),
        ('Lead-subset self-distillation to 12-lead\n (prior 12-lead vs current reduced-lead)', C['blue']), ('Trait–state decorrelation', C['purple'])]
yy = 0.945
for t, c in objs:
    ax.add_patch(plt.Circle((0.68, yy - 0.012), 0.005, color=c)); ax.text(0.692, yy, t, fontsize=6.6, va='top', color=C['ink'])
    yy -= 0.048 if '\n' not in t else 0.068

ax.text(0.01, 0.555, 'd  Evaluation (frozen encoder; held-out patients and seven external datasets, four continents)', weight='bold', va='top', fontsize=8.5)
evals = [('Diagnosis', 'PTB-XL (DE), CPSC2018 &\nChapman (CN), Georgia (US)\nzero-shot · linear probe ·\n1/10/100% labels', C['teal']),
         ('Serial comparison', 'New vs pre-existing finding\n(MIMIC held-out; PTB-XL\nexternal), Δt-aware', C['orange']),
         ('Cross-device', 'Current lead I / II / limb-6\nvs prior 12-lead;\nreal AliveCor (CinC 2017)', C['blue']),
         ('Prediction & prognosis', '1-year incident AF (± prior);\nChagas, mortality: CODE-15%,\nSaMi-Trop (BR)', C['purple']),
         ('Measurement & trust', 'PR/QRS/QTc from any lead\nset; calibration, subgroups', C['ink'])]
for k, (t, b, c) in enumerate(evals):
    box(ax, 0.01 + k * 0.198, 0.33, 0.185, 0.19, t, b, col=c)
ax.text(0.01, 0.29, 'Comparators: ECGFounder (10.7 M ECGs, supervised; 12- and 1-lead), MERL (ECG–report contrastive, MIMIC-IV-ECG), HuBERT-ECG (9.1 M ECGs, self-supervised);\n'
        'ablations of each SEQUEL objective. Statistics: patient-level CV, patient-cluster bootstrap 95% CIs.', fontsize=6.6, va='top', color=C['ink'])
fig.savefig(f'{OUT}/fig1_overview.pdf'); fig.savefig(f'{OUT}/fig1_overview.png', dpi=300)
print('saved')
