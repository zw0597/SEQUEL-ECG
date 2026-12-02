"""Figure 1: study design, SEQUEL encoder, pretraining objectives and evaluation (schematic, matplotlib).
Panel a uses real held-out MIMIC-IV-ECG recordings (patient 11628337, test split) and their machine statements."""
import os, json, textwrap, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

R = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); OUT = f'{R}/paper/figs'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'})
INK, GREY, LIGHT, RULE = '#1f2937', '#6b7280', '#e5e7eb', '#9ca3af'
ST, TR, TXT, MEAS = '#c2410c', '#5b21b6', '#0f766e', '#374151'          # state, trait, report, measurements
X = np.load(f'{R}/data/proc/mimic/x.npy', mmap_mode='r')
meta = pd.read_parquet(f'{R}/data/proc/mimic/meta.parquet')
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

W, H = 7.2, 5.75
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')


def label(x, y, s, t):
    ax.text(x, y, s, weight='bold', fontsize=8.5, va='top', ha='left', color='black')
    ax.text(x + 0.17, y - 0.005, t, weight='bold', fontsize=7.2, va='top', ha='left', color=INK)


def arrow(p, q, col=GREY, lw=0.7, style='-|>', ms=6, ls='-', **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, **kw))


def trace(i, lead, x0, y0, w, h, t0=0.0, dur=10.0, col=INK, lw=0.55, scale=None):
    s = np.asarray(X[i, lead, int(t0 * 100):int((t0 + dur) * 100)], float); s = s - np.median(s)
    k = scale or (h / 2) / (np.abs(s).max() + 1e-6)
    ax.plot(x0 + np.linspace(0, w, len(s)), y0 + s * k, color=col, lw=lw, solid_joinstyle='round')
    return k


# ---------------------------------------------------------------- a  serial ECGs of one patient
label(0.05, H - 0.05, 'a', 'Consecutive ECGs of one patient with their machine reports')
ids = [129450, 129451, 129452]
days = (pd.to_datetime(meta.loc[ids, 'ecg_time']) - pd.to_datetime(meta.loc[ids[0], 'ecg_time'])).dt.total_seconds().values / 86400
reps = [[meta.loc[i, f'report_{k}'] for k in range(18) if isinstance(meta.loc[i, f'report_{k}'], str) and meta.loc[i, f'report_{k}'].strip()] for i in ids]
xs = [0.10, 1.30, 2.50]; wtr = 0.95; ytr = H - 0.72
sc = None
for j, (i, x0) in enumerate(zip(ids, xs)):
    ax.text(x0, ytr + 0.30, f'ECG {j + 1}  ·  day {days[j]:.0f}', fontsize=6.5, color=INK, weight='bold')
    sc = trace(i, 6, x0, ytr, wtr, 0.42, t0=2.0, dur=3.0, scale=sc)
    ax.text(x0 + wtr, ytr + 0.17, 'V1', fontsize=5.5, color=GREY, ha='right')
    lines = [r.rstrip('.').replace('Probable LVH with secondary repol abnrm', 'Probable LVH with secondary repolarization abnormality') for r in reps[j]]
    ax.text(x0, ytr - 0.30, '\n'.join(textwrap.fill(l_, 27, subsequent_indent='  ') for l_ in lines), fontsize=5.5, color=TXT, style='italic', va='top', linespacing=1.2)
# time axis
yax = ytr - 1.02
ax.plot([0.10, 3.45], [yax, yax], color=INK, lw=0.6); arrow((3.40, yax), (3.50, yax), col=INK, lw=0.6)
for j, x0 in enumerate(xs):
    ax.plot([x0 + wtr / 2] * 2, [yax - 0.03, yax + 0.03], color=INK, lw=0.6)
ax.text(3.50, yax - 0.07, 'time', fontsize=5.8, color=GREY, ha='right', va='top')
chg = [('new: LVH', 'resolved: nonspecific ST–T, borderline'), ('new: LBBB, abnormal ECG', 'resolved: LVH')]
for j in range(2):
    xa, xb = xs[j] + wtr / 2, xs[j + 1] + wtr / 2
    yb = yax - 0.16
    ax.plot([xa, xa, xb, xb], [yb + 0.05, yb, yb, yb + 0.05], color=ST, lw=0.6)
    ax.text((xa + xb) / 2, yb - 0.04, f'Δt = {days[j + 1] - days[j]:.0f} d', ha='center', va='top', fontsize=6, color=ST, weight='bold')
    ax.text((xa + xb) / 2, yb - 0.19, chg[j][0] + '\n' + chg[j][1], ha='center', va='top', fontsize=5.4, color=INK, linespacing=1.25)
ax.text(0.10, yax - 0.62, 'Pretraining data (MIMIC-IV-ECG, open access): 640,757 ECGs, 129,081 patients, 510,197 consecutive\n'
        'same-patient pairs; reports mapped to 46 concepts; 11 interval and axis measurements; acquisition times.', fontsize=5.5, color=GREY, va='top', linespacing=1.3)

# ---------------------------------------------------------------- b  encoder
bx = 3.78
label(bx, H - 0.05, 'b', 'Lead-elastic encoder')
ex = 6  # example index ECG (same patient, LBBB) presented with a lead subset
present = [0, 1, 6]; rows = [0, 1, 6, 8, 10]          # I, II, V1 present; V3, V5 absent
y_top = H - 0.42; dy = 0.27
for r_, ld in enumerate(rows):
    y = y_top - r_ * dy
    ax.text(bx + 0.02, y, LEADS[ld], fontsize=5.8, color=GREY, va='center', ha='left')
    if ld in present:
        trace(ids[2], ld, bx + 0.25, y, 1.05, 0.20, t0=0.0, dur=10.0, lw=0.4)
        for p in range(21): ax.plot([bx + 0.25 + p * 1.05 / 20] * 2, [y - 0.10, y + 0.10], color=LIGHT, lw=0.35, zorder=0)
    else:
        ax.plot([bx + 0.25, bx + 1.30], [y, y], color=LIGHT, lw=0.8, ls=(0, (2, 2)))
        ax.text(bx + 0.78, y + 0.035, 'not recorded', fontsize=5, color=RULE, ha='center', va='bottom')
ax.text(bx + 0.02, y_top - 4.55 * dy, 'Input: any subset of the 12 leads (10 s, 100 Hz), 20 patches of 0.5 s per lead.\n6.8 million encoder parameters, shared by all lead configurations.', fontsize=5.5, color=GREY, va='top', linespacing=1.3)
# token grid
gx, gy, cs = bx + 1.55, y_top - 0.06, 0.085
rng = np.random.default_rng(3); masked = rng.random((3, 10)) < 0.3
for r_, ld in enumerate(present):
    ax.text(gx - 0.05, gy - r_ * (cs + 0.03) - cs / 2 + 0.06, LEADS[ld], fontsize=5.5, color=GREY, ha='right', va='center')
    for c_ in range(10):
        yy = gy - r_ * (cs + 0.03) - cs + 0.06
        ax.add_patch(Rectangle((gx + c_ * (cs + 0.02), yy), cs, cs, fc='white' if masked[r_, c_] else '#fde7d8', ec=ST if not masked[r_, c_] else RULE, lw=0.4,
                               hatch='////' if masked[r_, c_] else None))
gw = 10 * (cs + 0.02) - 0.02; gb = gy - 3 * (cs + 0.03) + 0.06
arrow((bx + 1.34, y_top - 0.5 * dy), (gx - 0.20, y_top - 0.5 * dy), col=GREY)
ax.text(gx + gw / 2, gy + 0.13, 'patch tokens  $\\mathbf{h}_{l,n}$  (Eq. 1)', fontsize=5.8, ha='center', color=INK)
arrow((gx, gb - 0.09), (gx + gw, gb - 0.09), col=INK, style='<|-|>', ms=4)
ax.text(gx + gw / 2, gb - 0.13, 'attention over time, within each lead', fontsize=5.4, ha='center', va='top', color=INK)
arrow((gx + gw + 0.08, gy + 0.06), (gx + gw + 0.08, gb), col=INK, style='<|-|>', ms=4)
ax.text(gx + gw + 0.13, (gy + gb) / 2 + 0.03, 'attention\nacross\npresent\nleads', fontsize=5.4, va='center', color=INK, linespacing=1.15)
ax.text(gx + gw / 2, gb - 0.30, '× 6 factorised blocks (Eq. 2);  hatched: masked tokens', fontsize=5.4, ha='center', va='top', color=GREY)
# pooling into trait and state
py = gb - 0.70
arrow((gx + gw / 2, gb - 0.42), (gx + gw / 2, py + 0.06), col=GREY)
ax.text(gx + gw / 2 + 0.05, gb - 0.50, 'attentive pooling (2 queries)', fontsize=5.4, color=GREY, va='center')
for k, (col, nm, desc) in enumerate([(TR, '$\\mathbf{z}^{\\mathrm{tr}}$', 'trait, patient-stable'), (ST, '$\\mathbf{z}^{\\mathrm{st}}$', 'state, current phenotype')]):
    x0 = gx - 0.20 + k * 0.92
    for c_ in range(8): ax.add_patch(Rectangle((x0 + c_ * 0.07, py - 0.07), 0.06, 0.07, fc=col, alpha=0.25 + 0.09 * ((c_ * 5 + k) % 8), ec='none'))
    ax.text(x0 + 0.60, py - 0.035, nm, fontsize=7, color=col, va='center')
    ax.text(x0, py - 0.12, desc, fontsize=5.4, color=col, va='top')

# ---------------------------------------------------------------- c  pretraining objectives
cy = yax - 0.98
label(0.05, cy, 'c', 'Pretraining objectives')
OBJ = [('Δt-conditioned change', '$h(\\mathbf{z}^{\\mathrm{st},c},\\mathbf{z}^{\\mathrm{st},p},\\psi(\\Delta t))$ → new, resolved concepts', '8–9', ST, True),
       ('Trait contrast', '$\\mathbf{z}^{\\mathrm{tr}}$ matched across ECGs of the same patient', '7', TR, True),
       ('Lead-subset distillation', 'reduced-lead $\\mathbf{z}$ → 12-lead $\\mathbf{z}$ of the same ECG', '10', INK, True),
       ('Concept-soft report alignment', '$\\mathbf{z}^{\\mathrm{st}}$ ↔ report; soft targets from concept overlap', '5', TXT, False),
       ('Measurement grounding', '$[\\mathbf{z}^{\\mathrm{tr}};\\mathbf{z}^{\\mathrm{st}}]$ → intervals and axes', '6', MEAS, False),
       ('Masked patch reconstruction', '30% of lead–time tokens → waveform patches', '4', GREY, False),
       ('Trait–state decorrelation', 'cross-correlation of $\\mathbf{z}^{\\mathrm{tr}}$ and $\\mathbf{z}^{\\mathrm{st}}$ → 0', '11', GREY, False)]
tx = [0.10, 1.40, 3.40]; ty = cy - 0.36; rh = 0.215
ax.plot([0.10, 3.55], [ty + 0.05, ty + 0.05], color=INK, lw=0.6)
for x0, hd in zip(tx, ['Objective', 'Signal', 'Eq.']): ax.text(x0, ty + 0.09, hd, fontsize=5.8, weight='bold', color=INK, va='bottom')
for k, (nm, sig, eq, col, serial) in enumerate(OBJ):
    y = ty - (k + 0.5) * rh
    ax.add_patch(Rectangle((tx[0], y - 0.035), 0.07, 0.07, fc=col, ec='none'))
    ax.text(tx[0] + 0.12, y, nm, fontsize=6, color=INK, va='center', weight='bold' if serial else 'normal')
    ax.text(tx[1], y, sig, fontsize=5.6, color=INK, va='center')
    ax.text(tx[2] + 0.06, y, eq, fontsize=5.8, color=INK, va='center', ha='center')
    if k == 2: ax.plot([0.10, 3.55], [y - rh / 2, y - rh / 2], color=LIGHT, lw=0.5)
ax.plot([0.10, 3.55], [ty - len(OBJ) * rh, ty - len(OBJ) * rh], color=INK, lw=0.6)
ax.text(0.10, ty - len(OBJ) * rh - 0.07, 'Bold, objectives that use the prior ECG or a reduced lead set. Pairs: prior 12-lead ECG ($p$) and\n'
        'current ECG ($c$) with all or a subset of leads, $\\Delta t$ days apart; encoder weights are shared.', fontsize=5.4, color=GREY, va='top', linespacing=1.3)

# ---------------------------------------------------------------- d  evaluation matrix
dx = 3.78
label(dx, cy, 'd', 'Evaluation against three foundation models')
COLS = [('MIMIC-IV held-out', 'US'), ('PTB-XL', 'DE'), ('CPSC2018', 'CN'), ('Chapman', 'CN'), ('Georgia', 'US'),
        ('CinC 2017 (AliveCor)', ''), ('CODE-15%', 'BR'), ('SaMi-Trop', 'BR')]
ROWS = [('Diagnosis (linear probe, zero-shot)', [1, 2, 3]), ('New vs pre-existing finding', [0, 1]), ('Reduced-lead current vs 12-lead prior', [0]),
        ('Single-lead wearable AF', [5]), ('One-year incident AF', [0]), ('All-cause mortality', [6, 7]), ('Chagas disease', [6, 7]),
        ('Interval estimation', [0]), ('Calibrated transfer, abstention', [0, 1, 2, 3, 4, 6])]
mx, my, cw, rh2 = dx + 1.80, cy - 0.98, 0.172, 0.168
for c_, (nm, sub) in enumerate(COLS):
    x = mx + c_ * cw
    ax.text(x, my + 0.10, nm, rotation=52, fontsize=5.5, color=INK, ha='left', va='bottom', rotation_mode='anchor')
    ax.text(x, my + 0.02, sub, fontsize=4.8, color=GREY, ha='center', va='bottom')
    if c_ == 0: ax.add_patch(Rectangle((x - cw / 2, my - len(ROWS) * rh2 - 0.02), cw, len(ROWS) * rh2 + 0.02, fc='#f3f4f6', ec='none', zorder=0))
for r_, (nm, cols) in enumerate(ROWS):
    y = my - (r_ + 0.5) * rh2
    ax.text(mx - cw / 2 - 0.06, y, nm, fontsize=5.6, color=INK, ha='right', va='center')
    ax.plot([mx - cw / 2, mx + (len(COLS) - 0.5) * cw], [y, y], color=LIGHT, lw=0.4, zorder=0)
    for c_ in cols: ax.add_patch(Circle((mx + c_ * cw, y), 0.042, fc=ST if c_ else INK, ec='none', zorder=3))
yl = my - len(ROWS) * rh2 - 0.14
for k, (col, t) in enumerate([(INK, 'internal held-out patients (24,203)'), (ST, 'external cohorts (7 datasets, 4 continents)')]):
    x0 = dx + 0.08 + k * 1.55; ax.add_patch(Circle((x0, yl), 0.035, fc=col, ec='none')); ax.text(x0 + 0.07, yl, t, fontsize=5.4, color=GREY, va='center')
ax.text(dx + 0.02, my - len(ROWS) * rh2 - 0.27, 'Comparators: ECGFounder (supervised, 10.7 M labelled ECGs), MERL (ECG–report contrastive,\nMIMIC-IV-ECG), HuBERT-ECG (self-supervised, 9.1 M ECGs). Paired patient-cluster bootstrap, Holm.',
        fontsize=5.4, color=GREY, va='top', linespacing=1.3)

for ext in ('pdf', 'png'): fig.savefig(f'{OUT}/fig1_overview.{ext}', dpi=300)
print('saved')
