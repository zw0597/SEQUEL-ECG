"""Internal downstream cohorts on held-out MIMIC-IV-ECG patients (split=='test' or 'val'; never in pretraining).
A) incident AF/flutter: index = first sinus-rhythm ECG with no prior AF/AFL; positive if AF/AFL on any ECG in (1 d, 365 d];
   negative if no AF/AFL in (1 d, 365 d] AND a later ECG exists beyond 365 d (verified follow-up). One index per patient.
B) serial change: consecutive good-quality pairs (Δt <= 365 d); labels new_X / resolved_X from report concepts.
Saves data/proc/tasks/mimic_{incAF,serial}.parquet"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from mimic_data import load_mimic

ROOT = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data/proc')
CHANGE_TARGETS = ['atrial_fibrillation', 'atrial_flutter', 'lbbb', 'rbbb', 'first_degree_av_block', 'acute_mi_stemi',
                  'st_t_ischemia', 'prolonged_qt', 'lvh', 'paced_rhythm', 'left_axis_deviation', 'low_qrs_voltage',
                  'inferior_infarct', 'anterior_infarct', 'sinus_tachycardia', 'sinus_bradycardia']


def main():
    os.makedirs(f'{ROOT}/tasks', exist_ok=True)
    D = load_mimic(); meta = D['meta']; C = D['concepts']
    names = json.load(open(f'{ROOT}/text/vocab.json'))['concepts']; ci = {n: i for i, n in enumerate(names)}
    af = C[:, ci['atrial_fibrillation']] | C[:, ci['atrial_flutter']]
    sr = C[:, ci['sinus_rhythm']] | C[:, ci['sinus_bradycardia']] | C[:, ci['sinus_tachycardia']] | C[:, ci['sinus_arrhythmia']]
    good, t, subj, split = D['good'], D['tdays'], D['subj'], meta.split.values
    rows = []
    ev = np.where(np.isin(split, ['test', 'val']))[0]
    starts = ev[np.r_[True, subj[ev][1:] != subj[ev][:-1]]]
    for s in starts:
        e = s
        while e + 1 < len(subj) and subj[e + 1] == subj[s]: e += 1
        idx = np.arange(s, e + 1)
        prior_af = np.cumsum(af[idx]) - af[idx] > 0
        cand = [i for k, i in enumerate(idx) if sr[i] and not af[i] and not prior_af[k] and good[i]]
        if not cand: continue
        i = cand[0]; later = idx[idx > i]; dt = t[later] - t[i]
        win = later[(dt > 1) & (dt <= 365)]
        if af[win].any(): y = 1
        elif (dt > 365).any(): y = 0
        else: continue
        prev_sr = [j for j in idx[idx < i] if good[j] and not af[j]]
        rows.append(dict(idx=i, subject_id=subj[i], split=split[i], y=y, prior_idx=prev_sr[-1] if prev_sr else -1,
                         prior_dt=t[i] - t[prev_sr[-1]] if prev_sr else np.nan))
    inc = pd.DataFrame(rows); inc.to_parquet(f'{ROOT}/tasks/mimic_incAF.parquet')
    # serial cohort: index = 2nd eligible sinus ECG (prior = 1st eligible sinus ECG, Δt >= 1 d)
    rows2 = []
    for s in starts:
        e = s
        while e + 1 < len(subj) and subj[e + 1] == subj[s]: e += 1
        idx = np.arange(s, e + 1); prior_af = np.cumsum(af[idx]) - af[idx] > 0
        cand = [i for k, i in enumerate(idx) if sr[i] and not af[i] and not prior_af[k] and good[i]]
        if len(cand) < 2: continue
        j = cand[0]; nxt = [c for c in cand[1:] if t[c] - t[j] >= 1]
        if not nxt: continue
        i = nxt[0]; later = idx[idx > i]; dt = t[later] - t[i]
        win = later[(dt > 1) & (dt <= 365)]
        if af[win].any(): y = 1
        elif (dt > 365).any(): y = 0
        else: continue
        rows2.append(dict(idx=i, subject_id=subj[i], split=split[i], y=y, prior_idx=j, prior_dt=t[i] - t[j]))
    inc2 = pd.DataFrame(rows2); inc2.to_parquet(f'{ROOT}/tasks/mimic_incAF_serial.parquet')
    print('serial incident AF cohort', len(inc2), 'pos', inc2.y.sum(), 'median prior dt', inc2.prior_dt.median(), flush=True)
    print('incident AF cohort', len(inc), 'pos', inc.y.sum(), 'with prior', (inc.prior_idx >= 0).sum(), flush=True)
    # serial pairs
    rows = []
    for a in ev[1:]:
        b = a - 1
        if subj[a] != subj[b] or not (good[a] and good[b]): continue
        dt = t[a] - t[b]
        if dt < 0 or dt > 365: continue
        r = dict(idx=a, prev=b, subject_id=subj[a], split=split[a], dt=dt)
        for n in CHANGE_TARGETS:
            j = ci[n]; r['new_' + n] = bool(C[a, j] and not C[b, j]); r['res_' + n] = bool(C[b, j] and not C[a, j])
            r['cur_' + n] = bool(C[a, j]); r['prev_' + n] = bool(C[b, j])
        rows.append(r)
    ser = pd.DataFrame(rows); ser.to_parquet(f'{ROOT}/tasks/mimic_serial.parquet')
    print('serial pairs', len(ser), {n: int(ser['new_' + n].sum()) for n in CHANGE_TARGETS}, flush=True)


if __name__ == '__main__':
    main()
