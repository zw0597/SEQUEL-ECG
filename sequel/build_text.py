"""Report statements -> normalised statements, clinical concepts (regex ontology), frozen text embeddings.
Outputs data/proc/text/{stmts.json, stmt_emb.npy, concepts.json} and per-ECG arrays aligned with mimic meta order."""
import os, re, json, sys, numpy as np, pandas as pd

ROOT = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data/proc')
OUT = f'{ROOT}/text'
TEXT_MODEL = 'FremyCompany/BioLORD-2023'

META = re.compile(r"report made without|age not entered|lead\(s\) unsuitable|^warning|unsuitable for analysis|analysis error|"
                  r"pacer detection suspended|^summary: |minor changes are of equivocal|^\*+|interpretation may be|"
                  r"review advised|technically|^$")

# (concept, regex that must match, regex that must NOT match)
CONCEPTS = [
    ('sinus_rhythm', r'sinus rhythm', None),
    ('sinus_bradycardia', r'sinus bradycardia', None),
    ('sinus_tachycardia', r'sinus tachycardia', None),
    ('sinus_arrhythmia', r'sinus arrhythmia', None),
    ('atrial_fibrillation', r'atrial fibrillation', None),
    ('atrial_flutter', r'atrial flutter', None),
    ('paced_rhythm', r'pacing|pacemaker|paced', None),
    ('junctional_rhythm', r'junctional (rhythm|bradycardia|tachycardia)', None),
    ('svt', r'supraventricular tachycardia', None),
    ('ectopic_atrial_rhythm', r'ectopic atrial', None),
    ('pac', r'\bpacs?\b|pac\(s\)|atrial premature|supraventricular extrasystole|premature atrial', None),
    ('pvc', r'\bpvcs?\b|pvc\(s\)|ventricular premature|premature ventricular|ventricular extrasystole', None),
    ('first_degree_av_block', r'1st degree a-?v block|first degree a-?v block|prolonged pr', r'borderline'),
    ('higher_degree_av_block', r'2nd degree|second degree|mobitz|wenckebach|3rd degree|third degree|complete (heart|a-?v) block', None),
    ('rbbb', r'\brbbb\b|right bundle branch block', r'incomplete'),
    ('incomplete_rbbb', r'incomplete (rbbb|right bundle)', None),
    ('lbbb', r'\blbbb\b|left bundle branch block', r'incomplete'),
    ('incomplete_lbbb', r'incomplete (lbbb|left bundle)', None),
    ('lafb', r'left anterior fascicular block|\blafb\b|left anterior hemiblock', None),
    ('lpfb', r'left posterior fascicular block|\blpfb\b', None),
    ('ivcd', r'iv conduction defect|intraventricular conduction|\bivcd\b', None),
    ('wpw', r'\bwpw\b|pre-?excitation|wolff', None),
    ('short_pr', r'short pr', None),
    ('left_axis_deviation', r'left axis deviation|leftward axis', None),
    ('right_axis_deviation', r'right axis deviation|rightward axis', None),
    ('lvh', r'\blvh\b|left ventricular hypertrophy|due to ventricular hypertrophy', None),
    ('rvh', r'\brvh\b|right ventricular hypertrophy', None),
    ('left_atrial_abnormality', r'left atrial (abnormality|enlargement)|\blae\b|biatrial', None),
    ('right_atrial_abnormality', r'right atrial (abnormality|enlargement)|biatrial', None),
    ('inferior_infarct', r'inferior.*infarct|infarct.*inferior', r'acute'),
    ('anterior_infarct', r'(anterior|anteroseptal|septal|ant/septal|extensive).*infarct', r'acute'),
    ('lateral_infarct', r'(lateral|extensive).*infarct', r'acute'),
    ('pericarditis', r'pericarditis', None),
    ('idioventricular_rhythm', r'idioventricular', None),
    ('acute_mi_stemi', r'acute (st elevation )?mi|consider acute infarct|acute infarct|myocardial injury|infarct, acute|\bstemi\b|st elevation, consider', None),
    ('st_t_ischemia', r'ischemia', None),
    ('nonspecific_st_t', r'nonspecific.*(st|t wave|t abn|t change)|(st|t wave|t).*nonspecific', None),
    ('prolonged_qt', r'prolonged qt|long qt', None),
    ('low_qrs_voltage', r'low (qrs )?voltage', None),
    ('early_repolarization', r'early repol', None),
    ('poor_r_progression', r'poor r wave progression|abnormal r-?wave progression', None),
    ('lead_reversal', r'lead reversal|arm lead', None),
    ('tall_t_hyperkalemia', r'tall t wave|hyperkalemia', None),
    ('normal_ecg', r'(?<!ab)normal ecg|within normal limits', None),
    ('abnormal_ecg', r'abnormal ecg', None),
    ('borderline_ecg', r'borderline ecg', None),
]


def norm(s):
    s = str(s).lower().strip()
    s = re.sub(r'^[-\s.*]+|[-\s.*]+$', '', s)
    return re.sub(r'\s+', ' ', s)


def concepts_of(stmt):
    out = []
    for i, (n, pos, neg) in enumerate(CONCEPTS):
        if re.search(pos, stmt) and not (neg and re.search(neg, stmt)):
            out.append(i)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_parquet(f'{ROOT}/mimic/meta.parquet', columns=['study_id'] + [f'report_{i}' for i in range(18)])
    rc = [f'report_{i}' for i in range(18)]
    stmts, sid = [], {}
    N = len(meta); S = np.full((N, 18), -1, np.int32); C = np.zeros((N, len(CONCEPTS)), bool)
    vals = meta[rc].values
    for r in range(N):
        k = 0
        for v in vals[r]:
            if v is None or v == 'nan' or (isinstance(v, float) and np.isnan(v)): continue
            s = norm(v)
            if not s or META.search(s): continue
            if s not in sid: sid[s] = len(stmts); stmts.append(s)
            S[r, k] = sid[s]; k += 1
    cmap = [concepts_of(s) for s in stmts]
    for r in range(N):
        for j in S[r][S[r] >= 0]:
            C[r, cmap[j]] = True
    np.save(f'{OUT}/ecg_stmt_ids.npy', S); np.save(f'{OUT}/ecg_concepts.npy', C)
    json.dump(dict(stmts=stmts, stmt_concepts=cmap, concepts=[c[0] for c in CONCEPTS]), open(f'{OUT}/vocab.json', 'w'))
    print('statements', len(stmts), 'ECGs with text', (S[:, 0] >= 0).mean())
    print(pd.Series(C.sum(0), index=[c[0] for c in CONCEPTS]).sort_values(ascending=False).to_string())
    unc = [s for s, c in zip(stmts, cmap) if not c]
    cnt = pd.Series(S[S >= 0]).value_counts()
    print('unmapped statements (top by count):')
    for s in sorted(unc, key=lambda s: -cnt.get(sid[s], 0))[:40]: print(cnt.get(sid[s], 0), s)
    if os.environ.get("SKIP_EMB"): return
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(TEXT_MODEL, device='cpu')
    E = m.encode(stmts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    np.save(f'{OUT}/stmt_emb.npy', E.astype(np.float32)); print('emb', E.shape)


if __name__ == '__main__':
    main()
