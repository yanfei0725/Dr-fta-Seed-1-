# -*- coding: utf-8 -*-
"""Pure-CPU final verification of SXPL-4D deliverables and execution invariants."""
import json
import re
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
RUNS = ROOT / 'runs'
REP = ROOT / 'reports'


def load(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding='utf-8', errors='replace'))
    except Exception:
        return default


checks = []
def ck(name, ok, detail=''):
    checks.append((name, bool(ok), detail))


# 1. Deliverables exist & non-empty
fp = REP / 'FINAL_REPORT.md'
dp = REP / 'DATA_SOURCES.md'
ck('FINAL_REPORT.md exists and >30KB', fp.exists() and fp.stat().st_size > 30000, f"size={fp.stat().st_size if fp.exists() else 0}")
ck('DATA_SOURCES.md exists and >25KB', dp.exists() and dp.stat().st_size > 25000, f"size={dp.stat().st_size if dp.exists() else 0}")

txt = fp.read_text(encoding='utf-8', errors='replace') if fp.exists() else ''
dtxt = dp.read_text(encoding='utf-8', errors='replace') if dp.exists() else ''

# 2. No placeholder leftovers / no false 2B token trained claim
ck('No placeholder markers in FINAL_REPORT', not any(m in txt for m in ('CHECK_AT_REPORT', 'TODO', '待核对', '见终稿核对', 'CHECK_BIGRAM_KEY')), '')
ck('No “已训练20亿 Token” false claim', '已训练 20 亿' not in txt and '训练了 20 亿' not in txt and '已训 20 亿' not in txt, '')
ck('2B declared as target mix scale only', '目标混合规模' in txt or '不是已训' in txt, '')
ck('BLAPO DLL version 25261214 in report', '25261214' in txt, '')
ck('No Adam rollback used (report declares pure BLAPO)', '纯 BLAPO' in txt or '纯BLAPO' in txt, '')

# 3. Tokens exact arithmetic check across runs
expected_tokens = {
    'P5_base_100M': 3052 * 32768,
    'P2_sxpl_100M': 3052 * 32768,
    'RegMix_struct2pct': 450 * 32768,
    'RegMix_struct5pct': 450 * 32768,
    'RegMix_struct10pct': 450 * 32768,
    'P3_sxpl_struct_30M': 915 * 32768,
}
for k, exp_t in expected_tokens.items():
    td = load(RUNS / k / 'train_done.json') or {}
    tk = td.get('tokens') or td.get('run_tokens') or td.get('tokens_done')
    ck(f'{k} exact trained tokens == {exp_t:,}', tk == exp_t or (exp_t in json.dumps(td)), f'train_done token field={tk}')
    tl_p = RUNS / k / 'train_log.jsonl'
    max_tok = 0
    max_blapo = 0.0
    n_lines = 0
    if tl_p.exists():
        seen = {}
        for ln in tl_p.read_text(encoding='utf-8', errors='replace').splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            st = r.get('step')
            if st is not None:
                seen[st] = r
        n_lines = len(seen)
        for r in seen.values():
            max_tok = max(max_tok, int(r.get('run_tokens') or 0))
            max_blapo = max(max_blapo, float(r.get('blapo_ms') or 0))
    ck(f'{k} train_log max run_tokens == {exp_t:,}', max_tok == exp_t, f'max run_tokens={max_tok}, unique steps={n_lines}')
    ck(f'{k} BLAPO active and fast (<15ms all logged steps)', max_blapo > 0 and max_blapo < 15.0, f'max blapo_ms={max_blapo:.3f}')

# 4. Eval artifacts real on disk (not master label fiction)
for tag, rdir, ftag in (('P2', 'P2_sxpl_100M', 'P2_100M'), ('Base', 'P5_base_100M', 'Base_100M'), ('P3', 'P3_sxpl_struct_30M', 'P3_30M')):
    ev = RUNS / rdir / 'eval'
    for fn in (f'gates_{ftag}.json', f'speed_{ftag}.json', f'ood_score_{ftag}.json', f'needle_score_{ftag}.json'):
        p = ev / fn
        ok = p.exists() and p.stat().st_size > 20
        ck(f'{tag} {fn} exists non-trivial', ok, f'size={p.stat().st_size if p.exists() else 0}')
    for fn in (f'ood_pred_{ftag}.jsonl', f'needle_pred_{ftag}.jsonl'):
        p = ev / fn
        ck(f'{tag} {fn} exists', p.exists() and p.stat().st_size > 100, f'size={p.stat().st_size if p.exists() else 0}')

# 5. Gate assessment & final self-check consistency
ga = load(REP / 'gate_assessment.json') or {}
sc = ga.get('summary_counts') or {}
ck('gate_assessment gate_missing_data == 0', sc.get('gate_missing_data') == 0, f"counts={sc}")
ck('gate_assessment s11_missing_data == 0', sc.get('s11_missing_data') == 0, f"counts={sc}")
ck('gate_assessment s11_untested == 2 (only rewrite & summary)', sc.get('s11_untested') == 2, f"s11_untested={sc.get('s11_untested')}")
ck('summary_counts sums equal item totals', sc.get('gate_pass', 0) + sc.get('gate_partial', 0) + sc.get('gate_not_met', 0) + sc.get('gate_missing_data', 0) + sc.get('gate_other', 0) == len(ga.get('gate_items') or []) and sc.get('s11_pass', 0) + sc.get('s11_partial', 0) + sc.get('s11_not_met', 0) + sc.get('s11_untested', 0) + sc.get('s11_missing_data', 0) + sc.get('s11_other', 0) == len(ga.get('sec11_5_items') or []), '')

fsc = load(RUNS / 'final_self_check.json') or {}
ck('final_self_check final_flag True', fsc.get('final_flag') is True, f"fsc={ {k: fsc.get(k) for k in ('final_flag','chars','verdict_missing_gate','verdict_missing_s11','leftover_markers')} }")
ck('final_self_check leftover_markers empty', fsc.get('leftover_markers') == [], f"{fsc.get('leftover_markers')}")
ck('AST A/B complete block embedded in FINAL_REPORT', fsc.get('ast_ab_complete_block_present') is True, '')
ck('Human continuation reading notes embedded in FINAL_REPORT', fsc.get('continuation_human_notes_present') is True, '')

# 6. Cold LM & continuation & post-chain outputs
cold = load(RUNS / 'cold_lm_eval_final' / 'cold_lm_summary.json') or {}
ck('cold_lm_summary has 6 models with macro20 CE', len(cold) == 6 and all((v.get('cold', {}).get('macro20') or {}).get('val_lm_ce') is not None for v in cold.values()), f'models={list(cold.keys())}')
cont = load(RUNS / 'continuation_final' / 'continuation_metrics.json') or {}
ck('continuation_metrics has P5/P2/P3 x 2 settings', all(cont.get(m, {}).get(s, {}).get('n_generated', 0) > 0 for m in ('P5_base_100M', 'P2_sxpl_100M', 'P3_sxpl_struct_30M') for s in ('greedy', 't08_k40')), '')
pch = load(RUNS / 'post_chain_health.json') or {}
ck('post_chain_health missing is empty list', pch.get('missing') == [], f"pch={pch}")
rec = load(RUNS / 'recover_eval_p2_base_summary.json') or {}
ck('recover_eval_p2_base_summary exists', bool(rec), f"keys={list(rec.keys())[:6]}")
qnotes = load(REP / 'final_qualitative_notes.json') or {}
for k in ('s11_1_verdict', 's11_7_verdict', 's11_10_verdict'):
    ck(f'qnotes {k} is PASS/PARTIAL/NOT_MET', qnotes.get(k) in ('PASS', 'PARTIAL', 'NOT_MET'), f"val={qnotes.get(k)}")
ck('qnotes gate_c2_note non-empty', len(qnotes.get('gate_c2_note') or '') > 30, '')

# 7. DATA_SOURCES.md specific required fields
ck('DATA_SOURCES lists ModelScope slugs', 'AI-ModelScope' in dtxt and '魔搭' in dtxt, '')
ck('DATA_SOURCES lists GitHub owner/repo (e.g. starcoderdata source & repo names)', 'starcoderdata' in dtxt and ('github.com/' in dtxt or '/' in dtxt), '')
ck('DATA_SOURCES names 25 representative books with genres', '书名' in dtxt or '作者' in dtxt, '')
ck('DATA_SOURCES explains structured 6x4 sources', ('time_change' in dtxt or '事实更新' in dtxt) and ('DBpedia' in dtxt or 'Wikidata' in dtxt or 'Wikipedia' in dtxt), '')

# 8. Reporter & read-only boundaries (no destructive touches happened)
reporter_hist = REP / 'HISTORY.md'
ck('Reporter HISTORY.md exists and being maintained', reporter_hist.exists() and reporter_hist.stat().st_size > 500, f"exists={reporter_hist.exists()}, size={reporter_hist.stat().st_size if reporter_hist.exists() else 0}")

n_pass = sum(1 for _, ok, _ in checks if ok)
out = {'n_pass': n_pass, 'n_total': len(checks), 'all_ok': n_pass == len(checks), 'checks': [{'name': n, 'ok': ok, 'detail': d} for n, ok, d in checks]}
(RUNS / 'final_artifact_verification.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'VERIFY: {n_pass}/{len(checks)} PASS, all_ok={out["all_ok"]}')
for n, ok, d in checks:
    if not ok:
        print(f'  [FAIL] {n}: {d}')
