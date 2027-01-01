import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
OOD_META = ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.meta.jsonl'
NEEDLE_META = ROOT / 'data' / 'structured_gen' / 'needle_2k_prompts.meta.jsonl'

SIX_AB = ['time_change', 'compose_multi', 'conflict_detect', 'long_range_ref', 'merge_facts', 'uncertain_missing']


def strip_tags_c(s: str) -> str:
    # Exact replica of model_eval.cpp strip_tags
    a = s.find('<ans>')
    if a != -1:
        s = s[a + 5:]
    e = s.find('<end>')
    if e != -1:
        s = s[:e]
    while s and s[0] in ' \n\r':
        s = s[1:]
    while s and s[-1] in ' \n\r':
        s = s[:-1]
    return s


def norm_text_c(s: str) -> str:
    # Exact replica of model_eval.cpp norm_text (byte-wise for >=0x80 == char-wise for non-ASCII)
    out = []
    for ch in s:
        if ch in ' \n\r\t':
            continue
        if 'A' <= ch <= 'Z':
            out.append(chr(ord(ch) + 32))
        elif ('a' <= ch <= 'z') or ('0' <= ch <= '9') or ord(ch) >= 0x80:
            out.append(ch)
    return ''.join(out)


def ngrams3(s: str):
    if len(s) < 3:
        return {s} if s else set()
    return {s[i:i + 3] for i in range(len(s) - 2)}


def char3_f1(a: str, b: str) -> float:
    A, B = ngrams3(a), ngrams3(b)
    if not A or not B:
        return 0.0
    inter = len(A & B)
    if inter == 0:
        return 0.0
    p, r = inter / len(A), inter / len(B)
    return 2 * p * r / (p + r)


def read_jsonl(p):
    """Read JSONL tolerating rare orphan non-UTF-8 bytes emitted by model byte-fallback tokens.
    Invalid bytes become U+FFFD (never drops valid characters or whole files)."""
    p = Path(p)
    if not p.exists():
        return []
    out = []
    for raw_line in p.read_bytes().splitlines():
        if raw_line.strip():
            out.append(json.loads(raw_line.decode('utf-8', errors='replace')))
    return out


def score_ood(pred_path, tag='model'):
    meta = {r['id']: r for r in read_jsonl(OOD_META)}
    preds = {r['id']: r for r in read_jsonl(pred_path)}
    by_ab = defaultdict(lambda: {'n': 0, 'em': 0, 'cont': 0, 'f1': 0.0})
    by_src = defaultdict(lambda: {'n': 0, 'em': 0, 'cont': 0})
    examples = []
    n_tot = em_tot = cont_tot = 0
    f1_sum = 0.0
    pre_sum = dec_sum = 0.0
    npred = 0
    for mid, m in meta.items():
        if mid not in preds:
            continue
        pr = preds[mid]
        raw = pr.get('pred_raw', '')
        epos = raw.find('<end>')
        if epos != -1:
            raw = raw[:epos]
        gt_raw = m['gt']
        pred_c = norm_text_c(strip_tags_c(raw))
        gt_c = norm_text_c(strip_tags_c(gt_raw))
        is_em = bool(gt_c) and (pred_c == gt_c)
        is_cont = bool(gt_c) and (gt_c in pred_c)
        f1 = char3_f1(pred_c, gt_c)
        ab = m['ability']
        by_ab[ab]['n'] += 1
        by_ab[ab]['em'] += int(is_em)
        by_ab[ab]['cont'] += int(is_cont)
        by_ab[ab]['f1'] += f1
        sc = m.get('source_kind', '?')
        by_src[sc]['n'] += 1
        by_src[sc]['em'] += int(is_em)
        by_src[sc]['cont'] += int(is_cont)
        n_tot += 1
        em_tot += int(is_em)
        cont_tot += int(is_cont)
        f1_sum += f1
        pre_sum += pr.get('prefill_ms', 0.0)
        dec_sum += pr.get('decode_ms_per_tok', 0.0)
        npred += 1
        if len(examples) < 24 or (ab == 'time_change' and len([e for e in examples if e['ability'] == 'time_change']) < 4):
            if len(examples) < 40:
                examples.append({
                    'ability': ab, 'source': sc, 'lang': m.get('lang'),
                    'gt_answer': strip_tags_c(gt_raw)[:140],
                    'pred': strip_tags_c(raw)[:140],
                    'em': is_em, 'contains': is_cont, 'f1_3gram': round(f1, 4),
                })
    six_rows = {}
    for ab in SIX_AB:
        d = by_ab.get(ab)
        if d and d['n']:
            six_rows[ab] = {
                'n': d['n'],
                'em': round(d['em'] / d['n'], 4),
                'contains': round(d['cont'] / d['n'], 4),
                'aux_char3_f1': round(d['f1'] / d['n'], 4),
            }
    if by_ab.get('graph2text'):
        d = by_ab['graph2text']
        if d['n']:
            six_rows['graph2text_small10'] = {
                'n': d['n'],
                'em': round(d['em'] / d['n'], 4),
                'contains': round(d['cont'] / d['n'], 4),
                'aux_char3_f1': round(d['f1'] / d['n'], 4),
            }
    six_em_mean = sum(v['em'] for k, v in six_rows.items() if k in SIX_AB) / max(1, sum(1 for k in six_rows if k in SIX_AB))
    six_f1_mean = sum(v['aux_char3_f1'] for k, v in six_rows.items() if k in SIX_AB) / max(1, sum(1 for k in six_rows if k in SIX_AB))
    return {
        'tag': tag,
        'n_matched': n_tot,
        'overall_em_strict': round(em_tot / n_tot, 4) if n_tot else 0.0,
        'overall_contains_strict': round(cont_tot / n_tot, 4) if n_tot else 0.0,
        'overall_aux_char3_f1': round(f1_sum / n_tot, 4) if n_tot else 0.0,
        'six_core_ability_mean_em': round(six_em_mean, 4),
        'six_core_ability_mean_aux_f1': round(six_f1_mean, 4),
        'by_ability': six_rows,
        'by_source': {k: {'n': v['n'], 'em': round(v['em'] / v['n'], 4), 'contains': round(v['cont'] / v['n'], 4)}
                      for k, v in by_src.items() if v['n']},
        'avg_prefill_ms': round(pre_sum / npred, 2) if npred else 0.0,
        'avg_decode_ms_per_tok': round(dec_sum / npred, 3) if npred else 0.0,
        'examples': examples[:24],
        'metric_note': 'em/contains 与 model_eval.cpp 完全一致（norm_text 去空白小写后严格全等/包含 gt 后缀）；aux_char3_f1 为附加的部分匹配诊断指标，不替代严格 EM。',
    }


def score_needle(pred_path, tag='model'):
    meta = {r['id']: r for r in read_jsonl(NEEDLE_META)}
    preds = {r['id']: r for r in read_jsonl(pred_path)}
    by_b = defaultdict(lambda: {'n': 0, 'strict': 0, 'digit': 0, 'dist_sum': 0})
    ex = []
    n_tot = s_tot = d_tot = 0
    pre_sum = 0.0
    npred = 0
    for mid, m in meta.items():
        if mid not in preds:
            continue
        pr = preds[mid]
        txt = pr.get('pred_clean', '') + ' ' + pr.get('pred_raw', '')
        compact = re.sub(r'\s+', '', txt)
        pw_compact = re.sub(r'\s+', '', m['password'])
        digits = m['password'].split('-')[-1]
        hit_s = pw_compact in compact
        hit_d = digits in compact
        b = str(m['target_depth_bucket'])
        by_b[b]['n'] += 1
        by_b[b]['strict'] += int(hit_s)
        by_b[b]['digit'] += int(hit_d)
        by_b[b]['dist_sum'] += m['distance_from_end_tokens']
        n_tot += 1
        s_tot += int(hit_s)
        d_tot += int(hit_d)
        pre_sum += pr.get('prefill_ms', 0.0)
        npred += 1
        if len(ex) < 8:
            ex.append({'id': mid, 'password': m['password'], 'dist_from_end': m['distance_from_end_tokens'],
                       'pred_clean': pr.get('pred_clean', '')[:80], 'strict_hit': hit_s})
    buckets = {}
    for k in sorted(by_b.keys(), key=lambda x: int(x)):
        v = by_b[k]
        buckets[f'needle_pos~{k}_tok (avg_dist_{int(v["dist_sum"]/v["n"])}_tok)'] = {
            'n': v['n'], 'strict_password_rate': round(v['strict'] / v['n'], 4), 'digit_rate': round(v['digit'] / v['n'], 4),
        }
    return {
        'tag': tag,
        'n_matched': n_tot,
        'strict_password_accuracy': round(s_tot / n_tot, 4) if n_tot else 0.0,
        'digit_only_accuracy': round(d_tot / n_tot, 4) if n_tot else 0.0,
        'by_needle_position': buckets,
        'avg_prefill_ms': round(pre_sum / npred, 2) if npred else 0.0,
        'examples': ex,
    }


if __name__ == '__main__':
    mode = sys.argv[1]
    pred = sys.argv[2]
    outj = sys.argv[3]
    tag = sys.argv[4] if len(sys.argv) > 4 else 'model'
    res = score_ood(pred, tag) if mode == 'ood' else score_needle(pred, tag)
    Path(outj).parent.mkdir(parents=True, exist_ok=True)
    Path(outj).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    if mode == 'ood':
        print(f"[SCORE-OOD] {tag}: n={res['n_matched']} EM={res['overall_em_strict']} Contains={res['overall_contains_strict']} auxF1={res['overall_aux_char3_f1']}")
    else:
        print(f"[SCORE-NEEDLE] {tag}: n={res['n_matched']} strict={res['strict_password_accuracy']} digit={res['digit_only_accuracy']}")
