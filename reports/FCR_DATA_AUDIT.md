# FCR Cram Less Data Audit

| split | n | unique facts | fact dup rate | unique (fact,ans) bindings | binding dup rate | max fact repeat | unique ans |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1500 | 46 | 0.969 | 46 | 0.969 | 150 | 11 |
| val | 600 | 21 | 0.965 | 21 | 0.965 | 75 | 11 |
| test | 900 | 25 | 0.972 | 25 | 0.972 | 150 | 11 |

## Category / language / chunk-position distribution

### train
- cat: {'fact_change_cf': 450, 'paraphrase_inv': 300, 'distractor': 225, 'entity_relation': 225, 'multichunk_update': 150, 'abstain': 150}
- lang: {'zh': 300, 'en': 451, 'cross_zh2en': 300, 'cross_en2zh': 449}
- ans_pos//32: {0: 1170, 1: 330}
- family: {'Lor': 755, 'Nor': 745}
- top answer tokens: [(20696, 360), (10141, 322), (4706, 195), (21074, 150), (19634, 120)]

### val
- cat: {'fact_change_cf': 180, 'paraphrase_inv': 120, 'distractor': 90, 'entity_relation': 90, 'multichunk_update': 60, 'abstain': 60}
- lang: {'zh': 151, 'en': 151, 'cross_zh2en': 149, 'cross_en2zh': 149}
- ans_pos//32: {0: 458, 1: 142}
- family: {'Ven': 302, 'Sel': 298}
- top answer tokens: [(20696, 120), (10141, 112), (4706, 98), (21074, 67), (16336, 45)]

### test
- cat: {'fact_change_cf': 270, 'paraphrase_inv': 180, 'distractor': 135, 'entity_relation': 135, 'multichunk_update': 90, 'abstain': 90}
- lang: {'cross_zh2en': 300, 'cross_en2zh': 151, 'zh': 300, 'en': 149}
- ans_pos//32: {0: 720, 1: 180}
- family: {'Tor': 900}
- top answer tokens: [(4706, 195), (10141, 128), (20696, 120), (21074, 120), (16336, 90)]

## Cram-Less filtered training set

Per-category binding cap = 4 (cram-ratio=0.7); every distinct (cat, fact, answer) binding is retained.

- output: `data/fcr_train_cram.jsonl`, n=208, unique_facts=46, unique_bindings=46, fact_dup_rate=0.779
- cat: {'abstain': 40, 'distractor': 40, 'paraphrase_inv': 32, 'entity_relation': 32, 'multichunk_update': 32, 'fact_change_cf': 32}
- ans_pos//32: {0: 144, 1: 64}

## Interpretation

Low unique-fact count means the model can memorize surface templates rather than learn fact->answer binding. Cram-Less reduces redundant (fact, answer) pairs while keeping invariance / distractor / abstain / multi-chunk categories intact, so the same compute budget sees more distinct bindings per step.
