# 自动指标汇总表（生成时间 2027-01-01 11:20:51）

## 各阶段训练与验证曲线

### P5_base_100M (role=P5_BASE)
- done=True | steps_run=3052 | run_tokens=100,007,936 
- wall_tok/s 中位=113755 | pure_tok/s 中位=446244 | BLAPO ms 中位=1.853 (max=45.4393) | step_ms 中位=71.56 (fwd 21.49 / bwd 48.7) | VRAM max=16.6244 GB
- train lm_win 前10均值=8.721 → 后10均值=8.1251 | loss_ast>0 命中次数=0 均值=None | nan_skips=0 | speed_alerts=0

| step | val_lm_ce(20桶等权) | val_lm_ce_w(训练p加权) | zh CE | en CE | other CE | val_ppl | val_top1 | AST 7类 top1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | 8.19559 | 8.19955 | 8.52714 | 7.86543 | 8.24157 | 3624.94 | 0.0351746 | -1 |
| 300 | 8.2138 | 8.18525 | 8.42143 | 7.94747 | 8.30217 | 3691.55 | 0.0359863 | -1 |
| 450 | 8.21153 | 8.22569 | 8.56251 | 7.87543 | 8.2468 | 3683.18 | 0.0389771 | -1 |
| 600 | 8.35512 | 8.27443 | 8.43224 | 8.16447 | 8.47968 | 4251.9 | 0.0329102 | -1 |
| 750 | 8.2122 | 8.20073 | 8.44961 | 7.95666 | 8.26425 | 3685.65 | 0.0364075 | -1 |
| 900 | 8.35892 | 8.25953 | 8.3991 | 8.17503 | 8.50838 | 4268.09 | 0.0325195 | -1 |
| 1050 | 8.23917 | 8.30159 | 8.7613 | 7.79816 | 8.23265 | 3786.4 | 0.0322144 | -1 |
| 1200 | 8.34798 | 8.26764 | 8.42418 | 8.14664 | 8.484 | 4221.63 | 0.0370422 | -1 |
| 1350 | 8.25327 | 8.21818 | 8.45689 | 7.99121 | 8.34079 | 3840.15 | 0.0346252 | -1 |
| 1500 | 8.47954 | 8.38232 | 8.42964 | 8.37258 | 8.62927 | 4815.22 | 0.0328186 | -1 |
| 1650 | 8.25877 | 8.22956 | 8.44185 | 8.03069 | 8.32993 | 3861.35 | 0.0356018 | -1 |
| 1800 | 8.2896 | 8.25626 | 8.42753 | 8.09064 | 8.37032 | 3982.23 | 0.0344666 | -1 |
| 1950 | 8.22427 | 8.19804 | 8.42354 | 7.97906 | 8.29867 | 3730.4 | 0.0363342 | -1 |
| 2100 | 8.19535 | 8.20294 | 8.52299 | 7.87484 | 8.23504 | 3624.07 | 0.0395081 | -1 |
| 2250 | 8.18584 | 8.18141 | 8.4656 | 7.89023 | 8.24164 | 3589.74 | 0.0376648 | -1 |
| 2400 | 8.22658 | 8.18966 | 8.41967 | 7.97379 | 8.31387 | 3739.02 | 0.0372314 | -1 |
| 2550 | 8.20302 | 8.18033 | 8.44187 | 7.92455 | 8.27676 | 3651.97 | 0.0369446 | -1 |
| 2700 | 8.19296 | 8.1761 | 8.45992 | 7.89709 | 8.26 | 3615.41 | 0.0394409 | -1 |
| 2850 | 8.19557 | 8.17358 | 8.43779 | 7.91474 | 8.26878 | 3624.85 | 0.0388977 | -1 |
| 3000 | 8.21719 | 8.18471 | 8.42381 | 7.9601 | 8.29718 | 3704.08 | 0.0383545 | -1 |
| 3052 | 8.19816 | 8.17637 | 8.43585 | 7.92209 | 8.2705 | 3634.27 | 0.0386536 | -1 |

### P2_sxpl_100M (role=P2)
- done=True | steps_run=3052 | run_tokens=100,007,936 
- wall_tok/s 中位=22861.2 | pure_tok/s 中位=22813.5 | BLAPO ms 中位=1.896 (max=2.641) | step_ms 中位=1434.31 (fwd 373.6 / bwd 1047.8) | VRAM max=8.59973 GB
- train lm_win 前10均值=8.5513 → 后10均值=6.1194 | loss_ast>0 命中次数=0 均值=None | nan_skips=0 | speed_alerts=0

| step | val_lm_ce(20桶等权) | val_lm_ce_w(训练p加权) | zh CE | en CE | other CE | val_ppl | val_top1 | AST 7类 top1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | 8.01939 | 7.90424 | 8.12469 | 7.75245 | 8.19606 | 3039.32 | 0.0355896 | 0.0839161 |
| 300 | 7.89557 | 7.78593 | 8.0545 | 7.50835 | 8.14657 | 2685.37 | 0.0452759 | 0.160839 |
| 450 | 7.61255 | 7.52739 | 7.8206 | 7.1833 | 7.86348 | 2023.44 | 0.0517883 | 0.151515 |
| 600 | 7.347 | 7.28567 | 7.60205 | 6.88959 | 7.58581 | 1551.54 | 0.0631592 | 0.109557 |
| 750 | 7.2951 | 7.1657 | 7.4104 | 6.89317 | 7.59819 | 1473.06 | 0.0629333 | 0.0885781 |
| 900 | 7.12809 | 6.97745 | 7.26356 | 6.68226 | 7.4578 | 1246.49 | 0.0705566 | 0.0909091 |
| 1050 | 6.95151 | 6.86295 | 7.16322 | 6.50442 | 7.21712 | 1044.72 | 0.0798645 | 0.109557 |
| 1200 | 6.93067 | 6.85658 | 7.1531 | 6.52203 | 7.14867 | 1023.18 | 0.0796997 | 0.125874 |
| 1350 | 6.80611 | 6.7646 | 6.99366 | 6.4236 | 7.02788 | 903.353 | 0.0877747 | 0.0652681 |
| 1500 | 6.62526 | 6.57518 | 6.78221 | 6.2515 | 6.86448 | 753.897 | 0.0961365 | 0.111888 |
| 1650 | 6.6269 | 6.60016 | 6.87137 | 6.24636 | 6.79788 | 755.134 | 0.0983215 | 0.0885781 |
| 1800 | 6.52219 | 6.49691 | 6.71599 | 6.1702 | 6.70807 | 680.066 | 0.101691 | 0.130536 |
| 1950 | 6.45591 | 6.4313 | 6.66587 | 6.09531 | 6.63655 | 636.453 | 0.105121 | 0.0792541 |
| 2100 | 6.35257 | 6.36151 | 6.63004 | 5.99814 | 6.46917 | 573.966 | 0.111395 | 0.121212 |
| 2250 | 6.31457 | 6.30937 | 6.51971 | 5.96547 | 6.48784 | 552.564 | 0.116046 | 0.0932401 |
| 2400 | 6.30324 | 6.28435 | 6.51195 | 5.95164 | 6.47595 | 546.341 | 0.114813 | 0.118881 |
| 2550 | 6.26552 | 6.25604 | 6.47872 | 5.89886 | 6.44942 | 526.113 | 0.117328 | 0.111888 |
| 2700 | 6.25214 | 6.23657 | 6.44907 | 5.88679 | 6.44868 | 519.121 | 0.118304 | 0.11655 |
| 2850 | 6.23491 | 6.22337 | 6.43589 | 5.87213 | 6.42541 | 510.253 | 0.120313 | 0.109557 |
| 3000 | 6.22085 | 6.2109 | 6.42077 | 5.86579 | 6.40456 | 503.132 | 0.119574 | 0.114219 |
| 3052 | 6.21659 | 6.21028 | 6.41734 | 5.8576 | 6.40352 | 500.994 | 0.121118 | 0.130536 |

### RegMix_struct2pct (role=REGMIX)
- done=True | steps_run=450 | run_tokens=14,745,600 
- wall_tok/s 中位=22664.5 | pure_tok/s 中位=22747.7 | BLAPO ms 中位=1.927 (max=2.8561) | step_ms 中位=1438.55 (fwd 369.57 / bwd 1057.22) | VRAM max=8.59973 GB
- train lm_win 前10均值=6.4187 → 后10均值=6.2154 | loss_ast>0 命中次数=0 均值=None | nan_skips=0 | speed_alerts=0

| step | val_lm_ce(20桶等权) | val_lm_ce_w(训练p加权) | zh CE | en CE | other CE | val_ppl | val_top1 | AST 7类 top1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | 6.38379 | 6.38728 | 6.66683 | 6.031 | 6.49397 | 592.167 | 0.108917 | 0.0582751 |
| 300 | 6.2291 | 6.22532 | 6.50517 | 5.90591 | 6.31565 | 507.297 | 0.116827 | 0.118881 |
| 450 | 6.21081 | 6.18947 | 6.45316 | 5.84699 | 6.36688 | 498.103 | 0.1185 | 0.114219 |

### RegMix_struct5pct (role=REGMIX)
- done=True | steps_run=450 | run_tokens=14,745,600 
- wall_tok/s 中位=22716.9 | pure_tok/s 中位=22754.4 | BLAPO ms 中位=1.894 (max=2.5055) | step_ms 中位=1438.15 (fwd 369.17 / bwd 1056.09) | VRAM max=8.59973 GB
- train lm_win 前10均值=6.5785 → 后10均值=5.4129 | loss_ast>0 命中次数=0 均值=None | nan_skips=0 | speed_alerts=0

| step | val_lm_ce(20桶等权) | val_lm_ce_w(训练p加权) | zh CE | en CE | other CE | val_ppl | val_top1 | AST 7类 top1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | 6.43854 | 6.47503 | 6.69634 | 6.16553 | 6.49057 | 625.491 | 0.10675 | 0.142191 |
| 300 | 6.25273 | 6.24844 | 6.45824 | 5.91908 | 6.41024 | 519.429 | 0.117236 | 0.128205 |
| 450 | 6.19327 | 6.19555 | 6.42786 | 5.84467 | 6.34081 | 489.446 | 0.119666 | 0.135198 |

### RegMix_struct10pct (role=REGMIX)
- done=True | steps_run=450 | run_tokens=14,745,600 
- wall_tok/s 中位=22715.4 | pure_tok/s 中位=22755 | BLAPO ms 中位=1.908 (max=2.2962) | step_ms 中位=1437.97 (fwd 368.55 / bwd 1056.4) | VRAM max=8.59973 GB
- train lm_win 前10均值=6.6583 → 后10均值=5.688 | loss_ast>0 命中次数=0 均值=None | nan_skips=0 | speed_alerts=0

| step | val_lm_ce(20桶等权) | val_lm_ce_w(训练p加权) | zh CE | en CE | other CE | val_ppl | val_top1 | AST 7类 top1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | 6.34063 | 6.40352 | 6.68325 | 6.01285 | 6.37474 | 567.153 | 0.109589 | 0.118881 |
| 300 | 6.22186 | 6.24756 | 6.45622 | 5.87316 | 6.36967 | 503.638 | 0.11969 | 0.0932401 |
| 450 | 6.1904 | 6.20784 | 6.40479 | 5.85189 | 6.34514 | 488.041 | 0.12149 | 0.102564 |

### P3_sxpl_struct_30M (role=P3)
- done=True | steps_run=915 | run_tokens=29,982,720 
- wall_tok/s 中位=22692.3 | pure_tok/s 中位=22750.2 | BLAPO ms 中位=1.94 (max=2.3637) | step_ms 中位=1438.34 (fwd 369.48 / bwd 1056.56) | VRAM max=8.59973 GB
- train lm_win 前10均值=6.5482 → 后10均值=6.349 | loss_ast>0 命中次数=0 均值=None | nan_skips=0 | speed_alerts=0

| step | val_lm_ce(20桶等权) | val_lm_ce_w(训练p加权) | zh CE | en CE | other CE | val_ppl | val_top1 | AST 7类 top1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 75 | 6.37458 | 6.35643 | 6.58646 | 6.01069 | 6.55687 | 586.742 | 0.106635 | 0.13986 |
| 150 | 6.33618 | 6.37847 | 6.61128 | 6.061 | 6.37556 | 564.637 | 0.114581 | 0.0815851 |
| 225 | 6.34773 | 6.36287 | 6.6562 | 5.97431 | 6.45675 | 571.195 | 0.110492 | 0.104895 |
| 300 | 6.38731 | 6.37532 | 6.59299 | 6.06309 | 6.53524 | 594.257 | 0.103607 | 0.0722611 |
| 375 | 6.27345 | 6.26951 | 6.54074 | 5.91973 | 6.39805 | 530.303 | 0.112671 | 0.0839161 |
| 450 | 6.2399 | 6.23858 | 6.48098 | 5.87733 | 6.39583 | 512.806 | 0.116229 | 0.0722611 |
| 525 | 6.23516 | 6.27213 | 6.51318 | 5.90338 | 6.32865 | 510.385 | 0.119397 | 0.0932401 |
| 600 | 6.18135 | 6.19224 | 6.43395 | 5.83445 | 6.31174 | 483.645 | 0.119629 | 0.102564 |
| 675 | 6.16368 | 6.1768 | 6.41169 | 5.83155 | 6.28322 | 475.171 | 0.12135 | 0.102564 |
| 750 | 6.14835 | 6.16226 | 6.39506 | 5.80785 | 6.27738 | 467.943 | 0.122418 | 0.0979021 |
| 825 | 6.15006 | 6.15531 | 6.38566 | 5.8002 | 6.29799 | 468.748 | 0.121906 | 0.0909091 |
| 900 | 6.14771 | 6.15045 | 6.37874 | 5.80166 | 6.29574 | 467.646 | 0.122089 | 0.0955711 |
| 915 | 6.14464 | 6.15186 | 6.38042 | 5.79991 | 6.28728 | 466.214 | 0.122437 | 0.0909091 |

## LR 校准汇总

- [v2] B_lr001_const: s100:8.78166, s200:8.41639, s300:8.29592 (last train lm=8.13205, wall=113517 tok/s, blapo=1.865ms)
- [v2] B_lr002_cos: s100:8.42936, s200:8.29752, s300:8.26214 (last train lm=8.02849, wall=112965 tok/s, blapo=1.913ms)
- [v2] B_lr004_cos: s100:8.27652, s200:8.15767, s300:8.09895 (last train lm=7.81602, wall=113469 tok/s, blapo=1.892ms)
- [v2] B_lr008_cos005: s100:8.19915, s200:8.16029, s300:8.14363 (last train lm=7.87144, wall=113756 tok/s, blapo=1.848ms)
- [v2] S_lr003_cos: s100:8.26629, s200:7.98089, s300:7.92485 (last train lm=7.56336, wall=23141.2 tok/s, blapo=1.833ms)
- [v2] S_lr006_cos005: s100:8.10354, s200:7.88523, s300:7.81215 (last train lm=7.42662, wall=23145.2 tok/s, blapo=1.841ms)
- [v2] S_lr015_cos: s100:8.12739, s200:7.89895, s300:7.82262 (last train lm=7.39802, wall=23216.2 tok/s, blapo=1.816ms)
- [v3_refine] B_refine_lr0.0040_600: s100:8.27859, s200:8.18956, s300:8.13133, s400:8.06842, s500:8.08332, s600:8.0751 (last train lm=8.05516, wall=113479 tok/s, blapo=1.86ms)
- [v3_refine] B_refine_mid_lr0.00600_600: s100:8.26598, s200:8.26495, s300:8.19356, s400:8.13972, s500:8.1416, s600:8.10845 (last train lm=8.06436, wall=111501 tok/s, blapo=1.86ms)

## 开环 OOD 与 Needle 评分

- OOD P2_100M: n=154 EM=0.0 6能力均EM=0.0 Contains=0.0 auxF1=0.0079 | by_ability={"time_change": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.016}, "compose_multi": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0042}, "conflict_detect": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0064}, "long_range_ref": {"n": 24, "em": 0.0, "contains": 0.0, "aux
- OOD Base_100M: n=154 EM=0.0 6能力均EM=0.0 Contains=0.0 auxF1=0.01 | by_ability={"time_change": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0115}, "compose_multi": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0094}, "conflict_detect": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0107}, "long_range_ref": {"n": 24, "em": 0.0, "contains": 0.0, "au
- OOD P3_30M: n=154 EM=0.0 6能力均EM=0.0 Contains=0.0 auxF1=0.0139 | by_ability={"time_change": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0201}, "compose_multi": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0103}, "conflict_detect": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0081}, "long_range_ref": {"n": 24, "em": 0.0, "contains": 0.0, "au
- OOD RegMix_struct2pct: n=154 EM=0.0 6能力均EM=0.0 Contains=0.0 auxF1=0.0161 | by_ability={"time_change": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0177}, "compose_multi": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0146}, "conflict_detect": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0098}, "long_range_ref": {"n": 24, "em": 0.0, "contains": 0.0, "au
- OOD RegMix_struct5pct: n=154 EM=0.0 6能力均EM=0.0 Contains=0.0 auxF1=0.013 | by_ability={"time_change": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0171}, "compose_multi": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0115}, "conflict_detect": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0107}, "long_range_ref": {"n": 24, "em": 0.0, "contains": 0.0, "au
- OOD RegMix_struct10pct: n=154 EM=0.0 6能力均EM=0.0 Contains=0.0 auxF1=0.0185 | by_ability={"time_change": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.025}, "compose_multi": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0126}, "conflict_detect": {"n": 24, "em": 0.0, "contains": 0.0, "aux_char3_f1": 0.0183}, "long_range_ref": {"n": 24, "em": 0.0, "contains": 0.0, "aux
- Needle P2_100M: {"n_matched": 40, "strict_password_accuracy": 0.0, "digit_only_accuracy": 0.0, "by_needle_position": {"needle_pos~128_tok (avg_dist_1828_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0.0}, "needle_pos~512_tok (avg_dist_1444_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0.0}, "needle_pos~1024_tok (avg_dist_932_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0
- Needle Base_100M: {"n_matched": 40, "strict_password_accuracy": 0.0, "digit_only_accuracy": 0.0, "by_needle_position": {"needle_pos~128_tok (avg_dist_1828_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0.0}, "needle_pos~512_tok (avg_dist_1444_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0.0}, "needle_pos~1024_tok (avg_dist_932_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0
- Needle P3_30M: {"n_matched": 40, "strict_password_accuracy": 0.0, "digit_only_accuracy": 0.0, "by_needle_position": {"needle_pos~128_tok (avg_dist_1828_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0.0}, "needle_pos~512_tok (avg_dist_1444_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0.0}, "needle_pos~1024_tok (avg_dist_932_tok)": {"n": 10, "strict_password_rate": 0.0, "digit_rate": 0

## 推理速度（sxpl_infer mode=speed）

- P2_100M: L=128 prefill=7.23134ms (17700.7 tok/s) decode=2.88663ms/tok [incremental_manifold_state_no_kv_cache]; L=512 prefill=45.8337ms (11170.8 tok/s) decode=3.22286ms/tok [incremental_manifold_state_no_kv_cache]; L=1024 prefill=58.7456ms (17431.1 tok/s) decode=2.93955ms/tok [incremental_manifold_state_no_kv_cache]; L=2048 prefill=119.545ms (17131.6 tok/s) decode=3.04415ms/tok [incremental_manifold_state_no_kv_cache]
- Base_100M: L=128 prefill=7.29705ms (17541.3 tok/s) decode=1.80266ms/tok [full_context_reforward_no_kv_cache_cpp_ref]; L=512 prefill=2.25838ms (226712 tok/s) decode=2.89744ms/tok [full_context_reforward_no_kv_cache_cpp_ref]; L=1024 prefill=4.08044ms (250953 tok/s) decode=5.1946ms/tok [full_context_reforward_no_kv_cache_cpp_ref]; L=2048 prefill=9.94013ms (206033 tok/s) decode=10.0856ms/tok [full_context_reforward_no_kv_cache_cpp_ref]
- P3_30M: L=128 prefill=7.64705ms (16738.5 tok/s) decode=3.00124ms/tok [incremental_manifold_state_no_kv_cache]; L=512 prefill=33.9968ms (15060.2 tok/s) decode=3.06649ms/tok [incremental_manifold_state_no_kv_cache]; L=1024 prefill=61.785ms (16573.6 tok/s) decode=3.11834ms/tok [incremental_manifold_state_no_kv_cache]; L=2048 prefill=121.485ms (16858.1 tok/s) decode=3.37763ms/tok [incremental_manifold_state_no_kv_cache]