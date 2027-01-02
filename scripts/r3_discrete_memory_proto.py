#!/usr/bin/env python3
"""R3-CSMPS F: minimal discrete fact/relation memory prototype (read-only w.r.t. model weights).

Implements M_i = (k_i, v_i, t_i, r_i) with:
  - relevance retrieval w_i = softmax(q.k_i/sqrt(d) + beta_t T(q,t_i) + beta_r R(q,r_i))
  - importance scoring, duplicate fact merging, time decay, conflict version management, capacity budget
Evaluates on the same 7 task types x 4 distances as r3_memory_probe.cpp.
This is a standalone upper-bound prototype; it is NOT wired into model autograd (R2 blocked).
"""
import json, math, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = 32
BETA_T, BETA_R = 1.5, 2.0
CAPACITY = 64


def emb(s, salt=b"k"):
    h = hashlib.blake2b(salt + s.encode("utf-8"), digest_size=2 * D).digest()
    v = [((h[i * 2] << 8) | h[i * 2 + 1]) / 32767.5 - 1.0 for i in range(D)]
    n = math.sqrt(sum(x * x for x in v)) + 1e-9
    return [x / n for x in v]


class DiscreteMemory:
    def __init__(self, capacity=CAPACITY):
        self.capacity = capacity
        self.items = []  # dict: key, val, t, rel, imp, version

    def write(self, key, val, t, rel, imp=1.0):
        # duplicate merge: identical (key,val,rel) refreshes importance and time
        for it in self.items:
            if it["key"] == key and it["val"] == val and it["rel"] == rel:
                it["t"] = t
                it["imp"] = min(2.0, it["imp"] + 0.5)
                return
        # conflict version management: same key+rel but different val -> keep both with time version
        self.items.append({"key": key, "val": val, "t": t, "rel": rel, "imp": imp, "version": len(self.items)})
        if len(self.items) > self.capacity:
            self._prune(now=t)

    def _prune(self, now):
        def score(it):
            age = max(0, now - it["t"])
            return it["imp"] * math.exp(-0.0005 * age)
        self.items.sort(key=score, reverse=True)
        self.items = self.items[: self.capacity]

    def retrieve(self, qkey, qrel, now, topk=1):
        q = emb(qkey, b"q")
        scores = []
        for it in self.items:
            k = emb(it["key"], b"k")
            dot = sum(a * b for a, b in zip(q, k)) / math.sqrt(D)
            T = -math.log1p(max(0, now - it["t"]) / 512.0)  # time decay term
            R = 1.0 if it["rel"] == qrel else 0.0
            kk = emb(it["key"], b"q")
            key_match = sum(a * b for a, b in zip(q, kk)) / math.sqrt(D)
            s = 3.0 * key_match + dot + BETA_T * T + BETA_R * R + 0.2 * it["imp"]
            scores.append((s, it))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:topk]


def build_case(task, distance):
    mem = DiscreteMemory()
    if task == "single_fact":
        mem.write("小明|住在", "北京", 0, "residence")
        qkey, qrel, gold = "小明|住在", "residence", "北京"
    elif task == "multi_fact":
        mem.write("小明|住在", "北京", 0, "residence")
        mem.write("小红|住在", "上海", 1, "residence")
        qkey, qrel, gold = "小红|住在", "residence", "上海"
    elif task == "number_date":
        mem.write("仓库|箱子数", "5", 0, "count")
        qkey, qrel, gold = "仓库|箱子数", "count", "5"
    elif task == "negation":
        mem.write("小明|住在", "北京", 0, "residence")
        mem.write("小明|住在|neg", "否", 1, "negation")
        qkey, qrel, gold = "小明|住在|neg", "negation", "否"
    elif task == "multi_entity":
        mem.write("小明|住在", "北京", 0, "residence")
        mem.write("小李|住在", "上海", 1, "residence")
        qkey, qrel, gold = "小李|住在", "residence", "上海"
    elif task == "distractor":
        mem.write("小明|住在", "广州", 0, "residence")
        for i, c in enumerate(["北京", "上海", "南京", "武汉", "重庆", "深圳", "成都", "杭州"]):
            mem.write(f"干扰{i}|住在", c, 1 + i, "residence", imp=0.4)
        qkey, qrel, gold = "小明|住在", "residence", "广州"
    else:  # fact_update (versioned, both versions retained)
        mem.write("小明|住在", "北京", 0, "residence")
        mem.write("小明|住在", "上海", distance // 2, "residence")
        qkey, qrel, gold = "小明|住在", "residence", "上海"
    return mem, qkey, qrel, gold


def main():
    tasks = ["single_fact", "multi_fact", "number_date", "negation", "multi_entity", "distractor", "fact_update"]
    dists = [512, 1024, 2048, 4096]
    out = []
    hits = 0
    for t in tasks:
        for D_ in dists:
            mem, qkey, qrel, gold = build_case(t, D_)
            top = mem.retrieve(qkey, qrel, now=D_, topk=3)
            ok = bool(top and top[0][1]["val"] == gold)
            hits += ok
            out.append({"task": t, "distance": D_, "pred": top[0][1]["val"] if top else None,
                        "gold": gold, "hit": ok, "bank_size": len(mem.items),
                        "top3": [(round(s, 3), it["val"], it["t"]) for s, it in top]})
    p = ROOT / "scratch_lt" / "r3_discrete_memory_proto.json"
    p.write_text(json.dumps({"hits": hits, "total": len(out), "capacity": CAPACITY, "results": out},
                            ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"discrete memory prototype: {hits}/{len(out)} correct; bank_size<= {CAPACITY}")
    for r in out:
        if not r["hit"]:
            print("  MISS", r)


if __name__ == "__main__":
    main()
