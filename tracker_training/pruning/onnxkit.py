import numpy as np
from laya.common import build_sequence, QTYPES
from laya.agent import Agent

QIDS = ["is_emergency", "is_expected_activity", "requires_employee_intervention"]

def make_batch(tok, cfg, states, questions):
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    internal = {q: Agent._to_internal(questions[q]) for q in QIDS}
    seqs = []
    for s in states:
        for q in QIDS:
            ids, markers = build_sequence(tok, s, internal[q], max_len, head_max_len)
            seqs.append((ids, markers, internal[q]["t"]))
    n = len(seqs)
    L = max(len(x[0]) for x in seqs)
    k = max(2, max(len(x[1]) for x in seqs))
    ids = np.full((n, L), tok.pad_token_id, dtype=np.int64)
    att = np.zeros((n, L), dtype=np.int64)
    mpos = np.zeros((n, k), dtype=np.int64)
    mmask = np.zeros((n, k), dtype=bool)
    qt = np.zeros((n,), dtype=np.int64)
    for i, (a, m, t) in enumerate(seqs):
        ids[i, :len(a)] = a
        att[i, :len(a)] = 1
        mpos[i, :len(m)] = m
        mmask[i, :len(m)] = True
        qt[i] = QTYPES[t]
    return {"input_ids": ids, "attention_mask": att, "marker_pos": mpos,
            "marker_mask": mmask, "qtype": qt}