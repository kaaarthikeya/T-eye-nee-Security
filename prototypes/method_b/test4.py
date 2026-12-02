"""
Step 0 (v2): inject visual embeddings into Laya without modifying its source or resizing it.

Changes from v1:
  - placeholder id is out of the embedding range, so a PRE-hook maps it to a valid id before
    lookup and a POST-hook overwrites those positions with the visual embeddings
  - tests use agent.model directly (differentiable) instead of agent._forward (numpy, detached)

Run:  python step0_feasibility_v2.py   and paste the entire output.
"""
import json
import traceback
import torch
import laya
import laya.agent as la

device = "cuda" if torch.cuda.is_available() else "cpu"
agent = laya.load("convaiinnovations/laya-typed-decisions", device=device)
tok, model = agent.tok, agent.model
enc = model.encoder
emb = enc.embeddings.tok_embeddings
model.eval()

STATE = "camera: front_door | person#4: dwell 40s, stationary, in door zone"
QUESTIONS = {
    "loitering": {"type": "noul", "instructions": "Is the person loitering?",
                  "labels": {"false": "B", "true": "A"}},
    "activity": {"type": "choice", "instructions": "Classify the activity.",
                 "criteria": {"normal": "Routine activity", "needs_attention": "Needs a human to look"}},
}
N_VIS = 4

TOK_SIZE_BEFORE = len(tok)
tok.add_special_tokens({"additional_special_tokens": ["<vis>"]})
PH = tok.convert_tokens_to_ids("<vis>")


class VisualInjector:
    """Pre-hook: remember placeholder positions, map them to id 0 so the lookup is valid.
    Post-hook: overwrite those positions with the visual embeddings (keeps autograd)."""

    def __init__(self, embedding_module, ph_id):
        self.ph_id, self.vis, self._mask = ph_id, None, None
        embedding_module.register_forward_pre_hook(self._pre)
        embedding_module.register_forward_hook(self._post)

    def _pre(self, module, args):
        ids = args[0]
        self._mask = ids == self.ph_id
        return (ids.masked_fill(self._mask, 0),) + tuple(args[1:])

    def _post(self, module, args, out):
        if self.vis is None or self._mask is None or not self._mask.any():
            return out
        out = out.clone()
        for r in range(self._mask.size(0)):
            pos = self._mask[r].nonzero().squeeze(-1)
            if pos.numel():
                assert pos.numel() == self.vis.size(0), \
                    f"row {r}: {pos.numel()} placeholders vs {self.vis.size(0)} visual tokens"
                out[r, pos] = self.vis.to(device=out.device, dtype=out.dtype)
        return out


inj = VisualInjector(emb, PH)
state_ph = "<vis>" * N_VIS + " " + STATE
ids_list = list(QUESTIONS)
ctx = {}


def model_forward(b):
    """Same call agent._infer makes, but returning live tensors."""
    dev = agent.device
    kw = dict(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev),
              marker_pos=b["marker_pos"].to(dev), marker_mask=b["marker_mask"].to(dev),
              qtype=b["qtype"].to(dev))
    if "option_ids" in b:
        kw["option_ids"] = b["option_ids"].to(dev)
    return model(**kw)


def section(title, fn):
    print(f"\n=== {title} ===")
    try:
        return fn()
    except Exception:
        traceback.print_exc()


def t1():
    print("device:", device, "| tokenizer size before:", TOK_SIZE_BEFORE,
          "| embedding rows:", emb.num_embeddings, "| placeholder id:", PH)
    print("placeholder is outside the matrix (handled by pre-hook):", PH >= emb.num_embeddings)


def t2():
    internal = {q: agent._to_internal(QUESTIONS[q]) for q in ids_list}
    items = agent._encode_state(state_ph, ids_list, internal)
    b = la.collate_items([items], tok.pad_token_id)
    print("placeholders per row:", (b["input_ids"] == PH).sum(1).tolist(), f"(expect {N_VIS} each)")
    print("marker_pos:", b["marker_pos"].tolist(), "| qtype:", b["qtype"].tolist())
    ctx["b"] = b


def t3():
    """Identity: placeholders + hook must equal real tokens with the same embeddings."""
    b = ctx["b"]
    target = tok.encode("alpha beta gamma delta epsilon", add_special_tokens=False)[:N_VIS]
    ids2 = b["input_ids"].clone()
    for r in range(ids2.size(0)):
        ids2[r][ids2[r] == PH] = torch.tensor(target, device=ids2.device)
    b2 = dict(b)
    b2["input_ids"] = ids2
    with torch.no_grad():
        ref = model_forward(b2)
        inj.vis = emb(torch.tensor(target, device=emb.weight.device))
        hooked = model_forward(b)
        inj.vis = None
        unhooked = model_forward(b)
    print("forward returns:", [(type(o).__name__, tuple(o.shape)) for o in ref])
    for name, a, c in [("logits", ref[0], hooked[0]), ("logits vs unhooked", ref[0], unhooked[0])]:
        print(f"max |{name}| diff: {(a.float() - c.float()).abs().max().item():.3e}")
    print("want: first ~0 (injection exact), second clearly > 0 (hook actually matters)")


def t4():
    b = ctx["b"]
    vis = torch.randn(N_VIS, emb.embedding_dim, device=emb.weight.device, requires_grad=True)
    inj.vis = vis
    with torch.enable_grad():
        out = model_forward(b)
        out[0].float().sum().backward()
    inj.vis = None
    g = None if vis.grad is None else vis.grad.abs().sum().item()
    print("grad on visual tokens:", g, "(want a positive number)")


def t5():
    res = agent.predict(state_ph, QUESTIONS)   # placeholders present, no visual tokens injected
    print(json.dumps(res["usage"], indent=2, default=str))


for name, fn in [("1. ids and embedding range", t1), ("2. batch via Laya internals", t2),
                 ("3. identity test", t3), ("4. gradient flow", t4), ("5. token budget", t5)]:
    section(name, fn)