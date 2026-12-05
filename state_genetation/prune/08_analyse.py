import sys, torch
sys.path.insert(0, r"C:\ondevice_ml\state_genetation")
import train_tracker as tt
import evalkit as ek
from laya.train import load_checkpoint
from laya.common import build_sequence
from laya.agent import Agent

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
model, tok, cfg = load_checkpoint(str(ek.CKPT))
model.eval()
enc = model.encoder
max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)

rows = tt.stratified_sample(tt.read_jsonl(ek.HAND / "data" / "train.jsonl"), N, 0)
internal = {qid: Agent._to_internal(qd) for qid, qd in rows[0]["questions"].items()}
seqs = []
for r in rows:
    for qid in internal:
        ids, _ = build_sequence(tok, r["state"], internal[qid], max_len, head_max_len)
        seqs.append(ids)
seqs.sort(key=len)
print(len(seqs), "sequences, mean length %.0f" % (sum(map(len, seqs)) / len(seqs)))

L = len(enc.layers)
I = enc.config.intermediate_size
act_sum = [torch.zeros(I) for _ in range(L)]
tok_count = 0
cos_sum = torch.zeros(L)
cur = {}

def mk(i):
    def hook(mod, args):
        h = args[0].detach().float()                    # (B, T, I) = act(x) * gate
        m = cur["mask"].unsqueeze(-1).float()
        act_sum[i].add_((h.abs() * m).sum((0, 1)))
    return hook

handles = [l.mlp.Wo.register_forward_pre_hook(mk(i)) for i, l in enumerate(enc.layers)]
pad = tok.pad_token_id
with torch.no_grad():
    for b in range(0, len(seqs), 16):
        batch = seqs[b:b + 16]
        T = max(map(len, batch))
        ids = torch.full((len(batch), T), pad, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for j, s in enumerate(batch):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        cur["mask"] = att
        out = enc(input_ids=ids, attention_mask=att, output_hidden_states=True)
        hs = out.hidden_states
        m = att.bool()
        for i in range(L):
            c = torch.nn.functional.cosine_similarity(hs[i].float(), hs[i + 1].float(), dim=-1)
            cos_sum[i] += c[m].sum()
        tok_count += int(m.sum())
        print("batch", b // 16 + 1, "/", (len(seqs) + 15) // 16, flush=True)
for h in handles:
    h.remove()

res = {"ffn_mean_act": [a / tok_count for a in act_sum], "layer_cos": (cos_sum / tok_count).tolist()}
torch.save(res, "analysis.pt")
print("\nlayers ranked by similarity of output to input (high = safer to drop; layer 0 is never dropped):")
for i in sorted(range(1, L), key=lambda i: -res["layer_cos"][i]):
    print("  layer %2d  %-17s cos %.4f" % (i, cfg_t := enc.config.layer_types[i], res["layer_cos"][i]))