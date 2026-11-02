"""
visual_prefix.py: SigLIP -> resampler -> projector, injected into Laya through placeholder tokens.

Verified on your install (step0_feasibility_v2): the injection is exact and gradients flow.
Not yet verified: image quality, training, anything on real footage.

Smoke test:  python visual_prefix.py
Needs:       pip install transformers pillow   (SigLIP weights download on first run)
"""
import time
import torch
import torch.nn as nn
from transformers import SiglipImageProcessor, SiglipVisionModel
import laya
import laya.agent as la


# --------------------------------------------------------------------------------------
# Injector: placeholder positions get visual embeddings (per row, or one set for all rows)
# --------------------------------------------------------------------------------------
class VisualInjector:
    def __init__(self, embedding_module, ph_id):
        self.ph_id, self.vis, self._mask = ph_id, None, None
        embedding_module.register_forward_pre_hook(self._pre)
        embedding_module.register_forward_hook(self._post)

    def _pre(self, module, args):
        ids = args[0]
        self._mask = ids == self.ph_id
        return (ids.masked_fill(self._mask, 0),) + tuple(args[1:])   # id 0 is a valid dummy

    def _post(self, module, args, out):
        if self.vis is None or self._mask is None or not self._mask.any():
            return out
        out = out.clone()
        for r in range(self._mask.size(0)):
            pos = self._mask[r].nonzero().squeeze(-1)
            if pos.numel():
                v = self.vis if self.vis.dim() == 2 else self.vis[r]
                assert pos.numel() == v.size(0), f"row {r}: {pos.numel()} placeholders vs {v.size(0)} visual tokens"
                out[r, pos] = v.to(device=out.device, dtype=out.dtype)
        return out


# --------------------------------------------------------------------------------------
# Vision side
# --------------------------------------------------------------------------------------
class VisualPrefix(nn.Module):
    def __init__(self, vision_name="google/siglip-base-patch16-224", d_model=1024,
                 n_queries=32, n_heads=8, max_frames=8):
        super().__init__()
        self.vision = SiglipVisionModel.from_pretrained(vision_name)
        self.vision.requires_grad_(False)
        self.vision.eval()
        d_v = self.vision.config.hidden_size
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.randn(n_queries, d_v) * 0.02)
        self.attn = nn.MultiheadAttention(d_v, n_heads, batch_first=True)
        self.proj = nn.Sequential(nn.LayerNorm(d_v), nn.Linear(d_v, d_model),
                                  nn.GELU(), nn.Linear(d_model, d_model))
        self.frame_emb = nn.Embedding(max_frames, d_model)

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()           # SigLIP stays frozen and in eval mode
        return self

    @torch.no_grad()
    def patches(self, pixel_values):                       # (B, T, 3, H, W) -> (B, T, P, Dv)
        B, T = pixel_values.shape[:2]
        x = self.vision(pixel_values=pixel_values.flatten(0, 1)).last_hidden_state
        return x.view(B, T, *x.shape[1:])

    def from_patches(self, patches):                       # cacheable features -> (B, T*Q, D)
        B, T, P, Dv = patches.shape
        x = patches.flatten(0, 1)
        q = self.queries.unsqueeze(0).expand(x.size(0), -1, -1)
        pooled, _ = self.attn(q, x, x)
        tok = self.proj(pooled).view(B, T, self.n_queries, -1)
        tok = tok + self.frame_emb.weight[:T][None, :, None, :]
        return tok.flatten(1, 2)

    def forward(self, pixel_values):
        return self.from_patches(self.patches(pixel_values))


def preprocess_frames(processor, frames):
    """frames: list of HxWx3 uint8 RGB arrays (convert from OpenCV BGR first) -> (T, 3, H, W)."""
    return processor(images=frames, return_tensors="pt")["pixel_values"]


# --------------------------------------------------------------------------------------
# Laya wrapper
# --------------------------------------------------------------------------------------
class VisualLaya:
    def __init__(self, agent, prefix):
        self.agent, self.prefix = agent, prefix
        agent.tok.add_special_tokens({"additional_special_tokens": ["<vis>"]})
        self.ph = agent.tok.convert_tokens_to_ids("<vis>")
        emb = agent.model.encoder.embeddings.tok_embeddings
        self.inj = VisualInjector(emb, self.ph)

    def batch(self, states, questions, n_vis):
        """Rows come out state-major: state0 q0..qn, state1 q0..qn, ..."""
        ids = list(questions)
        internal = {q: self.agent._to_internal(questions[q]) for q in ids}
        per_state = [self.agent._encode_state("<vis>" * n_vis + " " + s, ids, internal) for s in states]
        return la.collate_items(per_state, self.agent.tok.pad_token_id)

    def _model_forward(self, b):
        dev = self.agent.device
        kw = dict(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev),
                  marker_pos=b["marker_pos"].to(dev), marker_mask=b["marker_mask"].to(dev),
                  qtype=b["qtype"].to(dev))
        if "option_ids" in b:
            kw["option_ids"] = b["option_ids"].to(dev)
        return self.agent.model(**kw)

    def forward(self, pixel_values, states, questions, vis=None):
        """pixel_values: (B, T, 3, H, W); states: list of B strings. Returns (logits, act), batch."""
        vis = self.prefix(pixel_values) if vis is None else vis      # (B, V, D)
        b = self.batch(states, questions, vis.size(1))
        self.inj.vis = vis.repeat_interleave(len(questions), dim=0)  # one copy per question row
        try:
            return self._model_forward(b), b
        finally:
            self.inj.vis = None


# --------------------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------------------
def smoke_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = laya.load("convaiinnovations/laya-typed-decisions", device=device)
    agent.model.eval()
    prefix = VisualPrefix().to(device)
    vl = VisualLaya(agent, prefix)

    questions = {
        "loitering": {"type": "noul", "instructions": "Is the person loitering?",
                      "labels": {"false": "B", "true": "A"}},
        "activity": {"type": "choice", "instructions": "Classify the activity.",
                     "criteria": {"normal": "Routine activity", "needs_attention": "Needs a human to look"}},
    }
    states = ["camera: front_door | time: 02:14", "camera: back_gate | time: 14:05"]
    B, T = len(states), 2
    pix = torch.randn(B, T, 3, 224, 224, device=device)

    n_train = sum(p.numel() for p in prefix.parameters() if p.requires_grad)
    print(f"device: {device} | trainable params in prefix: {n_train:,}")

    with torch.no_grad():
        t0 = time.perf_counter(); vis = prefix(pix); t1 = time.perf_counter()
        (logits, act), b = vl.forward(pix, states, questions, vis=vis); t2 = time.perf_counter()
    print(f"visual tokens per sample: {vis.shape[1]} | logits {tuple(logits.shape)} | act {tuple(act.shape)}")
    print(f"SigLIP + resampler: {(t1 - t0) * 1000:.0f} ms | Laya forward: {(t2 - t1) * 1000:.0f} ms (first call includes warmup)")
    print("softmax over options, row 0:", torch.softmax(logits[0].float(), -1).tolist())

    with torch.enable_grad():
        (logits, _), _ = vl.forward(pix, states, questions)
        logits.float().sum().backward()
    g = prefix.queries.grad
    print("grad reaches resampler queries:", g is not None and g.abs().sum().item() > 0)
    print("SigLIP stayed frozen:", all(p.grad is None for p in prefix.vision.parameters()))


if __name__ == "__main__":
    smoke_test()