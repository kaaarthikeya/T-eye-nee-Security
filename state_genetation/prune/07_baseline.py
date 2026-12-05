import sys, json, torch
import evalkit as ek

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300     # 0 = full test set
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)

rows = ek.load_test(n)
p, timing = ek.score_model(ek.CKPT, rows, device=device)
print("timing:", timing)
print("vs saved labels + saved candidate outputs:")
print(json.dumps(ek.evaluate(p, rows, ek.reference()), indent=2))
json.dump({"%s|%s" % k: v for k, v in p.items()}, open("baseline_scores_%d.json" % n, "w"))