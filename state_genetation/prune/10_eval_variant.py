import sys, json
import pkit as ek
d, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300
rows = ek.load_test(n)
p, t = ek.score_model(d, rows)
print(d, t)
print(json.dumps(ek.evaluate(p, rows, ek.reference()), indent=2))