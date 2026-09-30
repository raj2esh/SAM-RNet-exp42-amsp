import sys
sys.path.insert(0, "lib")
import models_Res2Net50 as m
names = [n for n in dir(m) if not n.startswith("_")]
print("=== all top-level names in models_Res2Net50 ===")
for n in names:
    obj = getattr(m, n)
    print(n, "->", type(obj))
