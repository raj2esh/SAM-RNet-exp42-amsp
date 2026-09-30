import re

files = [
    "src/bfs/bfs.cu",
    "src/mst/mst.cu",
    "src/refine/refine.cu",
]

for path in files:
    with open(path) as f:
        lines = f.readlines()
    new_lines = [l for l in lines if not re.match(r'\s*#include\s*<THC/', l)]
    removed = len(lines) - len(new_lines)
    with open(path, "w") as f:
        f.writelines(new_lines)
    print(f"{path}: removed {removed} THC include line(s)")
