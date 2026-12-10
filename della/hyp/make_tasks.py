"""Task lists of della/hyp: the three hyperbolic codes x p, 6 shards per point (a task whose point has met its
stopping rule exits at once).  tasks_small.txt (n = 9792, 19584; 3G) and tasks_big.txt (n = 90000; 6G).
python della/hyp/make_tasks.py      (from the repository root)
"""
P = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.0425, 0.045, 0.0475, 0.05, 0.055, 0.06]
for name, codes in (("small", ["hyp5335_n9792", "hyp5335_n19584"]), ("big", ["hyp5335_n90000"])):
    lines = [f"{c} {p:g} {s}" for c in codes for p in P for s in range(6)]
    open(f"della/hyp/tasks/tasks_{name}.txt", "w").write("\n".join(lines) + "\n")
    print(f"tasks_{name}.txt: {len(lines)} tasks")
