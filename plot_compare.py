import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if int(r["iter"]) >= 250]   # on saute l'iter 0 (8.3)
    return [int(r["iter"]) for r in rows], [float(r["val_loss"]) for r in rows]

runs = [
    ("Dense (4.26M)", "checkpoints/log_dense.csv"),
    ("MoE (10.56M, 4.27M actifs)", "checkpoints/log_moe.csv"),
    ("MoE sans équilibrage", "checkpoints/log_moe_aux0.csv"),
]
for name, path in runs:
    its, va = load(path)
    plt.plot(its, va, label=name)

plt.xlabel("iteration"); plt.ylabel("validation loss")
plt.title("Dense vs MoE (mêmes paramètres actifs)")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("checkpoints/compare_dense_moe.png", dpi=130)
print("OK: checkpoints/compare_dense_moe.png")