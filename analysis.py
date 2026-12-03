"""Figures and tables from results.csv.
Usage:  pip install pandas matplotlib
        python analyze.py
Output: fig_size.png, fig_speedup.png, fig_input.png, tables.html, summary.txt
"""
import math
import pandas as pd
import matplotlib.pyplot as plt

COL = {"PMS": "#257de0", "PQS": "#f47230"}
NAME = {"PMS": "Parallel Merge Sort", "PQS": "Parallel Quick Sort"}
GRAY = "#666666"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})

df = pd.read_csv("results.csv")
k = lambda n: f"2^{int(round(math.log2(n)))}"
tables, summary = [], []

# ---------------- E2: input size ----------------
e2 = df[df.experiment == "E2"]
ps = sorted(e2.threads.unique())
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for alg, mk in (("PMS", "o"), ("PQS", "s")):
    for p in ps:
        d = e2[(e2.algorithm == alg) & (e2.threads == p)]
        ax.plot(d.n, d.median_ms, mk + ("-" if p == ps[-1] else "--"), color=COL[alg],
                alpha=1 if p == ps[-1] else 0.5, label=f"{alg}, p = {p}")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set(xlabel="input size n", ylabel="median time (ms)", title="Running time vs. input size (random keys)")
ax.legend()
fig.savefig("fig_size.png"); plt.close(fig)

t = e2.pivot_table(index="n", columns=["algorithm", "threads"], values="median_ms")
tab = pd.DataFrame({"n": [k(n) for n in t.index]})
for alg in ("PMS", "PQS"):
    for p in ps:
        tab[f"{alg}, p={p} (ms)"] = t[(alg, p)].round(1).values
tables.append(("Running time vs. input size, random keys (median, ms)", tab))

summary.append("E2  When n grows 4x, n log n predicts the time to grow about 4.5x:")
for alg in ("PMS", "PQS"):
    for p in ps:
        v = t[(alg, p)].values
        summary.append(f"    {alg} p={p}: growth per step {[round(float(b / a), 2) for a, b in zip(v, v[1:])]}")
summary.append(f"    PMS/PQS time ratio at largest n, p=1: {t[('PMS', 1)].iloc[-1] / t[('PQS', 1)].iloc[-1]:.2f}")

# ---------------- E3: speedup ----------------
e3 = df[df.experiment == "E3"].copy()
n3 = int(e3.n.iloc[0]); par = math.log2(n3) / 2           # W/S = (n log n) / (2n)
t1 = e3[e3.threads == 1].set_index("algorithm").median_ms
e3["speedup"] = e3.apply(lambda q: t1[q.algorithm] / q.median_ms, axis=1)
pmax = e3.threads.max()
xs = [1 + i * (pmax - 1) / 100 for i in range(101)]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.fill_between(xs, [1 / (1 / x + 1 / par) for x in xs], [min(x, par) for x in xs],
                color=GRAY, alpha=0.15, lw=0, label="theoretical range (work/span laws)")
ax.plot(xs, xs, "--", color=GRAY, lw=1, label="ideal (linear)")
for alg, mk in (("PMS", "o-"), ("PQS", "s-")):
    d = e3[e3.algorithm == alg].sort_values("threads")
    ax.plot(d.threads, d.speedup, mk, color=COL[alg], label=NAME[alg])
ax.set_xticks(sorted(e3.threads.unique()))
ax.set(xlabel="threads p", ylabel="speedup T(1) / T(p)", title=f"Speedup, n = {k(n3)}")
ax.legend(loc="upper left")
fig.savefig("fig_speedup.png"); plt.close(fig)

rows = []
for p in sorted(e3.threads.unique()):
    row = {"p": p}
    for alg in ("PMS", "PQS"):
        q = e3[(e3.algorithm == alg) & (e3.threads == p)].iloc[0]
        row[f"{alg} (ms)"] = round(q.median_ms, 1)
        row[f"{alg} speedup"] = round(q.speedup, 2)
    row["theoretical range"] = f"{1 / (1 / p + 1 / par):.2f} – {min(p, par):.2f}"
    rows.append(row)
tab = pd.DataFrame(rows)
tables.append((f"Speedup, random keys, n = {k(n3)}", tab))
summary.append(f"E3  speedup at n = {k(n3)} (W/S ≈ {par:.0f}):")
for _, r in tab.iterrows():
    summary.append(f"    p={r.p}: PMS {r['PMS speedup']}x, PQS {r['PQS speedup']}x, theory {r['theoretical range']}")

# ---------------- E5: input type ----------------
e5 = df[df.experiment == "E5"]
inputs = ["random", "sorted", "equal"]
nmax = e5.n.max()
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for i, alg in enumerate(("PMS", "PQS")):
    v = [e5[(e5.algorithm == alg) & (e5.input == s) & (e5.n == nmax)].median_ms.iloc[0] for s in inputs]
    bars = ax.bar([x + (i - 0.5) * 0.4 for x in range(3)], v, 0.38, color=COL[alg], label=NAME[alg])
    for b, val in zip(bars, v):
        ax.annotate(f"{val:.0f}" if val >= 100 else f"{val:.3g}", (b.get_x() + b.get_width() / 2, val), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=8)
ax.set_yscale("log"); ax.set_xticks(range(3), ["random", "sorted", "all equal"])
ax.grid(axis="x", visible=False)
ax.set(ylabel="median time (ms, log scale)", title=f"Running time vs. input type, n = {k(nmax)}")
ax.legend(loc="upper left")
fig.savefig("fig_input.png"); plt.close(fig)

t = e5.pivot_table(index="n", columns=["input", "algorithm"], values="median_ms")
tab = pd.DataFrame({"n": [k(n) for n in t.index]})
for s in inputs:
    for alg in ("PMS", "PQS"):
        tab[f"{s}, {alg} (ms)"] = t[(s, alg)].round(2).values
tables.append((f"Running time vs. input type, p = {int(e5.threads.iloc[0])} (median, ms)", tab))
summary.append("E5  When n doubles, Θ(n²) predicts about 4x, n log n about 2x:")
for s in inputs:
    for alg in ("PMS", "PQS"):
        v = t[(s, alg)].values
        summary.append(f"    {s:<6} {alg}: growth per doubling {[round(float(b / a), 2) for a, b in zip(v, v[1:])]}")
for s in ("sorted", "equal"):
    summary.append(f"    {s}: PQS / PMS at n = {k(nmax)} = {t[(s, 'PQS')].iloc[-1] / t[(s, 'PMS')].iloc[-1]:.0f}x")

# ---------------- output ----------------
with open("tables.html", "w", encoding="utf-8") as f:
    f.write("<html><meta charset='utf-8'><style>body{font-family:Arial;margin:24px}"
            "table{border-collapse:collapse}td,th{border:1px solid #999;padding:3px 8px;text-align:right}"
            "th{background:#eee}</style><body><p>Copy a table and paste it into Google Docs.</p>")
    for title, tab in tables:
        f.write(f"<h3>{title}</h3>" + tab.to_html(index=False))
    f.write("</body></html>")
with open("summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary) + "\n")
print("\n".join(summary))
print("\nWrote fig_size.png, fig_speedup.png, fig_input.png, tables.html, summary.txt")