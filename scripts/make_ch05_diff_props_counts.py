r"""기대도수만 바꾼 한 실험 — 두 표본비율의 차의 표집분포, 왈드 구간, 합동 z 검정.

윗줄은 n1 = n2 = 200 에서 큰 비율이 2p, 작은 비율이 p 일 때 두 사건 수의 차
X1 - X2 의 정확한 분포와 정규곡선. 아랫줄은 작은 쪽 기대도수 np 를 바꿀 때
95% 구간의 포함률과 5% 검정의 크기. 모두 전수 계산이라 난수를 쓰지 않으며,
아랫줄의 점은 쪽의 표와 숫자가 같다.

만드는 파일: docs/ch05/applications/img/diff_props_counts.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/applications/img/"
BLUE, RED, GRAY, GREEN = "#4C78A8", "#C44E52", "#888888", "#55A868"
z = stats.norm.ppf(0.975)


def experiment(n, p):
    k = np.arange(n + 1)
    x1, x2 = np.meshgrid(k, k, indexing="ij")

    def prob(a, b):
        return np.outer(stats.binom.pmf(k, n, a), stats.binom.pmf(k, n, b))

    def coverage(add):
        m = n + 2 * add
        a, b = (x1 + add) / m, (x2 + add) / m
        half = z * np.sqrt(a * (1 - a) / m + b * (1 - b) / m)
        return prob(2 * p, p)[np.abs(a - b - p) <= half].sum()

    pool = (x1 + x2) / (2 * n)
    se0 = np.sqrt(pool * (1 - pool) * 2 / n)
    return coverage(0), coverage(1), prob(p, p)[np.abs(x1 - x2) / n > z * se0].sum()


fig = plt.figure(figsize=(13, 7.2))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.42, wspace=0.22)

n = 200
k = np.arange(n + 1)
for j, c in enumerate((1, 2, 5, 20)):
    ax = fig.add_subplot(gs[0, j])
    p1, p2 = 2 * c / n, c / n
    pmf = np.convolve(stats.binom.pmf(k, n, p1), stats.binom.pmf(k, n, p2)[::-1])
    d = np.arange(-n, n + 1)
    sd = np.sqrt(n * p1 * (1 - p1) + n * p2 * (1 - p2))
    ax.bar(d, pmf, width=0.85, color=BLUE, alpha=0.65)
    g = np.linspace(c - 4 * sd, c + 4 * sd, 300)
    ax.plot(g, stats.norm.pdf(g, c, sd), color=RED, lw=2)
    ax.set_xlim(c - 4 * sd, c + 4 * sd)
    ax.set_yticks([])
    ax.set_title(f"기대도수 {2 * c} 대 {c}", fontsize=13)
    ax.set_xlabel("두 군의 사건 수의 차  ($n=200$)")
    ax.spines[["top", "right", "left"]].set_visible(False)

counts = (1, 2, 5, 10, 20)
rows = {m: [experiment(m, c / m) for c in counts] for m in (50, 200, 1000)}
pos = range(len(counts))

ax = fig.add_subplot(gs[1, :2])
ax.axhline(0.95, color=GRAY, lw=1.3, ls="--")
for m, mk in zip(rows, "s^o"):
    ax.plot(pos, [r[0] for r in rows[m]], mk + "-", color=BLUE, lw=1.6, ms=7,
            label=f"왈드 구간  $n={m}$")
ax.plot(pos, [r[1] for r in rows[1000]], "o--", color=GREEN, lw=1.6, ms=6,
        label="하나씩 더한 구간  $n=1000$")
ax.set_ylim(0.84, 1.005)
ax.set_title("95% 구간의 실제 포함률", fontsize=13)

ax2 = fig.add_subplot(gs[1, 2:])
ax2.axhline(0.05, color=GRAY, lw=1.3, ls="--")
for m, mk in zip(rows, "s^o"):
    ax2.plot(pos, [r[2] for r in rows[m]], mk + "-", color=RED, lw=1.6, ms=7,
             label=f"합동 $z$ 검정  $n={m}$")
ax2.set_ylim(0, 0.07)
ax2.set_title("5% 검정의 실제 크기", fontsize=13)
for a in (ax, ax2):
    a.set_xticks(list(pos), [str(c) for c in counts])
    a.set_xlabel("작은 쪽의 기대도수 $np$")
    a.legend(frameon=False, fontsize=10.5, loc="lower right")
    a.spines[["top", "right"]].set_visible(False)

fig.savefig(OUT + "diff_props_counts.png", dpi=150, bbox_inches="tight")
for m in rows:
    print(m, [tuple(round(float(v), 3) for v in r) for r in rows[m]])
