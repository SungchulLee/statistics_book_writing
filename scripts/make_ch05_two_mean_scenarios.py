r"""가정을 하나씩 깼을 때 스튜던트 t 와 웰치 t 의 실제 오류율.

세로로 일곱 상황, 왼쪽은 스튜던트, 오른쪽은 웰치. 빈 동그라미가 표본 50개,
채운 동그라미가 같은 비로 열 배 키운 500개다. 쪽의 코드와 같은 시드·같은
차례로 뽑아 표와 숫자가 같다.

만드는 파일: docs/ch05/applications/img/two_mean_scenarios.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/applications/img/"
rng = np.random.default_rng(1)
R = 100_000
BLUE, RED, GRAY = "#4C78A8", "#C44E52", "#888888"


def normal(size):
    return rng.normal(0, 1, size)


def lognormal(size):
    return (rng.lognormal(0, 1, size) - np.exp(0.5)) / np.sqrt(np.e**2 - np.e)


def error_rates(draw, s1, n1, n2):
    stu = wel = 0
    for _ in range(10):
        a, b = s1 * draw((R // 10, n1)), draw((R // 10, n2))
        stu += np.sum(stats.ttest_ind(a, b, axis=1, equal_var=True).pvalue < 0.05)
        wel += np.sum(stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue < 0.05)
    return stu / R, wel / R


scenarios = [
    ("모두 맞음", normal, 1, (25, 25)),
    ("표본크기만 다름", normal, 1, (10, 40)),
    ("분산만 다름", normal, 4, (25, 25)),
    ("작은 표본에 큰 분산", normal, 4, (10, 40)),
    ("큰 표본에 큰 분산", normal, 4, (40, 10)),
    ("비정규, 표본크기 같음", lognormal, 1, (25, 25)),
    ("비정규, 표본크기 다름", lognormal, 1, (10, 40)),
]
rows = []
for name, draw, s1, (n1, n2) in scenarios:
    rows.append((error_rates(draw, s1, n1, n2), error_rates(draw, s1, 10 * n1, 10 * n2)))
    print(name, rows[-1])

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, sharex=True)
y = np.arange(len(scenarios))[::-1]
for j, (ax, title, color) in enumerate(zip(axes, ("스튜던트 $t$", "웰치 $t$"), (RED, BLUE))):
    ax.axvline(0.05, color=GRAY, lw=1.4, ls="--", zorder=1)
    for yi, (small, large) in zip(y, rows):
        s, l = small[j], large[j]
        ax.plot([s, l], [yi + 0.13, yi - 0.13], color=color, lw=1.2, alpha=0.5, zorder=2)
        ax.scatter([s], [yi + 0.13], s=70, facecolor="white", edgecolor=color, lw=1.8, zorder=3)
        ax.scatter([l], [yi - 0.13], s=70, color=color, zorder=3)
        ax.text(max(s, l, 0.05) + 0.012, yi, f"{s:.3f} → {l:.3f}", va="center", fontsize=11)
    ax.set_title(title, fontsize=14)
    ax.set_xlim(-0.012, 0.385)
    ax.set_ylim(-0.7, len(scenarios) - 0.3)
    ax.set_xlabel("명목 5% 검정이 잘못 기각한 비율")
    ax.set_xticks([0, 0.05, 0.1, 0.2, 0.3], ["0", "0.05", "0.1", "0.2", "0.3"])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(y, [f"{s[0]}\n{s[3][0]} : {s[3][1]}" for s in scenarios], fontsize=11.5)
axes[0].tick_params(axis="y", length=0)
axes[1].tick_params(axis="y", length=0)
axes[1].scatter([0.24], [6.0], s=70, facecolor="white", edgecolor=BLUE, lw=1.8)
axes[1].text(0.254, 6.0, "표본 50개", va="center", fontsize=11)
axes[1].scatter([0.24], [5.55], s=70, color=BLUE)
axes[1].text(0.254, 5.55, "표본 500개", va="center", fontsize=11)
fig.tight_layout()
fig.savefig(OUT + "two_mean_scenarios.png", dpi=150)
