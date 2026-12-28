r"""모집단만 바꾼 한 실험 — S² 의 표집분포와 카이제곱 구간의 포함률.

열은 모집단(균등·정규·지수·베르누이), 윗줄은 n = 30 에서 S²/σ² 의 히스토그램과
정규모집단이라면 나올 카이제곱 곡선, 아랫줄은 n 을 키울 때 95% 구간의 실제 포함률.
쪽의 코드가 찍는 표와 같은 실험이고, 포함률은 같은 시드·같은 차례로 뽑아
쪽의 표와 숫자가 같다.

만드는 파일: docs/ch05/applications/img/s2_four_populations.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/applications/img/"
rng = np.random.default_rng(0)

populations = [
    ("균등", lambda size: rng.uniform(0, 1, size), 1 / 12, 1.8),
    ("정규", lambda size: rng.normal(0, 1, size), 1.0, 3.0),
    ("지수", lambda size: rng.exponential(1, size), 1.0, 9.0),
    ("베르누이(1/2)", lambda size: rng.integers(0, 2, size), 1 / 4, 1.0),
]
sizes = (10, 30, 100, 1000)
R = 100_000
BLUE, RED, GRAY = "#4C78A8", "#C44E52", "#888888"

fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey="row")
for j, (name, draw, sigma2, beta2) in enumerate(populations):
    cover = []
    for n in sizes:
        s2 = np.concatenate([draw((R // 10, n)).var(axis=1, ddof=1) for _ in range(10)])
        lo, hi = stats.chi2.ppf([0.025, 0.975], n - 1)
        cover.append(np.mean(((n - 1) * s2 / hi <= sigma2) & (sigma2 <= (n - 1) * s2 / lo)))
        if n == 30:
            s2_30 = s2 / sigma2
    print(name, [f"{c:.3f}" for c in cover])

    ax = axes[0, j]
    # 베르누이는 값이 몇 개뿐이라 막대가 위로 넘친다. 세로축을 맞추려고 자르고 그림에 적는다
    ax.hist(s2_30, bins=np.arange(0, 3.01, 0.05), density=True, color=BLUE, alpha=0.65)
    g = np.linspace(0.01, 3, 400)
    ax.plot(g, stats.chi2.pdf(29 * g, 29) * 29, color=RED, lw=2)
    ax.set_xlim(0, 3)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 3.0)
    ax.set_title(f"{name}   첨도 {beta2:g}", fontsize=13)
    ax.set_xlabel("$S^2/\\sigma^2$  ($n=30$)")

    ax = axes[1, j]
    ax.axhline(0.95, color=RED, lw=1.5, ls="--")
    ax.plot(range(4), cover, "o-", color=BLUE, lw=2, ms=7)
    up = cover[0] < 0.94
    for i, c in enumerate(cover):
        ax.annotate(f"{c:.3f}", (i, c), textcoords="offset points",
                    xytext=(0, 9 if (up or c > 0.96) else -17), ha="center", fontsize=10)
    ax.set_xticks(range(4), [str(n) for n in sizes])
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylim(0.6, 1.06)
    ax.set_xlabel("표본크기 $n$")

axes[0, 0].set_ylabel("밀도")
axes[1, 0].set_ylabel("95% 구간의 실제 포함률")
axes[0, 1].text(1.75, 1.5, "빨간 곡선:\n카이제곱의 예측", color=RED, fontsize=10.5)
axes[1, 2].text(1.0, 0.965, "약속한 95%", color=RED, fontsize=10.5)
axes[0, 3].text(1.15, 2.5, "값이 몇 개뿐이라\n막대가 위로 잘렸다", color=GRAY, fontsize=10.5)
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "s2_four_populations.png", dpi=150)
