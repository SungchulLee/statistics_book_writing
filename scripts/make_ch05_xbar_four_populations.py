r"""모집단만 바꾼 한 실험 — X̄ 의 표집분포와 95% t 구간의 포함률.

열은 모집단(균등·정규·지수·베르누이), 윗줄은 n = 10 에서 표준화한 X̄ 의
히스토그램과 표준정규 곡선, 아랫줄은 n 을 키울 때 95% t 구간의 실제 포함률.
쪽의 코드가 찍는 표와 같은 실험이고, 같은 시드·같은 차례로 뽑아 포함률이
쪽의 표와 같다. 지수 칸의 회색 선은 5.6절 표에서 옮긴 S² 의 포함률이다.

만드는 파일: docs/ch05/applications/img/xbar_four_populations.png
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

# 이름, 표본을 뽑는 방법, 참 평균, 참 표준편차, 왜도
populations = [
    ("균등", lambda size: rng.uniform(0, 1, size), 0.5, 1 / np.sqrt(12), 0),
    ("정규", lambda size: rng.normal(0, 1, size), 0.0, 1.0, 0),
    ("지수", lambda size: rng.exponential(1, size), 1.0, 1.0, 2),
    ("베르누이(1/2)", lambda size: rng.integers(0, 2, size), 0.5, 0.5, 0),
]
sizes = (10, 30, 100, 1000)
R = 100_000
S2_COVER = (0.768, 0.718, 0.690, 0.674)  # 5.6절 분산의 표집분포 쪽의 표, 지수 줄
BLUE, RED, GRAY = "#4C78A8", "#C44E52", "#888888"

fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey="row")
for j, (name, draw, mu, sigma, gamma1) in enumerate(populations):
    cover = []
    for n in sizes:
        xbar, s = [], []
        for _ in range(10):
            x = draw((R // 10, n))
            xbar.append(x.mean(axis=1))
            s.append(x.std(axis=1, ddof=1))
        xbar, s = np.concatenate(xbar), np.concatenate(s)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        cover.append(np.mean(np.abs(xbar - mu) <= half))
        if n == 10:
            z10 = (xbar - mu) / (sigma / np.sqrt(n))
    print(name, [f"{c:.3f}" for c in cover])

    ax = axes[0, j]
    # 베르누이의 X̄ 는 0, 0.1, …, 1 에만 놓이므로 막대 하나를 값 하나에 맞춘다
    w = 0.1 / (sigma / np.sqrt(10)) if j == 3 else 0.2
    ax.hist(z10, bins=(np.arange(-7, 8) - 0.5) * w if j == 3 else np.arange(-4, 5.01, w),
            density=True, color=BLUE, alpha=0.65, ec="white", lw=0.4)
    g = np.linspace(-4, 4.5, 400)
    ax.plot(g, stats.norm.pdf(g), color=RED, lw=2)
    ax.set_xlim(-4, 4.5)
    ax.set_ylim(0, 0.52)
    ax.set_title(f"{name}   왜도 {gamma1}", fontsize=13)
    ax.set_xlabel(r"$(\bar X-\mu)/(\sigma/\sqrt{n})$  ($n=10$)")

    ax = axes[1, j]
    ax.axhline(0.95, color=RED, lw=1.5, ls="--")
    ax.plot(range(4), cover, "o-", color=BLUE, lw=2, ms=7)
    for i, c in enumerate(cover):
        ax.annotate(f"{c:.3f}", (i, c), textcoords="offset points",
                    xytext=(0, 9 if c > 0.96 else -18), ha="center", fontsize=10)
    if j == 2:
        ax.plot(range(4), S2_COVER, "o-", color=GRAY, lw=1.5, ms=5)
        ax.text(1.5, 0.645, "분산의 구간(5.6절)", color=GRAY, fontsize=10.5, ha="center")
    ax.set_xticks(range(4), [str(n) for n in sizes])
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylim(0.6, 1.04)
    ax.set_xlabel("표본크기 $n$")

axes[0, 0].set_ylabel("밀도")
axes[1, 0].set_ylabel("95% 구간의 실제 포함률")
axes[0, 1].text(1.15, 0.40, "빨간 곡선:\n표준정규분포", color=RED, fontsize=10.5)
axes[1, 1].text(1.5, 0.965, "약속한 95%", color=RED, fontsize=10.5, ha="center")
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "xbar_four_populations.png", dpi=150)
