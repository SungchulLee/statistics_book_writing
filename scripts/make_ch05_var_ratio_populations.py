r"""모집단만 바꾼 한 실험 — S₁²/S₂² 의 표집분포와 F 검정의 실제 오류율.

두 표본은 늘 같은 모집단에서 나오므로 두 모분산은 같다. 윗줄은 n = 50 에서
분산비의 히스토그램(로그 축)과 F(49, 49) 곡선, 아랫줄은 n 을 키울 때 명목 5% 양측
F 검정이 실제로 기각하는 비율과 그 극한값. 쪽의 코드와 같은 시드·같은 차례로 뽑아
오류율이 쪽의 표와 같다.

만드는 파일: docs/ch05/applications/img/var_ratio_populations.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/applications/img/"
rng = np.random.default_rng(2)

populations = [
    ("정규", lambda size: rng.normal(size=size), 3.0),
    ("균등", lambda size: rng.uniform(size=size), 1.8),
    ("지수", lambda size: rng.exponential(size=size), 9.0),
    ("로그정규", lambda size: rng.lognormal(0, 1, size=size), 113.94),
]
sizes = (20, 50, 200)
R = 20_000
BLUE, RED, GRAY = "#4C78A8", "#C44E52", "#777777"
ticks = [1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8]
labels = ["1/8", "1/4", "1/2", "1", "2", "4", "8"]

fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey="row")
for j, (name, draw, beta2) in enumerate(populations):
    error = []
    for n in sizes:
        F = draw((R, n)).var(axis=1, ddof=1) / draw((R, n)).var(axis=1, ddof=1)
        lo, hi = stats.f.ppf([0.025, 0.975], n - 1, n - 1)
        error.append(np.mean((F < lo) | (F > hi)))
        if n == 50:
            y50, lo50, hi50 = np.log(F), np.log(lo), np.log(hi)
    limit = 2 * stats.norm.sf(1.96 * np.sqrt(2 / (beta2 - 1)))
    print(name, [f"{e:.3f}" for e in error], f"{limit:.3f}")

    ax = axes[0, j]
    bins = np.linspace(-2.4, 2.4, 61)
    width = bins[1] - bins[0]
    h, _ = np.histogram(y50, bins=bins)
    mid = (bins[:-1] + bins[1:]) / 2
    out = (mid < lo50) | (mid > hi50)
    ax.bar(mid, h / R / width, width=width, color=np.where(out, RED, BLUE), alpha=0.65)
    g = np.linspace(-2.4, 2.4, 400)
    ax.plot(g, stats.f.pdf(np.exp(g), 49, 49) * np.exp(g), color="black", lw=1.8)
    ax.set_xticks(np.log(ticks), labels)
    ax.set_xlim(-2.4, 2.4)
    ax.set_title(f"{name}   첨도 {beta2:g}" if beta2 < 100 else f"{name}   첨도 113.9", fontsize=13)
    ax.set_xlabel("$S_1^2/S_2^2$  ($n=50$, 로그 축)")

    ax = axes[1, j]
    ax.axhline(0.05, color="black", lw=1.2, ls="--")
    if beta2 > 5:
        ax.axhline(limit, color=GRAY, lw=1.2, ls=":")
    ax.plot(range(3), error, "o-", color=RED, lw=2, ms=7)
    for i, e in enumerate(error):
        ax.annotate(f"{e:.3f}", (i, e), textcoords="offset points",
                    xytext=(0, -17 if name != "정규" else 9),
                    ha="center", fontsize=10)
    if beta2 > 5:
        ax.text(2.4, limit + 0.03, f"극한 {limit:.3f}", ha="right", color=GRAY, fontsize=10.5)
    ax.set_xticks(range(3), [str(n) for n in sizes])
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(-0.13, 0.9)
    ax.set_xlabel("표본크기 $n$")

axes[0, 0].set_ylabel("밀도")
axes[1, 0].set_ylabel("5% 검정의 실제 오류율")
axes[0, 1].text(0.42, 1.55, "검은 곡선:\nF 분포의 예측", fontsize=10.5)
axes[0, 3].text(0.75, 1.0, "빨간 막대:\nF 검정이\n기각하는 곳", color=RED, fontsize=10.5)
axes[1, 1].text(0.0, 0.075, "약속한 5%", fontsize=10.5)
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "var_ratio_populations.png", dpi=150)
