r"""5.1절 「모집단분포, 표본분포, 표집분포」의 그림 둘.

  three_distributions.png   세 분포를 위아래로 놓고 표본크기 100 과 400 을 견준다.
  repetitions.png           표본크기는 100 그대로 두고 되풀이한 횟수만 늘린다.

모집단은 지어낸 도시의 가구 연소득이다. 평균 5,000 만원, 표준편차 3,000 만원인
로그정규분포로 두었다. 400 가구 표본은 앞의 100 가구에 300 가구를 더한 것이다.

만드는 파일: docs/ch05/foundations/img/three_distributions.png, repetitions.png
실행:  python3 scripts/make_ch05_three_distributions.py   (저장소 최상위에서)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/foundations/img/"
BLUE, BLUE_F = "#1565C0", "#DCEBFB"
ORANGE, ORANGE_F = "#E65100", "#FFE0B2"
GREEN, GREEN_F = "#33691E", "#C5E1A5"
RED = "#D32F2F"

MU, SD = 5000.0, 3000.0
S2 = np.log(1 + (SD / MU) ** 2)
POP = stats.lognorm(s=np.sqrt(S2), scale=MU / np.sqrt(1 + (SD / MU) ** 2))

rng = np.random.default_rng(3)
households = POP.rvs(400, random_state=rng)
samples = {100: households[:100], 400: households}


def means(n, reps):
    """크기 n 인 표본을 reps 번 뽑아 평균을 모은다."""
    return np.concatenate([POP.rvs((1000, n), random_state=rng).mean(axis=1)
                           for _ in range(reps // 1000)])


xbar = {100: means(100, 20000), 400: means(400, 20000)}


def clean(a, xmax):
    a.set_xlim(0, xmax); a.set_yticks([])
    a.spines[["top", "right", "left"]].set_visible(False)
    a.axvline(MU, color=RED, lw=1.3, ls="--")


def three():
    xmax = 15000
    g = np.linspace(1, xmax, 600)
    fig, axes = plt.subplots(3, 2, figsize=(12, 7.6), sharex=True, constrained_layout=True)
    for j, n in enumerate((100, 400)):
        a = axes[0, j]
        a.plot(g, POP.pdf(g), color=BLUE, lw=2); a.fill_between(g, POP.pdf(g), color=BLUE_F)
        clean(a, xmax)
        a.set_title(f"{n}가구를 조사할 때", fontsize=15, pad=12)
        a.text(0.99, 0.72, "모집단분포\n점 하나 = 가구 하나\n표준편차 3,000", transform=a.transAxes,
               ha="right", va="center", fontsize=12.5, color=BLUE, linespacing=1.5)

        a = axes[1, j]
        x = samples[n]
        a.hist(x, bins=np.arange(0, xmax + 1, 750), density=True, color=ORANGE_F, ec=ORANGE)
        clean(a, xmax)
        a.text(0.99, 0.72, f"표본분포\n점 하나 = 가구 하나\n표준편차 {x.std(ddof=1):,.0f}",
               transform=a.transAxes, ha="right", va="center", fontsize=12.5, color=ORANGE, linespacing=1.5)

        a = axes[2, j]
        a.hist(xbar[n], bins=np.arange(3000, 7001, 75), density=True, color=GREEN_F, ec=GREEN, lw=0.6)
        clean(a, xmax)
        a.text(0.99, 0.72, f"표본평균의 표집분포\n점 하나 = {n}가구짜리 표본 하나\n표준편차 {SD/np.sqrt(n):,.0f}",
               transform=a.transAxes, ha="right", va="center", fontsize=12.5, color=GREEN, linespacing=1.5)
        a.set_xlabel("가구 연소득과 그 평균 (만원)", fontsize=12)
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.savefig(OUT + "three_distributions.png", dpi=170, facecolor="white", bbox_inches="tight")


def repetitions():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharex=True, constrained_layout=True)
    for a, k in zip(axes, (10, 200, 20000)):
        x = xbar[100][:k]
        a.hist(x, bins=np.arange(3900, 6301, 100), density=True, color=GREEN_F, ec=GREEN, lw=0.6)
        a.axvline(MU, color=RED, lw=1.3, ls="--")
        a.set_xlim(3900, 6300); a.set_yticks([])
        a.spines[["top", "right", "left"]].set_visible(False)
        a.set_title(f"표본을 {k:,}번 뽑았다\n표준편차 {x.std(ddof=1):,.0f}", fontsize=13, color=GREEN)
        a.set_xlabel("100가구의 평균 소득 (만원)", fontsize=11.5)
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.savefig(OUT + "repetitions.png", dpi=170, facecolor="white", bbox_inches="tight")


if __name__ == "__main__":
    three(); repetitions()
    for n, x in samples.items():
        print(n, f"표본평균 {x.mean():.0f}  표준편차 {x.std(ddof=1):.0f}  왜도 {stats.skew(x):.2f}  8000 초과 {np.sum(x > 8000)}")
        print("   표집분포 sd", f"{xbar[n].std():.1f}", "왜도", f"{stats.skew(xbar[n]):.2f}",
              "P(>5600)", np.mean(xbar[n] > 5600))
    for k in (10, 200, 20000):
        print(k, f"{xbar[100][:k].std(ddof=1):.0f}")
    print("모집단 왜도", POP.stats("s"), "P(X>8000)", POP.sf(8000), "중앙값", POP.median())
    for n in (100, 400):
        q = [POP.ppf(p ** (1 / n)) for p in (.25, .5, .75)]
        print("최댓값 사분위", n, np.round(q), "P(M>15000)", 1 - POP.cdf(15000) ** n)
