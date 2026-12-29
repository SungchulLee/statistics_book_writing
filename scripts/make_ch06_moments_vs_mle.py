"""6.2절 「적률법」 — 두 그림.

moments_bus_wait.png       버스를 기다린 시간 다섯 개와 적률법이 추정한 배차 간격 8 분
moments_vs_mle_shape.png   감마분포의 형상모수만 바꿀 때 적률법에 필요한 표본의 배수
                           (곡선은 식, 점은 쪽의 코드가 찍은 모의실험 값)

실행: python3 scripts/make_ch06_moments_vs_mle.py   (저장소 최상위에서)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import digamma, polygamma

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/estimation_methods/img/"
BLUE, RED, GRAY = "#4C78A8", "#C44E52", "#888888"

# ── 버스 ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9.5, 2.7))
ax.axvspan(0, 8, ymin=0.12, ymax=0.62, color=BLUE, alpha=0.18, lw=0)
ax.text(5.6, 0.62, "적률법: 배차 간격은 8분", color=BLUE, fontsize=12.5, ha="center", va="bottom")
ax.plot([1, 2, 3], [0.3] * 3, "o", color="#333333", ms=11)
ax.plot([2], [0.47], "o", color="#333333", ms=11)
ax.plot([12], [0.3], "o", color=RED, ms=13)
ax.annotate("그런데 이날은 12분을 기다렸다", (12, 0.33), xytext=(11.6, 0.72), color=RED,
            fontsize=12.5, ha="center", arrowprops=dict(arrowstyle="->", color=RED))
ax.plot([4, 4], [0.1, 0.52], color=GRAY, ls="--", lw=1.4)
ax.text(4.12, 0.17, "평균 4분", color="#555555", fontsize=11.5)
ax.set_xlim(0, 14)
ax.set_ylim(0, 0.9)
ax.set_yticks([])
ax.set_xticks(range(0, 15, 2))
ax.set_xlabel("기다린 시간 (분)")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "moments_bus_wait.png", dpi=160, facecolor="white")

# ── 형상모수 ─────────────────────────────────────────
shape = np.array([0.5, 1, 3, 10, 30])
a = np.logspace(np.log10(0.35), np.log10(45), 400)
cost = lambda a: 2 * (a + 1) * (a * polygamma(1, a) - 1)

rng = np.random.default_rng(6)
pts = []
for al in shape:
    x = rng.gamma(al, 1.0, size=(10_000, 200))
    m = x.mean(axis=1)
    mom = m**2 / x.var(axis=1)
    s = np.log(m) - np.log(x).mean(axis=1)
    mle = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    for _ in range(5):
        mle -= (np.log(mle) - digamma(mle) - s) / (1 / mle - polygamma(1, mle))
    pts.append(np.mean((mom - al) ** 2) / np.mean((mle - al) ** 2))
print(np.round(pts, 3), np.round(cost(shape), 3))

fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.plot(a, cost(a), color=BLUE, lw=2.6, label="식으로 구한 값 (표본이 클 때)")
ax.plot(shape, pts, "o", color=RED, ms=9, label="모의실험 (표본크기 200)")
ax.axhline(1, color=GRAY, ls="--", lw=1.4)
ax.text(0.37, 1.06, "최대가능도", color="#555555", fontsize=11.5)
for x0, y0 in zip(shape, pts):
    ax.annotate(f"{cost(x0):.2f}배", (x0, y0), xytext=(14, 7), textcoords="offset points",
                fontsize=12, color="#333333")
ax.set_xscale("log")
ax.set_xticks(shape)
ax.set_xticklabels([f"{v:g}" for v in shape])
ax.minorticks_off()
ax.set_ylim(0.8, 5.2)
ax.set_xlabel("감마분포의 형상모수 α")
ax.set_ylabel("같은 정밀도에 필요한 표본의 배수")
ax.legend(frameon=False, fontsize=11.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "moments_vs_mle_shape.png", dpi=160, facecolor="white")
