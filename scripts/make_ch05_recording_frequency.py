r"""기간을 열 해로 묶어 두고 적는 횟수만 바꾼다 — 평균은 그대로, 변동성만 좋아진다.

왼쪽은 한 번 산 열 해의 누적 로그수익률을 날마다 적은 것과 해마다 적은 것.
평균 추정값은 처음과 끝을 이은 직선의 기울기라, 가운데를 얼마나 촘촘히 적든
같다. 오른쪽은 적는 횟수에 따른 두 추정량의 표준오차(식으로 계산한 값).
난수와 시드는 쪽의 코드와 같고, 왼쪽 경로는 그 코드의 첫 열 해다.

만드는 파일: docs/ch06/quality/img/recording_frequency.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/quality/img/"
BLUE, RED, GRAY = "#4C78A8", "#C44E52", "#888888"
mu, sigma, T, days = 0.06, 0.20, 10, 252

rng = np.random.default_rng(0)
r = rng.normal(mu / days, sigma / np.sqrt(days), T * days)
path = 100 * np.r_[0, np.cumsum(r)]
t = np.arange(T * days + 1) / days

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
a.plot(t, path, color=GRAY, lw=0.8, alpha=0.8, label="날마다 적은 기록 (2520개)")
a.plot(t[::days], path[::days], "o-", color=BLUE, lw=1.6, ms=6,
       label="해마다 적은 기록 (10개)")
a.plot([0, T], [0, path[-1]], "--", color=RED, lw=2,
       label=f"처음과 끝을 이은 직선 — 기울기 연 {path[-1] / T:.2f}%")
a.set_xlabel("햇수")
a.set_ylabel("누적 수익률 (%)")
a.set_title("평균 추정값은 처음과 끝만 본다")
a.legend(frameon=False, loc="upper left", fontsize=10)
a.set_ylim(top=max(path) * 1.35)

k = np.array([1, 4, 12, 50.4, 252])
n = k * T
c4 = np.sqrt(2 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
b.plot(k, np.full(len(k), 100 * sigma / np.sqrt(T)), "o-", color=RED, lw=2)
b.plot(k, 100 * sigma * np.sqrt(1 - c4**2), "o-", color=BLUE, lw=2)
b.text(8, 6.65, "평균 추정값", color=RED, fontsize=12)
b.text(8, 2.1, "변동성 추정값", color=BLUE, fontsize=12)
b.set_xscale("log")
b.set_xticks([1, 4, 12, 50.4, 252], ["해마다", "분기마다", "달마다", "주마다", "날마다"])
b.minorticks_off()
b.set_ylim(0, 8)
b.set_ylabel("표준오차 (%p)")
b.set_title("열 해를 묶어 두고 적는 횟수만 늘리면")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "recording_frequency.png", dpi=150)
