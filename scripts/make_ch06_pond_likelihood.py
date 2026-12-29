"""6.1절 「가능도와 최대가능도추정」의 첫 그림.

같은 초기하확률 P(m | N) 을 두 방향으로 읽는다. 표지 50 마리, 재포획 40 마리다.
  왼쪽   N = 200 을 고정하고 m 을 움직인다 — 확률. 막대를 다 더하면 1 이다.
  오른쪽 m = 10 을 고정하고 N 을 움직인다 — 가능도. 다 더해도 1 이 아니다.

만드는 파일: docs/ch06/mle/img/pond_probability_vs_likelihood.png
"""
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/mle/img/pond_probability_vs_likelihood.png"
INK, BLUE, PALE, RED = "#37474F", "#1565C0", "#90CAF9", "#D32F2F"
M, n = 50, 40


def prob(m, N):
    return comb(M, m) * comb(N - M, n - m) / comb(N, n) if N >= M + n - m else 0.0


fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 4.3), sharey=True)
top = prob(10, 200)

ms = range(0, 23)
a.bar(ms, [prob(m, 200) for m in ms], color=[RED if m == 10 else PALE for m in ms], width=0.8)
a.set_title("확률: 연못을 $N = 200$ 마리로 고정한다", fontsize=13, color=INK, pad=10)
a.set_xlabel("다시 잡은 40마리 가운데 표지가 있는 수 $m$", fontsize=11.5)
a.set_ylabel("$P(m \\mid N)$", fontsize=11.5)

Ns = range(80, 601)
b.plot(Ns, [prob(10, N) for N in Ns], "o", ms=2.4, color=BLUE)
b.plot([200], [top], "o", ms=9, color=RED, zorder=5)
b.annotate("$N = 200$", xy=(200, top), xytext=(212, top * 1.07), fontsize=12, color=RED, va="center")
b.set_title("가능도: 본 자료를 $m = 10$ 으로 고정한다", fontsize=13, color=INK, pad=10)
b.set_xlabel("연못의 물고기 수 $N$", fontsize=11.5)

for ax in (a, b):
    ax.axhline(top, color=RED, lw=0.9, ls=":")
    ax.set_ylim(0, top * 1.15)
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(OUT, dpi=170, facecolor="white", bbox_inches="tight")
print("saved", OUT)
for N in (100, 200, 400):
    print(N, f"{prob(10, N):.6f}")
print("왼쪽 합", sum(prob(m, 200) for m in range(0, 41)))
print("오른쪽 합 (80~600)", sum(prob(10, N) for N in Ns), "(80~20000)", sum(prob(10, N) for N in range(80, 20001)))
