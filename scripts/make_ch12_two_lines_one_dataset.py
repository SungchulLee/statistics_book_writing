"""12.2절 최소제곱 추정의 들머리 — 같은 점 여섯 개, 다른 직선 둘.

공부 시간과 점수 여섯 쌍(지어낸 자료)에
  민서: 세로 오차의 제곱을 더한 값이 가장 작은 직선  → 47 + 6x
  준호: 세로 오차의 절댓값을 더한 값이 가장 작은 직선 → 42 + 8x
를 긋고, 7시간 공부한 학생의 예측이 89 점과 98 점으로 갈리는 것을 보인다.
"""

import itertools

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np

OUT = "docs/ch12/estimation_inference/img/"
INK, C_SQ, C_ABS = "#37474f", "#1565c0", "#e65100"

x = np.array([1., 2, 3, 4, 5, 6])
y = np.array([50., 61, 63, 74, 84, 76])

b_sq, a_sq = np.polyfit(x, y, 1)

# 절댓값 합을 가장 작게 하는 직선 가운데 하나는 반드시 두 점을 지난다. 열다섯 쌍을 모두 본다
cand = []
for i, j in itertools.combinations(range(len(x)), 2):
    b = (y[j] - y[i]) / (x[j] - x[i])
    a = y[i] - b * x[i]
    cand.append((np.abs(y - a - b * x).sum(), a, b))
cand.sort()
_, a_abs, b_abs = cand[0]

for name, a, b in (("제곱", a_sq, b_sq), ("절댓값", a_abs, b_abs)):
    e = y - a - b * x
    print(f"{name}: {a:.4f} + {b:.4f} x   제곱합 {(e**2).sum():.1f}   "
          f"절댓값 합 {np.abs(e).sum():.1f}   x=7 예측 {a + 7*b:.1f}")
print(f"절댓값 합의 둘째 후보 {cand[1][0]:.2f} (첫째 {cand[0][0]:.2f} — 직선이 하나로 정해진다)")

fig, ax = plt.subplots(figsize=(8.6, 5.0))
xs = np.array([0.6, 7.0])
ax.plot(xs, a_sq + b_sq * xs, "-", color=C_SQ, lw=2.6, zorder=3)
ax.plot(xs, a_abs + b_abs * xs, "--", color=C_ABS, lw=2.6, zorder=3)
ax.scatter(x, y, s=85, color=INK, zorder=5)
ax.axvline(7, color="#90a4ae", lw=1.2, ls=":", zorder=1)
for a, b, c, who in ((a_sq, b_sq, C_SQ, "민서"), (a_abs, b_abs, C_ABS, "준호")):
    p = a + 7 * b
    ax.scatter([7], [p], s=110, facecolor="white", edgecolor=c, lw=2.4, zorder=6)
    ax.text(7.16, p, f"{who} {p:.0f}점", color=c, fontsize=14, va="center")
ax.set_xlim(0.4, 8.2)
ax.set_ylim(44, 104)
ax.set_xticks(range(1, 8))
ax.set_xlabel("공부 시간", fontsize=12, color=INK)
ax.set_ylabel("점수", fontsize=12, color=INK)
ax.set_title("같은 점 여섯 개, 다른 직선 둘", fontsize=15, color=INK, pad=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(alpha=0.22)
path = OUT + "two_lines_one_dataset.png"
fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
print("saved", path)
