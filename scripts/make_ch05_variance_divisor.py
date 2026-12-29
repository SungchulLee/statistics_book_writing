"""5.5절 「분산의 추정」 — 편차제곱합을 어떤 수로 나눌 것인가 (n = 8).

왼쪽: 추정값의 평균은 모집단이 무엇이든 sigma^2 (n-1)/d 이다. 1 을 지나는 자리는 d = 7 하나다.
오른쪽: 평균제곱오차가 가장 작은 d 는 모집단의 첨도에 따라 옮겨 다닌다
        (균등 7.95, 정규 9, 지수 14.25). 모두 식으로 그린 곡선이다.

만드는 파일: docs/ch05/variance/img/variance_divisor.png
실행: python3 scripts/make_ch05_variance_divisor.py   (저장소 최상위에서)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/variance/img/"
BLUE, RED, GRAY, GREEN = "#4C78A8", "#C44E52", "#888888", "#54A24B"
n = 8
d = np.linspace(5, 18, 600)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

ax = axes[0]
ax.plot(d, (n - 1) / d, color="#333333", lw=2.4)
ax.axhline(1, color=GRAY, lw=1.2, ls="--")
for k, c in ((7, RED), (8, GRAY), (9, GRAY)):
    ax.plot([k], [(n - 1) / k], "o", color=c, ms=9, zorder=5)
ax.annotate("7 로 나누면 꼭 맞는다", (7, 1), xytext=(8.3, 1.2), color=RED, fontsize=12,
            arrowprops=dict(arrowstyle="->", color=RED))
ax.annotate("8 로 나누면 0.875배", (8, 7 / 8), xytext=(9.8, 0.905), fontsize=11.5,
            arrowprops=dict(arrowstyle="->", color=GRAY))
ax.annotate("9 로 나누면 0.778배", (9, 7 / 9), xytext=(11.2, 0.795), fontsize=11.5,
            arrowprops=dict(arrowstyle="->", color=GRAY))
ax.set_ylabel("추정값의 평균 ÷ 참 분산")
ax.set_title("평균은 세 모집단이 한 곡선이다", fontsize=13)
ax.set_ylim(0.3, 1.45)

ax = axes[1]
for name, g2, c, dx, dy in (("지수", 6.0, RED, 0, 0.05), ("정규", 0.0, BLUE, 0.6, 0.09),
                            ("균등", -1.2, GREEN, 0.7, -0.06)):
    V = g2 / n + 2 / (n - 1)
    a = (n - 1) / d
    ax.plot(d, a**2 * V + (a - 1) ** 2, color=c, lw=2.4)
    best = (n - 1) * (1 + V)
    ax.plot([best], [V / (1 + V)], "o", color=c, ms=9, zorder=5)
    ax.annotate(f"{name}: {best:.4g}", (best, V / (1 + V)), xytext=(best + dx, V / (1 + V) + dy),
                color=c, fontsize=12, ha="center", va="center")
    print(name, "best d", best, "MSE", V / (1 + V), "at 7,8,9",
          [round((7 / k) ** 2 * V + (7 / k - 1) ** 2, 4) for k in (7, 8, 9)])
ax.axvline(7, color=GRAY, lw=1.2, ls="--")
ax.text(7.12, 1.28, "$n-1 = 7$", color=GRAY, fontsize=11)
ax.set_ylabel("평균제곱오차 ÷ 참 분산의 제곱")
ax.set_title("평균제곱오차가 가장 작은 자리는 모집단마다 다르다", fontsize=13)
ax.set_ylim(0, 1.4)

for ax in axes:
    ax.set_xlabel("나누는 수 d")
    ax.set_xticks(range(5, 19))
    ax.set_xlim(5, 18)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "variance_divisor.png", dpi=150)
