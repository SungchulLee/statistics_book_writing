"""6.2절 「적률법」의 상자 「게 천 마리와 9차 방정식」 그림.

자료와 두 답은 Pearson (1894), Phil. Trans. A 185, 85-89쪽에 인쇄된 값이다.
한 칸은 몸길이의 0.004 이고 첫 칸은 0.580-0.583 이다.

만드는 파일: docs/ch06/estimation_methods/img/pearson_crabs_two_answers.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/estimation_methods/img/pearson_crabs_two_answers.png"
INK, BLUE, ORANGE, PALE = "#37474F", "#1565C0", "#E65100", "#CFD8DC"

count = np.array([1, 3, 5, 2, 7, 10, 13, 19, 20, 25, 40, 31, 60, 62, 54, 74, 84, 86, 96,
                  85, 75, 47, 43, 24, 19, 9, 5, 0, 1])
assert count.sum() == 1000
unit = np.arange(1, 30)
mean = (count * unit).sum() / 1000          # 16.799


def scale(u):                               # 칸 번호를 몸길이에 대한 비로
    return 0.5775 + 0.004 * u


# (마릿수, 전체 평균에서 떨어진 거리, 표준편차) — 단위는 칸
answers = [("첫째 답", [(414.5, -3.517, 4.4685), (585.5, 2.490, 3.1154)]),
           ("둘째 답", [(532.8, -2.428, 4.7702), (467.2, 2.769, 2.878)])]

u = np.linspace(-1, 31, 600)
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), sharey=True)
for ax, (name, parts) in zip(axes, answers):
    ax.bar(scale(unit), count, width=0.0037, color=PALE)
    total = np.zeros_like(u)
    for (c, b, s), color in zip(parts, (ORANGE, BLUE)):
        y = c / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((u - mean - b) / s) ** 2)
        total += y
        ax.plot(scale(u), y, color=color, lw=2.2)
    ax.plot(scale(u), total, color=INK, lw=2.4, ls="--")
    ax.text(0.598, 42, f"{parts[0][0] / 10:.1f}%", color=ORANGE, fontsize=15, ha="center")
    ax.text(0.684, 60, f"{parts[1][0] / 10:.1f}%", color=BLUE, fontsize=15, ha="center")
    ax.set_title(name, fontsize=14, color=INK, pad=10)
    ax.set_xlabel("이마너비 ÷ 몸길이", fontsize=12)
    ax.set_xlim(0.575, 0.702)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("게의 수(마리)", fontsize=12)
axes[0].text(0.669, 90, "점선: 두 곡선의 합", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(OUT, dpi=130)
