r"""5.1절 「확률변수로서의 통계량」 — 가능한 표본 열 개와 두 통계량의 표집분포.

다섯 점수 60, 65, 70, 75, 90 에서 둘을 뽑는 열 가지를 블록으로 쌓는다.
왼쪽은 평균, 오른쪽은 최댓값. 같은 표본인데 통계량이 바뀌면 분포가 바뀐다.

만드는 파일:  docs/ch05/foundations/img/ten_samples_two_statistics.png
실행:  python3 scripts/make_ch05_ten_samples.py   (저장소 최상위에서)
"""
from collections import defaultdict
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/foundations/img/"
SCORES = [60, 65, 70, 75, 90]
MU = sum(SCORES) / 5
W = 2.3

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True, constrained_layout=True)
panels = [(lambda s: sum(s) / 2, "두 점수의 평균", "#1565c0", "#dbeafb"),
          (max, "두 점수 가운데 큰 값", "#c2410c", "#fde6d8")]
for ax, (T, title, edge, face) in zip(axes, panels):
    stack = defaultdict(int)
    for s in combinations(SCORES, 2):
        v = T(s)
        hit = s == (65, 75)                      # 개요에서 뽑힌 표본
        ax.add_patch(Rectangle((v - W / 2, stack[v]), W, 1, facecolor=edge if hit else face,
                               edgecolor=edge, linewidth=1.3))
        ax.text(v, stack[v] + 0.5, f"{s[0]}\n{s[1]}", ha="center", va="center",
                fontsize=10.5, color="white" if hit else "#263238")
        stack[v] += 1
    ax.axvline(MU, color="#c62828", linestyle="--", linewidth=1.5, zorder=0)
    ax.text(MU + 0.5, 4.45, "모평균 72", color="#c62828", fontsize=11, va="center")
    ax.set_title(title, fontsize=14, color=edge)
    ax.set_xlim(58, 93)
    ax.set_ylim(0, 4.8)
    ax.set_xticks(range(60, 95, 5))
    ax.set_yticks(range(5))
    ax.set_yticklabels(["0", "1/10", "2/10", "3/10", "4/10"])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("확률")
fig.supxlabel("진한 블록은 처음에 뽑힌 65점과 75점이다", fontsize=11)
fig.savefig(OUT + "ten_samples_two_statistics.png", dpi=170)
