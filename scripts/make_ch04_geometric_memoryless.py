"""4.1절 기하분포 — 세 번 실패한 사람과 방금 온 사람의 앞날은 같다.

왼쪽은 방금 온 사람의 Geo(0.3), 오른쪽은 이미 세 번 실패한 사람의 조건부 분포.
앞의 세 칸을 지우고 남은 막대를 0.343 으로 나누면 왼쪽과 높이가 똑같다.
"""
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

OUT = "docs/ch04/discrete_distributions/img/"
p, s, K = 0.3, 3, 10
k = np.arange(1, K + 1)
pmf = (1 - p) ** (k - 1) * p

fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.0), sharey=True)
a.bar(k, pmf, color="tab:blue", alpha=0.85)
a.set_title("방금 온 사람", fontsize=13)
a.set_xlabel("지금부터 몇 번째에 처음 성공하는가", fontsize=11)
a.set_ylabel("확률", fontsize=11)
a.set_xticks(k)

b.axvspan(0.4, s + 0.5, color="0.9")
b.text((0.4 + s + 0.5) / 2, 0.15, "이미 실패한\n세 번", ha="center",
       va="center", fontsize=12, color="0.35")
b.bar(k + s, pmf, color="tab:orange", alpha=0.9)
b.set_title("세 번 실패한 사람", fontsize=13)
b.set_xlabel("처음부터 세어 몇 번째에 처음 성공하는가", fontsize=11)
b.set_xticks(np.arange(1, K + s + 1))
b.set_xlim(0.4, K + s + 0.6)
for ax, off in ((a, 0), (b, s)):
    for i in range(4):
        ax.text(k[i] + off, pmf[i] + 0.006, f"{pmf[i]:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, 0.34)
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "geometric_memoryless.png", dpi=150)
