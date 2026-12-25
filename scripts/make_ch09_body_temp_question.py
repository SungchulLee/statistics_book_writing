"""9.2절 뮤에 대한 t 검정의 들머리 — 물음만 세우고 답은 그리지 않는다.

평균 36.8, 산포 0.46 인 사람들 속에서 37.0 은 조금도 드문 체온이 아니다.
그런데도 「평균이 37.0 이 아니다」라고 말할 수 있는가를 묻는 그림이다.
판정은 쪽의 4 절에 있는 body_temp_t 가 맡는다.
"""
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats

OUT = "docs/ch09/one_sample_tests/img/"
XBAR, S, MU0 = 36.8, 0.46, 37.0
share = stats.norm.sf((MU0 - XBAR) / S)

g = np.linspace(35.3, 38.3, 800)
d = stats.norm.pdf(g, XBAR, S)
fig, ax = plt.subplots(figsize=(9.6, 4.0))
ax.plot(g, d, color="0.3", lw=2.2)
ax.fill_between(g[g >= MU0], d[g >= MU0], color="tab:orange", alpha=0.45)
ax.axvline(XBAR, color="tab:blue", lw=2.2)
ax.axvline(MU0, color="tab:red", lw=2.2, ls="--")
ax.text(XBAR - 0.04, 0.99, "148 명의 평균 36.8", color="tab:blue", ha="right",
        va="center", fontsize=12, fontweight="bold")
ax.text(MU0 + 0.04, 0.99, "교과서의 37.0", color="tab:red", ha="left",
        va="center", fontsize=12, fontweight="bold")
ax.annotate(f"37.0 이상인 사람이\n{share:.0%} 나 된다", xy=(37.2, 0.28),
            xytext=(37.65, 0.52), fontsize=12, color="0.2",
            arrowprops=dict(arrowstyle="->", color="0.4"))
ax.set_ylim(0, 1.06)
ax.set_xlim(35.3, 38.3)
ax.set_yticks([])
ax.set_xlabel("한 사람의 체온 (℃)", fontsize=11)
ax.spines[["top", "right", "left"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "body_temp_question.png", dpi=150)
print(f"{share:.4f}")
