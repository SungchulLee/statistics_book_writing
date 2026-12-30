"""5.3절 「평균의 표집분포」의 제너 카드 상자 — 다섯 가지 기호.

동그라미, 십자, 물결, 네모, 별. 카드 한 벌은 기호마다 다섯 장씩 스물다섯 장이다.

만드는 파일: docs/ch05/applications/img/zener.png
실행:  python3 scripts/make_ch05_zener.py   (저장소 최상위에서)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

INK = "#263238"
fig, ax = plt.subplots(figsize=(8.6, 2.7))
style = dict(fill=False, ec=INK, lw=4)
for i in range(5):
    cx = i * 2.2
    ax.add_patch(FancyBboxPatch((cx - 0.85, -1.25), 1.7, 2.5, fc="white", ec="#90A4AE", lw=1.6,
                                boxstyle="round,pad=0,rounding_size=0.18"))
ax.add_patch(Circle((0, 0), 0.5, **style))
ax.plot([1.7, 2.7], [0, 0], color=INK, lw=4)
ax.plot([2.2, 2.2], [-0.5, 0.5], color=INK, lw=4)
t = np.linspace(-0.55, 0.55, 200)
for k in (-0.3, 0, 0.3):
    ax.plot(4.4 + k + 0.08 * np.sin(t * 2 * np.pi / 0.55), t, color=INK, lw=4)
ax.add_patch(Rectangle((6.6 - 0.45, -0.45), 0.9, 0.9, **style))
r = np.where(np.arange(10) % 2 == 0, 0.62, 0.25)
a = np.pi / 2 + np.arange(10) * np.pi / 5
ax.add_patch(Polygon(np.c_[8.8 + r * np.cos(a), r * np.sin(a)], closed=True, joinstyle="miter", **style))
ax.set_xlim(-1.1, 9.9); ax.set_ylim(-1.4, 1.4)
ax.set_aspect("equal"); ax.axis("off")
fig.savefig("docs/ch05/applications/img/zener.png", dpi=150, bbox_inches="tight")
