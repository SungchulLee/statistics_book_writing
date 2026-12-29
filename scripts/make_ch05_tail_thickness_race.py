r"""꼬리만 바꾼 한 실험 — 네 추정량의 95% 폭.

가로축은 모집단(정규, 자유도 10·5·3·2 인 t, 코시), 세로축은 n = 100 인 표본에서
낸 추정값의 95% 가 참값 0 에서 드는 폭. 평균의 선은 t(2) 앞에서 그림 밖으로 나간다. 쪽의 코드와 같은 시드·같은
차례로 뽑으므로 값이 쪽의 표와 같다.

만드는 파일: docs/ch05/non_normal/img/tail_thickness_race.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/non_normal/img/"
rng = np.random.default_rng(0)
n, R = 100, 50_000
pops = [("정규", None), ("t(10)", 10), ("t(5)", 5), ("t(3)", 3), ("t(2)", 2), ("코시", 1)]

rows = []
for _, df in pops:
    X = rng.standard_normal((R, n)) if df is None else rng.standard_t(df, (R, n))
    X.sort(axis=1)
    est = [X.mean(axis=1), X[:, 10:90].mean(axis=1),
           X[:, 20:80].mean(axis=1), np.median(X, axis=1)]
    rows.append([np.quantile(np.abs(e), 0.95) for e in est])
W = np.array(rows)
print(W.round(3))

fig, ax = plt.subplots(figsize=(9.6, 5.2))
styles = [("평균", "#C44E52", "o", 0), ("10% 절사평균", "#4C78A8", "s", 0),
          ("20% 절사평균", "#59A14F", "^", 0.004), ("중앙값", "#8C6BB1", "D", -0.004)]
for j, (name, color, marker, dy) in enumerate(styles):
    ax.plot(range(6), W[:, j], marker=marker, color=color, lw=2.2, ms=7)
    if j:
        ax.text(5.1, W[-1, j] + dy, name, color=color, fontsize=12.5, va="center")
ax.text(3.72, 0.47, f"평균 ↑\nt(2) {W[4, 0]:.3f}\n코시 {W[5, 0]:.1f}", color="#C44E52",
        fontsize=12.5, va="center")
ax.set_ylim(0.17, 0.5)
ax.set_xticks(range(6), [p[0] for p in pops], fontsize=12)
ax.set_xlim(-0.3, 6.25)
ax.set_xlabel("모집단 (오른쪽으로 갈수록 꼬리가 두껍다)", fontsize=12)
ax.set_ylabel("추정값의 95%가 드는 폭", fontsize=12)
ax.grid(axis="y", color="#dddddd", lw=0.7)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "tail_thickness_race.png", dpi=160, facecolor="white")
