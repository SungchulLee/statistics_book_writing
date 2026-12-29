"""6.1절 「최대가능도를 수치로 구하기」 — 봉우리가 둘인 지형과 세 출발점.

왼쪽: 두 평균의 평면에 그린 로그가능도와 뉴턴-랩슨의 경로. 출발점만 다르다.
오른쪽: 같은 출발점 (1, 3) 에서 기울기 상승과 뉴턴-랩슨이 남긴 오차.
자료와 함수는 쪽의 코드와 같다.

만드는 파일: docs/ch06/mle/img/two_peaks_climb.png
실행: python3 scripts/make_ch06_two_peaks_climb.py   (저장소 최상위에서)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/mle/img/"
BLUE, RED, GREEN = "#4C78A8", "#C44E52", "#2E8B57"

rng = np.random.default_rng(42)
n = 200
z = rng.binomial(1, 0.4, n)
x = np.where(z, rng.normal(0, 1, n), rng.normal(4, 1, n))


def pieces(t):
    a = np.log(0.4) - (x - t[0]) ** 2 / 2
    b = np.log(0.6) - (x - t[1]) ** 2 / 2
    s = np.logaddexp(a, b)
    return s - np.log(2 * np.pi) / 2, np.exp(a - s)


def loglik(t):
    return pieces(t)[0].sum()


def grad(t):
    r = pieces(t)[1]
    return np.array([(r * (x - t[0])).sum(), ((1 - r) * (x - t[1])).sum()])


def hess(t):
    r, u, v = pieces(t)[1], x - t[0], x - t[1]
    c = r * (1 - r)
    off = -(c * u * v).sum()
    return np.array([[(c * u * u - r).sum(), off], [off, (c * v * v - (1 - r)).sum()]])


def run(t, step, steps):
    path = [np.array(t, float)]
    for _ in range(steps):
        path.append(path[-1] + step(path[-1]))
    return np.array(path)


newton = lambda t: -np.linalg.solve(hess(t), grad(t))
climb = lambda t: grad(t) / n

g = np.linspace(-1.5, 5.8, 150)
Z = np.array([[loglik((a, b)) for a in g] for b in g])
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
levels = [-1100, -900, -750, -650, -600, -550, -500, -460, -435, -421, -412, -405]
ax.contourf(g, g, Z, levels=levels + [-402], cmap="Greys", alpha=0.45, extend="min")
ax.contour(g, g, Z, levels=levels, colors="#999999", linewidths=0.7, linestyles="solid")
for start, c in (((1, 3), BLUE), ((3, 1), RED), ((2, 2), GREEN)):
    p = run(start, newton, 8)
    ax.plot(*p.T, "-o", color=c, lw=2, ms=5)
    ax.plot(*p[0], "s", color=c, ms=10)
    ax.plot(*p[-1], "*", color=c, ms=20, mec="white")
    print(start, p[-1].round(4), round(loglik(p[-1]), 3))
box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
ax.text(0.17, 4.75, "높은 봉우리\n로그가능도 -402.8", color=BLUE, ha="center", fontsize=12, bbox=box)
ax.text(4.0, -0.75, "낮은 봉우리\n로그가능도 -420.2", color=RED, ha="center", fontsize=12, bbox=box)
ax.text(2.75, 2.55, "안장점\n로그가능도 -614.4", color=GREEN, va="center", fontsize=12, bbox=box)
ax.set_xlabel("첫째 기계의 평균 a")
ax.set_ylabel("둘째 기계의 평균 b")
ax.set_title("출발점(네모)만 바꾼 뉴턴–랩슨", fontsize=13)
ax.set_aspect("equal")

ax = axes[1]
top = run((1, 3), newton, 20)[-1]
for name, step, k, c in (("기울기 상승", climb, 40, "#E08A2E"), ("뉴턴–랩슨", newton, 4, BLUE)):
    e = np.abs(run((1, 3), step, k) - top).max(axis=1)
    ax.plot(range(k + 1), np.log10(e), "-o", color=c, ms=4, lw=2)
    print(name, e[:6])
ax.text(22, -2.4, "기울기 상승", color="#E08A2E", fontsize=13)
ax.text(5.2, -8.6, "뉴턴–랩슨", color=BLUE, fontsize=13)
ax.set_xlabel("스텝 수")
ax.set_ylabel("봉우리까지 남은 거리 (10 의 몇 제곱)")
ax.set_title("출발점 (1, 3) 에서 방법만 바꾸면", fontsize=13)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT + "two_peaks_climb.png", dpi=150)
