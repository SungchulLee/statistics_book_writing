"""12.2절 「그림으로 보는 통계학 1」 — 1801 년 세레스가 하늘에서 지나간 길.

피아치가 지켜본 41 일(1월 1일~2월 11일)은 길의 첫머리에서 황경으로 3 도 남짓이고,
폰 자흐가 다시 찾은 12월 7일의 자리는 거기서 100 도 넘게 떨어져 있다.

좌표는 NASA JPL Horizons 가 계산한 지구 중심 황경·황위(도)를 열흘 간격으로
옮긴 것이다(대상 1 Ceres, 20:00 UT).
"""

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np

OUT = "docs/ch12/estimation_inference/img/"
INK, RED, BLUE, MUTED = "#37474f", "#c62828", "#1565c0", "#90a4ae"

PATH = [
    ("1801-Jan-01", 53.384, -3.111),
    ("1801-Jan-11", 53.141, -2.412),
    ("1801-Jan-21", 53.579, -1.764),
    ("1801-Jan-31", 54.648, -1.175),
    ("1801-Feb-10", 56.273, -0.643),
    ("1801-Feb-11", 56.464, -0.593),
    ("1801-Feb-20", 58.386, -0.163),
    ("1801-Mar-02", 60.912, 0.272),
    ("1801-Mar-12", 63.786, 0.667),
    ("1801-Mar-22", 66.956, 1.030),
    ("1801-Apr-01", 70.370, 1.365),
    ("1801-Apr-11", 73.990, 1.680),
    ("1801-Apr-21", 77.783, 1.976),
    ("1801-May-01", 81.719, 2.260),
    ("1801-May-11", 85.775, 2.533),
    ("1801-May-21", 89.933, 2.798),
    ("1801-May-31", 94.172, 3.059),
    ("1801-Jun-10", 98.481, 3.317),
    ("1801-Jun-20", 102.847, 3.575),
    ("1801-Jun-30", 107.256, 3.835),
    ("1801-Jul-10", 111.701, 4.098),
    ("1801-Jul-20", 116.169, 4.366),
    ("1801-Jul-30", 120.651, 4.642),
    ("1801-Aug-09", 125.139, 4.928),
    ("1801-Aug-19", 129.621, 5.225),
    ("1801-Aug-29", 134.085, 5.537),
    ("1801-Sep-08", 138.522, 5.865),
    ("1801-Sep-18", 142.914, 6.214),
    ("1801-Sep-28", 147.245, 6.586),
    ("1801-Oct-08", 151.500, 6.984),
    ("1801-Oct-18", 155.653, 7.414),
    ("1801-Oct-28", 159.679, 7.880),
    ("1801-Nov-07", 163.550, 8.386),
    ("1801-Nov-17", 167.224, 8.938),
    ("1801-Nov-27", 170.663, 9.541),
    ("1801-Dec-07", 173.813, 10.201),
    ("1801-Dec-17", 176.613, 10.921),
    ("1801-Dec-27", 178.997, 11.701),
    ("1801-Dec-31", 179.817, 12.029),
]
day = [p[0] for p in PATH]
lon = np.array([p[1] for p in PATH])
lat = np.array([p[2] for p in PATH])
i_last, i_found = day.index("1801-Feb-11"), day.index("1801-Dec-07")

fig, ax = plt.subplots(figsize=(11.0, 4.6))
ax.plot(lon[i_last:i_found + 1], lat[i_last:i_found + 1], "--", color=MUTED, lw=2.0, zorder=2)
ax.plot(lon[:i_last + 1], lat[:i_last + 1], "-", color=RED, lw=5.5,
        solid_capstyle="round", zorder=4)
ax.scatter([lon[i_found]], [lat[i_found]], s=260, marker="*", color=BLUE, zorder=5)
ax.annotate("피아치가 본 41일\n1월 1일 ~ 2월 11일, 황경으로 약 3도", xy=(lon[i_last], lat[i_last]),
            xytext=(62, -3.1), color=RED, fontsize=12.5, va="center",
            arrowprops=dict(arrowstyle="-", color=RED, lw=1.0))
ax.annotate("12월 7일\n폰 자흐가 다시 찾은 곳", xy=(lon[i_found], lat[i_found]),
            xytext=(150, 11.2), color=BLUE, fontsize=12.5, va="center", ha="center")
ax.text(118, 2.6, "아무도 보지 못한 열 달", color="#607d8b", fontsize=12.5)
ax.set_xlim(48, 186)
ax.set_ylim(-4.8, 13.2)
ax.set_xlabel("황경 (도)", fontsize=11.5, color=INK)
ax.set_ylabel("황위 (도)", fontsize=11.5, color=INK)
ax.set_title("1801년, 세레스가 하늘에서 지나간 길", fontsize=15, color=INK, pad=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(alpha=0.22)
path = OUT + "ceres_path_1801.png"
fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
print("saved", path)
