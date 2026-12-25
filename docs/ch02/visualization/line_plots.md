# 선그림

## 개요

지역별 매출을 점으로 찍고 점들을 선으로 이었다. 서울에서 부산으로 선이 가파르게 내려가고, 부산에서 대구로 다시 올라간다. 보기에는 그럴듯하지만, 지역의 순서를 바꾸면 오르내림도 모두 바뀐다.

**점을 선으로 이어도 되는 것은 언제인가?**

지금까지의 그림들은 자료점의 **순서**를 쓰지 않았다. 산점도(scatter plot)의 점들을 아무렇게나 섞어도 그림은 같다. 히스토그램도, 상자그림(box plot)도 마찬가지다.

**선그림**은 다르다. 점을 순서대로 잇는다. 그 "잇기" 하나가 새로운 정보를 만들어 낸다.

**선을 그을 수 있다는 것은 곧 이웃한 두 점이 서로 이어져 있다고 주장하는 것이다.** 그 주장이 맞을 때만 선그림을 써야 한다.

---

## 1. 시계열 보기

<div class="storybox" markdown>

**그림으로 보는 통계학 1.** 넓이에 이름을 붙여 둔 그림

<figure markdown>
  ![1786년의 채색 동판 도표. 가로축은 1700 년부터 1780 년까지의 해, 세로축은 1 만 파운드 단위다. 수입선과 수출선 두 곡선 사이가 칠해져 있는데, 1750 년대 중반을 경계로 왼쪽은 분홍색에 「BALANCE AGAINST」, 오른쪽은 누런색에 「BALANCE in FAVOUR of ENGLAND」 라고 적혀 있다](./img/ftc__playfair1786.png){ width=720 }
  <figcaption markdown>플레이페어 『상업·정치 도해집』($1786$)의 도판 — 「덴마크·노르웨이와 오간 수출과 수입, $1700$ 년부터 $1780$ 년까지」. 아래에 「맨 아래 줄은 해로, 오른쪽 세로줄은 $1$ 만 파운드씩 나눈 것이다」와 「법이 정한 대로 $1786$ 년 $5$ 월 $1$ 일 윌리엄 플레이페어가 펴냄」이 적혀 있다. *(Wikimedia Commons, PD-old-100)*</figcaption>
</figure>

시계열을 선으로 잇는다는 생각이 처음 인쇄된 자리가 위의 도판이다. 미적분 교과서가 아니라
무역 통계를 그린 동판화이고, 때는 $1786$ 년이다. 가로축이 **해**라서 점을 이어도 된다는
것 — 이 쪽 들머리가 말한 그 주장 — 이 여기서 처음 그림이 되었다.

읽는 법은 간단하다. 곡선이 둘 있다 — 하나는 「Line of Imports」, 다른 하나는 「Line of
Exports」. 두 선 사이가 칠해져 있는데, **어느 선이 위에 있느냐**에 따라 칠한 이름이 다르다.
수입이 위인 왼쪽 덩어리에는 분홍으로 **「BALANCE AGAINST」**(영국에 불리한 수지), 수출이
위로 올라선 $1750$ 년대 중반 뒤의 덩어리에는 누런색으로 **「BALANCE in FAVOUR of ENGLAND」**
라고 적혀 있다. 색이 바뀌는 자리가 두 선이 교차하는 자리다.

수학으로 옮기면 이렇다. 그 해의 수출에서 수입을 뺀 값을 $f(t)$ 라 하면 두 선의 **세로
간격**은 $|f(t)|$ 이고, 칠한 덩어리의 **넓이**는 $\displaystyle\int|f|$ 다. 쌓인 수지가
되려면 플레이페어가 적어 둔 **이름의 부호**를 붙여야 한다 — 누런 쪽(in FAVOUR)에 $+$,
분홍 쪽(AGAINST)에 $-$ 를 붙여 더한 것이

$$
\int_{t_0}^{t_1} f(t)\,dt
$$

다. 곧 한 해의 수지가 아니라 여러 해에 걸쳐 **쌓인 양**이고, 적분이 넓이가 아니라
**부호를 붙인 넓이**라는 말이 이것이다. 색이 바뀌는 교차점이 $f$ 의 부호가 바뀌는 자리이고,
분홍 덩어리를 부호 없이 더해 버리면 그것은 쌓인 수지가 아니라 $\displaystyle\int|f|$ 가
된다. **두 선 사이를 칠하면서 칠한 데마다 이름을 적어 넣은 것**이 플레이페어가 한 일이고,
오늘날 선그림에서도 두 선 사이를 색으로 메울 때 부호를 구별해 칠하는 방식이 그대로 쓰인다.

플레이페어가 한 일은 수를 **표에서 그림으로** 옮긴 것이다. 아래에 적힌 「오른쪽 세로줄은
$1$ 만 파운드씩」이 그 척도이고, 그 덕에 높이가 금액이 되고 넓이가 쌓인 금액이 된다. 다만
그림이 주는 것은 **방향과 크기의 느낌**이지 값이 아니다 — 어느 덩어리가 더 넓은지는 눈으로
보이지만, 얼마나 더 넓은지는 결국 재어야 한다. 아래 보기 $1$ 이 바로 그 불일치를 다룬다.
같은 기울기도 상자의 모양을 바꾸면 눈에 다르게 보인다는 것, 곧 **그림이 보여 주는 것과
자료가 말하는 것이 같지 않다**는 것이다.

_확인한 곳 — 도판의 제목(「Exports and Imports to and from DENMARK & NORWAY from 1700 to
1780.」), 두 곡선의 이름(「Line of Imports」·「Line of Exports」), 칠한 영역의 이름(「BALANCE
AGAINST」·「BALANCE in FAVOUR of ENGLAND.」), 아래의 설명(「The Bottom line is divided into Years,
the Right hand line into L10,000 each.」)과 간기(「Published as the Act directs, 1st May 1786, by
W^m Playfair」, 「Neele sculpt 352, Strand, London」)는 모두 **그림에서 직접 읽었다** · 이 도판이
윌리엄 플레이페어($1759$–$1823$)의 『The Commercial and Political Atlas』($1786$)에 실린 것이라는
것, 그 책의 긴 제목이 스스로 「**채색 동판** 도표로써」(by Means of Stained Copper-Plate Charts)
라고 밝힌다는 것, 그리고 파일의 라이선스는
[Commons 파일 쪽](https://commons.wikimedia.org/wiki/File:Playfair_TimeSeries.png)(PD-old-100)_

</div>

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 시계열 꺾은선그림과 가로세로비. 2023년 거래일 260일의 종가를 모의생성해 선그림으로 그린다. 선그림에서 읽는 것은 막대의 길이가 아니라 **기울기**인데, 기울기는 그리는 상자의 모양에 따라 눈에 달리 보인다.

**(1)** 자료의 추세 기울기를 $b$(원/일), 축상자의 가로세로비를 $\alpha = H/W$, 두 축이 덮는 자료 범위를 $R_x, R_y$라 할 때 **화면에 보이는 각도** $\theta$를 식으로 구하시오. 그 각도를 $45^\circ$로 만드는 $\alpha$도 구하시오.

**(2)** 같은 자료를 두 가지 $\alpha$로 그려, $b$는 같은데 $\theta$는 다름을 수치로 확인하시오. (1)의 식이 matplotlib의 좌표변환이 실제로 주는 각도와 맞는지도 보이시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 축상자의 너비를 $W$, 높이를 $H$라 하자(단위는 아무것이나 좋다. 비만 쓰인다). 가로축은 자료 범위 $R_x$를 너비 $W$에 펼치고 세로축은 $R_y$를 높이 $H$에 펼치므로, 자료에서의 변위 $(\Delta x, \Delta y)$는 화면에서

    $$
    \left(\Delta x \cdot \frac{W}{R_x},\ \ \Delta y \cdot \frac{H}{R_y}\right)
    $$

    로 옮겨진다. 따라서 화면에서 읽히는 각도는

    $$
    \tan\theta = \frac{\Delta y \, H / R_y}{\Delta x \, W / R_x}
    = \frac{\Delta y}{\Delta x}\cdot\frac{H}{W}\cdot\frac{R_x}{R_y}
    = b\,\alpha\,\frac{R_x}{R_y},
    \qquad \theta = \arctan\!\left(b\,\alpha\,\frac{R_x}{R_y}\right)
    $$

    이다. 여기서 **$b$ 혼자는 그림에 나타나지 않는다.** 언제나 $\alpha R_x / R_y$ 가 곱해진 꼴로만 나타난다. $b, R_x, R_y$는 자료가 정하지만 $\alpha$는 **그리는 사람이 고르는 수**다. 곧 기울어진 정도의 인상은 절반이 자료, 절반이 결정이다.

    $\tan\theta$가 $\alpha$에 **정비례**하므로 상자를 두 배 길쭉하게 하면 기울기의 탄젠트가 정확히 두 배가 된다. 그리고 $\theta = 45^\circ$는 $\tan\theta = 1$이니

    $$
    \alpha^{*} = \frac{R_y}{\lvert b\rvert\, R_x}
    $$

    이다. 이것이 흔히 **45도로 눕히기**(banking to 45 degrees)라 부르는 선택이다. 기울기의 차이를 눈이 가장 잘 분간하는 각도가 $45^\circ$ 근처이기 때문이다.

    (2)에서 계산할 자료의 값을 미리 넣어 보면 $b = -13.7031$ 원/일, $R_x = 259$ 일, $R_y = 6{,}669$ 원이므로

    $$
    \alpha^{*} = \frac{6669}{13.7031 \times 259} = \frac{6669}{3549.1} = 1.879
    $$

    로, **너비보다 1.9배 높은 상자**를 써야 추세선이 $45^\circ$가 된다. 보통 시계열을 납작하게 그리는 관행과는 정반대다.

    **(2) 수치적으로.** 먼저 자료를 만들고 보통의 가로로 긴 상자에 그린다.

    ```python
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    # 재현 가능하도록 주가를 모의생성한다. 실제 자료를 쓰는 법은 아래에 있다.
    # 로그수익률을 정규분포에서 뽑고 누적합의 지수를 취하면
    # 실제 주가와 비슷한 기하 브라운 운동 경로가 나온다.
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-01", "2023-12-31")   # 거래일만(주말 제외)
    returns = rng.normal(0.0004, 0.02, len(dates))        # 일평균 0.04%, 일변동성 2%
    price = 20000 * np.exp(np.cumsum(returns))            # 시작가 20,000원
    s = pd.Series(price, index=dates, name="Close")

    print(f"거래일 수: {len(s)}")
    print(f"기간: {s.index.min().date()} ~ {s.index.max().date()}")
    print(f"시작가 {s.iloc[0]:,.0f}  종료가 {s.iloc[-1]:,.0f}")
    print(f"최저 {s.min():,.0f}  최고 {s.max():,.0f}")

    fig, ax = plt.subplots(figsize=(12, 3))

    # 선그림의 핵심: 점을 시간 순서대로 이어 그린다.
    # 이 "이어 그리기" 때문에 추세와 변동이 눈에 들어온다.
    ax.plot(s.index, s.values, color="blue", lw=1.2, label="종가")

    # 특정 날짜를 강조하고 싶으면 그 점 하나만 따로 찍는다.
    mark = pd.Timestamp("2023-10-19")
    ax.plot([mark], [s.loc[mark]], "or", ms=8,
            label=f"{mark.date()}: {s.loc[mark]:,.0f}")

    ax.set_xlabel("날짜")
    ax.set_ylabel("주가 (원)")
    ax.set_title("모의생성한 일별 종가, 2023년")
    ax.legend()
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.show()
    ```

    출력:

    ```
    거래일 수: 260
    기간: 2023-01-02 ~ 2023-12-29
    시작가 20,130  종료가 17,330
    최저 16,117  최고 22,786
    ```

    ![모의생성한 일별 종가 선그림](./img/gc_lineplot_timeseries.png)

    선그림이 하는 일이 여기 다 있다. 260개의 점을 시간 순서로 이었을 뿐인데 **추세**(연중 하락)와 **변동성**(오르내림의 폭)이 한눈에 들어온다.

    **같은 260개 값을 히스토그램으로 그리면 이 두 가지가 모두 사라진다.** 히스토그램은 "16,000원대가 며칠, 20,000원대가 며칠"만 알려 주고, 어느 순서로 그랬는지는 버린다. 순서를 버리면 추세도 변동성도 없다.

    이제 **같은 자료를 두 가지 가로세로비로** 그려 (1)의 식을 시험한다. 축상자의 실제 크기는 `ax.get_window_extent()` 로 재고, matplotlib이 주는 각도는 `ax.transData` 로 두 점을 화면 좌표로 옮겨 잰다.

    ```python
    # 가로축을 "거래일 번호" 로 두면 기울기의 단위가 원/일 로 분명해진다.
    t = np.arange(len(s), dtype=float)
    y = s.values
    b, c = np.polyfit(t, y, 1)      # 추세 기울기 b (원/일) 와 절편 c
    Rx = t[-1] - t[0]               # 가로축이 덮는 자료 범위 (일)
    Ry = y.max() - y.min()          # 세로축이 덮는 자료 범위 (원)
    print(f"추세 기울기 b  = {b:+.4f} 원/일   <- 가로세로비와 무관한 자료의 값")
    print(f"가로 폭 Rx = {Rx:.0f} 일,  세로 폭 Ry = {Ry:,.0f} 원")

    fig = plt.figure(figsize=(11, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.4, 1], wspace=0.35)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

    for ax in axes:
        ax.plot(t, y, color="#1565C0", lw=1.1)
        ax.plot(t, b * t + c, color="#D32F2F", ls="--", lw=1.6)
        ax.set_xlim(t[0], t[-1])     # 두 패널의 자료 범위를 똑같이 맞춘다
        ax.set_ylim(y.min(), y.max())
        ax.set_xlabel("거래일 번호")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("주가 (원)")

    fig.canvas.draw()   # 축상자의 실제 크기는 한 번 그린 뒤에만 알 수 있다.
    for ax, name in zip(axes, ["납작한 축", "길쭉한 축"]):
        bb = ax.get_window_extent()
        alpha = bb.height / bb.width
        # (1) 에서 유도한 식
        theta_formula = np.degrees(np.arctan(b * alpha * Rx / Ry))
        # matplotlib 의 좌표변환이 실제로 주는 각도
        p0 = ax.transData.transform((t[0], y[0]))
        p1 = ax.transData.transform((t[0] + Rx, y[0] + b * Rx))
        theta_mpl = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        print(f"{name}: 축상자 {bb.width:.0f}x{bb.height:.0f} px -> alpha = {alpha:.4f}")
        print(f"    유도한 각도 {theta_formula:+.2f}도,  matplotlib 각도 {theta_mpl:+.2f}도")
        ax.set_title(f"{name}:  $\\alpha$ = {alpha:.3f},  화면 각도 {theta_formula:+.1f}°",
                     fontsize=11)

    # 45 도로 눕히는 가로세로비. 추세를 기준으로 할 때와 하루치 선분을 기준으로
    # 할 때가 전혀 다르다.
    seg = np.abs(np.diff(y))
    print(f"추세를 45도로 눕히는 비       alpha = Ry/(|b| Rx) = {Ry / (abs(b) * Rx):.3f}")
    print(f"하루 선분(중앙값 {np.median(seg):,.1f} 원)을 45도로 눕히는 비 alpha = "
          f"{Ry / (np.median(seg) * Rx):.4f}")

    plt.show()
    ```

    출력:

    ```
    추세 기울기 b  = -13.7031 원/일   <- 가로세로비와 무관한 자료의 값
    가로 폭 Rx = 259 일,  세로 폭 Ry = 6,669 원
    납작한 축: 축상자 561x323 px -> alpha = 0.5768
        유도한 각도 -17.07도,  matplotlib 각도 -17.07도
    길쭉한 축: 축상자 165x323 px -> alpha = 1.9613
        유도한 각도 -46.23도,  matplotlib 각도 -46.23도
    추세를 45도로 눕히는 비       alpha = Ry/(|b| Rx) = 1.879
    하루 선분(중앙값 255.3 원)을 45도로 눕히는 비 alpha = 0.1008
    ```

    ![같은 시계열을 두 가로세로비로 그린 선그림](./img/line_plots_aspect.png)

    **유도한 각도와 matplotlib이 준 각도가 소수 둘째 자리까지 같다.** $-17.07^\circ$ 와 $-46.23^\circ$ 가 두 번씩 나왔다. $\theta = \arctan(b\,\alpha R_x/R_y)$ 가 맞다.

    그런데 두 패널이 그리는 것은 **글자 그대로 같은 260개 수**다. 기울기 $b = -13.7031$ 원/일도 하나뿐이고 자료 범위도 같게 맞추어 두었다. 달라진 것은 축상자의 모양 하나, $\alpha$가 $0.577$에서 $1.961$로 3.4배 된 것뿐인데 화면의 각도는 $17^\circ$에서 $46^\circ$로 바뀐다. 왼쪽은 "완만한 하락", 오른쪽은 "가파른 붕괴"로 읽힌다. **막대그림의 축 자르기가 길이를 속이듯, 선그림의 가로세로비는 기울기를 속인다.** 축을 잘라도 된다는 것이 아무렇게나 그려도 된다는 뜻은 아니다.

    길쭉한 쪽의 $\alpha = 1.961$ 이 (1)에서 구한 $\alpha^{*} = 1.879$ 와 가까워 각도도 $45^\circ$ 에 가까운 $46.2^\circ$ 가 나왔다. 식이 다시 한 번 맞는 셈이다.

    **다만 "45도로 눕히기"는 자료가 매끈할 때의 처방이다.** 출력의 마지막 두 줄을 보라. 추세선을 $45^\circ$로 두려면 $\alpha = 1.879$ 이지만, 하루치 선분(변화의 중앙값 $255.3$ 원)을 $45^\circ$로 두려면 $\alpha = 0.1008$ 이다. **18.6배 차이다.** 이 자료에는 서로 다른 척도의 기울기가 겹쳐 있기 때문이다 — 1년에 걸친 완만한 추세와 하루 단위의 거친 변동. 추세를 눕히면 하루치 선분은 거의 수직이 되고, 하루치 선분을 눕히면 추세는 거의 수평이 된다. **어느 쪽을 보일지 정하는 것이 가로세로비를 정하는 일이다.**

!!! tip "실제 주가로 바꾸려면"
    `yfinance`로 실제 자료를 받아 같은 그림을 그릴 수 있다.

    ```python
    import yfinance as yf

    data = yf.download('019170.KS', start='2023-01-01', end='2023-12-31')
    s = data['Close']
    s.index = s.index.tz_localize(None)
    # 이후 그리는 코드는 위와 같다
    ```

    출력:

    ```
    YF.download() has changed argument auto_adjust default to True
    ```

    다만 이 방식은 **네트워크와 외부 서비스에 의존한다.** 요청 제한에 걸리거나 종목 코드가 바뀌면 실행되지 않고, 자료가 갱신되면 그림도 달라진다. 교재의 보기를 모의자료로 둔 이유가 이것이다. 결과가 언제 실행해도 같아야 검증할 수 있다.

---

## 2. 선을 그어도 되는가

들머리의 물음에 답하는 절이다. 선그림의 유일하면서도 중요한 전제는 **가로축에 의미 있는 순서가 있고, 이웃한 두 점 사이가 연속적으로 이어져 있다**는 것이다.

**선을 그어도 되는 경우**

- **시간에 따른 관측.** 주가, 기온, 인구, 매출. 두 관측 시점 사이에도 값이 존재했으므로 잇는 것이 자연스럽다.
- **순서가 있는 연속 변수.** 용량에 따른 반응, 거리에 따른 감쇠.

**선을 그으면 안 되는 경우**

- **범주형 가로축.** 지역별 매출을 선으로 이으면 "서울과 부산 사이"에 값이 있다는 뜻이 되는데, 그런 것은 없다. 막대그림을 써야 한다.
- **관측 간격이 매우 불규칙한 경우.** 1월과 12월 사이에 관측이 없다면, 둘을 잇는 직선은 **자료가 아니라 가정**이다. 그럴 때는 점을 함께 찍어(`'-o'`) 실제 관측 시점을 보여 준다.
- **값이 계단처럼 바뀌는 경우.** 기준금리는 발표일에 순간적으로 바뀌고 그사이에는 일정하다. 직선으로 이으면 서서히 변한 것처럼 보인다. 다음 절의 **[계단 그림](step_area.md)**이 이 경우를 다룬다.

!!! warning "선그림의 y축은 잘라도 된다 — 막대그림과 다르다"
    막대그림에서는 세로축이 반드시 0에서 시작해야 했다. 막대의 **길이**로 크기를 비교하기 때문이다.

    선그림은 다르다. 선그림에서 읽는 것은 길이가 아니라 **기울기와 변화**다. 기울기를 읽는 데는 $0$ 이라는 기준점이 필요 없으므로, 축을 잘라도 막대처럼 비교의 바탕이 무너지지는 않는다. 다만 보기 1 의 식대로 세로 범위 $R_y$ 가 줄면 화면의 기울기는 가팔라지므로, 범위를 고르는 일은 가로세로비를 고르는 일과 같은 결정이다. 오히려 0부터 그리면 변동이 납작해져 아무것도 안 보이는 일이 흔하다. 체온 변화를 0°C부터 그린다고 생각해 보라.

    **다만 축을 잘랐다면 그 사실이 눈에 띄어야 한다.** y축 눈금을 명확히 표시하고, 필요하면 잘림 표시를 넣는다. 변화율이 중요하다면 축을 로그로 하거나 아예 변화율 자체를 그리는 편이 낫다.

---

## 3. 여러 계열을 겹칠 때

선그림의 흔한 쓰임이 여러 계열을 한 그림에 겹치는 것이다. 그때 생기는 문제가 둘 있다.

**첫째, 계열이 많으면 뒤엉킨다.** 대여섯 개가 넘어가면 어느 선이 어느 것인지 추적할 수 없다. 이른바 **스파게티 그림**이다.

대책은 **강조와 배경 분리**다. 말하려는 한두 계열만 진한 색으로 그리고 나머지는 옅은 회색으로 깔아 둔다. 또는 격자로 나누어(작은 그림 여러 장) 각 계열을 따로 그리되 축을 공유한다.

**둘째, 척도가 다른 계열을 겹치면 오해를 부른다.** 두 번째 y축(`twinx`)을 쓰면 두 선의 교차점이나 나란함이 **축의 배율을 어떻게 잡았느냐에 따라** 완전히 달라진다. 원하는 결론을 만들어 낼 수 있다는 뜻이다.

[파레토 그림](pareto.md)은 두 축을 쓰지만 예외였다. 선이 언제나 막대의 누적이라 관계가 고정되어 있기 때문이다. 일반적인 두 계열에는 그런 고정 관계가 없다.

**대안**은 각 계열을 자기 기준으로 정규화하는 것이다. 기준 시점을 100으로 두는 지수화(indexing)나 표준화가 흔히 쓰인다. 그러면 하나의 축에 그릴 수 있고 배율 조작의 여지가 사라진다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
다음 각 상황에서 가장 적절한 그림 유형을 밝히고 그 선택을 정당화하라. (a) 환자 세 집단의 나이 분포 비교, (b) 12개월에 걸친 주가 변화 표시, (c) 경쟁하는 다섯 브랜드의 시장 점유율 표시.

</div>

??? success "풀이"
    **(a) 환자 세 집단의 나이 분포 비교:** **나란히 놓은 상자그림**이나 **바이올린 그림**. 상자그림은 집단 간 중심, 산포, 이상치(outlier)를 압축적으로 비교해 준다. 분포가 다봉일 수 있거나 전체 모양이 중요하다면 바이올린 그림이 낫다. 각 집단이 30개 이하로 작다면 **스웜 그림**을 겹쳐 원자료를 함께 보인다.

    **(b) 12개월에 걸친 주가:** x축에 시간, y축에 가격을 둔 **선그림**. 잇는 선이 시간적 연속성과 추세를 강조하므로 시계열 자료에는 선그림이 표준적인 선택이다. 주가는 실제로 연속적으로 변하므로 잇는 것이 정당하다.

    **(c) 다섯 브랜드의 시장 점유율:** **정렬한 막대그림**. 브랜드는 범주형이므로 선으로 이으면 안 된다. 원그래프도 가능하지만, 다섯 개의 각도를 비교하는 것보다 막대 길이를 비교하는 편이 훨씬 정확하다. "전체가 100%"를 강조해야 한다면 100% 누적 막대 하나를 곁들인다.

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
어떤 보고서가 두 회사의 매출을 한 선그림에 겹쳐 그렸는데, 왼쪽 축은 A사(단위: 억 원, 범위 100~120), 오른쪽 축은 B사(단위: 억 원, 범위 5~9)로 두었다. 그림에서 두 선이 여러 번 교차하며 "두 회사가 엎치락뒤치락한다"고 설명되어 있다. 무엇이 문제인가?

</div>

??? success "풀이"
    **문제: 교차는 자료가 아니라 축 설정이 만들어 낸 것이다.**

    A사 매출은 100~120억, B사는 5~9억으로 **자릿수가 다르다.** 실제로는 A사가 언제나 B사의 열 배 이상이므로, 한 축에 그리면 B사 선이 바닥에 붙어 있고 두 선은 **한 번도 교차하지 않는다.**

    두 축을 따로 잡으면 각 선이 자기 축의 범위를 꽉 채우도록 늘어난다. 그 상태에서 두 선이 겹쳐 보이는 것은 **배율을 그렇게 잡았기 때문**이지 두 회사가 비슷해서가 아니다.

    더 나쁜 것은 **교차 지점이 임의로 조작 가능**하다는 점이다. 오른쪽 축의 범위를 4~10이나 3~12로 바꾸기만 해도 교차 지점이 옮겨 가고 교차 횟수까지 달라진다(연습문제 4에서 실제로 센다). 같은 자료로 정반대의 그림을 만들 수 있다.

    **"엎치락뒤치락한다"는 설명은 근거가 없다.** 두 선이 교차한 것이지 두 회사의 매출이 역전된 것이 아니다.

    **대안.**

    1. **지수화.** 첫 시점의 값을 각각 100으로 두고 상대적 변화를 그린다. 하나의 축에 그릴 수 있고, "누가 더 빨리 성장하는가"라는 물음에 정직하게 답한다. **이것이 두 회사를 비교하려는 원래 의도에 가장 맞다.**
    2. **로그 축.** 한 축에 그리되 y축을 로그로 한다. 자릿수가 달라도 둘 다 보이고, 로그 축에서는 **기울기가 곧 성장률**이다.
    3. **그림을 둘로 나눈다.** 위아래로 나란히 놓고 x축을 공유시킨다. 배율 조작의 여지가 없고 각 회사의 절대 규모도 정직하게 드러난다.
    4. **성장률 자체를 그린다.** 전년 대비 증가율을 두 선으로 그리면 단위가 %로 같아진다.

    어느 경우든 **두 번째 y축은 피하는 것이 원칙**이다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
같은 시계열을 (a) 선그림, (b) 히스토그램, (c) 상자그림으로 그렸다. 각 그림에서 무엇을 알 수 있고 무엇을 잃는가?

</div>

??? success "풀이"
    앞의 주가 자료(260개 종가)를 예로 들어 정리한다.

    **(a) 선그림**

    - **알 수 있는 것**: 추세(연중 하락), 변동성의 시간 변화, 특정 시점의 값, 급등락이 일어난 날, 자기상관의 흔적(오늘 값이 높으면 내일 값도 높은 경향).
    - **잃는 것**: 값의 분포를 읽기 어렵다. "20,000원 이상이었던 날이 며칠인가"를 세려면 눈으로 훑어야 한다. 중앙값이나 사분위수(quartile)가 보이지 않는다.

    **(b) 히스토그램**

    - **알 수 있는 것**: 값의 분포. 어느 가격대에 며칠이 몰려 있는지, 분포가 한 봉우리인지 두 봉우리인지.
    - **잃는 것**: **순서 전체.** 260개를 무작위로 섞어도 히스토그램은 같다. 따라서 추세, 변동성, 자기상관이 모두 사라진다. 연중 꾸준히 오른 자료와 꾸준히 내린 자료의 히스토그램이 동일할 수 있다.

    **(c) 상자그림**

    - **알 수 있는 것**: 사분위수와 중앙값, 수염 끝(흔히 상자에서 [IQR](../../glossary.md#iqr)의 $1.5$ 배 안쪽에 있는 가장 먼 관측값), 그 밖의 이상치. 이상치가 없으면 다섯 수치 요약(최소·1사분위·중앙값·3사분위·최대)과 같다. 아주 압축적이다.
    - **잃는 것**: 순서는 물론이고 **분포의 모양까지** 잃는다. 봉우리가 둘인 분포도 평범한 상자로 보인다. 다만 여러 시계열을 비교하거나, 기간별로 나누어 나란히 놓으면(예: 월별 상자그림 12개) 순서 정보를 부분적으로 되살릴 수 있다.

    **핵심.** 세 그림은 서로를 대체하지 못한다. **선그림은 시간 구조를, 히스토그램은 분포를, 상자그림은 요약을 보여 준다.** 시계열 분석에서는 대개 선그림을 먼저 보고, 그다음 잔차나 수익률의 히스토그램을 보는 식으로 **함께** 쓴다.

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
연습문제 2의 이중 축 문제를 정량화하라. 축 범위를 바꾸는 것만으로 두 선의 **교차 횟수**가 달라지는가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    rng = np.random.default_rng(0)
    t = np.arange(60)
    a = 100 + np.cumsum(rng.normal(0, 1.2, 60))
    b = 7 + np.cumsum(rng.normal(0, 0.25, 60))

    def crossings(alo, ahi, blo, bhi):
        """두 축 범위로 정규화했을 때 선이 교차하는 횟수"""
        d = (a - alo) / (ahi - alo) - (b - blo) / (bhi - blo)
        return int(np.sum(np.diff(np.sign(d)) != 0))

    print(f"두 계열의 실제 상관 {np.corrcoef(a, b)[0, 1]:+.4f}\n")
    settings = [(a.min(), a.max(), b.min(), b.max(), "자료 범위에 딱 맞춤"),
                (90, 130, 6, 9, "임의로 넓힘"),
                (0, 200, 0, 15, "0 에서 시작")]
    for alo, ahi, blo, bhi, label in settings:
        print(f"  A:{alo:>6.0f}~{ahi:<6.0f} B:{blo:>5.1f}~{bhi:<5.1f}  "
              f"교차 {crossings(alo, ahi, blo, bhi)}회   ({label})")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (alo, ahi, blo, bhi, label) in zip(axes, settings):
        ax.plot(t, a, color="C0"); ax.set_ylim(alo, ahi)
        ax2 = ax.twinx(); ax2.plot(t, b, color="C1"); ax2.set_ylim(blo, bhi)
        ax.set_title(f"{label}\n교차 {crossings(alo, ahi, blo, bhi)}회", fontsize=9)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
    두 계열의 실제 상관 -0.5566

      A:    94~108    B:  6.6~8.7    교차 2회   (자료 범위에 딱 맞춤)
      A:    90~130    B:  6.0~9.0    교차 4회   (임의로 넓힘)
      A:     0~200    B:  0.0~15.0   교차 5회   (0 에서 시작)
    ```

    ![축 범위에 따라 달라지는 이중 축 그림](./img/line_plots_189.png)

    **같은 두 계열이 축 범위에 따라 $2$번, $4$번, $5$번 교차한다.** 자료는 하나도 바뀌지 않았다.

    그리고 두 계열의 실제 상관은 $-0.56$으로 **음수**다. 교차 횟수는 이 상관과 아무 관계 없이 축 범위만으로 정해진다. 축 범위를 늘이고 옮기는 것만으로는 두 선이 오르내리는 방향이 바뀌지 않지만, 한쪽 축을 뒤집으면(`set_ylim(hi, lo)`) 음의 상관인 두 계열이 나란히 움직이는 것처럼 보이게 만들 수도 있다.

    **이중 축이 위험한 근본 이유.** 두 축의 배율에 **자연스러운 기준이 없다.** 어떤 배율도 정당화할 수 없으므로, 작성자가 원하는 인상을 자유롭게 만들 수 있다. 본문이 지적한 대로 파레토 그림은 예외인데, 거기서는 선이 언제나 막대의 누적이라 관계가 고정되어 있기 때문이다.

    **대안.**

    | 방법 | 방식 |
    |---|---|
    | **지수화** | 기준 시점을 $100$으로 두고 상대 변화를 그린다 |
    | **표준화** | 각 계열을 $(x-\bar{x})/s$로 변환 |
    | **변화율** | 수준 대신 전기 대비 증감률을 그린다 |
    | **면 나누기** | 위아래 두 패널로 나누고 가로축만 공유 |

    앞의 셋은 하나의 축에 그릴 수 있게 만들어 조작의 여지를 없앤다. 마지막은 두 계열을 아예 섞지 않는다.

    **읽는 사람으로서.** 이중 축 그림을 보면 **두 축의 범위를 먼저 확인하라.** 범위가 자료에 딱 맞춰져 있다면 그 자체가 "교차점이 의미 있어 보이도록 맞췄다"는 신호일 수 있다.

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
시계열에 **결측**이 있을 때 선그림은 무엇을 하는가? 그 결과가 왜 위험한지 보이고 올바른 처리법을 제시하라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    rng = np.random.default_rng(2)
    t = np.arange(40)
    y = 50 + np.cumsum(rng.normal(0, 1.5, 40))
    y_missing = y.copy()
    y_missing[15:25] = np.nan                      # 10개 시점이 비었다

    dropped = y_missing[~np.isnan(y_missing)]
    t_dropped = t[~np.isnan(y_missing)]

    print(f"전체 {len(t)}개 시점 중 관측 {np.sum(~np.isnan(y_missing))}개, "
          f"결측 {np.sum(np.isnan(y_missing))}개 (시점 15~24)")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    axes[0].plot(t_dropped, dropped, "-")
    axes[0].set_title("결측을 지우고 이으면\n— 빈 구간이 안 보인다", fontsize=9)
    axes[1].plot(t, y_missing, "-")
    axes[1].set_title("NaN 을 그대로 두면\n— 선이 끊긴다", fontsize=9)
    axes[2].plot(t, y_missing, "-o", ms=3)
    axes[2].axvspan(14.5, 24.5, color="red", alpha=0.12)
    axes[2].set_title("끊고 + 점 + 구간 표시\n— 정직하다", fontsize=9)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
    전체 40개 시점 중 관측 30개, 결측 10개 (시점 15~24)
    ```

    ![결측 시계열을 그리는 세 방식](./img/line_plots_255.png)

    **왼쪽 그림이 위험하다.** 결측 시점을 지우고 남은 점만 이으면, 시점 $14$와 $25$가 **직선으로 연결되어** 그 사이에 자료가 있었던 것처럼 보인다. 게다가 가로축의 점 간격이 균일해 보이므로 독자는 결측이 있었다는 사실조차 알 수 없다.

    **`NaN` 을 그대로 두는 것이 첫 번째 해법이다.** matplotlib은 `NaN` 구간에서 선을 끊으므로 자동으로 정직해진다. `pandas` 로 자료를 읽었다면 `reindex` 로 빠진 시점을 명시적으로 만들어 두는 것이 중요하다.

    **더 나은 처리.**

    - **관측 시점에 점을 찍어라**(`'-o'`). 본문 $2$절의 조언대로, 어디가 실제 관측인지 보인다.
    - **결측 구간을 음영으로 표시하라.** 독자가 그 구간을 해석에서 제외할 수 있다.
    - **보간했다면 반드시 밝혀라.** 보간은 분석 편의를 위한 것이지 자료가 아니다. 보간값을 점선이나 다른 색으로 구별하는 것이 관행이다.

    **결측이 무작위가 아니면 더 심각하다.** 센서가 극단적인 값에서 고장 나거나, 경제 위기 때 통계 집계가 중단되는 경우가 흔하다. 그러면 남은 자료만 이은 선은 **체계적으로 완만해 보인다.** 1장 [편향과 무응답](../../ch01/classical/bias_nonresponse.md)의 MNAR 문제가 시계열에서 나타난 형태다.

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
같은 시계열을 **평활**해서 그리면 이야기가 달라진다. 평활 창의 크기가 무엇을 바꾸는지 보이고, 어떻게 고를지 논하라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    rng = np.random.default_rng(1)
    n = 730
    t = np.arange(n)
    y = (50 + 0.02 * t                              # 추세: 하루 0.02
         + 3 * np.sin(2 * np.pi * t / 365.25)       # 연간 계절성
         + 1.2 * np.sin(2 * np.pi * t / 7)          # 주간 주기
         + rng.normal(0, 1.5, n))                   # 잡음

    ma = lambda x, k: np.convolve(x, np.ones(k) / k, mode="valid")

    print(f"{'창':>7}{'표준편차':>11}{'최대-최소':>12}")
    for k in (1, 7, 30, 90, 365):
        s = y if k == 1 else ma(y, k)
        print(f"{k:>5}일{s.std():>11.4f}{s.ptp():>12.4f}")

    print(f"\n참 추세 {0.02 * 365:.2f}/년")
    print(f"  원자료 회귀        {np.polyfit(t, y, 1)[0] * 365:.4f}/년")
    s365 = ma(y, 365)
    print(f"  365일 이동평균 회귀 {np.polyfit(np.arange(len(s365)), s365, 1)[0] * 365:.4f}/년")

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
    for ax, k in zip(axes, (1, 30, 365)):
        s = y if k == 1 else ma(y, k)
        ax.plot(np.arange(len(s)) + (k - 1) / 2, s, lw=0.8)
        ax.set_title(f"{k}일 이동평균", fontsize=10)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
          창       표준편차       최대-최소
        1일     4.3236     19.4806
        7일     3.9818     14.3163
       30일     3.8246     12.3035
       90일     3.6203     10.1797
      365일     2.1650      7.4372

    참 추세 7.30/년
      원자료 회귀        5.8696/년
      365일 이동평균 회귀 7.4785/년
    ```

    ![평활 창에 따른 시계열](./img/line_plots_307.png)

    **창이 커질수록 다른 것이 보인다.**

    | 창 | 무엇이 보이는가 |
    |---|---|
    | $1$일 (원자료) | 큰 추세와 계절의 윤곽은 보이지만 잡음과 주간 주기에 덮여 들쭉날쭉하다 |
    | $7$일 | 주간 주기가 제거된다 |
    | $30$일 | 계절 곡선이 뚜렷해진다 |
    | $365$일 | 계절성이 사라지고 **추세만 남는다** |

    **추세 추정도 달라진다.** 원자료 회귀는 $5.87$/년으로 참값 $7.30$을 크게 빗나가는데, 계절 성분이 추세로 새어 들었기 때문이다. 사인 곡선은 주기의 앞 절반이 양, 뒤 절반이 음이라 주기를 두 번 다 채워도 시간 $t$ 와의 상관이 $0$ 이 되지 않고 음수로 남는다 — 회귀가 그 몫만큼 기울기를 깎는다. $365$일 이동평균 후에는 $7.48$/년으로 참값에 가깝다.

    **창을 고르는 원칙.**

    - **제거하려는 주기의 정수배로 잡아라.** 주간 효과를 없애려면 $7$일, 계절성을 없애려면 $365$일(또는 $12$개월). 이것이 가장 중요한 규칙이다.
    - **목적을 먼저 정하라.** 추세를 보고 싶은가, 계절 패턴을 보고 싶은가, 단기 이상을 잡고 싶은가에 따라 답이 다르다.
    - **평활은 정보를 버리는 연산이다.** 매끄러운 곡선이 더 "진짜"인 것이 아니다.

    **주의할 점 두 가지.**

    - **중심 이동평균은 미래를 쓴다.** 위 그림의 $t$ 위치 보정이 그것이며, **실시간 예측에는 쓸 수 없다.** 과거만 쓰는 후행 이동평균은 지연이 생긴다.
    - **양 끝이 잘린다.** $365$일 평균은 앞뒤 반년치를 잃는다. 최근 자료가 중요한 상황에서는 치명적이다.

    **더 나은 도구.** 계절성과 추세를 분리하려면 이동평균보다 **STL 분해**나 계절조정(X-13ARIMA)이 낫다. 계절성을 다루는 또 하나의 길인 전년 동기 대비는 다음 문제에서 다룬다.

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
연습문제 6의 계절성을 다른 방식으로 다루어라. **전년 동기 대비**가 왜 널리 쓰이며 무엇을 잃는가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    rng = np.random.default_rng(1)
    n = 730
    t = np.arange(n)
    y = (50 + 0.02 * t + 3 * np.sin(2 * np.pi * t / 365.25)
         + 1.2 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1.5, n))

    yoy = y[365:] - y[:365]                          # 전년 동기 대비 차이
    print(f"전년 대비 차이의 평균 {yoy.mean():.4f}   (참 연간 증가 {0.02 * 365:.2f})")
    print(f"                표준편차 {yoy.std():.4f}")
    print(f"원자료 인접 차이의 표준편차 {np.diff(y).std():.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(t, y, lw=0.7)
    axes[0].set_title("원자료 — 계절성이 추세를 가린다", fontsize=10)
    axes[1].plot(t[365:], yoy, lw=0.8)
    axes[1].axhline(0.02 * 365, color="red", ls="--", label="참 연간 증가")
    axes[1].set_title("전년 동기 대비 — 계절성이 사라진다", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
    전년 대비 차이의 평균 7.4372   (참 연간 증가 7.30)
                    표준편차 2.2538
    원자료 인접 차이의 표준편차 2.2281
    ```

    ![전년 동기 대비로 계절성 제거](./img/line_plots_385.png)

    **전년 동기 대비 차이의 평균이 $7.44$로 참 연간 증가 $7.30$과 맞는다.** 계절 성분이 $1$년 주기이므로 $1$년 전 값을 빼면 거의 상쇄되기 때문이다(주기가 $365.25$일이라 $365$일 차이로는 완전히 맞지는 않는다).

    **널리 쓰이는 이유가 여기 있다.** 계산이 단순하고, 모형을 가정하지 않으며, "작년 같은 달보다 얼마나"라는 해석이 직관적이다. 매출·물가·고용 통계가 대부분 이 형태로 보고된다.

    **그런데 잃는 것이 많다.**

    - **$1$년치 자료를 통째로 버린다.** 위에서 $730$개가 $365$개가 되었다.
    - **잡음이 커진다.** 두 잡음의 차이라 분산이 $2$배가 된다. 위에서 표준편차가 $2.25$로 원자료 인접 차이의 $2.23$과 비슷한데, 이는 **$1$년치 정보를 쓰고도 하루치 차이만큼만 정밀하다**는 뜻이다.
    - **기저효과에 취약하다.** 작년 값이 이상했으면 올해 수치가 그 때문에 튄다. 코로나 시기의 경제 통계가 이듬해 "폭등"으로 보인 것이 전형적인 예다.
    - **추세의 변곡점을 늦게 알린다.** $1$년 전과 비교하므로 최근의 방향 전환이 희석된다.

    **대안.**

    | 방법 | 특징 |
    |---|---|
    | **전년 동기 대비** | 단순, 해석 쉬움, 잡음 큼 |
    | **계절조정 후 전기 대비** | 최신 변화에 민감, 모형 필요 |
    | **STL 분해** | 추세·계절·잔차를 분리해 각각 볼 수 있음 |
    | **$12$개월 이동합계** | 계절성 제거 + 평활, 지연 큼 |

    **실무에서는 두 개 이상을 함께 본다.** 전년 대비는 "작년과 비교해 어떤가", 계절조정 전기 대비는 "지금 방향이 어떤가"에 답하며, 두 질문이 다르기 때문이다.

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
본문 $3$절의 **스파게티 그림** 문제를 다루어라. 계열이 몇 개부터 문제가 되며, 강조와 면 나누기는 각각 무엇을 해결하는가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    rng = np.random.default_rng(4)
    K, n = 12, 60
    t = np.arange(n)
    series = np.array([50 + np.cumsum(rng.normal(0.05 * (k - K / 2), 1.0, n))
                       for k in range(K)])

    fig = plt.figure(figsize=(13, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    for s in series:
        ax1.plot(t, s, lw=1)
    ax1.set_title(f"계열 {K}개를 모두 진하게\n— 추적 불가", fontsize=9)

    ax2 = fig.add_subplot(1, 3, 2)
    for i, s in enumerate(series):
        if i in (0, K - 1):
            ax2.plot(t, s, lw=2, label=f"계열 {i}")
        else:
            ax2.plot(t, s, lw=0.8, color="lightgray", zorder=1)
    ax2.legend(fontsize=8)
    ax2.set_title("강조와 배경 분리\n— 두 계열은 읽힌다", fontsize=9)

    ax3 = fig.add_subplot(1, 3, 3)
    for s in series:
        ax3.plot(t, s - s[0], lw=0.9)
    ax3.axhline(0, color="black", lw=0.7)
    ax3.set_title("시작점을 0 으로 정렬\n— 변화만 비교", fontsize=9)
    fig.tight_layout()
    plt.show()

    print(f"계열 {K}개, 시점 {n}개")
    print(f"시작값의 범위 {series[:, 0].min():.1f} ~ {series[:, 0].max():.1f}"
          f"  (폭 {series[:, 0].ptp():.1f})")
    print(f"끝값의 범위   {series[:, -1].min():.1f} ~ {series[:, -1].max():.1f}"
          f"  (폭 {series[:, -1].ptp():.1f})")
    print(f"→ 시작값의 폭이 끝값의 폭보다 훨씬 작아 이 자료에서는 시작점을 맞춰도 그림이 크게 바뀌지 않는다")
    ```

    출력:

    ```
    계열 12개, 시점 60개
    시작값의 범위 47.9 ~ 51.5  (폭 3.5)
    끝값의 범위   26.9 ~ 65.5  (폭 38.7)
    → 시작값의 폭이 끝값의 폭보다 훨씬 작아 이 자료에서는 시작점을 맞춰도 그림이 크게 바뀌지 않는다
    ```

    ![스파게티 그림과 두 가지 해결](./img/line_plots_447.png)

    **경험칙은 계열 $5$–$7$개다.** 그보다 많으면 색으로 구별하기 어렵고, 선이 서로를 가린다. 위 그림의 $12$개는 명백히 한계를 넘는다.

    **세 가지 처방이 서로 다른 문제를 푼다.**

    | 방법 | 무엇을 해결하는가 | 무엇을 포기하는가 |
    |---|---|---|
    | **강조 + 회색 배경** | 한두 계열을 읽을 수 있다 | 나머지는 맥락으로만 |
    | **면 나누기(작은 다중 그림)** | 모든 계열을 볼 수 있다 | 계열 간 직접 비교가 어렵다 |
    | **시작점 정렬(지수화)** | 변화의 비교가 쉬워진다 | 수준의 차이가 사라진다 |

    **셋째가 특히 유용하다.** 위 출력을 보면 이 자료는 시작값의 폭이 $3.5$로 끝값의 폭 $38.7$에 비해 작다. 그래서 여기서는 시작점을 맞춰도 그림이 크게 바뀌지 않는다. 그러나 시작값이 넓게 흩어진 자료라면 원 그림에서는 "어느 계열이 더 많이 올랐는가"를 판단할 수 없고, 시작점을 $0$(또는 $100$)으로 맞추면 그 질문에 바로 답할 수 있다. 연습문제 4의 이중 축 대안으로 제시한 지수화와 같은 발상이다(지수화는 빼는 대신 나누어 시작점을 $100$으로 맞춘다).

    **직접 레이블을 붙여라.** 계열이 여러 개일 때 범례는 색과 이름을 눈으로 왕복시켜야 해서 읽기가 느리다. **선의 끝에 이름을 직접 적으면** 그 왕복이 사라진다. 신문 그래픽에서 표준적으로 쓰는 방법이다.

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
성장을 보여 주는 시계열에서 **로그 축**이 더 정직한 경우가 있다. 언제 그러하며 왜인가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    t = np.arange(40)
    y = 100 * 1.08 ** t                              # 매년 8% 성장

    print(f"값 {y[0]:.0f} → {y[-1]:,.0f}   ({y[-1] / y[0]:.1f}배)")
    print(f"\n{'구간':>12}{'절대 증가':>12}{'비율 증가':>11}")
    for lo, hi in [(0, 5), (17, 22), (34, 39)]:
        print(f"  {lo:>2}~{hi:<2}년{y[hi] - y[lo]:>12.1f}{y[hi] / y[lo]:>11.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t, y)
    axes[0].set_title("선형 축 — 최근만 극적으로 보인다", fontsize=10)
    axes[1].plot(t, y)
    axes[1].set_yscale("log")
    axes[1].set_title("로그 축 — 일정한 성장률이 직선", fontsize=10)
    for ax in axes:
        ax.set_xlabel("연")
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
    값 100 → 2,012   (20.1배)

              구간       절대 증가      비율 증가
       0~5 년        46.9     1.4693
      17~22년       173.7     1.4693
      34~39년       642.5     1.4693
    ```

    ![선형 축과 로그 축의 성장 곡선](./img/line_plots_517.png)

    **성장률이 $8\%$로 내내 일정한데** 선형 축에서는 최근 구간만 가파르게 보인다. 같은 $5$년 동안의 절대 증가가 $46.9 \to 173.7 \to 642.5$로 커지기 때문이다. 그러나 비율 증가는 세 구간 모두 $1.47$배로 **완전히 같다.**

    **로그 축에서는 직선이 된다.** $\log y = \log 100 + t\log 1.08$이므로 기울기가 성장 배율 $1.08$ 의 로그다. **직선이면 성장률이 일정하고, 휘면 성장률이 변한 것이다.**

    **언제 로그 축을 쓰는가.**

    | 상황 | 축 |
    |---|---|
    | 관심이 **비율 변화**(성장률, 수익률) | **로그** |
    | 여러 자릿수에 걸친 값 | **로그** |
    | 크기가 매우 다른 계열을 함께 | **로그** |
    | 관심이 **절대 변화**(금액, 인원) | 선형 |
    | 값에 $0$이나 음수가 있다 | 선형 (또는 `symlog`) |

    **코로나 확진자 그래프 논쟁이 이 문제였다.** 초기 확산은 지수적이므로 로그 축에서 직선이 되고, 방역 효과는 그 **직선이 꺾이는 것**으로 나타난다. 선형 축에서는 "폭증"만 보일 뿐 언제 꺾였는지 알 수 없다.

    **반대로 로그 축의 위험도 있다.** 독자가 로그임을 인지하지 못하면 증가를 크게 과소평가한다. **눈금 레이블을 원래 단위로 적고**(`100, 1000, 10000`), 축 제목에 로그임을 명시해야 한다.

    **가장 정직한 대안**은 **성장률 자체를 그리는 것**이다. 그러면 축 선택 논쟁이 사라지고, 성장률이 일정한지 변하는지가 직접 보인다.

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff med" title="중간"></span>
본문 $2$절이 "선을 그어도 되는가"를 다루었다. 그 판단이 애매한 경우를 하나 깊이 들여다보라. 관측 간격이 불규칙할 때 무엇이 문제인가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False            # 음수 기호가 네모가 되지 않게

    rng = np.random.default_rng(6)
    t_obs = np.array([0, 1, 2, 3, 4, 5, 18, 19, 20, 34, 35, 48], float)
    y_obs = 50 + np.cumsum(rng.normal(0, 2.0, len(t_obs)))

    print(f"관측 {len(t_obs)}개,  기간 {t_obs[0]:.0f}~{t_obs[-1]:.0f}")
    gaps = np.diff(t_obs)
    print(f"관측 간격: 최소 {gaps.min():.0f}, 중앙값 {np.median(gaps):.0f}, 최대 {gaps.max():.0f}")
    print(f"→ 간격이 {gaps.max() / gaps.min():.0f}배까지 차이 난다")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    axes[0].plot(range(len(t_obs)), y_obs, "-o", ms=4)
    axes[0].set_xlabel("관측 번호")
    axes[0].set_title("가로축이 관측 번호\n— 시간이 왜곡된다", fontsize=9)

    axes[1].plot(t_obs, y_obs, "-")
    axes[1].set_xlabel("시간")
    axes[1].set_title("시간 축 + 선만\n— 빈 구간이 안 보인다", fontsize=9)

    axes[2].plot(t_obs, y_obs, "o", ms=5)
    for i in range(len(t_obs) - 1):
        style = "-" if gaps[i] <= 2 else ":"
        axes[2].plot(t_obs[i:i+2], y_obs[i:i+2], style, color="C0", lw=1.2)
    axes[2].set_xlabel("시간")
    axes[2].set_title("점 + 간격에 따라 선 구분\n— 정직하다", fontsize=9)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
    관측 12개,  기간 0~48
    관측 간격: 최소 1, 중앙값 1, 최대 14
    → 간격이 14배까지 차이 난다
    ```

    ![불규칙 간격 시계열을 그리는 세 방식](./img/line_plots_578.png)

    **첫 그림이 가장 흔한 실수다.** 가로축을 관측 번호로 두면 모든 간격이 같아 보인다. $5$번과 $6$번 관측 사이가 실제로는 $13$단위인데 $1$단위처럼 그려진다. **시간축을 시간으로 두는 것이 최소 요건이다.**

    **둘째 그림은 시간축은 맞지만 여전히 문제다.** 긴 빈 구간을 직선이 가로지르며, 그 직선은 **자료가 아니라 선형 보간이라는 가정**이다. 본문이 말한 대로다.

    **셋째 그림의 처리.** 관측점을 반드시 찍고, 간격이 큰 구간은 점선이나 회색으로 구별한다. 독자가 "여기는 추측"이라고 읽을 수 있다.

    **불규칙 간격이 만드는 다른 문제들.**

    - **이동평균을 쓸 수 없다.** 일정 간격을 전제하기 때문이다. 시간 기반 창(`pandas` 의 `rolling('7D')`)을 써야 한다.
    - **자기상관 분석이 무의미해진다.** 시차 $1$이 시간적으로 얼마인지 일정하지 않다.
    - **관측 간격 자체가 정보일 수 있다.** 환자가 자주 내원한 시기는 상태가 나빴던 시기일 수 있다. **관측이 있다는 사실이 무작위가 아니면**(1장 [편향과 무응답](../../ch01/classical/bias_nonresponse.md)의 MNAR) 보이는 궤적이 편향된다.

    **더 정교한 처리.** 불규칙 시계열을 제대로 다루려면 가우시안 과정이나 상태공간 모형처럼 **연속시간 모형**을 쓴다. 그러면 관측 사이의 불확실성이 신뢰대로 표현되어, 빈 구간에서 띠가 넓어지는 것을 눈으로 볼 수 있다. **모르는 구간을 모른다고 그리는 것**이 이 쪽 전체의 원칙이다.

---

## 정리하며

**점을 선으로 이어도 되는 것은 언제인가?** 가로축에 뜻이 있는 순서가 있고, 두 점 사이에도 값이 이어져 있을 때다. 달마다 잰 기온은 이어도 된다. 지역별 매출은 안 된다. 서울과 부산 사이에는 아무 값도 없기 때문이다. 이런 자료는 막대로 그린다.

선그림의 본질은 **점을 잇는다는 것**이며, 그것이 곧 "이 둘은 이어져 있다"는 주장이다.

- **잇는 것이 정당할 때만** 쓴다. 시간이나 순서가 있는 연속 변수가 대표적이다.
- **범주형 가로축에는 쓰지 않는다.**
- **y축은 잘라도 된다.** 막대그림과 반대다. 선그림에서 읽는 것은 길이가 아니라 기울기이기 때문이다.
- **여러 계열을 겹칠 때**는 강조와 배경을 나누고, 척도가 다르면 두 번째 축 대신 지수화나 로그 축을 쓴다.

다음 절의 **[계단 그림과 면적 그림](step_area.md)**은 선그림의 두 변형이다. 값이 계단처럼 바뀔 때와, 여러 계열의 합과 구성을 함께 보고 싶을 때 쓴다.
