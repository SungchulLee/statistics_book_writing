# 평균, 중앙값, 최빈값

## 개요

대출 신청자 $50{,}000$ 명의 평균 소득은 $68{,}760$ 달러다. 그런데 열 명 가운데 여섯 명 가까이가 이 값에 못 미친다. 평균이라면 절반쯤은 그 위에 있어야 할 것 같다.

**왜 절반이 넘는 사람이 「평균 이하」인가? 이 가운데 보통 사람의 소득을 한 수로 말하려면 무엇을 써야 하는가?**

중심경향 측도(measure of central tendency)는 자료 분포의 중심을 찾아내어 자료를 하나의 대푯값으로 요약한다. 가장 널리 쓰이는 세 가지 측도는 **평균**, **중앙값**, **최빈값**이다. 각각 고유한 성질과 장단점이 있어 서로 다른 상황에 적합하다.

---

## 1. 평균

평균(산술평균)은 모든 값을 더해 개수로 나눈 값이다.

<div class="defn" markdown>

### 정의 1. 평균 { .dfn }

**평균**(mean, 산술평균 arithmetic mean)은 값을 모두 더해 개수로 나눈 것이고, 확률변수에서는 그 자리를 기댓값(expected value)이 맡는다.

$$
\begin{array}{lllll}
\text{모평균} && \mu &=& \displaystyle\frac{\sum_{i=1}^N x_i}{N} \\[10pt]
\text{표본평균} && \bar{x} &=& \displaystyle\frac{\sum_{i=1}^n x_i}{n} \\[10pt]
\text{기댓값} && \mathbb{E}[X] &=& \displaystyle\sum_i x_i \, \mathbb{P}(X = x_i) \quad \text{(이산)} \\[6pt]
&&& =& \displaystyle\int_{-\infty}^{\infty} x \, f_X(x) \, dx \quad \text{(연속)}
\end{array}
$$

</div>

### 다섯 수의 산술평균

자료 70, 85, 90, 95, 100에 대해

$$
\bar{x} = \frac{70 + 85 + 90 + 95 + 100}{5} = \frac{440}{5} = 88
$$

### 균형점으로서의 평균

<div class="thmbox" markdown>

### 정리 1. 평균은 유일한 균형점이고 제곱편차를 최소화한다 { .thm }

자료 $x_1, \ldots, x_n$ 과 임의의 수 $a$ 에 대해

$$
\sum_{i=1}^{n} (x_i - a) = 0 \quad \Longleftrightarrow \quad a = \bar x
$$

이고, 또

$$
\bar x = \arg\min_{a}\ \sum_{i=1}^{n} (x_i - a)^2
$$

이다. 곧 평균은 **편차의 합을 0 으로 만드는 유일한 값**이자 **제곱편차의 합을 가장 작게 하는 값**이다.

</div>

??? proof "증명"

    **균형점.** 합을 풀어 쓰면 $a$ 에 대한 일차식이다.

    $$
    \sum_{i=1}^{n}(x_i - a) = \sum_i x_i - na = n(\bar x - a)
    $$

    $n > 0$ 이므로 이것이 0 인 것과 $a = \bar x$ 인 것이 같다. **유일성이 일차식이라는 데서 바로 나온다.**

    **최소점.** 제곱편차의 합을 $\bar x$ 를 끼워 넣어 전개한다.

    $$
    \sum_i (x_i - a)^2 = \sum_i \bigl[(x_i - \bar x) + (\bar x - a)\bigr]^2
    = \sum_i (x_i - \bar x)^2 + 2(\bar x - a)\underbrace{\sum_i (x_i - \bar x)}_{=\,0} + n(\bar x - a)^2
    $$

    가운데 항이 **앞에서 보인 균형점 성질 때문에** 사라지므로

    $$
    \sum_i (x_i - a)^2 = \sum_i (x_i - \bar x)^2 + n(\bar x - a)^2
    $$

    다. 첫 항은 $a$ 와 무관하고 둘째 항은 제곱이라 음수가 될 수 없으므로, 합은 $a = \bar x$ 에서만 최소다. $\square$

    **두 성질이 같은 한 줄에 걸려 있다.** 편차의 합이 0 이라는 것이 전개식의 교차항을 지우고, 그 덕에 "평균에서 벗어난 만큼 제곱으로 손해"라는 꼴이 남는다. 이 분해는 다음 쪽의 분산과 10장 분산분석(analysis of variance)의 제곱합(sum of squares) 분해에서 되풀이해 쓰인다.

    평균이 자료의 **무게중심**이라는 말의 내용도 이것이다. 받침점을 $\bar x$ 에 두면 왼쪽 토크 $\sum_{x_i < \bar x}(\bar x - x_i)$ 와 오른쪽 토크 $\sum_{x_i > \bar x}(x_i - \bar x)$ 가 정확히 같아진다.

### 평균: 소득 보기

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 무게중심은 한가운데가 아니다. 대출 신청자 $50{,}000$명의 소득 자료에 평균을 세로선으로 긋는다.

**(1)** 평균이 $\sum_i (x_i - c) = 0$을 만족하는 **유일한** $c$임을 보이고, "무게중심"이라는 말이 뜻하는 바를 적으시오.

**(2)** 그렇다면 평균의 왼쪽과 오른쪽에 자료가 반씩 있는가. 이 자료에서 평균보다 작은 관측의 비율을 구하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** $h(c) = \sum_{i=1}^n (x_i - c)$는 $c$의 **일차함수**다.

    $$
    h(c) = \sum_i x_i - nc
    $$

    기울기가 $-n \ne 0$이므로 $h$는 순감소(strictly decreasing)함수이고 영점이 정확히 하나다. 그 영점은

    $$
    \sum_i x_i - nc = 0 \;\Longleftrightarrow\; c = \frac{1}{n}\sum_i x_i = \bar x
    $$

    다. **평균은 편차의 합을 $0$으로 만드는 유일한 점이다.**

    물리로 읽으면 이렇다. 수직선 위 $x_i$마다 무게 $1$의 추를 매달고 받침대를 $c$에 두면, 추 하나가 주는 돌림힘(토크)이 $x_i - c$이고 전체 돌림힘이 $h(c)$다. 받침대가 균형을 이루는 자리가 곧 $h(c) = 0$인 자리, 곧 평균이다. 합을 왼쪽과 오른쪽으로 갈라 적으면

    $$
    \sum_{x_i < \bar x} (\bar x - x_i) \;=\; \sum_{x_i > \bar x} (x_i - \bar x)
    $$

    로, **양쪽 토크가 정확히 같다.**

    **(2) 해석적으로.** 위 등식이 말하는 것은 **거리의 합**이 같다는 것이지 **개수**가 같다는 것이 아니다. 개수를 반으로 가르는 것은 중앙값의 일이다. 오른쪽으로 치우친 자료에서는 오른쪽 소수가 아주 멀리 있어 큰 토크를 내므로, 왼쪽은 **많은 수가 가까이** 모여 균형을 맞춘다. 따라서

    $$
    \#\{x_i < \bar x\} > \frac{n}{2}
    $$

    가 되리라 예상된다. 얼마나 넘는지는 자료가 정한다 — 수로 재어 보자.

    **(3) 수치적으로.**

    ```python
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    import matplotlib.pyplot as plt

    # 그림에 한글을 쓰므로 한글 글꼴을 지정한다. 후보를 늘어놓으면 matplotlib 가
    # 설치된 첫 번째를 집으므로, 리눅스('NanumGothic')·맥('Apple SD Gothic Neo')·
    # 윈도우('Malgun Gothic')에서 코드를 고치지 않고 그대로 돌릴 수 있다.
    # 글꼴을 바꾸면 마이너스 기호가 깨지므로 unicode_minus 도 함께 꺼 준다.
    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    url = 'https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/loans_income.csv'
    loans_data = pd.read_csv(url)

    mean_income = loans_data['x'].mean()

    fig, ax = plt.subplots(figsize=(12, 3))
    # density=True 라서 y축이 밀도다. 소득 자료의 밀도는 1e-5 규모이므로
    # 아래 세로선의 높이 1.6e-5 도 그 척도에 맞춘 값이다.
    ax.hist(loans_data['x'], bins=20, density=True, alpha=0.35,
            color="#1565C0", edgecolor="white")
    # 평균 위치에 세로선을 긋는다. (x, x)와 (0, 높이)를 이어 그린 것이다.
    ax.plot([mean_income, mean_income], [0, 1.6e-5], "--",
            color="#E65100", lw=2, label="평균")
    ax.legend()
    ax.set_title("소득 자료의 히스토그램과 평균")
    ax.set_xlabel("소득 (달러)")
    ax.set_ylabel("밀도")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("mean_median_mode_44.png", dpi=170, facecolor="white",
                bbox_inches="tight")
    ```

    ![소득 자료의 히스토그램과 평균](./img/mean_median_mode_44.png)

    주황 세로선이 평균이다. 이제 그 선이 정말 균형점인지 재어 본다.

    ```python
    import numpy as np
    import pandas as pd

    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists'
           '/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/loans_income.csv')
    income = pd.read_csv(url)['x'].values.astype(float)
    m = income.mean()
    dev = income - m

    print(f"n = {len(income):,},  평균 {m:,.2f}")
    print(f"편차의 합 = {dev.sum():.3e}   (0 이어야 한다)")
    print(f"  자료 규모로 나눈 상대오차 = {abs(dev.sum()) / np.abs(income).sum():.1e}")
    print(f"왼쪽 토크  sum(m - x),  x < m : {(m - income[income < m]).sum():>15,.0f}")
    print(f"오른쪽 토크 sum(x - m),  x > m : {(income[income > m] - m).sum():>15,.0f}")

    below, above = np.sum(income < m), np.sum(income > m)
    print(f"\n평균 미만 {below:,}명 ({below / len(income):.2%})")
    print(f"평균 초과 {above:,}명 ({above / len(income):.2%})")
    print(f"중앙값 {np.median(income):,.0f} 은 평균보다 {m - np.median(income):,.0f} 작다")
    ```

    출력:

    ```
    n = 50,000,  평균 68,760.52
    편차의 합 = -6.217e-08   (0 이어야 한다)
      자료 규모로 나눈 상대오차 = 1.8e-17
    왼쪽 토크  sum(m - x),  x < m :     640,946,246
    오른쪽 토크 sum(x - m),  x > m :     640,946,246

    평균 미만 28,811명 (57.62%)
    평균 초과 21,189명 (42.38%)
    중앙값 62,000 은 평균보다 6,761 작다
    ```

    **(1)이 그대로 확인된다.** 편차의 합이 $-6.2 \times 10^{-8}$인데, 소득 총액이 $34$억 달러 규모임을 생각하면 상대오차가 $1.8 \times 10^{-17}$로 **배정밀도 부동소수점의 한계 그 자체**다. 수학적으로는 정확히 $0$이고, 남은 것은 $50{,}000$번 더하는 동안 쌓인 반올림 오차뿐이다.

    **양쪽 토크가 $640{,}946{,}246$으로 마지막 자리까지 같다.** 이것이 "무게중심"의 정확한 내용이다.

    **그런데 개수는 전혀 반반이 아니다.** 평균 미만이 $28{,}811$명($57.62\%$), 평균 초과가 $21{,}189$명($42.38\%$)이다. **대출 신청자 열 명 가운데 여섯 명 가까이가 "평균 소득"에 못 미친다.** 이상한 일이 아니라 (2)에서 예상한 그대로다. 오른쪽 꼬리의 소수가 아주 멀리 떨어져 큰 토크를 내므로, 왼쪽에서는 가까이 모인 다수가 그 토크를 받아 내야 한다.

    **그래서 "평균보다 못 번다"는 말은 생각보다 흔한 처지다.** 반을 가르는 값을 알고 싶으면 평균이 아니라 중앙값을 물어야 하며, 여기서는 $62{,}000$달러로 평균보다 $6{,}761$달러 낮다. 다음 보기가 이 차이를 다룬다.

---

<div class="storybox" markdown>

**그림으로 보는 통계학 1.** 평균인은 아무도 아니다

정리 1 은 평균이 **균형점**이고 제곱편차를 최소로 한다고 말한다. 자료를 요약하는 수로서
흠잡을 데가 없다. 그런데 그 수를 **실재하는 누군가**로 읽기 시작하면 사정이 달라진다.
그 읽기를 처음 크게 밀어붙인 사람이 있다.

$1835$ 년, 벨기에의 천문학자 출신 **아돌프 케틀레**가 「**평균인**」을 내놓는다. 그가
한 일은 천문학의 연장을 사람에게 들이댄 것이었다. 별의 위치를 여러 번 재면 측정값이
참값 둘레에 정규곡선으로 흩어진다 — 그렇다면 스코틀랜드 병사 $5{,}738$ 명의 가슴둘레가
같은 곡선을 그리는 것은 무슨 뜻인가. 케틀레의 답은 대담했다. **자연이 겨눈 표준적인
사람이 있고, 우리 각자는 그것을 빗맞힌 오차**라는 것이다.

이 생각은 힘이 셌다. 사람의 몸과 행동에 수를 들이대는 일이 그때 시작되었고, 오늘 쓰는
체질량지수도 그가 만든 것이다. 골턴이 정규곡선을 유전으로 가져간 것도 케틀레를 읽고
나서다. 그런데 「평균인」이라는 말을 글자 그대로 받으면 곧 이상해진다.

$1952$ 년에 미 공군의 **길버트 대니얼스**가 그것을 재어 보았다. 조종석이 조종사들에게
맞지 않는다는 문제를 맡은 그는 조종사 $4{,}063$ 명의 몸을 열 군데 쟀다. 그리고 치수마다
**가운데 $30\%$** 를 「평균」이라 부른 뒤, **열 가지 모두에서 평균인 사람**을 세었다.

$$
\textbf{0 명이었다.}
$$

<figure markdown>
  ![왼쪽은 함께 따지는 치수의 개수에 따라 「모든 치수에서 평균」인 사람의 비율이 로그 척도로 떨어지는 그림. 치수 하나면 30%, 셋이면 2.7-5.3%, 열이면 0.0006-0.03% 다. 오른쪽은 4,063 명 가운데 기대되는 사람 수로, 치수 일곱쯤에서 한 명 아래로 내려간다](./img/average_man.png){ width=1000 }
  <figcaption markdown>치수마다 「가운데 $30\%$ 안」을 평균이라 불렀다. 네 곡선은 치수들이 서로 얼마나 상관되어 있는지를 바꾼 것인데, **세게 묶어도($\rho = 0.7$) 열 치수에서 한두 명**이다. 대니얼스의 측정 자료가 아니라, 치수끼리의 상관이 모두 $\rho$ 인 정규 모형에서 모의로 그렸다.</figcaption>
</figure>

**$0$ 명은 운이 나빠서가 아니라 산수다.** 치수 하나에서 평균일 확률이 $0.3$ 이면 둘 다
평균일 확률은 그보다 작고, 치수를 하나 더할 때마다 자릿수가 떨어진다. 왼쪽 그림의
직선이 그것이다. 사람의 치수들이 서로 상관되어 있으니 독립보다는 낫지만, $\rho = 0.5$
로 잡아도 $4{,}063$ 명 가운데 $0.2$ 명이다.

**그래서 평균은 한 방향으로만 읽어야 한다.** 정리 1 이 보장하는 것은 「이 수가 자료를
가장 잘 대표한다」가 아니라 「**이 수에서 잰 제곱편차의 합이 가장 작다**」는 것뿐이다.
평균 가슴둘레는 병사들을 요약하지만, 그 둘레를 가진 병사가 전형적인 병사라는 뜻은
아니다. 하물며 치수를 열 개 묶으면 **그런 병사는 아예 없다.**

뒷이야기가 좋다. 대니얼스의 결론을 받아들인 공군은 「평균 조종사에 맞춘 조종석」을
버리고 **조절되는 좌석**을 요구했다. 오늘 자동차의 좌석과 사이드미러가 움직이는 것이
그 계보다. 평균에 맞추기를 포기하고 **각자에게 맞추기**로 한 것이다.

_확인한 곳 — 케틀레가 $1835$ 년 『인간과 그 능력의 발달에 관하여』에서 「평균인(l'homme moyen)」을 내놓았고 스코틀랜드 병사의 가슴둘레 자료를 그 근거로 든 것, 체질량지수가 그의 이름을 딴 것은 통계사에서 거듭 다루어져 온 것이다 · 길버트 대니얼스가 $1952$ 년 미 공군 보고서에서 조종사 $4{,}063$ 명을 열 가지 치수로 재어 모두에서 평균인 사람이 하나도 없음을 보였고 그것이 조절식 조종석으로 이어졌다는 것도 그렇다 · 그림의 비율은 이 쪽에서 직접 모의로 쟀다_

</div>

## 2. 중앙값

<div class="defn" markdown>

### 정의 2. 중앙값 { .dfn }

**중앙값**(median)은 자료를 오름차순으로 정렬했을 때

- $n$ 이 홀수이면 $\dfrac{n+1}{2}$ 번째 위치의 값,
- $n$ 이 짝수이면 가운데 두 값의 평균

이다. 자료를 같은 크기의 두 절반으로 나눈다.

</div>

<div class="thmbox" markdown>

### 정리 2. 중앙값은 절대편차를 최소화한다 { .thm }

자료 $x_1, \ldots, x_n$ 에 대해

$$
\text{중앙값} \in \arg\min_{a}\ \sum_{i=1}^{n} \lvert x_i - a \rvert
$$

이다. 평균이 **제곱**편차를 최소화하는 자리에, 중앙값은 **절대**편차를 최소화한다.

</div>

??? proof "증명"

    $g(a) = \sum_i \lvert x_i - a\rvert$ 가 $a$ 를 조금 움직일 때 어떻게 변하는지 본다. $a$ 가 자료점이 아닌 자리에 있으면 $\lvert x_i - a\rvert$ 의 미분이 $x_i > a$ 에서 $-1$, $x_i < a$ 에서 $+1$ 이므로

    $$
    g'(a) = \#\{i : x_i < a\} - \#\{i : x_i > a\}
    $$

    다. **기울기가 "오른쪽에 몇 개, 왼쪽에 몇 개"의 차이로만 적힌다** — 값이 얼마나 먼지는 들어오지 않는다.

    $a$ 를 왼쪽 끝에서 오른쪽으로 밀어 보자. 처음에는 모든 자료가 오른쪽에 있으므로 $g' = -n < 0$ 으로 줄어든다. 자료점을 하나 지날 때마다 왼쪽 개수가 하나 늘고 오른쪽이 하나 줄어 기울기가 2 씩 올라간다. 기울기가 음에서 양으로 바뀌는 자리, 곧 **양쪽 개수가 뒤집히는 자리**가 최소점이고 그것이 중앙값이다.

    $n$ 이 홀수이면 가운데 점에서 $g' $ 의 부호가 바뀌어 최소점이 그 한 점이다. $n$ 이 짝수이면 가운데 두 점 사이에서 왼쪽 개수와 오른쪽 개수가 같아 $g' = 0$ 이므로 **그 구간 전체가 최소점**이다. 관례로 그 구간의 중점을 택한 것이 정의 2 의 "가운데 두 값의 평균"이다. $\square$

    **이상치(outlier)에 로버스트한 까닭이 기울기 식에 적혀 있다.** 자료 하나를 아무리 멀리 옮겨도 기울기에 주는 기여는 $\pm 1$ 로 변하지 않는다. 반면 평균의 최소화 조건에는 값이 그대로 들어가므로 한 점을 멀리 옮기면 최소점이 끌려간다. 보기 3 이 그 차이를 수로 보여 준다.

    가중치가 붙은 판도 같은 논법이다. 개수를 세는 자리에 가중치를 더하면 "누적 가중치가 절반에 이르는 값"이 나오고, 그것이 가중중앙값이다(보기 6).

### 홀수 개면 가운데 값이 중앙값이다

자료 70, 85, 90, 95, 100(홀수 개)에 대해 중앙값 = 90이다.

자료 70, 85, 90, 95(짝수 개)에 대해 중앙값 $= (85 + 90)/2 = 87.5$이다.

### 중앙값 대 평균: 소득 자료

<div class="exbox" markdown>

**보기 2.** <span class="diff easy" title="쉬움"></span> 평균과 중앙값은 얼마나 멀어질 수 있는가. 소득 자료에서 평균이 중앙값보다 $6{,}761$달러 크다.

**(1)** 어떤 분포에서나 $\lvert \mu - m \rvert \le \sigma$임을 보이시오($m$은 중앙값).

**(2)** 소득 자료와 치우친 분포 여럿에서 비 $\lvert \mu - m \rvert / \sigma$를 재어, 이 부등식이 얼마나 빡빡한지 보시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 세 스텝이면 된다.

    **첫째 스텝 — 옌센.** 절댓값은 볼록함수이므로 $\lvert \mathbb{E}[Y] \rvert \le \mathbb{E}\lvert Y \rvert$다. $Y = X - m$으로 두면

    $$
    \lvert \mu - m \rvert = \lvert \mathbb{E}[X - m] \rvert \le \mathbb{E}\lvert X - m \rvert
    $$

    이다.

    **둘째 스텝 — 중앙값의 최소성.** 중앙값은 $c \mapsto \mathbb{E}\lvert X - c\rvert$를 최소화한다. 정리 2(표본판은 연습문제 4)의 논법을 분포로 옮긴 것으로, 연속분포라면 $\frac{d}{dc}\mathbb{E}\lvert X - c\rvert = 2F(c) - 1$ 이 $F(c) = 1/2$ 에서 부호를 바꾼다. 특히 $c = \mu$를 넣은 값보다 작거나 같으므로

    $$
    \mathbb{E}\lvert X - m \rvert \le \mathbb{E}\lvert X - \mu \rvert
    $$

    이다.

    **셋째 스텝 — 코시–슈바르츠(또는 옌센).** $\mathbb{E}\lvert Z \rvert \le \sqrt{\mathbb{E}[Z^2]}$이므로 $Z = X - \mu$에서

    $$
    \mathbb{E}\lvert X - \mu \rvert \le \sqrt{\mathbb{E}\left[(X-\mu)^2\right]} = \sigma
    $$

    이다. 셋을 이으면

    $$
    \lvert \mu - m \rvert \;\le\; \mathbb{E}\lvert X - m \rvert \;\le\; \mathbb{E}\lvert X - \mu \rvert \;\le\; \sigma
    $$

    로 **$\lvert \mu - m \rvert \le \sigma$** 가 증명된다. 분산이 유한하기만 하면 모양에 아무 조건이 없다. 치우쳐도, 봉우리가 여럿이어도, 이산이어도 성립한다.

    **세 부등식이 모두 등호가 되어야 $\lvert \mu - m\rvert = \sigma$다.** 마지막 등호는 $\lvert X - \mu \rvert$가 상수일 때, 곧 $X$가 $\mu \pm \sigma$ 두 값만 갖는 분포일 때 성립한다. 그런데 그런 분포의 평균이 $\mu$이려면 두 값의 확률이 $1/2$씩으로 같아야 하고, 그러면 정의 2 의 관례(가운데 두 값의 평균)로 중앙값이 $m = \mu$가 되어 좌변이 $0$이다. **그러므로 $\sigma$라는 상한에 실제로 닿지는 못한다. 그러나 얼마든지 가까이 갈 수는 있다.** 베르누이$(p)$에서 $p$를 $1/2$보다 조금 크게 잡으면 $\mu = p$, $m = 1$, $\sigma = \sqrt{p(1-p)}$이므로 $\lvert\mu - m\rvert/\sigma = \sqrt{(1-p)/p} \to 1$ ($p \downarrow 1/2$)이다. 곧 상수 $1$은 더 줄일 수 없다. 다만 아래 표의 분포들은 $0.41$에도 이르지 못한다.

    **(2) 수치적으로.** 먼저 아래 첫 코드가 평균과 중앙값을 재고, 이어서 비를 계산한다.

    ```python
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    url = 'https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/loans_income.csv'
    loans_data = pd.read_csv(url)

    # 같은 자료에 평균과 중앙값을 함께 표시한다.
    # 오른쪽으로 치우친 분포에서는 평균이 중앙값보다 오른쪽에 놓인다.
    # 긴 오른쪽 꼬리가 평균만 끌어당기기 때문이다.
    mean_income = loans_data['x'].mean()
    median_income = loans_data['x'].median()

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.hist(loans_data['x'], bins=20, density=True, alpha=0.35,
            color="#1565C0", edgecolor="white")
    ax.plot([mean_income, mean_income], [0, 1.6e-5], "--",
            color="#E65100", lw=2, label="평균")
    ax.plot([median_income, median_income], [0, 1.6e-5], "--",
            color="#33691E", lw=2, label="중앙값")
    ax.legend()
    ax.set_title("소득 자료의 히스토그램과 평균, 중앙값")
    ax.set_xlabel("소득 (달러)")
    ax.set_ylabel("밀도")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("mean_median_mode_87.png", dpi=170, facecolor="white",
                bbox_inches="tight")

    print(f"평균   {mean_income:>9,.0f}")
    print(f"중앙값 {median_income:>9,.0f}")
    print(f"차이   {mean_income - median_income:>9,.0f}  (양수 = 오른쪽 꼬리)")
    ```

    출력:

    ```
    평균      68,761
    중앙값    62,000
    차이       6,761  (양수 = 오른쪽 꼬리)
    ```

    ![소득 자료의 히스토그램과 평균, 중앙값](./img/mean_median_mode_87.png)

    차이 $6{,}761$달러가 큰 것인지 작은 것인지는 산포와 견주어야 알 수 있다. (1)의 부등식이 그 기준을 준다.

    ```python
    import numpy as np
    import pandas as pd
    from scipy import stats

    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists'
           '/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/loans_income.csv')
    income = pd.read_csv(url)['x'].values.astype(float)
    mu, me, sd = income.mean(), np.median(income), income.std(ddof=1)
    print(f"소득 자료 : 평균 {mu:,.2f}  중앙값 {me:,.2f}  표준편차 {sd:,.2f}")
    print(f"            |평균 - 중앙값| / 표준편차 = {abs(mu - me) / sd:.6f}   (1 이하여야 한다)")

    dists = {
        "정규(0,1)": stats.norm(),
        "지수(1)": stats.expon(),
        "로그정규(1)": stats.lognorm(s=1),
        "카이제곱(1)": stats.chi2(1),
        "파레토(3)": stats.pareto(3),
        "감마(0.2)": stats.gamma(0.2),
        "베타(0.1, 5)": stats.beta(0.1, 5),
    }
    print(f"\n{'분포':>12}{'평균':>12}{'중앙값':>12}{'표준편차':>12}{'|mu-m|/sigma':>14}")
    for name, d in dists.items():
        mu_, me_, sd_ = d.mean(), d.median(), np.sqrt(d.var())
        print(f"{name:>12}{mu_:>12.6f}{me_:>12.6f}{sd_:>12.6f}{abs(mu_ - me_) / sd_:>14.6f}")
    ```

    출력:

    ```
    소득 자료 : 평균 68,760.52  중앙값 62,000.00  표준편차 32,872.04
                |평균 - 중앙값| / 표준편차 = 0.205662   (1 이하여야 한다)

              분포          평균         중앙값        표준편차  |mu-m|/sigma
         정규(0,1)    0.000000    0.000000    1.000000      0.000000
           지수(1)    1.000000    0.693147    1.000000      0.306853
         로그정규(1)    1.648721    1.000000    2.161197      0.300168
         카이제곱(1)    1.000000    0.454936    1.414214      0.385418
          파레토(3)    1.500000    1.259921    0.866025      0.277219
         감마(0.2)    0.200000    0.020746    0.447214      0.400823
      베타(0.1, 5)    0.019608    0.000130    0.056137      0.346967
    ```

    **마지막 열이 모두 $1$보다 작다.** 부등식이 여덟 경우에서 모두 성립한다. 대칭인 정규분포는 $\mu = m$이라 $0$이고, 소득 자료는 $0.206$, 나머지 여섯 분포는 왜도에 따라 $0.277$에서 $0.401$ 사이에 놓인다.

    **그런데 어느 것도 $1$ 근처에 가지 않는다.** 꼬리가 아주 두꺼운 파레토(3)도 $0.277$이고, 형상모수(shape parameter)가 $0.2$로 극단적으로 치우친 감마조차 $0.401$이다. 한쪽으로 쏠린 베타$(0.1, 5)$도 $0.347$에 그친다. **$\lvert\mu - m\rvert \le \sigma$는 참이지만 이 표의 분포들에게는 아주 느슨한 부등식**이다. 상수 $1$에 다가가는 것은 (1)에서 본 베르누이처럼 확률이 두 점에 거의 반씩 갈린 분포이고, 이 표의 매끄러운 분포들은 그 근처에 가지 않는다.

    실용적으로 읽으면 이렇다.

    - **$\lvert\mu - m\rvert$가 $\sigma$의 절반을 넘으면 의심해야 한다.** 위 표에서 보듯 흔한 치우친 분포들도 가장 큰 것이 감마$(0.2)$의 $0.401$이다. 연속이고 봉우리가 하나인 자료에서 비가 $0.5$를 넘는다면 자료 오류나 특이한 분포를 먼저 의심할 일이다. 0/1 자료처럼 값이 몇 개뿐인 이산자료는 예외다 — (1)의 베르누이가 그렇다.
    - **소득 자료의 $0.206$은 "뚜렷하지만 극단적이지는 않은" 왜도다.** 평균과 중앙값이 $6{,}761$달러 벌어졌어도 산포 $32{,}872$달러에 견주면 $20\%$다.
    - **$\mu - m$만 보고 왜도(skewness)를 말할 수 없다.** 단위가 붙은 양이므로 반드시 $\sigma$로 나누어야 비교가 된다. 이 비 자체가 **비모수적 왜도 측도**로 쓰이기도 한다.

    한 가지 주의. **$\mu - m$의 부호는 왜도의 방향을 보장하지 않는다.** "평균이 중앙값보다 크면 오른쪽으로 치우쳤다"는 경험칙은 대개 맞지만 반례가 있으며, 보기 8 에서 하나 만들어 본다.

### 중앙값은 이상치에 로버스트하다

처음에 나온 자료에 아주 큰 값을 더해 본다. 중앙값은 평균보다 극단값의 영향을 훨씬 덜 받는다. 소득 자료에 이상치를 추가해 보면 이를 확인할 수 있다.

<div class="exbox" markdown>

**보기 3.** <span class="diff easy" title="쉬움"></span> 이상치 스무 개가 평균을 얼마나 미는가. 소득 자료 $50{,}000$개에 $2{,}000$만 달러짜리 $20$개를 더한다. 전체의 $0.04\%$다.

**(1)** 관측 $n$개의 평균이 $\bar x$일 때 값 $M$인 관측 $k$개를 더하면 평균이 정확히 얼마만큼 움직이는지 식으로 적고, 이 자료에 넣어 수를 구하시오.

**(2)** 같은 변화가 중앙값에는 왜 거의 영향을 주지 못하는지 **순서통계량의 색인**으로 설명하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 새 평균은

    $$
    \bar x_{\text{new}} = \frac{n\bar x + kM}{n + k}
    $$

    이므로 이동량은

    $$
    \bar x_{\text{new}} - \bar x = \frac{n\bar x + kM - (n+k)\bar x}{n+k} = \frac{k\,(M - \bar x)}{n + k}
    $$

    다. **이동량이 $M$에 비례한다.** $M$을 두 배로 키우면 이동도 (거의) 두 배가 된다. 이것이 "평균의 붕괴점이 $0$"이라는 말의 정량적 내용이다(연습문제 6).

    여기에 $n = 50{,}000$, $k = 20$, $M = 2{,}000$만, $\bar x = 68{,}760.52$를 넣으면

    $$
    \frac{20 \times (20{,}000{,}000 - 68{,}760.52)}{50{,}020} = \frac{20 \times 19{,}931{,}239.48}{50{,}020} = 7{,}969.31
    $$

    이다. 새 평균은 $68{,}760.52 + 7{,}969.31 = 76{,}729.83$, 곧 $11.6\%$ 증가다.

    **(2) 해석적으로.** 중앙값은 **값이 아니라 자리**를 본다. 원자료는 $n = 50{,}000$(짝수)이므로 중앙값이

    $$
    \frac{x_{(25{,}000)} + x_{(25{,}001)}}{2}
    $$

    이다. 더한 $20$개는 모두 자료의 최댓값보다 크므로 정렬하면 맨 끝 $20$자리를 차지한다. 그러므로 **원래 관측들의 상대 순서는 전혀 바뀌지 않고**, 중앙값의 색인만 $n' = 50{,}020$에 맞추어

    $$
    \frac{x_{(25{,}010)} + x_{(25{,}011)}}{2}
    $$

    로 열 칸 올라간다. 열 칸 올라간 자리의 값이 원래 자리의 값과 얼마나 다른가 — 그것이 중앙값이 받는 충격의 전부이며, 이상치의 **크기**와는 아무 상관이 없다. $M$을 $10^{30}$으로 바꾸어도 중앙값은 똑같다. 소득 자료는 $62{,}000$달러 근처에 같은 값이 빽빽이 쌓여 있어 열 칸을 올라가도 값이 그대로다.

    **(3) 수치적으로.**

    ```python
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    url = 'https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/loans_income.csv'
    loans_data = pd.read_csv(url)
    income_data = loans_data['x'].values

    # --- 1부: 원자료 ---
    mean_income = income_data.mean()
    median_income = np.median(income_data)

    fig, (hist_ax, box_ax) = plt.subplots(1, 2, figsize=(12, 3))
    fig.suptitle("원자료", fontsize=16)

    n, bin_edges, _ = hist_ax.hist(income_data, bins=20, density=True, alpha=0.5,
                                    color="#DCEBFB", edgecolor="#1565C0")
    hist_ax.plot([mean_income, mean_income], [0, n.max()], "--",
                 color="#E65100", lw=2, label="평균")
    hist_ax.plot([median_income, median_income], [0, n.max()], "--",
                 color="#33691E", lw=2, label="중앙값")
    hist_ax.legend()
    hist_ax.set_title("히스토그램")
    hist_ax.set_xlabel("소득 (달러)")
    hist_ax.set_ylabel("밀도")

    box_ax.boxplot(income_data, vert=False, patch_artist=True)
    box_ax.set_title("상자그림")
    box_ax.set_xlabel("소득 (달러)")

    for ax in (hist_ax, box_ax):
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig("mean_median_mode_117_0.png", dpi=170, facecolor="white",
                bbox_inches="tight")

    # --- 2부: 이상치를 넣는다 ---
    # 5만 개 자료에 2천만 달러짜리 20개를 더한다. 전체의 0.04%에 불과하다.
    # 그런데도 평균은 크게 밀리고 중앙값은 사실상 그대로다.
    outliers = np.array([20_000_000] * 20)
    data_with_outliers = np.concatenate((income_data, outliers))

    mean_outliers = data_with_outliers.mean()
    median_outliers = np.median(data_with_outliers)

    fig, (hist_ax, box_ax) = plt.subplots(1, 2, figsize=(12, 3))
    fig.suptitle("이상치를 넣은 뒤", fontsize=16)

    # 구간 경계를 원자료와 똑같이 맞춘다. 그래야 두 히스토그램을 나란히 견줄 수 있다.
    # 이상치는 이 구간 밖이라 막대로는 보이지 않고, 평균선의 이동으로만 드러난다.
    n, bin_edges, _ = hist_ax.hist(data_with_outliers, bins=bin_edges,
                                    density=True, alpha=0.5,
                                    color="#DCEBFB", edgecolor="#1565C0")
    hist_ax.plot([mean_outliers, mean_outliers], [0, n.max()], "--",
                 color="#E65100", lw=2, label="평균")
    hist_ax.plot([median_outliers, median_outliers], [0, n.max()], "--",
                 color="#33691E", lw=2, label="중앙값")
    hist_ax.legend()
    hist_ax.set_title("히스토그램")
    hist_ax.set_xlabel("소득 (달러)")
    hist_ax.set_ylabel("밀도")

    box_ax.boxplot(data_with_outliers, vert=False, patch_artist=True)
    box_ax.set_title("상자그림")
    box_ax.set_xlabel("소득 (달러)")

    for ax in (hist_ax, box_ax):
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig("mean_median_mode_117_1.png", dpi=170, facecolor="white",
                bbox_inches="tight")

    # 이상치 20개(전체의 0.04%)가 두 측도를 각각 얼마나 움직였는가
    print(f"{'':10}{'원자료':>14}{'이상치 추가 후':>18}{'변화율':>10}")
    print(f"{'평균':10}{mean_income:>14,.0f}{mean_outliers:>18,.0f}"
          f"{(mean_outliers/mean_income - 1):>9.1%}")
    print(f"{'중앙값':10}{median_income:>14,.0f}{median_outliers:>18,.0f}"
          f"{(median_outliers/median_income - 1):>9.1%}")
    ```

    출력:

    ```
                         원자료          이상치 추가 후       변화율
    평균                68,761            76,730    11.6%
    중앙값               62,000            62,000     0.0%
    ```

    ![원자료의 히스토그램과 상자그림](./img/mean_median_mode_117_0.png)

    ![이상치를 넣은 뒤의 히스토그램과 상자그림](./img/mean_median_mode_117_1.png)

    이상치를 넣으면 평균은 극적으로 이동하지만 중앙값은 거의 변하지 않는다. 그 이동량이 (1)의 식과 맞는지 확인한다.

    ```python
    import numpy as np
    import pandas as pd

    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists'
           '/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/loans_income.csv')
    income = pd.read_csv(url)['x'].values.astype(float)
    n, k, M = len(income), 20, 20_000_000.0
    xbar = income.mean()
    shifted = np.concatenate([income, np.full(k, M)])

    pred = k * (M - xbar) / (n + k)
    print(f"예측 이동량 k(M - xbar)/(n+k) = {pred:,.4f}")
    print(f"실제 이동량                  = {shifted.mean() - xbar:,.4f}")
    print(f"새 평균 {shifted.mean():,.4f}  ({shifted.mean() / xbar - 1:.2%} 증가)")

    # 이상치 크기를 키우면 이동량도 비례해서 커진다.
    print(f"\n{'M':>14}{'예측 이동량':>16}{'실제 이동량':>16}{'중앙값':>12}")
    for Mi in (2e7, 2e8, 2e9, 1e30):
        q = np.concatenate([income, np.full(k, Mi)])
        print(f"{Mi:>14.1e}{k * (Mi - xbar) / (n + k):>16.4e}{q.mean() - xbar:>16.4e}"
              f"{np.median(q):>12,.0f}")

    # 중앙값은 색인만 옮겨 간다.
    srt, srt2 = np.sort(income), np.sort(shifted)
    print(f"\n원자료 n = {n}:   x_({n // 2}) = {srt[n // 2 - 1]:,.0f},"
          f"  x_({n // 2 + 1}) = {srt[n // 2]:,.0f}   -> 중앙값 {np.median(income):,.0f}")
    m2 = len(shifted)
    print(f"이후   n = {m2}: x_({m2 // 2}) = {srt2[m2 // 2 - 1]:,.0f},"
          f"  x_({m2 // 2 + 1}) = {srt2[m2 // 2]:,.0f}   -> 중앙값 {np.median(shifted):,.0f}")
    print(f"62,000 달러인 관측이 {np.sum(income == 62000):,}명이나 된다")
    ```

    출력:

    ```
    예측 이동량 k(M - xbar)/(n+k) = 7,969.3081
    실제 이동량                  = 7,969.3081
    새 평균 76,729.8265  (11.59% 증가)

                 M          예측 이동량          실제 이동량         중앙값
           2.0e+07      7.9693e+03      7.9693e+03      62,000
           2.0e+08      7.9941e+04      7.9941e+04      62,000
           2.0e+09      7.9965e+05      7.9965e+05      62,000
           1.0e+30      3.9984e+26      3.9984e+26      62,000

    원자료 n = 50000:   x_(25000) = 62,000,  x_(25001) = 62,000   -> 중앙값 62,000
    이후   n = 50020: x_(25010) = 62,000,  x_(25011) = 62,000   -> 중앙값 62,000
    62,000 달러인 관측이 429명이나 된다
    ```

    **유도한 이동량과 실제 이동량이 소수점 넷째 자리까지 같다.** $7{,}969.3081$이다. 네 줄 모두 그렇고, $M = 10^{30}$에서도 예측 $3.9984 \times 10^{26}$이 실제와 일치한다. **$M$을 열 배로 키우면 이동량도 거의 열 배가 된다** — $7.97\times10^3 \to 7.99\times10^4 \to 8.00\times10^5$. 비례상수가 $k/(n+k) = 20/50{,}020 \approx 4\times10^{-4}$이고, $M$이 커질수록 $M - \bar x \approx M$이라 비례가 정확해진다.

    **중앙값은 네 줄 모두 정확히 $62{,}000$이다.** $M$을 $2{,}000$만에서 $10^{30}$으로, 곧 $23$자릿수나 키웠는데 꿈쩍도 않는다. (2)의 설명이 그대로 확인된다. 중앙값 자리가 $x_{(25{,}000)}, x_{(25{,}001)}$에서 $x_{(25{,}010)}, x_{(25{,}011)}$로 열 칸 올라갔지만 **네 자리의 값이 모두 $62{,}000$** 이다. $62{,}000$달러를 신고한 사람이 $429$명이나 되어 그 구간이 두껍기 때문이다.

    **그래서 "중앙값은 거의 변하지 않는다"는 서술은 조금 약하다.** 정확한 서술은 **"평균은 이상치의 크기에 비례해 한없이 커지고 중앙값은 순서만 보므로 크기에 아예 반응하지 않는다"** 이다. 중앙값이 받는 유일한 영향은 색인이 $k/2$칸 밀리는 것이고, 그 영향도 자료가 두꺼운 곳에서는 $0$이다.

### 중앙값이 선호되는 실제 사례

**소득 분포:** 소득이 아주 높은 몇 명이 평균을 위로 끌어올린다. 가구소득의 중앙값이 "전형적인" 사람이 얼마를 버는지를 더 정확히 보여준다.

**부동산:** 평균 가격은 고급 주택 거래 몇 건으로 부풀려질 수 있다. 주택 가격의 중앙값이 주택시장을 더 잘 대표한다.

**마이클 조던 사례(NBA 연봉):** $1997$–$98$ 시즌 조던의 연봉은 $3{,}314$만 달러로 그 시즌 리그 최고액이었다. 이런 선수가 하나 낀 팀의 평균 연봉은 크게 부풀지만 중앙값은 거의 움직이지 않는다. 연봉의 중앙값이 대부분의 선수가 실제로 받은 액수를 더 잘 반영한다.

**공공정책:** 정부는 가계의 살림 형편을 평가할 때 극단적인 부에 왜곡되지 않는 가구소득의 중앙값을 보고한다.

---

## 3. 절사평균

**절사평균**(trimmed mean, 절단평균이라고도 한다)은 정렬된 분포의 양쪽 꼬리에서 정해진 비율의 관측값을 제거한 뒤 계산하는 산술평균이다. 평균과 중앙값을 절충한 것으로, 자료의 대부분을 그대로 쓰면서도 이상치에 로버스트하다.

<div class="defn" markdown>

### 정의 3. 절사평균 { .dfn }

$x_{(1)} \le x_{(2)} \le \cdots \le x_{(n)}$으로 정렬된 관측값 $n$개의 자료에서 $p$-**절사평균**(trimmed mean)은 각 꼬리에서 $\lceil p \cdot n / 2 \rceil$개의 관측값을 제거하고 남은 값들의 평균을 낸다.

$$
\bar{x}_{p\%} = \frac{1}{n - 2\lceil p \cdot n / 2 \rceil} \sum_{i=\lceil p \cdot n / 2 \rceil + 1}^{n - \lceil p \cdot n / 2 \rceil} x_{(i)}
$$

</div>

### 인구 자료

미국 주별 인구 자료로 평균, 양끝에서 $10\%$씩 자른 절사평균, 중앙값을 비교한다(이것이 정의 3 의 몇 퍼센트 절사평균인지는 보기 4 가 따진다).

<div class="exbox" markdown>

**보기 4.** <span class="diff easy" title="쉬움"></span> `trim_mean(x, 0.1)` 은 몇 퍼센트를 자르는가. 미국 $50$개 주의 인구에 평균, 절사평균, 중앙값을 재어 본다.

**(1)** 정의 3 의 $p$-절사평균이 $n = 50$, $p = 0.1$에서 각 꼬리의 관측 몇 개를 버리는지 구하시오.

**(2)** `scipy.stats.trim_mean(x, 0.1)` 이 버리는 개수와 견주시오. 두 값이 같은가. 같지 않다면 아래 출력의 $4{,}783{,}697$ 은 정의 3 의 몇 퍼센트 절사평균인가.

</div>

??? success "풀이"

    **(1) 해석적으로.** 정의 3 은 각 꼬리에서

    $$
    \left\lceil \frac{p\,n}{2} \right\rceil
    $$

    개를 버린다. 양쪽을 합쳐 대략 $p n$개, 곧 **전체의 $p$만큼**을 버린다는 뜻이다. $n = 50$, $p = 0.1$이면

    $$
    \left\lceil \frac{0.1 \times 50}{2} \right\rceil = \lceil 2.5 \rceil = 3
    $$

    이므로 각 꼬리에서 $3$개씩, 모두 $6$개를 버리고 $44$개로 평균을 낸다.

    **(2) 해석적으로.** `scipy.stats.trim_mean(a, proportiontocut)` 은 **각 꼬리에서 `proportiontocut` 비율만큼**을 잘라 낸다. 버리는 개수는 꼬리마다

    $$
    \lfloor n \cdot \texttt{proportiontocut} \rfloor
    $$

    이므로 $n = 50$, 인수 $0.1$이면 꼬리마다 $5$개, 모두 $10$개를 버리고 $40$개로 평균을 낸다. **정의 3 의 $3$개와 다르다.**

    두 규약을 맞추려면

    $$
    \left\lceil \frac{p n}{2}\right\rceil = \lfloor n q \rfloor
    \;\;\Longrightarrow\;\; q \approx \frac{p}{2}
    $$

    이어야 한다. 곧 **`scipy` 의 인수는 정의 3 의 $p$의 절반**이다. 거꾸로 읽으면 `trim_mean(x, 0.1)` 은 정의 3 의 표기로 **$p = 0.2$, 곧 $20\%$ 절사평균**이다. 아래 출력의 $4{,}783{,}697$ 이 그 값이다.

    **(3) 수치적으로.**

    ```python
    import pandas as pd
    from scipy.stats import trim_mean

    # 미국 50개 주의 인구와 살인율. 오른쪽으로 크게 치우친 전형적인 자료다.
    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/state.csv')
    state = pd.read_csv(url)

    # 보통의 평균. 캘리포니아 같은 큰 주 하나에 끌려 올라간다.
    mean_pop = state['Population'].mean()
    print(f"평균       : {mean_pop:,.0f}")

    # 절사평균. scipy 의 0.1 은 "양끝에서 각각 10%씩" 이다 (풀이 (2) 참조).
    trimmed_mean_pop = trim_mean(state['Population'], 0.1)
    print(f"10% 절사평균: {trimmed_mean_pop:,.0f}")

    # 중앙값은 순서만 보므로 꼬리가 아무리 길어도 흔들리지 않는다.
    median_pop = state['Population'].median()
    print(f"중앙값     : {median_pop:,.0f}")
    ```

    출력:

    ```
    평균       : 6,162,876
    10% 절사평균: 4,783,697
    중앙값     : 4,436,370
    ```

    절사평균은 중간 지대를 차지한다. 극단값(캘리포니아의 3700만 인구)의 영향을 평균보다 덜 받으면서도 중앙값보다 많은 자료를 사용한다. 꼬리를 완전히 무시하지 않으면서 적당한 수준의 로버스트성을 원할 때 유용하다. 이제 두 규약이 정말 다른지 개수를 세어 본다.

    ```python
    import numpy as np
    import pandas as pd
    from scipy.stats import trim_mean

    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists'
           '/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/state.csv')
    pop = np.sort(pd.read_csv(url)['Population'].values.astype(float))
    n = len(pop)
    print(f"n = {n}")

    # scipy 는 양끝에서 각각 proportiontocut 만큼 버린다.
    print(f"\n{'인수':>6}{'양끝에서 버리는 개수':>22}{'남는 개수':>10}{'값':>14}")
    for q in (0.05, 0.06, 0.10, 0.25):
        cut = int(n * q)
        print(f"{q:>6.2f}{cut:>22}{n - 2 * cut:>10}{trim_mean(pop, q):>14,.0f}")
        assert np.isclose(trim_mean(pop, q), pop[cut:n - cut].mean())

    # 책의 정의 3 은 각 꼬리에서 ceil(p*n/2) 개를 버린다 -- 전체 p 다.
    print(f"\n{'p':>6}{'ceil(pn/2)':>12}{'남는 개수':>10}{'정의 3 의 값':>16}{'scipy trim_mean(x, p)':>24}")
    for p in (0.05, 0.10, 0.20, 0.40):
        c = int(np.ceil(p * n / 2))
        print(f"{p:>6.2f}{c:>12}{n - 2 * c:>10}{pop[c:n - c].mean():>16,.0f}"
              f"{trim_mean(pop, p):>24,.0f}")

    print(f"\n평균 {pop.mean():,.0f},  중앙값 {np.median(pop):,.0f}")
    ```

    출력:

    ```
    n = 50

        인수           양끝에서 버리는 개수     남는 개수             값
      0.05                     2        46     5,316,412
      0.06                     3        44     5,102,369
      0.10                     5        40     4,783,697
      0.25                    12        26     4,334,488

         p  ceil(pn/2)     남는 개수        정의 3 의 값   scipy trim_mean(x, p)
      0.05           2        46       5,316,412               5,316,412
      0.10           3        44       5,102,369               4,783,697
      0.20           5        40       4,783,697               4,413,916
      0.40          10        30       4,413,916               4,281,384

    평균 6,162,876,  중앙값 4,436,370
    ```

    **두 규약이 정말로 다르다.** 윗 표의 `assert` 가 통과하므로 `scipy` 가 꼬리마다 $\lfloor nq \rfloor$개를 버린다는 것이 확인된다. 인수 $0.10$에서 꼬리마다 $5$개, 모두 $10$개를 버려 $40$개가 남는다.

    아랫 표가 (2)의 결론을 그대로 보여 준다. **정의 3 의 $p = 0.10$은 $5{,}102{,}369$ 인데 `trim_mean(x, 0.10)` 은 $4{,}783{,}697$ 이다.** 차이가 약 $32$만 명($318{,}672$ 명)이다. 그리고 $4{,}783{,}697$ 은 **정의 3 의 $p = 0.20$ 줄에 정확히 다시 나타난다.** $p = 0.10$ 줄부터 두 열이 한 줄씩 어긋나 있는 것이 보일 것이다 — 오른쪽 열의 $4{,}783{,}697$, $4{,}413{,}916$ 이 왼쪽 열에서는 한 줄 아래에 나온다. $p = 0.05$ 줄만은 두 규약이 우연히 똑같이 $2$개씩 버려($\lceil 1.25 \rceil = \lfloor 2.5 \rfloor = 2$) 값이 같다.

    **그러므로 이 쪽의 "$10\%$ 절사평균 $= 4{,}783{,}697$"은 정의 3 의 표기로는 $20\%$ 절사평균이다.** 숫자가 틀린 것이 아니라 레이블이 두 규약 사이에서 흔들린 것이다. 정의 3 대로 $10\%$를 자르고 싶으면 `trim_mean(pop, 0.06)` 을 써야 한다($\lfloor 50 \times 0.06\rfloor = 3$).

    **보고할 때는 비율이 아니라 개수를 적는 편이 안전하다.** "$50$개 중 양끝 $5$개씩을 버린 $40$개의 평균"이라고 쓰면 규약을 몰라도 재현된다. 소프트웨어마다 규약이 다르고(R 의 `mean(x, trim=0.1)` 도 양끝에서 각각 $10\%$씩이다), 올림·내림 처리까지 제각각이기 때문이다.

### 절사평균을 쓸 때

- **적당한 로버스트성:** 이상치에 저항하고 싶지만 자료를 완전히 버리고 싶지는 않을 때.
- **올림픽 채점:** 심판 점수는 최고점과 최저점을 잘라낸 뒤 평균 내는 경우가 많다.

---

## 4. 가중평균과 가중중앙값

관측값마다 중요도나 빈도가 다를 때 **가중평균**과 **가중중앙값**은 각 값에 그 중요성을 반영하는 가중치를 부여한다.

### 가중평균

<div class="defn" markdown>

### 정의 4. 가중평균 { .dfn }

가중치 $w_1, \ldots, w_n > 0$ 에 대한 **가중평균**(weighted mean)은 가중된 값들의 합을 가중치의 합으로 나눈 것이다.

$$
\bar{x}_w = \frac{\sum_{i=1}^{n} w_i x_i}{\sum_{i=1}^{n} w_i}
$$

모든 가중치가 같으면 정의 1 의 평균으로 돌아온다.

</div>

전국 살인율을 계산할 때 인구가 많은 주가 평균에 더 크게 반영되어야 한다. 주의 인구를 가중치로 쓴다.

<div class="exbox" markdown>

**보기 5.** <span class="diff easy" title="쉬움"></span> 가중평균이 단순평균보다 큰 까닭. 미국 $50$개 주의 살인율을 단순평균하면 $4.066$, 인구로 가중하면 $4.446$이다.

**(1)** 가중평균과 단순평균의 차가 $\operatorname{Cov}(w, x) / \bar w$ 임을 보이시오.

**(2)** 이 자료에서 그 값을 계산해 차이 $0.380$을 설명하시오. 또 인구로 가중한 살인율이 **전국 살인율**(총 살인 건수를 총 인구로 나눈 것)과 같음을 보이시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 가중치의 평균을 $\bar w = \frac{1}{n}\sum_i w_i$라 하자. 분자와 분모를 각각 $n$으로 나누면

    $$
    \bar x_w = \frac{\sum_i w_i x_i}{\sum_i w_i}
            = \frac{\frac{1}{n}\sum_i w_i x_i}{\bar w}
    $$

    이다. 분자를 공분산으로 풀어쓴다. $\operatorname{Cov}(w, x) = \frac{1}{n}\sum_i (w_i - \bar w)(x_i - \bar x)$에서

    $$
    \frac{1}{n}\sum_i w_i x_i = \operatorname{Cov}(w, x) + \bar w\,\bar x
    $$

    이므로

    $$
    \bar x_w = \frac{\operatorname{Cov}(w, x) + \bar w \bar x}{\bar w} = \bar x + \frac{\operatorname{Cov}(w, x)}{\bar w}
    $$

    이고 따라서

    $$
    \boxed{\;\bar x_w - \bar x = \frac{\operatorname{Cov}(w, x)}{\bar w}\;}
    $$

    다. **가중평균이 단순평균과 갈라지는 것은 오직 가중치와 값이 상관될 때뿐이다.** 가중치가 모두 같으면 공분산이 $0$이라 둘이 일치한다. 가중치가 값과 **양의** 상관을 가지면 가중평균이 더 크고, 음의 상관이면 더 작다.

    여기서는 $w$가 인구, $x$가 살인율이다. 인구가 많은 주의 살인율이 높은 경향이 있다면 공분산이 양수이고 가중평균이 커진다.

    **(2) 해석적으로 — 전국 살인율.** 살인율이 인구 $10$만 명당 건수이므로 주 $i$의 살인 건수는 $10^{-5} \cdot \text{pop}_i \cdot \text{rate}_i$다. 전국 살인율은

    $$
    10^{5} \cdot \frac{\sum_i 10^{-5}\,\text{pop}_i \cdot \text{rate}_i}{\sum_i \text{pop}_i}
    = \frac{\sum_i \text{pop}_i \cdot \text{rate}_i}{\sum_i \text{pop}_i}
    $$

    로 **정확히 인구가중 평균의 정의식**이다. 곧 가중평균은 "사람 한 명이 한 표"를 센 값이고, 단순평균은 "주 하나가 한 표"를 센 값이다. 전국에서 실제로 일어난 살인을 말하려면 앞의 것이어야 한다.

    **(3) 수치적으로.**

    ```python
    import pandas as pd
    import numpy as np

    # 미국 50개 주의 인구와 살인율. 오른쪽으로 크게 치우친 전형적인 자료다.
    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/state.csv')
    state = pd.read_csv(url)

    # 가중하지 않은 평균은 주 50개를 똑같이 한 표씩 센다.
    # 인구 56만의 와이오밍과 인구 3700만의 캘리포니아가 같은 무게를 갖는다.
    unweighted_mean = state['Murder.Rate'].mean()
    print(f"단순평균 살인율: {unweighted_mean:.3f}")

    # 인구로 가중하면 사람 한 명이 한 표가 된다. "미국 사람이 겪는 평균"에 가깝다.
    weighted_mean = np.average(state['Murder.Rate'], weights=state['Population'])
    print(f"가중평균 살인율: {weighted_mean:.3f}")
    ```

    출력:

    ```
    단순평균 살인율: 4.066
    가중평균 살인율: 4.446
    ```

    인구가 많은 주(캘리포니아, 텍사스, 플로리다, 뉴욕)의 살인율이 작은 주보다 높은 경향이 있어 가중평균이 더 크다. 가중하지 않은 평균은 몬태나(인구 99만)와 캘리포니아(인구 3700만)를 동등하게 취급하는데, 가중평균이 이 왜곡을 바로잡는다. 그 "경향"을 공분산으로 재어 (1)과 맞춰 본다.

    ```python
    import numpy as np
    import pandas as pd

    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists'
           '/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/state.csv')
    state = pd.read_csv(url)
    pop = state['Population'].values.astype(float)
    rate = state['Murder.Rate'].values.astype(float)

    uw = rate.mean()
    w = np.average(rate, weights=pop)
    cov = np.mean((pop - pop.mean()) * (rate - rate.mean()))
    print(f"단순평균 {uw:.6f}")
    print(f"가중평균 {w:.6f}")
    print(f"차       {w - uw:.6f}")
    print(f"Cov(w, x) / wbar = {cov / pop.mean():.6f}   <- 같아야 한다")
    print(f"상관계수 corr(인구, 살인율) = {np.corrcoef(pop, rate)[0, 1]:.4f}")

    print(f"\n인구 상위 5 개 주")
    top = np.argsort(pop)[::-1][:5]
    for j in top:
        print(f"  {state['State'][j]:>12}  인구 {pop[j]:>12,.0f}  살인율 {rate[j]:>5.1f}"
              f"  가중치 {pop[j] / pop.sum():.4f}")
    print(f"  상위 5 개 주가 가중치의 {pop[top].sum() / pop.sum():.1%} 를 갖는다")

    print(f"\n총 살인 건수 / 총 인구 (10만 명당) = {np.sum(rate * pop) / np.sum(pop):.6f}")
    ```

    출력:

    ```
    단순평균 4.066000
    가중평균 4.445834
    차       0.379834
    Cov(w, x) / wbar = 0.379834   <- 같아야 한다
    상관계수 corr(인구, 살인율) = 0.1821

    인구 상위 5 개 주
        California  인구   37,253,956  살인율   4.4  가중치 0.1209
             Texas  인구   25,145,561  살인율   4.4  가중치 0.0816
          New York  인구   19,378,102  살인율   3.1  가중치 0.0629
           Florida  인구   18,801,310  살인율   5.8  가중치 0.0610
          Illinois  인구   12,830,632  살인율   5.3  가중치 0.0416
      상위 5 개 주가 가중치의 36.8% 를 갖는다

    총 살인 건수 / 총 인구 (10만 명당) = 4.445834
    ```

    **항등식이 소수점 여섯째 자리까지 맞는다.** 차이 $0.379834$가 곧 $\operatorname{Cov}(\text{인구}, \text{살인율}) / \overline{\text{인구}}$다. 그러므로 **"가중평균이 더 크다"는 관찰은 "인구와 살인율이 양의 상관을 갖는다"는 관찰과 같은 말**이다.

    **다만 그 상관은 $0.1821$로 약하다.** 그런데도 평균이 $9.3\%$나 움직인 것은 가중치가 몹시 치우쳐 있기 때문이다. 상위 $5$개 주가 가중치의 $36.8\%$를 가져가고, 캘리포니아 하나가 $12.1\%$다. **가중평균에서 "유효 표본크기"는 $50$이 아니다.** 가중치가 고를수록 단순평균에 가까워지고, 한곳에 쏠릴수록 소수의 관측이 답을 정한다.

    **총 살인 건수를 총 인구로 나눈 값이 $4.445834$로 가중평균과 정확히 같다.** (2)에서 유도한 대로다. 그러므로 **전국 살인율을 묻는다면 답은 $4.446$이지 $4.066$이 아니다.** 단순평균 $4.066$은 "주 하나를 한 표로 셀 때의 평균적인 주"를 말할 뿐이며, 그것도 쓸모 있는 양이지만 다른 질문의 답이다. 어느 쪽을 보고할지는 **무엇에 대해 평균을 내는가**가 정한다.

<div class="storybox" markdown>

**그림으로 보는 통계학 2.** 가중치를 누가 정하는가

앞 문단이 「무엇에 대해 평균을 내는가」가 답을 정한다고 적었다. 살인율 보기에서는 그 선택이
둘뿐이었다 — 주를 한 표로 세거나 사람을 한 표로 세거나. 선택지가 많고, 그 선택에 **돈이
걸려 있는** 가중평균이 하나 있다. 물가지수다.

정의 $4$ 의 식에는 $w_i$ 가 어디서 오는지 적혀 있지 않다. 물가지수에서는 그것이 **바구니**다.
어떤 품목을 얼마만큼 담을지 정하는 일이고, 그 답이 하나가 아니다.

<figure markdown>
![왼쪽은 다섯 품목의 가격 변화에 세 가지 가중치를 적용해 서로 다른 물가상승률이 나오는 그림, 오른쪽은 대체 탄력성에 따라 라스파이레스·파셰·피셔·참값이 갈라지는 그림](img/price_index_weights.png){ width="900" }
  <figcaption markdown>왼쪽 품목과 가격 변화는 설명을 위해 지어낸 보기다. 오른쪽은 두 품목의 지출이 처음에 반반일 때 식으로 구한 값이다.</figcaption>
</figure>

왼쪽이 **어떤 바구니인가**의 문제다. 같은 품목, 같은 가격 변화를 놓고 가중치만 바꾸면

| 가중치 | 물가상승률 |
|---|---|
| 지출 비중 — 쓴 돈의 비율 | $+1.42\%$ |
| 균등 — 품목마다 똑같이 | $+3.60\%$ |
| 구입 빈도 — 사는 횟수의 비율 | $+6.14\%$ |

**네 배가 넘게 벌어진다.** 어느 것도 계산이 틀린 것이 아니다. 사람들이 「체감물가가 발표보다
높다」고 말하는 사정의 한 조각이 여기 있다 — 자주 사는 것은 많이 올랐고, 덜 오른 품목은
가끔 사거나 아예 안 산다. **지갑이 기억하는 가중치와 통계가 쓰는 가중치가 다르다.**

오른쪽은 **언제의 바구니인가**의 문제다. 값이 오른 품목은 덜 사게 되므로 바구니 자체가
변한다. 옛 바구니로 재면 **라스파이레스**, 새 바구니로 재면 **파셰**다.

| 대체 탄력성 | $0$ | $0.5$ | $1$ | $2$ |
|---|---|---|---|---|
| 라스파이레스 (옛 바구니) | $1.150$ | $1.150$ | $1.150$ | $1.150$ |
| 파셰 (새 바구니) | $1.150$ | $1.140$ | $1.130$ | $1.112$ |
| 참값 (생계비지수) | $1.150$ | $1.145$ | $1.140$ | $1.130$ |

라스파이레스는 **꼼짝하지 않는다.** 옛 바구니를 그대로 들고 있으니 사람들이 비싸진 것을
덜 산다는 사실이 식에 들어올 자리가 없다. 그래서 위로 치우친다. 파셰는 반대로 바꾼 뒤만
보아 아래로 치우친다. 둘의 **기하평균**인 피셔지수가 참값과 거의 겹치는 것이 오른쪽 그림이다.

나라의 소비자물가지수는 대체로 라스파이레스 꼴이고 — 새 바구니는 그해가 끝나야 알 수 있으니
달리 방법도 없다 — 그래서 이 편향을 안고 간다. 바구니를 자주 갈아 끼우거나 피셔 꼴로
이어 붙이는 것이 그 대응이다.

요점은 식이 아니라 그 앞에 있다. $w_i$ 를 고르는 일은 **계산이 아니라 정의**이고, 연금과
임금과 세금이 그 수에 연동되어 있으면 그 정의는 **통계가 아니라 정책**이 된다. 가중평균을
보고할 때 가중치를 함께 적어야 하는 까닭이다.

_확인한 곳 — 각국 통계기관이 소비자물가지수를 대체로 **라스파이레스 꼴**로 집계한다는 것과 그것이 대체편향 때문에 위로 치우친다는 것, 피셔지수가 라스파이레스와 파셰의 기하평균이라는 것(국제노동기구 『소비자물가지수 편람』). 두 표의 수는 모두 직접 만든 보기에서 계산한 값이며 실제 물가 자료가 아니다_

</div>

### 가중중앙값

<div class="defn" markdown>

### 정의 5. 가중중앙값 { .dfn }

**가중중앙값**(weighted median)은 정렬한 자료에서 **누적 가중치가 전체 가중치의 절반에 도달하는 값**이다. 모든 가중치가 같으면 정의 2 의 중앙값으로 돌아온다.

</div>

가중평균과 달리 전용 함수가 필요하다. 이 정의가 정리 2 의 가중치 판본, 곧 $\sum_i w_i\lvert x_i - c\rvert$ 의 최소점이라는 것을 보기 6 에서 확인한다.

<div class="exbox" markdown>

**보기 6.** <span class="diff easy" title="쉬움"></span> "누적 가중치가 절반을 넘는 값"은 어디서 왔는가. 아래 구현은 가중중앙값을 그렇게 정의한다.

**(1)** 가중중앙값이 $\sum_i w_i \lvert x_i - c\rvert$를 최소화하는 $c$임을 보이고, 그 최소점이 왜 "누적 가중치가 절반에 이르는 값"인지 설명하시오.

**(2)** 격자 탐색으로 세 목적함수 $\sum w_i\lvert x_i - c\rvert$, $\sum w_i (x_i - c)^2$, $\sum \lvert x_i - c\rvert$의 최소점을 찾아 각각 가중중앙값, 가중평균, 중앙값과 맞는지 확인하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** $g(c) = \sum_i w_i \lvert x_i - c\rvert$는 $c$의 **볼록**함수이고, 각 $x_i$에서 꺾이는 **조각별 일차함수**다. $c$가 어느 $x_i$와도 같지 않은 구간에서 미분하면 $\frac{d}{dc}\lvert x_i - c\rvert = -\operatorname{sign}(x_i - c)$이므로

    $$
    g'(c) = \sum_{x_i < c} w_i \;-\; \sum_{x_i > c} w_i
    $$

    다. 총 가중치를 $W = \sum_i w_i$라 하고 $S(c) = \sum_{x_i < c} w_i$라 하면 $c$가 자료점이 아니므로 $\sum_{x_i > c} w_i = W - S(c)$이고

    $$
    g'(c) = 2S(c) - W
    $$

    이다. **$g'$의 부호는 $S(c)$가 $W/2$보다 작은가 큰가로 정해진다.** $S$는 비감소이므로 $g$는 $S(c) < W/2$인 동안 감소하고 $S(c) > W/2$가 되는 순간부터 증가한다. 따라서 최소점은

    $$
    S(c) \le \frac{W}{2} \le S(c) + w_{(c)}
    $$

    를 만족하는 $c$($w_{(c)}$ 는 값이 $c$ 인 관측들의 가중치 합이다), 곧 **정렬한 뒤 누적 가중치가 처음으로 $W/2$에 이르는 관측값**이다. 아래 구현의 `cum >= 0.5` 가 정확히 이 조건이다.

    가중치가 모두 $1$이면 $S(c)$는 $c$보다 작은 관측의 개수이고 조건은 "개수가 절반"이 되어 **보통의 중앙값으로 되돌아간다.** 같은 논리로 $\sum w_i (x_i - c)^2$을 미분하면 $-2\sum w_i (x_i - c) = 0$에서 $c = \sum w_i x_i/\sum w_i$, 곧 **가중평균**이 나온다. 가중 여부와 무관하게 **절대편차의 합($L^1$)을 최소화하면 (가중)중앙값, 제곱편차의 합($L^2$)을 최소화하면 (가중)평균**이다.

    **(2) 수치적으로.**

    ```python
    import pandas as pd

    # 미국 50개 주의 인구와 살인율. 오른쪽으로 크게 치우친 전형적인 자료다.
    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/state.csv')
    state = pd.read_csv(url)

    # 가중하지 않은 중앙값: 주를 크기와 상관없이 한 표씩 센다.
    # 즉 캘리포니아(3700만 명)와 와이오밍(56만 명)이 같은 무게를 갖는다.
    unweighted_median = state['Murder.Rate'].median()
    print(f"Unweighted Median: {unweighted_median:.1f}")


    def weighted_median(values, weights):
        """누적 가중치가 전체의 절반에 도달하는 값을 찾는다.

        가중중앙값의 정의 그대로다. 외부 패키지 없이 세 줄로 구현된다.
        """
        d = pd.DataFrame({"v": values, "w": weights}).sort_values("v")
        cum = d["w"].cumsum() / d["w"].sum()      # 누적 가중치 비율
        return d.loc[cum >= 0.5, "v"].iloc[0]     # 0.5를 처음 넘는 값

    # 인구로 가중한 중앙값: 사람 한 명씩을 세는 것과 같다.
    # "미국의 중앙값 시민이 사는 주의 살인율"이라고 읽으면 된다.
    wm = weighted_median(state['Murder.Rate'], state['Population'])
    print(f"Weighted Median: {wm:.1f}")
    ```

    출력:

    ```
    Unweighted Median: 4.0
    Weighted Median: 4.4
    ```

    이제 세 목적함수를 격자에서 직접 최소화해 (1)을 확인한다.

    ```python
    import numpy as np
    import pandas as pd

    url = ('https://raw.githubusercontent.com/gedeck/practical-statistics-for-data-scientists'
           '/8a6d3bb6468e979c861d4b37215e1413702dfdfa/data/state.csv')
    state = pd.read_csv(url)
    pop = state['Population'].values.astype(float)
    rate = state['Murder.Rate'].values.astype(float)

    grid = np.linspace(rate.min(), rate.max(), 20001)
    wl1 = np.array([np.sum(pop * np.abs(rate - c)) for c in grid])
    wl2 = np.array([np.sum(pop * (rate - c) ** 2) for c in grid])
    l1 = np.array([np.sum(np.abs(rate - c)) for c in grid])

    print(f"{'목적함수':>22}{'격자 최소점':>14}{'닫힌 꼴의 답':>16}")
    print(f"{'sum w|x - c|':>22}{grid[wl1.argmin()]:>14.4f}{4.4:>16.4f}")
    print(f"{'sum w(x - c)^2':>22}{grid[wl2.argmin()]:>14.4f}"
          f"{np.average(rate, weights=pop):>16.4f}")
    print(f"{'sum |x - c| (가중 없음)':>22}{grid[l1.argmin()]:>14.4f}{np.median(rate):>16.4f}")
    print(f"격자 간격 {grid[1] - grid[0]:.6f}")

    # 누적 가중치가 0.5 를 넘는 자리
    d = pd.DataFrame({"v": rate, "w": pop}).sort_values("v")
    cum = (d["w"].cumsum() / d["w"].sum()).values
    v = d["v"].values
    j = int(np.argmax(cum >= 0.5))
    print(f"\n누적 가중치가 0.5 를 처음 넘는 자리: 값 {v[j]}, 누적 {cum[j]:.6f}")
    print(f"  바로 앞 값 {v[j - 1]}, 누적 {cum[j - 1]:.6f}")
    ```

    출력:

    ```
                      목적함수        격자 최소점         닫힌 꼴의 답
              sum w|x - c|        4.4001          4.4000
            sum w(x - c)^2        4.4457          4.4458
       sum |x - c| (가중 없음)        4.0001          4.0000
    격자 간격 0.000470

    누적 가중치가 0.5 를 처음 넘는 자리: 값 4.4, 누적 0.563949
      바로 앞 값 4.4, 누적 0.443051
    ```

    **세 쌍이 모두 격자 간격 안에서 일치한다.** 가중 $L^1$의 최소점 $4.4001$은 가중중앙값 $4.4$와 $0.0001$ 차이이고, 이는 격자 간격 $0.00047$보다 작다. 가중 $L^2$의 최소점 $4.4457$도 가중평균 $4.445834$와 그만큼 떨어져 있다. 가중치를 뺀 $L^1$은 보통의 중앙값 $4.0$을 돌려준다. **격자가 고른 답은 격자만큼만 정확하고, 닫힌 꼴의 답은 정확하다.**

    마지막 출력이 (1)의 조건이 실제로 어떻게 걸리는지 보여 준다. 바로 앞 값도 $4.4$이므로 두 줄은 모두 살인율 $4.4$인 주들 안에 있고, 그 안에서 누적 가중치가 $0.443051$에서 $0.563949$로 **건너뛴다.** 이 마지막 도약 $0.1209$가 캘리포니아 하나의 가중치다. $0.5$가 살인율 $4.4$인 무리의 누적 구간 **안쪽**에 들어 있으므로 가중중앙값은 $4.4$로 유일하게 정해진다. 그 구간이 넓은 까닭은 살인율 $4.4$인 주에 캘리포니아($12.1\%$)와 텍사스($8.2\%$)가 함께 들어 있기 때문이다.

    **만약 $0.5$가 도약의 경계에 정확히 걸렸다면** $g'(c) = 0$인 구간이 생겨 최소점이 **구간 전체**가 된다. 짝수 표본의 보통 중앙값에서 가운데 두 값 사이가 모두 최소가 되는 것과 같은 현상이며, 그때는 관례를 정해야 한다([자료의 종류](../data_types/data_types.md)의 보기 3 에서 순서형을 두고 같은 이야기를 한다).

### 가중 통계량을 쓸 때

**금융 자료:** 포트폴리오 수익률은 자산 가치로 가중한다.

**조사 자료:** 응답을 모집단 인구 구성에 맞도록 가중한다.

**집계 자료:** 자료가 집단을 대표할 때(예: 주 단위 통계) 집단 크기로 가중한다.

**중요도 가중:** 어떤 관측값이 다른 것보다 더 믿을 만하거나 관련이 클 때.

---

## 5. 최빈값

<div class="defn" markdown>

### 정의 6. 최빈값 { .dfn }

**최빈값**(mode)은 자료에서 가장 자주 나타나는 값이다.

</div>

자료는 단봉(최빈값 하나), 이봉(둘), 다봉(둘보다 많음)일 수 있고, 모든 값이 똑같이 자주 나타나면 **최빈값이 없을 수도 있다.** 평균과 중앙값이 언제나 하나로 정해지는 것과 달리 최빈값은 그렇지 않다는 점이 세 측도를 가르는 중요한 차이다.

<div class="storybox" markdown>

**그림으로 보는 통계학 3.** 척도가 없는 그래프

<figure markdown>
  ![척도도 이름도 없이 올라가는 두 선만 그려진 1969년 인도네시아 우표](./img/dsc__stamp_indonesia1969.png){ width=240 align=right }
  <figcaption markdown>인도네시아 $1969$ 년 $9$ 월 $27$ 일 발행, 액면 $50$ 루피아. 아래에 「PELITA」— 당시의 $5$ 개년 개발계획 — 라 적혀 있다. *(Wikimedia Commons, PD)*</figcaption>
</figure>

이 쪽이 세운 세 대푯값 — 정의 1 의 평균, 정의 2 의 중앙값, 정의 6 의 최빈값 — 은 모두 자료 더미를 **수 하나로 줄이는** 장치다. 어느 것을 고르든 요약한다는 것은 **무언가를 버린다**는 뜻이다. 무엇을 버릴지 고르는 순간 요약은 이미 하나의 주장이 된다.

이 우표를 보라. 선 두 개가 오른쪽 위로 올라간다. 세로로 눈금선이 그어져 있기는 한데 **거기 적힌 수가 하나도 없다.** 가로축에도 없다. 두 선이 **무엇을 재는 것인지도 적혀 있지 않다.**

그런데도 이 그림은 말을 한다. 「좋아지고 있다」고. 척도도 단위도 없이 **기울기 하나만으로** 그 말이 전달된다.

자료를 다루는 사람이 늘 물어야 하는 것이 여기에 있다 — **무엇을 재었는가, 어디서부터 재었는가, 그리고 무엇을 빼고 보여 주는가.** 같은 자료라도 세로축을 어디서 끊느냐에 따라 완만한 언덕이 절벽이 된다. 대푯값을 고르는 일도 다르지 않다 — 보기 2 에서 같은 소득 자료의 평균과 중앙값이 $6{,}761$ 달러나 벌어지는데, 어느 쪽을 적어 내놓느냐에 따라 「넉넉하다」와 「빠듯하다」가 갈린다.

*확인한 곳 — 눈금선에 수가 적혀 있지 않다는 것과 「50」·「PELITA」·「REPUBLIK INDONESIA」는 위 사진에서 직접 읽었다 · 발행일 $1969$ 년 $9$ 월 $27$ 일, 액면 $50$ 루피아, 「$5$ 개년 개발계획(Five Year Development Plan)」 시리즈라는 것은 [Wikimedia Commons 의 파일 쪽](https://commons.wikimedia.org/wiki/File:Stamp_of_Indonesia_-_1969_-_Colnect_259736_-_Graph_%E2%80%9CStatistics%E2%80%9D.jpeg) 에 적힌 서지에서 확인했다 · 축을 어디서 끊느냐가 인상을 바꾼다는 이야기는 [Wikipedia 「Misleading graph」](https://en.wikipedia.org/wiki/Misleading_graph) 에 정리되어 있다*

</div>

### 파이썬에서 최빈값 계산하기

<div class="exbox" markdown>

**보기 7.** <span class="diff easy" title="쉬움"></span> 연속자료에 최빈값 함수를 쓰면 무엇이 나오는가. 이산자료 $4, 1, 2, 2, 3, 5$ 에서는 $2$ 가 유일하게 두 번 나오므로 최빈값이 분명하다.

**(1)** 관측값이 모두 서로 다른 자료에서 "가장 자주 나온 값"이 무엇인지 생각하고, `scipy.stats.mode` 와 `statistics.mode` 가 각각 무엇을 돌려줄지 예측하시오.

**(2)** $N(0,1)$ 에서 뽑은 $1{,}000$개로 예측을 확인하고, 반올림 자리를 바꾸어 가며 최빈값이 어디로 가는지 보시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 관측값이 모두 서로 다르면 도수가 전부 $1$이다. 그러므로 **최빈값의 정의가 자료 전체를 가리킨다** — $1{,}000$개 모두가 똑같이 "가장 자주 나온 값"이다. 연속분포에서 $P(X_i = X_j) = 0$이므로 이것은 예외가 아니라 **표준 상황**이다.

    함수들은 그래도 무언가를 돌려주어야 하므로 **동점을 깨는 규칙**을 둔다.

    - `scipy.stats.mode` 는 정렬한 뒤 도수가 최대인 것 중 **가장 작은 값**을 돌려준다. 모두 도수 $1$이면 결국 **자료의 최솟값**이다.
    - `statistics.mode` 는 세어 나가며 **처음 만난 최대 도수의 값**을 돌려준다. 모두 도수 $1$이면 **자료의 첫 원소**다.

    둘 다 "가장 흔한 값"과는 아무 상관이 없다. $N(0,1)$의 참 최빈값은 $0$인데 어느 쪽도 $0$ 근처를 가리키지 않을 것이다. **연속자료에서 최빈값을 얻으려면 반드시 구간화나 평활을 거쳐야 하며, 그 선택이 답을 정한다.**

    **(2) 수치적으로.** 먼저 이산자료에서는 제대로 작동한다.

    ```python
    import statistics

    # 최빈값은 가장 자주 나온 값이다. 여기서는 2 만 두 번 나온다.
    data = [4, 1, 2, 2, 3, 5]
    mode = statistics.mode(data)
    print(f"{mode = }")  # mode = 2
    ```

    출력:

    ```
    mode = 2
    ```

    이제 연속자료를 넣어 본다.

    ```python
    import statistics

    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 1000)          # 참 최빈값은 0
    print(f"n = {len(x)},  서로 다른 값의 개수 = {len(set(x))}   (모두 다르다)")

    r = stats.mode(x, keepdims=False)
    print(f"\nscipy.stats.mode  -> 값 {r.mode:.6f},  도수 {r.count}")
    print(f"  자료의 최솟값     =  {x.min():.6f}   <- 같은 값이다")
    print(f"statistics.mode   -> 값 {statistics.mode(x):.6f}")
    print(f"  자료의 첫 원소    =  {x[0]:.6f}   <- 같은 값이다")
    print(f"statistics.multimode 가 돌려주는 값의 개수 = {len(statistics.multimode(list(x)))}")

    # 구간을 잡아 주면? 어떻게 잡느냐에 따라 답이 달라진다.
    print(f"\n{'반올림 자리':>12}{'최빈값':>10}{'그 도수':>9}")
    for d in (0, 1, 2):
        xr = np.round(x, d)
        vals, cnts = np.unique(xr, return_counts=True)
        print(f"{d:>12}{vals[cnts.argmax()]:>10.2f}{cnts.max():>9}")
    ```

    출력:

    ```
    n = 1000,  서로 다른 값의 개수 = 1000   (모두 다르다)

    scipy.stats.mode  -> 값 -3.899422,  도수 1
      자료의 최솟값     =  -3.899422   <- 같은 값이다
    statistics.mode   -> 값 0.125730
      자료의 첫 원소    =  0.125730   <- 같은 값이다
    statistics.multimode 가 돌려주는 값의 개수 = 1000

          반올림 자리       최빈값     그 도수
               0      0.00      389
               1     -0.30       50
               2      0.36       11
    ```

    **예측이 그대로 맞는다.** `scipy.stats.mode` 가 돌려준 $-3.899422$는 자료의 **최솟값**이고 도수는 $1$이다. **참 최빈값 $0$ 에서 거의 $4$ 표준편차나 떨어진 값**을 "가장 흔한 값"이라 부른 셈이다. `statistics.mode` 는 첫 원소 $0.125730$을 돌려주는데, 자료의 순서를 섞으면 답이 바뀐다는 뜻이다. `multimode` 는 정직하게 $1{,}000$개 전부를 돌려준다 — **그것이 참말이다.**

    **반올림을 하면 비로소 뜻이 생기지만, 어디서 반올림하느냐가 답을 정한다.** 정수로 반올림하면 $0.00$에 $389$개가 몰려 참값을 맞히지만, 소수 첫째 자리로 반올림하면 $-0.30$(도수 $50$), 둘째 자리로 반올림하면 $0.36$(도수 $11$)으로 옮겨 간다. **구간이 좁아질수록 도수가 작아지고, 도수가 작아질수록 우연이 답을 정한다.** 연습문제 9 가 이 변동을 모의실험으로 정량화한다.

    **그러므로 연속자료에 `mode` 함수를 쓰면 안 된다.** 쓰고 싶다면 [KDE](../../glossary.md#kde) 의 최댓값 위치처럼 평활을 거친 추정량을 쓰고, 대역폭이나 구간 수를 반드시 함께 밝혀야 한다.

최빈값이 여럿인 자료의 경우 이렇게 된다.

<div class="exbox" markdown>

**보기 8.** <span class="diff easy" title="쉬움"></span> 봉우리가 둘이면 경험칙이 깨진다. $4, 1, 2, 2, 3, 3, 5$ 에서는 $2$ 와 $3$ 이 나란히 두 번씩 나온다.

**(1)** `statistics.mode` 와 `statistics.multimode` 가 이 자료에서 무엇을 돌려주는지 적고, 앞의 것이 왜 위험한지 말하시오.

**(2)** "평균 $>$ 중앙값이면 오른쪽으로 치우쳤다"는 경험칙의 **반례**를 만드시오. 곧 평균이 중앙값보다 큰데 왜도가 **음수**인 자료다.

</div>

??? success "풀이"

    **(1) 해석적으로.** 도수가 $2$인 값이 $2$와 $3$ 둘이므로 **최빈값은 집합 $\{2, 3\}$ 이다.** `multimode` 는 그 집합을 그대로 돌려주고, `mode` 는 세어 나가다 처음 만난 하나만 돌려준다. 돌려받는 쪽에서는 그것이 유일한 최빈값인지 여럿 중 하나인지 **구별할 방법이 없다.** 보기 7 에서 본 것과 같은 결함이다 — 함수가 동점을 말없이 깬다.

    자료가 이봉이라는 사실은 중심 측도 하나로 요약하는 일 자체가 적절한지를 묻게 만드는 중요한 정보인데, `mode` 는 바로 그 정보를 지운다.

    **(2) 해석적으로 — 반례 만들기.** 경험칙이 기대는 그림은 "긴 오른쪽 꼬리가 평균만 끌어당긴다"는 것이다. 그런데 **평균을 미는 힘과 왜도를 정하는 힘은 차수가 다르다.** 평균은 편차의 $1$제곱, 왜도는 $3$제곱을 쓴다. 그러므로

    - 한쪽에 **멀리 떨어진 소수**를 두면 $3$제곱이 압도해 왜도의 부호를 정하고,
    - 반대쪽에 **가깝지만 많은** 관측을 두면 $1$제곱 합에서 이겨 평균을 그쪽으로 민다.

    이 둘을 서로 반대 방향으로 놓으면 경험칙이 깨진다. 값 $9$를 넷, 값 $7$을 넷, 그리고 왼쪽 멀리 $0$ 하나를 두자.

    $$
    0,\ 7,\ 7,\ 7,\ 7,\ 9,\ 9,\ 9,\ 9
    $$

    $n = 9$(홀수)라 중앙값은 다섯 번째 값 $7$이다. 평균은

    $$
    \bar x = \frac{0 + 4\cdot 7 + 4\cdot 9}{9} = \frac{64}{9} = 7.1111
    $$

    이다. **$\bar x > m$ 이므로 경험칙은 "오른쪽으로 치우쳤다"고 말한다.** 그러나 $0$ 하나가 왼쪽으로 $7.11$만큼 떨어져 있고 그 세제곱이 $-360$ 규모라, 오른쪽 네 개가 기여하는 $(+1.89)^3 \times 4 \approx +27$을 압도한다. 왜도는 **음수**다.

    왜 평균이 그래도 큰가. 중앙값 $7$에서 재면 왼쪽으로 미는 것은 $0$ 하나의 거리 $7$뿐인데 오른쪽으로 미는 것은 $9$ 넷의 거리 $2 \times 4 = 8$이라, 근소하게 오른쪽이 이긴다. 그 차 $1$을 $n = 9$로 나눈 $1/9$만큼 평균이 중앙값보다 크다. **$1$제곱에서는 오른쪽이, $3$제곱에서는 왼쪽이 이기는 것**이 이 반례의 전부다.

    **(3) 수치적으로.**

    ```python
    import statistics

    # 이번에는 2 와 3 이 나란히 두 번씩 나온다. 최빈값이 둘인 자료다.
    data = [4, 1, 2, 2, 3, 3, 5]

    # mode 는 그중 먼저 나온 것 하나만 돌려준다. 나머지 하나가 조용히 감춰진다.
    mode = statistics.mode(data)
    print(f"{mode = }")

    # 그래서 최빈값이 여럿일 수 있는 자료에는 multimode 를 쓴다.
    modes = statistics.multimode(data)
    print(f"{modes = }")  # [2, 3]
    ```

    출력:

    ```
    mode = 2
    modes = [2, 3]
    ```

    이제 (2)의 반례를 재어 본다.

    ```python
    import statistics

    import numpy as np
    from scipy import stats

    # 평균 > 중앙값 인데 왼쪽으로 치우친 자료
    a = np.array([0, 7, 7, 7, 7, 9, 9, 9, 9], dtype=float)
    print(f"자료 {a.astype(int)}")
    print(f"평균 {a.mean():.4f}   중앙값 {np.median(a):.1f}   최빈값 {statistics.multimode(list(a))}")
    print(f"평균 - 중앙값 = {a.mean() - np.median(a):+.4f}   -> 경험칙은 '오른쪽 꼬리'라 한다")
    print(f"표본왜도 g1   = {stats.skew(a):+.4f}            -> 실제로는 왼쪽 꼬리")
    print(f"  (불편보정 G1 = {stats.skew(a, bias=False):+.4f})")

    print(f"\n{'c':>6}{'sum|x - c|':>12}{'sum(x - c)^2':>14}")
    for c in (6.0, 7.0, 7.111111, 8.0, 9.0):
        print(f"{c:>6.2f}{np.abs(a - c).sum():>12.4f}{((a - c) ** 2).sum():>14.4f}")

    # 거울상을 보면 부호가 모두 뒤집힌다
    b = -a
    print(f"\n거울상 -x : 평균 {b.mean():.4f}  중앙값 {np.median(b):.1f}  왜도 {stats.skew(b):+.4f}")
    ```

    출력:

    ```
    자료 [0 7 7 7 7 9 9 9 9]
    평균 7.1111   중앙값 7.0   최빈값 [7.0, 9.0]
    평균 - 중앙값 = +0.1111   -> 경험칙은 '오른쪽 꼬리'라 한다
    표본왜도 g1   = -1.9092            -> 실제로는 왼쪽 꼬리
      (불편보정 G1 = -2.3143)

         c  sum|x - c|  sum(x - c)^2
      6.00     22.0000       76.0000
      7.00     15.0000       65.0000
      7.11     15.1111       64.8889
      8.00     16.0000       72.0000
      9.00     17.0000       97.0000

    거울상 -x : 평균 -7.1111  중앙값 -7.0  왜도 +1.9092
    ```

    **반례가 성립한다.** 평균 $7.1111$이 중앙값 $7.0$보다 크지만 왜도는 $-1.9092$로 **뚜렷한 음수**다. 살짝 음수인 정도가 아니라 $\lvert g_1\rvert \approx 1.9$로 강하게 왼쪽으로 치우쳐 있다. **"평균 $>$ 중앙값"과 "양의 왜도"가 정반대를 가리킨다.**

    거울상 줄이 그것을 확인해 준다. 자료를 $-x$로 뒤집으면 평균과 중앙값의 부호가 함께 뒤집히는 동시에 왜도도 $+1.9092$가 된다. 두 진술은 **독립적인 성질**이지 한쪽이 다른 쪽을 함의하지 않는다.

    가운데 표는 덤이다. $\sum\lvert x - c\rvert$가 $c = 7$(중앙값)에서 $15.0000$으로 최소이고, $\sum (x-c)^2$은 $c = 7.1111$(평균)에서 $64.8889$로 최소다. **연습문제 4 의 특성화가 이 작은 자료에서 그대로 보인다.**

    **이 반례는 희귀한 병리가 아니다.** 이 자료는 최빈값이 $7$과 $9$ 둘인 **이봉 자료**다. 경험칙이 전제하는 "단봉이고 꼬리가 한쪽으로 길다"는 그림이 처음부터 성립하지 않는다. 이산분포, 다봉분포, 한쪽에 바닥이나 천장이 있는 자료에서는 흔히 깨진다.

    **그러므로 경험칙은 경험칙으로만 쓰라.** 단봉이고 매끄러운 분포에서는 대개 맞고, 보기 2 의 소득 자료가 그런 경우다. 그러나 **왜도를 주장하려면 왜도를 재거나 그림을 그려야 한다.** $\bar x - m$ 의 부호만 보고 결론을 내면 안 된다. 왜도를 제대로 다루는 것은 [왜도와 첨도](../shape/skewness_kurtosis.md)의 몫이다.

---

## 6. 기하평균 — 곱으로 쌓이는 양

<div class="probox" markdown>

**문제 1.** <span class="diff med" title="중간"></span>

수익률의 열 $r_1, r_2, \ldots, r_T$를 하나의 "평균 수익률"로 요약하려 한다. 산술평균

$$
\bar{r} = \frac{1}{T} \sum_{t=1}^{T} r_t
$$

을 쓰면 무엇이 잘못되는가? 올바른 요약은 무엇인가?

</div>

??? success "풀이"
    산술평균은 수익률이 변동하기만 하면 복리 성장률을 **과대평가한다.** 수익률은 더해지는 것이 아니라 곱해지기 때문이다. $T$기 뒤의 자산 배수는 $\prod_t (1 + r_t)$이지 $(1 + \bar{r})^T$가 아니다.

    올바른 측도는 **기하평균**이다.

    $$
    r_g = \left(\prod_{t=1}^{T} (1 + r_t)\right)^{1/T} - 1
    $$

    이렇게 정의하면 $(1 + r_g)^T = \prod_t (1 + r_t)$가 정확히 성립하므로, $r_g$는 "매기 같은 수익률을 냈다면 실제와 똑같은 결과에 이르렀을 그 수익률"이다. 손실이 원금을 넘을 수 없어 $1 + r_t \ge 0$ 이므로 AM $\ge$ GM 부등식(연습문제 12)을 $1 + r_t$ 에 쓸 수 있고, 그에 의해 언제나 $r_g \le \bar{r}$이고, 등호는 모든 $r_t$가 같을 때만 성립한다.

### 산술평균으로 복리를 예측하면 얼마나 틀리는가

<div class="exbox" markdown>

**보기 9.** <span class="diff easy" title="쉬움"></span> 산술평균으로 복리를 예측하면 얼마나 틀리는가. 6년치 연간 수익률이 $+36\%,\ +23\%,\ -48\%,\ -30\%,\ +15\%,\ +31\%$ 다.

**(1)** 손실 $x$ 를 되돌리는 데 필요한 이익이 $x/(1-x)$ 임을 보이고, $-48\%$ 와 $-50\%$ 에 대해 수치를 내시오.

**(2)** 산술평균을 믿고 6년 복리를 $(1 + \bar r)^T$ 로 예측하면 실제 $\prod_t (1 + r_t)$ 의 몇 배가 되는가. 두 값을 계산해 확인하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 자산이 $x$ 의 비율로 줄었으면 배수가 $1 - x$ 다. 이듬해 이익 $g$ 로 본전에 돌아오려면

    $$
    (1 - x)(1 + g) = 1 \quad\Longrightarrow\quad 1 + g = \frac{1}{1 - x}
    \quad\Longrightarrow\quad g = \frac{1}{1-x} - 1 = \frac{x}{1 - x}
    $$

    이다. **분모에 $1 - x$ 가 있으므로 $g > x$ 이고, $x$ 가 커지면 격차가 폭발한다.** $x \to 1^-$ 에서 $g \to \infty$ 다.

    | 손실 $x$ | 필요한 이익 $x/(1-x)$ |
    |---|---|
    | $30\%$ | $42.9\%$ |
    | $48\%$ | $92.3\%$ |
    | $50\%$ | $100\%$ |
    | $90\%$ | $900\%$ |

    **이 비대칭이 $\bar r \ne r_g$ 의 근원이다.** $+x$ 와 $-x$ 를 한 번씩 겪으면 산술평균은 $0$ 이지만 배수는 $(1+x)(1-x) = 1 - x^2 < 1$ 이다. 수익률을 더하는 셈은 이 $-x^2$ 을 보지 못한다.

    **(2) 해석적으로.** 산술평균은 $\bar r = 0.045$ 다. 그것으로 6년을 굴리면

    $$
    (1 + 0.045)^6 = 1.3023
    $$

    인데 실제 배수는 $1.36 \times 1.23 \times 0.52 \times 0.70 \times 1.15 \times 1.31 = 0.9173$ 이다. 비는

    $$
    \frac{1.3023}{0.9173} = 1.4197
    $$

    이다. **$42\%$ 과대예측이다.** 한편 기하평균은 정의상 $(1 + r_g)^6 = \prod(1+r_t)$ 를 만족하므로 오차가 $0$ 이어야 한다.

    **(3) 수치적으로.**

    ```python
    import numpy as np
    from scipy import stats

    # 6년치 연간 수익률. 큰 이익과 큰 손실이 섞여 있다.
    returns = np.array([0.36, 0.23, -0.48, -0.30, 0.15, 0.31])

    # 산술평균: 수익률을 그냥 더해서 나눈다.
    arith_mean = np.mean(returns)

    # 기하평균은 이렇게 된다. 수익률이 아니라 "성장배수" (1+r)의 기하평균을 낸 뒤 1을 뺀다.
    # 복리는 곱셈으로 쌓이므로 곱셈의 평균인 기하평균이 맞는 요약이다.
    geo_mean = stats.mstats.gmean(1 + returns) - 1

    print(f"Arithmetic mean: {arith_mean:.4f}  ({arith_mean*100:.2f}%)")
    print(f"Geometric  mean: {geo_mean:.4f}  ({geo_mean*100:.2f}%)")
    # 6년을 실제로 곱해 나갔을 때 1달러가 얼마가 되는지
    print(f"Compound value of 1 USD: {np.prod(1 + returns):.4f}")
    # 기하평균을 6번 복리로 굴려도 같은 값이 나온다. 이것이 기하평균의 정의다.
    print(f"Using geo mean:          {(1 + geo_mean)**len(returns):.4f}")

    # 로그를 거친 정의도 같은 값을 준다. 곱을 합으로 바꾼 것이다.
    print(f"로그 정의 exp(mean(log(1+r)))-1: {np.exp(np.mean(np.log(1 + returns))) - 1:.4f}")

    # (1) 손실 x 를 되돌리는 데 필요한 이익은 x/(1-x) 다.
    print()
    for x in (0.30, 0.48, 0.50):
        print(f"  손실 {x:.0%} 회복에 필요한 이익 = x/(1-x) = {x / (1 - x):.4f}  ({100 * x / (1 - x):.1f}%)")
    print(f"  -48% 와 -30% 를 연달아 맞은 뒤 본전까지: "
          f"{1 / ((1 - 0.48) * (1 - 0.30)) - 1:.4f}  (+174.7%)")

    # (2) 산술평균으로 6년 복리를 예측하면 얼마나 틀리는가.
    T = len(returns)
    print(f"\n  산술평균의 예측 (1+rbar)^T = {(1 + arith_mean) ** T:.4f}")
    print(f"  실제            prod(1+r)  = {np.prod(1 + returns):.4f}")
    print(f"  비 = {(1 + arith_mean) ** T / np.prod(1 + returns):.4f}  배 과대예측")
    print(f"  두 평균의 차 rbar - r_g = {arith_mean - geo_mean:.4f}")
    ```

    출력:

    ```
    Arithmetic mean: 0.0450  (4.50%)
    Geometric  mean: -0.0143  (-1.43%)
    Compound value of 1 USD: 0.9173
    Using geo mean:          0.9173
    로그 정의 exp(mean(log(1+r)))-1: -0.0143

      손실 30% 회복에 필요한 이익 = x/(1-x) = 0.4286  (42.9%)
      손실 48% 회복에 필요한 이익 = x/(1-x) = 0.9231  (92.3%)
      손실 50% 회복에 필요한 이익 = x/(1-x) = 1.0000  (100.0%)
      -48% 와 -30% 를 연달아 맞은 뒤 본전까지: 1.7473  (+174.7%)

      산술평균의 예측 (1+rbar)^T = 1.3023
      실제            prod(1+r)  = 0.9173
      비 = 1.4197  배 과대예측
      두 평균의 차 rbar - r_g = 0.0593
    ```

    **(1)의 표가 그대로 나온다.** $48\%$ 손실에는 $92.3\%$ 이익이, $50\%$ 손실에는 정확히 $100\%$ 이익이 필요하다. 그리고 이 자료는 $-48\%$ 와 $-30\%$ 를 연달아 맞았으므로 배수가 $0.52 \times 0.70 = 0.364$ 로 떨어졌고, 거기서 본전까지 올라오려면 $+174.7\%$ 가 필요하다. **두 해의 손실 합 $78\%$ 를 되돌리는 값이 $175\%$ 다.**

    **(2)도 맞는다.** 산술평균의 예측 $1.3023$ 과 실제 $0.9173$ 의 비가 $1.4197$ 이다. 한편 $1 + r_g$ 를 여섯제곱한 값은 $0.9173$ 으로 **실제와 소수점 넷째 자리까지 같다.** 정의가 그것을 보장하기 때문이다. 로그를 거친 정의 $\exp\!\big(\frac1T\sum\ln(1+r_t)\big) - 1$ 도 같은 $-0.0143$ 을 준다. 곱을 합으로 바꾼 것일 뿐이고, 자료가 길면 곱셈이 언더플로하므로 실무에서는 이 꼴을 쓴다.

    **두 평균의 차는 $0.0593$ 인데, 이 자료에서는 "작은 보정"이 아니다.** $\bar r = +4.50\%$ 와 $r_g = -1.43\%$ 는 **부호가 다르다.** 전자를 믿으면 돈을 벌었다고 보고하고 후자를 믿으면 잃었다고 보고한다. 실제로는 $1$ 달러가 $0.9173$ 달러가 되었으니 잃었다.

### 산술평균은 양수인데 원금이 줄어든다

산술평균은 평균 수익률이 4.50%로 양수라고 말하지만, 실제로 투자한 \$1은 \$0.92로 줄어든다. 기하평균은 복리 수익률이 $-1.43\%$로 음수임을 올바르게 보고한다. 이 불일치는 산술평균이 복리의 비대칭성을 무시하기 때문에 생긴다. 50% 손실을 회복하려면 50%가 아니라 100%의 이익이 필요하다.

!!! warning "흔한 실수"
    복리 성장을 요약할 때 산술평균을 쓰지 마라. 곱셈적 과정에 대한 유일하게 올바른 요약은 기하평균이다.

<div class="storybox" markdown>

**그림으로 보는 통계학 4.** 파피루스에 그림으로 남은 같은 사실

<figure markdown>
  ![유클리드 원론 제2권 명제 5 의 본문과 정사각형 그림이 남아 있는 파피루스 조각](./img/agm__papyrus.png){ width=330 align=right }
  <figcaption markdown>옥시링쿠스 파피루스 $29$ 번. 오른쪽 아래에 명제 5 의 그림이 남아 있다 — 큰 네모 하나가 가로·세로 선으로 넷으로 나뉘고 그 가운데 한 칸에 대각선이 그어져 있으며, 네모의 왼쪽 변을 가로질러 가느다란 직사각형이 바깥으로 길게 뻗어 나와 있다. 왼쪽 아래의 붉은 $29$ 는 발굴자가 적어 넣은 것으로 본다. *(Wikimedia Commons, PD-old-100)*</figcaption>
</figure>

이 절이 내내 보인 것은 **기하평균이 산술평균을 넘지 못한다**는 한 가지다. 두 수 $a$, $b$ 에 대해서는 $\dfrac{a+b}2\ge\sqrt{ab}$ 이고, 등호는 $a=b$ 일 때뿐이다. 식으로는 $\left(\sqrt a-\sqrt b\right)^2 \ge 0$ 한 줄이면 증명이 끝난다. 그런데 같은 사실이 **이집트의 쓰레기 더미에서 나온 파피루스 조각**에 그림으로 남아 있다.

$1896$ 년부터 이듬해까지 그렌펠과 헌트가 이집트의 옛 도시 **옥시링쿠스**의 쓰레기 더미에서 파피루스를 쏟아지듯 발굴했다. 그 첫 그룹의 $29$ 번이 유클리드 『원론』 제2권 **명제 5** 의 한 조각인데, 명제의 본문뿐 아니라 **그림까지 함께** 남아 있다(증명은 남아 있지 않다). 그리스 수학의 그림 가운데 가장 오래된 축에 든다. 지금은 펜실베이니아 대학에 있다.

**언제 쓰인 것인지는 아직 다툰다.** 발굴한 두 사람은 글씨체를 보고 $3$ 세기 말이나 $4$ 세기 초로 적었는데, 뒤에 데이비드 파울러의 청으로 다시 살핀 파피루스학자 에릭 터너가 $75$–$125$ 년으로 훨씬 앞당겨 잡았다. 앞의 연대를 따르면 천칠백 년, 뒤의 연대를 따르면 이천 년 가까이 된 그림이다.

명제 5 는 이렇게 말한다 — 선분을 **똑같이 둘로 나눈 점**과 **똑같지 않게 나눈 점**이 있을 때, 같지 않은 두 토막으로 만든 직사각형에 두 점 사이 토막 위의 정사각형을 더하면 절반 위의 정사각형과 같다. 두 토막을 $a$, $b$ 라 하고 식으로 옮기면

$$
ab+\left(\frac{a-b}{2}\right)^2=\left(\frac{a+b}{2}\right)^2
$$

오른쪽에서 $ab$ 를 빼면 남는 것이 제곱 하나이므로 $\left(\dfrac{a+b}{2}\right)^2 \ge ab$ 이고, 양변이 $0$ 이상이라 제곱근을 씌우면 그대로 $\dfrac{a+b}2\ge\sqrt{ab}$ 다. 등호는 두 점이 겹칠 때, 곧 $a=b$ 일 때다. **두 점이 얼마나 벌어져 있느냐가 두 평균의 간격을 정하고**, 위 보기에서 산술평균 $4.50\%$ 와 기하평균 $-1.43\%$ 가 그만큼 벌어진 것은 해마다의 수익률이 그만큼 들쭉날쭉했다는 말이다.

**그리스 사람들은 넓이로 말했고 우리는 제곱근으로 적는다.** 파피루스의 그림에서 큰 정사각형이 $\left(\dfrac{a+b}{2}\right)^2$ 이고, 정사각형의 왼쪽 변을 가로질러 바깥으로 길게 뻗어 나온 가느다란 직사각형이 $ab$ 다. 정사각형이 넷으로 나뉘어 생긴 작은 네모 하나가 $\left(\dfrac{a-b}{2}\right)^2$ 이고, 명제 5 는 **그 둘을 더하면 큰 정사각형이 된다**고 말한다 — 위의 식을 넓이로 적은 것이 그림 한 장이다. 같은 사실을 다른 언어로 적었을 뿐이라, 긴 세월을 사이에 두고도 그림과 식이 곧바로 포개진다.

*확인한 곳 — [Wikipedia 「Oxyrhynchus Papyri」](https://en.wikipedia.org/wiki/Oxyrhynchus_Papyri) · [P.Oxy. I 29 — 유클리드 『원론』 II.5 조각](https://en.wikipedia.org/wiki/Papyrus_Oxyrhynchus_29) — 그렌펠과 헌트의 발굴, 펜실베이니아 대학 소장 · 발굴 연도($1896$–$97$)와 연대를 둘러싼 다툼($3$–$4$ 세기 ↔ 터너의 $75$–$125$ 년), 증명이 남아 있지 않다는 것, 붉은 $29$ 를 발굴자가 적어 넣은 것으로 본다는 것은 [B. Casselman 「One of the oldest extant diagrams from Euclid」](https://personal.math.ubc.ca/~cass/Euclid/papyrus/papyrus.html) 에서 확인했다 · 그림의 생김새(넷으로 나뉜 큰 정사각형과 한 칸의 대각선, 왼쪽 변을 가로질러 바깥으로 뻗은 가느다란 직사각형, 붉은 $29$)는 위 사진에서 직접 읽었고, 그렌펠과 헌트가 보고서에 옮겨 그린 같은 그림과 맞추어 보았다 · 그림 파일은 [Commons 「P. Oxy. I 29」](https://commons.wikimedia.org/wiki/File:P._Oxy._I_29.jpg)*

</div>

---

## 7. 평균, 중앙값, 최빈값 및 그 밖의 측도 비교

**평균**은 이상치가 없고 대칭적으로 분포한 연속 자료에 가장 적합하다. 모든 자료점을 쓰지만 극단값에 민감하다.

**중앙값**은 치우친 분포나 이상치가 있는 자료에 선호된다. 가운데 값을 나타내며 극단 관측값에 로버스트하다.

**최빈값**은 범주형 자료나 가장 흔한 값을 찾을 때 가장 유용하다. 명목 자료(예: 가장 인기 있는 색)에도 쓸 수 있다.

!!! note "분포 모양과의 관계 — 정리가 아니라 경험칙이다"

    - **대칭 분포:** 평균 ≈ 중앙값 ≈ 최빈값
    - **오른쪽으로 치우친 분포:** 최빈값 < 중앙값 < 평균
    - **왼쪽으로 치우친 분포:** 평균 < 중앙값 < 최빈값

    **세 줄 모두 정리가 아니다.** 대개 맞지만 반례가 있다. 보기 8 에서 왼쪽으로
    치우쳤는데도 평균이 중앙값보다 큰 자료를 직접 만든다. 그러므로 이 순서를
    보고 왜도의 방향을 **단정하지는 말아야** 한다. 방향을 재려면 왜도를 계산하는
    쪽이 옳고, 그것도 한계가 있다([왜도와 첨도](../shape/skewness_kurtosis.md)).

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
어느 작은 회사에 직원 다섯 명이 있고 연봉(천 달러 단위)이 $35, 40, 42, 45, 250$이다.

**(a)** 평균과 중앙값을 계산하라.
**(b)** 최고경영자의 연봉 $\$250\text{k}$를 $\$500\text{k}$로 바꿔라. 평균과 중앙값을 다시 계산하라. 어느 쪽이 더 많이 변했는가?
**(c)** 중앙값이 *로버스트한* 중심경향 측도이고 평균은 그렇지 않은 이유를 설명하라.

</div>

??? success "풀이"
    (a) $\bar{x} = 412/5 = 82.4$, 중앙값 $= 42$.

    (b) 바꾼 뒤 $\bar{x} = 662/5 = 132.4$이고 중앙값은 여전히 $= 42$다. 평균은 50만큼(60.7%) 뛰었고 중앙값은 그대로다.

    (c) 중앙값은 관측값의 *순위*에만 의존하므로, 순위를 유지한 채 어느 한 관측값의 크기를 바꿔도 변하지 않는다. 중앙값의 붕괴점은 50%에 가깝다. 임의로 옮기려면 자료의 절반 정도를 오염시켜야 한다. 평균의 붕괴점은 0이다. 극단 관측값 하나가 평균을 임의로 멀리 옮길 수 있다. 로버스트성과 효율 사이의 이 트레이드오프(trade-off)는 피할 수 없다(연습문제 7).

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
다음 그룹 도수분포표에서 평균과 분산을 추정하라.

| 점수 구간 | 중간값 $m_i$ | 도수 $f_i$ |
|:---:|:---:|:---:|
| 50–59 | 54.5 | 3 |
| 60–69 | 64.5 | 5 |
| 70–79 | 74.5 | 10 |
| 80–89 | 84.5 | 8 |
| 90–99 | 94.5 | 4 |

$\bar{x} = \sum f_i m_i / \sum f_i$와 $s^2 = \sum f_i (m_i - \bar{x})^2 / (n - 1)$을 쓰라. 이것이 왜 정확한 값이 아니라 *추정값*인가?

</div>

??? success "풀이"
    $\sum f_i m_i = 163.5 + 322.5 + 745 + 676 + 378 = 2285$이므로 $\bar{x} = 2285/30 \approx 76.17$이다.

    가중 제곱편차의 총합은 $\sum f_i (m_i - \bar{x})^2 \approx 4016.7$이므로 $s^2 \approx 4016.7/29 \approx 138.5$, $s \approx 11.77$이다.

    **추정값인 이유는** 각 구간의 모든 관측값을 중간값 $m_i$로 대체하기 때문이다. "70–79"의 실제 점수는 모두 74.5인 것이 아니라 70 에서 79 사이 어디에나 있을 수 있다. 평균은 각 구간 안의 자료가 중간값을 중심으로 대칭으로(예: 균등하게) 흩어져 있으면 정확하지만, 분산은 그 가정 아래서는 구간 **안**의 흩어짐을 빠뜨리므로 작게 나온다. 다만 밀도가 매끄럽고 구간이 좁으면 사정이 반대여서, 구간 자료의 분산이 오히려 구간 폭 $h$ 에 대해 $h^2/12$ 쯤 크게 나온다(셰퍼드 보정, 5.6절 [분산의 표집분포](../../ch05/applications/sample_variance.md) 연습문제 8 에서 다룬다). 두 근사 모두 구간이 좁아질수록 좋아진다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff easy" title="쉬움"></span>
관측값이 $n = 100$개이고 표본평균(sample mean)이 50, 표본표준편차가 10인 자료가 있다. 관측값 하나가 60에서 1060으로 오염되었다. 표본평균은 어떻게 변하는가? 표본표준편차는 어떻게 변하는가? 10% 절사평균에서는 어떻게 될지와 비교하라.

</div>

??? success "풀이"
    **평균:** 새 평균은 $\bar{x}_{\text{new}} = 50 + (1060 - 60)/100 = 50 + 10 = 60$이다. 평균이 10만큼, 즉 표본표준편차 하나만큼 뛰었다.

    **표준편차:** 새 관측값이 제곱편차 합에 기여하는 몫이 커진다. $\sum (x_i - \bar{x})^2$이 대략 $(1060 - 60)^2 \approx 10^6$만큼 늘어난다. 정확히 다시 계산하면 제곱합이 $99 \times 100 = 9{,}900$에서 $1{,}019{,}900$으로 늘어 $s^2_{\text{new}} = 1{,}019{,}900/99 \approx 10{,}302$이므로 $s_{\text{new}} \approx 101.5$로 열 배 넘게 부풀려진다.

    **10% 절사평균:** 오염된 관측값은 최댓값이 되므로 잘려 나간다. 정의 3 대로라면 양끝에서 $\lceil 0.1 \times 100/2 \rceil = 5$개씩 버리고 가운데 $90$개로 계산하며(`trim_mean(x, 0.1)` 처럼 꼬리마다 $10\%$씩 자르면 가운데 $80$개), 어느 쪽이든 거의 영향을 받지 않는다. 변화가 0.1 단위 미만일 수 있다.

    교훈: 오염된 관측값 하나가 평균을, 특히 표준편차를 심하게 왜곡할 수 있는 반면 절사평균은 거의 영향을 받지 않는다. 실제 자료에서 로버스트 통계가 중요한 이유가 이것이다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
표본평균 $\bar{x} = (1/n)\sum x_i$이 $c \in \mathbb{R}$에 대해 $\sum (x_i - c)^2$을 최소화하는 유일한 값임을 증명하라. 중앙값은 무엇을 최소화하는가?

</div>

??? success "풀이"
    **평균:** $f(c) = \sum (x_i - c)^2$을 $c$에 대해 미분한다.

    $$
    f'(c) = -2 \sum (x_i - c) = 0 \implies c = \frac{1}{n}\sum x_i = \bar{x}
    $$

    $f''(c) = 2n > 0$이므로 이것이 유일한 최솟값이다. 평균은 제곱오차를 최소화한다.

    **중앙값:** *중앙값*은 절대오차 손실 $g(c) = \sum |x_i - c|$을 최소화한다. 증명은 열미분(subgradient)으로 진행된다. $|x - c|$의 $c$에 대한 도함수가 $-\mathrm{sign}(x - c)$이므로 $g'(c) = -(\#\{x_i > c\} - \#\{x_i < c\})$이다. 이를 0으로 두려면 $c$보다 큰 $x_i$의 개수가 작은 것의 개수와 같아야 하는데, 이것이 중앙값의 정의다. $n$이 홀수이면 기울기가 $0$인 구간은 없고, 기울기의 부호가 음에서 양으로 바뀌는 가운데 점이 최소점이다(정리 2 의 증명).

    두 측도는 자료를 상수 위로 사영한 $L^2$ 사영과 $L^1$ 사영에 각각 해당한다 — 자료 $(x_1, \ldots, x_n)$ 에 가장 가까운 상수 $(c, \ldots, c)$ 를 찾되, 거리를 제곱의 합으로 재면 평균이, 절댓값의 합으로 재면 중앙값이 나온다는 뜻이다. 이 특성화는 분위수(quantile) 회귀로 확장된다. $\tau$번째 분위수는 $\rho_\tau(u) = u(\tau - \mathbf{1}\{u < 0\})$일 때 비대칭 절대손실 $\sum \rho_\tau(x_i - c)$를 최소화한다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
**최빈값**은 밀도(또는 확률질량함수(probability mass function))를 최대로 만드는 $x$의 값이다. 연속인 단봉 대칭분포에서는 (평균이 존재하면) 평균, 중앙값, 최빈값이 모두 일치한다. 그러나 두 가우시안의 *혼합*에서는 "대칭인" 혼합이라도 최빈값이 평균과 어긋날 수 있다. 이봉 대칭 혼합을 하나 만들어 모든 최빈값을 찾고, 자료 분석가가 각각을 언제 보고해야 하는지 설명하라.

</div>

??? success "풀이"
    $\phi(\cdot; \mu, \sigma)$를 정규밀도라 할 때 $f(x) = 0.5 \cdot \phi(x; -3, 1) + 0.5 \cdot \phi(x; 3, 1)$을 생각하자. 이 혼합은 $x = 0$에 대해 대칭이다.

    - **평균** $= \mu = 0$ (대칭성).
    - **중앙값** $= 0$ (대칭성).
    - **최빈값** $\approx -3$과 $+3$ ($f$의 극대점. 두 봉우리가 멀리 떨어져 있어 극대점이 $\pm 3$에서 $10^{-7}$도 벗어나지 않는다).

    평균과 중앙값이 밀도의 *골*에, 즉 관측이 *가장 드물게* 나오는 지점에 떨어진다. 정의로는 옳은 중심 측도지만 이봉 분포에서는 그릇된 인상을 준다.

    **무엇을 보고할 것인가:** 히스토그램이나 밀도추정이 이봉성을 드러내면 분석가는 중심 측도 하나만이 아니라 최빈값들과 그 상대적 비중을 서술해야 한다. "평균 가구소득은 \$60,000입니다"는 계산으로는 옳지만, 밑바탕 분포가 이봉(노동계층 대 전문직 계층)이라면 오해를 부른다. 시각화가 먼저이고 중심경향 요약은 그다음이다. 현대의 보고 관행이 요약통계량과 함께 **커널밀도 그림**을 싣는 이유가 정확히 이것이다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
**붕괴점(breakdown point)** 은 추정량이 무너지기 전까지 견딜 수 있는 오염 비율이다. 평균, 절사평균, 중앙값의 붕괴점을 수치로 확인하라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(0)
    base = rng.normal(50, 10, 100)

    print(f"{'오염 비율':>10}{'평균':>12}{'10% 절사':>12}{'25% 절사':>12}{'중앙값':>11}")
    for frac in (0.0, 0.05, 0.10, 0.20, 0.30, 0.49):
        x = base.copy()
        k = int(frac * 100)
        if k:
            x[:k] = 1e6                      # 극단값으로 오염시킨다
        print(f"{frac:>10.2f}{x.mean():>12.1f}{stats.trim_mean(x, 0.10):>12.2f}"
              f"{stats.trim_mean(x, 0.25):>12.2f}{np.median(x):>11.2f}")
    ```

    출력:

    ```
         오염 비율          평균      10% 절사      25% 절사        중앙값
          0.00        50.8       50.73       50.38      50.73
          0.05     50048.3       51.69       51.21      51.75
          0.10    100045.7       52.77       52.08      52.17
          0.20    200041.2   125046.93       55.36      54.12
          0.30    300036.2   250040.68   100051.97      57.39
          0.49    490025.8   487527.68   480030.67      69.12
    ```

    **각 추정량이 정확히 예측된 지점에서 무너진다.**

    | 추정량 | 붕괴점 | 표에서 확인 |
    |---|---|---|
    | 평균 | $0\%$ | 오염 $5\%$에서 이미 $50048$ |
    | $10\%$ 절사평균 | $10\%$ | $10\%$까지 견디다 $20\%$에서 붕괴 |
    | $25\%$ 절사평균 | $25\%$ | $20\%$까지 견디다 $30\%$에서 붕괴 |
    | 중앙값 | $50\%$ | $49\%$ 오염에서도 $69.1$ |

    **평균의 붕괴점이 $0$이라는 것이 핵심이다.** 관측 **하나**만 무한대로 보내면 평균도 무한대가 된다. 오염 비율이 얼마나 작든 상관없다. 연습문제 1과 3에서 본 현상의 일반형이다.

    **$\alpha$ 절사평균의 붕괴점은 $\alpha$다.** 여기서 $\alpha$는 `trim_mean` 의 인수, 곧 꼬리마다 자르는 비율이다(정의 3 의 표기로는 $2\alpha$ 절사평균이다. 보기 4 참조). 양쪽에서 $\alpha$씩 잘라 내므로 그만큼의 오염은 잘려 나간다. 그보다 많으면 오염값이 남은 자료 안으로 들어온다.

    **중앙값의 붕괴점 $50\%$가 이론적 최댓값이다.** 자료의 절반 이상이 오염되면 어느 쪽이 "진짜"인지 판별할 원리적 근거가 없다. 위치에 대해 등변인(자료를 $a$만큼 옮기면 추정값도 $a$만큼 옮겨 가는) 추정량이라면 어느 것도 $50\%$를 넘을 수 없다.

    **붕괴점만으로 고를 수는 없다.** 붕괴점이 높다고 무조건 좋은 추정량이 아니다. 오염이 없을 때의 효율을 함께 봐야 하며, 그것이 다음 문제다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
붕괴점이 높으면 대가가 있다. 오염이 **없을 때** 중앙값이 평균보다 얼마나 비효율적인지 재고, 꼬리가 두꺼워지면 어떻게 역전되는지 보여라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(0)
    B, n = 200_000, 25

    print(f"{'분포':>7}{'Var(평균)':>14}{'Var(중앙값)':>13}{'Var(25% 절사)':>15}{'중앙값 효율':>13}")
    for label, draw in [("정규", lambda: rng.normal(0, 1, (B, n))),
                        ("t(3)", lambda: rng.standard_t(3, (B, n))),
                        ("코시", lambda: rng.standard_cauchy((B, n)))]:
        x = draw()
        v_mean = x.mean(1).var()
        v_med = np.median(x, axis=1).var()
        v_trim = stats.trim_mean(x, 0.25, axis=1).var()
        print(f"{label:>7}{v_mean:>14.4f}{v_med:>13.4f}{v_trim:>15.4f}"
              f"{v_mean / v_med:>13.4f}")

    print(f"\n정규분포에서 중앙값의 점근 상대효율 이론값 2/pi = {2 / np.pi:.4f}")
    ```

    출력:

    ```
         분포       Var(평균)     Var(중앙값)    Var(25% 절사)       중앙값 효율
         정규        0.0400       0.0618         0.0471       0.6483
       t(3)        0.1203       0.0751         0.0626       1.6004
         코시   145970.0658       0.1113         0.1242 1311827.9195

    정규분포에서 중앙값의 점근 상대효율 이론값 2/pi = 0.6366
    ```

    | 분포 | Var(평균) | Var(중앙값) | 중앙값 효율 |
    |---|---|---|---|
    | 정규 | $0.0400$ | $0.0618$ | $0.648$ |
    | $t_3$ | $0.1203$ | $0.0751$ | $1.600$ |
    | 코시 | $145970$ | $0.1113$ | $1.3 \times 10^{6}$ |

    **정규분포에서 중앙값은 평균보다 나쁘다.** 효율 $0.648$은 이론값 $2/\pi = 0.637$과 맞으며, **중앙값으로 같은 정밀도를 얻으려면 표본이 약 $1.57$배 필요하다**는 뜻이다. 자료가 정말 정규라면 평균을 쓰는 것이 옳다.

    **$t_3$에서 이미 역전된다.** 자유도 $3$은 분산이 존재하는 정도의 가벼운 두꺼운 꼬리인데도 중앙값이 $1.6$배 낫다.

    **코시에서는 비교가 무의미해진다.** 평균의 분산이 $145970$으로 나왔지만 이 수는 어떤 유한한 참값을 추정한 것이 아니다. **코시분포는 평균이 존재하지 않으므로** 표본평균의 분산도 무한대이고, $145970$은 몇몇 극단 표본이 우연히 정한 값일 뿐이다. 표본을 아무리 키워도 표본평균은 수렴하지 않는다(코시의 표본평균은 원래 코시분포와 같은 분포를 갖는다). 중앙값은 멀쩡히 작동한다.

    **$25\%$ 절사평균이 세 상황 모두에서 좋은 절충이다.** 정규에서 $0.0471$로 평균($0.0400$)에 가깝고, $t_3$에서는 중앙값보다도 낫고($0.0626$ 대 $0.0751$), 코시에서도 중앙값($0.1113$)에 가까운 $0.1242$다. 여기서도 $25\%$는 `trim_mean` 의 인수, 곧 꼬리마다 자르는 비율이다.

    !!! tip "실무 지침"
        - 자료가 정규에 가깝다고 믿을 근거가 있으면 **평균**.
        - 꼬리가 두껍거나 이상치가 의심되면 **절사평균이나 중앙값**.
        - 확신이 없으면 **$20$–$25\%$ 절사평균**이 안전하다. 정규에서 잃는 효율이 위 표의 $25\%$ 절사평균으로 $15\%$ 쯤($0.0400/0.0471 \approx 0.85$)이고 오염에서 얻는 것은 훨씬 크다.
        - **둘 다 계산해 보라.** 평균과 중앙값이 크게 다르면 그 자체가 왜도나 이상치의 신호다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
산술평균이 **틀린 답**이 되는 두 상황을 제시하고, 각각 기하평균과 조화평균(harmonic mean)이 왜 옳은지 보여라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    from scipy import stats

    # (1) 곱해지는 양: 수익률
    r = np.array([0.50, -0.30, 0.40, -0.20, 0.25])
    growth = np.prod(1 + r)
    n = len(r)
    print("연간 수익률", r)
    print(f"  산술평균 {r.mean():.4%}  → 5년 뒤 {(1 + r.mean()) ** n:.4f}배  (틀림)")
    print(f"  기하평균 {growth ** (1 / n) - 1:.4%}  → 5년 뒤 {growth:.4f}배")
    print(f"  실제 누적 {growth:.4f}배")

    # (2) 나누어지는 양: 속력
    d, v = 100.0, np.array([60.0, 40.0])
    print(f"\n같은 거리 {d}km 를 각각 {v[0]}, {v[1]} km/h 로 달리면")
    print(f"  산술평균 {v.mean():.2f} km/h  (틀림)")
    print(f"  조화평균 {len(v) / np.sum(1 / v):.2f} km/h")
    print(f"  실제: {2 * d}km 를 {d / v[0] + d / v[1]:.4f}시간 → "
          f"{2 * d / (d / v[0] + d / v[1]):.2f} km/h")

    x = np.array([1.0, 2.0, 4.0, 8.0])
    print(f"\nAM ≥ GM ≥ HM:  {x.mean():.4f} ≥ {stats.gmean(x):.4f} ≥ {stats.hmean(x):.4f}")
    ```

    출력:

    ```
    연간 수익률 [ 0.5  -0.3   0.4  -0.2   0.25]
      산술평균 13.0000%  → 5년 뒤 1.8424배  (틀림)
      기하평균 8.0099%  → 5년 뒤 1.4700배
      실제 누적 1.4700배

    같은 거리 100.0km 를 각각 60.0, 40.0 km/h 로 달리면
      산술평균 50.00 km/h  (틀림)
      조화평균 48.00 km/h
      실제: 200.0km 를 4.1667시간 → 48.00 km/h

    AM ≥ GM ≥ HM:  3.7500 ≥ 2.8284 ≥ 2.1333
    ```

    **(1) 곱해지는 양에는 기하평균.** 산술평균 수익률 $13\%$로 계산하면 $5$년 뒤 $1.84$배가 되어야 하지만 실제는 $1.47$배다. 수익률은 **더해지는 것이 아니라 곱해지므로**, 올바른 평균은

    $$
    \bar{r}_{\text{기하}} = \left(\prod_i (1+r_i)\right)^{1/n} - 1 = 8.01\%
    $$

    이고, 이것으로 계산하면 정확히 $1.47$배가 나온다.

    **변동성이 클수록 격차가 커진다.** $+50\%$ 뒤 $-50\%$는 원금의 $75\%$가 되지만 산술평균은 $0\%$라고 말한다. 펀드 광고의 "연평균 수익률"이 산술평균인지 기하평균(CAGR)인지 반드시 확인해야 하는 이유다.

    **(2) 나누어지는 양에는 조화평균.** 같은 **거리**를 다른 속력으로 달릴 때, 느린 구간에서 시간을 더 많이 쓰므로 평균 속력이 $50$이 아니라 $48$이다.

    다만 조건이 중요하다. 같은 **시간**씩 달렸다면 산술평균 $50$이 맞다. **무엇이 고정되어 있는지가 어느 평균을 쓸지 정한다.**

    **일반 원리.** 세 평균은 모두 $\left(\frac{1}{n}\sum x_i^p\right)^{1/p}$ 꼴의 멱평균이며 $p = 1, 0, -1$에 해당한다($p = 0$ 은 $p \to 0$ 의 극한으로 읽으며, 그 극한이 기하평균이다). 양수 $x_i$에서 멱평균은 $p$에 대해 증가하므로(멱평균 부등식 — $p$가 클수록 큰 값에 무게가 실린다) AM $\ge$ GM $\ge$ HM이 항상 성립하고, 등호는 모든 값이 같을 때만 성립한다. 증명은 연습문제 12·14 에 있다.

    | 상황 | 평균 |
    |---|---|
    | 더해지는 양 (소득, 무게) | 산술 |
    | 곱해지는 양 (성장률, 배율) | 기하 |
    | 비율의 평균, 분자가 고정 (속력, 처리율) | 조화 |
    | $F_1$ 점수 (정밀도와 재현율) | 조화 |

    마지막 줄도 같은 원리다. $F_1$이 조화평균인 것은 한쪽이 아주 작을 때 전체가 작아지도록 하기 위해서다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
연습문제 5가 최빈값의 개념적 문제를 다루었다면, 실무적 문제는 더 심각하다. **연속 자료에서 최빈값을 추정하는 것이 왜 어려운지** 수치로 보여라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    from scipy.stats import gaussian_kde

    rng = np.random.default_rng(1)
    n, B = 300, 2000
    grid = np.linspace(-5, 5, 1000)

    mean = np.empty(B); med = np.empty(B)
    mode_hist = np.empty(B); mode_kde = np.empty(B)
    for b in range(B):
        d = rng.normal(0, 1, n)                  # 참 최빈값은 0
        mean[b] = d.mean()
        med[b] = np.median(d)
        h, e = np.histogram(d, bins=20)
        mode_hist[b] = ((e[:-1] + e[1:]) / 2)[h.argmax()]
        mode_kde[b] = grid[gaussian_kde(d)(grid).argmax()]

    print(f"N(0,1) 에서 n={n}, 반복 {B}회 (참값 0)")
    for label, v in [("표본평균", mean), ("표본중앙값", med),
                     ("최빈값 (히스토그램 20구간)", mode_hist), ("최빈값 (KDE)", mode_kde)]:
        print(f"  {label:<26} 평균 {v.mean():+.4f}   표준편차 {v.std():.4f}")

    print(f"\n최빈값(히스토그램)은 표본평균보다 {mode_hist.std() / mean.std():.1f}배 흔들린다")
    print(f"최빈값(KDE)은          {mode_kde.std() / mean.std():.1f}배")
    ```

    출력:

    ```
    N(0,1) 에서 n=300, 반복 2000회 (참값 0)
      표본평균                       평균 -0.0014   표준편차 0.0590
      표본중앙값                      평균 -0.0010   표준편차 0.0714
      최빈값 (히스토그램 20구간)           평균 -0.0260   표준편차 0.3227
      최빈값 (KDE)                  평균 +0.0059   표준편차 0.1981

    최빈값(히스토그램)은 표본평균보다 5.5배 흔들린다
    최빈값(KDE)은          3.4배
    ```

    네 추정량 모두 편향은 거의 없다(참값 $0$ 근처). **차이는 변동성이다.**

    | 추정량 | 표준편차 |
    |---|---|
    | 표본평균 | $0.059$ |
    | 표본중앙값 | $0.071$ |
    | 최빈값 (히스토그램) | $\mathbf{0.323}$ |
    | 최빈값 (KDE) | $0.198$ |

    히스토그램 최빈값은 표본평균보다 **$5.5$배** 흔들린다. 분산으로는 $5.5^2 \approx 30$배다. 표본평균의 분산은 $1/n$로 줄지만 최빈값 추정량의 분산은 그보다 느리게 줄므로(아래 셋째 이유), 같은 정밀도를 얻는 데 드는 표본은 $30$배로도 모자란다.

    **왜 이렇게 나쁜가.** 세 가지 이유가 겹친다.

    - **정보를 거의 쓰지 않는다.** 평균은 모든 관측을 쓰고 중앙값은 순위 전체를 쓰지만, 최빈값은 사실상 **가장 붐비는 구간 하나**만 본다.
    - **연속분포에서 최빈값은 자료에 직접 존재하지 않는다.** 모든 관측값이 서로 다르므로 보기 7 에서 본 대로 모든 관측이 똑같이 "가장 자주 나온 값"이 되어 정의가 뜻을 잃는다. 반드시 **구간화나 평활**을 거쳐야 하고, 그 선택이 답을 바꾼다.
    - **밀도의 최댓값 위치는 추정하기 어려운 양이다.** 밀도 자체보다 수렴 속도가 느리다.

    **그러면 최빈값은 언제 쓰는가.**

    - **범주형 자료**에서는 자연스럽고 유일하게 뜻이 통하는 중심 측도다. "가장 많이 팔린 색상"에는 평균이 없다.
    - **이산 자료**에서 값의 종류가 적을 때.
    - **다봉 분포를 보고할 때.** 연습문제 5에서 본 대로, 봉우리가 둘이면 평균 하나로 요약하는 것이 오히려 오해를 부른다. 이때는 최빈값들을 **위치의 추정값이 아니라 구조의 서술**로 쓴다.

    **연속 자료에서 "최빈값"을 보고할 일이 생기면 KDE 대역폭이나 구간 수를 반드시 밝히고, 그 선택에 얼마나 민감한지 함께 보여야 한다.** 그렇지 않은 최빈값 보고는 재현할 수 없다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
대칭인 단봉 분포에서는 평균, 중앙값, 최빈값이 같고, 오른쪽으로 치우친 분포에서는 흔히 최빈값 < 중앙값 < 평균의 순서가 된다. 평균이 유한하고 밀도가 반직선 위에서 양이며 위쪽 꼬리에서 감소하는(지수분포(exponential distribution)나 로그정규분포 같은 전형적인 오른쪽 치우친 분포) 연속분포에서 $\mu - m$을 중앙값 양쪽의 적분으로 나타내고, 이 조건만으로 **평균이 중앙값보다 크다**고 할 수 있는지 따져라. 지수분포에서는 어떤가?

</div>

??? success "풀이"
    $m$을 중앙값($P(X \le m) = P(X \ge m) = 1/2$)이라 하고 $\mu = \mathbb{E}[X]$라 하자.

    $$
    \mu - m = \mathbb{E}[X - m] = \int_{-\infty}^m (x - m) f(x)\,dx + \int_m^{\infty} (x - m) f(x)\,dx
    $$

    첫 적분에서 $u = m - x$로, 둘째 적분에서 $v = x - m$으로 치환하면

    $$
    \mu - m = -\int_0^{\infty} u\, f(m - u)\,du + \int_0^{\infty} v\, f(m + v)\,dv = \int_0^{\infty} v\,[f(m + v) - f(m - v)]\,dv
    $$

    이다($x < 0$에서는 $f = 0$으로 둔다). 부호는 거리 $v$로 가중한 두 쪽 밀도의 차가 정한다. 모든 $v > 0$에서 $f(m + v) \ge f(m - v)$이고 어딘가에서 부등호가 엄격하면 피적분함수가 음이 아니므로 $\mu - m > 0$이다. 이것이 **충분조건**이다.

    **문제의 조건만으로는 충분하지 않다.** 확률 $0.4$를 $[0, 1]$에, $0.6$을 $[10, 11]$에 고르게 두고, 아주 작은 확률을 나머지 구간과 $11$ 너머의 감소하는 꼬리에 퍼뜨리자. 밀도는 반직선 위에서 양이고 위쪽 꼬리에서 감소하지만, 중앙값은 $10 + 0.1/0.6 \approx 10.2$ 근처이고 평균은 $0.4 \times 0.5 + 0.6 \times 10.5 \approx 6.5$ 근처라 **평균이 중앙값보다 작다.** 보기 8 의 반례를 연속분포로 옮긴 것이다. 7절의 쪽지가 적은 대로 「오른쪽으로 치우치면 평균 > 중앙값」은 정리가 아니라 경험칙이다.

    지수분포는 위 충분조건도 만족하지 않지만($v < m$에서는 $f(m - v) > f(m + v)$다) 직접 계산하면 된다. Exponential$(\lambda)$은 $m = \ln(2)/\lambda \approx 0.693/\lambda$인 반면 $\mu = 1/\lambda > 0.693/\lambda$이다.

---

<div class="drillbox" markdown>

**연습문제 11.** <span class="diff easy" title="쉬움"></span>
어떤 투자의 연간 수익률이 $+20\%$, $-20\%$, $+20\%$, $-20\%$다. 산술평균과 기하평균을 계산하라. 투자한 \$1000의 최종 가치는 얼마인가?

</div>

??? success "풀이"
    산술평균: $(0.20 - 0.20 + 0.20 - 0.20)/4 = 0$. 산술평균은 성장이 없다고 말한다.

    기하평균은 이렇게 된다.

    $$
    r_g = (1.20 \times 0.80 \times 1.20 \times 0.80)^{1/4} - 1 = (0.9216)^{1/4} - 1 \approx -0.0202
    $$

    최종 가치: $1000 \times 1.20 \times 0.80 \times 1.20 \times 0.80 = 1000 \times 0.9216 = \$921.60$.

    기하평균은 연 약 2%의 손실을 올바르게 나타내는 반면, 산술평균은 본전이라고 잘못 말한다.

---

<div class="drillbox" markdown>

**연습문제 12.** <span class="diff med" title="중간"></span>
음이 아닌 값들에 대해 기하평균이 언제나 산술평균 이하임을 보여라. 등호는 언제 성립하는가?

</div>

??? success "풀이"
    이것이 **산술–기하평균 부등식(AM-GM)** 이다. 음이 아닌 값 $a_1, \ldots, a_n$에 대해

    $$
    \frac{a_1 + a_2 + \cdots + a_n}{n} \ge (a_1 \cdot a_2 \cdots a_n)^{1/n}
    $$

    이다.

    **옌센 부등식을 이용한 증명:** 값 가운데 $0$이 있으면 우변이 $0$이라 자명하므로 모두 양수라 하자. 로그는 오목함수다. 옌센 부등식에 의해

    $$
    \log\left(\frac{1}{n}\sum_{i=1}^n a_i\right) \ge \frac{1}{n}\sum_{i=1}^n \log(a_i) = \log\left(\prod_{i=1}^n a_i\right)^{1/n}
    $$

    이다. $\log$가 순증가함수이므로 양변에 지수를 취하면 AM $\ge$ GM을 얻는다.

    등호는 $a_1 = a_2 = \cdots = a_n$일 때에 한해 성립한다. 순오목(strictly concave)함수에서는 값이 하나라도 다르면 옌센 부등식이 등호 없이 성립하기 때문이다.

---

<div class="drillbox" markdown>

**연습문제 13.** <span class="diff med" title="중간"></span>
표본평균과 중앙값은 둘 다 대칭 분포의 "중심"을 추정한다. (a) 정규분포와 (b) 라플라스(이중지수) 분포 아래에서 **둘의 상대 효율을 비교하라**.

</div>

??? success "풀이"
    평균에 대한 중앙값의 점근 상대효율(asymptotic relative efficiency, [ARE](../../glossary.md#are))은 $n$ 이 클 때의 분산비 $\mathrm{ARE}(\tilde X, \bar X) = \operatorname{Var}(\bar X)/\operatorname{Var}(\tilde X)$이며, 값이 작을수록 중앙값의 효율이 낮다.

    **(a) 정규분포:** $\mathrm{ARE} = 2/\pi \approx 0.637$. 평균이 $\pi/2$배 더 효율적이다. 표본 크기 100에서 중앙값의 분산은 관측값 63개만으로 계산한 평균의 분산과 같다. 자료가 정규분포일 때 중앙값을 쓰면 치르는 효율 손실로 흔히 인용되는 수다.

    **(b) 라플라스 분포**(밀도가 $\propto e^{-|x|}$로 정규분포보다 꼬리가 두껍다): $\mathrm{ARE} = 2 > 1$. 중앙값이 평균보다 두 배 효율적이다. 라플라스 꼬리에서는 극단 관측값이 담고 있는 정보에 비해 영향력이 크므로 평균이 "낭비적"이다.

    **교훈:** 평균과 중앙값 사이의 선택은 로버스트성만의 문제가 아니라 추정량을 분포의 꼬리 행동에 맞추는 문제다. 정규성(normality) 아래에서는 평균이 불편추정량(unbiased estimator) 가운데 분산이 가장 작고, 꼬리가 더 두꺼운 분포에서는 중앙값(또는 다른 로버스트 추정량)이 훨씬 효율적일 수 있다. 이것이 (꼬리가 얇을 때 효율적인) 평균과 (꼬리가 두꺼울 때 효율적인) 중앙값 사이를 보간하는 M-추정량(후버 1964)의 이론적 토대다.

---

<div class="drillbox" markdown>

**연습문제 14.** <span class="diff hard" title="어려움"></span>
양수 $a_1, \ldots, a_n$의 **조화평균**은 $H = n / \sum_i (1/a_i)$이다. 부등식 $H \le G \le A$(조화 $\le$ 기하 $\le$ 산술)를 증명하고, 조화평균이 *올바른* 평균인 경우를 설명하라.

</div>

??? success "풀이"
    **증명:** $1/a_1, \ldots, 1/a_n$에 AM-GM 부등식을 적용하면

    $$
    \frac{1}{n}\sum_i \frac{1}{a_i} \ge \left(\prod_i \frac{1}{a_i}\right)^{1/n} = \frac{1}{G}
    $$

    이다. 양변이 양수이므로 역수를 취하면 $H = n / \sum_i (1/a_i) \le G$이다. 연습문제 12의 $G \le A$와 결합하면 $H \le G \le A$를 얻는다.

    **조화평균이 올바른 경우:** 조화평균은 **비율**을 제대로 평균 낸다. 예를 들면 다음과 같다.

    - 서로 다른 속도로 같은 *거리*를 이동할 때의 평균 속도. 시속 60마일로 50마일, 시속 30마일로 50마일을 달리면 평균 속도는 $A(60, 30) = 45$가 아니라 $H(60, 30) = 40$마일이다. 느린 속도로 보내는 시간이 더 길기 때문에 산술평균은 과대평가한다.
    - 포트폴리오의 주가수익비율(PER). 포트폴리오 전체의 PER 은 총시가총액을 총이익으로 나눈 값이고, 이것은 종목별 PER 을 *시가총액*으로 가중한 **조화평균**과 같다. 같은 가중치로 산술평균을 내면 그보다 크게 나온다.
    - $F_1$ 점수의 결합: $F_1 = H(\text{precision}, \text{recall}) = 2 PR / (P + R)$.

    일반 규칙: **역수**가 자연스럽게 더해지는 양(변화율, 단위당 빈도)을 평균 낼 때는 조화평균을 쓴다. 이를 산술평균과 혼동하면 체계적인 편향이 생긴다.

---

<div class="drillbox" markdown>

**연습문제 15.** <span class="diff hard" title="어려움"></span>
연습문제 12 와 14 의 AM–GM–HM 부등식은 사실 하나의 정리에서 나온다. **옌센 부등식**으로 통일하고, 이 책의 다른 결과들과 어떻게 연결되는지 보여라.

</div>

??? success "풀이"
    **옌센 부등식.** $g$가 볼록이면

    $$
    g\!\left(\mathbb{E}[X]\right) \le \mathbb{E}\!\left[g(X)\right]
    $$

    이고 오목이면 부등호가 뒤집힌다($\mathbb{E}\lvert X\rvert$와 $\mathbb{E}\lvert g(X)\rvert$가 유한하다고 둔다). 등호는 $g$가 $X$의 값이 놓이는 구간에서 일차함수이거나 $X$가 상수일 때 성립하며, $g$가 순볼록이면 $X$가 상수일 때만 성립한다.

    **AM–GM 유도.** $\log$는 오목하므로

    $$
    \log\!\left(\frac{1}{n}\sum x_i\right) \ge \frac{1}{n}\sum \log x_i = \log\left(\prod x_i\right)^{1/n}
    $$

    이고, $\exp$가 증가함수이므로 $\text{AM} \ge \text{GM}$이다.

    **GM–HM 유도.** 같은 부등식을 $1/x_i$에 적용하면 $\text{AM}(1/x) \ge \text{GM}(1/x) = 1/\text{GM}(x)$이고, 역수를 취하면 $\text{GM}(x) \ge \text{HM}(x)$다.

    ```python
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(2)
    x = rng.lognormal(0, 0.8, 500_000)

    print(f"AM {x.mean():.5f}  >=  GM {stats.gmean(x):.5f}  >=  HM {stats.hmean(x):.5f}")
    print(f"\n옌센 격차 (볼록·오목 함수별)")
    for name, g, convex in [("exp(x)", np.exp, True), ("log(x)", np.log, False),
                            ("1/x", lambda v: 1 / v, True), ("x^2", np.square, True)]:
        lhs = g(x.mean())
        rhs = g(x).mean()
        ok = (lhs <= rhs) if convex else (lhs >= rhs)
        print(f"  {name:>8}: g(E[X]) {lhs:>10.5f}   E[g(X)] {rhs:>10.5f}   "
              f"{'볼록' if convex else '오목'}  부등식 성립: {ok}")
    ```

    출력:

    ```
    AM 1.37840  >=  GM 1.00123  >=  HM 0.72678

    옌센 격차 (볼록·오목 함수별)
        exp(x): g(E[X])    3.96853   E[g(X)] 41846194417799664.00000   볼록  부등식 성립: True
        log(x): g(E[X])    0.32092   E[g(X)]    0.00123   오목  부등식 성립: True
           1/x: g(E[X])    0.72548   E[g(X)]    1.37593   볼록  부등식 성립: True
           x^2: g(E[X])    1.89997   E[g(X)]    3.61346   볼록  부등식 성립: True
    ```

    **이 하나의 부등식이 이 책 곳곳에 나타난다.**

    | 결과 | $g$ | 방향 |
    |---|---|---|
    | AM $\ge$ GM $\ge$ HM | $\log$ (오목) | 이 문제 |
    | $\mathbb{E}[s] < \sigma$ | $\sqrt{\cdot}$ (오목) | 1.1절 [모집단과 표본](../../ch01/classical/population_sample.md) 연습문제 8 |
    | $\mathbb{E}[1/\bar{X}] > 1/\mu$ | $1/x$ (볼록) | 7.2절 [최대가능도의 점근적 성질](../../ch07/theory/mle_asymptotics.md) $\S 3$ |
    | $\operatorname{Var}(X) = \mathbb{E}[X^2]-\mu^2 \ge 0$ | $x^2$ (볼록) | 분산의 비음성 |
    | 로그정규의 평균 $>$ 중앙값 | $\exp$ (볼록) | 보기 2 의 표 |

    **공통 구조.** 비선형 변환은 평균과 교환되지 않는다. $\mathbb{E}[g(X)] \ne g(\mathbb{E}[X])$이며, **격차의 방향은 $g$의 볼록성이 정하고 크기는 $X$의 분산이 정한다.** 델타 방법의 2차 근사

    $$
    \mathbb{E}[g(X)] \approx g(\mu) + \tfrac{1}{2}g''(\mu)\operatorname{Var}(X)
    $$

    가 그 격차를 정량화한 것이며, $g''$의 부호가 곧 볼록성이다.

    **실무에서 가장 자주 물리는 곳.** "평균에 함수를 씌운 값"과 "함수를 씌워 평균한 값"을 혼동하는 것이다. 평균 수익률로 계산한 최종 자산이 실제 최종 자산과 다르고(연습문제 8), 평균 로그 소득의 지수가 평균 소득이 아니며, 평균 확률로 계산한 기대 손실이 실제 기대 손실이 아니다.

    **한 문장으로.** **평균은 선형연산이고 세상은 대체로 비선형이다.**

---

## 정리하며

**왜 절반이 넘는 사람이 평균 이하인가?** 소득이 아주 높은 몇 사람이 평균을 위로 끌어올리기 때문이다. 평균은 사람 수를 반으로 나누는 자리가 아니라 무게가 균형을 이루는 자리다. **무엇을 써야 하는가?** 보통 사람을 말하려면 중앙값 $62{,}000$ 달러가 알맞다. 이천만 달러를 버는 사람 스무 명을 더 넣으면 평균은 $11.6\%$ 올라가지만 중앙값은 그대로다. 거꾸로 전체 소득을 알아야 한다면 사람 수에 곱해 총액이 되는 평균이 맞다.

각 중심경향 측도는 서로 다른 목적에 쓰인다. 평균은 모든 값을 쓰는 균형점이지만 이상치에 취약하고, 중앙값은 극단값에 로버스트하며, 최빈값은 가장 흔한 관측값을 가리킨다. 어느 측도를 쓸지는 자료의 분포 모양과 분석이 묻는 물음에 달려 있다.
