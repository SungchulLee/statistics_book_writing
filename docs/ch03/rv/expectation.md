# 기댓값과 선형성

## 개요

과자 한 봉지에 쿠폰이 한 장 들어 있고 종류는 $50$ 가지다. 어떤 것이 나올지는 살 때마다 무작위다.

**$50$ 가지를 모두 모으려면 평균 몇 봉지를 사야 하는가? 그 봉지 수의 분포를 다 구하지 않고도 답할 수 있는가?**

분포 전체를 적는 대신 몇 개의 수로 요약할 수 있다면 편할 것이다. 주사위 눈의 분포를 여섯 줄로 적는 대신 "평균 3.5"라고 말하는 식이다.

**기댓값**은 그 첫 번째 요약값이다. 실험을 여러 번 반복했을 때의 장기적 평균이며, 벽돌 비유로는 실직선 위에 놓인 벽돌들의 **무게중심**이다.

기댓값이 특별한 것은 계산이 쉬워서가 아니다. **선형성** 때문이다. 아무리 복잡하게 얽힌 확률변수들이라도 합의 기댓값은 기댓값의 합이며, 여기에는 독립성(independence)이 전혀 필요하지 않다. 이 성질 하나로 손대기 어려워 보이던 문제들이 풀린다.

이 쪽은 한 정의와 두 정리로 이루어진다. 기댓값의 정의(정의 1), 함수의 기댓값을 분포 유도 없이 구하는 방법(정리 1), 그리고 선형성(정리 2)이다.

---

## 1. 무게중심을 구한다

정의는 "값 곱하기 무게를 모두 더한다"이다. 이산이면 더하고 연속이면 적분한다 — 앞 절의 대응이 그대로 적용된다.

<div class="defn" markdown>

### 정의 1. 기댓값 { .dfn }

확률변수 $X$의 **기댓값**(expected value, expectation)은 이산확률변수이면

$$
E[X] = \sum_i x_i \, P(X = x_i) = \sum_i x_i \, p_{x_i}
$$

이고, 밀도 $f$ 를 갖는 연속확률변수이면

$$
E[X] = \int_{-\infty}^{\infty} x \, f(x)\,dx
$$

이다. 단 합과 적분이 **절대수렴할 때**, 곧 $\sum_i |x_i|\,p_{x_i} < \infty$ 또는 $\int |x|\,f(x)\,dx < \infty$ 일 때 유한한 기댓값으로 정의한다. 절대수렴하지 않는 급수는 더하는 순서에 따라 값이 달라질 수 있기 때문이다. 그런 경우에 $+\infty$ 로 두는지, 정의하지 않는지는 연습문제 7 이 가른다.

</div>

물리의 무게중심 공식과 같은 식이라는 점에 주목하라. 각 위치에 놓인 질량에 위치를 곱해 더한 것이 무게중심이다. 확률분포를 실직선 위의 질량 분포로 보면 기댓값은 정확히 그 균형점이다.

![기댓값은 분포의 무게중심이다](./img/expectation_balance.png)

받침대를 기댓값에 놓으면 막대가 균형을 이룬다. $\sum_i (x_i - \mu)\,p_i = 0$이 바로 "받침대를 기준으로 한 회전력의 합이 0"이라는 뜻이기 때문이다.

이 그림은 두 가지를 곧바로 알려 준다. 하나는 **기댓값이 분포에 실제로 있는 값일 필요가 없다**는 것이다. 왼쪽의 받침대는 $3$과 $4$ 사이에 있고 주사위는 $3.5$를 내지 않는다. 다른 하나는 **기댓값이 멀리 떨어진 값에 약하다**는 것이다. 오른쪽에서 무게의 90%가 $1$에서 $3$ 사이에 있는데도, 확률 $0.1$짜리 값 하나가 $10$에 있다는 이유로 받침대가 오른쪽으로 끌려간다. 지렛대에서 거리가 그대로 곱해지기 때문이며, 2장에서 평균이 중앙값보다 이상치(outlier)에 민감했던 이유와 같은 것이다.

<div class="storybox" markdown>

**그림으로 보는 통계학 1.** 확률보다 기댓값이 먼저 인쇄되었다

<figure markdown>
  ![1657년 레이던에서 엘제비르가 찍은 책의 표제지. 나무 아래 사람과 NON SOLVS 띠가 인쇄되어 있다](./img/ev__huygens1657.png){ width=250 align=right }
  <figcaption markdown>판 스호턴 『수학 연습』(레이던, 엘제비르, $1657$). 하위헌스의 글은 이 책의 마지막 권으로 실렸다. *(Wikimedia Commons, PD-old-100)*</figcaption>
</figure>

정의 1 은 확률을 먼저 세우고 그 위에 기댓값을 얹는다. 역사는 거꾸로였다. **기댓값이
확률보다 먼저 인쇄되었다.**

$1655$ 년 파리에 간 스물여섯의 **크리스티안 하위헌스**는 파스칼과 페르마가 주고받았다는
도박 문제 이야기를 전해 듣는다. 편지의 내용은 보지 못한 채 문제만 듣고 돌아와, 그는
스스로 답을 세워 짧은 글을 썼다. 그 글이 $1657$ 년 스승 **판 스호턴**의 책 마지막 권으로
실려 나온 것이 오른쪽 표제지의 책이고, **확률을 다룬 최초의 인쇄된 책**이다.

그 글의 세 번째 명제가 이렇다.

> $a$ 를 얻는 경우가 $p$ 가지, $b$ 를 얻는 경우가 $q$ 가지이고 모든 경우가 똑같이
> 일어난다면, 나의 기대는 $\dfrac{pa+qb}{p+q}$ 의 값을 가진다.

정의 1 의 이산 쪽에 $x_1=a$, $x_2=b$, $p_{x_1}=\dfrac{p}{p+q}$, $p_{x_2}=\dfrac{q}{p+q}$ 를
넣은 것과 글자 하나 다르지 않다.

눈여겨볼 것은 하위헌스가 「확률」이라는 말을 쓰지 않았다는 점이다. 그가 센 것은
**경우의 가짓수**뿐이고, 정의한 것은 「이 노름에 들어갈 만한 공정한 값」, 곧 라틴어로
**expectatio** 였다. 확률을 $0$ 과 $1$ 사이의 수로 따로 떼어 세운 것은 반세기 뒤
베르누이의 일이다. 기댓값을 「확률을 알고 난 뒤에 계산하는 것」으로 배우지만, 처음에는
**기댓값이 곧 정의해야 할 대상**이었다.

*확인한 곳 — [Wikipedia 「Expected value — History」](https://en.wikipedia.org/wiki/Expected_value#History) · [MacTutor 「Christiaan Huygens」](https://mathshistory.st-andrews.ac.uk/Biographies/Huygens/) — $1629$ 년 $4$ 월생, $1655$ 년 첫 파리 방문에서 파스칼–페르마 서신의 일을 들었다는 것, 그 글이 「이 주제의 첫 인쇄물」이라는 것 · [하위헌스 글의 영역본](https://math.dartmouth.edu/~doyle/docs/huygens/huygens.pdf) — 명제 III 이 $\dfrac{pa+qb}{p+q}$ 를 말로 적은 자리다*

</div>

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 공정한 주사위의 기댓값. 공정한 주사위의 눈 $X$에 대해 $E[X]$ 를 구하시오.

</div>

??? success "풀이"
    $$
    E[X] = \sum_{x=1}^{6} x \cdot \tfrac{1}{6} = \frac{1+2+3+4+5+6}{6} = 3.5
    $$

    $3.5$는 주사위가 결코 낼 수 없는 값이다. 기댓값은 "기대되는 값"이 아니라 **평균**이라는 점을 여기서 확인하고 넘어가는 것이 좋다.

    ```python
    import numpy as np

    # 공정한 주사위의 기댓값
    values = np.arange(1, 7)
    probs = np.ones(6) / 6
    expected = np.sum(values * probs)
    print(f"E[fair die] = {expected:.4f}")

    # 모의실험
    np.random.seed(42)
    rolls = np.random.randint(1, 7, size=100_000)
    print(f"Simulated mean = {rolls.mean():.4f}")
    ```

    출력:

    ```
    E[fair die] = 3.5000
    Simulated mean = 3.5031
    ```

<div class="exbox" markdown>

**보기 2.** <span class="diff easy" title="쉬움"></span> 지수분포(exponential distribution)의 기댓값. $x \ge 0$에서 $f(x) = \lambda e^{-\lambda x}$인 $X \sim \text{Exponential}(\lambda)$에 대해 $E[X]$ 를 구하시오.

</div>

??? success "풀이"
    $$
    E[X] = \int_0^{\infty} x \, \lambda e^{-\lambda x}\,dx
    = \Big[-x e^{-\lambda x}\Big]_0^{\infty} + \int_0^{\infty} e^{-\lambda x}\,dx
    = 0 + \frac{1}{\lambda}
    $$

    이다(부분적분에서 $u = x$, $dv = \lambda e^{-\lambda x}dx$ 로 두었다). 도착률이 $\lambda$면 평균 대기시간이 $1/\lambda$라는 익숙한 관계다.

---

## 2. 함수의 기댓값은 분포를 몰라도 된다

$X$의 분포는 아는데 $X^2$이나 $e^X$의 기댓값이 필요한 경우가 자주 있다. 원칙대로라면 $Y = g(X)$의 분포를 먼저 유도해야 하는데, 그 과정이 대개 번거롭다. 다행히 건너뛸 수 있다.

<div class="thmbox" markdown>

### 정리 1. 무의식적 통계학자의 법칙(LOTUS) — 분포 유도를 건너뛴다 { .thm }

$$
E[g(X)] =
\begin{cases}
\displaystyle\sum_i g(x_i)\, P(X = x_i), & \text{이산} \\[10pt]
\displaystyle\int_{-\infty}^{\infty} g(x)\, f(x)\,dx, & \text{연속}
\end{cases}
$$

이다. 단 우변의 합이나 적분이 절대수렴해야 한다($\sum_i |g(x_i)|\,P(X=x_i) < \infty$ 또는 $\int |g(x)|\,f(x)\,dx < \infty$).

</div>

??? proof "증명"

    여기서는 이산인 경우를 보인다. $Y = g(X)$의 분포를 먼저 구했다고 하자. $Y$가 취할 수 있는 값 $y$에 붙는 확률은 $y$로 옮겨지는 모든 $x$의 확률을 합친 것이다.

    $$
    P(Y = y) = \sum_{x \,:\, g(x) = y} P(X = x)
    $$

    이것을 정의 1 에 넣으면

    $$
    E[Y] = \sum_y y\, P(Y = y)
    = \sum_y \;\sum_{x \,:\, g(x) = y} y\, P(X = x)
    = \sum_y \;\sum_{x \,:\, g(x) = y} g(x)\, P(X = x)
    $$

    이다. 두 번째 등호는 $P(Y=y)$ 자리에 위의 합을 넣은 것이고, 안쪽 합의 $y$를 $g(x)$로 바꿔 쓴 것이 세 번째 등호다. 이제 바깥의 $\sum_y$와 안쪽의 $\sum_{x : g(x)=y}$가 함께 $x$ 전체를 한 번씩 훑으므로 이중합이 하나의 합으로 합쳐진다. 항을 다시 묶어도 합이 변하지 않는 것은 절대수렴을 가정했기 때문이다.

    $$
    E[g(X)] = \sum_x g(x)\, P(X = x)
    $$

    연속인 경우는 $g$ 가 단조이고 미분가능하면 같은 논법을 치환적분으로 옮겨 얻는다. 일반적인 $g$ 에 대한 증명에는 측도론이 필요하다. $\square$

**$g(X)$의 분포를 구할 필요가 없다.** $X$의 분포에 $g$를 씌워 곧바로 더하거나 적분하면 된다.

이름이 재미있다. 이 공식을 아무 생각 없이 써도 맞기 때문에 "무의식적 통계학자의 법칙(Law of the Unconscious Statistician)"이라 부른다. 실제로는 위와 같이 증명이 필요한 정리이며, 그 증명이 "여러 $x$가 같은 $g(x)$로 옮겨질 때 무게가 합쳐진다"는 [3.3절 이산확률변수](discrete.md)의 정의 2를 형식화한 것이다.

LOTUS는 곧바로 쓰인다. 다음 쪽의 분산 $\operatorname{Var}(X) = E[(X - \mu)^2]$이 $g(x) = (x-\mu)^2$인 경우이고, 이 절 마지막 쪽의 적률생성함수 $E[e^{tX}]$가 $g(x) = e^{tx}$인 경우다.

---

## 3. 합의 기댓값은 언제나 기댓값의 합이다

처음에 나온 쿠폰 문제도 이것으로 푼다. 기댓값을 확률론의 주력 도구로 만드는 것이 이 성질이다.

<div class="thmbox" markdown>

### 정리 2. 기댓값의 선형성 — 독립성이 필요 없다 { .thm }

기댓값이 유한한 임의의 확률변수 $X, Y$와 상수 $a, b, c$에 대해

$$
E[aX + bY + c] = a\,E[X] + b\,E[Y] + c
$$

이며, 기댓값이 유한한 $X_1, \ldots, X_n$ 의 유한합으로 확장된다.

$$
E\!\left[\sum_{i=1}^{n} X_i\right] = \sum_{i=1}^{n} E[X_i]
$$

</div>

??? proof "증명"

    결합밀도가 있는 연속인 경우를 쓴다(이산이면 적분을 합으로 바꾸면 그대로다). 결합밀도 $f_{X,Y}$에 LOTUS(정리 1)의 두 변수판을 $g(x,y) = ax + by + c$로 적용하면

    $$
    E[aX + bY + c] = \int\!\!\int (ax + by + c)\, f_{X,Y}(x,y)\,dx\,dy
    $$

    이다. 적분을 세 덩어리로 나누고 각각에서 필요 없는 변수를 먼저 적분해 주변밀도를 만든다.

    $$
    \int\!\!\int ax\, f_{X,Y}\,dx\,dy = a\int x \left(\int f_{X,Y}\,dy\right) dx = a\int x\, f_X(x)\,dx = a\,E[X]
    $$

    같은 방식으로 둘째 덩어리가 $b\,E[Y]$, 셋째 덩어리가 $c \int\!\!\int f_{X,Y} = c$다. 더하면 결론이다.

    **결합밀도 $f_{X,Y}$를 인수분해한 곳이 한 군데도 없다**는 점이 핵심이다. 쓴 것은 주변밀도가 결합밀도의 적분이라는 사실뿐이고, 그것은 독립 여부와 무관하게 언제나 참이다. 유한합으로의 확장은 두 변수 경우를 귀납적으로 반복하면 된다. $\square$

**$X$와 $Y$가 독립일 필요가 전혀 없다.** 아무리 강하게 얽혀 있어도 성립한다. 위 증명에서 독립성을 쓴 자리가 없다는 것이 그 이유다.

기댓값의 다른 성질들과 나란히 놓으면 무엇이 특별한지 분명해진다.

| 성질 | 식 | 독립성 필요? |
|:---|:---|:---:|
| 상수 | $E[c] = c$ | 아니오 |
| 척도 | $E[aX] = a\,E[X]$ | 아니오 |
| 가법성 | $E[X + Y] = E[X] + E[Y]$ | **아니오** |
| 단조성 | $X \le Y \Rightarrow E[X] \le E[Y]$ | 아니오 |
| 곱 | $E[XY] = E[X]\,E[Y]$ | **예** |

곱만 독립성을 요구한다(엄밀히는 무상관이기만 해도 성립하고, 독립은 그것을 보장하는 충분조건이다). 다음 쪽에서 볼 공분산이 정확히 이 곱 규칙이 깨지는 정도를 재는 양이다.

<div class="aibox" markdown>

**AI로 보는 통계학 1.** 점수는 더해서 나오지만 믿음은 거기서 나오지 않는다

정리 2 는 「합의 기댓값은 기댓값의 합」이고, 표의 가법성 줄이 보여 주듯 **독립성을 요구하지
않는다**. 요즘 모델의 성능을 재는 일이 통째로 이 한 줄 위에 서 있다.

문항 $m$ 개를 풀게 했을 때 $i$ 번 문항을 맞히면 $1$, 아니면 $0$ 인 지시변수(indicator variable) $\mathbf 1_{A_i}$ 를 두면
맞힌 개수는 $X=\sum \mathbf 1_{A_i}$ 이고, 흔히 말하는 **정확도**는 $X/m$ 이다.
$E[\mathbf 1_{A_i}]=P(A_i)$ 이므로 정리 2 에 의하여

$$
E[X]=\sum_{i=1}^{m}P(A_i)
$$

이다. 그러므로 문항마다 맞힐 확률만 알면 기대 점수가 나온다. 문항들이 서로 독립인지 묻지 않아도
된다는 점이 중요하다 — 실제로 한 모델이 푸는 문항들은 **결코 독립이 아니다.** 한 가지
약점이 여러 문항에 한꺼번에 걸리기 때문이다.

그런데 바로 그 자리에서 조심할 것이 생긴다. 선형성이 지켜 주는 것은 **평균 하나뿐**이고,
「몇 점 이상 받을 확률」은 전혀 지켜 주지 않는다. 문항 스무 개로 확인해 보자. 두 경우 모두
한 문항의 정답 확률은 똑같이 $p_i$ 이고, 다른 것은 문항들이 난수를 나누어 쓰는지뿐이다.

```python
import numpy as np

rng = np.random.default_rng(0)
m, n = 20, 200_000                                    # 문항 20 개, 20 만 번 반복
p = np.round(rng.uniform(0.30, 0.90, m), 2)           # 문항마다 모델이 맞힐 확률

X_ind = rng.random((n, m)) < p                        # (가) 문항끼리 독립일 때

u0 = rng.random((n, 1))                               # (나) 모든 문항이 함께 쓰는 난수 하나
share = rng.random((n, m)) < 0.7                      # 열 문항 중 일곱은 그 난수를 쓴다
X_dep = np.where(share, u0, rng.random((n, m))) < p   # 어느 쪽이든 한 문항의 확률은 그대로 p

for name, X in [("독립", X_ind), ("종속", X_dep)]:
    s = X.sum(axis=1)
    print(f"{name}  기대 적중 수 {s.mean():.3f}   표준편차 {s.std():.3f}   "
          f"P(16 문항 이상) {np.mean(s >= 16):.4f}")
print(f"확률의 합 = {p.sum():.3f}")                    # 정리 2 가 말하는 값
```

출력:

```text
독립  기대 적중 수 12.144   표준편차 2.001   P(16 문항 이상) 0.0425
종속  기대 적중 수 12.161   표준편차 5.222   P(16 문항 이상) 0.3314
확률의 합 = 12.140
```

<figure markdown>
  ![맞힌 문항 수의 분포 둘. 독립일 때는 12 근처에 좁게 모이고, 같은 난수를 나누어 쓸 때는 0 부터 20 까지 넓게 퍼진다. 두 분포의 평균은 같은 자리에 있다](./img/ev__ai_indicator_dep.png){ width=720 }
  <figcaption markdown>점선이 $\sum p_i=12.14$ 다. 두 분포는 **받침점이 같고 산포만 다르다** — 정리 2 가 보장하는 것이 받침점의 자리뿐이기 때문이다.</figcaption>
</figure>

기대 적중 수는 $12.144$ 와 $12.161$ 로 둘 다 확률의 합 $12.140$ 과 맞는다. 그런데 표준편차는 $2.0$ 과 $5.2$ 로
두 배 반 차이가 나고, 「스무 문항 중 열여섯 이상」을 받을 확률은 $4\%$ 와 $33\%$ 로 여덟
배가 벌어진다. 같은 평균 점수를 가진 두 모델이라도, 문항들이 함께 걸려 넘어지는 정도가
다르면 **한 번 시험 쳤을 때의 점수**는 전혀 다르게 흔들린다는 뜻이다.

그러니 정리 2 는 점수표를 만들어 주지만 그 점수를 얼마나 믿을지는 말해 주지 않는다. 그
물음에 답하려면 지시변수들이 **함께 움직이는 정도**를 보아야 하는데, 그것은 기댓값이 아니라
공분산이 재는 것이다 — 위 표의 맨 아랫줄인 곱 규칙이 깨지는 정도가 공분산이고, 다음 쪽
[분산과 공분산](variance_covariance.md)의 정리 3 이 그것이 합의 분산에 들어가는 자리다.

</div>

<div class="exbox" markdown>

**보기 3.** <span class="diff easy" title="쉬움"></span> 배당금의 기댓값. 내년에 삼성전자가 지급할 주당 배당금을 $X$, SK하이닉스의 주당 배당금을 $Y$라 하자. 둘 다 아직 정해지지 않았으므로 확률변수다. 두 종목과 현금을 섞어 든 포트폴리오에서 내년에 받을 금액의 기댓값을 $E[X]$ 와 $E[Y]$ 로 나타내시오.

</div>

??? success "풀이"
    위 표의 세 성질이 이 하나의 상황에서 모두 읽힌다.

    - **$E[X + Y] = E[X] + E[Y]$** — 두 회사 주식을 한 주씩 가지고 있으면 내년에 받을 배당금은 $X + Y$이고, 그 기댓값은 각각의 기댓값을 더한 것이다. 두 배당금은 **강하게 종속**이라는 점이 중요하다. 같은 반도체 업황을 타므로 한쪽이 좋은 해는 다른 쪽도 좋기 쉽다. 그래도 식은 그대로 성립한다. 결합분포(joint distribution)를 몰라도, 두 회사의 관계를 몰라도 된다.
    - **$E[aX] = a\,E[X]$** — 삼성전자를 100주 가지고 있으면 받을 배당금은 $100X$이고 기댓값은 $100\,E[X]$다. 단위를 원에서 달러로 바꾸는 환산도 상수를 곱하는 일이므로 마찬가지다.
    - **$E[a] = a$** — 현금 100만 원처럼 **확정된** 금액은 확률변수로 보더라도 언제나 같은 값을 내므로 기댓값이 자기 자신이다. 따라서 주식 한 주와 현금 $c$를 함께 들고 있으면 $E[X + c] = E[X] + c$다.

    이 셋을 합치면 임의의 포트폴리오로 확장된다. 삼성전자 $a$주, SK하이닉스 $b$주, 현금 $c$원을 들고 있을 때 내년에 받을 금액의 기댓값은

    $$
    E[aX + bY + c] = a\,E[X] + b\,E[Y] + c
    $$

    이다. 종목 사이의 상관관계를 전혀 따지지 않고 각 종목의 기대 배당금만 알면 끝난다.

    다만 **기댓값이 같다고 같은 포트폴리오는 아니다.** 한 종목에 몰아넣은 것과 두 종목에 나눠 담은 것은 기대 배당금이 같아도 해마다 받는 금액의 출렁임이 다르다. 그 차이를 재려면 분산이 필요하고, 그때는 두 종목이 함께 움직이는지가 결정적으로 중요해진다. 선형성이 무시해도 좋았던 바로 그 종속성이 다음 쪽에서 공분산이라는 이름으로 돌아온다.

!!! tip "선형성의 사용법: 지시변수로 쪼개기"
    선형성이 강력한 이유는 **어려운 확률변수를 쉬운 것들의 합으로 쪼갤 수 있기** 때문이다. 조각들이 서로 종속이어도 상관없다는 점이 결정적이다.

    **동전 $n$번에서 앞면의 개수.** $i$번째가 앞면이면 $X_i = 1$, 아니면 0으로 두면 $X = \sum_i X_i$다. 각 $E[X_i] = p$이므로

    $$
    E[X] = \sum_{i=1}^{n} E[X_i] = np
    $$

    이항분포(binomial distribution)의 확률질량함수(probability mass function)를 꺼낼 필요도 없이 두 줄로 끝난다.

    **쿠폰 수집가 문제.** 쿠폰이 $n$종류 있고 살 때마다 균등하게 하나를 받는다. 전부 모으는 데 필요한 구매 횟수 $T$의 기댓값은?

    $i$번째 단계를 "서로 다른 쿠폰 $i-1$종을 가진 상태에서 $i$번째 새 쿠폰을 얻을 때까지"로 두자. 그 단계에서 한 번의 구매가 새 쿠폰일 확률은 $\frac{n-i+1}{n}$이므로 단계의 길이는 평균 $\frac{n}{n-i+1}$인 기하분포다. 선형성에 의해

    $$
    E[T] = \sum_{i=1}^{n} \frac{n}{n-i+1} = n\sum_{k=1}^{n}\frac{1}{k} = n H_n \approx n \ln n
    $$

    이다. $n = 50$이면 $nH_n = 224.96$, 곧 약 225번 사야 한다(근사식 $n\ln n$은 195.6으로 30쯤 모자라다 — 빠진 것이 $n\gamma \approx 28.9$다. $\gamma \approx 0.5772$ 는 오일러–마스케로니 상수이고 아래 보기 4 가 이 항을 따진다). 여기서 단계의 길이 $T_i$들은 사실 서로 **독립인** 기하분포다. 다만 선형성은 그것을 묻지 않는다. 종속이었더라도 $E[T] = \sum E[T_i]$는 그대로 성립한다.

<div class="exbox" markdown>

**보기 4.** <span class="diff easy" title="쉬움"></span> 쿠폰 수집가 문제. 쿠폰이 $n = 50$ 종류 있고 한 번 살 때마다 균등하게 하나를 받는다. 전부 모을 때까지 사야 하는 횟수를 $T$ 라 한다. 기댓값 $E[T] = nH_n$ 은 바로 위에서 유도했으므로 그 값이 실제로 어떤 수인지를 따진다.

**(1)** $n = 50$ 에서 $nH_n$ 의 정확한 값을 구하고, 위에서 적은 근사식 $n\ln n$ 이 주는 값과 견주시오. 근사식이 그만큼 빗나가는 까닭은 무엇이며, 무엇을 보태면 맞는가.

**(2)** 모의실험 $10{,}000$ 번이 준 평균이 $225.5$ 다. 정확값과 다르다. 몬테카를로(Monte Carlo) 오차로 설명되는가.

</div>

??? success "풀이"

    **(1) 해석적으로.** 조화수를 그대로 더하면

    $$
    H_{50} = \sum_{k=1}^{50} \frac1k = 4.4992053,
    \qquad
    50\,H_{50} = 224.9603
    $$

    이다. 그런데 근사식 $n\ln n$ 에 넣으면

    $$
    50 \ln 50 = 50 \times 3.9120 = 195.6012
    $$

    로 **$29.4$ 나 낮다.** 상대오차가 $13\%$ 이니 "약 $225$ 번" 과는 거리가 멀다.

    빠진 것은 상수항이다. 조화수의 점근전개(asymptotic expansion, $n$ 이 클 때 잘 맞는 근사를 차수가 낮아지는 항의 차례로 늘어놓은 식)는 오일러–마스케로니 상수 $\gamma$ 를 써서

    $$
    H_n = \ln n + \gamma + \frac{1}{2n} - \frac{1}{12n^2} + \cdots,
    \qquad
    \gamma = 0.5772157
    $$

    이고, 여기에 $n$ 을 곱하면

    $$
    nH_n = n\ln n + n\gamma + \frac12 - \frac{1}{12n} + \cdots
    $$

    이다. **$n\ln n$ 다음 항 $n\gamma$ 가 $n$ 에 비례해서 커지므로 결코 무시할 수 없다.** $n = 50$ 에서 $50\gamma = 28.86$ 이고, 이것이 방금 본 차이 $29.4$ 의 거의 전부다. 여기에 상수 $\tfrac12$ 까지 보태면

    $$
    50\ln 50 + 50\gamma + \tfrac12 = 224.9619
    $$

    로 정확값 $224.9603$ 과 소수 둘째 자리까지 맞는다. $n\ln n$ 은 **비율로만** 맞는 근사이고($nH_n / (n\ln n) \to 1$), 차이는 오히려 커진다.

    **(2) 몬테카를로 오차로 설명된다.** 반복 $10{,}000$ 번으로 추정한 평균의 표준오차는 $\operatorname{sd}(T)/\sqrt{10000}$ 이다. $\operatorname{sd}(T)$ 를 모의실험에서 직접 재면 $62.22$ 이므로

    $$
    \operatorname{SE} = \frac{62.22}{100} = 0.6222
    $$

    이고, 이탈 $225.52 - 224.96 = 0.56$ 은 $0.90$ 표준오차에 지나지 않는다. **이 문제에서 $T$ 는 매우 넓게 퍼져 있다는 점이 요점이다.** 표준편차가 $62$ 로 평균의 $28\%$ 나 되므로, 평균을 소수 첫째 자리까지 맞히려면 반복이 $10{,}000$ 번으로는 모자란다.

    **(3) 수치적으로.**

    ```python
    import numpy as np

    def coupon_collector_simulation(n_coupons, n_trials=10_000):
        """쿠폰 수집가 문제: n종을 모두 모으려면 몇 개를 사야 하는가."""
        np.random.seed(42)
        totals = []
        for _ in range(n_trials):
            collected = set()      # set이라 중복은 저절로 걸러진다
            count = 0
            # 종류를 다 모을 때까지 무작위로 하나씩 뽑는다
            while len(collected) < n_coupons:
                collected.add(np.random.randint(0, n_coupons))
                count += 1
            totals.append(count)

        simulated = np.mean(totals)

        # 이론값 유도: 이미 k종을 모았을 때 새 종이 나올 확률은 (n-k)/n 이므로
        # 새 종 하나를 더 얻기까지 기대 횟수는 n/(n-k) 다.
        # 이를 k = 0..n-1 로 모두 더하면
        #   n/n + n/(n-1) + ... + n/1 = n * (1 + 1/2 + ... + 1/n) = n * H_n
        # 기댓값의 선형성 덕분에 각 단계가 독립이 아니어도 그냥 더할 수 있다.
        H_n = sum(1/k for k in range(1, n_coupons + 1))      # 조화수 H_n
        theoretical = n_coupons * H_n

        print(f"n = {n_coupons}")
        print(f"Simulated E[T] = {simulated:.1f}")
        print(f"Theoretical E[T] = n·Hₙ = {theoretical:.1f}")

        # (1) 근사식 n ln n 과 견준다. 빠진 것이 오일러-마스케로니 상수 항이다.
        gamma = 0.5772156649015329
        approx1 = n_coupons * np.log(n_coupons)
        approx2 = n_coupons * (np.log(n_coupons) + gamma)
        approx3 = approx2 + 0.5
        print(f"  정확값      n*H_n              = {theoretical:.4f}")
        print(f"  근사식 1    n*ln n             = {approx1:.4f}"
              f"   (오차 {approx1 - theoretical:+.4f})")
        print(f"  근사식 2    n*(ln n + gamma)   = {approx2:.4f}"
              f"   (오차 {approx2 - theoretical:+.4f})")
        print(f"  근사식 3    + 1/2              = {approx3:.4f}"
              f"   (오차 {approx3 - theoretical:+.4f})")

        # (2) 모의값이 정확값에서 벗어난 것이 몬테카를로 오차로 설명되는가.
        sd = np.std(totals, ddof=1)
        se = sd / np.sqrt(n_trials)
        print(f"  모의 표준편차 = {sd:.2f},  평균의 SE = {se:.4f}")
        print(f"  (모의 - 정확)/SE = {(simulated - theoretical) / se:+.3f}")

    coupon_collector_simulation(50)
    ```

    출력:

    ```
    n = 50
    Simulated E[T] = 225.5
    Theoretical E[T] = n·Hₙ = 225.0
      정확값      n*H_n              = 224.9603
      근사식 1    n*ln n             = 195.6012   (오차 -29.3591)
      근사식 2    n*(ln n + gamma)   = 224.4619   (오차 -0.4983)
      근사식 3    + 1/2              = 224.9619   (오차 +0.0017)
      모의 표준편차 = 62.22,  평균의 SE = 0.6222
      (모의 - 정확)/SE = +0.900
    ```

    $n\ln n$ 의 오차가 $-29.36$, 여기에 $n\gamma$ 를 더하면 $-0.50$, 상수 $\tfrac12$ 까지 더하면 $+0.0017$ 로 줄어든다. 유도한 전개가 항마다 그대로 확인된다. 모의값 $225.52$ 는 정확값에서 $0.900$ 표준오차 떨어져 있을 뿐이므로 몬테카를로 오차로 설명된다.

    **근사식을 쓸 때 무엇을 버렸는지 알아야 한다.** $n\ln n$ 은 $T$ 가 커지는 **차수**를 말해 주지만 $n = 50$ 같은 실제 값에서는 $13\%$ 를 놓친다. 위 본문이 "$n = 50$ 이면 약 $225$ 번" 이라 한 것은 근사식이 아니라 정확식 $nH_n$ 을 쓴 값이다.

종속인 변수에서도 선형성이 성립함을 직접 확인해 보자. $Y = X^2$은 $X$에 완전히 종속이다.

<div class="exbox" markdown>

**보기 5.** <span class="diff easy" title="쉬움"></span> 종속이어도 기댓값은 더해진다. $X \sim \text{Uniform}(0,1)$ 이고 $Y = X^2$ 이다. $X$ 를 알면 $Y$ 가 완전히 정해지므로 이보다 더 종속일 수 없다.

**(1)** $E[X]$, $E[Y]$, $E[X+Y]$ 를 구해 선형성 $E[X+Y] = E[X] + E[Y]$ 가 성립함을 확인하시오.

**(2)** 같은 쌍에서 **곱 규칙** $E[XY] = E[X]E[Y]$ 와 **분산의 덧셈** $\operatorname{Var}(X+Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$ 는 어떻게 되는가. 얼마나 빗나가는지 수로 적으시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 균등분포(uniform distribution)의 적률은 한 줄로 나온다. $k \ge 0$ 에 대해

    $$
    E[X^k] = \int_0^1 x^k\,dx = \frac{1}{k+1}
    $$

    이므로 $E[X] = \tfrac12$, $E[Y] = E[X^2] = \tfrac13$ 이고

    $$
    E[X + Y] = \int_0^1 (x + x^2)\,dx = \frac12 + \frac13 = \frac56 = 0.8333
    $$

    이다. **한쪽을 알면 다른 쪽이 완전히 정해지는 극단적인 종속인데도 기댓값은 그냥 더해진다.** 선형성의 증명 어디에도 독립이 쓰이지 않았기 때문이다. 합의 기댓값은 결합분포 위에서 $x + y$ 를 적분한 것이고, 그 적분이 $x$ 의 적분과 $y$ 의 적분으로 쪼개지는 것은 **덧셈의 성질**이지 확률의 성질이 아니다.

    **(2) 다른 둘은 깨진다.** 곱 규칙부터 본다. $XY = X \cdot X^2 = X^3$ 이므로

    $$
    E[XY] = E[X^3] = \frac14 = 0.25,
    \qquad
    E[X]E[Y] = \frac12 \cdot \frac13 = \frac16 = 0.1667
    $$

    로 **$1.5$ 배 차이**가 난다. 그 차이가 곧 공분산이다.

    $$
    \operatorname{Cov}(X, Y) = \frac14 - \frac16 = \frac{1}{12} = 0.0833
    $$

    분산도 보자. $E[X^4] = \tfrac15$ 이므로

    $$
    \operatorname{Var}(X) = \frac13 - \frac14 = \frac1{12} = 0.0833,
    \qquad
    \operatorname{Var}(Y) = \frac15 - \frac19 = \frac{4}{45} = 0.0889
    $$

    이고, 교차항을 포함한 참값은

    $$
    \operatorname{Var}(X+Y) = \frac1{12} + \frac4{45} + 2 \cdot \frac1{12} = \frac{61}{180} = 0.3389
    $$

    인데 교차항을 빠뜨리면 $\tfrac1{12} + \tfrac4{45} = 0.1722$ 다. **거의 두 배(1.97배)를 놓친다.** 상관계수를 내 보면 얼마나 세게 얽혀 있는지 드러난다.

    $$
    \rho = \frac{1/12}{\sqrt{(1/12)(4/45)}},
    \qquad
    \rho^2 = \frac{1/144}{(1/12)(4/45)} = \frac{15}{16},
    \qquad
    \rho = \frac{\sqrt{15}}{4} = 0.9682
    $$

    $Y$ 가 $X$ 의 함수인데도 $\rho$ 가 $1$ 이 아닌 것은 그 함수가 **직선이 아니기** 때문이다. 상관계수는 직선 관계만 재므로, 완전한 종속조차 $0.9682$ 로밖에 잡아내지 못한다. 이 불일치를 정면으로 다루는 곳이 [독립성과 무상관성의 차이](independence_vs_zero_corr.md)다.

    **(3) 수치적으로.**

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    def linearity_demonstration():
        """종속인 두 변수에서도 기댓값의 선형성이 성립함을 확인한다.

        E[X + Y] = E[X] + E[Y] 는 X와 Y가 **독립이 아니어도** 성립한다.
        독립이 필요한 것은 곱의 기댓값 E[XY] = E[X]E[Y] 이나
        분산의 덧셈 Var(X+Y) = Var(X) + Var(Y) 쪽이다.
        이 구분이 확률론에서 가장 자주 헷갈리는 지점 중 하나다.
        """
        np.random.seed(42)
        n_sim = 100_000

        # X ~ Uniform(0,1), Y = X^2. X를 알면 Y가 완전히 결정되므로 극단적으로 종속이다.
        X = np.random.rand(n_sim)
        Y = X ** 2

        print("X and Y = X² are dependent, but linearity still holds:")
        print(f"E[X] = {X.mean():.4f} (theoretical: 0.5)")
        print(f"E[Y] = {Y.mean():.4f} (theoretical: 0.3333)")
        print(f"E[X + Y] = {(X + Y).mean():.4f}")
        print(f"E[X] + E[Y] = {X.mean() + Y.mean():.4f}")

        # 곱 규칙은 깨진다. E[XY] = E[X^3] = 1/4 이지만 E[X]E[Y] = 1/6 이다.
        print("\n곱 규칙은 깨진다:")
        print(f"E[XY] = {(X * Y).mean():.4f} (theoretical: {1/4:.4f})")
        print(f"E[X]E[Y] = {X.mean() * Y.mean():.4f} (theoretical: {1/6:.4f})")
        print(f"Cov(X,Y) = {np.cov(X, Y, ddof=0)[0, 1]:.4f} (theoretical: {1/12:.4f})")

        # 분산의 덧셈도 깨진다. 교차항 2Cov 가 남는다.
        print("\n분산의 덧셈도 깨진다:")
        vx, vy = X.var(), Y.var()
        print(f"Var(X) = {vx:.4f} (theoretical: {1/12:.4f})")
        print(f"Var(Y) = {vy:.4f} (theoretical: {4/45:.4f})")
        print(f"Var(X+Y) = {(X + Y).var():.4f} (theoretical: {61/180:.4f})")
        print(f"Var(X)+Var(Y) = {vx + vy:.4f} (theoretical: {1/12 + 4/45:.4f})")
        print(f"rho = {np.corrcoef(X, Y)[0, 1]:.4f} (theoretical: {np.sqrt(15)/4:.4f})")

    linearity_demonstration()
    ```

    출력:

    ```
    X and Y = X² are dependent, but linearity still holds:
    E[X] = 0.4995 (theoretical: 0.5)
    E[Y] = 0.3326 (theoretical: 0.3333)
    E[X + Y] = 0.8321
    E[X] + E[Y] = 0.8321

    곱 규칙은 깨진다:
    E[XY] = 0.2492 (theoretical: 0.2500)
    E[X]E[Y] = 0.1661 (theoretical: 0.1667)
    Cov(X,Y) = 0.0830 (theoretical: 0.0833)

    분산의 덧셈도 깨진다:
    Var(X) = 0.0831 (theoretical: 0.0833)
    Var(Y) = 0.0885 (theoretical: 0.0889)
    Var(X+Y) = 0.3377 (theoretical: 0.3389)
    Var(X)+Var(Y) = 0.1716 (theoretical: 0.1722)
    rho = 0.9683 (theoretical: 0.9682)
    ```

    선형성 쪽은 $E[X+Y] = 0.8321$ 과 $E[X] + E[Y] = 0.8321$ 이 **소수 넷째 자리까지 한 글자도 다르지 않다.** 모의실험의 변동조차 양쪽에 똑같이 들어가기 때문이며, 이 등식은 표본마다 성립하는 항등식이다. 이론값 $0.8333$ 과는 $0.0012$ 차이인데, $\operatorname{sd}(X+Y) = \sqrt{0.3389} = 0.582$ 이므로 표준오차가 $0.582/\sqrt{100000} = 0.0018$ 이고 이탈은 그 안이다.

    나머지 값들도 유도와 맞는다. $E[XY] = 0.2492$ 대 $0.25$, 공분산 $0.0830$ 대 $1/12 = 0.0833$, $\operatorname{Var}(X+Y) = 0.3377$ 대 $61/180 = 0.3389$, $\rho = 0.9683$ 대 $\sqrt{15}/4 = 0.9682$ 다.

    **정리하면 이렇다.** 같은 $(X, Y)$ 한 쌍에서 선형성은 정확히 성립하고 곱 규칙은 $1.5$ 배, 분산의 덧셈은 $1.97$ 배 빗나간다. 독립이 필요한 자리와 필요 없는 자리가 이렇게 갈린다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
이산확률변수 $X$의 분포가 $P(X=-1) = 0.3$, $P(X=0) = 0.4$, $P(X=2) = 0.3$이다. $E[X]$와 $E[X^2]$를 계산하라.

</div>

??? success "풀이"
    $$
    E[X] = (-1)(0.3) + (0)(0.4) + (2)(0.3) = -0.3 + 0 + 0.6 = 0.3
    $$

    $g(X) = X^2$에 대해 LOTUS를 쓰면

    $$
    E[X^2] = (-1)^2(0.3) + (0)^2(0.4) + (2)^2(0.3) = 0.3 + 0 + 1.2 = 1.5
    $$

    이다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
$X_1, X_2, \ldots, X_{100}$을 독립인 동전 던지기 100번의 지시변수라 하자. $i$번째 던지기가 앞면(확률 0.5)이면 $X_i = 1$, 아니면 $X_i = 0$이다. 기댓값의 선형성을 이용해 $E\!\left[\sum_{i=1}^{100} X_i\right]$를 구하라.

</div>

??? success "풀이"
    기댓값의 선형성에 의해

    $$
    E\!\left[\sum_{i=1}^{100} X_i\right] = \sum_{i=1}^{100} E[X_i]
    $$

    이다. 각 $X_i$는 $E[X_i] = P(X_i = 1) = 0.5$인 베르누이 확률변수이므로

    $$
    E\!\left[\sum_{i=1}^{100} X_i\right] = 100 \times 0.5 = 50
    $$

    이다. 100번 던지면 앞면이 50번 나올 것으로 기대한다. 중요한 점은 선형성이 던지기의 독립 여부와 무관하게 성립한다는 것이다. 던지기가 종속이더라도 같은 답이 나온다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff easy" title="쉬움"></span>
공정한 육면체 주사위를 굴린다. $X$를 나온 수라 하고 $Y = (X - 3.5)^2$이라 하자. LOTUS를 써서 $E[Y]$를 계산하라.

</div>

??? success "풀이"
    LOTUS에 의해 $E[Y] = E[(X-3.5)^2] = \sum_{x=1}^{6} (x - 3.5)^2 \cdot P(X=x)$이다. 각 값에 대해 $P(X=x) = 1/6$이므로

    $$
    E[Y] = \frac{1}{6}\left[(1-3.5)^2 + (2-3.5)^2 + (3-3.5)^2 + (4-3.5)^2 + (5-3.5)^2 + (6-3.5)^2\right]
    $$

    $$
    = \frac{1}{6}\left[6.25 + 2.25 + 0.25 + 0.25 + 2.25 + 6.25\right] = \frac{17.5}{6} \approx 2.917
    $$

    이다. 참고로 $E[X] = 3.5$이므로 이는 정확히 공정한 주사위의 $\operatorname{Var}(X)$다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
$X$와 $Y$가 독립이고 $E[X] = 2$, $E[Y] = 3$, $E[X^2] = 5$, $E[Y^2] = 11$이다. $E[XY]$와 $E[(X+Y)^2]$를 계산하라.

</div>

??? success "풀이"
    $X$와 $Y$가 독립이므로

    $$
    E[XY] = E[X] \cdot E[Y] = 2 \times 3 = 6
    $$

    이다. $E[(X+Y)^2]$의 경우 제곱을 전개하면

    $$
    E[(X+Y)^2] = E[X^2 + 2XY + Y^2] = E[X^2] + 2E[XY] + E[Y^2]
    $$

    $$
    = 5 + 2(6) + 11 = 5 + 12 + 11 = 28
    $$

    이다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
**기댓값의 꼬리합 공식.** 음이 아닌 확률변수 $X$에 대해 $\mathbb{E}[X] = \int_0^\infty P(X > t) dt$(연속) 또는 $\sum_{n=0}^\infty P(X > n)$(정숫값)임을 증명하라.

</div>

??? success "풀이"
    **연속인 경우:** 푸비니 정리(Fubini's theorem, 이중적분의 적분 순서를 바꾸어도 값이 같다는 정리)에 의해

    $$
    \int_0^\infty P(X > t) dt = \int_0^\infty \int_t^\infty f(x) dx \, dt = \int_0^\infty f(x) \int_0^x dt \, dx = \int_0^\infty x f(x) dx = \mathbb{E}[X]
    $$

    이다. 둘째 등호가 순서 교환인데, 영역 $\{0 \le t < x\}$ 를 $t$ 먼저 적분하도록 바꾼 것이며 피적분함수 $f$ 가 음이 아니므로 언제나 허용된다.

    **정숫값인 경우는 이렇게 된다.**

    $$
    \sum_{n=0}^\infty P(X > n) = \sum_{n=0}^\infty \sum_{k=n+1}^\infty P(X = k) = \sum_{k=1}^\infty P(X = k) \sum_{n=0}^{k-1} 1 = \sum_{k=1}^\infty k P(X = k) = \mathbb{E}[X]
    $$

    **용도:** 꼬리합 공식을 쓰면 생존확률로부터 기댓값을 계산할 수 있다(표준적인 확률밀도함수(probability density function) 적분보다 쉬울 때가 있다). 예: 첫 성공까지의 시행 횟수를 세는 기하확률변수에서 $P(X > n) = (1 - p)^n$이므로 $\mathbb{E}[X] = \sum_{n=0}^\infty (1 - p)^n = 1/p$이다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
**확률변수로서의 조건부 기댓값.** $X, Y$가 결합분포를 갖는다고 하자. $g(y) = \mathbb{E}[X \mid Y = y]$와 확률변수 $\mathbb{E}[X \mid Y] = g(Y)$를 정의한다. **전체 기댓값의 법칙**(law of total expectation) $\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X \mid Y]]$를 증명하라.

</div>

??? success "풀이"
    결합밀도 $f_{X,Y}$ 가 있고 $\mathbb{E}|X| < \infty$ 라 하자(그래야 아래에서 적분 순서를 바꿀 수 있다). 정의에 의해 $g(y) = \mathbb{E}[X \mid Y = y] = \int x f_{X \mid Y}(x \mid y) dx$이다.

    $\mathbb{E}[g(Y)] = \int g(y) f_Y(y) dy = \int \int x f_{X \mid Y}(x \mid y) f_Y(y) dx \, dy = \int \int x f_{X, Y}(x, y) dx \, dy = \int x f_X(x) dx = \mathbb{E}[X]$.

    $\square$

    이 법칙은 확률과 통계, 그리고 기댓값을 단계별로 나누어 계산하는 동적계획법 전반에서 쓰인다.

    - **최적 예측자로서의 조건부 기댓값:** $\mathbb{E}[X \mid Y]$는 모든 함수 $g$에 대해 $\mathbb{E}[(X - g(Y))^2]$을 최소화한다.
    - **탑 성질**(반복 기댓값): $\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X \mid Y]] = \mathbb{E}[\mathbb{E}[\mathbb{E}[X \mid Y, Z] \mid Y]]$ 등.
    - **[MCMC](../../glossary.md#mcmc) / 분산 감소**: (가능할 때) $X$를 $\mathbb{E}[X \mid Y]$로 대체하면 라오–블랙웰 정리를 통해 추정량의 분산이 줄어든다.
    - **강화학습**: 벨만 방정식 $V(s) = \mathbb{E}[R + \gamma V(s') \mid s]$이 반복된 조건부 기댓값이다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
기댓값이 **존재하지 않을** 수 있다. "무한하다"와 "정의되지 않는다"를 구분하고, 코시분포로 확인하라.

</div>

??? success "풀이"
    $\mathbb{E}[X]$는 $\mathbb{E}[X^+]$와 $\mathbb{E}[X^-]$로 나누어 정의한다. $X^+ = \max(X, 0)$ 과 $X^- = \max(-X, 0)$ 은 $X$ 의 양의 부분과 음의 부분이며 $X = X^+ - X^-$ 이므로, 둘 중 하나라도 유한할 때 $\mathbb{E}[X] = \mathbb{E}[X^+] - \mathbb{E}[X^-]$ 로 둔다.

    | 상황 | $\mathbb{E}[X]$ |
    |---|---|
    | 둘 다 유한 | 유한한 값 |
    | $\mathbb{E}[X^+]=\infty$, $\mathbb{E}[X^-]<\infty$ | $+\infty$ |
    | 둘 다 $\infty$ | **정의되지 않음** |

    **코시분포가 세 번째 경우다.** 밀도가 $f(x) = 1/(\pi(1+x^2))$이라 양쪽 꼬리 모두 $x f(x) \sim 1/(\pi x)$ 라서 $\int^\infty x f(x)\,dx$ 가 로그처럼 발산한다. 곧 $\mathbb{E}[X^+] = \mathbb{E}[X^-] = \infty$ 다.

    ```python
    import numpy as np

    rng = np.random.default_rng(0)
    print("코시 표본평균의 궤적 — 세 번 반복")
    for trial in range(3):
        x = rng.standard_cauchy(1_000_000)
        run = np.cumsum(x) / np.arange(1, len(x) + 1)
        print(f"  시행 {trial+1}: n=10^3 {run[999]:>9.3f}   10^4 {run[9999]:>9.3f}"
              f"   10^5 {run[99999]:>9.3f}   10^6 {run[-1]:>9.3f}")
    ```

    출력:

    ```
    코시 표본평균의 궤적 — 세 번 반복
      시행 1: n=10^3    -0.934   10^4    -0.144   10^5     0.297   10^6     0.471
      시행 2: n=10^3     0.093   10^4    -1.466   10^5    -0.554   10^6    -0.884
      시행 3: n=10^3    -1.187   10^4     0.217   10^5    -0.966   10^6    -2.630
    ```

    **표본평균(sample mean)이 정착하지 않는다.** $n$이 $100$만이어도 시행마다 $0.471$, $-0.884$, $-2.630$으로 흩어진다. 큰수의 법칙(law of large numbers)이 적용되지 않기 때문이다.

    **더 놀라운 사실.** 코시분포의 표본평균 $\bar{X}_n$은 **$n$과 무관하게 원래 코시분포와 정확히 같은 분포를 갖는다.** 관측을 $100$만 개 모으는 것이 하나만 보는 것과 똑같다.

    **"무한"과 "정의되지 않음"의 실무적 차이.**

    - **$\mathbb{E}[X] = +\infty$**(예: 파레토 $\alpha \le 1$, 상트페테르부르크 게임)이면 표본평균이 **$\infty$로 발산한다.** 방향이 정해져 있다.
    - **정의되지 않으면**(코시) 표본평균이 **어느 방향으로도 가지 않고 헤맨다.** 어떤 값에도 수렴하지 않는다.

    **어디서 코시를 만나는가.** 두 독립 표준정규의 비 $Z_1/Z_2$가 코시이며, 그래서 **비를 다룰 때 조심해야 한다.** 회귀계수(regression coefficient)의 비, 두 추정값의 비, 각도 측정에서 코시가 자연스럽게 나타난다.

    **처방.** 평균이 없으면 **중앙값을 쓴다.** 코시분포의 중앙값은 잘 정의되고, 표본중앙값이 그것으로 수렴한다(2.4절 [평균, 중앙값, 최빈값](../../ch02/center/mean_median_mode.md) 연습문제 7에서 본 대로 코시에서 중앙값이 압도적으로 낫다).

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
연습문제 $6$의 조건부기댓값이 왜 **"최적 예측"** 인지 보여라. 어떤 의미에서 최적인가?

</div>

??? success "풀이"
    **정리.** $\mathbb{E}[Y^2] < \infty$ 이면 모든 함수 $g$(엄밀히는 가측함수, 곧 $g(X)$ 가 다시 확률변수가 되는 함수)에 대해

    $$
    \mathbb{E}\!\left[(Y - \mathbb{E}[Y\mid X])^2\right] \le \mathbb{E}\!\left[(Y-g(X))^2\right]
    $$

    이다. 즉 $\mathbb{E}[Y\mid X]$가 **제곱오차를 최소화하는 $X$의 함수**다.

    **증명.** $m(X) = \mathbb{E}[Y\mid X]$라 두고 전개하면

    $$
    \mathbb{E}[(Y-g)^2] = \mathbb{E}[(Y-m)^2] + 2\mathbb{E}[(Y-m)(m-g)] + \mathbb{E}[(m-g)^2]
    $$

    이다. 가운데 항은 $X$로 조건을 걸어 계산하면 사라진다. $m - g$ 는 $X$ 의 함수라 조건부 기댓값 밖으로 나오므로 $\mathbb{E}[(Y-m)(m-g)] = \mathbb{E}\big[(m-g)\,\mathbb{E}[Y-m \mid X]\big]$ 이고, $\mathbb{E}[Y-m \mid X] = 0$ 이기 때문이다. 남는 것이 $\mathbb{E}[(m-g)^2] \ge 0$이다. $\square$

    ```python
    import numpy as np

    rng = np.random.default_rng(0)
    n = 400_000
    x = rng.normal(0, 1, n)
    y = x ** 2 + rng.normal(0, 0.5, n)             # 참 관계는 이차

    predictors = {
        "E[Y|X] = X^2": x ** 2,
        "최적 선형 예측": np.polyval(np.polyfit(x, y, 1), x),
        "상수 (전체 평균)": np.full(n, y.mean()),
    }
    for label, pred in predictors.items():
        print(f"  {label:>16}: MSE {np.mean((y - pred) ** 2):.5f}")

    print(f"\n잡음의 분산 = {0.5 ** 2:.5f}  ← E[Y|X] 의 MSE 가 여기에 닿는다")
    print(f"Cov(X, X^2) = {np.cov(x, x ** 2)[0,1]:+.5f}  ← 그래서 선형 예측이 상수와 같다")
    ```

    출력:

    ```
          E[Y|X] = X^2: MSE 0.24974
              최적 선형 예측: MSE 2.25532
            상수 (전체 평균): MSE 2.25536

    잡음의 분산 = 0.25000  ← E[Y|X] 의 MSE 가 여기에 닿는다
    Cov(X, X^2) = -0.00444  ← 그래서 선형 예측이 상수와 같다
    ```

    **$\mathbb{E}[Y\mid X]$의 [MSE](../../glossary.md#mse)가 $0.2497$로 잡음 분산 $0.25$에 닿는다.** 더 줄일 수 없는 하한이다.

    **최적 선형 예측이 상수 예측과 거의 똑같다**($2.2553$ 대 $2.2554$). $\operatorname{Cov}(X, X^2) = 0$이므로 선형 회귀의 기울기가 $0$이 되기 때문이다. 이 절의 [독립성과 무상관성의 차이](independence_vs_zero_corr.md)에서 다룬 "무상관이지만 종속"이 예측의 언어로 나타난 것이다.

    **기하학적 해석.** $L^2$ 공간(제곱의 기댓값이 유한한 확률변수들의 벡터공간으로, $\mathbb{E}[UV]$ 를 내적으로 삼는다)에서 $\mathbb{E}[Y\mid X]$는 $Y$를 **"$X$의 함수들이 이루는 부분공간" 위로 직교사영**한 것이다. 잔차 $Y - \mathbb{E}[Y\mid X]$가 그 부분공간의 모든 원소와 직교하며, 그것이 위 증명의 가운데 항이 사라지는 이유다.

    **부록 A의 최소제곱과 같은 구조다.** 거기서는 $\mathbf{y}$를 $\mathbf{X}$의 **열공간**에 사영했고, 여기서는 $Y$를 $X$의 **함수공간**에 사영한다. 선형회귀(linear regression)는 함수공간을 선형함수로 제한한 특수한 경우이며, 그래서 위 예에서 참 관계를 놓친다.

    **함의.** 회귀분석의 목표가 $\mathbb{E}[Y\mid X]$를 추정하는 것이며, 모형의 유연성이 곧 **함수공간을 얼마나 넓게 잡느냐**다. 1장에서 본 편향–분산 트레이드오프(trade-off)가 이 선택의 다른 이름이다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
연습문제 $2$의 지시변수 기법을 더 밀고 나가라. **쿠폰 수집가 문제**와 **매칭 문제**를 풀어라.

</div>

??? success "풀이"
    **쿠폰 수집가.** $n$종의 쿠폰을 모두 모으려면 몇 번 뽑아야 하는가?

    $T_k$를 "$k-1$종을 모은 뒤 새 종류가 나올 때까지의 뽑기 수"라 하면 $T_k \sim \text{Geo}(p_k)$이고 $p_k = (n-k+1)/n$이다. 선형성으로

    $$
    \mathbb{E}[T] = \sum_{k=1}^{n}\frac{n}{n-k+1} = n\sum_{j=1}^{n}\frac{1}{j} = n H_n \approx n(\ln n + \gamma)
    $$

    ```python
    import numpy as np

    rng = np.random.default_rng(0)
    print("쿠폰 수집가")
    print(f"{'n':>5}{'모의':>11}{'이론 n H_n':>13}{'근사 n(ln n + 0.577)':>22}")
    for n in (5, 10, 50):
        H = sum(1 / i for i in range(1, n + 1))
        trials = []
        for _ in range(20_000):
            seen, count = set(), 0
            while len(seen) < n:
                seen.add(rng.integers(n)); count += 1
            trials.append(count)
        print(f"{n:>5}{np.mean(trials):>11.3f}{n * H:>13.3f}"
              f"{n * (np.log(n) + 0.5772):>22.3f}")
    ```

    출력:

    ```
    쿠폰 수집가
        n         모의     이론 n H_n    근사 n(ln n + 0.577)
        5     11.377       11.417                10.933
       10     29.244       29.290                28.798
       50    225.207      224.960               224.461
    ```

    **모의와 이론이 맞는다.** 마지막 한 종류를 얻는 데만 평균 $n$번이 걸리므로, 전체의 상당 부분이 막바지에 소요된다.

    **매칭 문제.** $n$명이 모자를 무작위로 다시 가져갈 때 자기 모자를 받는 사람의 기대 수는?

    $I_i$를 "$i$번이 자기 모자를 받음"의 지시변수라 하면 $\mathbb{E}[I_i] = 1/n$이므로

    $$
    \mathbb{E}\!\left[\sum_i I_i\right] = n \cdot \frac{1}{n} = 1
    $$

    **$n$과 무관하게 항상 $1$이다.**

    ```python
    import numpy as np

    rng = np.random.default_rng(1)
    print("\n매칭 문제 (자기 모자를 받는 사람 수)")
    print(f"{'n':>5}{'평균':>10}{'분산':>10}{'0명일 확률':>13}{'1/e':>9}")
    for n in (5, 20, 100):
        counts = np.array([np.sum(rng.permutation(n) == np.arange(n))
                           for _ in range(100_000)])
        print(f"{n:>5}{counts.mean():>10.4f}{counts.var():>10.4f}"
              f"{np.mean(counts == 0):>13.4f}{1 / np.e:>9.4f}")
    ```

    출력:

    ```
    매칭 문제 (자기 모자를 받는 사람 수)
        n        평균        분산       0명일 확률      1/e
        5    1.0005    1.0008       0.3667   0.3679
       20    1.0055    1.0046       0.3653   0.3679
      100    1.0012    1.0016       0.3679   0.3679
    ```

    **평균과 분산이 모두 $1$에 가깝고 $n$과 무관하다.** 그리고 아무도 자기 모자를 받지 못할 확률이 $1/e \approx 0.368$로 수렴한다.

    **지시변수 기법의 힘은 독립을 요구하지 않는다는 것이다.** 매칭 문제에서 $I_i$들은 **명백히 종속**이다($n-1$명이 자기 모자를 받으면 나머지 한 명도 반드시 받는다). 그런데 **기댓값의 선형성은 독립과 무관하게 성립하므로** 합의 기댓값을 그대로 계산할 수 있다.

    **이것이 이 절의 핵심 도구다.** 복잡한 확률변수를 지시변수의 합으로 쪼개면, 각 지시변수의 기댓값은 단순한 확률 하나이고 선형성이 나머지를 해 준다. 분산은 종속성 때문에 더 어렵지만(공분산 항이 필요하다), 기댓값만큼은 언제나 쉽다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
항의 **개수 자체가 확률변수**인 합의 기댓값은 어떻게 되는가? **왈드 항등식**(Wald's identity)을 진술하고 확인하라.

</div>

??? success "풀이"
    $N$이 $\mathbb{E}[N] < \infty$ 인 음이 아닌 정숫값 확률변수이고 $X_1, X_2, \ldots$가 $\mathbb{E}|X| < \infty$ 인 i.i.d.이며 $N$과 독립일 때($S = \sum_{i=1}^{N} X_i$, $N = 0$ 이면 $S = 0$)

    $$
    \mathbb{E}\!\left[\sum_{i=1}^{N}X_i\right] = \mathbb{E}[N]\,\mathbb{E}[X]
    $$

    이다. 분산은 조금 더 복잡하다. $X$ 와 $N$ 의 분산이 유한하면

    $$
    \operatorname{Var}\!\left(\sum_{i=1}^{N}X_i\right) = \mathbb{E}[N]\operatorname{Var}(X) + \operatorname{Var}(N)\,\mathbb{E}[X]^2
    $$

    **증명은 전체 기댓값의 법칙이다.** $N$으로 조건을 걸면 $\mathbb{E}[S \mid N=n] = n\mathbb{E}[X]$이므로

    $$
    \mathbb{E}[S] = \mathbb{E}\!\left[\mathbb{E}[S\mid N]\right] = \mathbb{E}[N\,\mathbb{E}[X]] = \mathbb{E}[N]\mathbb{E}[X]
    $$

    이다. 분산도 전체 분산의 법칙 $\operatorname{Var}(S) = \mathbb{E}[\operatorname{Var}(S \mid N)] + \operatorname{Var}(\mathbb{E}[S \mid N])$ 에 $\operatorname{Var}(S \mid N) = N\operatorname{Var}(X)$ 와 $\mathbb{E}[S \mid N] = N\,\mathbb{E}[X]$ 를 넣으면 첫 항이 $\mathbb{E}[N]\operatorname{Var}(X)$, 둘째 항이 $\operatorname{Var}(N)\,\mathbb{E}[X]^2$ 으로 나온다([조건부분포](conditional_dist.md) 연습문제 4). $\square$

    ```python
    import numpy as np

    rng = np.random.default_rng(0)
    lam, mu, sigma = 4.0, 3.0, 1.0

    N = rng.poisson(lam, 50_000)
    S = np.array([rng.normal(mu, sigma, k).sum() if k else 0.0 for k in N])

    print(f"E[S]   모의 {S.mean():.4f}   이론 E[N]E[X] = {lam * mu:.4f}")
    print(f"Var(S) 모의 {S.var():.4f}   이론 E[N]Var(X) + Var(N)E[X]^2 = "
          f"{lam * sigma ** 2 + lam * mu ** 2:.4f}")
    ```

    출력:

    ```
    E[S]   모의 12.0062   이론 E[N]E[X] = 12.0000
    Var(S) 모의 40.1686   이론 E[N]Var(X) + Var(N)E[X]^2 = 40.0000
    ```

    **두 공식이 모두 맞는다.**

    **분산 공식의 두 항이 각각 무엇인가.**

    - $\mathbb{E}[N]\operatorname{Var}(X)$: 항의 개수가 고정이었다면 있었을 변동
    - $\operatorname{Var}(N)\mathbb{E}[X]^2$: **개수가 흔들려서 추가로 생기는 변동**

    포아송이면 $\operatorname{Var}(N) = \mathbb{E}[N]$이라 둘째 항이 $\lambda\mu^2$이 된다. 위 예에서 $4 + 36 = 40$ 중 $36$이 개수의 변동에서 온다. **개수의 불확실성이 지배적**이다.

    **어디에 쓰이는가.**

    | 응용 | $N$ | $X$ |
    |---|---|---|
    | 보험 총 청구액 | 청구 건수 | 건당 금액 |
    | 웹사이트 총 매출 | 방문자 수 | 방문당 지출 |
    | 대기행렬의 총 서비스 시간 | 도착 수 | 서비스 시간 |
    | 순차 검정의 총 표본 | 정지 시각 | 관측 |

    $N$ 이 포아송일 때의 **복합 포아송 모형**(compound Poisson model)이 이 구조의 표준 이름이며, 보험 수리의 기본 도구다.

    **주의: $N$과 $X_i$가 독립이어야 한다.** 독립이 아니면 공식이 깨진다. 순차 검정처럼 $N$이 관측에 의존해 정해지는 경우에는 **정지시각**(stopping time, 멈출지 말지를 그때까지 본 관측만으로 정하는 규칙)이라는 조건이 필요하며, 그것이 왈드 항등식의 원래 형태다.

---

## 정리하며

**평균 몇 봉지인가?** 약 $225$ 봉지다. 종류가 $50$ 가지이니 많아야 백 봉지쯤일 것 같지만, 마지막 한 종류를 기다리는 데만 평균 $50$ 봉지가 든다. **분포를 다 구하지 않고도 답할 수 있는가?** 있다. 전체를 「새 종류 하나를 더 얻을 때까지」 $50$ 토막으로 나누고, 토막마다 평균을 구해 더하면 된다. 합의 기댓값은 언제나 기댓값의 합이기 때문이다. 이 성질에는 독립이라는 조건도 필요 없다.

기댓값은 분포를 하나의 수로 줄이는 첫 번째 요약이다.

- **정의 1**은 그것을 무게중심으로 적었다. 값에 확률을 곱해 더한다.
- **정리 1**(LOTUS)은 함수의 기댓값을 분포 유도 없이 계산하게 해 준다. 뒤에 오는 쪽의 분산과 적률생성함수가 모두 이 법칙의 적용이다.
- **정리 2**(선형성)는 합의 기댓값이 언제나 기댓값의 합임을 보였다. **독립성이 필요 없다**는 것이 핵심이며, 어려운 확률변수를 쉬운 조각의 합으로 쪼개는 전략이 여기서 나온다.

기댓값만으로는 부족하다. 평균이 같아도 분포는 전혀 다를 수 있기 때문이다. 언제나 정확히 3.5가 나오는 가짜 주사위와 공정한 주사위는 기댓값이 같지만 성격이 완전히 다르다.

빠진 것은 **산포**다. 값들이 중심에서 얼마나 흩어져 있는가. [다음 쪽](variance_covariance.md)의 **분산**이 그 두 번째 요약값이며, 두 변수가 함께 움직이는 정도를 재는 **공분산**이 뒤따른다. 그리고 공분산은 이 쪽에서 유일하게 독립성을 요구했던 곱 규칙 $E[XY] = E[X]E[Y]$가 깨지는 정도를 재는 양이다.
