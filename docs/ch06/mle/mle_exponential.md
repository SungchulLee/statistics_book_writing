# 지수분포의 최대가능도

## 개요

손님이 가게에 들어오는 간격을 다섯 번 재니 평균이 $1.8$ 분이었다. 그렇다면 손님은 $1$ 분에 $1/1.8 \approx 0.556$ 명꼴로 온다고 말하면 될 것 같다. 평균 간격 $1.8$ 분은 평균적으로 참값을 맞히는 추정값이다.

**그것을 뒤집은 $0.556$ 도 평균적으로 참값을 맞히는가?** 1절에서 모형을 세우고 2절에서 가장 그럴듯한 도착률을 구한다. 3절에서 이 물음에 답한다.

지수분포(exponential distribution)는 포아송 과정에서 연속한 사건 사이의 대기 시간을 모형화한다. 예를 들어 고객 도착 사이의 시간, 부품 고장 사이의 시간, 방사성 붕괴 사이의 시간이 그렇다. 관측된 대기 시간으로부터 비율 모수 $\lambda$를 추정하는 것은 기본적인 응용 문제이다. 지수의 경우 깔끔한 닫힌 형태의 [MLE](../../glossary.md#mle)가 나오며, 동시에 비선형 변환이 추정량에 어떻게 편향을 들여오는지도 보여 준다.

---

## 1. 설정

처음에 나온 도착 간격을 식으로 옮긴다. 비율 모수가 $\lambda > 0$인 지수분포에서 독립적으로 뽑은 확률표본 $X_1, X_2, \ldots, X_n$을 생각하자. 각 관측값의 밀도는

$$
f(x; \lambda) = \lambda e^{-\lambda x}, \quad x > 0
$$

이고(비율 모수화, 평균 $1/\lambda$), 목표는 관측된 자료를 가장 그럴듯하게 만드는 $\lambda$ 값을 찾는 것이다.

---

## 2. 유도

<div class="thmbox" markdown>

### 정리 1. 지수분포의 최대가능도추정량 { .thm }

$X_1, \ldots, X_n \overset{\text{iid}}{\sim} \text{Exp}(\lambda)$ 에 대해

$$
\hat\lambda_{\text{MLE}} = \frac{1}{\bar X}
$$

이고, 이것이 모수공간 전체에서 유일한 전역 최대점이다.

</div>

??? proof "증명"

    독립이므로 결합밀도가 곱이고, 로그를 취하면 곱이 합으로 바뀐다.

    $$
    \ell(\lambda) = \sum_{i=1}^n \log\bigl(\lambda e^{-\lambda x_i}\bigr) = n\log\lambda - \lambda\sum_{i=1}^n x_i
    $$

    미분해 0 으로 둔다.

    $$
    \ell'(\lambda) = \frac{n}{\lambda} - \sum_i x_i = 0
    \quad\Longrightarrow\quad
    \hat\lambda = \frac{n}{\sum_i x_i} = \frac{1}{\bar X}
    $$

    두 번 미분하면

    $$
    \ell''(\lambda) = -\frac{n}{\lambda^2} < 0 \qquad (\lambda > 0)
    $$

    으로 **모수공간 전체에서 엄격하게 음수**다. 자료에 의존하지도 않는다. 따라서 $\ell$ 이 엄격 오목이고 정류점이 유일한 전역 최대점이다. $\square$

    **포아송과 나란히 놓고 보면 대조가 선명하다.** 포아송의 $\ell''$ 은 $-\sum x_i/\lambda^2$ 로 자료를 담아 모든 관측값이 0 이면 0 이 되었지만, 지수의 $\ell''$ 은 $-n/\lambda^2$ 로 자료와 무관하게 늘 음수다. **지수분포에서는 경계 문제가 생기지 않는다.**

    **MLE 가 표본평균(sample mean)의 역수라는 점도 눈여겨볼 만하다.** 평균이 $1/\lambda$ 이므로 $\bar X$ 가 $1/\lambda$ 를 추정하고 그것을 뒤집은 것인데, 이것이 바로 아래에서 보는 **함수적 불변성**(functional invariance)의 가장 짧은 예다. 다만 $E[1/\bar X] \ne \lambda$ 이므로 **불변성이 불편성을 물려주지는 않는다.**

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 고객 대기 시간. 고객 도착 사이의 대기 시간(분)을 다섯 번 관측하여 $x_1 = 2.1$, $x_2 = 0.8$, $x_3 = 1.5$, $x_4 = 3.2$, $x_5 = 1.4$를 얻었다고 하자. 분당 도착률 $\lambda$의 MLE를 구하라.

</div>

??? success "풀이"
    표본평균은

    $$
    \bar{x} = \frac{2.1 + 0.8 + 1.5 + 3.2 + 1.4}{5} = 1.8 \text{ 분}
    $$

    따라서 비율 모수의 MLE는

    $$
    \hat{\lambda} = \frac{1}{\bar{x}} = \frac{1}{1.8} \approx 0.556 \text{ (분당 도착 수)}
    $$

여기서 지수분포가 특히 잘 보여 주는 성질을 하나 짚고 가자. 같은 분포를 비율 $\lambda$로 적을 수도 있고 평균 $\theta = 1/\lambda$로 적을 수도 있는데, **어느 쪽으로 적든 MLE는 같은 답을 가리킨다.**

![재모수화해도 MLE는 따라간다](./img/exponential_invariance.png)

두 곡선은 같은 자료에서 나온 같은 가능도를 서로 다른 좌표로 그린 것이다. 자료는 보기 1 의 다섯 값이 아니라 참 비율 $\lambda = 1.5$ 에서 새로 뽑은 $30$ 개다. 가로축을 $\lambda$에서 $\theta = 1/\lambda$로 바꾸면 곡선의 모양은 일그러지지만 **꼭대기의 자리는 함께 옮겨 갈 뿐 뒤바뀌지 않는다.** 그림에서 $0.541 = 1/1.849$인 것이 그것이다.

이것이 MLE의 **함수적 불변성**이다. $\hat\theta = g(\hat\lambda)$가 언제나 성립하므로, 편한 모수로 풀고 나서 원하는 모수로 옮기면 된다. 새 모수로 다시 쓴 가능도 $L(g^{-1}(\theta))$ 는 원래 가능도와 같은 값들을 자리만 바꾸어 가질 뿐이라서, 최댓값도 $\theta = g(\hat\lambda)$ 에서 그대로 나온다. 이 사실만 쓰므로 $g$가 일대일이기만 하면 어떤 재모수화에도 통한다. 적률법에는 이 성질이 없다.

<div class="storybox" markdown>

**그림으로 보는 통계학 1.** 천 시간을 지키는지 확인하려면

전구의 수명에 **벌금이 걸린** 적이 있다. 정리 1 과 불변성이 준 $\hat\theta = \bar X$ 가 그 판정이 재야 했던 양을 잰다.

$1924$ 년 $12$ 월 $23$ 일 제네바에서 오스람·필립스·콩파니 데 랑프·제너럴일렉트릭(자회사를
통해)이 **포이보스**라는 회사를 세웠다. 전구 시장을 나누는 카르텔이었고, 그들이 한 일
가운데 하나가 수명을 **표준화**한 것이다. 이듬해 초에는 배 모양 가정용 전구의 수명이
$1{,}000$ 시간으로 못 박혔다 — **그전까지 흔하던 $1{,}500$–$2{,}000$ 시간에서 뚜렷이
줄어든 값**이다.

표준은 종이에만 있지 않았다. 회원 공장은 표본 전구를 스위스의 중앙 시험소로 정기적으로
보내야 했고, **규정 수명보다 길게 가든 짧게 가든 벌금**을 물었다. 오래 가는 전구가 벌을
받는 제도였고, 실제로 포이보스 회원 공장들이 만든 표준 참조 전구의 평균 수명은
$1926$ 년 $1{,}800$ 시간에서 $1933$–$34$ 회계연도 $1{,}205$ 시간으로 **삼분의 일이
줄었다.**

여기서 통계의 몫은 분명하다. 전구 수명은 지수분포에 가깝고, 그 평균의 MLE 는
$\hat\theta = \bar X$ 이며, $\bar X$ 는 형상 $n$, 비율 $n/\theta$ 인 $\operatorname{Gamma}(n,\ n/\theta)$ 를 따르므로
상대표준오차가 정확히 $1/\sqrt n$ 이다. **「천 시간을 지켰는가」를 묻는 일은 전구를 몇 개나
끝까지 태울 것인가를 묻는 일**이 된다.

![표본평균의 분포, 규칙의 특성곡선, 필요한 표본 크기](img/phoebus_bulbs.png)

- **①** 참 평균이 **정확히** $1{,}000$ 시간인 공장을 생각하자. 전구 $10$ 개를 태워 평균을
  내면 그 값의 가운데 $95\%$ 가 $[480,\ 1709]$ 시간이다. $50$ 개면 $[742,\ 1296]$,
  $200$ 개면 $[866,\ 1143]$ — **규정을 완벽히 지켜도 측정값은 이만큼 흔들린다.**
- **②** 판정 규칙을 가장 단순하게 「표본평균이 $1{,}000$ 시간을 넘으면 벌금」으로 놓고 그린 특성곡선이다. 참 평균이
  정확히 규정값인 공장도 **절반 가까이 걸린다**($n = 50$ 에서 $0.481$). 반대로 참 평균이
  $1{,}100$ 시간인 — 규정을 $10\%$ 어긴 — 공장을 잡을 확률은 $n = 10$ 에서 $0.575$ 에
  불과하다. 전구 열 개로는 **지킨 공장과 어긴 공장이 거의 구별되지 않는다.**
- **③** 그 구별을 $90\%$ 확률로 해내려면 몇 개가 필요한가. $20\%$ 초과는 $57$ 개,
  $10\%$ 초과는 $194$ 개, $5\%$ 초과는 **$715$ 개**다. 상대표준오차가 $1/\sqrt n$ 이므로
  잡아내려는 차이를 절반으로 줄이면 전구는 **네 배**가 든다. 게다가 그 전구들은 모두
  꺼질 때까지 태워야 한다. $715$ 개를 한꺼번에 켜 두더라도 마지막 하나가 꺼지는 시점은
  평균적으로 $\theta(1 + \tfrac12 + \cdots + \tfrac{1}{715}) \approx \theta(\ln 715 + 0.577) \approx 7{,}150$ 시간($\theta = 1{,}000$), 곧 **열 달 가까이 뒤**다.

③이 이런 시험소라면 부딪힐 수밖에 없는 벽이다. 수명 규정을 촘촘하게 집행할수록 태워 없애야
하는 전구가 잡아내려는 차이의 제곱에 반비례해 늘어난다. **지수분포의 MLE 가 $\bar X$ 라는 한 줄이, 제네바에서
정한 규칙이 어디까지 집행될 수 있는지를 정했다.**

_확인한 곳 — Markus Krajewski, "The Great Lightbulb Conspiracy", 『IEEE Spectrum』
($2014$ 년 $9$ 월 $24$ 일). $1924$ 년 $12$ 월 $23$ 일 제네바에서 오스람·필립스·콩파니 데
랑프·제너럴일렉트릭(자회사를 통해)이 포이보스를 세운 것, $1925$ 년 초에 배 모양 가정용
전구가 $1{,}000$ 시간으로 못 박히면서 그전의 $1{,}500$–$2{,}000$ 시간에서 줄었다는 것,
회원 공장이 표본을 스위스의 중앙 시험소에 보냈고 규정보다 길거나 짧으면 벌금을 물었다는
것, 그리고 표준 참조 전구의 평균 수명이 $1926$ 년 $1{,}800$ 시간에서 $1933$–$34$ 회계
연도 $1{,}205$ 시간으로 떨어졌다는 것을 이 글에서 확인했다. 그림의 수는 모두 지수분포를
가정하고 직접 계산한 값이며, 시험소의 실제 표본 크기나 벌금 액수가 아니다_

</div>

---

## 3. 성질 — 편향되어 있고 n 이 커야 줄어든다

처음 물음에 답한다. MLE를 손에 넣었으니 이제 그 통계적 성질을 살펴보자. 평균적으로 참 모수를 맞히는지, 그리고 표본크기가 커질 때 $\lambda$를 얼마나 정밀하게 추정하는지를 본다.

**편향.** MLE $\hat{\lambda} = 1/\bar{X}$는 위쪽으로 편향되어 있다. 함수 $g(x) = 1/x$가 $(0, \infty)$에서 볼록하므로 옌센 부등식에 의해

$$
E\!\left[\frac{1}{\bar{X}}\right] > \frac{1}{E[\bar{X}]} = \frac{1}{1/\lambda} = \lambda
$$

따라서 MLE는 평균적으로 $\lambda$를 과대추정한다. 다만 이 편향은 $n \to \infty$일 때 사라지며, 큰수의 법칙(law of large numbers)으로 $\bar X \to 1/\lambda$ 이고 $1/x$ 가 연속이므로 $\hat\lambda$ 는 일치추정량(consistent estimator)이다.

**피셔 정보량.** 관측값 하나당 피셔 정보량은

$$
I_1(\lambda) = -E\!\left[\frac{d^2 \log f(X;\lambda)}{d\lambda^2}\right] = -E\!\left[-\frac{1}{\lambda^2}\right] = \frac{1}{\lambda^2}
$$

크기 $n$인 표본에서 전체 피셔 정보량은 $I_n(\lambda) = n / \lambda^2$이다.

**점근분산.** 지수분포는 지지집합 $(0, \infty)$ 가 $\lambda$ 에 의존하지 않는 단일모수 지수족이라 MLE 의 점근정규성에 필요한 정칙 조건을 만족한다. 따라서 $n \to \infty$ 일 때

$$
\sqrt n\,(\hat\lambda - \lambda) \xrightarrow{d} N\!\left(0,\ \frac{1}{I_1(\lambda)}\right) = N(0,\ \lambda^2)
$$

이고, 이것을 근사분산 $\operatorname{Var}(\hat{\lambda}) \approx 1/I_n(\lambda) = \lambda^2/n$ 으로 읽는다. 같은 결과를 델타 방법으로도 확인할 수 있다 — 중심극한정리(central limit theorem)로 $\sqrt n(\bar X - 1/\lambda) \xrightarrow{d} N(0, 1/\lambda^2)$ 이고 $g(x) = 1/x$ 의 도함수가 $g'(1/\lambda) = -\lambda^2 \ne 0$ 이므로 점근분산이 $\lambda^4 \cdot (1/\lambda^2) = \lambda^2$ 이다. 표준오차는 근사적으로 $\lambda / \sqrt{n}$ 이다. 이것은 **점근** 진술이다 — 유한표본의 정확한 분산은 $\operatorname{Var}(\hat\lambda) = n^2\lambda^2/\{(n-1)^2(n-2)\}$ ($n > 2$) 로 $\lambda^2/n$ 보다 크고, $n \le 2$ 이면 무한하다(「정리하며」 참고).

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
어떤 콜센터에 걸려 오는 전화의 도착 간 시간이 지수분포를 따른다. 도착 간 시간 50개의 표본에서 $\bar{x} = 4.2$분이었다. 비율 $\lambda$의 MLE를 구하고 점근정규성을 이용해 근사적인 95% 신뢰구간을 구성하라.

</div>

??? success "풀이"
    MLE는 $\hat{\lambda} = 1/\bar{x} = 1/4.2 \approx 0.2381$(분당 통화 수)이다.

    점근분산은 $\hat{\lambda}^2/n = 0.2381^2/50 = 0.001133$이므로 $\operatorname{SE}(\hat{\lambda}) = \sqrt{0.001133} \approx 0.03367$이다.

    95% 신뢰구간은 이렇게 된다.

    $$
    \hat{\lambda} \pm 1.96 \times \operatorname{SE}(\hat{\lambda}) = 0.2381 \pm 0.0660 = (0.172, 0.304)
    $$

    평균 도착 간 시간 $1/\lambda$로 나타내면 MLE는 4.2분이고, $1/\lambda$ 가 단조함수이므로 구간의 끝점을 뒤집으면 $1/\lambda$의 구간은 근사적으로 $(1/0.304, 1/0.172) = (3.29, 5.81)$분이다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
($x > 0$에서 밀도가 $f(x;\lambda) = \lambda e^{-\lambda x}$인) $\text{Exp}(\lambda)$에서 얻은 i.i.d. 표본 $x_1, \dots, x_n$에 대해 $\lambda$의 MLE를 유도하라.

</div>

??? success "풀이"
    로그가능도는 이렇게 된다.

    $$
    \ell(\lambda) = \sum_{i=1}^n \bigl(\log\lambda - \lambda x_i\bigr) = n\log\lambda - \lambda\sum_{i=1}^n x_i
    $$

    도함수를 0으로 두면 이렇게 된다.

    $$
    \frac{d\ell}{d\lambda} = \frac{n}{\lambda} - \sum_{i=1}^n x_i = 0 \implies \hat{\lambda} = \frac{n}{\sum_{i=1}^n x_i} = \frac{1}{\bar{X}}
    $$

    2계도함수가 $-n/\lambda^2 < 0$이므로 최댓값임이 확인된다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
MLE $\hat{\lambda} = 1/\bar{X}$를 $\lambda$의 적률법 추정량과 비교하라. 둘은 같은가?

</div>

??? success "풀이"
    지수분포에서 $E[X] = 1/\lambda$이다. 적률법은 $\bar{X} = 1/\hat{\lambda}$로 두므로 $\hat{\lambda}_{\text{MOM}} = 1/\bar{X}$를 준다.

    이는 MLE와 동일하다. 지수분포가 충분통계량이 $x$ 자신인 단일모수 지수족이기 때문에 생기는 일치이다. 그런 족에서는 점수방정식 $\partial\ell/\partial\lambda = 0$과 1차 적률방정식 $\bar{X} = E_\lambda[X]$가 같은 추정량을 준다.

    두 추정량 모두 유한표본 편향 $\lambda/(n-1)$과 점근분산 $\lambda^2/n$을 공유한다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
평균수명 $\mu = 1/\lambda$의 MLE를 구하고, 그것이 $\lambda$의 MLE와 달리 **불편**임을 보여라. 두 결과가 모순이 아닌 이유는 무엇인가?

</div>

??? success "풀이"
    **MLE.** 불변성에 따라

    $$
    \hat\mu = \frac{1}{\hat\lambda} = \bar X
    $$

    이다. 따로 최적화할 필요가 없다.

    **불편성.** $E[X_i] = 1/\lambda = \mu$이므로

    $$
    E[\hat\mu] = E[\bar X] = \mu
    $$

    로 정확히 불편이다.

    **모순이 아닌 이유.** 불변성은 **MLE에 대한 성질**이지 불편성에 대한 성질이 아니다. $g$가 비선형이면 $E[g(\hat\theta)] \ne g(E[\hat\theta])$이므로, 한 모수화에서 불편이어도 다른 모수화에서는 아니다.

    여기서 $g(x) = 1/x$는 볼록함수이므로 옌센 부등식에서

    $$
    E[\hat\lambda] = E\!\left[\frac{1}{\bar X}\right] > \frac{1}{E[\bar X]} = \lambda
    $$

    로 $\hat\lambda$가 위로 편향된다. 실제로 연습문제 9 가 보이듯 $E[\hat\lambda] = \frac{n}{n-1}\lambda$ 다.

    **교훈.** "MLE는 편향되어 있다"는 말은 **어느 모수화에서인지**를 밝혀야 뜻이 있다. 같은 모형을 비율로 적느냐 평균으로 적느냐에 따라 답이 달라진다. 이 점에서 불편성은 다소 자의적인 기준이며, 모수화에 불변인 불변성·일치성·점근 효율성이 더 근본적인 성질로 여겨지는 이유다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
지수분포의 피셔 정보량 $I_1(\lambda)$을 구하고, MLE가 크라메르–라오 하한을 점근적으로 달성함을 확인하라. $\mu = 1/\lambda$ 모수화에서는 어떻게 되는가?

</div>

??? success "풀이"
    **$\lambda$ 모수화.** $\ln f(x;\lambda) = \ln\lambda - \lambda x$이므로

    $$
    \frac{\partial\ln f}{\partial\lambda} = \frac1\lambda - x, \qquad \frac{\partial^2\ln f}{\partial\lambda^2} = -\frac{1}{\lambda^2}
    $$

    이고

    $$
    I_1(\lambda) = -E\left[-\frac{1}{\lambda^2}\right] = \frac{1}{\lambda^2}
    $$

    이다. 2계도함수가 $x$에 의존하지 않아 기댓값을 취할 것도 없다.

    크라메르–라오 하한은 $1/\{nI_1(\lambda)\} = \lambda^2/n$이고, MLE의 점근분산도 $\lambda^2/n$이므로 **점근적으로 하한을 달성**한다. 유한표본에서는 편향이 있어 정확히 하한에 닿지는 않는다.

    **$\mu$ 모수화.** 정보량은 모수화에 따라 변환된다. $\lambda = 1/\mu$이고 $d\lambda/d\mu = -1/\mu^2$이므로

    $$
    I_1(\mu) = I_1(\lambda)\left(\frac{d\lambda}{d\mu}\right)^2 = \mu^2\cdot\frac{1}{\mu^4} = \frac{1}{\mu^2}
    $$

    이다. 하한이 $\mu^2/n$이고 실제로 $\operatorname{Var}(\bar X) = \operatorname{Var}(X)/n = \mu^2/n$이므로, **$\mu$ 모수화에서는 유한표본에서도 하한을 정확히 달성**한다.

    두 모수화 모두 $I_1 = 1/(\text{모수})^2$ 꼴이 되는 것은 우연이 아니다. 지수분포에서 $\mu$는 척도 모수이고 $\lambda$는 그 역수이며, **척도 모수(와 그 역수)의 정보량은 언제나 모수의 제곱에 반비례**한다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
연습문제 1의 자료($n=50$, $\bar x = 4.2$분)로 $H_0: \lambda = 0.2$(평균 5분)를 가능도비(likelihood ratio) 검정으로 판정하고, 가능도비 기반 신뢰구간을 구하라. 왈드 구간과 어떻게 다른가?

</div>

??? success "풀이"
    $\hat\lambda = 1/4.2 = 0.2381$이다.

    **가능도비 통계량.** $\ell(\lambda) = n\ln\lambda - \lambda\sum x_i = n\{\ln\lambda - \lambda\bar x\}$이므로

    $$
    \Lambda = 2n\left\{\ln\frac{\hat\lambda}{\lambda_0} - (\hat\lambda-\lambda_0)\bar x\right\} = 2n\left\{\ln\frac{\hat\lambda}{\lambda_0} - \frac{\hat\lambda-\lambda_0}{\hat\lambda}\right\}
    $$

    ($\bar x = 1/\hat\lambda$를 썼다.) 값을 넣으면

    $$
    \Lambda = 100\left\{\ln\frac{0.2381}{0.2} - \frac{0.0381}{0.2381}\right\} = 100\{0.1744-0.1600\} = 1.44
    $$

    $\chi^2_1$에서 p 값이 $0.231$이므로 기각하지 못한다.

    **가능도비 구간.** $\Lambda(\lambda) \le 3.841$인 $\lambda$를 모으면 수치적으로

    $$
    (0.178,\ 0.310)
    $$

    을 얻는다.

    **왈드 구간.** $\operatorname{SE}(\hat\lambda) \approx \hat\lambda/\sqrt n = 0.2381/7.071 = 0.03367$이므로

    $$
    0.2381 \pm 1.96(0.03367) = (0.172,\ 0.304)
    $$

    **차이.** 왈드 구간은 $\hat\lambda$를 중심으로 대칭이지만 가능도비 구간은 위로 조금 더 길다($-0.060$, $+0.072$). 로그가능도가 $\lambda$의 대칭함수가 아니기 때문이다. $n=50$이라 차이가 크지 않지만, $n$이 작으면 뚜렷해진다.

    **어느 쪽이 나은가.** 가능도비 구간이다. 모수화에 불변이고($\mu$ 척도에서 만들어 되돌려도 같다), 로그가능도의 비대칭을 그대로 반영하며, 포함확률이 명목값에 더 가깝다. 다만 수치적으로 풀어야 해서 왈드보다 계산이 번거롭다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
수명 자료가 정말 지수분포를 따르는지 확인하려 한다. 와이불 모형 $S(t) = \exp\{-(t/\theta)^k\}$에 포함시켜 $H_0: k=1$을 검정하는 방법을 설명하라. 자유도는 얼마인가?

</div>

??? success "풀이"
    **내포 관계.** 와이불에서 $k=1$이면

    $$
    S(t) = e^{-t/\theta}
    $$

    로 정확히 지수분포다(비율 $\lambda = 1/\theta$). 즉 **지수분포는 와이불의 부분모형**이다.

    **가능도비 검정.**

    1. 와이불 모형을 적합해 $(\hat k, \hat\theta)$와 최대 로그가능도 $\ell_1$을 얻는다.
    2. $k=1$로 고정한 지수 모형을 적합해 $\ell_0$를 얻는다. 이때 $\hat\theta = \bar x$이다.
    3. $\Lambda = 2(\ell_1-\ell_0)$를 계산한다.

    모수 개수가 2와 1이므로 **자유도는 1**이고 $\Lambda \sim \chi^2_1$이다. $\Lambda > 3.841$이면 지수 가정을 기각한다.

    **다른 방법들.**

    - **왈드 검정**: $(\hat k-1)/\operatorname{SE}(\hat k)$. 계산은 쉽지만 $k$의 로그가능도가 비대칭이라 $\ln k$ 척도에서 하는 편이 낫다.
    - **그림 진단**: 와이불 확률지(Weibull probability plot)에서 $\ln\{-\ln \hat S(t)\}$를 $\ln t$에 대해 그린다. 지수분포이면 **기울기가 1인 직선**이 되므로, 기울기가 1에서 얼마나 벗어나는지를 눈으로 본다.
    - **위험함수 진단**: 지수분포는 위험함수(hazard function)가 상수다. 시간 구간별로 위험을 추정해 평평한지 본다.

    **주의.** $H_0$를 기각하지 못했다고 지수 모형이 옳은 것은 아니다. 검정력이 낮으면 $k=1.3$ 같은 실질적 차이도 놓친다. 그리고 와이불에 포함되지 않는 다른 이탈(욕조곡선, 혼합분포)은 이 검정으로 전혀 잡히지 않는다. **모형 검정은 특정 대안에 대한 것일 뿐 "모형이 옳다"를 보증하지 않는다.**

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
지수 모형을 쓰던 분석자가 자료에 이상치(outlier)가 섞여 있음을 발견했다. MLE $\hat\lambda = 1/\bar X$가 이상치에 얼마나 취약한지 따져 보고 대안을 제시하라.

</div>

??? success "풀이"
    **취약성.** $\hat\lambda = 1/\bar X$이므로 $\bar X$의 취약성을 그대로 물려받는다. 관측값 하나가 $x_{(n)} \to \infty$이면

    $$
    \bar X \to \infty \implies \hat\lambda \to 0
    $$

    으로, **관측값 하나가 추정값을 0까지 끌고 갈 수 있다.** 붕괴점(breakdown point — 추정량을 무너뜨리는 데 필요한 오염 자료의 최소 비율)이 0이다.

    수치로 보면 $n=20$, 참 $\lambda=1$인 자료에 $x=50$인 값 하나가 섞이면 $\bar x$가 대략 $1 \to 3.45$로 뛰고 $\hat\lambda$가 $1 \to 0.29$로 떨어진다. 평균수명을 세 배 넘게 과대추정하는 셈이다.

    **대안.**

    - **중앙값 기반 추정.** 지수분포의 중앙값이 $\ln2/\lambda$이므로

      $$
      \tilde\lambda = \frac{\ln 2}{\tilde X}
      $$

      로 둔다. 붕괴점이 0.5로 대단히 로버스트하다. 대가는 효율로, MLE 에 대한 점근상대효율이 $(\ln2)^2 = 0.48$이다.
    - **절사평균 기반.** 상위 $\alpha$를 잘라 낸 평균을 쓰되, 절단 때문에 생기는 편향을 보정한다. 중앙값보다 효율이 높으면서 어느 정도 로버스트하다.
    - **모형을 바꾼다.** 이상치가 오염이 아니라 **꼬리가 실제로 두껍다**는 신호일 수 있다. 와이불($k<1$)이나 로그정규, 파레토를 적합해 보고 가능도비나 [AIC](../../glossary.md#aic)로 비교한다.
    - **오염 혼합 모형.** $(1-\varepsilon)\text{Exp}(\lambda) + \varepsilon\,h(x)$ 꼴로 두고 [EM](../../glossary.md#em) 알고리즘으로 적합한다. 이상치를 버리지 않고 모형 안에서 다룬다.

    **먼저 할 일.** 이상치가 **기록 오류인지 진짜 관측인지** 확인하는 것이다. 측정 단위 혼동, 입력 실수, 장비 오작동이라면 수정하거나 제외하는 것이 옳다. 그러나 자료가 실제로 그렇게 생겼다면 이상치를 지우는 것은 결론을 조작하는 일이다. **어느 쪽이든 무엇을 왜 했는지 기록해야 하며, 이상치를 포함한 분석과 제외한 분석을 함께 보고하는 것이 안전하다.**

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff hard" title="어려움"></span>
MLE $\hat{\lambda} = 1/\bar{X}$가 유한표본에서 $\lambda$에 대해 편향되어 있음을 보여라. $n = 2$일 때의 정확한 편향을 계산하라.

</div>

??? success "풀이"
    합 $S = \sum X_i \sim \text{Gamma}(n, \lambda)$이므로 $\bar{X} = S/n$이고 MLE는 $\hat{\lambda} = n/S$이다.

    Gamma$(n, \lambda)$ 분포에서 $n > 1$일 때 $E[1/S] = \lambda/(n-1)$이다. 감마 밀도에 $1/s$ 를 곱해 적분하면 형상모수가 하나 줄어든 감마 적분이 되기 때문이다.

    $$
    E\!\left[\frac1S\right] = \int_0^\infty \frac1s\cdot\frac{\lambda^n s^{n-1}e^{-\lambda s}}{\Gamma(n)}\,ds = \frac{\lambda^n}{\Gamma(n)}\cdot\frac{\Gamma(n-1)}{\lambda^{n-1}} = \frac{\lambda}{n-1}
    $$

    따라서 이렇게 된다.

    $$
    E[\hat{\lambda}] = E\!\left[\frac{n}{S}\right] = \frac{n\lambda}{n-1}
    $$

    편향은 이렇게 된다.

    $$
    \text{Bias}(\hat{\lambda}) = \frac{n\lambda}{n-1} - \lambda = \frac{\lambda}{n-1}
    $$

    $n = 2$일 때 $\text{Bias} = \lambda/(2-1) = \lambda$이다. MLE는 $\lambda$를 $n/(n-1)$배만큼 과대추정한다. 편향 보정된 추정량은 $\tilde{\lambda} = (n-1)/\sum X_i$이다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
$n$개 중 $d$개만 고장 나고 나머지는 시각 $C$에 중도절단된 자료에서 $\lambda$의 MLE와 그 관측 정보량을 구하라. 신뢰구간을 만들 때 $d$가 작으면 무엇을 조심해야 하는가?

</div>

??? success "풀이"
    **가능도.** 고장은 밀도로, 중도절단(censoring)은 생존확률로 들어간다. $t_i$를 관측시간, $\delta_i$를 고장 지시자라 하면

    $$
    L(\lambda) = \prod_i \left(\lambda e^{-\lambda t_i}\right)^{\delta_i}\left(e^{-\lambda t_i}\right)^{1-\delta_i} = \lambda^d\exp\!\left(-\lambda T\right), \qquad T = \sum_i t_i
    $$

    이다($d = \sum\delta_i$는 고장 수, $T$는 총 노출시간).

    **MLE.**

    $$
    \ell(\lambda) = d\ln\lambda - \lambda T, \qquad \ell'(\lambda) = \frac d\lambda - T = 0 \implies \hat\lambda = \frac{d}{T}
    $$

    **관측 정보량.**

    $$
    -\ell''(\lambda) = \frac{d}{\lambda^2} \implies I_{\text{obs}}(\hat\lambda) = \frac{d}{\hat\lambda^2} = \frac{T^2}{d}
    $$

    이므로

    $$
    \operatorname{SE}(\hat\lambda) \approx \frac{\hat\lambda}{\sqrt d}
    $$

    이다.

    **핵심 관찰.** 표준오차가 $n$이 아니라 **$d$(고장 수)** 에만 의존한다. 부품 1000개를 시험해도 고장이 5개뿐이면 정밀도는 고장 5개만큼이다. 상대 정밀도 $\operatorname{SE}(\hat\lambda)/\hat\lambda = 1/\sqrt d$ 는 고장이 더 나와야만 나아진다 — 시험 기간을 늘리는 것이 도움이 되는 것도 그 사이에 고장이 더 쌓이기 때문이다.

    **$d$가 작을 때 조심할 것.**

    - **왈드 구간이 무너진다.** $d < 10$이면 로그가능도가 심하게 비대칭이라 대칭 구간의 포함확률이 크게 어긋난다. $d=0$이면 $\hat\lambda = 0$이고 표준오차도 0이 되어 아예 쓸 수 없다.
    - **정확 구간을 쓴다.** 시각 $C$ 에서 끊는 이 설계에서는 고장 수 $d$ 를 평균 $\lambda T$ 인 포아송 계수처럼 다루고, 포아송 평균의 정확 구간을 카이제곱 분위수(quantile)로 옮겨 쓴다(고장 수를 미리 정해 두는 설계라면 $2\lambda T \sim \chi^2_{2d}$ 가 정확히 성립한다).

      $$
      \left(\frac{\chi^2_{0.025,\,2d}}{2T},\ \frac{\chi^2_{0.975,\,2d+2}}{2T}\right)
      $$

      로 만든다. $d=0$이어도 상한 $\chi^2_{0.975,\,2}/(2T) = 7.38/(2T)$가 나온다.
    - **$\ln\lambda$ 척도의 왈드**도 대안이다. $\operatorname{SE}(\ln\hat\lambda) = 1/\sqrt d$로 간단하고, 되돌리면 비대칭 구간이 나온다.

    **설계상의 함의.** 신뢰성 시험의 표본크기 계획은 "몇 개를 시험할까"가 아니라 **"고장을 몇 개나 볼 것인가"** 로 세워야 한다. 가속수명시험처럼 고장을 일부러 앞당기는 기법이 쓰이는 이유다.

---

## 정리하며

**뒤집은 $0.556$ 도 평균적으로 참값을 맞히는가?** 아니다. 참값보다 크게 나온다. 간격이 우연히 짧게 나온 표본에서 역수가 훨씬 크게 튀기 때문이다. 표본이 $n$ 개일 때 평균적으로 참값의 $n/(n-1)$ 배가 된다. 다섯 번이면 $1.25$ 배, 두 번이면 두 배다. 표본이 커지면 이 편향은 사라진다. 평균을 맞히는 추정량이라도 역수나 제곱처럼 굽은 함수에 넣으면 편향이 생긴다는 것을 기억해 두자.

지수분포의 최대가능도추정량은 표본평균의 **역수**다.

$$
\hat\lambda = \frac{1}{\bar X}
$$

- **유도는 간단하다.** 로그가능도 $n\log\lambda-\lambda\sum x_i$ 를 미분하면 $\hat\lambda=n/\sum x_i$ 가 나온다.
- **불변성이 작동한다.** 평균 $\mu=1/\lambda$ 의 최대가능도추정량은 $\bar X$ 이고, $\lambda$ 의 추정량은 그 역수다. **최대가능도는 변환에 대해 불변**이며, 이것이 최대가능도의 큰 장점이다.
- **그런데 불편성은 불변성을 따라오지 않는다.** $\bar X$ 는 불편이지만 $1/\bar X$ 는 그렇지 않다. 실제로 $E[\hat\lambda]=\frac{n}{n-1}\lambda$ 이므로 **참값을 체계적으로 과대추정**한다. 옌센 부등식이 그 방향을 설명해 준다.
- **$n\le2$ 이면 분산이 무한하다.** $\hat\lambda^2 = n^2/S^2$ 의 기댓값이 연습문제 9 와 같은 감마 적분에서 형상모수를 둘 줄이므로 $n > 2$ 에서만 유한하다. 점근적으로는 얌전한 정규분포로 가면서도 소표본의 실제 변동은 점근 공식이 말하는 것보다 훨씬 크다.
- **$\sum x_i$ 가 충분통계량**이고 감마분포를 따르므로, 정확한 분포를 써서 편향 보정과 정확 신뢰구간을 만들 수 있다.

다음 절 **[기하분포의 최대가능도](geometric_mle.md)**로 넘어간다. 연속인 대기 시간 대신 **멈출 때까지 센 횟수**를 다루면 이산 대기 시간의 모형이 되고, 거기서도 MLE 는 표본평균 하나로 정해진다.
