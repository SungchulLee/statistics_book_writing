# 적률법

## 개요

버스 정류장에 시간표가 없다. 아무 때나 나가서 다섯 번 기다려 보니 $3$, $1$, $2$, $2$, $12$ 분이 걸렸다. 버스가 일정한 간격 $\theta$ 분마다 온다면 기다리는 시간은 $0$ 과 $\theta$ 사이에서 고르게 나오고, 그 평균은 $\theta/2$ 다. 다섯 번의 평균은 $4$ 분이다. 그러니 $\theta/2 = 4$ 로 놓으면 배차 간격은 $8$ 분이다.

그런데 하루는 $12$ 분을 기다렸다. 간격이 $8$ 분이라면 일어날 수 없는 일이다.

![기다린 시간 1, 2, 2, 3, 12분을 찍은 점과 평균 4분. 적률법이 추정한 0분에서 8분까지의 띠 바깥에 12분이 놓여 있다](./img/moments_bus_wait.png)

방금 쓴 방법이 **적률법(method of moments, MoM)**이다. 표본에서 계산한 평균을 이론의 평균과 같다고 놓고 모수를 푼다. 이보다 쉬운 추정법은 없는데, 첫 자료부터 말이 안 되는 답이 나왔다.

**표본의 평균과 이론의 평균을 같다고 놓기만 해도 되는가? 이렇게 쉽게 구한 답은 최대가능도에 견주어 무엇을 잃는가?**

---

## 1. 표본의 적률을 이론의 적률에 맞춘다

평균만 맞출 수 있는 것은 아니다. 제곱의 평균, 세제곱의 평균도 이론값과 표본값을 나란히 놓을 수 있다. 이런 양을 통틀어 적률이라 한다.

<div class="defn" markdown>

### 정의 1. 모집단 적률 { .dfn }

확률변수 $X$ 의 분포가 모수 $\theta$ 에 달려 있고 $E_\theta|X|^k < \infty$ 라 하자. $k$ 차 **모집단 적률**(population moment)은

$$
\mu_k'(\theta) = E_\theta[X^k]
$$

이고, 평균 $\mu = \mu_1'$ 을 뺀 $k$ 차 **중심적률**(central moment)은 $\mu_k(\theta) = E_\theta[(X-\mu)^k]$ 다. $\mu_1'$ 이 평균, $\mu_2$ 가 분산이다.

</div>

<div class="defn" markdown>

### 정의 2. 표본 적률 { .dfn }

표본 $X_1, \ldots, X_n$ 의 $k$ 차 **표본 적률**(sample moment)과 $k$ 차 **표본 중심적률**은

$$
M_k' = \frac1n\sum_{i=1}^n X_i^k, \qquad M_k = \frac1n\sum_{i=1}^n (X_i-\bar X)^k
$$

이다. $M_1' = \bar X$ 이고, $M_2$ 는 $n-1$ 이 아니라 $n$ 으로 나눈 분산이다.

</div>

모수가 $p$ 개면 방정식도 $p$ 개가 필요하다. 처음 $p$ 개의 적률을 이론과 표본에서 하나씩 짝지어 같다고 놓는다.

$$
\mu_k'(\hat\theta) = M_k', \qquad k = 1, \ldots, p
$$

이 연립방정식의 해 $\hat\theta_{\text{MoM}}$ 이 **적률법 추정량**이다. 가능도를 세울 일도, 최댓값을 찾을 일도 없다.

$2$ 차 적률 대신 분산을 맞추어도 답은 같다. $M_2 = M_2' - (M_1')^2$ 과 $\mu_2 = \mu_2' - (\mu_1')^2$ 이 똑같은 꼴이라, 평균을 맞춘 다음에는 $E[X^2] = M_2'$ 과 $\operatorname{Var}(X) = M_2$ 가 같은 방정식이기 때문이다. 그래서 계산이 편한 쪽을 쓴다.

!!! note "대입 원리"
    모집단의 분포에서 계산하는 양을, 그 자리에 표본의 분포를 넣어 추정하는 것을 **대입 원리**(plug-in principle)라 한다. 평균 $E[X]$ 자리에 $\bar X$ 를, 모분산 자리에 $M_2$ 를 넣는 것이 그 예다. 적률법은 이 원리를 적률에 쓴 것이고, 식에 남은 모르는 모수 자리에 추정값을 꽂는 것도 같은 생각이다.

버스 자료는 모수가 하나이므로 평균 하나를 맞추어 $\hat\theta = 2\bar X = 8$ 을 얻었다. 이 답은 5절에서 다시 따진다. 먼저 모수가 둘인 경우를 풀어 보자.

---

## 2. 방정식 두 개로 모수 두 개를 구한다

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 감마분포. 창구에서 여섯 사람이 기다린 시간(분)이 $3.2,\ 5.1,\ 4.7,\ 6.3,\ 2.8,\ 4.9$ 였다. 평균이 $\alpha\beta$, 분산이 $\alpha\beta^2$ 인 감마분포를 가정하고(형상 $\alpha$, 척도 $\beta$) 적률법으로 두 모수를 추정하시오.

</div>

??? success "풀이"
    두 방정식은 $\alpha\beta = \bar X$, $\alpha\beta^2 = M_2$ 다. 둘째를 첫째로 나누면 $\beta$ 가 나오고, 그것을 첫째에 넣으면 $\alpha$ 가 나온다.

    $$
    \hat\beta = \frac{M_2}{\bar X}, \qquad \hat\alpha = \frac{\bar X^2}{M_2}
    $$

    자료에서 $\bar X = 27.0/6 = 4.5$ 이고 $M_2 = 8.38/6 \approx 1.397$ 이므로

    $$
    \hat\beta \approx \frac{1.397}{4.5} \approx 0.310, \qquad \hat\alpha \approx \frac{20.25}{1.397} \approx 14.50
    $$

    이다. 같은 자료의 최대가능도추정값은 형상 $13.49$, 척도 $0.334$ 인데, 디감마함수가 들어간 방정식을 컴퓨터로 풀어야 나온다.

<div class="exbox" markdown>

**보기 2.** <span class="diff med" title="중간"></span> 베타분포. 여섯 가게의 재방문 비율이 $0.30,\ 0.50,\ 0.40,\ 0.60,\ 0.35,\ 0.55$ 였다. 비율이 $\text{Beta}(a, b)$ 를 따른다고 보고 적률법으로 $a$, $b$ 를 추정하시오.

</div>

??? success "풀이"
    $s = a+b$ 라 두면 평균은 $a/s$, 분산은 $\dfrac{ab}{s^2(s+1)}$ 다. 첫 방정식에서 $a = s\bar X$, $b = s(1-\bar X)$ 이고, 이를 분산에 넣으면 $s$ 하나만 남는다.

    $$
    \frac{\bar X(1-\bar X)}{s+1} = M_2
    \quad\Longrightarrow\quad
    \hat s = \frac{\bar X(1-\bar X)}{M_2} - 1
    $$

    자료에서 $\bar X = 0.45$, $M_2 = 0.07/6 \approx 0.01167$ 이므로 $\hat s = 0.2475/0.01167 - 1 \approx 20.21$ 이고

    $$
    \hat a = 0.45 \times 20.21 \approx 9.10, \qquad \hat b = 0.55 \times 20.21 \approx 11.12
    $$

    이다.

두 보기 모두 해가 하나로 나왔다. 언제나 그런 것은 아니다. 맞출 적률이 많아지면 방정식의 차수가 올라가고, 답이 여럿 나올 수 있다. 이 방법을 처음 내놓은 사람이 바로 그런 문제를 풀고 있었다.

<div class="storybox" markdown id="storybox-1">

**그림으로 보는 통계학 1.** 게 천 마리와 $9$ 차 방정식

<figure markdown>
  ![1890년의 칼 피어슨. 책상에 팔꿈치를 괴고 손에 턱을 기댄 채 앉아 있고, 옆에 잉크병에 꽂힌 펜과 종이가 놓여 있다](./img/karl_pearson_1890.jpg){ width=340 }
  <figcaption markdown>칼 피어슨, $1890$ 년. 게 문제를 풀기 몇 해 전이다. *(Elliott & Fry, Wikimedia Commons, PD-US)*</figcaption>
</figure>

**나폴리의 게.** $1892$ 년 부활절 휴가에 영국의 동물학자 [웰던](../../ch11/test/gof.md)은 아내 플로렌스와 함께 바닷가의 게를 재었다. 나폴리만에서 잡은 다 자란 암컷 $1{,}000$ 마리였다. 한 마리마다 등딱지와 집게발의 열한 곳을 $0.1$ mm 까지 재고, 몸길이로 나누었다.

<figure markdown>
  ![검은 바탕에 흰 선으로 그린 게 등딱지의 윤곽. 앞쪽 가운데 A에서 뒤쪽 B까지 세로선이 있고, 앞쪽 좌우의 이빨 끝에 C와 D, 가장 넓은 곳의 이빨 끝에 E와 F가 적혀 있다](./img/weldon_crab_carapace_1893.png){ width=420 }
  <figcaption markdown>웰던이 논문에 실은 게의 등딱지. $AB$ 가 몸길이, $CD$ 가 이마너비다. 왼쪽 반은 나폴리의 평균적인 게, 오른쪽 반은 영국 플리머스의 평균적인 게다. *(W. F. R. Weldon, $1893$, 퍼블릭 도메인)*</figcaption>
</figure>

거의 모든 부위의 히스토그램이 좌우로 고르게 퍼진 종 모양이었다. **이마너비 하나만 왼쪽으로 길게 기울어 있었다.** 웰던은 여기에 희망을 걸었다. 이마가 좁은 종족과 넓은 종족이 섞여 있어서, 종 모양 두 개가 겹쳐 기울어 보이는 것은 아닐까? 그렇다면 진화가 일어나는 현장을 자료에서 잡은 셈이다. 그는 종 모양 두 개를 이리저리 겹쳐 보다가, 같은 대학의 수학자 칼 피어슨에게 자료를 가져갔다.

**모수 다섯, 방정식 다섯.** 피어슨이 알아내야 할 수는 다섯이었다. 두 무리의 평균 둘, 표준편차 둘, 그리고 섞인 비율이다. 피셔가 최대가능도를 내놓기 한참 전이었다. 그는 자료에서 적률 다섯 개를 계산해 이론의 적률과 같다고 놓았다. 이 쪽에서 평균 하나로 한 일을 다섯 번 한 것이다. 방정식 다섯 개를 줄이고 또 줄이자 $9$ 차 방정식 하나가 남았다.

$$
x^9 + 0.994x^7 + 4.354x^6 - 42.370x^5 - 37.029x^4 + 119.299x^3 + 123.241x^2 - 9.571x - 24.452 = 0
$$

기계의 도움은 없었다. 그는 적률을 두 번씩 따로 계산해 맞추어 보고, 이 방정식의 근을 한 자리씩 좁혀 갔다.

**답이 둘이다.** 근 셋을 찾았는데 하나는 허수가 나와 버렸다. 남은 두 근은 저마다 그럴듯한 답을 주었다.

![게 천 마리의 이마너비 히스토그램 위에 피어슨의 두 답을 겹쳐 그린 두 칸짜리 그림. 첫째 답은 41.5%와 58.5%로, 둘째 답은 53.3%와 46.7%로 나누는데, 두 곡선을 더한 점선은 양쪽이 거의 똑같다](./img/pearson_crabs_two_answers.png)

첫째 답은 게를 $41.5\%$ 와 $58.5\%$ 로 나누고, 둘째 답은 $53.3\%$ 와 $46.7\%$ 로 나눈다. 어느 무리가 더 많은지부터 다른데, 더하면 거의 같은 곡선이 된다. 적률 다섯 개로는 둘을 가를 수 없다. 피어슨은 쓰지 않고 남겨 둔 **여섯째 적률**을 꺼냈고, 자료에 더 가까운 첫째 답을 골랐다.

사람이 손으로 한 계산이라 흠도 있다. 논문에 인쇄된 $9$ 차 방정식을 컴퓨터로 다시 풀면 두 근은 피어슨의 값과 맞는데, 첫째 답을 준 근은 $-0.876$ 이 아니라 $-0.852$ 다. 바로잡아도 비율은 $42.4\%$ 와 $57.6\%$ 로 조금 바뀔 뿐이고, 여섯째 적률이 고르는 답도 그대로다.

**그래서 게는 두 종족이었나?** 피어슨은 여기서 멈추지 않았다. 정말 두 종족이 섞였다면 다른 부위에서도 둘로 갈라져야 한다. 그는 가장 반듯한 종 모양이던 다른 치수 하나를 골라 $9$ 차 방정식을 처음부터 다시 세웠다. 이번에는 **아홉 근 가운데 쓸 수 있는 것이 하나도 없었다.** 둘로 나눌 방법이 아예 없는 것이다. 그는 「상당히 놀랐지만 매우 만족스럽게도」 그렇게 되었다고 적었다. 그의 결론은 두 종족이 섞여 잡힌 것이 아니라, 한 무리의 게에서 이마라는 부위만 달라지고 있다는 것이었다.

$1894$ 년에 나온 이 논문이 적률법의 시작이다. 뒷날 같은 자료에 기울어진 분포 하나만 맞추어 본 사람도 있는데, 정규분포 둘보다는 못해도 그럭저럭 맞았다. 적률방정식은 두 무리라고 가정하면 두 무리의 답을 준다. **그 가정이 맞는지는 말해 주지 않는다.** 피어슨이 다른 부위를 하나 더 풀어 본 까닭이 그것이다.

_확인한 곳 — 게의 수와 암컷이라는 것, 잰 열한 곳, 이마너비만 기울었다는 것과 두 종족이기를 바랐다는 말은 웰던의 [$1893$ 년 논문](https://archive.org/details/philtrans02691270)(『Proceedings of the Royal Society』 $54$ 권) $318$–$324$ 쪽. 등딱지 그림은 $319$ 쪽이다 · 자료, $9$ 차 방정식, 세 근과 두 답, 두 번씩 한 계산, 웰던이 먼저 시도한 해, 여섯째 적률, 다른 치수의 아홉 근과 결론은 피어슨의 [$1894$ 년 논문](https://archive.org/details/philtrans02543681)(『Philosophical Transactions A』 $185$ 권) $85$–$90$ 쪽과 $97$–$100$ 쪽 · $1892$ 년 부활절과 아내 플로렌스는 [Encyclopedia of Mathematics 「Weldon」](https://encyclopediaofmath.org/wiki/Weldon,_Walter_Frank_Raphael) · 기계 없이 한 계산과 와이불분포 하나를 맞춘 재분석은 [맥매스터 대학교 「Karl Pearson's crab data」](https://ms.mcmaster.ca/peter/mix/demex/excrabs.html) · 적률법의 시작이라는 평가는 [Améndola·Faugère·Sturmfels(2015)](https://arxiv.org/abs/1510.04654) $3$ 절 · 피어슨의 사진은 [Commons 파일 쪽](https://commons.wikimedia.org/wiki/File:Picture_of_Karl_Pearson.jpg). 그림은 논문의 수로 다시 그렸고, 바로잡은 근과 비율은 직접 계산한 값이다_

</div>

---

## 3. 자료가 많아지면 참값으로 간다

배차 간격 $8$ 분은 틀린 답이었다. 그래도 방법 자체가 엉터리는 아니다. 자료를 계속 모으면 적률법의 답은 참값으로 간다.

적률방정식을 풀어 모수를 얻는 함수를 $h$ 라 하자. 곧 $\hat\theta_{\text{MoM}} = h(M_1', \ldots, M_p')$ 이고 $\theta = h(\mu_1'(\theta), \ldots, \mu_p'(\theta))$ 다. 감마분포에서 형상모수를 주는 $h$ 는 $h(m_1, m_2) = m_1^2/(m_2 - m_1^2)$ 이다.

<div class="thmbox" markdown>

### 정리 1. 적률법 추정량은 일치한다 { .thm }

$X_1, \ldots, X_n$ 이 i.i.d.이고 $E|X|^p < \infty$ 라 하자. $h$ 가 참 적률값 $(\mu_1', \ldots, \mu_p')$ 에서 연속이면

$$
\hat\theta_{\text{MoM}} = h(M_1', \ldots, M_p') \xrightarrow{p} \theta
$$

이다.

</div>

??? proof "증명"

    $M_k'$ 은 i.i.d.인 $X_1^k, \ldots, X_n^k$ 의 평균이고, $k \le p$ 이면 $E|X^k| < \infty$ 다. 큰수의 법칙(law of large numbers)에 의해 $k = 1, \ldots, p$ 마다 $M_k' \xrightarrow{p} \mu_k'$ 이다.

    확률수렴하는 열에 연속함수를 씌워도 수렴이 그대로 옮겨 간다(연속사상정리, continuous mapping theorem). $h$ 가 참 적률값에서 연속이므로

    $$
    h(M_1', \ldots, M_p') \xrightarrow{p} h(\mu_1', \ldots, \mu_p') = \theta
    $$

    이다. $\square$

쓰인 것은 큰수의 법칙뿐이다. 거꾸로 적률이 없으면 출발할 수도 없다. 코시분포는 평균이 없어서 $\bar X$ 가 아무 데로도 가지 않는다(6.3절 [정규가 아닐 때의 추정](../quality/heavy_tails.md)).

얼마나 빨리 가는지도 알 수 있다. $h$ 를 참값 근처에서 직선으로 바꾸어 보는 **델타 방법**(delta method)을 쓴다.

<div class="thmbox" markdown>

### 정리 2. 적률법 추정량의 점근정규성 { .thm }

$X_1, \ldots, X_n$ 이 i.i.d.이고 $E[X^{2p}] < \infty$ 이며, 실숫값 함수 $h$ 가 참 적률값에서 미분가능하다고 하자. 그 점의 기울기 벡터를 $\nabla h$ 라 하고, $(X, X^2, \ldots, X^p)$ 의 공분산행렬을 $\Sigma$ 라 하면

$$
\sqrt n\,(\hat\theta_{\text{MoM}} - \theta) \xrightarrow{d} N\!\left(0,\ \nabla h^\top\, \Sigma\, \nabla h\right)
$$

이다. 평균 하나만 맞추는 $\hat\theta = h(\bar X)$ 이면 분산은 $\{h'(\mu)\}^2\operatorname{Var}(X)$ 다.

</div>

??? proof "증명"

    $\mathbf M = (M_1', \ldots, M_p')^\top$, $\mathbf m = (\mu_1', \ldots, \mu_p')^\top$ 이라 하자. $E[X^{2p}] < \infty$ 이면 $\Sigma$ 의 원소가 모두 유한하므로, 다변량 중심극한정리(central limit theorem)에 의해 $\sqrt n(\mathbf M - \mathbf m) \xrightarrow{d} \mathbf Z$, $\mathbf Z \sim N(\mathbf 0, \Sigma)$ 이다.

    $h$ 가 $\mathbf m$ 에서 미분가능하므로

    $$
    \sqrt n\{h(\mathbf M) - h(\mathbf m)\} = \nabla h^\top \sqrt n(\mathbf M - \mathbf m) + r_n, \qquad r_n = \sqrt n\,\lVert\mathbf M - \mathbf m\rVert\,\varepsilon(\mathbf M)
    $$

    으로 쓸 수 있고, $\mathbf M \to \mathbf m$ 일 때 $\varepsilon(\mathbf M) \to 0$ 이다. $\sqrt n\lVert\mathbf M - \mathbf m\rVert$ 은 분포수렴하고 $\varepsilon(\mathbf M) \xrightarrow{p} 0$ 이므로 슬루츠키 정리에 의해 $r_n \xrightarrow{p} 0$ 이다. 따라서 극한은 $\nabla h^\top\mathbf Z$ 이고, 이것은 평균 $0$, 분산 $\nabla h^\top\Sigma\nabla h$ 인 정규분포를 따른다. $\square$

<div class="exbox" markdown>

**보기 3.** <span class="diff med" title="중간"></span> 감마분포의 형상모수. 정리 2 를 써서 $\hat\alpha = \bar X^2/M_2$ 의 점근분산을 구하시오. 표본크기가 $200$ 이고 $\alpha = 3$ 이면 표준오차는 얼마인가?

</div>

??? success "풀이"
    $\hat\alpha$ 는 자료의 단위를 바꾸어도 그대로이므로 $\beta = 1$ 로 두어도 된다. 이때 $E[X^k] = \alpha(\alpha+1)\cdots(\alpha+k-1)$ 이므로

    $$
    \operatorname{Var}(X) = \alpha, \quad
    \operatorname{Cov}(X, X^2) = 2\alpha(\alpha+1), \quad
    \operatorname{Var}(X^2) = \alpha(\alpha+1)(4\alpha+6)
    $$

    이다. $h(m_1, m_2) = m_1^2/(m_2 - m_1^2)$ 을 참 적률값 $m_1 = \alpha$, $m_2 = \alpha(\alpha+1)$ 에서 미분하면

    $$
    \frac{\partial h}{\partial m_1} = 2(\alpha+1), \qquad \frac{\partial h}{\partial m_2} = -1
    $$

    이다. 정리 2 의 분산은

    $$
    4(\alpha+1)^2\alpha - 8\alpha(\alpha+1)^2 + \alpha(\alpha+1)(4\alpha+6) = 2\alpha(\alpha+1)
    $$

    이고, 따라서 $\operatorname{Var}(\hat\alpha) \approx 2\alpha(\alpha+1)/n$ 이다. $\alpha = 3$, $n = 200$ 이면 $24/200 = 0.12$, 표준오차는 약 $0.35$ 다.

---

## 4. 최대가능도에 견주어 얼마나 잃는가

적률법도 최대가능도도 참값으로 간다. 다른 것은 가는 동안 흔들리는 정도다. 둘이 같은 자료를 놓고 겨루게 해 보자. 감마분포에서 표본 $200$ 개를 뽑아 형상모수 $\alpha$ 를 두 방법으로 추정한다. **표본크기도 척도도 그대로 두고, 바꾸는 것은 $\alpha$ 의 참값 하나다.** $\alpha$ 가 작으면 한쪽으로 심하게 기운 분포이고, 커질수록 정규분포에 가까워진다.

미리 짐작할 수 있는 식이 있다. 보기 3 에서 적률법의 점근분산이 $2\alpha(\alpha+1)/n$ 이었다. 최대가능도의 점근분산은 $\alpha/[n\{\alpha\psi'(\alpha)-1\}]$ 이다(연습문제 11). $\psi'$ 은 로그감마함수를 두 번 미분한 삼감마함수다. 두 분산의 비는

$$
\frac{\operatorname{Var}(\hat\alpha_{\text{MoM}})}{\operatorname{Var}(\hat\alpha_{\text{MLE}})} \approx 2(\alpha+1)\{\alpha\psi'(\alpha) - 1\}
$$

이고, 표본크기가 약분되어 $\alpha$ 만 남는다. 분산은 표본크기에 반비례하므로, 이 비는 **적률법이 최대가능도와 같은 정밀도를 내려면 표본이 몇 배 필요한가**로 읽으면 된다. 이 비의 역수를 **점근 상대효율**(asymptotic relative efficiency, [ARE](../../glossary.md#are))이라 한다.

```python
import numpy as np
from scipy.special import digamma, polygamma

rng = np.random.default_rng(6)
n, B = 200, 10_000

# 한글은 고정폭에서 두 칸을 차지하므로 머리글의 공백은 직접 적는다
print("형상 α   적률법 MSE   최대가능도 MSE     비   이론값")
for alpha in [0.5, 1, 3, 10, 30]:              # 바꾸는 것은 이것 하나
    x = rng.gamma(alpha, 1.0, size=(B, n))
    m = x.mean(axis=1)

    mom = m**2 / x.var(axis=1)                 # 적률법: 식 하나로 끝난다

    s = np.log(m) - np.log(x).mean(axis=1)     # 최대가능도: ln a - ψ(a) = s 를 뉴턴법으로 푼다
    mle = (3 - s + np.sqrt((s - 3)**2 + 24*s)) / (12*s)
    for _ in range(5):
        mle -= (np.log(mle) - digamma(mle) - s) / (1/mle - polygamma(1, mle))

    mse_mom, mse_mle = np.mean((mom - alpha)**2), np.mean((mle - alpha)**2)
    theory = 2*(alpha + 1)*(alpha*polygamma(1, alpha) - 1)
    print(f"{alpha:6}   {mse_mom:10.4f}   {mse_mle:14.4f}   {mse_mom/mse_mle:4.2f}   {theory:6.2f}")
```

출력:

```
형상 α   적률법 MSE   최대가능도 MSE     비   이론값
   0.5       0.0073           0.0018   4.02     4.40
     1       0.0205           0.0083   2.46     2.58
     3       0.1283           0.0879   1.46     1.48
    10       1.1969           1.0601   1.13     1.14
    30      10.1045           9.6888   1.04     1.04
```

| 형상모수 $\alpha$ | $0.5$ | $1$ | $3$ | $10$ | $30$ |
|---|---|---|---|---|---|
| 적률법에 필요한 표본(식) | $4.40$ 배 | $2.58$ 배 | $1.48$ 배 | $1.14$ 배 | $1.04$ 배 |
| 평균제곱오차의 비(모의실험) | $4.02$ | $2.46$ | $1.46$ | $1.13$ | $1.04$ |

![형상모수가 커질수록 적률법에 필요한 표본의 배수가 4.40배에서 1.04배로 내려가 최대가능도의 선에 붙는 곡선](./img/moments_vs_mle_shape.png)

기운 분포일수록 손해가 크다. $\alpha = 0.5$ 에서는 표본이 네 배 넘게 필요하고, $\alpha = 30$ 에서는 두 방법이 사실상 같다.

까닭은 두 방법이 자료에서 무엇을 보느냐에 있다. 감마분포의 가능도는 자료를 $\sum X_i$ 와 $\sum\ln X_i$ 로만 본다. 적률법은 $\ln X_i$ 대신 $X_i^2$ 을 본다. $\alpha$ 가 작으면 자료에 $0$ 에 아주 가까운 값과 유난히 큰 값이 섞이는데, 로그는 작은 값들의 차이를 살려 내지만 제곱은 큰 값 몇 개에 휘둘린다. $\alpha$ 가 크면 값들이 평균 근처에 모여 있어서 로그를 쓰나 제곱을 쓰나 얻는 것이 비슷하다.

잃는 것이 없을 때도 있다. 정규분포에서 적률법은 $\hat\mu = \bar X$, $\hat\sigma^2 = M_2$ 를 주는데 이것이 바로 최대가능도추정량이다. 지수분포(exponential distribution), 포아송분포(Poisson distribution), 베르누이분포도 그렇다. 가능도가 보는 통계량과 적률법이 맞추는 적률이 같은 경우다(연습문제 9).

---

## 5. 말이 안 되는 답은 왜 나오는가

처음의 버스로 돌아가자. 기다린 시간이 $\text{Uniform}(0, \theta)$ 를 따를 때 적률법은 $\hat\theta = 2\bar X$ 를 준다. $E[2\bar X] = \theta$ 이므로 치우침도 없다. 그런데도 $12$ 분을 기다린 사람에게 간격이 $8$ 분이라고 답했다.

이런 일이 얼마나 자주 생기는지 계산할 수 있다. 가장 큰 값이 $m$ 으로 정해지면 나머지 $n-1$ 개는 $0$ 과 $m$ 사이에서 고르게 나온다. 이들을 $m$ 으로 나눈 것을 $U_1, \ldots, U_{n-1}$ 이라 하면

$$
2\bar X < X_{(n)}
\iff \frac2n\,(m + mU_1 + \cdots + mU_{n-1}) < m
\iff U_1 + \cdots + U_{n-1} < \frac{n-2}{2}
$$

이다. $\theta$ 도 $m$ 도 사라졌으니 확률은 $n$ 만으로 정해진다.

| 표본크기 $n$ | $3$ | $5$ | $10$ | $20$ | $100$ |
|---|---|---|---|---|---|
| 추정값이 관측값보다 작을 확률 | $0.125$ | $0.201$ | $0.285$ | $0.347$ | $0.431$ |

다섯 번 기다리면 다섯에 한 번은 이런 답을 얻는다. 더 놀라운 것은 **자료를 모을수록 이 일이 잦아진다**는 점이다. $U_1 + \cdots + U_{n-1}$ 의 평균은 $(n-1)/2$ 로 경계보다 겨우 $1/2$ 크고, 표준편차는 $\sqrt{(n-1)/12}$ 로 계속 커진다. 그래서 확률은 $1/2$ 로 간다. $2\bar X$ 도 $X_{(n)}$ 도 $\theta$ 로 가지만, 최댓값은 $\theta$ 바로 아래에 바짝 붙는데 $2\bar X$ 는 그보다 훨씬 넓게 $\theta$ 의 양쪽으로 흔들리기 때문이다.

최대가능도는 이런 답을 내지 않는다. 가능도는 $\theta < X_{(n)}$ 이면 $0$ 이므로 관측값과 모순되는 $\theta$ 는 후보에도 들지 못한다. 최대가능도추정값은 가장 큰 값인 $12$ 분이고, 치우침을 고친 $\frac{n+1}{n}X_{(n)}$ 은 $14.4$ 분이다. 적률법이 버린 것이 바로 그 **가장 큰 값 하나**였다. 평균은 $12$ 를 $3$, $1$, $2$, $2$ 와 섞어 버린다.

정밀도의 차이도 여기서는 몇 배로 끝나지 않는다. 치우침이 없는 두 추정량의 분산은 $\theta^2/(3n)$ 과 $\theta^2/\{n(n+2)\}$ 이라(6.3절 [편향–분산 분해와 평균제곱오차](../quality/bias_variance.md) 연습문제 4) 비가 $(n+2)/3$ 이다. $n = 100$ 이면 $34$ 배이고, 표본을 키우면 끝없이 벌어진다.

---

## 6. 전차는 모두 몇 대인가

끝점을 맞히는 일이 한 나라의 군대가 풀어야 할 문제였던 적이 있다. 제2차 세계대전 때 연합군은 독일이 전차를 몇 대나 만드는지 알고 싶어 했다. 손에 있는 것은 노획한 전차의 부품에 찍힌 **일련번호** 몇 개였다.

연속한 정수 $N$ 개가 번호로 매겨져 있고, 그중 $k$ 개를 비복원으로 뽑아 보았다고 하자. 첫 번호가 몇 번인지는 모른다. 평균을 맞추어 보아야 소용이 없다. 첫 번호를 모르면 번호의 평균이 $N$ 을 말해 주지 않기 때문이다. 대신 **번호 사이의 간격**을 맞춘다.

뽑은 번호 $k$ 개는 나머지 $N-k$ 개를 $k+1$ 구간으로 가른다. 맨 앞, 이웃한 번호 사이 $k-1$ 곳, 맨 뒤다. 어느 구간도 특별하지 않으므로 한 구간에 빠진 번호의 개수는 평균 $\frac{N-k}{k+1}$ 이다. 사이 구간 $k-1$ 곳은 첫 번호를 몰라도 셀 수 있다. 그 평균 $\bar G$ 를 이론값과 같다고 놓으면

$$
\bar G = \frac{N-k}{k+1}
\quad\Longrightarrow\quad
\hat N = (k+1)\bar G + k
$$

이다.

<div class="thmbox" markdown>

### 정리 3. 간격 추정량은 불편이다 { .thm }

연속한 정수 $N$ 개에서 비복원으로 $k \ge 2$ 개를 뽑고, 이웃한 번호 사이에 빠진 개수 $k-1$ 개의 평균을 $\bar G$ 라 하면

$$
E\bigl[(k+1)\bar G + k\bigr] = N
$$

이다. 이 추정량은 첫 번호를 몰라도 계산할 수 있다.

</div>

??? proof "증명"

    구간마다 빠진 개수를 차례로 $G_0, G_1, \ldots, G_k$ 라 하자. 모두 더하면 $G_0 + \cdots + G_k = N-k$ 다.

    번호 $k$ 개를 고르는 일은 합이 $N-k$ 인 음이 아닌 정수의 순서쌍 $(G_0, \ldots, G_k)$ 를 고르는 일과 일대일로 대응하고, 모든 조합이 똑같은 확률로 나온다. 순서쌍의 자리를 서로 바꾸어도 확률이 그대로이므로 $G_0, \ldots, G_k$ 의 기댓값은 모두 같다. 합의 기댓값이 $N-k$ 이니 $E[G_j] = \frac{N-k}{k+1}$ 이다.

    $\bar G$ 는 이 가운데 $G_1, \ldots, G_{k-1}$ 의 평균이므로 $E[\bar G] = \frac{N-k}{k+1}$ 이고

    $$
    E\bigl[(k+1)\bar G + k\bigr] = (N-k) + k = N
    $$

    이다. $\square$

<div class="exbox" markdown>

**보기 4.** <span class="diff easy" title="쉬움"></span> 노획한 전차 다섯 대의 일련번호가 $369, 373, 385, 387, 399$ 였다. 이 생산 그룹은 모두 몇 대라고 추정되는가?

</div>

??? success "풀이"
    사이에 빠진 개수는 $3, 11, 1, 11$ 이고 평균은 $26/4 = 6.5$ 다. $k = 5$ 이므로

    $$
    \hat N = 6 \times 6.5 + 5 = 44
    $$

    곧 $44$ 대다. 이번에는 답이 말이 되는지도 확인한다. 번호 $44$ 개가 $369$ 부터 $399$ 까지를 모두 담으려면 첫 번호가 $356$ 과 $369$ 사이면 된다. 모순이 없다.

번호가 $1$ 부터 시작한다는 것을 알면 맨 앞 구간도 셀 수 있다. 가장 큰 번호를 $M$ 이라 하면 앞의 $k$ 구간에 빠진 개수는 모두 $M-k$ 이고, 그 평균 $\frac{M-k}{k}$ 를 같은 방정식에 넣어 정리하면

$$
\hat N = (k+1)\,\frac{M-k}{k} + k = M + \frac Mk - 1
$$

이 된다. **가장 큰 번호 하나만 쓰는 식**이다. 버스에서 평균이 놓쳤던 그 정보를, 이번에는 맞출 양을 잘 골라서 적률법으로 얻었다. 같은 불편추정량(unbiased estimator)이지만 훨씬 덜 흔들린다. $N = 44$, $k = 5$ 에서 표준편차가 간격 추정량은 $11.2$, 이 추정량은 $7.1$ 이다(연습문제 13).

<div class="storybox" markdown id="storybox-2">

**그림으로 보는 통계학 2.** 전차를 세지 않고 전차 수를 센 사람들

<figure markdown>
  ![들판에 모아 놓은 노획 전차 더미. 앞쪽 포탑에 425, 뒤쪽에 898 이라는 큰 숫자가 칠해져 있다](./img/ea__panther1944.png){ width=560 }
  <figcaption markdown>$1944$ 년 여름 노르망디, 연합군이 노획해 한곳에 모아 둔 독일 전차들. 포탑에 칠해진 $425$·$898$ 은 부대에서 붙인 표시이고, 셈에 쓰인 것은 차대·변속기·바퀴 같은 **부품에 찍힌 제조 일련번호**다. *(Archives Normandie, Wikimedia Commons, PD)*</figcaption>
</figure>

포탑에 큼직하게 칠한 숫자는 셈에 아무 쓸모가 없다. 부대에서 붙인 것이라 차례로 매긴 번호가 아니다. 연합군의 통계학자들이 기댄 것은 독일 공장이 차대와 변속기, 엔진, 바퀴에 꼼꼼하게 차례로 찍어 넣은 제조 일련번호였다. 부서진 전차에서 그 번호를 적어 오면, 그것이 곧 연속한 정수에서 뽑은 표본이 되었다.

첩보를 모아 내린 추정은 **월 $1{,}400$ 대 가량**이었다. 같은 기간을 일련번호로 추정한 값은 **월 $246$ 대**였다. 전쟁이 끝나고 독일 군수부의 생산 기록이 나왔다. 실제는 **월 $245$ 대**였다. 첩보는 다섯 배 넘게 빗나갔고, 번호 몇 개로 한 셈은 한 대 차이였다.

바퀴로도 따로 세어 보았다. 전차 두 대의 바퀴 $64$ 개에 찍힌 번호에서 거푸집이 몇 개인지 추정하고, 거푸집 하나가 한 달에 바퀴를 몇 개나 찍어 내는지 영국의 제조업자에게 물었다. 그렇게 얻은 값은 월 $270$ 대였다. 같은 방법을 V-$2$ 로켓에도 썼다. **번호가 차례로 찍혀 있기만 하면 그것이 전차일 필요는 없었다.**

_확인한 곳 — 부품의 일련번호, 첩보의 월 $1{,}400$ 대와 일련번호의 월 $246$ 대, 전후 기록의 월 $245$ 대($1940$ 년 $6$ 월–$1942$ 년 $9$ 월), 바퀴 $64$ 개에서 얻은 월 $270$ 대, V-$2$ 로켓은 모두 [Wikipedia 「German tank problem」](https://en.wikipedia.org/wiki/German_tank_problem) · 사진은 [Commons 파일 쪽](https://commons.wikimedia.org/wiki/File:Panther_tanks_Normandy_P013441.jpg)_

</div>

---

## 7. 식이 모수보다 많을 때

지금까지는 모수의 개수만큼만 적률을 골랐다. 그런데 고를 수 있는 식이 더 많을 때가 있다. 지수분포는 모수가 하나인데 $E[X] = 1/\lambda$ 도, $\operatorname{Var}(X) = 1/\lambda^2$ 도 맞출 수 있다. 어느 것을 쓰느냐에 따라 답이 다르고(연습문제 6), 둘을 한꺼번에 만족시키는 $\lambda$ 는 대개 없다. 피어슨은 남는 적률을 두 답 가운데 하나를 고르는 데 썼다. 남는 식을 처음부터 추정에 넣는 방법도 있다.

<div class="defn" markdown>

### 정의 3. 일반화 적률법 { .dfn }

모수 $\theta$ 가 $p$ 개의 성분을 갖고, 참값 $\theta_0$ 에서 $E[g(X, \theta_0)] = \mathbf 0$ 인 식 $r \ge p$ 개를 $r$ 차원 함수 $g$ 로 묶었다고 하자. $\bar g_n(\theta) = \frac1n\sum_i g(X_i, \theta)$ 라 할 때, **일반화 적률법**(generalized method of moments, GMM) 추정량은 양의 정부호 행렬 $W$ 를 가중치로 하여

$$
\hat\theta_{\text{GMM}} = \arg\min_\theta\ \bar g_n(\theta)^\top\, W\, \bar g_n(\theta)
$$

로 정한다. $r = p$ 이고 $\bar g_n(\theta) = \mathbf 0$ 이 풀리면 $W$ 와 상관없이 적률법과 같다.

</div>

모든 식을 정확히 $0$ 으로 만들 수 없으니, 어긋난 정도를 하나로 합쳐 가장 작게 만드는 것이다. 가중치는 정밀한 식에 크게, 많이 흔들리는 식에 작게 준다. 참값에서 $g(X, \theta_0)$ 의 공분산행렬을 $S$ 라 하면 $W = S^{-1}$ 이 추정량의 점근분산을 가장 작게 만든다. $S$ 는 모르는 참값에 달려 있으므로, 먼저 $W$ 를 단위행렬로 두고 $\theta$ 를 추정한 다음 그 값으로 $S$ 를 추정해 한 번 더 푼다. 이것을 2단계 GMM이라 한다.

남는 식은 모형을 검사하는 데도 쓴다. 식 $r$ 개가 모두 옳다면 최솟값이 작아야 한다. $H_0$: 「모든 식이 옳다」 아래에서

$$
J = n\,\bar g_n(\hat\theta)^\top\, \hat S^{-1}\, \bar g_n(\hat\theta) \xrightarrow{d} \chi^2_{r-p}
$$

이고, $J$ 가 크면 식들이 서로 맞지 않는다는 뜻이다. 한센의 **$J$ 검정**이라 한다. 자유도 $r-p$ 는 남는 식의 개수다. 어느 식이 틀렸는지는 알려 주지 않고, 모든 식이 같은 쪽으로 틀렸으면 잡아내지 못한다.

GMM은 자료의 분포를 다 적을 수 없는 경제학과 금융에서 많이 쓴다. 이론이 「이 양의 평균은 $0$ 이다」까지만 말해 줄 때 그것만으로 추정할 수 있기 때문이다. [도구변수](../../ch13/causation/instrumental_variables.md)를 쓰는 회귀도 이 틀에 들어간다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
처음 앞면이 나올 때까지 동전을 던진 횟수가 $2, 1, 4, 1, 2$ 였다. 횟수는 $P(X = x) = (1-p)^{x-1}p$ 인 기하분포를 따르고 $E[X] = 1/p$ 다. (a) 적률법으로 $p$ 를 추정하시오. (b) 최대가능도추정량을 구해 견주시오.

</div>

??? success "풀이"
    (a) $1/\hat p = \bar X = 10/5 = 2$ 이므로 $\hat p = 0.5$ 다.

    (b) $T = \sum x_i$ 라 하면 $\ell(p) = (T-n)\ln(1-p) + n\ln p$ 이고, $\ell'(p) = -\frac{T-n}{1-p} + \frac np = 0$ 을 풀면 $\hat p = n/T = 1/\bar X$ 다. 적률법과 같은 식이고 값도 $0.5$ 다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
기다린 시간이 $\text{Uniform}(a, b)$ 를 따른다고 하자. 평균은 $(a+b)/2$, 분산은 $(b-a)^2/12$ 다. (a) 적률법 추정량을 구하시오. (b) 처음의 버스 자료 $3, 1, 2, 2, 12$ 에 넣고 답이 말이 되는지 살피시오.

</div>

??? success "풀이"
    (a) $a + b = 2\bar X$, $b - a = \sqrt{12M_2}$ 이므로 $\hat a = \bar X - \sqrt{3M_2}$, $\hat b = \bar X + \sqrt{3M_2}$ 다.

    (b) $\bar X = 4$, $M_2 = (1+9+4+4+64)/5 = 16.4$ 이므로 $\sqrt{3M_2} \approx 7.01$ 이고 $\hat a \approx -3.01$, $\hat b \approx 11.01$ 이다. 기다린 시간이 음수일 수 있다고 하면서, 실제로 본 $12$ 분은 구간 밖에 둔다. 양쪽 끝이 모두 말이 안 된다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
보험 청구액 열 건이 $2.1, 0.8, 3.5, 1.2, 5.7, 0.4, 2.8, 1.9, 4.3, 0.6$ (백만 원)이었다. 감마분포를 가정하고 형상과 척도를 적률법으로 추정하시오. 최대가능도추정값은 형상 $1.78$, 척도 $1.31$ 이다. 두 방법이 추정하는 **평균 청구액**은 어떻게 다른가?

</div>

??? success "풀이"
    $\bar X = 2.33$, $M_2 = 8.169 - 2.33^2 \approx 2.740$ 이므로

    $$
    \hat\alpha = \frac{2.33^2}{2.740} \approx 1.98, \qquad \hat\beta = \frac{2.740}{2.33} \approx 1.18
    $$

    이다. 형상과 척도는 두 방법이 다르지만 평균 $\hat\alpha\hat\beta$ 는 둘 다 $2.33$ 이다. 감마분포의 최대가능도에서도 척도에 대한 점수방정식이 $\hat\alpha\hat\beta = \bar X$ 이기 때문이다. 두 방법은 평균에서는 일치하고 **모양을 정하는 데서** 갈린다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
보기 2 의 추정량은 $M_2 < \bar X(1-\bar X)$ 여야 양수가 된다. (a) 관측값이 모두 $0$ 과 $1$ 사이에 있으면 이 조건이 언제나 성립함을 보이시오. (b) $M_2$ 대신 $n-1$ 로 나눈 $S^2$ 을 쓰면 깨질 수 있음을 자료 $0.01, 0.99$ 로 보이시오.

</div>

??? success "풀이"
    (a) $0 < X_i < 1$ 이면 $X_i^2 < X_i$ 이므로 $M_2 = \frac1n\sum X_i^2 - \bar X^2 < \bar X - \bar X^2$ 이다.

    (b) $\bar X = 0.5$, $\bar X(1-\bar X) = 0.25$ 이고 $M_2 = 0.49^2 = 0.2401$ 이라 조건이 성립한다. 그러나 $S^2 = 2M_2 = 0.4802$ 는 $0.25$ 를 넘고, 이것을 넣으면 $\hat s = 0.25/0.4802 - 1 < 0$ 이 되어 $a$, $b$ 가 음수로 나온다. 적률방정식은 모수가 양수여야 한다는 것을 모른다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
$\ln X \sim N(\mu, \sigma^2)$ 이면 $X$ 는 로그정규분포를 따르고 $E[X] = e^{\mu+\sigma^2/2}$, $\operatorname{Var}(X) = (e^{\sigma^2}-1)e^{2\mu+\sigma^2}$ 이다. (a) $X$ 의 평균과 분산을 맞추어 $\mu$, $\sigma^2$ 을 추정하시오. (b) $\ln X$ 의 평균과 분산을 맞추면 어떻게 되는가? 어느 쪽이 나은가?

</div>

??? success "풀이"
    (a) $\operatorname{Var}(X)/(E[X])^2 = e^{\sigma^2}-1$ 이므로

    $$
    \hat\sigma^2 = \ln\!\left(1 + \frac{M_2}{\bar X^2}\right), \qquad \hat\mu = \ln\bar X - \frac{\hat\sigma^2}{2}
    $$

    이다.

    (b) $Y_i = \ln X_i$ 는 정규분포를 따르므로 $\hat\mu = \bar Y$, $\hat\sigma^2 = \frac1n\sum(Y_i-\bar Y)^2$ 이고, 이것이 최대가능도추정량이다. (a)는 $X_i^2$ 을 쓰므로 큰 값 몇 개에 휘둘린다. (b)가 낫다. 같은 적률법이라도 **무엇의 적률을 맞추느냐**가 정밀도를 가른다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
지수분포의 $\lambda$ 를 세 가지 적률로 추정한다. $E[X] = 1/\lambda$ 에서 $\hat\lambda_1 = 1/\bar X$, $E[X^2] = 2/\lambda^2$ 에서 $\hat\lambda_2 = \sqrt{2/M_2'}$, $\operatorname{Var}(X) = 1/\lambda^2$ 에서 $\hat\lambda_3 = 1/\sqrt{M_2}$ 다. 델타 방법으로 세 점근분산을 구해 견주시오. $E[X^k] = k!/\lambda^k$ 이고, $M_2$ 의 점근분산은 $(\mu_4 - \mu_2^2)/n$, $\mu_4 = 9/\lambda^4$ 임을 써도 된다.

</div>

??? success "풀이"
    - $\hat\lambda_1$: $h(m) = 1/m$ 이고 $h'(1/\lambda) = -\lambda^2$, $\operatorname{Var}(X) = 1/\lambda^2$ 이므로 $\lambda^4 \cdot \lambda^{-2}/n = \lambda^2/n$ 이다.
    - $\hat\lambda_2$: $h(m) = \sqrt{2/m}$ 이고 $h'(2/\lambda^2) = -\lambda^3/4$ 다. $\operatorname{Var}(X^2) = (24-4)/\lambda^4$ 이므로 $\frac{\lambda^6}{16}\cdot\frac{20}{\lambda^4 n} = 1.25\,\lambda^2/n$ 이다.
    - $\hat\lambda_3$: $h(v) = v^{-1/2}$ 이고 $h'(1/\lambda^2) = -\lambda^3/2$ 다. $M_2$ 의 점근분산이 $8/(\lambda^4 n)$ 이므로 $\frac{\lambda^6}{4}\cdot\frac{8}{\lambda^4 n} = 2\lambda^2/n$ 이다.

    셋 다 참값으로 가지만 $\hat\lambda_3$ 은 $\hat\lambda_1$ 보다 표본이 두 배 필요하다. 가장 낮은 차수를 쓴 $\hat\lambda_1$ 이 최대가능도추정량이고 가장 정밀하다. 맞출 적률은 되도록 낮은 차수에서 고른다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
버스를 세 번 기다렸다. $\text{Uniform}(0, \theta)$ 에서 $2\bar X$ 가 가장 오래 기다린 시간보다 작을 확률이 $1/8$ 임을 보이시오. 두 번만 기다렸다면 어떤가?

</div>

??? success "풀이"
    5절의 식에 $n = 3$ 을 넣으면 조건은 $U_1 + U_2 < 1/2$ 이다. $U_1$, $U_2$ 는 서로 독립이고 $0$ 과 $1$ 사이에서 고르므로, 확률은 단위 정사각형에서 $u_1 + u_2 < 1/2$ 인 삼각형의 넓이 $\frac12\cdot\frac12\cdot\frac12 = \frac18$ 이다.

    $n = 2$ 이면 조건이 $U_1 < 0$ 이라 확률이 $0$ 이다. $2\bar X = X_1 + X_2$ 는 둘 중 큰 값보다 작을 수 없다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
어느 도시에서 본 택시 네 대의 번호가 $7, 28, 53, 82$ 였다. (a) 첫 번호를 모른다고 보고 간격 추정량을 구하시오. (b) 번호가 $1$ 부터 매겨졌다고 보고 추정하시오. (c) 어느 쪽을 쓰겠는가?

</div>

??? success "풀이"
    (a) 사이에 빠진 개수는 $20, 24, 28$, 평균은 $24$ 다. $\hat N = 5 \times 24 + 4 = 124$ 대다.

    (b) $\hat N = 82 + 82/4 - 1 = 101.5$, 약 $102$ 대다.

    (c) 가장 작은 번호가 $7$ 이니 번호가 $1$ 근처에서 시작한다고 볼 만하고, 택시 번호를 $1$ 부터 매기는 것도 자연스럽다. 그렇다면 (b)가 낫다. $N = 100$, $k = 4$ 일 때 표준편차가 (a)는 $32.8$, (b)는 $20.1$ 이다. 첫 번호를 안다는 정보를 쓰지 않으면 그만큼 손해다. 번호가 보기 4 처럼 $369$ 부터 나오면 $1$ 부터 매겼다고 볼 근거가 없으므로 (a)를 쓴다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
밀도가 $f(x; \eta) = h(x)\exp\{\eta\,T(x) - A(\eta)\}$ 꼴이면 $E_\eta[T(X)] = A'(\eta)$ 가 성립한다. (a) 최대가능도추정량이 $\frac1n\sum T(X_i) = E_\eta[T(X)]$ 의 해임을 보이시오. (b) 이것으로 지수분포에서는 두 방법이 같고, 척도가 $1$ 인 감마분포의 형상모수에서는 다른 까닭을 설명하시오.

</div>

??? success "풀이"
    (a) $\ell(\eta) = \eta\sum T(X_i) - nA(\eta) + \text{상수}$ 이므로 $\ell'(\eta) = \sum T(X_i) - nA'(\eta) = 0$ 이다. $A'(\eta) = E_\eta[T(X)]$ 를 넣으면 원하는 식이 된다. 곧 최대가능도는 **$T(X)$ 의 적률을 맞추는 적률법**이다.

    (b) 지수분포는 $\lambda e^{-\lambda x} = \exp\{-\lambda x + \ln\lambda\}$ 이므로 $T(x) = x$ 다. 최대가능도가 맞추는 것이 바로 평균이라 적률법과 같다. 척도가 $1$ 인 감마분포는 $\frac{1}{\Gamma(\alpha)}x^{\alpha-1}e^{-x}$ 이므로 $T(x) = \ln x$ 다. 최대가능도는 $\ln X$ 의 평균을 맞추고, 적률법은 $X$ 의 평균을 맞추어 $\hat\alpha = \bar X$ 를 준다. 보는 것이 다르니 답도 다르다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff med" title="중간"></span>
같은 물건의 무게 $\theta$ 를 두 저울로 $100$ 번씩 쟀다. 저울 A의 평균은 $10.2$, 저울 B의 평균은 $11.4$ 이고, 한 번 잴 때의 분산은 각각 $4$ 와 $16$ 으로 알려져 있다. 두 저울의 오차는 서로 독립이다. 식 $E[X-\theta] = 0$, $E[Y-\theta] = 0$ 이 둘이고 모수는 하나다. (a) $W = S^{-1}$ 인 GMM 추정값을 구하시오. (b) $J$ 를 계산하고, $\chi^2_1$ 의 상위 $5\%$ 임계값 $3.84$ 와 견주어 해석하시오.

</div>

??? success "풀이"
    (a) $S$ 는 대각원소가 $4$, $16$ 인 대각행렬이다. 최소화할 것은

    $$
    \frac{(10.2-\theta)^2}{4} + \frac{(11.4-\theta)^2}{16}
    $$

    이고, 미분해 $0$ 으로 놓으면 분산의 역수를 가중치로 한 평균이 나온다.

    $$
    \hat\theta = \frac{10.2/4 + 11.4/16}{1/4 + 1/16} = \frac{3.2625}{0.3125} = 10.44
    $$

    정밀한 저울 A 쪽으로 가까이 간다.

    (b) $J = 100\left(\dfrac{0.24^2}{4} + \dfrac{0.96^2}{16}\right) = 100\,(0.0144 + 0.0576) = 7.2$ 다. $3.84$ 보다 크므로 두 식이 함께 옳다는 가설을 기각한다. 적어도 한 저울이 치우쳐 있다는 뜻이지만 **어느 저울인지는 알 수 없다.** 이때 $J$ 는 두 평균을 비교하는 $z$ 통계량의 제곱과 같다. $z = 1.2/\sqrt{4/100 + 16/100} \approx 2.683$ 이고 $z^2 = 7.2$ 다.

---

<div class="drillbox" markdown>

**연습문제 11.** <span class="diff hard" title="어려움"></span>
감마분포에서 최대가능도추정량 $\hat\alpha$ 의 점근분산이 $\dfrac{\alpha}{n\{\alpha\psi'(\alpha)-1\}}$ 임을 보이고, $\alpha = 1$ 에서 적률법의 점근분산과 견주시오. $\psi$ 는 $\ln\Gamma$ 의 도함수이고 $\psi'(1) = \pi^2/6$ 이다. 최대가능도추정량의 점근 공분산행렬이 피셔 정보행렬의 역행렬이라는 사실을 써도 된다(7.2절 [피셔 정보량](../../ch07/theory/fisher_information.md)).

</div>

??? success "풀이"
    관측값 하나의 로그가능도는 $\ell = (\alpha-1)\ln x - x/\beta - \alpha\ln\beta - \ln\Gamma(\alpha)$ 다. 두 번 미분하면

    $$
    \frac{\partial^2\ell}{\partial\alpha^2} = -\psi'(\alpha), \quad
    \frac{\partial^2\ell}{\partial\alpha\,\partial\beta} = -\frac1\beta, \quad
    \frac{\partial^2\ell}{\partial\beta^2} = -\frac{2x}{\beta^3} + \frac{\alpha}{\beta^2}
    $$

    이고, $E[X] = \alpha\beta$ 를 써서 부호를 바꾼 기댓값을 모으면

    $$
    I_1 = \begin{pmatrix}\psi'(\alpha) & 1/\beta\\ 1/\beta & \alpha/\beta^2\end{pmatrix}, \qquad
    (I_1^{-1})_{11} = \frac{\alpha/\beta^2}{\{\alpha\psi'(\alpha)-1\}/\beta^2} = \frac{\alpha}{\alpha\psi'(\alpha)-1}
    $$

    이다. $n$ 으로 나누면 원하는 식이다.

    $\alpha = 1$ 이면 $1/(\pi^2/6 - 1) \approx 1.551$ 이고, 적률법은 보기 3 에서 $2\alpha(\alpha+1) = 4$ 다. 비는 $4/1.551 \approx 2.58$ 로 4절의 표와 같다.

---

<div class="drillbox" markdown>

**연습문제 12.** <span class="diff hard" title="어려움"></span>
큰 청구액은 밀도가 $\alpha x^{-(\alpha+1)}$ ($x \ge 1$) 인 파레토분포로 자주 나타낸다. $\alpha > 1$ 이면 $E[X] = \frac{\alpha}{\alpha-1}$, $\alpha > 2$ 이면 $\operatorname{Var}(X) = \frac{\alpha}{(\alpha-1)^2(\alpha-2)}$ 다. (a) 적률법과 최대가능도의 추정량을 구하시오. (b) $\alpha > 2$ 에서 점근분산의 비를 구하고, $\alpha = 3$ 과 $\alpha \downarrow 2$ 에서 살피시오. (c) $\alpha \le 2$ 이면 적률법은 어떻게 되는가?

</div>

??? success "풀이"
    (a) $\bar X = \frac{\alpha}{\alpha-1}$ 을 풀면 $\hat\alpha_{\text{MoM}} = \frac{\bar X}{\bar X-1}$ 이다. $\ell(\alpha) = n\ln\alpha - (\alpha+1)\sum\ln X_i$ 를 미분하면 $\hat\alpha_{\text{MLE}} = n/\sum\ln X_i$ 다.

    (b) $h(m) = \frac{m}{m-1}$ 이면 $h'(m) = -\frac{1}{(m-1)^2}$ 이고 참값 $m = \frac{\alpha}{\alpha-1}$ 에서 $-(\alpha-1)^2$ 이다. 정리 2 에서 적률법의 점근분산은

    $$
    \frac{(\alpha-1)^4}{n}\cdot\frac{\alpha}{(\alpha-1)^2(\alpha-2)} = \frac{\alpha(\alpha-1)^2}{n(\alpha-2)}
    $$

    이다. 최대가능도는 관측값 하나의 정보량이 $1/\alpha^2$ 이므로 $\alpha^2/n$ 이다. 비는 $\dfrac{(\alpha-1)^2}{\alpha(\alpha-2)}$ 로, $\alpha = 3$ 이면 $4/3 \approx 1.33$ 배이고 $\alpha \downarrow 2$ 이면 끝없이 커진다.

    (c) $1 < \alpha \le 2$ 이면 평균은 있으므로 정리 1 에 따라 참값으로 가기는 한다. 그러나 분산이 무한이라 정리 2 를 쓸 수 없고 표준오차를 구할 길이 없다. $\alpha \le 1$ 이면 평균도 없어서 맞출 것이 없다. $\ln X_i$ 는 어느 경우에나 지수분포를 따르므로 최대가능도는 끄떡없다.

---

<div class="drillbox" markdown>

**연습문제 13.** <span class="diff hard" title="어려움"></span>
$1$ 부터 $N$ 까지에서 비복원으로 뽑은 $k$ 개를 크기순으로 $X_{(1)} < \cdots < X_{(k)}$ 라 하면, $i \le j$ 일 때

$$
\operatorname{Cov}(X_{(i)}, X_{(j)}) = \frac{i\,(k+1-j)\,(N+1)(N-k)}{(k+1)^2(k+2)}
$$

임이 알려져 있다. 6절의 두 추정량 $\hat N_1 = (k+1)\bar G + k$ 와 $\hat N_2 = X_{(k)} + X_{(k)}/k - 1$ 의 분산을 구하고, 비를 $k$ 의 식으로 나타내시오.

</div>

??? success "풀이"
    $c = \dfrac{(N+1)(N-k)}{(k+1)^2(k+2)}$ 라 두자.

    **최댓값 쪽.** $\operatorname{Var}(X_{(k)}) = kc$ 이고 $\hat N_2 = \frac{k+1}{k}X_{(k)} - 1$ 이므로

    $$
    \operatorname{Var}(\hat N_2) = \frac{(k+1)^2}{k^2}\,kc = \frac{(N+1)(N-k)}{k(k+2)}
    $$

    이다.

    **간격 쪽.** 사이 구간에 빠진 개수의 합은 $X_{(k)} - X_{(1)} - (k-1)$ 이므로 $\bar G = \frac{X_{(k)}-X_{(1)}}{k-1} - 1$ 이다. $\operatorname{Var}(X_{(1)}) = kc$, $\operatorname{Cov}(X_{(1)}, X_{(k)}) = c$ 이므로 $\operatorname{Var}(X_{(k)}-X_{(1)}) = 2(k-1)c$ 이고

    $$
    \operatorname{Var}(\hat N_1) = \frac{(k+1)^2}{(k-1)^2}\cdot 2(k-1)c = \frac{2(N+1)(N-k)}{(k-1)(k+2)}
    $$

    이다. 비는 $\operatorname{Var}(\hat N_1)/\operatorname{Var}(\hat N_2) = \dfrac{2k}{k-1}$ 로 언제나 $2$ 보다 크다. $N = 44$, $k = 5$ 이면 분산이 $125.4$ 와 $50.1$, 표준편차가 $11.2$ 와 $7.1$ 이다. 첫 번호를 아는 것만으로 분산이 절반 아래로 내려간다.

---

## 정리하며

**같다고 놓기만 해도 되는가?** 된다. 큰수의 법칙 덕분에 표본의 적률이 이론의 적률로 가므로, 풀어서 얻은 모수도 참값으로 간다. 다만 그 답이 자료와 맞는지는 따로 확인해야 한다. 적률법은 맞춘 적률 말고는 자료를 보지 않는다. 버스를 $12$ 분 기다린 날이 있어도 평균이 $4$ 분이면 배차 간격이 $8$ 분이라고 답한다. 다섯 번 기다려 이런 답을 얻을 확률이 $20\%$ 이고, 자료를 모아도 줄지 않는다.

**최대가능도에 견주어 무엇을 잃는가?** 맞춘 적률에 담기지 않은 정보를 잃는다. 얼마나 잃는지는 분포가 정한다.

| | 적률법에 필요한 표본 | 적률법이 놓치는 것 |
|---|---|---|
| 정규분포, 지수분포 | $1$ 배 | 없다 |
| 감마분포의 형상모수, $\alpha = 30$ | $1.04$ 배 | 거의 없다 |
| 감마분포의 형상모수, $\alpha = 1$ | $2.58$ 배 | $\ln X$ 의 평균 |
| 균등분포의 끝점 | 표본이 클수록 끝없이 커진다 | 가장 큰 값 |

그래도 적률법을 쓸 자리는 많다. 식 몇 줄로 답이 나오므로 최대가능도를 컴퓨터로 찾을 때 출발값으로 알맞고, 분포를 다 적을 수 없을 때는 평균에 대한 식만으로도 추정할 수 있다. 전차의 수를 센 사람들처럼 맞출 양을 잘 고르면 쉬운 방법으로도 거의 정확한 답을 얻는다.

다음 쪽 **[베이즈 추정](../bayesian/bayesian_estimation.md)** ★ 으로 넘어간다. 적률법과 최대가능도는 자료만 보고 답을 낸다. 베이즈 추정은 자료를 보기 전에 알고 있던 것도 함께 넣는다.
