# 선형회귀의 등분산성 확인

광고비로 판매량을 예측하는 모형을 만들었다. 그런데 예측이 빗나가는 폭이 시장마다 다르다. TV 광고비가 적은 시장에서는 크게 빗나가고, 많은 시장에서는 조금 빗나간다.

**빗나가는 폭이 고르지 않으면 회귀 결과에서 무엇이 틀리는가?** 계수가 틀릴까, 그 옆에 적힌 표준오차가 틀릴까, 둘 다 틀릴까. 1절에서 참값을 아는 자료로 답을 확인한다. 2~5절에서는 광고 자료의 폭이 정말 고르지 않은지 그림과 검정으로 알아보고, 6·7절에서 두 가지 방법으로 고친다.

선형회귀(linear regression)의 핵심 가정 가운데 하나인 등분산성(homoscedasticity)은 오차의 분산이 설명변수(explanatory variable)의 모든 수준에서 일정하다는 조건을 말한다. 이 가정이 위배되어 오차의 분산이 일정하지 않으면 — 이것을 이분산(heteroscedasticity)이라 한다 — 추정이 비효율적이 되고 표준오차가 편향되며 가설검정을 믿을 수 없게 된다.

---

## 1. 등분산성의 이해

<div class="defn" markdown>

### 정의 1. 등분산성 { .dfn }
**등분산성**(homoscedasticity)은 오차의 분산이 설명변수의 모든 수준에서 같다는 뜻이다. 다시 말해 설명변수의 값이 무엇이든 오차의 산포가 같아야 한다.

형식적으로

$$
\text{Var}(\varepsilon_i \mid X_i) = \sigma^2 \quad \text{(모든 } i \text{에 대해)}
$$

반대 상황인 **이분산**(heteroscedasticity)은 오차의 분산이 설명변수의 수준에 따라 체계적으로 변할 때 나타난다.

$$
\text{Var}(\varepsilon_i \mid X_i) = \sigma_i^2 \quad \text{(상수가 아님)}
$$

**왜 중요한가.**
등분산성이 위배되면

- **표준오차:** 계수의 표준오차가 편향되어 신뢰구간과 가설검정이 틀리게 된다.
- **모형의 효율성:** 최소제곱([OLS](../../glossary.md#ols)) 추정량은 여전히 불편이지만 더 이상 효율적이지 않으므로 더 정밀한 추정량이 존재할 수 있다. 구체적으로 가우스–마르코프 정리(Gauss–Markov theorem)의 의미에서 OLS는 더 이상 최량선형불편추정량(best linear unbiased estimator, BLUE)이 아니다.

</div>

### 위배하면 무엇이 망가지는가

처음 물음부터 풀어 보자. 이분산이 추론을 어떻게 무너뜨리는지는 수로 보는 것이 빠르다. 위에 적은 두 결과에 하나를 더 보태면, t 통계량과 F 통계량이 지나치게 크거나 작아져 **오도하는 p 값**을 낳는다.

![등분산과 이분산의 잔차그림, 그리고 세 가지 표준오차의 비교](./img/homoscedasticity_se.png)

왼쪽 두 칸이 진단의 출발점이다. 두 자료 모두 참 모형은 $y = 3 + 2x + \varepsilon$ 이고 $n = 100$, $x \in [1, 10]$ 으로 같다. 다른 것은 오차의 크기가 $x$ 에 어떻게 의존하느냐뿐이다. 왼쪽은 $\sigma$ 가 일정해 $\pm 2\sigma$ 띠(붉은 점선)가 수평으로 뻗고, 가운데는 $\sigma_i = 0.3 + 0.22x_i^2$ 로 커져 띠가 나팔처럼 벌어진다. 두 그림의 평균 분산은 같게 맞추었으므로 점의 총 산포는 비슷하다. 달라진 것은 **산포가 어디에 몰려 있는가**뿐인데, 그 차이만으로 추론이 무너진다.

오른쪽 막대가 그 무너짐을 잰 것이다. 이분산 자료로 4000번 회귀를 반복했다. 먼저 계수 자체는 멀쩡하다. $\hat{\beta}_1$ 의 평균이 $1.992$ 로 참값 $2$ 를 맞힌다. 그런데 $\hat{\beta}_1$ 이 실제로 흔들린 폭은 $0.500$ 인 반면, OLS 가 매번 출력표에 찍어 준 표준오차는 평균 $0.402$ 로 **약 20% 작다.** 등분산 자료로 같은 실험을 하면 실제 $0.403$, 보고된 $0.405$ 로 둘이 포개진다. 곧 OLS 의 표준오차 공식이 틀리는 것은 이분산일 때뿐이고, 여기서는 실제보다 작게 나와 계수를 **실제보다 유의해 보이게** 만든다.

세 번째 막대가 처방이다. [HC3](../../glossary.md#hc3) 로버스트 표준오차는 평균 $0.490$ 으로 실제 $0.500$ 에 거의 닿는다. 검정의 성능으로 옮겨 보면 차이가 더 분명하다. 참인 귀무가설(null hypothesis) $\beta_1 = 2$ 를 유의수준 5%로 검정할 때 통상적인 OLS 표준오차를 쓰면 기각률이 $11.5\%$ 로 약속의 두 배가 넘지만, HC3 을 쓰면 $5.6\%$ 로 제자리를 찾는다. 계수 추정값은 세 경우 모두 똑같다는 점이 중요하다. **고치는 것은 추정값이 아니라 그 곁의 표준오차뿐이다.** 그래서 로버스트 표준오차는 해석을 바꾸지 않으면서 추론만 구해 내는, 가장 값싼 처방이 된다.

### 이분산의 흔한 패턴

| 패턴 | 설명 | 예 |
|---------|-------------|---------|
| 부채꼴 | 적합값이 커질수록 분산이 커진다 | 소득 대 지출 자료 |
| 역부채꼴 | 적합값이 커질수록 분산이 작아진다 | 집단 크기가 다른 집계 자료 |
| 나비넥타이 | 분산이 커졌다가 작아진다 | 자연스러운 상·하한이 있는 자료 |
| 집단별 | 집단마다 분산이 다르다 | 다집단 비교 |

---

## 2. 줄기 자료 — 정규성 쪽이 남긴 M2

줄기 자료는 12.1절 [다중선형회귀](../linear_regression/multiple.md)의 Advertising 자료(처음 $140$ 시장)이고, [선형성 확인](checking_linearity.md)이 모형을 M0 → M1 → M2 로 두 스텝 고쳤다. 행 하나가 시장 하나이고, 광고비는 천 달러, 판매량(Sales)은 천 개 단위다. 이 쪽은 사다리의 마지막 칸에서 시작한다.

$$
\text{Sales} = \beta_0 + \beta_1\sqrt{\text{TV}} + \beta_2\,\text{Radio} + \beta_3\sqrt{\text{TV}}\cdot\text{Radio} + \varepsilon
\qquad \text{(M2)}
$$

잔차의 표준편차는 $s = 0.4646$(천 개)이다. [정규성 확인](checking_normality.md)이 이 잔차의 남은 꼬리가 사실상 **시장 130** 하나(TV $0.7$, 스튜던트화 잔차 $-4.42$, 지렛값 $0.096$)임을 보였고, 그 시장은 자료에 그대로 두었다. 그 쪽은 꼬리를 **모양**으로 읽었다. 이 쪽은 같은 잔차를 **폭**으로 읽는다 — 잔차가 흩어진 폭이 시장마다 같은가.

등분산성 검정은 이 사다리에서 이미 한 번 돌았다. [가정 점검 개요](index.md) §4 가 M1 에 브로이시–페이건을 걸어 쾬커 판 $11.37$($p = 0.0099$), 원판 $71.3$ 을 얻었고, 그 기각을 「평균을 잘못 맞춘 어긋남이 잔차 제곱에 실렸을 수 있다」며 뒤로 미뤘다. 평균 구조를 고친 M2 에서 그 물음에 답한다. 묻는 것은 셋이다.

1. M2 의 잔차 폭은 고른가. 고르지 않다면 **시장 130 하나의 일**인가.
2. 폭은 **무엇을 따라** 변하는가 — 적합값인가, TV 인가, Radio 인가.
3. 그것이 계수표의 무엇을 바꾸고, 무엇으로 고치는가.

---

## 3. 잔차–적합값 그림과 척도–위치 그림

이 쪽은 두 그림을 **등분산** 하나만 겨누어 읽는다. 같은 잔차–적합값 그림으로 **선형성**까지 읽는 법과 일반 잔차그림과의 구분은 12.6절 [선형성 확인](checking_linearity.md) §4 에 있다.

**잔차–적합값 그림**은 등분산성을 시각적으로 확인하는 가장 흔하고 효과적인 방법이다. 가로축에 적합값, 세로축에 잔차를 두고 잔차의 **세로 폭**이 가로축을 따라 어떻게 변하는지 본다. 가운데의 $0$ 선과 「전체 기울기 없음」은 자료의 성질이 아니라 정규방정식(normal equations)이 강제한 결과이므로(보기 7) 읽을 것은 폭뿐이다.

**척도–위치 그림**(산포–위치 그림)은 표준화 잔차의 절댓값의 제곱근 $\sqrt{\lvert r_i\rvert}$ 를 적합값에 대해 그린다. 부호를 없애 폭 하나만 남기고, 제곱근으로 반정규분포의 긴 오른쪽 꼬리를 눌러 평활선이 큰 값 몇 개에 끌려가지 않게 한다 — 왜도(skewness)가 $\lvert Z\rvert$ 에서 $0.997$ 인데 $\sqrt{\lvert Z\rvert}$ 에서 $0.085$ 다(보기 10). 표준화는 그림이 반응변수(response variable)의 단위에 좌우되지 않게 해 준다. 세로축이 $\sqrt{\sigma_i}$ 에 비례하므로 **평활선 높이의 비를 제곱하면 그 두 자리의 $\sigma$ 의 비**가 되고(보기 10), 등분산이면 점들이 높이 $E[\sqrt{\lvert Z\rvert}\,] = 0.822$ 둘레에 평평한 띠를 이룬다(보기 13).

!!! note "내부 스튜던트화 잔차"
    엄밀한 표준화는 지렛값을 반영한 $r_i = e_i / (s\sqrt{1 - h_{ii}})$이며 `model.get_influence().resid_studentized_internal`로 얻는다. 줄기의 그림은 이것을 쓴다. 보충의 보기 10·13 코드는 잔차를 그 표본표준편차로 나누는 간단한 표준화를 쓰는데, 지렛값이 큰 관측값이 있으면 두 방식의 차이가 커진다(연습문제 20).

**해석은 이렇다.**

- **등분산성:** 잔차가 $0$ 선 주위에 일정한 폭으로 흩어지고, 척도–위치 그림의 평활선이 대체로 평평하다.
- **이분산:** 폭이 적합값에 따라 커지거나(부채꼴) 작아지면(역부채꼴) 이분산을 시사한다. 척도–위치 그림에서는 평활선의 기울기로 나타난다.

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> M2 의 두 그림

**(1)** M2 의 잔차–적합값 그림과 척도–위치 그림을 그리고, 적합값의 사분위 네 칸마다 잔차의 폭 $\sqrt{\overline{e^2}}$ 을 재시오. 폭은 어느 쪽으로 변하는가.

**(2)** 그 변화는 시장 130 하나의 일인가. 그 시장을 빼고 다시 재시오.

</div>

??? success "풀이"

    **(1)** 줄기 자료를 다시 읽고 M2 를 적합한다.

    ```python
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from statsmodels.nonparametric.smoothers_lowess import lowess

    url = ('https://raw.githubusercontent.com/justmarkham/scikit-learn-videos/'
           '8545c74961398def7724501648fd504dbf061b41/data/Advertising.csv')
    ads = pd.read_csv(url, usecols=[1, 2, 3, 4]).iloc[:140]     # 12.1 과 같은 처음 140 시장
    f_m2 = 'Sales ~ np.sqrt(TV) + Radio + np.sqrt(TV):Radio'
    m2 = smf.ols(f_m2, ads).fit()
    res2, fit2 = m2.resid, m2.fittedvalues
    print(f"M2  s = {np.sqrt(m2.scale):.4f}")

    # 적합값의 사분위로 잘라 칸마다 잔차의 폭(제곱평균의 제곱근)을 잰다
    band = pd.qcut(fit2, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    rms = lambda v: np.sqrt((v ** 2).mean())
    print("\n칸   적합값 범위      n    폭   시장 130 을 뺀 폭")
    for k in ['Q1', 'Q2', 'Q3', 'Q4']:
        sel = band == k
        print(f"{k}  {fit2[sel].min():5.1f} – {fit2[sel].max():4.1f}   {sel.sum():3d}  {rms(res2[sel]):.3f}"
              f"   {rms(res2[sel].drop(130, errors='ignore')):.3f}")

    # 척도–위치 그림: 세로축은 sqrt|스튜던트화 잔차|, 평활선의 양 끝을 읽는다
    r2 = m2.get_influence().resid_studentized_internal
    print()
    keep = (ads.index != 130)
    for label, sel in [('140 시장', np.ones(len(ads), bool)), ('시장 130 을 뺀', keep)]:
        sl = lowess(np.sqrt(np.abs(r2[sel])), fit2[sel], frac=2 / 3)
        print(f"척도–위치 평활선 ({label})  왼쪽 끝 {sl[0, 1]:.3f} → 오른쪽 끝 {sl[-1, 1]:.3f},"
              f"  제곱한 비 {(sl[0, 1] / sl[-1, 1]) ** 2:.2f}")
    ```

    출력:

    ```
    M2  s = 0.4646

    칸   적합값 범위      n    폭   시장 130 을 뺀 폭
    Q1    3.5 – 10.0    35  0.637   0.553
    Q2   10.2 – 13.0    35  0.416   0.416
    Q3   13.2 – 18.3    35  0.385   0.385
    Q4   18.4 – 25.2    35  0.335   0.335

    척도–위치 평활선 (140 시장)  왼쪽 끝 1.257 → 오른쪽 끝 0.786,  제곱한 비 2.56
    척도–위치 평활선 (시장 130 을 뺀)  왼쪽 끝 1.087 → 오른쪽 끝 0.786,  제곱한 비 1.91
    ```

    ![두 칸짜리 그림. 왼쪽은 M2 의 잔차–적합값 그림에 적합값 사분위 네 칸마다 플러스마이너스 두 배 폭의 띠를 그린 것으로, 폭이 왼쪽 칸의 0.64 에서 0.42, 0.38, 0.33 으로 줄어들고 시장 130 이 왼쪽 아래 마이너스 1.95 에 홀로 있다. 오른쪽은 척도–위치 그림으로 평활선이 왼쪽 끝 1.26 에서 내려와 적합값 15 언저리부터 0.75 부근에 평평하게 눕고, 시장 130 을 뺀 평활선은 왼쪽 끝이 1.09 로 낮아질 뿐 같은 모양이다](./img/running_m2_spread.png)

    **폭이 왼쪽에서 넓다 — 역부채꼴이다.** 적합값이 가장 작은 칸의 폭이 $0.637$ 이고 오른쪽으로 갈수록 $0.416 \to 0.385 \to 0.335$ 로 줄어, 가장 넓은 칸이 가장 좁은 칸의 $1.9$ 배다. 1절 표의 「역부채꼴」이다. 그림 왼쪽 칸이 칸마다 $\pm 2 \times$폭의 띠를 그렸다. 척도–위치 그림의 평활선도 왼쪽 끝 $1.257$ 에서 오른쪽 끝 $0.786$ 으로 내려가는데, 높이의 비를 제곱한 $2.56$ 이 두 끝의 $\sigma$ 의 비다.

    **(2) 시장 130 을 빼도 남는다.** 그 시장은 적합값이 $3.55$ 로 가장 작은 칸에 들어 있고 잔차가 $-1.95$ 라 그 칸의 폭을 혼자 끌어올린다. 빼면 첫 칸의 폭이 $0.637$ 에서 $0.553$ 으로 줄지만 나머지 세 칸은 그대로이고, 가장 넓은 칸이 가장 좁은 칸의 $1.65$ 배로 여전히 벌어져 있다. 평활선 두 끝의 $\sigma$ 비도 $2.56$ 에서 $1.91$ 로 줄 뿐이다(그림의 점선). **정규성 쪽에서는 꼬리가 점 하나였는데, 폭으로 읽으면 그 점을 빼도 무늬가 남는다.**

    두 비가 갈리는 것($1.65$ 와 $1.91$)은 잰 자리가 달라서다. 사분위 표는 칸 안의 **평균** 폭을, 평활선은 **두 끝점**을 견준다 — 보기 10 의 합성자료에서도 같은 일이 있었다. 평활선의 오른쪽이 등분산 높이 $0.822$ 아래로 내려앉은 것은 잔차를 **하나의** $s$ 로 표준화했기 때문이다. 넓은 왼쪽이 $s$ 를 키워 놓으니 좁은 오른쪽이 기준보다 낮게 그려진다(연습문제 19).

    다만 $35$ 개로 잰 폭은 그 자체로 상대오차가 $1/\sqrt{2 \times 35} \approx 12\%$ 쯤 흔들리고, 등분산으로 만든 자료에서도 칸 넷의 폭은 들쭉날쭉하다(10절). 「$1.65$ 배」가 무늬인지 잡음인지는 눈이 아니라 검정이 판정한다. 다음 절이다.

---

## 4. 브로이시–페이건 검정

**브로이시–페이건 검정**은 이분산을 탐지하는 형식적 통계검정이다. 잔차의 분산이 설명변수에 의존하는지를 평가한다.

**가설은 이렇다.**

- $H_0$: 등분산 — $\text{Var}(\varepsilon_i) = \sigma^2$ (상수)
- $H_a$: 이분산 — $\text{Var}(\varepsilon_i)$가 하나 이상의 설명변수에 의존한다

**절차는 이렇다.**

이 검정은 제곱잔차 $e_i^2$을 설명변수에 회귀시킨다.

$$
e_i^2 = \gamma_0 + \gamma_1 X_{1i} + \gamma_2 X_{2i} + \cdots + \gamma_p X_{pi} + u_i
$$

검정통계량(test statistic)은 이 보조회귀의 $nR^2$이며, $H_0$ 아래에서 근사적으로 $\chi^2_p$ 분포를 따른다. 여기서 $p$ 는 보조회귀의 설명변수 개수이고 상수항은 세지 않는다(9절 보기 6의 $p$ 는 상수항까지 센 계수의 개수다). p 값이 유의수준(보통 $0.05$)보다 작으면 이분산을 시사한다.

**두 판이 있다.** 브로이시와 페이건의 원판은 $e_i^2/\hat\sigma^2$ 을 설명변수에 회귀한 회귀제곱합의 절반을 통계량으로 쓴다. 오차가 정규이면 $e_i^2$ 의 분산이 $2\sigma^4$ 이라는 사실을 거기에 박아 넣은 것이다. 쾬커(Koenker)는 그 $2\sigma^4$ 자리에 제곱잔차의 표본분산(sample variance)을 넣어 정규성 가정을 걷어냈고, 그것이 위의 $nR^2$ 이다. `statsmodels` 의 `het_breuschpagan` 은 쾬커 판이 기본값(`robust=True`)이다. 그 배수가 어디서 오는지는 보기 2 가 밝힌다. M1 에서 두 판이 $11.37$ 과 $71.3$ 으로 여섯 배 넘게 갈린 것을 [가정 점검 개요](index.md) §4 가 이미 보였다.

<div class="exbox" markdown>

**보기 2.** <span class="diff med" title="중간"></span> 브로이시–페이건의 두 판. 보조회귀에서 반응을 $e_i^2$ 로 둔 회귀제곱합(regression sum of squares)을 $\mathrm{SSR}$ 이라 하고, $m_2 = \frac1n\sum_i e_i^2$, $m_4 = \frac1n\sum_i e_i^4$, $v = \frac1n\sum_i (e_i^2 - m_2)^2$ 이라 하자. 쾬커 판은 $\mathrm{LM}_K = nR^2 = \mathrm{SSR}/v$, 원판은 $\mathrm{LM}_O = \mathrm{SSR}/(2m_2^2)$ 이다.

**(1)** 두 통계량의 비가 잔차의 첨도(kurtosis) $K = m_4/m_2^2$ 만으로

$$
\frac{\mathrm{LM}_O}{\mathrm{LM}_K} = \frac{K - 1}{2}
$$

로 정해짐을 보이시오. 오차가 정규이면 이 비는 얼마에 가까운가.

**(2)** M2 와 시장 130 을 뺀 M2 에 두 판을 모두 돌려 (1)을 확인하시오. 시장 130 을 빼도 기각되는가.

</div>

??? success "풀이"

    **(1) 해석적으로.** 쾬커 판부터 본다. 보조회귀의 총제곱합은 $\sum_i (e_i^2 - m_2)^2 = nv$ 이므로 $nR^2 = n\,\mathrm{SSR}/(nv) = \mathrm{SSR}/v$ 다. 원판은 반응을 $g_i = e_i^2/m_2$ 로 바꾼 같은 회귀이고, 반응을 상수배하면 회귀제곱합이 그 제곱배가 되므로 회귀제곱합이 $\mathrm{SSR}/m_2^2$, 통계량이 그 절반인 $\mathrm{SSR}/(2m_2^2)$ 이다. 두 식을 나누면 $\mathrm{SSR}$ 가 지워진다.

    $$
    \frac{\mathrm{LM}_O}{\mathrm{LM}_K} = \frac{v}{2m_2^2}
    $$

    $e_i^2$ 의 평균이 $m_2$ 이므로 $v = \frac1n\sum_i e_i^4 - m_2^2 = m_4 - m_2^2$ 이고, 그러면

    $$
    \frac{\mathrm{LM}_O}{\mathrm{LM}_K} = \frac{m_4 - m_2^2}{2m_2^2} = \frac{K - 1}{2}
    $$

    이다. 정규분포의 첨도는 $3$ 이므로 비가 $1$ — 오차가 정규이면 두 판이 같은 수를 낸다. 원판이 「$e_i^2$ 의 분산은 $2\sigma^4$」이라고 박아 둔 것이 정확히 「첨도가 $3$」이라는 말이기 때문이다. **꼬리가 무거우면($K > 3$) 원판이 부풀고, 가벼우면($K < 3$) 줄어든다.** 개요 §4 의 M1 은 첨도가 $13.5$ 여서 $(13.5 - 1)/2 = 6.3$ 배였다.

    **(2) 수치적으로.**

    ```python
    from scipy import stats
    from statsmodels.stats.diagnostic import het_breuschpagan

    m2_no130 = smf.ols(f_m2, ads.drop(130)).fit()
    # 한글은 고정폭에서 두 칸을 차지하므로 머리글은 공백을 직접 적는다
    print("               쾬커 LM         p   원판 LM         p  첨도 K 원판/쾬커  (K-1)/2")
    for label, m in [('M2', m2), ('M2 - 130', m2_no130)]:
        lk, pk = het_breuschpagan(m.resid, m.model.exog)[:2]                  # 기본값이 쾬커 판
        lo, po = het_breuschpagan(m.resid, m.model.exog, robust=False)[:2]    # 브로이시–페이건 원판
        K = stats.kurtosis(m.resid, fisher=False)
        print(f"{label:>12} {lk:9.3f} {pk:9.2e} {lo:9.3f} {po:9.2e} {K:7.2f} {lo / lk:9.3f} {(K - 1) / 2:8.3f}")
    ```

    출력:

    ```
                   쾬커 LM         p   원판 LM         p  첨도 K 원판/쾬커  (K-1)/2
              M2    24.275  2.19e-05    43.092  2.35e-09    4.55     1.775    1.775
        M2 - 130    11.805  8.08e-03     9.731  2.10e-02    2.65     0.824    0.824
    ```

    **(1)의 식이 소수 셋째 자리까지 맞는다.** M2 의 첨도 $4.55$ 에서 $(4.55-1)/2 = 1.775$ 이고 원판이 쾬커 판의 $1.775$ 배다. 시장 130 을 빼면 첨도가 $2.65$ 로 $3$ 아래가 되어 비가 $0.824$ — 이번에는 원판이 **더 작다.** 정규성 쪽이 「첨도 $4.55$ 가운데 $2.35$ 가 시장 130 혼자의 몫」이라 했는데, 그 몫이 원판을 $1.8$ 배 부풀린 것이다. 그래서 쾬커 판을 읽는다.

    **기각은 시장 130 을 빼도 남는다.** 쾬커 판이 $24.3$($p = 2.2 \times 10^{-5}$)에서 $11.8$($p = 0.008$)로 줄었다. 줄어든 몫은 그 한 점이 제곱잔차의 회귀에 실제로 실은 것이고, 남은 $11.8$ 은 나머지 $139$ 시장의 것이다. 보기 1 의 그림이 말한 것을 검정이 확인한다. 개요 §4 가 M1 에서 미뤄 둔 물음 — 평균을 잘못 맞춘 어긋남이 이분산처럼 보였는가 — 에는 이렇게 답할 수 있다. **사다리에서 고친 만큼의 평균 어긋남으로는 이 이분산이 설명되지 않는다.**

**해석은 이렇다.**

- **p 값 > 0.05:** 이분산의 유의한 증거가 없다.
- **p 값 < 0.05:** 이분산의 유의한 증거가 있으며 등분산성 가정의 위배를 나타낸다.

---

## 5. 화이트 검정 — 분산은 무엇을 따라 변하는가

**화이트 검정**은 이분산뿐 아니라 비선형성을 포함한 더 일반적인 형태의 모형 오설정까지 확인하는 통계검정이다. 보조회귀에 원래의 설명변수뿐 아니라 그 **제곱항**과 **교차곱항**도 넣는다.

$$
e_i^2 = \gamma_0 + \gamma_1 X_{1i} + \gamma_2 X_{2i} + \gamma_3 X_{1i}^2 + \gamma_4 X_{2i}^2 + \gamma_5 X_{1i} X_{2i} + u_i
$$

이 때문에 더 일반적이지만 자유도를 더 많이 쓴다. M2 처럼 설명변수에 이미 곱이 들어 있으면 겹치는 열이 생긴다. $\sqrt{\text{TV}} \times \text{Radio}$ 는 모형에 있는 열이므로 한 번만 세어, M2 의 화이트 보조회귀는 상수를 빼고 $8$ 열이다.

브로이시–페이건과 화이트는 「분산이 설명변수와 무관한가」 하나를 묻는다. 기각된 뒤의 물음 — **무엇을 따라** 변하는가 — 에는 보조회귀의 설명변수를 하나씩 바꿔 넣어 답한다. 설명변수가 $z$ 하나뿐이면 $\mathrm{LM} = n\,\widehat{\operatorname{corr}}(e_i^2, z_i)^2$ 이므로(보기 8) 후보마다 제곱잔차와의 상관을 재는 것과 같다.

<div class="exbox" markdown>

**보기 3.** <span class="diff easy" title="쉬움"></span> 분산은 무엇을 따라 변하는가

**(1)** M2 의 적합값 $\hat y$ 는 $\sqrt{\text{TV}}$ 와 Radio 를 섞은 것이다. 제곱잔차가 어떤 변수 $z$ 하나만을 따라 $e_i^2 = a + bz_i + u_i$ 로 움직이고 $u_i$ 가 $\hat y_i$ 와 상관이 없다면, $\hat y$ 를 보조회귀에 넣은 검정은 $z$ 를 넣은 검정보다 약하다는 것을 보이시오.

**(2)** 후보 넷(적합값 · TV · $\sqrt{\text{TV}}$ · Radio)으로 보조회귀를 하나씩 돌리고, 시장 130 을 뺀 자료에서도 되풀이하시오. 화이트 검정도 함께 돌리고, 폭을 TV 와 Radio 의 사분위로 다시 재시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** $e_i^2 = a + bz_i + u_i$ 에서 $\operatorname{cov}(e^2, \hat y) = b\operatorname{cov}(z, \hat y)$ 이고 $\operatorname{cov}(e^2, z) = b\operatorname{var}(z)$ 다($u$ 가 $\hat y$ 와도 $z$ 와도 상관이 없다고 두었다). 둘을 상관으로 바꾸면

    $$
    \operatorname{corr}(e^2, \hat y) = \frac{b\operatorname{cov}(z, \hat y)}{\operatorname{sd}(e^2)\operatorname{sd}(\hat y)}
    = \operatorname{corr}(e^2, z)\cdot\operatorname{corr}(z, \hat y)
    $$

    이다. 그러므로 $\mathrm{LM}_{\hat y} = \mathrm{LM}_z \cdot \operatorname{corr}(z, \hat y)^2 \le \mathrm{LM}_z$ 다. **적합값을 축으로 삼으면 분산의 참 방향과 어긋난 만큼 신호가 깎인다.** 잔차–적합값 그림이 기본 그림인데도 그것만 보면 안 되는 까닭이다 — 단순회귀에서는 $\hat y$ 가 $x$ 의 일차함수라 $\operatorname{corr}(x, \hat y)^2 = 1$ 이어서 이 손실이 없다(보기 7).

    **(2) 수치적으로.**

    ```python
    from statsmodels.stats.diagnostic import het_white

    # 보조회귀의 설명변수를 하나씩 바꾸어 본다. 하나일 때 LM = n R^2 = n corr(e^2, z)^2 이다
    cand = {'fitted': lambda d, m: m.fittedvalues, 'TV': lambda d, m: d.TV,
            'sqrt(TV)': lambda d, m: np.sqrt(d.TV), 'Radio': lambda d, m: d.Radio}
    # 왼쪽 두 열은 140 시장, 오른쪽 두 열은 시장 130 을 뺀 139 시장
    print("         z       LM         p   LM(-130)         p")
    for name, z in cand.items():
        row = []
        for d, m in [(ads, m2), (ads.drop(130), m2_no130)]:
            lm = len(d) * np.corrcoef(m.resid ** 2, z(d, m))[0, 1] ** 2
            row.append(f"{lm:8.2f} {stats.chi2.sf(lm, 1):9.2e}")
        print(f"{name:>10} {row[0]}   {row[1]}")

    for label, m in [('M2', m2), ('M2 - 130', m2_no130)]:
        lw, pw = het_white(m.resid, m.model.exog)[:2]
        print(f"화이트 ({label}): LM = {lw:.2f}, p = {pw:.2e}")

    # (1) 의 식: 적합값으로 한 LM 은 sqrt(TV) 로 한 LM 에 corr(sqrt(TV), 적합값)^2 을 곱한 것에 가깝다
    c2 = np.corrcoef(np.sqrt(ads.TV), fit2)[0, 1] ** 2
    print(f"\ncorr(sqrt(TV), 적합값)^2 = {c2:.3f},   19.02 x {c2:.3f} = {19.02 * c2:.2f}")

    # 폭을 TV 와 Radio 의 사분위로 다시 잰다 (괄호 안은 시장 130 을 뺀 폭)
    for var in ['TV', 'Radio']:
        q = pd.qcut(ads[var], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        print(f"{var:>5} 사분위별 폭: " + "  ".join(
            f"{rms(res2[q == k]):.3f} ({rms(res2[q == k].drop(130, errors='ignore')):.3f})"
            for k in ['Q1', 'Q2', 'Q3', 'Q4']))
    ```

    출력:

    ```
             z       LM         p   LM(-130)         p
        fitted    11.17  8.29e-04       4.92  2.65e-02
            TV    12.33  4.45e-04       9.30  2.29e-03
      sqrt(TV)    19.02  1.29e-05      11.06  8.82e-04
         Radio     1.40  2.36e-01       0.19  6.67e-01
    화이트 (M2): LM = 51.19, p = 2.42e-08
    화이트 (M2 - 130): LM = 22.00, p = 4.92e-03

    corr(sqrt(TV), 적합값)^2 = 0.670,   19.02 x 0.670 = 12.75
       TV 사분위별 폭: 0.625 (0.539)  0.431 (0.431)  0.396 (0.396)  0.325 (0.325)
    Radio 사분위별 폭: 0.423 (0.423)  0.409 (0.409)  0.381 (0.381)  0.589 (0.495)
    ```

    ![두 칸짜리 그림. 왼쪽은 M2 의 제곱근 절댓값 스튜던트화 잔차를 TV 에 대해 찍은 것으로 평활선이 TV 0 의 1.03 에서 TV 300 의 0.69 로 꾸준히 내려가고 시장 130 을 뺀 평활선도 거의 겹친다. 오른쪽은 같은 값을 Radio 에 대해 찍은 것으로 평활선이 0.75 에서 0.94 사이에서 거의 평평하고, 오른쪽 끝이 조금 올라가는 것은 Radio 가 39.6 인 시장 130 탓이다](./img/running_m2_spread_by_var.png)

    **Radio 는 분산을 움직이지 않는다.** $\mathrm{LM} = 1.40$($p = 0.24$)이고 시장 130 을 빼면 $0.19$ 다. Radio 사분위별 폭이 $0.42,\ 0.41,\ 0.38,\ 0.59$ 로 마지막 칸만 큰 것도 Radio 가 $39.6$ 인 시장 130 탓이어서, 빼면 $0.50$ 이 된다.

    **TV 쪽이 전부다.** 넷 가운데 $\sqrt{\text{TV}}$ 가 가장 세고($19.0$, $p = 1.3 \times 10^{-5}$), 시장 130 을 빼도 $11.1$($p = 8.8 \times 10^{-4}$)이다. TV 사분위별 폭이 $0.625 \to 0.431 \to 0.396 \to 0.325$ 로 **단조로** 줄고, 첫 칸은 시장 130 을 빼도 $0.539$ 다. 그림 왼쪽 칸의 두 평활선이 거의 포개진다.

    **적합값은 그 신호를 흐린다.** 적합값으로 한 검정은 $11.2$ 로 $\sqrt{\text{TV}}$ 의 $19.0$ 보다 약하고, 시장 130 을 빼면 $p = 0.027$ 까지 내려간다. (1)의 식으로 어림하면 $19.02 \times 0.670 = 12.75$ 인데 실제는 $11.17$ 이다. (1)이 둔 가정 — 나머지 $u$ 가 적합값과 상관이 없다 — 이 정확히 서지는 않아 수가 꼭 맞지는 않지만, 방향은 (1) 그대로다. 보기 1 의 사분위 비가 $1.65$ 로 그쳤던 것도 칸을 적합값으로 잘랐기 때문이다.

    **화이트도 기각한다.** $\mathrm{LM} = 51.19$($p = 2.4 \times 10^{-8}$), 시장 130 을 빼면 $22.00$($p = 0.0049$)이다. 자유도를 $8$ 이나 쓰고도 브로이시–페이건보다 작은 p 값이 나왔다. 보기 9 의 합성자료와 반대인데, 거기서는 참 분산이 $x$ 의 일차함수라 제곱항이 보탤 것이 없었고 여기서는 보탤 것이 있었다는 뜻이다. 다만 화이트는 **기각했다는 것**만 말하고 어느 열이 일을 했는지는 말하지 않는다. 방향은 위의 한 변수씩 넣은 표가 준다.

    정리하면, **M2 의 분산은 TV 광고비가 작을수록 크다.** TV 광고를 거의 하지 않은 시장일수록 판매가 모형에서 더 크게 벗어난다는 뜻이다. 이 자료만으로는 그것이 시장 사이의 참 변동인지, 평균 곡선이 그 자리에서 덜 맞는 탓인지 가를 수 없다. 7절에서 그 갈림을 다시 만난다.

**해석은 이렇다.**

- **p 값 > 0.05:** 이분산이나 다른 오설정의 유의한 증거가 없다.
- **p 값 < 0.05:** 이분산이나 다른 모형 문제의 유의한 증거가 있다. 어느 변수를 따라 변하는지는 보조회귀의 설명변수를 하나씩 넣어 가린다.

---

## 6. 로버스트 표준오차 — M2 의 계수표를 고친다

4–5절의 기각은 계수표에 무엇을 하는가. 이분산은 계수를 편향시키지 않으므로 손볼 것은 표준오차다. 분산이 고르지 않아도 맞는 표준오차를 주는 샌드위치 추정량이 그 처방이고, 실무의 기본값은 지렛값 보정을 넣은 **HC3** 다.

$$
\widehat{\operatorname{Var}}_{\text{HC3}}(\hat{\boldsymbol\beta})
= (X^\top X)^{-1}\Big(\sum_i \frac{e_i^2}{(1-h_{ii})^2}\,\mathbf x_i\mathbf x_i^\top\Big)(X^\top X)^{-1}
$$

가운데의 $(1-h_{ii})^2$ 나누기를 뺀 것이 화이트의 원형 HC0 이다. `statsmodels` 에서는 `fit(cov_type='HC3')` 한 줄이다. 계수는 그대로이고 표준오차와 $t$, $p$, 신뢰구간만 바뀐다.

<div class="exbox" markdown>

**보기 4.** <span class="diff med" title="중간"></span> M2 의 계수표를 HC3 로. 계수 $j$ 의 OLS 추정량을 $\hat\beta_j = \beta_j + \sum_i a_{ji}\varepsilon_i$ 로 적는다. $a_{ji}$ 는 $A = (X^\top X)^{-1}X^\top$ 의 $(j, i)$ 성분이다.

**(1)** 고전 분산은 $s^2\sum_i a_{ji}^2$ 이고 HC0 분산은 $\sum_i a_{ji}^2 e_i^2$ 임을 보이고, 그 비가

$$
\frac{\widehat{\operatorname{Var}}_{\text{HC0}}(\hat\beta_j)}{\widehat{\operatorname{Var}}_{\text{고전}}(\hat\beta_j)}
= \frac{\sum_i a_{ji}^2 e_i^2 \big/ \sum_i a_{ji}^2}{s^2}
$$

곧 **$a_{ji}^2$ 로 가중한 제곱잔차의 평균을 $s^2$ 과 견준 것**임을 보이시오. 비가 $1$ 보다 커지는 것은 어떤 자료인가.

**(2)** M2 의 계수표를 고전 표준오차와 HC3 로 나란히 놓고 (1)의 식을 확인하시오. 시장 130 을 빼면 비가 어떻게 되는가.

</div>

??? success "풀이"

    **(1) 해석적으로.** $AA^\top = (X^\top X)^{-1}X^\top X(X^\top X)^{-1} = (X^\top X)^{-1}$ 이므로 고전 공식 $s^2(X^\top X)^{-1}$ 의 $(j, j)$ 성분이 $s^2\sum_i a_{ji}^2$ 다. HC0 은 가운데에 $\operatorname{diag}(e_1^2, \ldots, e_n^2)$ 를 끼운 $A\operatorname{diag}(e^2)A^\top$ 이고 그 $(j, j)$ 성분이 $\sum_i a_{ji}^2 e_i^2$ 다. 둘을 나누면 위의 식이다.

    $a_{ji}^2$ 는 관측 $i$ 가 계수 $j$ 를 얼마나 세게 끄는지를 잰다. 그러므로 **그 계수를 세게 끄는 관측일수록 제곱잔차가 크면** 비가 $1$ 을 넘고, 고전 표준오차가 작게 나온다. 큰 잔차가 계수에 별 힘이 없는 자리에 몰려 있으면 반대다. 방향이 자료와 계수마다 다르다는 것은 보기 16 이 보이고, 그 부호를 정확히 판정하는 기준은 연습문제 30 이 세운다.

    **(2) 수치적으로.**

    ```python
    m2_hc3 = smf.ols(f_m2, ads).fit(cov_type='HC3')
    tab = pd.DataFrame({'계수': m2.params, '고전 SE': m2.bse, 'HC3 SE': m2_hc3.bse,
                        '비': m2_hc3.bse / m2.bse, '고전 t': m2.tvalues, 'HC3 t': m2_hc3.tvalues})
    print(tab.round(4).to_string())
    ratio_no130 = smf.ols(f_m2, ads.drop(130)).fit(cov_type='HC3').bse / m2_no130.bse
    print("\n시장 130 을 뺀 M2 의 HC3/고전 비:", ratio_no130.round(3).to_list())

    # (1) 의 식: HC0 분산 / 고전 분산 = (a^2 로 가중한 e^2 의 평균) / s^2
    X2 = m2.model.exog
    A2 = np.linalg.solve(X2.T @ X2, X2.T)          # 행 j 가 계수 j 의 a_j
    wmean = (A2 ** 2 @ res2.values ** 2) / (A2 ** 2).sum(axis=1)
    hc0 = smf.ols(f_m2, ads).fit(cov_type='HC0').bse
    print("\na^2 가중 e^2 평균 / s^2 :", (wmean / m2.scale).round(3).tolist())
    print("(HC0 SE / 고전 SE)^2     :", ((hc0 / m2.bse) ** 2).round(3).tolist())

    # 큰 제곱잔차가 어디에 있고, 그 자리의 지렛값은 얼마인가
    h2 = m2.get_influence().hat_matrix_diag
    g = pd.DataFrame({'지렛값': h2, '제곱잔차': res2 ** 2}).groupby(
        pd.qcut(ads.TV, 4, labels=['TV Q1', 'Q2', 'Q3', 'Q4']), observed=True).mean()
    print(g.rename_axis(None).round(4).T.to_string())
    ```

    출력:

    ```
                           계수   고전 SE  HC3 SE       비     고전 t    HC3 t
    Intercept          4.5377  0.2255  0.3319  1.4722  20.1270  13.6711
    np.sqrt(TV)        0.4339  0.0194  0.0262  1.3528  22.3942  16.5538
    Radio             -0.0521  0.0076  0.0138  1.8150  -6.8765  -3.7886
    np.sqrt(TV):Radio  0.0215  0.0006  0.0011  1.6533  33.3793  20.1895

    시장 130 을 뺀 M2 의 HC3/고전 비: [1.495, 1.38, 1.538, 1.423]

    a^2 가중 e^2 평균 / s^2 : [1.777, 1.505, 2.708, 2.254]
    (HC0 SE / 고전 SE)^2     : [1.777, 1.505, 2.708, 2.254]
           TV Q1      Q2      Q3      Q4
    지렛값   0.0457  0.0174  0.0193  0.0319
    제곱잔차  0.3906  0.1857  0.1568  0.1056
    ```

    **표준오차가 $1.35$–$1.82$ 배 커진다.** 가장 크게 바뀐 것은 Radio 계수로, $t$ 가 $-6.88$ 에서 $-3.79$ 로 절반 가까이 줄었다. 그래도 넷 다 여전히 뚜렷이 유의하다. **이 모형의 결론은 바뀌지 않고 확신의 크기만 줄었다.**

    **(1)의 식이 맞는다.** $a^2$ 로 가중한 제곱잔차의 평균을 $s^2$ 으로 나눈 값이 HC0 비의 제곱과 소수 셋째 자리까지 같다. HC3 는 여기에 $(1-h_{ii})^2$ 나누기를 더해 조금 더 크다(Radio 에서 HC0 의 $\sqrt{2.708} = 1.65$ 배가 HC3 로 $1.82$ 배).

    **왜 커지는가는 마지막 표가 보인다.** 제곱잔차의 평균이 TV 첫 사분위에서 $0.391$ 로 넷째 사분위의 $3.7$ 배이고, 바로 그 칸의 평균 지렛값이 $0.046$ 으로 넷 가운데 가장 크다. TV 가 작은 시장은 $\sqrt{\text{TV}}$ 의 축에서 설계의 가장자리다. 큰 잔차가 계수를 가장 세게 끄는 자리에 몰려 있으니 $a^2$ 가중 평균이 $s^2$ 을 넘는다.

    **시장 130 을 빼도 비가 $1.38$–$1.54$ 다.** 그 시장은 지렛값이 $0.096$ 인 가장자리 점이라 HC3 의 $(1-h_{ii})^2$ 나누기에서 특히 무겁게 세어진다. 그래서 빼면 Radio 의 비가 $1.82$ 에서 $1.54$ 로 가장 많이 준다. 그래도 표준오차를 $1.4$–$1.5$ 배 고쳐야 한다는 것은 남는다. 보기 1–3 과 같은 결론이다 — **이분산은 한 점의 일이 아니다.**

---

## 7. 가중최소제곱 — 분산 구조를 모형화하면

로버스트 표준오차는 분산의 모양을 **몰라도** 되는 처방이다. 5절이 분산이 TV 를 따라 변한다는 것까지 알려 주었으니 한 걸음 더 갈 수 있다. 분산을 모형으로 적고, 그 역수로 가중해 계수를 다시 추정하는 것이다. 맞게 하면 효율까지 되찾는다 — 보기 6 의 합성자료에서 참 가중치를 쓴 가중최소제곱(weighted least squares, WLS)은 OLS 기울기의 분산을 절반 넘게 줄인다. 가중치를 주는 일은 **「누구의 말을 몇 번 듣는가」**를 정하는 일이기도 해서, 아래 상자가 그것이 어떻게 어긋날 수 있는지를 실제 여론조사로 보인다.

### 가중잔차제곱합을 최소화한다

오차분산이 일정하지 않으면($\mathrm{Var}(\varepsilon_i) = \sigma_i^2$) OLS는 여전히 불편이지만 더 이상 효율적이지 않고 표준오차가 틀리게 된다. WLS는 가중된 잔차제곱합을 최소화하여 이에 대처한다.

$$
\hat{\boldsymbol{\beta}}_{\text{WLS}} = \arg\min_{\boldsymbol{\beta}} \sum_{i=1}^n w_i(y_i - \mathbf{x}_i^\top\boldsymbol{\beta})^2,
$$

여기서 $w_i = 1/\sigma_i^2$이다(분산이 큰 관측값이 작은 가중치를 받는다). 행렬 형태로는

$$
\hat{\boldsymbol{\beta}}_{\text{WLS}} = (\mathbf{X}^\top\mathbf{W}\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{W}\mathbf{y},
$$

여기서 $\mathbf{W} = \mathrm{diag}(w_1, \ldots, w_n)$이다.

가중치가 $w_i = 1/\sigma_i^2$과 **정확히 같을 때** $\hat{\boldsymbol{\beta}}_{\text{WLS}}$의 공분산행렬은

$$
\mathrm{Var}(\hat{\boldsymbol{\beta}}_{\text{WLS}}) = (\mathbf{X}^\top\mathbf{W}\mathbf{X})^{-1}
$$

이다. 가중치가 $1/\sigma_i^2$에 비례하기만 할 때 이 공식이 어떻게 틀리는지는 보기 14 **(2)** 가 따진다.

WLS는 변환된 모형 $\sqrt{w_i}\,y_i = \sqrt{w_i}\,\mathbf{x}_i^\top\boldsymbol{\beta} + \sqrt{w_i}\,\varepsilon_i$에 OLS를 적용하는 것과 동등하다. 변환된 오차는 분산이 일정하다.

<div class="storybox" markdown id="storybox-1">

**그림으로 보는 통계학 1.** 열아홉 살 한 사람이 전국 평균을 움직였다

위의 $\mathbf W$ 가 하는 일을 한 줄로 줄이면 **「누구의 말을 몇 번 듣는가」**다.
$w_i = 30$ 은 그 사람을 서른 번 적어 넣은 것과 같다. 그러면 무슨 일이 생기는지를
$2016$ 년 미국 대선 때 조사 하나가 보여 주었다.

$2016$ 년 $10$ 월 $12$ 일, 뉴욕타임스의 네이트 콘이 쓴 글의 제목은 이랬다 — **「열아홉 살
일리노이 남성 한 명이 어떻게 전국 여론조사 평균을 일그러뜨리고 있는가」.** 문제의 조사는
같은 사람들에게 반복해 묻는 패널 추적조사였고, 패널 $3{,}000$ 명 남짓 가운데
**일리노이에 사는 열아홉 살 흑인 트럼프 지지자 한 사람**이 조사 전체를 끌고 있었다.

까닭은 가중치였다. 그 조사는 넓은 인구집단이 아니라 **아주 좁은 하위집단**에 맞춰
가중했다. $18$–$21$ 세 남성이 표본의 $3.3\%$ 가 되도록 맞추는데, 한 번 돌릴 때 그 칸에
들어오는 사람이 열다섯 명 남짓이었다. 거기에 인종까지 겹치면 칸은 더 작아진다. 콘이
적은 수가 이것이다.

> **「어떤 조사에서 그는 평균 응답자보다 $30$ 배까지, 그리고 가중치가 가장 작은
> 응답자보다는 $300$ 배까지 무겁게 가중되었다.」**

그 수가 무엇을 뜻하는지는 가중평균의 산술만으로 나온다.

![한 사람이 쥔 가중치 몫, 가중치가 만드는 지렛값, 유효 표본크기](img/weights_leverage.png)

- **①** 패널이 $3{,}000$ 명이고 그 가운데 한 사람의 가중치가 평균의 $k$ 배라면, 그가 쥔
  몫은 $k/(2999 + k)$ 다. $k = 30$ 이면 **$0.99\%$** — 곧 그 한 사람이 지지 후보를
  바꾸는 것만으로 **가중평균이 $1$ 퍼센트포인트 가까이 움직인다.** 선거조사에서 $1$ 퍼센트포인트는
  작은 수가 아니다.
- **②** 회귀에서는 같은 몫이 **지렛값**으로 나타난다. 가중 모자행렬(hat matrix)
  $\mathbf H = \mathbf X(\mathbf X^\top\mathbf W\mathbf X)^{-1}\mathbf X^\top\mathbf W$ 의
  대각원소가 그것이다. $n = 40$ 짜리 자료에서 선 밖의 한 점만 가중치를 키우면
  $h_{ii}$ 가 $0.11 \to 0.79\ (w = 30) \to 0.92\ (w = 100)$ 로 $1$ 에 다가가고, 기울기는
  $0.406$ 에서 $0.004$ 로 납작해졌다가 끝내 **부호가 뒤집힌다**($-0.078$). $h_{ii} = 1$
  은 「그 점이 적합선을 혼자 정한다」는 뜻이다.
- **③** 값은 분산으로도 치른다. 키시의 유효 표본크기
  $n_\text{eff} = (\sum w_i)^2 / \sum w_i^2$ 로 재면, $3{,}000$ 명 가운데 **한 사람**만
  $30$ 배여도 $2{,}353$ 으로 떨어진다($21.6\%$ 손실). $100$ 배면 $739$, $300$ 배면
  $117$ 이다. 조사비를 $3{,}000$ 명어치 치르고 백 명어치 정밀도를 얻는 것이다.

이 절의 WLS 가 쓰는 가중치는 출처가 다르다. 우리는 알거나 추정한 분산에서 $w_i = 1/\sigma_i^2$
으로 정하고, 조사는 모집단 비율에 맞추려고 정한다. 그러나 **산술은 똑같고, 따라서 위험도
똑같다.** 보기 14 **(2)** 가 묻는 「가중치를 모두 $c$ 배 해도 $\hat{\boldsymbol\beta}$ 는
그대로」와 나란히 두면 이렇게 읽힌다 — **고르게 키우는 것은 아무 일도 하지 않지만,
한쪽만 키우는 것은 전부를 바꾼다.**

이야기의 끝이 그 점을 분명히 한다. 그가 한 주 동안 응답하지 않자, 같은 조사에서
상대 후보가 앞섰다.

_확인한 곳 — 네이트 콘, "How One 19-Year-Old Illinois Man Is Distorting National Polling
Averages", 『뉴욕타임스』 업샷($2016$ 년 $10$ 월 $12$ 일)의 제목·필자·날짜. 인용한 문장
(「평균 응답자보다 $30$ 배까지, 가중치가 가장 작은 응답자보다는 $300$ 배까지」), 그 조사가
$18$–$21$ 세 남성을 표본의 $3.3\%$ 에 맞추는 좁은 하위집단 가중을 썼고 한 번 돌릴 때 그
칸에 열다섯 명 남짓이 들어왔다는 서술, 그리고 그가 응답을 멈춘 주에 같은 조사에서 상대
후보가 앞섰다는 서술은 그 글을 인용한 『슬레이트』 기사($2016$ 년 $10$ 월)에서 확인했다
— 뉴욕타임스 원문은 이 환경에서 받지 못해 재인용을 따랐다. 패널이 $3{,}000$ 명 남짓
이라는 것도 같은 보도들이 전하는 수다. 그림과 본문의 수는 모두 직접 계산한 값이다_

</div>

### 줄기에 적용한다 — 실행가능 가중최소제곱

줄기 자료에서는 참 분산 $\sigma_i^2$ 을 모르므로 그것부터 추정해야 한다. 그렇게 하는 것이 **실행가능 WLS**(feasible WLS, FWLS)이고 두 단계다. 먼저 OLS 잔차로 분산 함수를 적합한다. 흔한 꼴은 $\log e_i^2$ 을 분산을 움직이는 변수에 회귀하는 것이고(연습문제 24), 그 변수가 $\sqrt{\text{TV}}$ 라는 것은 5절이 알려 주었다. 다음에 그 적합값으로 $w_i = 1/\exp\big(\widehat{\log e_i^2}\big)$ 을 만들어 WLS 를 돌린다.

<div class="exbox" markdown>

**보기 5.** <span class="diff med" title="중간"></span> M2 에 실행가능 WLS

**(1)** 평균 구조가 맞고 가중치가 $1/\sigma_i^2$ 이면 OLS 와 WLS 는 둘 다 불편이다. 그때

$$
\operatorname{Var}\big(\hat{\boldsymbol\beta}_{\text{OLS}} - \hat{\boldsymbol\beta}_{\text{WLS}}\big)
= \operatorname{Var}(\hat{\boldsymbol\beta}_{\text{OLS}}) - \operatorname{Var}(\hat{\boldsymbol\beta}_{\text{WLS}})
$$

임을 보이시오. 두 추정값이 이 분산에 비해 멀리 떨어져 있으면 무엇을 의심해야 하는가.

**(2)** M2 에 실행가능 WLS 를 적용해 계수와 표준오차를 OLS 와 견주시오. 가중잔차에 이분산이 남는지, 적합에 쓰지 않은 $60$ 시장에서 무엇이 달라지는지도 재시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 두 추정량을 $\hat{\boldsymbol\beta}_{\text{OLS}} = \boldsymbol\beta + A\boldsymbol\varepsilon$, $\hat{\boldsymbol\beta}_{\text{WLS}} = \boldsymbol\beta + B\boldsymbol\varepsilon$ 으로 적는다. $A = (X^\top X)^{-1}X^\top$, $B = (X^\top W X)^{-1}X^\top W$ 이고 둘 다 불편이므로 $AX = BX = I$ 다. $\boldsymbol\Sigma = \operatorname{Var}(\boldsymbol\varepsilon)$ 이고 $W = \boldsymbol\Sigma^{-1}$ 이면

    $$
    \boldsymbol\Sigma B^\top = \boldsymbol\Sigma W X (X^\top W X)^{-1} = X (X^\top W X)^{-1}
    $$

    이므로 차이와 WLS 의 공분산이

    $$
    \operatorname{Cov}\big((A - B)\boldsymbol\varepsilon,\ B\boldsymbol\varepsilon\big)
    = (A - B)\boldsymbol\Sigma B^\top = (AX - BX)(X^\top W X)^{-1} = \mathbf 0
    $$

    이다. 그러면 $\hat{\boldsymbol\beta}_{\text{OLS}} = \hat{\boldsymbol\beta}_{\text{WLS}} + (\hat{\boldsymbol\beta}_{\text{OLS}} - \hat{\boldsymbol\beta}_{\text{WLS}})$ 의 두 조각이 상관이 없어 분산이 그냥 더해지고, 옮기면 구하는 식이다. 하우스만(Hausman) 검정의 생각이 이것이다. 차이의 분산이 두 분산의 **차**라서, 차이를 그 표준편차로 나누면 $z$ 가 된다.

    **멀리 떨어져 있으면 평균 구조를 의심한다.** 가중치가 틀려도 평균 구조만 맞으면 WLS 는 여전히 불편이다 — 가중치는 분산만 바꾼다(보기 15). 그러므로 두 추정값이 이 $z$ 로 멀다는 것은 둘이 **같은 $\boldsymbol\beta$ 를 겨냥하지 않는다**는 뜻이다. 평균 구조가 틀리면 OLS 와 WLS 는 관측에 주는 가중치가 달라 서로 다른 「가장 가까운 근사」를 고른다.

    **(2) 수치적으로.**

    ```python
    # 1 단계: 분산 함수를 추정한다. log e^2 를 sqrt(TV) 에 회귀한다
    var_fit = smf.ols('le2 ~ np.sqrt(TV)', ads.assign(le2=np.log(res2 ** 2))).fit()
    print(f"log e^2 = {var_fit.params.iloc[0]:.3f} {var_fit.params.iloc[1]:+.4f} sqrt(TV),"
          f"  기울기 p = {var_fit.pvalues.iloc[1]:.4f}")
    wts = 1 / np.exp(var_fit.fittedvalues)
    sd_hat = lambda tv: np.exp((var_fit.params.iloc[0] + var_fit.params.iloc[1] * np.sqrt(tv)) / 2)
    print(f"추정한 sd 의 비  TV 1 대 300: {sd_hat(1) / sd_hat(300):.2f}   가중치의 최대/최소 {wts.max() / wts.min():.2f}")

    # 2 단계: 그 가중치로 WLS. statsmodels 는 척도 s^2 를 가중잔차에서 다시 추정한다
    m2_wls = smf.wls(f_m2, ads, weights=wts).fit()
    m2_wls_hc3 = smf.wls(f_m2, ads, weights=wts).fit(cov_type='HC3')
    print(f"WLS 의 척도 s^2 = {m2_wls.scale:.3f}")
    tab = pd.DataFrame({'OLS': m2.params, 'OLS HC3 SE': m2_hc3.bse, 'WLS': m2_wls.params,
                        'WLS SE': m2_wls.bse, 'WLS HC3 SE': m2_wls_hc3.bse,
                        '움직임/SE': (m2_wls.params - m2.params) / m2_hc3.bse})
    # 평균 구조가 맞다면 차이의 분산은 Var(OLS) - Var(WLS) 다 (보기 5 의 (1))
    z_diff = (m2_wls.params - m2.params) / np.sqrt(np.diag(m2_hc3.cov_params() - m2_wls_hc3.cov_params()))
    tab['차이의 z'] = z_diff
    print(tab.round(4).to_string())

    # 가중잔차에 남은 이분산
    lw, pw = het_breuschpagan(m2_wls.resid * np.sqrt(wts), m2.model.exog)[:2]
    print(f"\n가중잔차의 브로이시–페이건: LM = {lw:.2f}, p = {pw:.3f}")

    # 적합에 쓰지 않은 60 시장
    test = pd.read_csv(url, usecols=[1, 2, 3, 4]).iloc[140:]
    small = test.TV < 30
    print(f"시험 60 시장 가운데 TV<30 은 {small.sum()} 곳")
    print(f"시험 60 시장 RMSE: OLS {np.sqrt(((test.Sales - m2.predict(test)) ** 2).mean()):.4f},"
          f"  WLS {np.sqrt(((test.Sales - m2_wls.predict(test)) ** 2).mean()):.4f}")
    w_test = 1 / np.exp(var_fit.predict(test))
    for label, pr in [('OLS', m2.get_prediction(test)),
                      ('WLS', m2_wls.get_prediction(test, weights=w_test))]:
        pi = pr.summary_frame(alpha=0.05).set_index(test.index)
        inside = (test.Sales >= pi.obs_ci_lower) & (test.Sales <= pi.obs_ci_upper)
        width = pi.obs_ci_upper - pi.obs_ci_lower
        print(f"{label} 95% 예측구간  폭: TV<30 {width[small].mean():.2f}, TV≥30 {width[~small].mean():.2f}"
              f"   담은 시장 {inside.sum()}/60, 빗나간 시장 {list(test.index[~inside])}")
    ```

    출력:

    ```
    log e^2 = -1.340 -0.1331 sqrt(TV),  기울기 p = 0.0013
    추정한 sd 의 비  TV 1 대 300: 2.96   가중치의 최대/최소 8.84
    WLS 의 척도 s^2 = 2.975
                          OLS  OLS HC3 SE     WLS  WLS SE  WLS HC3 SE  움직임/SE   차이의 z
    Intercept          4.5377      0.3319  5.0621  0.2556      0.2852  1.5799  3.0891
    np.sqrt(TV)        0.4339      0.0262  0.3898  0.0193      0.0215 -1.6847 -2.9427
    Radio             -0.0521      0.0138 -0.0714  0.0089      0.0109 -1.4018 -2.3034
    np.sqrt(TV):Radio  0.0215      0.0011  0.0231  0.0007      0.0008  1.5047  2.3116

    가중잔차의 브로이시–페이건: LM = 2.56, p = 0.465
    시험 60 시장 가운데 TV<30 은 6 곳
    시험 60 시장 RMSE: OLS 0.4102,  WLS 0.4289
    OLS 95% 예측구간  폭: TV<30 1.89, TV≥30 1.86   담은 시장 59/60, 빗나간 시장 [155]
    WLS 95% 예측구간  폭: TV<30 2.77, TV≥30 1.56   담은 시장 58/60, 빗나간 시장 [155, 183]
    ```

    ![두 칸짜리 그림. 왼쪽은 M2 의 잔차 절댓값을 TV 에 대해 찍고 WLS 가 쓰는 오차 표준편차 곡선을 그린 것으로, 곡선이 TV 0 근처의 0.84 에서 TV 300 의 0.28 로 내려가며 TV 사분위별 폭 네 점을 따라간다. OLS 의 하나뿐인 s 0.465 는 수평 점선이다. 오른쪽은 네 계수마다 OLS 추정값을 0 으로 두고 HC3 표준오차 단위로 그린 구간으로, OLS 구간은 모두 마이너스 2 에서 플러스 2 이고 WLS 추정값은 절편과 교호작용에서 플러스 1.5 쯤, 제곱근 TV 와 Radio 에서 마이너스 1.4 에서 마이너스 1.7 쯤으로 옮겨 가 있다](./img/running_m2_wls.png)

    **분산 함수는 자료를 따라간다.** $\log e^2$ 의 기울기가 $-0.133$($p = 0.0013$)이다. TV 가 $1$ 에서 $300$ 으로 가는 동안 추정한 표준편차가 $2.96$ 분의 $1$ 로 줄고, 가중치의 최대와 최소가 $8.84$ 배 차이 난다. 그림 왼쪽 칸의 곡선이 TV 사분위별 폭(네모)을 따라간다.

    **척도는 따로 잰다.** WLS 의 $s^2$ 이 $1$ 이 아니라 $2.975$ 다. $\log e_i^2$ 을 회귀하면 $E[\log\chi^2_1] = -1.27$ 만큼 분산이 고르게 작게 잡혀 가중치가 모두 같은 배수만큼 커지기 때문이다. 보기 14 (2)의 척도 불변성 덕에 계수에는 해가 없고, `statsmodels` 가 가중잔차로 다시 잰 $s^2$ 이 그 배수를 표준오차에서 되돌린다(연습문제 27·32).

    **가중잔차는 등분산이다.** 브로이시–페이건이 $\mathrm{LM} = 2.56$, $p = 0.465$ 로 기각하지 않는다. $\sqrt{\text{TV}}$ 의 분산 함수 하나로 이분산이 걷혔다. 표준오차도 OLS 의 HC3 보다 작다 — HC3 를 씌운 WLS 와 견주어도 $\sqrt{\text{TV}}$ 계수에서 $0.0215$ 대 $0.0262$ 다.

    **그런데 계수가 옮겨 간다.** $\sqrt{\text{TV}}$ 계수가 $0.434$ 에서 $0.390$ 으로, Radio 계수가 $-0.052$ 에서 $-0.071$ 로 움직였다. OLS 의 HC3 표준오차로 $1.4$–$1.7$ 개 거리이고, (1)의 차이 분산으로 재면 $\lvert z\rvert = 2.3$–$3.1$ 이다. 평균 구조가 맞았다면 둘이 같은 $\boldsymbol\beta$ 를 겨냥하므로 이만큼 벌어지기 어렵다. 가중은 TV 가 큰 — 잡음이 작은 — 시장에 발언권을 몰아준다. 그 시장들과 TV 가 작은 시장들이 **서로 다른 곡선을 원한다**는 뜻이고, [선형성 확인](checking_linearity.md)에서 RESET 이 M2 에도 $p \approx 10^{-8}$ 을 낸 것과 같은 말이다. 5절 끝에 남겨 둔 갈림 — 작은 TV 의 큰 폭이 시장의 변동인가 평균 곡선의 어긋남인가 — 에서 적어도 일부는 뒤엣것이다. **WLS 는 평균 구조를 고치지 못하고, 맞지 않는 평균 구조에서는 OLS 와 다른 근사를 고른다.**

    **시험 시장에서 얻은 것이 없다.** [RMSE](../../glossary.md#rmse) 가 $0.410$ 에서 $0.429$ 로 오히려 조금 나빠졌다. 예측구간은 분산 함수를 따라 모양이 바뀌어 TV 가 $30$ 미만인 시장에서 $1.89 \to 2.77$ 로 넓어지고 나머지에서 $1.86 \to 1.56$ 으로 좁아지는데, 시험 $60$ 시장 가운데 TV 가 $30$ 미만인 곳은 여섯뿐이라 포함률로는 가를 수 없다. 넓어진 구간에도 시장 155 는 들지 못했다.

    **그래서 M2 에는 OLS 에 HC3 를 씌운다.** 실행가능 WLS 의 한계가 이 보기에 다 나왔다. 첫째, 분산 함수를 **추정**해야 하고 그 꼴이 틀리면 최적에 못 미친다(연습문제 32 가 그 천장을 잰다). 둘째, WLS 의 표준오차는 그 분산 모형이 맞다는 가정에 기대므로 HC3 를 함께 씌우는 편이 안전하다(표의 마지막 표준오차 열). 셋째이자 가장 큰 것으로, 가중은 **평균 구조가 맞을 때만** 같은 것을 더 정밀하게 잰다. 그 조건이 서지 않으면 가중치를 바꾸는 일은 효율을 바꾸는 것이 아니라 **답할 물음을 바꾸는** 것이다.

---

## 8. 진단과 대책

| 검정 | 유형 | 탐지 대상 | 장점 | 단점 | 줄기의 M2 |
|------|------|----------------|------|------|------|
| 잔차–적합값 | 시각적 | 모든 분산 패턴 | 직관적, 유연함 | 주관적 | 왼쪽 칸이 $1.9$ 배 넓다(보기 1) |
| 척도–위치 | 시각적 | 분산의 추세 | 추세가 뚜렷이 보임 | 주관적 | 두 끝의 $\sigma$ 비 $2.56$(보기 1) |
| 브로이시–페이건 | 형식적 | 선형 이분산 | 간단하고 검정력이 좋음 | 선형 형태를 가정 | 쾬커 판 $p = 2.2 \times 10^{-5}$, 시장 130 을 빼도 $0.008$(보기 2) |
| 화이트 | 형식적 | 일반적 이분산 + 비선형성 | 매우 일반적 | 자유도를 많이 씀 | $p = 2.4 \times 10^{-8}$(보기 3) |

대책은 셋이다.

- **변수변환:** 반응변수에 로그나 제곱근 변환을 적용하면 잔차의 분산을 안정화할 수 있다. 산포가 평균과 함께 **커질** 때의 처방이다.
- **가중최소제곱(WLS):** 관측값마다 다른 가중치를 부여하여 이분산에 대처하며, 분산이 큰 관측값에 더 작은 가중치를 준다. 분산 구조를 알 때 가장 효율적이다.
- **로버스트 표준오차:** 이분산 일치(HC) 표준오차(화이트의 로버스트 표준오차)는 모형을 바꾸지 않고도 타당한 추론을 제공한다.

셋 가운데 **가장 간편하고 안전한 것은 로버스트 표준오차다.** 분산 구조를 몰라도 되고 계수 해석이 바뀌지 않는다. 줄기의 M2 도 그것으로 끝났다 — 표준오차가 $1.35$–$1.82$ 배 커졌지만 결론은 그대로였다(보기 4). 분산 구조를 모형화한 실행가능 WLS 는 가중잔차를 등분산으로 만들었으나 계수를 평균 구조의 남은 어긋남 쪽으로 옮겼고(보기 5), 반응변수의 로그는 큰 값의 산포를 줄이는 변환이라 판매량이 클수록 폭이 **좁은** 이 역부채꼴을 오히려 더 벌린다. 참 가중치를 알 때 가중최소제곱이 얼마를 버는지는 11절이 잰다.

**그러면 먼저 검정하고, 이분산이 나올 때만 로버스트 표준오차를 쓰면 되는가?** 아래 실험에서는 그렇게 해서 얻는 것이 없었다. 처음부터 로버스트 표준오차를 쓴 것과 결과가 거의 같았다.

<figure markdown>
![두 칸짜리 그림. 왼쪽은 이분산의 세기를 0 에서 1.2 까지 키우며 세 가지 길의 기각률을 그린 것으로, 고전 공식만 5 퍼센트에서 15 퍼센트로 치솟고 검정하고 고르는 길과 처음부터 로버스트인 길은 포개진 채 5 퍼센트에 머문다. 오른쪽은 등분산일 때와 세기 1.2 일 때의 기각률을 세 길마다 막대로 견준 것이다](./img/pretest_vs_always.png){ width="980" }
  <figcaption markdown>참 기울기가 $0$ 인 자료($n = 60$)로 $4{,}000$ 번씩 돌렸다. **왼쪽.** 이분산이 세질수록 고전 공식은 $5\%$ 로 약속한 기각률이 $15\%$ 까지 오른다. 검정하고 고르는 길과 처음부터 로버스트인 길은 포개진 채 $5\%$ 에 머문다. **오른쪽.** 등분산일 때도 로버스트의 기각률은 $5.0\%$ 로 손해가 없다.</figcaption>
</figure>

---

## 9. 보충 — 이분산을 설계로 넣은 합성자료

줄기 자료에서는 참 분산을 모른다. 3–5절에서 「폭이 TV 를 따라 줄어든다」고 판정한 것도 그 판정을 참값과 견준 것은 아니다. 이 절은 이분산을 **설계로** 넣은 합성자료에 두 그림과 두 검정을 차례로 대어, 각 진단이 참값을 얼마나 맞히는지 잰다. 자료는 $x_i \sim U(0,10)$, $y_i = 2 + 1.5x_i + \varepsilon_i$, $\varepsilon_i \sim N(0, \sigma_i^2)$, $\sigma_i = 0.5 + 0.35x_i$ 다 — 선형성과 정규성은 성립하고 등분산성만 깨졌다. 이 절의 보기들은 앞 보기의 변수(`model`, `X`)를 이어 쓰고, 연습문제의 「9절 합성자료」가 이것이다.

### 이분산 아래의 s²

<div class="exbox" markdown>

**보기 6.** <span class="diff easy" title="쉬움"></span> 진단에 쓸 모형 준비. 자료는 $x_i \sim U(0,10)$, $y_i = 2 + 1.5x_i + \varepsilon_i$, $\varepsilon_i \sim N(0, \sigma_i^2)$이며 $\sigma_i = 0.5 + 0.35x_i$다. 곧 **이분산이 설계로 들어 있는** 자료다. 잔차 벡터는 모자행렬 $H = X(X^\top X)^{-1}X^\top$로 $\mathbf e = (I - H)\boldsymbol\varepsilon$이다. 아래에서 $p$ 는 절편(intercept)까지 센 계수의 개수(여기서는 $p = 2$)다.

**(1)** 오차분산이 관측마다 $\sigma_i^2$일 때

$$
E[s^2] = \frac{1}{n-p}\sum_{i=1}^n (1 - h_{ii})\,\sigma_i^2
$$

임을 보이시오($h_{ii}$는 $H$의 대각 성분). 등분산이면 익숙한 $E[s^2] = \sigma^2$으로 돌아감을 확인하시오.

**(2)** (1)을 모의실험으로 확인하고, OLS와 가중최소제곱의 기울기 분산을 견주어 **OLS가 얼마를 잃는지** 재시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** $\mathbf e = (I-H)\boldsymbol\varepsilon$에서 출발한다. $I - H$는 **대칭이고 멱등**이므로

    $$
    \mathbf e^\top \mathbf e = \boldsymbol\varepsilon^\top (I-H)^\top (I-H) \boldsymbol\varepsilon = \boldsymbol\varepsilon^\top (I-H) \boldsymbol\varepsilon
    $$

    이다. 이차형식의 기댓값은 $E[\boldsymbol\varepsilon^\top A \boldsymbol\varepsilon] = \operatorname{tr}(A\,\Sigma)$이며, 여기서 $\Sigma = \operatorname{Var}(\boldsymbol\varepsilon) = \operatorname{diag}(\sigma_1^2, \ldots, \sigma_n^2)$이다. 대각행렬과의 곱이므로 대각합은 대각 성분만 모으면 된다.

    $$
    E[\mathbf e^\top \mathbf e] = \operatorname{tr}\big((I-H)\Sigma\big) = \sum_{i=1}^n (1 - h_{ii})\,\sigma_i^2
    $$

    양변을 $n - p$로 나누면 구하는 식이다.

    등분산이면 모든 $\sigma_i^2 = \sigma^2$이므로 $\sigma^2$을 밖으로 빼면 $\sum_i (1-h_{ii}) = n - \operatorname{tr}(H)$가 남는다. **$H$가 멱등이라 대각합이 계수(rank)와 같고 $\operatorname{rank}(H) = \operatorname{rank}(X) = p$이므로** ([A.3절 멱등행렬](../../ch00/linalg_regression/square_matrices/idempotent.md))

    $$
    E[s^2] = \frac{\sigma^2 (n-p)}{n-p} = \sigma^2
    $$

    이다. $n - p$로 나누는 이유가 여기서 나온다.

    **이분산이면 식이 달라진다는 것이 요점이다.** $E[s^2]$은 $\sigma_i^2$의 단순평균이 아니라 $1 - h_{ii}$로 가중한 평균이다. 그리고 OLS가 보고하는 $\widehat{\operatorname{Var}}(\hat\beta_1) = s^2/S_{xx}$는 이 하나의 수로 모든 $\sigma_i^2$을 대신하는데, 참 분산은 $\sum_i c_i^2 \sigma_i^2$($c_i = (x_i - \bar x)/S_{xx}$)이라 **둘이 같을 이유가 없다.**

    **(2) 수치적으로.** 먼저 모형을 적합한다.

    ```python
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm

    rng = np.random.default_rng(7)
    n = 120

    # X는 균등, Y는 X에 선형으로 의존하되 오차의 분산이 X와 함께 커진다.
    # 이렇게 두면 선형성은 성립하고 등분산성만 깨져, 각 진단이 무엇을
    # 잡아내고 무엇을 놓치는지 구분해 볼 수 있다.
    X = rng.uniform(0, 10, n)
    Y = 2.0 + 1.5 * X + rng.normal(0, 0.5 + 0.35 * X, n)

    df = pd.DataFrame({"X": X, "Y": Y})
    model = sm.OLS(Y, sm.add_constant(X)).fit()
    residuals = model.resid
    fitted = model.fittedvalues

    print(f"beta_hat = {model.params.round(4)}")
    print(f"R^2 = {model.rsquared:.4f}")
    ```

    출력:

    ```
    beta_hat = [1.5933 1.5317]
    R^2 = 0.7813
    ```

    기울기 추정값 $1.5317$이 참값 $1.5$에 가깝다. 이분산이 있어도 OLS 추정량 자체는 불편이다. 이제 (1)의 식을 확인한다.

    ```python
    import numpy as np

    # 모자행렬의 대각 h_ii. 멱등성 때문에 합이 계수의 개수 p = 2 다.
    Xd = sm.add_constant(X)
    H = Xd @ np.linalg.inv(Xd.T @ Xd) @ Xd.T
    h = np.diag(H)
    print(f"sum h_ii = {h.sum():.6f}   (p = 2 여야 한다)")
    print(f"h_ii 범위 = [{h.min():.4f}, {h.max():.4f}],  평균 {h.mean():.4f} = p/n")

    # (1) 의 식. 이 자료는 sigma_i 를 우리가 안다.
    sigma = 0.5 + 0.35 * X
    Es2 = ((1 - h) * sigma ** 2).sum() / (n - 2)
    print(f"\nE[s^2] = sum (1-h_ii) sigma_i^2 / (n-2) = {Es2:.4f}")
    print(f"참고: sigma_i^2 의 단순평균            = {(sigma ** 2).mean():.4f}")
    print(f"이번 표본에서 실제로 나온 s^2         = {model.mse_resid:.4f}")

    # 같은 X 를 고정한 채 오차만 20000번 다시 뽑아 E[s^2] 을 직접 재 본다.
    sim = np.random.default_rng(99)
    E = sim.normal(0, 1, (20000, n)) * sigma
    R = E - E @ H.T
    print(f"모의실험이 준 E[s^2]                  = {(R ** 2).sum(axis=1).mean() / (n - 2):.4f}")

    # OLS 와 WLS 의 기울기 분산
    Sxx = ((X - X.mean()) ** 2).sum()
    c = (X - X.mean()) / Sxx
    w = 1 / sigma ** 2
    xbar_w = (w * X).sum() / w.sum()
    var_ols = (c ** 2 * sigma ** 2).sum()
    var_wls = 1 / (w * (X - xbar_w) ** 2).sum()
    print(f"\nSE(b1) OLS = {np.sqrt(var_ols):.6f}")
    print(f"SE(b1) WLS = {np.sqrt(var_wls):.6f}")
    print(f"OLS 의 분산이 WLS 의 {var_ols / var_wls:.3f} 배  (효율 {var_wls / var_ols:.1%})")
    ```

    출력:

    ```
    sum h_ii = 2.000000   (p = 2 여야 한다)
    h_ii 범위 = [0.0083, 0.0329],  평균 0.0167 = p/n

    E[s^2] = sum (1-h_ii) sigma_i^2 / (n-2) = 6.0853
    참고: sigma_i^2 의 단순평균            = 6.0916
    이번 표본에서 실제로 나온 s^2         = 5.5889
    모의실험이 준 E[s^2]                  = 6.0743

    SE(b1) OLS = 0.082525
    SE(b1) WLS = 0.056809
    OLS 의 분산이 WLS 의 2.110 배  (효율 47.4%)
    ```

    **유도한 식이 맞는다.** 공식이 준 $E[s^2] = 6.0853$을 모의실험이 $6.0743$으로 재현한다. 차이 $0.011$은 $20{,}000$회의 몬테카를로(Monte Carlo) 오차 범위다. 대각합도 $\operatorname{tr}(H) = 2.000000$으로 정확히 $p$다.

    $h_{ii}$가 $0.0083$에서 $0.0329$ 사이, 평균이 $p/n = 0.0167$이라 $1 - h_{ii}$가 거의 1이다. 그래서 가중평균 $6.0853$이 단순평균 $6.0916$과 $0.1\%$밖에 차이 나지 않는다. **$n$이 크고 지렛값(leverage)이 고르면 $1-h_{ii}$ 가중은 거의 무해하다.** 지렛값이 큰 점이 섞이면 사정이 달라지고, 그 이야기가 [12.7절 영향점](../diagnostics/influence.md)이다.

    **OLS가 잃는 것은 효율이다.** 가중치를 $w_i = 1/\sigma_i^2$로 올바로 준 [WLS](../../glossary.md#wls)의 기울기 표준오차가 $0.0568$인데 OLS는 $0.0825$다. 분산으로는 $2.11$배이고, 효율로는 $47.4\%$다. **표본의 절반 이상을 버린 것과 같다.** 이것이 "OLS는 더 이상 BLUE가 아니다"라는 말의 크기이며, 이 쪽의 진단들은 모두 이 손실이 일어나고 있는지를 묻는 장치다. 다만 $\sigma_i$를 실제로 아는 일은 드물고, 잘못 추측한 가중치는 오히려 해롭다는 것이 11절의 주제다.

### 깔때기를 수로 — 잔차–적합값 그림

<div class="exbox" markdown>

**보기 7.** <span class="diff easy" title="쉬움"></span> 잔차 대 적합값 그림을 그리시오.

**(1)** 이 그림에 가로로 그은 0 선과 "기울기 없음"이 **왜 자료의 성질이 아닌지** 밝히시오.

**(2)** 눈으로 본 깔때기를 수치로 바꾸어 적으시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 상수항이 있는 OLS의 정규방정식(normal equations)은 $X^\top \mathbf e = \mathbf 0$이다. 설계행렬의 두 열이 $\mathbf 1$과 $\mathbf x$이므로 이것은 두 등식

    $$
    \sum_i e_i = 0,
    \qquad
    \sum_i x_i e_i = 0
    $$

    을 뜻한다. 적합값 $\hat y_i = \hat\beta_0 + \hat\beta_1 x_i$는 이 두 열의 선형결합이므로 $\sum_i \hat y_i e_i = 0$도 따라오고, 첫째 등식과 합치면

    $$
    \operatorname{cov}(\mathbf e, \hat{\mathbf y}) = 0
    $$

    이다. **곧 잔차는 평균이 정확히 0이고 적합값과 상관이 정확히 0이다.** 그림에 그은 빨간 수평선 주위에 점이 모이는 것도, 전체적인 기울기가 없는 것도 자료가 좋아서가 아니라 **적합이 강제한 결과**다. 이 그림에서 읽을 것은 중심선도 기울기도 아니고 오직 **세로 폭이 가로축을 따라 어떻게 변하는가**뿐이다.

    **(2) 수치적으로.**

    ```python
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    # 앞에서 적합한 model 을 그대로 쓴다.
    residuals = model.resid
    fitted = model.fittedvalues

    # 등분산성 진단의 기본 그림이다. 점들의 세로 폭이 왼쪽부터 오른쪽까지
    # 일정해야 한다. 깔때기처럼 벌어지면 분산이 적합값에 따라 커진다는 뜻이다.
    plt.scatter(fitted, residuals, alpha=0.5)
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel('Fitted Values')
    plt.ylabel('Residuals')
    plt.title('Residuals vs. Fitted Values')
    plt.show()

    # 눈으로 본 깔때기를 수치로 바꾼다. 적합값의 사분위로 잘라 잔차의 폭을 잰다.
    q = np.quantile(fitted, [0, 0.25, 0.5, 0.75, 1.0])
    print(f"{'구간':>6}{'n':>5}{'sd(e)':>9}{'평균 sigma_i':>14}")
    for k in range(4):
        sel = (fitted >= q[k]) & (fitted <= q[k + 1])
        print(f"{'Q' + str(k + 1):>6}{sel.sum():>5}{residuals[sel].std(ddof=1):>9.4f}"
              f"{(0.5 + 0.35 * X[sel]).mean():>14.4f}")

    # 세로축의 0 선은 자료가 아니라 적합이 만든 것이다.
    print(f"\n잔차의 합          = {residuals.sum():+.2e}")
    print(f"잔차와 적합값의 상관 = {np.corrcoef(residuals, fitted)[0, 1]:+.2e}")
    ```

    출력:

    ```
        구간    n    sd(e)    평균 sigma_i
        Q1   30   0.7828        0.9259
        Q2   30   1.6717        1.8428
        Q3   30   2.6705        2.6569
        Q4   30   3.4243        3.5777

    잔차의 합          = +4.23e-13
    잔차와 적합값의 상관 = +7.97e-16
    ```

    ![잔차 대 적합값](./img/checking_homoscedasticity_70.png)

    **(1)이 확인된다.** 잔차의 합이 $4 \times 10^{-13}$, 적합값과의 상관이 $8 \times 10^{-16}$으로 둘 다 부동소수점 찌꺼기만 남았다.

    **깔때기를 수로 적으면 이렇다.** 적합값의 사분위로 자르면 잔차의 표준편차가 $0.78 \to 1.67 \to 2.67 \to 3.42$로 단조증가하며, 가장 넓은 구간이 가장 좁은 구간의 **$4.4$배**다. 옆에 적은 참 $\sigma_i$의 구간별 평균 $0.93, 1.84, 2.66, 3.58$과 거의 나란하다. 보통은 $\sigma_i$를 알 수 없고 왼쪽 열만 손에 쥐게 되는데, **그 열만으로도 "폭이 네 배 넘게 벌어진다"는 진단은 충분히 선다.**

    그림이 **가리는 것**도 있다. 첫째, 세로 폭이 변한다는 사실만 보일 뿐 그것이 $x$의 함수인지 $y$의 함수인지는 구별되지 않는다. 단순회귀에서는 $\hat y$가 $x$의 증가함수($\hat\beta_1 = 1.53 > 0$)라 가로축을 $x$로 바꿔도 같은 그림이지만, 다중회귀에서는 둘이 전혀 다른 그림이 된다 — 줄기의 보기 3 이 그 경우다. 둘째, 폭의 변화가 **어느 쪽 꼬리에서 오는지**는 점이 겹쳐 읽기 어렵다. 그 둘을 각각 손보는 것이 보기 8의 브로이시–페이건과 보기 10의 척도–위치 그림이다.

### 상관 하나로 — 브로이시–페이건 검정

<div class="exbox" markdown>

**보기 8.** <span class="diff easy" title="쉬움"></span> 브로이시–페이건 검정

**(1)** 설명변수가 하나뿐일 때 검정통계량이

$$
\mathrm{LM} = n\,\widehat{\operatorname{corr}}\big(e_i^2,\, x_i\big)^2
$$

으로 적힘을 보이시오.

**(2)** 검정을 돌리고 (1)의 식으로 재현한 뒤, $\chi^2_1$에서 p 값을 직접 계산해 보고값과 맞추시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 브로이시–페이건의 보조회귀는 제곱잔차를 설명변수에 회귀시키는 것이다.

    $$
    e_i^2 = \gamma_0 + \gamma_1 x_i + u_i
    $$

    검정통계량은 이 보조회귀의 $\mathrm{LM} = n R_{\text{aux}}^2$이다. 그런데 **상수항이 있는 단순회귀(simple linear regression)에서 $R^2$은 두 변수의 표본상관의 제곱**이다. 반응이 $e_i^2$, 설명변수가 $x_i$이므로

    $$
    R_{\text{aux}}^2 = \widehat{\operatorname{corr}}\big(e_i^2,\, x_i\big)^2
    $$

    이고 따라서 $\mathrm{LM} = n\,\widehat{\operatorname{corr}}(e_i^2, x_i)^2$이다. **검정이 묻는 것은 결국 "잔차의 크기가 $x$와 함께 움직이는가" 하나뿐**이며, 그 움직임을 상관계수 하나로 요약한 것이다.

    여기서 검정의 한계도 보인다. 상관은 **직선 관계**만 잡는다. $\sigma_i^2$이 $x$에 대해 U자로 움직이면 — 가운데서 작고 양끝에서 크면 — $e_i^2$과 $x$의 상관이 0에 가까워 브로이시–페이건이 아무것도 보지 못한다. 보기 9의 화이트 검정이 $x^2$을 넣는 이유가 이것이다.

    자유도는 보조회귀의 설명변수 개수, 곧 $p_{\text{aux}} = 1$이므로 $\mathrm{LM} \sim \chi^2_1$이다.

    **(2) 수치적으로.**

    ```python
    from statsmodels.stats.diagnostic import het_breuschpagan

    # Breusch-Pagan 검정: 잔차의 제곱을 설명변수에 회귀해, 설명되는 몫이
    # 있는지를 본다. p 값이 작으면 등분산을 기각한다.
    # 분산이 설명변수의 선형함수로 커지는 경우를 잘 잡아낸다.
    bp_test = het_breuschpagan(model.resid, model.model.exog)
    labels = ['LM Statistic', 'LM p-value', 'F-Statistic', 'F p-value']
    for label, value in zip(labels, bp_test):
        print(f'{label}: {value:.4f}')
    ```

    출력:

    ```
    LM Statistic: 25.4256
    LM p-value: 0.0000
    F-Statistic: 31.7235
    F p-value: 0.0000
    ```

    `:.4f` 로 찍으면 p 값이 그냥 $0.0000$이 된다. 보조회귀를 직접 만들어 (1)의 식과 맞추고 p 값도 제대로 적어 본다.

    ```python
    import numpy as np
    import statsmodels.api as sm
    from scipy.stats import chi2

    e = model.resid
    Xd = model.model.exog

    # 보조회귀: e^2 을 상수와 X 에 회귀시킨다.
    aux = sm.OLS(e ** 2, Xd).fit()
    print(f"보조회귀 R^2      = {aux.rsquared:.10f}")
    print(f"단순회귀이므로 corr(e^2, X)^2 = {np.corrcoef(e ** 2, Xd[:, 1])[0, 1] ** 2:.10f}")
    print(f"LM = n R^2        = {len(e) * aux.rsquared:.10f}")
    print(f"statsmodels 의 LM = {het_breuschpagan(e, Xd)[0]:.10f}")
    print(f"\np = chi2(1).sf(LM) = {chi2.sf(len(e) * aux.rsquared, 1):.4e}")
    print(f"보조회귀의 F       = {aux.fvalue:.4f},  p = {aux.f_pvalue:.4e}")
    ```

    출력:

    ```
    보조회귀 R^2      = 0.2118803813
    단순회귀이므로 corr(e^2, X)^2 = 0.2118803813
    LM = n R^2        = 25.4256457519
    statsmodels 의 LM = 25.4256457519

    p = chi2(1).sf(LM) = 4.5977e-07
    보조회귀의 F       = 31.7235,  p = 1.2258e-07
    ```

    **(1)의 식이 소수점 열째 자리까지 맞는다.** 보조회귀의 $R^2$과 $\widehat{\operatorname{corr}}(e^2, x)^2$이 같은 $0.2118803813$이고, $120 \times 0.21188 = 25.4256$이 `statsmodels`의 LM과 일치한다.

    **p 값은 $4.6 \times 10^{-7}$이다.** $0.0000$이라고 적는 것보다 이렇게 적는 쪽이 낫다. 오차의 표준편차를 $0.5 + 0.35x$로 만들어 넣었으니 기각이 옳은 판정이며, $\mathrm{LM} = 25.43$은 $\chi^2_1$의 기준으로 매우 큰 값이다.

    LM과 F 가운데 어느 것을 쓸까. 둘은 같은 보조회귀의 두 요약이며, $\mathrm{LM}$은 점근 $\chi^2$에 기대고 F는 $u_i$의 정규성(normality)을 빌려 유한표본 분포를 쓴다. 제곱잔차 $e_i^2$은 정규와 거리가 멀므로 F의 근거도 정확하지는 않다. 여기서는 $p = 1.2 \times 10^{-7}$과 $4.6 \times 10^{-7}$으로 둘 다 압도적이라 선택이 결론을 바꾸지 않는다. **경계 근처에서 둘이 갈리면 그것 자체가 "표본이 작아 어느 쪽도 믿기 어렵다"는 신호로 읽어야 한다.**

### 자유도 한 칸의 값 — 화이트 검정

<div class="exbox" markdown>

**보기 9.** <span class="diff easy" title="쉬움"></span> 화이트 검정. 설명변수가 $x$ 하나뿐이므로 화이트의 보조회귀는 상수와 $x$에 $x^2$만 더한 것이 된다(교차항을 만들 상대가 없다).

**(1)** 화이트의 보조회귀는 브로이시–페이건의 보조회귀를 **포함**한다. 그러므로 $R^2_{\text{화이트}} \ge R^2_{\text{BP}}$이고 $\mathrm{LM}_{\text{화이트}} \ge \mathrm{LM}_{\text{BP}}$임을 설명하시오. 그런데도 화이트의 p 값이 더 클 수 있는 까닭은 무엇인가.

**(2)** 두 검정을 나란히 돌려 (1)을 수치로 확인하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 브로이시–페이건의 보조회귀는 $e_i^2$을 $\{1, x_i\}$에 회귀시키고, 화이트의 것은 $\{1, x_i, x_i^2\}$에 회귀시킨다. 뒤의 열공간이 앞의 것을 **포함**하므로, 최소제곱이 더 넓은 공간에서 더 가깝거나 같은 점을 찾는다. 잔차제곱합은 늘 수 없고 총제곱합은 그대로이므로

    $$
    R^2_{\text{화이트}} \ge R^2_{\text{BP}}
    \quad\Longrightarrow\quad
    \mathrm{LM}_{\text{화이트}} = nR^2_{\text{화이트}} \ \ge\ nR^2_{\text{BP}} = \mathrm{LM}_{\text{BP}}
    $$

    이다. **통계량은 줄지 않는다.** 변수를 넣어서 $R^2$이 줄어드는 일은 없기 때문이다.

    그런데 **기준도 함께 커진다.** 자유도가 $1$에서 $2$로 늘어 $\chi^2_2$로 재게 되고, $\chi^2_2$는 $\chi^2_1$보다 오른쪽으로 밀린 분포다. 그러므로 통계량이 늘어난 양이 자유도 한 칸의 값어치에 못 미치면 **p 값이 오히려 커진다.** 이것이 "항이 많아지는 만큼 검정력이 흩어진다"는 말의 정확한 내용이다.

    참 분산이 $x$의 **단조**함수인 자료에서는 $x^2$ 항이 보탤 것이 거의 없으므로 이 손해만 남는다. 반대로 $\sigma_i^2$이 U자꼴이면 $x^2$이 결정적이 되어 화이트만 잡아낸다. **어느 검정이 좋은가는 이분산의 모양에 달려 있고, 그것을 모르는 것이 애초의 문제다.**

    **(2) 수치적으로.** 화이트 검정은 `het_white` 한 줄이고, 설명변수의 제곱과 교차항까지 넣어 회귀한다. 보조회귀를 직접 만들어 확인하고 두 검정을 나란히 둔다.

    ```python
    import numpy as np
    import statsmodels.api as sm
    from scipy.stats import chi2
    from statsmodels.stats.diagnostic import het_breuschpagan, het_white

    e = model.resid
    Xd = model.model.exog

    # White 의 보조회귀는 상수, X, X^2 이다. 설명변수가 하나뿐이라 교차항은 없다.
    Z = np.column_stack([np.ones(len(e)), Xd[:, 1], Xd[:, 1] ** 2])
    auxw = sm.OLS(e ** 2, Z).fit()
    print(f"White 보조회귀 R^2 = {auxw.rsquared:.10f}")
    print(f"LM = n R^2         = {len(e) * auxw.rsquared:.10f}")
    print(f"statsmodels 의 LM  = {het_white(e, Xd)[0]:.10f}")

    bp = het_breuschpagan(e, Xd)[0]
    wh = het_white(e, Xd)[0]
    print(f"\n{'검정':>14}{'LM':>10}{'df':>5}{'p':>13}")
    print(f"{'Breusch-Pagan':>14}{bp:>10.4f}{1:>5}{chi2.sf(bp, 1):>13.3e}")
    print(f"{'White':>14}{wh:>10.4f}{2:>5}{chi2.sf(wh, 2):>13.3e}")
    print(f"\nLM 은 {wh - bp:.4f} 커졌지만 p 값은 {chi2.sf(wh, 2) / chi2.sf(bp, 1):.1f} 배 커졌다")
    ```

    출력:

    ```
    White 보조회귀 R^2 = 0.2185443843
    LM = n R^2         = 26.2253261126
    statsmodels 의 LM  = 26.2253261126

                검정        LM   df            p
     Breusch-Pagan   25.4256    1    4.598e-07
             White   26.2253    2    2.019e-06

    LM 은 0.7997 커졌지만 p 값은 4.4 배 커졌다
    ```

    **(1)의 두 주장이 모두 확인된다.** $R^2$이 $0.21188 \to 0.21854$로 커져 $\mathrm{LM}$이 $25.4256 \to 26.2253$으로 올라갔지만, 자유도가 한 칸 늘어 p 값은 $4.6 \times 10^{-7} \to 2.0 \times 10^{-6}$으로 **$4.4$배 커졌다.** $x^2$ 항이 설명한 추가분이 $R^2$으로 $0.0067$, $\mathrm{LM}$으로 $0.80$인데, $\chi^2$에서 자유도 한 칸은 평균 $1$만큼의 값어치가 있으므로 수지가 맞지 않는다.

    이 자료는 $\sigma_i = 0.5 + 0.35x_i$로 **$x$의 1차함수**라 브로이시–페이건이 정확히 겨냥한 모양이다. 그러니 화이트가 손해를 보는 것이 당연하고, 두 검정의 비교로 읽을 일이 아니다. **읽을 것은 둘 다 압도적으로 기각한다는 사실뿐이며**, 이분산의 형태를 모르는 실제 상황에서는 두 검정을 함께 돌려 보는 편이 안전하다.

### 평활선 높이의 비 — 척도–위치 그림

<div class="exbox" markdown>

**보기 10.** <span class="diff easy" title="쉬움"></span> 척도–위치 그림

**(1)** 세로축이 $|r_i|$도 $r_i^2$도 아니고 $\sqrt{|r_i|}$인 까닭을 말하고, 표준정규 $Z$에 대해 세 변환의 왜도를 재어 확인하시오.

**(2)** 그림을 그리고, 평활선이 올라간 **크기**를 $\sigma$의 비로 번역해 참값과 맞추시오.

</div>

??? success "풀이"

    **(1) 왜 제곱근인가.** 등분산 아래에서 $r_i$는 대략 표준정규이므로 $|r_i|$는 **반정규**가 되는데, 이 분포는 0에서 잘려 오른쪽 꼬리가 길다(양의 왜도). 왜도가 큰 세로축에 평활선을 얹으면 몇몇 큰 값이 선을 끌어올려 추세를 왜곡한다. $r_i^2$은 사정이 더 나쁘다. $\chi^2_1$이라 왜도가 훨씬 심하다.

    $\sqrt{|r_i|}$를 쓰는 것은 그 왜도를 거의 없애기 위한 변환이며, 추세를 읽기 좋은 쪽으로 바꾸는 것 말고 다른 뜻은 없다. 세로축이 무슨 양을 재는지는 간단하다. $e_i$의 표준편차가 $\sigma_i$면

    $$
    E\big[\sqrt{|r_i|}\big] = E\big[\sqrt{|Z|}\big] \cdot \sqrt{\sigma_i / s}
    $$

    이므로 **세로축은 $\sqrt{\sigma_i}$에 비례한다.** 평활선의 두 값의 비를 제곱하면 그 자리의 $\sigma$의 비가 된다는 뜻이고, (2)에서 그것을 쓴다.

    **(2) 수치적으로.**

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    residuals = model.resid
    fitted = model.fittedvalues

    # 척도-위치 그림은 부호를 없애고 크기만 본다. 제곱근을 씌워 큰 값이
    # 그림을 독차지하지 않게 한다.
    standardized_residuals = (residuals - np.mean(residuals)) / np.std(residuals)

    plt.scatter(fitted, np.sqrt(np.abs(standardized_residuals)), alpha=0.5)
    plt.xlabel('Fitted Values')
    plt.ylabel('√|Standardized Residuals|')
    plt.title('Scale-Location Plot')

    # 눈으로만 판단하기 어려우므로 평활선을 얹는다. 이 선이 평평하면
    # 등분산이고, 올라가거나 내려가면 분산이 적합값에 따라 달라진다는 뜻이다.
    from statsmodels.nonparametric.smoothers_lowess import lowess
    smooth = lowess(np.sqrt(np.abs(standardized_residuals)), fitted, frac=0.6)
    plt.plot(smooth[:, 0], smooth[:, 1], color='red', linewidth=2)
    plt.show()

    # (1) 제곱근이 왜 필요한가. 표준정규 Z 로 세 변환의 왜도를 잰다.
    z = np.random.default_rng(0).normal(size=2_000_000)
    from scipy.stats import skew
    print(f"왜도:  |Z| = {skew(np.abs(z)):.4f},  "
          f"sqrt|Z| = {skew(np.sqrt(np.abs(z))):.4f},  Z^2 = {skew(z ** 2):.4f}")

    # (2) 평활선이 얼마나 올라갔는가. 세로축이 sqrt 척도이므로 제곱하면 sd 비가 된다.
    y0, y1 = smooth[0, 1], smooth[-1, 1]
    print(f"\n평활선 왼쪽 끝 {y0:.4f}  →  오른쪽 끝 {y1:.4f}")
    print(f"비 {y1 / y0:.4f},  제곱하면 {(y1 / y0) ** 2:.4f}  (sd 의 비로 읽는다)")

    b0, b1 = model.params
    x0, x1 = (smooth[0, 0] - b0) / b1, (smooth[-1, 0] - b0) / b1
    print(f"같은 자리의 참 sigma = {0.5 + 0.35 * x0:.4f}, {0.5 + 0.35 * x1:.4f}  "
          f"→ 비 {(0.5 + 0.35 * x1) / (0.5 + 0.35 * x0):.4f}")

    # 간단 표준화와 내부 스튜던트화 잔차의 차이
    ri = model.get_influence().resid_studentized_internal
    print(f"\n두 표준화의 최대 차이 = {np.abs(standardized_residuals - ri).max():.4f}")
    ```

    출력:

    ```
    왜도:  |Z| = 0.9971,  sqrt|Z| = 0.0852,  Z^2 = 2.8321

    평활선 왼쪽 끝 0.4066  →  오른쪽 끝 1.1431
    비 2.8111,  제곱하면 7.9021  (sd 의 비로 읽는다)
    같은 자리의 참 sigma = 0.5131, 3.9843  → 비 7.7655

    두 표준화의 최대 차이 = 0.0206
    ```

    ![척도–위치 그림](./img/checking_homoscedasticity_183.png)

    **제곱근의 효과가 수로 보인다.** 왜도가 $|Z|$에서 $0.997$, $Z^2$에서 $2.832$인데 $\sqrt{|Z|}$에서는 $0.085$로 **거의 대칭**이 된다. 세 변환 가운데 제곱근만이 평활선을 믿을 만하게 만든다.

    **평활선이 $0.4066$에서 $1.1431$로 올라간다.** 비는 $2.81$이고, (1)에서 본 대로 세로축이 $\sqrt{\sigma}$ 척도이므로 제곱한 $7.90$이 $\sigma$의 비다. 같은 자리의 참값이 $0.513$과 $3.984$로 비가 $7.77$이니 **$2\%$ 안에서 맞는다**($7.902/7.766 = 1.018$). 남은 차이는 lowess가 끝점에서 가지는 편향과 $n = 120$의 표집 변동이다.

    보기 7의 사분위 표가 $\sigma$의 비를 $4.4$로, 여기서는 $7.9$로 읽은 것이 어긋나 보이지만 둘은 다른 양을 잰 것이다. 사분위 표는 **구간 안의 평균 $\sigma$**를 비교하고(가장 왼쪽 구간의 평균이 이미 $0.93$이다), 평활선은 **양 끝점**을 비교한다. 참값으로 같은 두 양을 재면 $3.578/0.926 = 3.9$와 $7.77$이므로 각각 제 짝에 가깝다. **"몇 배"를 말할 때 어느 지점끼리의 비인지 밝히지 않으면 두 배 가까이 달라진다.**

    마지막으로 표준화 방식. 간단한 $e_i/\hat{\operatorname{sd}}(e)$와 엄밀한 $e_i/(s\sqrt{1-h_{ii}})$의 차이가 이 자료에서 최대 $0.0206$뿐이다. 보기 6에서 본 대로 $h_{ii}$가 $0.0083$–$0.0329$로 작아 $\sqrt{1-h_{ii}}$가 1에 붙어 있기 때문이다. **지렛값이 큰 점이 있으면 이 차이가 커지며**, 그때는 3절의 쪽지 「내부 스튜던트화 잔차」대로 지렛값을 반영한 표준화를 써야 한다.

---

## 10. 보충 — 등분산 자료가 그리는 그림

3절의 그림은 줄기의 M2 에, 9절의 그림은 보기 6 의 이분산 자료에 대었다. 둘 다 무늬가 **있을** 때의 모습이다. 그러나 「무늬가 있다」는 판정은 **무늬가 없을 때**의 모습과 견주어야 선다. 잔차 그림 한 장을 놓고 무늬가 있다 없다를 눈으로 판정하는 일이 회귀 점검의 첫 단계이고, 그 판정에 따라 변수를 변환하거나 로버스트 표준오차로 갈아타거나 모형을 바꾸게 된다. 그런데 눈은 **없는 무늬도 본다.**

등분산으로 **일부러 만든** 자료 $50$ 개에 직선을 맞추고 잔차–적합값 그림을 보면 폭이 들쭉날쭉하다. 적합값 사분위로 잘라 재면(보기 12 의 자료다) 잔차의 표준편차가 $1.6495$, $2.7632$, $3.2007$, $2.1579$ 로 가운데가 가장 넓다. 가장 넓은 칸이 가장 좁은 칸의 $1.94$ 배이니 깔때기라고 읽고 싶어진다.

그런데 그 들쭉날쭉함은 자료가 아니라 **칸이 작아서** 생긴 것이다. 표준편차를 $m$ 개로 재면 그 수 자체의 상대오차가 대략 $1/\sqrt{2m}$ 인데, 사분위로 자르면 칸마다 열두엇뿐이라 $1/\sqrt{25} = 0.20$, 곧 $20\%$ 다. 넷이 그만큼씩 흔들리면 $1.9$ 배 차이는 흔히 나온다. 수로 물어보면 답이 분명하다 — $\lvert e \rvert$ 와 적합값의 상관이 $0.1255$ 이고 등분산 검정이 $p = 0.4180$ 이다.

그림에 있는 무늬와 그림에서 **없는 것을 본** 것을 눈만으로는 가릴 수 없다.

<figure markdown>
![두 칸짜리 그림. 왼쪽은 등분산으로 만든 자료 50 개를 2 만 번 반복해 사분위 네 칸의 잔차 표준편차의 최대 대 최소 비를 모은 히스토그램으로, 중앙값이 1.53 이고 1.94 배를 넘는 일이 14.1 퍼센트다. 오른쪽은 표본이 커질수록 그 비의 95 번째 백분위가 2.24 에서 1.14 로 가라앉는 곡선이다](./img/eye_sees_funnels.png){ width="980" }
  <figcaption markdown>**왼쪽.** 등분산으로 **일부러 만든** 자료에서 같은 셈을 $20{,}000$ 번 해 보면, 사분위 네 칸의 잔차 표준편차 비가 중앙값 $1.53$ 배이고 위에서 본 $1.94$ 배를 넘는 일이 **$14.1\%$** 다. 일곱 번에 한 번은 그만큼 벌어진다는 뜻이니, $1.94$ 는 깔때기의 증거가 되지 못한다. **오른쪽.** 그 비가 가라앉으려면 칸이 커져야 한다 — $n = 50$ 에서 $95$ 번째 백분위가 $2.24$ 인데 $n = 1{,}600$ 에서 $1.14$ 가 된다. 표준편차를 $m$ 개로 재면 그 수 자체의 상대오차가 $1/\sqrt{2m}$ 이기 때문이다. **눈으로 보는 들쭉날쭉함은 이 분포와 맞대어야 뜻이 생긴다.**</figcaption>
</figure>

그러면 「무늬가 없다」를 수로 어떻게 판정하는가. 아래 보기 셋이 등분산으로 만든 자료에서 기준선을 세운다. 보기 11 은 잔차–적합값 그림의 무늬를 세 수로 재고, 보기 12 는 위의 사분위 폭을 따지며, 보기 13 은 척도–위치 그림이 **어느 높이에** 평평하게 놓여야 하는지 구한다. 이분산 자료의 보기 7·10 과 나란히 놓고 읽으면 된다.

<div class="exbox" markdown>

**보기 11.** <span class="diff easy" title="쉬움"></span> 모형이 잘 맞을 때의 잔차. `make_regression(n_samples=100, n_features=1, noise=10)`은 $x_i \sim N(0,1)$, $y_i = \beta x_i + \varepsilon_i$, $\varepsilon_i \sim N(0, 10^2)$인 자료를 만든다(절편(intercept)은 0이다).

**(1)** 그림을 보기 **전에** 잔차가 들어갈 띠의 폭을 계산하시오. $E[\sum_i e_i^2] = (n-p)\sigma^2$을 써서($p$ 는 절편을 포함한 계수의 수로, 여기서는 $p = 2$ 다) 잔차제곱평균의 이론값을 구하고, $\pm 2\hat\sigma$ 밖에 놓일 점이 몇 개쯤일지 말하시오. 또 모집단 $R^2$을 $\beta$와 $\sigma$로 적으시오.

**(2)** "무늬가 없다"를 눈이 아니라 **수로** 판정하는 방법 셋을 세우고 확인하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 보기 6에서 $E[\mathbf e^\top \mathbf e] = \operatorname{tr}((I-H)\Sigma)$를 보였다. 등분산이면 $\Sigma = \sigma^2 I$이고 $\operatorname{tr}(I - H) = n - p$이므로

    $$
    E\!\left[\frac{1}{n}\sum_i e_i^2\right] = \frac{(n-p)\sigma^2}{n} = \frac{98 \times 100}{100} = 98
    $$

    이다. 곧 잔차의 제곱평균이 $98$ 근처, 제곱근으로 $9.90$ 근처여야 한다. **참 $\sigma = 10$보다 조금 작다.** 두 모수를 적합하느라 잔차가 그만큼 수축했기 때문이다.

    $\hat\sigma = \sqrt{\text{SSE}/(n-p)}$는 이 수축을 되돌린 값이므로 $\sigma$를 겨냥한다. 오차가 정규이면 표준화 잔차가 대략 표준정규이므로 $\pm 2\hat\sigma$ 밖에 놓일 점은 $100 \times 0.0455 \approx 5$개가 기댓값이다. 다만 잔차는 서로 독립이 아니고 분산도 $\sigma^2(1-h_{ii})$로 조금씩 다르므로 이 수는 근사다.

    모집단 $R^2$은 신호 대 전체의 비다. $\operatorname{Var}(x) = 1$이므로

    $$
    R^2_{\text{pop}} = \frac{\beta^2 \operatorname{Var}(x)}{\beta^2\operatorname{Var}(x) + \sigma^2} = \frac{\beta^2}{\beta^2 + 100}
    $$

    이다.

    **(2) 무늬 없음을 재는 세 가지.** 잔차 그림에서 눈이 찾는 것은 셋이고, 각각에 대응하는 수가 있다.

    | 눈이 보는 것 | 수로 재면 | 기댓값 |
    |---|---|---|
    | 전체 기울기 | $\operatorname{corr}(e, \hat y)$ | **항등적으로 0** |
    | 깔때기 | $\operatorname{corr}(\lvert e \rvert, \hat y)$ | 0 근처 |
    | 곡률 | $e$를 $\hat y, \hat y^2$에 회귀한 2차항 | 유의하지 않음 |

    첫 줄이 항등적으로 0인 것은 정규방정식(normal equations) 때문이며(보기 7), **그러므로 기울기는 볼 필요가 없다.** 읽을 것은 둘째와 셋째 줄뿐이다.

    자료를 만들어 적합하고, 참값과 세 판정을 수로 확인한다. 이 자료의 그림은 보기 13 이 같은 시드로 그린다.

    ```python
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from sklearn.datasets import make_regression

    # 모형이 잘 맞는 경우다. make_regression 은 참 계수까지 돌려준다.
    np.random.seed(0)
    X, y, true_coef = make_regression(n_samples=100, n_features=1, noise=10, coef=True)
    data = pd.DataFrame({'X': X.flatten(), 'y': y})
    model = sm.OLS(data['y'], sm.add_constant(data['X'])).fit()
    n, p, sigma = 100, 2, 10.0

    print(f"참 기울기 = {true_coef:.4f},   적합값 = {model.params.iloc[1]:.4f}")
    print(f"참 절편   = 0.0000,   적합값 = {model.params.iloc[0]:.4f}")
    print(f"모집단 R^2 = {true_coef ** 2 / (true_coef ** 2 + sigma ** 2):.4f},"
          f"   표본 R^2 = {model.rsquared:.4f}")

    e = model.resid.values
    print(f"\n잔차제곱평균의 이론값 sigma^2 (n-p)/n = {sigma ** 2 * (n - p) / n:.3f}")
    print(f"실측 = {(e ** 2).mean():.3f}")
    print(f"sigma_hat = sqrt(SSE/(n-p)) = {np.sqrt(model.mse_resid):.4f}")
    print(f"|e| > 2 sigma_hat 인 점의 개수 = {(np.abs(e) > 2 * np.sqrt(model.mse_resid)).sum()} / {n}")

    # "무늬 없음" 을 눈 대신 수로 판정한다
    f = model.fittedvalues.values
    print(f"\ncorr(e, fitted)  = {np.corrcoef(e, f)[0, 1]:+.2e}   (항등적으로 0)")
    print(f"corr(|e|, fitted) = {np.corrcoef(np.abs(e), f)[0, 1]:+.4f}   (등분산)")
    aux = sm.OLS(e, sm.add_constant(np.column_stack([f, f ** 2]))).fit()
    print(f"e 를 fitted, fitted^2 에 회귀한 2차항의 p = {aux.pvalues[2]:.4f}   (선형성)")
    ```

    출력:

    ```
    참 기울기 = 42.3855,   적합값 = 42.6194
    참 절편   = 0.0000,   적합값 = -0.8142
    모집단 R^2 = 0.9473,   표본 R^2 = 0.9417

    잔차제곱평균의 이론값 sigma^2 (n-p)/n = 98.000
    실측 = 114.171
    sigma_hat = sqrt(SSE/(n-p)) = 10.7936
    |e| > 2 sigma_hat 인 점의 개수 = 2 / 100

    corr(e, fitted)  = -1.94e-15   (항등적으로 0)
    corr(|e|, fitted) = +0.0223   (등분산)
    e 를 fitted, fitted^2 에 회귀한 2차항의 p = 0.4335   (선형성)
    ```

    **참값과 적합값이 잘 맞는다.** 기울기 $42.619$ 대 참값 $42.3855$, 모집단 $R^2$ $0.9473$ 대 표본 $0.9417$이다.

    **잔차제곱평균은 이론값보다 크게 나왔다.** $98$을 예상했는데 $114.17$이다. $\hat\sigma = 10.79$로 참 $\sigma = 10$보다 $8\%$ 크다는 뜻이다. $\hat\sigma^2$의 상대표준편차가 $\sqrt{2/(n-p)} = \sqrt{2/98} = 0.143$이고 실제 불일치가 $16.5\%$이므로 $1.15$ 표준편차 거리다. $\hat\sigma$ 자체의 상대표준편차는 그 절반인 $7\%$이니, **한 표본에서 $\hat\sigma$가 $\pm 7\%$씩 흔들리는 것이 정상이며**, 잔차 띠의 폭을 보고 $\sigma$를 눈으로 읽을 때 기억해 둘 일이다.

    $\pm 2\hat\sigma$ 밖의 점이 $2$개로 기댓값 $5$보다 적다. $100$개 가운데 $5$개를 기대할 때의 표준편차가 $\sqrt{100 \times 0.0455 \times 0.9545} = 2.1$이므로 역시 흔한 일이다. 띠의 폭을 $\hat\sigma$로 재면 이미 부풀려진 척도를 쓰는 셈이라 바깥 점이 더 적게 세어지는 쪽으로 기운다.

    **세 판정이 모두 깨끗하다.** $\operatorname{corr}(e, \hat y)$가 $-1.9 \times 10^{-15}$로 항등적 0이고, $\operatorname{corr}(\lvert e\rvert, \hat y) = 0.0223$으로 깔때기가 없으며, 2차항의 $p = 0.4335$로 곡률도 없다. **이 세 수가 등분산 자료의 기준선이다.**

<div class="exbox" markdown>

**보기 12.** <span class="diff easy" title="쉬움"></span> 회귀·잔차 그림 함수. `generate_data()`는 $x_i \sim N(0,1)$, $y_i = 1 + 2x_i + 3u_i$, $u_i \sim N(0,1)$인 자료를 $n = 50$개 만든다. 곧 참 절편 $1$, 참 기울기 $2$, 참 $\sigma = 3$이다.

**(1)** 아래 세 함수를 만들어 적합하고, 추정값이 참값에서 **몇 표준오차** 떨어져 있는지 재시오. 참 표준오차는 $\sigma/\sqrt{S_{xx}}$로 계산할 수 있다.

**(2)** 그림을 "깔때기"로 읽어도 되는가. 적합값 사분위별 잔차의 폭과 브로이시–페이건 검정으로 판정하시오.

</div>

??? success "풀이"

    **(1) 적합과 참값.** 이 자료는 등분산이므로 참 표준오차가 닫힌 꼴로 나온다.

    $$
    \operatorname{SE}(\hat\beta_1) = \frac{\sigma}{\sqrt{S_{xx}}},
    \qquad S_{xx} = \sum_i (x_i - \bar x)^2
    $$

    $\sigma = 3$을 알고 있으므로 $S_{xx}$만 자료에서 재면 된다.

    ```python
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.linear_model import LinearRegression

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    def generate_data(n=50, noise_level=3.0, seed=0):
        """기울기 2 의 직선 자료를 만든다. noise_level 로 잡음 크기를 조절한다."""
        np.random.seed(seed)
        x = np.random.randn(n, 1)
        x.sort(axis=0)
        noise = np.random.normal(0, 1, size=x.shape)
        y = (1 + 2 * x + noise_level * noise).reshape((-1,))
        return x, y

    def perform_regression(x, y):
        """최소제곱으로 적합하고 예측값까지 돌려준다."""
        model = LinearRegression()
        model.fit(x, y)
        y_pred = model.predict(x)
        return model, y_pred

    def plot_regression_and_residuals(x, y, y_pred):
        """회귀 그림과 잔차 그림을 나란히 그린다. 아래에서 반복해 쓴다."""
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 3))

        ax0.plot(x, y, 'o', label="Data")
        ax0.plot(x, y_pred, '-b', label="Predicted")
        ax0.set_title('Regression Plot')
        ax0.legend()

        ax1.plot(x, y - y_pred, 'o', label="Residuals")
        ax1.set_title('Residual Plot')
        ax1.legend()

        for ax in (ax0, ax1):
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_position("zero")

        plt.tight_layout()
        plt.show()

    x, y = generate_data()
    model, y_pred = perform_regression(x, y)
    plot_regression_and_residuals(x, y, y_pred)
    ```

    ![직선 자료에 직선 적합](./img/residuals_99.png)

    ```python
    import numpy as np
    import statsmodels.api as sm

    e = y - y_pred
    xf = x.ravel()
    Sxx = ((xf - xf.mean()) ** 2).sum()

    print(f"참값 (절편, 기울기) = (1, 2)")
    print(f"적합값              = ({model.intercept_:.4f}, {model.coef_[0]:.4f})")
    print(f"참 SE(기울기) = sigma/sqrt(S_xx) = {3 / np.sqrt(Sxx):.4f}   (S_xx = {Sxx:.3f})")
    print(f"(b1 - 2)/SE = {(model.coef_[0] - 2) / (3 / np.sqrt(Sxx)):+.3f}")

    print(f"\n잔차제곱평균 이론 sigma^2 (n-p)/n = {9 * 48 / 50:.3f},  실측 {(e ** 2).mean():.3f}")

    # 정말 깔때기인가. 적합값 사분위로 잘라 잔차의 폭을 잰다.
    q = np.quantile(y_pred, [0, 0.25, 0.5, 0.75, 1.0])
    print()
    for k in range(4):
        sel = (y_pred >= q[k]) & (y_pred <= q[k + 1])
        print(f"  Q{k + 1}: n = {sel.sum()}, sd(e) = {e[sel].std(ddof=1):.4f}")
    print(f"\ncorr(|e|, fitted) = {np.corrcoef(np.abs(e), y_pred)[0, 1]:+.4f}")
    from statsmodels.stats.diagnostic import het_breuschpagan
    lm, p = het_breuschpagan(e, sm.add_constant(xf))[:2]
    print(f"Breusch-Pagan: LM = {lm:.4f}, p = {p:.4f}")

    # 시드를 바꾸어 400번 반복하면 기울기는 2 둘레에 모인다.
    slopes = []
    for s in range(400):
        xs, ys = generate_data(seed=s)
        slopes.append(perform_regression(xs, ys)[0].coef_[0])
    print(f"\n시드 400개의 기울기: 평균 {np.mean(slopes):.4f}, 표준편차 {np.std(slopes):.4f}")
    ```

    출력:

    ```
    참값 (절편, 기울기) = (1, 2)
    적합값              = (0.8125, 2.8868)
    참 SE(기울기) = sigma/sqrt(S_xx) = 0.3769   (S_xx = 63.340)
    (b1 - 2)/SE = +2.352

    잔차제곱평균 이론 sigma^2 (n-p)/n = 8.640,  실측 5.770

      Q1: n = 13, sd(e) = 1.6495
      Q2: n = 12, sd(e) = 2.7632
      Q3: n = 12, sd(e) = 3.2007
      Q4: n = 13, sd(e) = 2.1579

    corr(|e|, fitted) = +0.1255
    Breusch-Pagan: LM = 0.6560, p = 0.4180

    시드 400개의 기울기: 평균 1.9988, 표준편차 0.4458
    ```

    **(1)의 답: 이 표본은 꽤 빗나갔다.** 기울기 추정값이 $2.887$로 참값 $2$에서 참 표준오차의 $2.35$배 떨어져 있다. $\hat\sigma$도 작게 나왔다. 잔차제곱평균이 $5.770$으로 이론값 $8.640$의 $2/3$다. 까닭은 둘이다. 이 시드가 뽑은 잡음 $u_i$의 표본표준편차가 $0.876$으로 참값 $1$보다 작았고, 게다가 $\operatorname{corr}(u, x) = 0.384$로 $x$와 같은 방향으로 기울어 **그 몫이 기울기에 흡수되었다.** 잡음의 제곱합(sum of squares)이 $338.3$(기대 $441$)인데 적합 뒤에는 $288.5$(기대 $432$)만 남은 것이 흡수된 양이다.

    시드를 $400$개 바꾸어 보면 기울기의 평균이 $1.9988$로 참값 $2$에 맞는다. **추정은 불편이고, 다만 이 한 표본이 $2.35$ 표준오차 쪽에 떨어졌을 뿐**이다(양측으로 $P = 0.019$, 쉰 번에 한 번쯤 일어나는 일이다). 시드 간 표준편차 $0.4458$은 이 표본의 참 [SE](../../glossary.md#se) $0.3769$보다 조금 큰데, $S_{xx}$ 자체가 표본마다 달라지기 때문이다.

    **(2)의 답: 깔때기가 아니다.** 적합값 사분위별 잔차의 표준편차가 $1.65, 2.76, 3.20, 2.16$으로 **단조가 아니다.** 가운데가 가장 넓고 양끝이 좁은 모양인데, 이것은 이분산이 아니라 **작은 칸 네 개로 나누어 쟀을 때 으레 나오는 벌어짐**이다(연습문제 21 이 그 크기를 잰다 — 지렛값이 주는 체계적 차이는 $6\%$ 에 그쳐 $1.65$ 대 $3.20$ 을 설명하지 못한다). 구간당 $12$–$13$개로 센 표준편차의 상대오차가 $1/\sqrt{2 \times 12} = 20\%$나 되므로 이 정도 들쭉날쭉은 잡음이다.

    형식적 검정도 같은 말을 한다. $\operatorname{corr}(\lvert e\rvert, \hat y) = 0.126$이고 브로이시–페이건이 $p = 0.418$이다. 보기 7의 이분산 자료에서는 같은 표가 $0.78 \to 3.42$ 로 **단조로** $4.4$ 배 벌어졌다. 여기서는 $1.94$ 배이고 단조도 아니다. **자료를 등분산으로 만들었으니 옳은 판정이며, "오른쪽으로 갈수록 퍼진다"고 읽는다면 그림에서 없는 것을 본 것이다.** 점 $50$개의 산점도(scatter plot)에서 폭의 변화를 눈으로 판정하는 일이 얼마나 미덥지 못한지 보여 주는 보기이기도 하다.

<div class="exbox" markdown>

**보기 13.** <span class="diff easy" title="쉬움"></span> 척도–위치 그림까지. 보기 11과 같은 자료에 그림 셋을 나란히 그린다.

**(1)** 등분산이 성립하면 척도–위치 그림의 점들이 **어느 높이**에 모여야 하는가. $Z \sim N(0,1)$에 대해 $E[\lvert Z\rvert^s] = 2^{s/2}\Gamma\!\big(\tfrac{s+1}{2}\big)/\sqrt\pi$를 써서 $E[\sqrt{\lvert Z\rvert}\,]$를 닫힌 꼴로 구하시오.

**(2)** 그림을 그리고 (1)의 높이를 확인하시오. 제곱근이 비대칭을 없앴는지도 왜도(skewness)로 재시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 주어진 적률 공식에 $s = 1/2$를 넣는다.

    $$
    E\big[\sqrt{\lvert Z \rvert}\,\big] = \frac{2^{1/4}\,\Gamma(3/4)}{\sqrt\pi}
    $$

    $\Gamma(3/4) = 1.225417$, $2^{1/4} = 1.189207$, $\sqrt\pi = 1.772454$이므로

    $$
    E\big[\sqrt{\lvert Z \rvert}\,\big] = \frac{1.189207 \times 1.225417}{1.772454} = 0.822179
    $$

    이다. **등분산이면 척도–위치 그림의 점들이 높이 $0.822$ 둘레에 평평한 띠를 이룬다.** 이 수를 알아 두면 그림의 세로축을 읽을 때 기준이 생긴다. 띠가 그보다 높은 쪽으로 기울면 그 자리의 $\sigma$가 크다는 뜻이고, 세로축이 $\sqrt\sigma$ 척도이므로 **높이의 비를 제곱하면 $\sigma$의 비**가 된다(보기 10).

    같은 공식으로 $s = 1$을 넣으면 $E[\lvert Z\rvert] = \sqrt{2/\pi} = 0.7979$이고 $s = 2$면 $E[Z^2] = 1$이다. (2)에서는 $\lvert r\rvert$와 $\sqrt{\lvert r\rvert}$의 왜도를 재어 제곱근이 비대칭을 거의 없애는지 확인한다. 세 변환을 모두 견주는 것은 보기 10 이다.

    **(2) 수치적으로.**

    ```python
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from sklearn.datasets import make_regression

    np.random.seed(0)
    X, y = make_regression(n_samples=100, n_features=1, noise=10)
    data = pd.DataFrame({'X': X.flatten(), 'y': y})

    X_with_const = sm.add_constant(data['X'])
    model = sm.OLS(data['y'], X_with_const).fit()

    data['Fitted'] = model.fittedvalues
    data['Residuals'] = model.resid
    # 척도-위치 그림을 위해 잔차를 표준화하고 절댓값의 제곱근을 취한다.
    data['Standardized Residuals'] = data['Residuals'] / np.std(data['Residuals'])
    data['Sqrt Abs Standardized Residuals'] = np.sqrt(np.abs(data['Standardized Residuals']))

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(18, 5))

    # 회귀 그림
    ax0.scatter(data['X'], data['y'], alpha=0.7, label='Data Points')
    ax0.plot(data['X'], data['Fitted'], color='orange', label='Regression Line')
    ax0.set_title('Regression Plot')
    ax0.set_xlabel('Predictor (X)')
    ax0.set_ylabel('Response (y)')
    ax0.legend()

    # 잔차 대 적합값
    ax1.scatter(data['Fitted'], data['Residuals'], alpha=0.7)
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_title('Residuals vs. Fitted Values Plot')
    ax1.set_xlabel('Fitted Values')
    ax1.set_ylabel('Residuals')

    # 척도-위치 그림은 등분산성만 본다. 부호를 없앴으므로 점들이 이루는 띠의
    # 높이가 일정한지만 보면 된다. 기준선은 0 이 아니라 (1)에서 구한 0.822 다.
    ax2.scatter(data['Fitted'], data['Sqrt Abs Standardized Residuals'], alpha=0.7)
    ax2.axhline(y=0.822, color='r', linestyle='--')
    ax2.set_title('Scale-Location Plot')
    ax2.set_xlabel('Fitted Values')
    ax2.set_ylabel(r'$\sqrt{|\text{Standardized Residuals}|}$')

    plt.tight_layout()
    plt.show()
    ```

    ![잔차 진단 종합](./img/residuals_270.png)

    세 그림을 함께 보면 어느 가정이 어디서 깨지는지 한눈에 들어온다. 오른쪽 그림의 높이를 (1)의 값과 맞춘다.

    ```python
    import math
    import numpy as np
    from scipy.stats import skew
    from statsmodels.nonparametric.smoothers_lowess import lowess

    theory = 2 ** 0.25 * math.gamma(0.75) / math.sqrt(math.pi)
    v = data['Sqrt Abs Standardized Residuals'].values
    print(f"E[sqrt|Z|] = 2^(1/4) Gamma(3/4) / sqrt(pi) = {theory:.6f}")
    print(f"그림의 세로축 평균                        = {v.mean():.6f}")
    print(f"(n = {len(v)}, 표준오차 = {v.std(ddof=1) / math.sqrt(len(v)):.6f})")

    # 띠가 평평한가: 평활선의 양 끝
    f = data['Fitted'].values
    sm_line = lowess(v, f, frac=0.6)
    print(f"\n평활선 왼쪽 끝 {sm_line[0, 1]:.4f}  →  오른쪽 끝 {sm_line[-1, 1]:.4f}")
    print(f"제곱한 비 (sd 의 비로 읽는다) = {(sm_line[-1, 1] / sm_line[0, 1]) ** 2:.4f}")

    # 제곱근이 비대칭을 없앴는가
    print(f"\n왜도:  |r| = {skew(np.abs(data['Standardized Residuals'].values)):+.4f},"
          f"  sqrt|r| = {skew(v):+.4f}")
    ```

    출력:

    ```
    E[sqrt|Z|] = 2^(1/4) Gamma(3/4) / sqrt(pi) = 0.822179
    그림의 세로축 평균                        = 0.843058
    (n = 100, 표준오차 = 0.033396)

    평활선 왼쪽 끝 0.7258  →  오른쪽 끝 0.6442
    제곱한 비 (sd 의 비로 읽는다) = 0.7876

    왜도:  |r| = +0.5204,  sqrt|r| = -0.0001
    ```

    **유도한 높이 $0.822179$가 맞는다.** 실측 평균이 $0.843058$로 표준오차 $0.0334$의 $0.63$배 안에 들어온다. 그림의 점구름이 어느 높이에 모여야 하는지를 **자료를 보기 전에** 알고 있었던 셈이다.

    **띠는 평평하다.** 평활선이 $0.726$에서 $0.644$로 조금 내려가는데, 제곱한 $0.788$이 $\sigma$의 비다. 곧 오른쪽 끝의 $\sigma$가 왼쪽의 $79\%$라는 말인데, 보기 11에서 브로이시–페이건 대신 쓴 $\operatorname{corr}(\lvert e\rvert, \hat y) = 0.022$가 이미 "이 기울기는 잡음"이라고 말해 주었다. **등분산 자료에서도 평활선은 이 정도 기운다**는 것을 기억해 두어야 진짜 이분산과 구별할 수 있다. 보기 10의 이분산 자료에서는 같은 비가 $7.90$이었다.

    **제곱근이 왜도를 없앴다.** $\lvert r\rvert$의 왜도가 $+0.520$인데 $\sqrt{\lvert r\rvert}$의 왜도는 $-0.0001$이다. 표본 하나에서 이렇게까지 0에 붙은 것은 우연이지만, 방향은 분명하다. 반정규는 오른쪽 꼬리가 긴 양의 왜도를 갖고, 제곱근이 그것을 거의 대칭으로 펴 준다. **왜도가 큰 세로축에 평활선을 얹으면 큰 값 몇 개가 선을 끌어올려 없는 추세를 만들어 낸다.** 제곱근을 쓰는 이유가 그것이다.

---

## 11. 보충 — 참 분산을 아는 가중최소제곱

7절의 실행가능 WLS 는 분산을 추정해야 했고, 평균 구조의 남은 어긋남 때문에 계수가 옮겨 갔다. 이 절은 그 둘을 걷어 낸 자리 — 평균 구조가 맞고 참 $\sigma_i$ 를 아는 합성자료 — 에서 가중이 무엇을 주고 무엇을 요구하는지 잰다. 자료는 $\sigma_i = 0.5 + 1.5x_i$ 로 9절의 것보다 이분산이 세다.

그래도 가중치를 쓰는 까닭은 7절의 상자와 보기 5 가 보인 위험을 치르고도 얻는 것이 있기 때문이다. 같은 이분산 자료를 $4000$ 번 다시 뽑아 최소제곱과 가중최소제곱을 나란히 적합하면 두 추정값의 중심이 모두 참값 $2$ 에 놓인다($2.004$ 와 $2.000$). 갈리는 것은 폭이다 — 표준편차가 $0.361$ 과 $0.264$ 이고, 분산으로는 그 비의 제곱인 $(0.361/0.264)^2 = 1.87$ 배다. 같은 자료를 모아 놓고 한쪽이 정보의 절반 가까이를 버린 셈이다.

그런데 가중치를 쓰는 쪽에 덫이 하나 있다. 가중치를 모두 $1000$ 배 해도 추정값은 한 자리도 바뀌지 않는데, 공식이 주는 표준오차는 $0.258867$ 에서 $0.008186$ 으로 작아진다. 가중치를 $c$ 배 하면 공식의 표준오차가 $1/\sqrt c$ 배로 줄기 때문이고 $\sqrt{1000} = 31.6$ 이니 $0.258867/31.6 = 0.0082$ 다.

<figure markdown>
![두 칸짜리 그림. 왼쪽은 패널이 3000 명일 때 한 사람의 가중치가 평균의 몇 배인지에 따라 그 사람이 쥔 몫이 어떻게 커지는지를 그린 직선으로, 30 배이면 0.99 퍼센트다. 오른쪽은 가중치를 1배, 10배, 100배, 1000배로 키울 때 기울기 추정값은 2.0105 에 머무는데 공식이 주는 표준오차만 0.259 에서 0.0082 로 줄어드는 막대다](./img/one_voice_counted_thirty.png){ width="980" }
  <figcaption markdown>**왼쪽.** 한 사람이 쥔 몫은 $w/(n-1+w)$ 다. 패널이 $3{,}000$ 명이고 그 사람의 가중치가 평균의 $30$ 배이면 $0.99\%$ — 그 한 사람이 마음을 바꾸는 것만으로 가중평균이 $1$ 퍼센트포인트 가까이 움직인다. 가중치가 패널 크기보다 훨씬 작은 동안 이 몫은 **거의 직선으로** 늘어난다. **오른쪽.** 그리고 덫이 하나 있다. 가중치를 통째로 열 배씩 키우면 기울기 추정값은 $2.0105$ 에서 한 자리도 움직이지 않는데, **가중치를 「이미 아는 정밀도」로 보는 공식**이 주는 표준오차는 $1/\sqrt{c}$ 로 줄어 $0.258867 \to 0.008186$ 이 된다. 보기 14 의 자료 그대로다.</figcaption>
</figure>

그러니 가중치에서 뜻을 갖는 것은 **절대 크기가 아니라 비율**이고, 크기를 손으로 정한 가중치의 표준오차는 그만큼 믿을 수 없다. 가중치를 무엇으로 정하고, 그 가중치가 찍어 주는 표준오차는 어디까지 믿을 수 있는가.

아래에서는 오차의 표준편차가 설명변수에 따라 선형으로 커지는 자료를 생성하고, [OLS](../../glossary.md#ols)와 WLS를 모두 적합한 뒤 계수 추정값과 표준오차를 비교하고, 같은 실험을 되풀이해 두 추정량의 표집분포(sampling distribution)를 견주어 WLS가 비상수 분산을 어떻게 바로잡는지 보인다.

### OLS와 WLS 구현

<div class="exbox" markdown>

**보기 14.** <span class="diff easy" title="쉬움"></span> OLS와 WLS 구현

**(1)** WLS가 변환된 자료 $\tilde y_i = \sqrt{w_i}\, y_i$, $\tilde{\mathbf x}_i = \sqrt{w_i}\,\mathbf x_i$에 OLS를 돌린 것과 **같다**는 것을 보이고, 단순회귀(simple linear regression)의 WLS 기울기를 닫힌 꼴로 쓰시오.

**(2)** 가중치를 모두 $c$배 해도 $\hat{\boldsymbol\beta}_{\text{WLS}}$는 변하지 않지만 7절에 적은 분산 공식 $(\mathbf X^\top \mathbf W \mathbf X)^{-1}$은 $1/c$배가 됨을 보이시오. 이것이 실무에서 뜻하는 바는 무엇인가. 코드로 확인하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 가중제곱합을 그대로 다시 적는다. $w_i > 0$이므로 $w_i = (\sqrt{w_i})^2$이고

    $$
    \sum_i w_i\big(y_i - \mathbf x_i^\top \boldsymbol\beta\big)^2
    = \sum_i \big(\sqrt{w_i}\,y_i - \sqrt{w_i}\,\mathbf x_i^\top \boldsymbol\beta\big)^2
    = \lVert \tilde{\mathbf y} - \tilde{\mathbf X}\boldsymbol\beta \rVert^2
    $$

    이다. **목적함수가 글자 그대로 같으므로 최소점도 같다.** 정규방정식(normal equations)으로 봐도 $\tilde{\mathbf X}^\top \tilde{\mathbf X} = \mathbf X^\top \mathbf W \mathbf X$, $\tilde{\mathbf X}^\top \tilde{\mathbf y} = \mathbf X^\top \mathbf W \mathbf y$라 바로 확인된다. 왜 이 변환이 쓸모 있는가 하면, $w_i = 1/\sigma_i^2$일 때 변환된 오차가

    $$
    \operatorname{Var}(\sqrt{w_i}\,\varepsilon_i) = w_i \sigma_i^2 = 1
    $$

    로 **등분산이 되기 때문**이다. WLS는 새로운 이론이 아니라 자료를 등분산으로 만든 뒤의 OLS다.

    단순회귀의 닫힌 꼴은 OLS의 것에서 모든 합과 평균에 $w$를 끼워 넣은 모양이다. 가중평균을

    $$
    \bar x_w = \frac{\sum_i w_i x_i}{\sum_i w_i},
    \qquad
    \bar y_w = \frac{\sum_i w_i y_i}{\sum_i w_i}
    $$

    로 두면

    $$
    \hat\beta_1 = \frac{\sum_i w_i (x_i - \bar x_w)(y_i - \bar y_w)}{\sum_i w_i (x_i - \bar x_w)^2},
    \qquad
    \hat\beta_0 = \bar y_w - \hat\beta_1 \bar x_w
    $$

    이다. 중심을 산술평균이 아니라 **가중평균**으로 잡는다는 것이 핵심이다.

    **(2) 척도 불변성.** $\mathbf W \to c\mathbf W$를 넣으면

    $$
    (c\mathbf X^\top \mathbf W \mathbf X)^{-1}(c\mathbf X^\top \mathbf W \mathbf y)
    = \tfrac1c (\mathbf X^\top \mathbf W \mathbf X)^{-1} \cdot c\,\mathbf X^\top \mathbf W \mathbf y
    = \hat{\boldsymbol\beta}_{\text{WLS}}
    $$

    로 $c$가 깨끗이 상쇄된다. **추정값은 가중치의 절대 크기가 아니라 비율만 본다.** 그런데 분산 공식은 $(c\mathbf X^\top \mathbf W \mathbf X)^{-1} = \tfrac1c (\mathbf X^\top \mathbf W \mathbf X)^{-1}$로 $1/c$배가 된다.

    실무에서 이것은 **덫**이다. $\sigma_i$를 몰라 "$x$에 반비례하게" 같은 **모양만 맞는** 가중치를 쓰면 추정값은 제대로 나오지만 표준오차는 임의의 상수만큼 틀린다. $(\mathbf X^\top \mathbf W \mathbf X)^{-1}$이 분산이려면 $w_i$가 $1/\sigma_i^2$에 **비례**하는 것으로는 모자라고 **정확히 같아야** 한다. 비율만 아는 경우에는 가중잔차에서 척도를 다시 추정해 $\hat s^2 (\mathbf X^\top \mathbf W \mathbf X)^{-1}$을 써야 하며, `statsmodels.WLS`가 하는 일이 그것이다.

    ```python
    import numpy as np

    def ols_fit(X, y):
        """보통최소제곱. 모든 관측값에 같은 가중치를 준다."""
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return beta

    def wls_fit(X, y, w):
        """가중최소제곱. 관측값마다 다른 가중치 w 를 준다.

        정규방정식의 X'X 와 X'y 사이에 가중행렬 W 가 끼어드는 것이 전부다.
        분산이 큰 관측값에 작은 가중치를 주면 추정의 분산이 줄어든다.
        """
        W = np.diag(w)
        XtW = X.T @ W
        beta = np.linalg.solve(XtW @ X, XtW @ y)
        return beta
    ```

    아래 보기 15가 만드는 자료로 세 가지를 확인한다. 변환 동등성, 닫힌 꼴, 척도 불변성이다.

    ```python
    import numpy as np

    # 보기 15 가 쓸 자료를 먼저 만들어 둔다 (시드가 같으므로 같은 자료다).
    np.random.seed(42)
    n = 120
    x = np.random.uniform(1, 10, n)
    sigma = 0.5 + 1.5 * x
    y = 3.0 + 2.0 * x + np.random.normal(0, sigma)
    X = np.column_stack([np.ones(n), x])
    w = 1.0 / sigma ** 2

    # 1) sqrt(w) 변환 뒤의 OLS 와 같은가
    Xt = X * np.sqrt(w)[:, None]
    yt = y * np.sqrt(w)
    print("변환 뒤 OLS =", np.linalg.lstsq(Xt, yt, rcond=None)[0])
    print("wls_fit     =", wls_fit(X, y, w))

    # 2) 단순회귀의 닫힌 꼴
    xw = (w * x).sum() / w.sum()
    yw = (w * y).sum() / w.sum()
    b1 = (w * (x - xw) * (y - yw)).sum() / (w * (x - xw) ** 2).sum()
    print(f"\n닫힌 꼴 기울기 = {b1:.12f}")
    print(f"wls_fit 기울기 = {wls_fit(X, y, w)[1]:.12f}")

    # 3) 가중치를 1000 배 해도 추정값은 그대로, 분산 공식은 1/1000 배
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ np.diag(w) @ X)))
    se_1000 = np.sqrt(np.diag(np.linalg.inv(X.T @ np.diag(1000 * w) @ X)))
    print(f"\nw 를 1000 배 한 추정값 = {wls_fit(X, y, 1000 * w)}")
    print(f"SE(기울기):  w 그대로 {se[1]:.6f},  1000w {se_1000[1]:.6f}")
    print(f"비 = {se[1] / se_1000[1]:.4f},  sqrt(1000) = {np.sqrt(1000):.4f}")
    ```

    출력:

    ```
    변환 뒤 OLS = [3.34999074 2.01054088]
    wls_fit     = [3.34999074 2.01054088]

    닫힌 꼴 기울기 = 2.010540878598
    wls_fit 기울기 = 2.010540878598

    w 를 1000 배 한 추정값 = [3.34999074 2.01054088]
    SE(기울기):  w 그대로 0.258867,  1000w 0.008186
    비 = 31.6228,  sqrt(1000) = 31.6228
    ```

    **세 가지가 모두 맞는다.** 변환 뒤의 OLS와 `wls_fit`이 같은 값을 주고, 닫힌 꼴이 소수점 열두째 자리까지 일치하며, 가중치를 $1000$배 해도 추정값은 한 자리도 바뀌지 않는다. 그런데 공식이 주는 표준오차는 $0.258867$에서 $0.008186$으로 **$\sqrt{1000} = 31.62$배 작아진다.** 자료도 추정값도 그대로인데 표준오차만 서른 배 작아졌다면 그 수가 거짓이라는 뜻이고, 거짓인 쪽은 가중치의 척도가 틀린 쪽이다.

### 이분산 자료 생성과 적합

<div class="exbox" markdown>

**보기 15.** <span class="diff easy" title="쉬움"></span> 이분산 자료로 견주기. $\sigma_i = 0.5 + 1.5x_i$인 자료를 만들고 $w_i = 1/\sigma_i^2$로 적합한다. "분산의 역수가 최적"이라는 말을 증명해 두자.

**(1)** 기울기의 **모든 선형불편추정량**은 $\sum_i a_i = 0$, $\sum_i a_i x_i = 1$을 만족하는 $a$로 $\tilde\beta_1 = \sum_i a_i y_i$라 적힌다. 코시–슈바르츠로

$$
\operatorname{Var}(\tilde\beta_1) = \sum_i a_i^2 \sigma_i^2 \;\ge\; \frac{1}{S_w},
\qquad S_w = \sum_i w_i (x_i - \bar x_w)^2
$$

임을 보이고, 등호가 $a_i = w_i(x_i - \bar x_w)/S_w$, 곧 **WLS일 때만** 성립함을 보이시오.

**(2)** 자료를 만들어 적합하고, 여러 가중치의 참 분산을 계산해 하한 $1/S_w$와 견주시오. **가중치를 잘못 주면 OLS보다 나빠질 수 있는가.**

</div>

??? success "풀이"

    **(1) 해석적으로.** $\tilde\beta_1 = \sum_i a_i y_i$가 불편이려면

    $$
    E[\tilde\beta_1] = \beta_0 \sum_i a_i + \beta_1 \sum_i a_i x_i = \beta_1
    $$

    이 모든 $(\beta_0, \beta_1)$에 대해 성립해야 하므로 두 제약 $\sum_i a_i = 0$과 $\sum_i a_i x_i = 1$이 나온다. 오차가 독립이므로 분산은 $\sum_i a_i^2 \sigma_i^2$이다.

    이제 둘째 제약을 첫째 제약으로 다듬는다. 어떤 상수 $\bar x_w$를 빼도 되므로

    $$
    1 = \sum_i a_i x_i = \sum_i a_i (x_i - \bar x_w)
    $$

    이다. 이 합을 두 조각으로 갈라 코시–슈바르츠를 적용한다.

    $$
    1 = \sum_i \big(a_i \sigma_i\big)\cdot\left(\frac{x_i - \bar x_w}{\sigma_i}\right)
    \;\le\;
    \sqrt{\sum_i a_i^2 \sigma_i^2} \cdot \sqrt{\sum_i \frac{(x_i - \bar x_w)^2}{\sigma_i^2}}
    $$

    오른쪽 둘째 근호 안이 $w_i = 1/\sigma_i^2$로 $\sum_i w_i (x_i - \bar x_w)^2 = S_w$다. 양변을 제곱해 옮기면

    $$
    \operatorname{Var}(\tilde\beta_1) = \sum_i a_i^2 \sigma_i^2 \;\ge\; \frac{1}{S_w}
    $$

    를 얻는다. 여기서 $\bar x_w$는 아직 아무 상수여도 좋았다. 부등식은 어느 $c$에 대해서도 $\operatorname{Var} \ge 1/S_w(c)$로 성립하므로 **가장 센 하한은 $S_w(c) = \sum_i w_i (x_i - c)^2$을 가장 작게 만드는 $c$에서 나온다.** 그 $c$가 바로 가중평균 $\bar x_w = \sum_i w_i x_i / \sum_i w_i$다($S_w(c)$를 $c$로 미분해 0으로 두면 나온다).

    등호는 두 벡터가 평행할 때, 곧 어떤 $\lambda$에 대해

    $$
    a_i \sigma_i = \lambda \cdot \frac{x_i - \bar x_w}{\sigma_i}
    \quad\Longleftrightarrow\quad
    a_i = \lambda\, w_i (x_i - \bar x_w)
    $$

    일 때다. 제약 $\sum_i a_i x_i = 1$에 넣으면 $\sum_i w_i (x_i - \bar x_w) = 0$ 덕분에 $\lambda \sum_i w_i (x_i - \bar x_w) x_i = \lambda S_w = 1$이므로 $\lambda = 1/S_w$이고(같은 까닭으로 첫째 제약 $\sum_i a_i = 0$도 저절로 맞는다)

    $$
    a_i = \frac{w_i (x_i - \bar x_w)}{S_w}
    $$

    이다. 이것이 바로 보기 14의 닫힌 꼴 $\hat\beta_1 = \sum_i w_i(x_i - \bar x_w)(y_i - \bar y_w)/S_w$의 가중치다. **WLS가 최량선형불편추정량(BLUE)이고, 그 분산이 정확히 $1/S_w$다.**

    등호 조건이 **유일**하다는 점에 주목하라. 가중치가 $1/\sigma_i^2$에 비례하지 않으면 등호가 깨지고 분산이 반드시 커진다. "분산이 큰 쪽에 작은 가중치를 주면 좋다"가 아니라 **"정확히 $1/\sigma_i^2$에 비례할 때만 최적"** 이다.

    **(2) 수치적으로.**

    ```python
    np.random.seed(42)
    n = 120
    x = np.random.uniform(1, 10, n)

    # 잡음의 크기가 x 에 따라 커진다. 전형적인 이분산 자료다.
    sigma = 0.5 + 1.5 * x
    y = 3.0 + 2.0 * x + np.random.normal(0, sigma)

    X = np.column_stack([np.ones(n), x])

    # 두 방법 모두 불편추정량이라 계수 자체는 비슷하게 나온다.
    beta_ols = ols_fit(X, y)

    # 분산의 역수를 가중치로 쓰는 것이 최적이다. 여기서는 참 sigma 를 알고 있어
    # 그대로 썼지만, 실제로는 sigma 도 자료에서 추정해야 한다.
    w = 1.0 / sigma ** 2
    beta_wls = wls_fit(X, y, w)
    ```

    가중치를 바꿔 가며 참 분산을 계산한다. $\sigma_i$를 알고 있으므로 모의실험 없이 공식으로 끝난다.

    ```python
    import numpy as np

    def slope_var(v):
        """가중치 v 로 적합한 기울기의 참 분산과 그 선형가중치 a."""
        xv = (v * x).sum() / v.sum()
        S = (v * (x - xv) ** 2).sum()
        a = v * (x - xv) / S
        return (a ** 2 * sigma ** 2).sum(), a

    print(f"{'가중치':>22}{'Var':>11}{'SE':>10}{'sum a':>10}{'sum a*x':>10}")
    for lab, v in [("OLS (w = 1)", np.ones(n)),
                   ("WLS 최적 (1/sigma^2)", w),
                   ("1/sigma (덜 줌)", 1 / sigma),
                   ("1/sigma^4 (지나침)", 1 / sigma ** 4),
                   ("1/x (모양만 비슷)", 1 / x)]:
        V, a = slope_var(v)
        print(f"{lab:>22}{V:>11.6f}{np.sqrt(V):>10.6f}"
              f"{a.sum():>10.1e}{(a * x).sum():>10.4f}")

    xw = (w * x).sum() / w.sum()
    Sw = (w * (x - xw) ** 2).sum()
    print(f"\n하한 1/S_w = {1 / Sw:.6f}   (SE = {1 / np.sqrt(Sw):.6f})")
    ```

    출력:

    ```
                       가중치        Var        SE     sum a   sum a*x
               OLS (w = 1)   0.121722  0.348887   2.4e-17    1.0000
        WLS 최적 (1/sigma^2)   0.067012  0.258867  -4.5e-17    1.0000
             1/sigma (덜 줌)   0.080300  0.283372  -2.1e-16    1.0000
           1/sigma^4 (지나침)   0.195189  0.441802   3.3e-16    1.0000
              1/x (모양만 비슷)   0.077782  0.278894   5.2e-17    1.0000

    하한 1/S_w = 0.067012   (SE = 0.258867)
    ```

    **부등식이 다섯 줄 모두에서 지켜진다.** 어느 가중치든 두 제약 $\sum a_i = 0$($10^{-16}$ 수준)과 $\sum a_i x_i = 1$을 만족하므로 모두 불편이고, 분산은 전부 하한 $0.067012$ 이상이다. 그리고 **등호는 $w = 1/\sigma^2$ 한 줄에서만 성립한다.** 소수점 여섯째 자리까지 하한과 같다.

    **가중치를 지나치게 주면 OLS보다 나빠진다.** $1/\sigma^4$의 분산이 $0.1952$로 OLS의 $0.1217$보다 **$1.6$배 크다.** 정밀한 관측 몇 개에 발언권을 몰아주는 바람에, 사실상 그 몇 개로만 직선을 긋는 꼴이 된 것이다. "가중치를 주면 좋아진다"가 아니라 **"올바른 가중치를 주어야 좋아진다"**는 (1)의 등호 조건이 여기서 값을 치른다.

    반대로 $1/\sigma$나 $1/x$처럼 **방향만 맞는** 가중치는 $0.0803$, $0.0778$로 OLS의 $0.1217$보다는 좋고 최적의 $0.0670$보다는 나쁘다. 실무에서 $\sigma_i$를 정확히 알 길이 없으므로 대개 이 중간 어딘가에 머물게 되며, 그 사실이 WLS 대신 로버스트 표준오차를 쓰는 쪽을 택하게 만드는 이유 가운데 하나다.

### 표준오차 비교

<div class="exbox" markdown>

**보기 16.** <span class="diff easy" title="쉬움"></span> 표준오차의 차이

**(1)** 이분산 아래에서 OLS 추정량의 **참** 공분산행렬이

$$
\operatorname{Var}(\hat{\boldsymbol\beta}_{\text{OLS}}) = (\mathbf X^\top \mathbf X)^{-1}\mathbf X^\top \boldsymbol\Sigma \,\mathbf X (\mathbf X^\top \mathbf X)^{-1},
\qquad \boldsymbol\Sigma = \operatorname{diag}(\sigma_1^2, \ldots, \sigma_n^2)
$$

임을 보이고, OLS가 보고하는 $s^2 (\mathbf X^\top \mathbf X)^{-1}$과 어떻게 다른지 밝히시오. **보고값이 참값보다 큰지 작은지 미리 말할 수 있는가.**

**(2)** 세 가지 표준오차 — OLS 보고값, OLS 참값, WLS — 를 모두 계산하고 모의실험으로 어느 것이 옳은지 가리시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** $\hat{\boldsymbol\beta}_{\text{OLS}} = (\mathbf X^\top \mathbf X)^{-1}\mathbf X^\top \mathbf y$에 $\mathbf y = \mathbf X \boldsymbol\beta + \boldsymbol\varepsilon$을 넣으면

    $$
    \hat{\boldsymbol\beta}_{\text{OLS}} = \boldsymbol\beta + \mathbf A \boldsymbol\varepsilon,
    \qquad \mathbf A = (\mathbf X^\top \mathbf X)^{-1}\mathbf X^\top
    $$

    이다. 선형변환의 공분산 법칙 $\operatorname{Var}(\mathbf A \boldsymbol\varepsilon) = \mathbf A \boldsymbol\Sigma \mathbf A^\top$를 그대로 적용하면

    $$
    \operatorname{Var}(\hat{\boldsymbol\beta}_{\text{OLS}})
    = (\mathbf X^\top \mathbf X)^{-1}\mathbf X^\top \boldsymbol\Sigma\, \mathbf X (\mathbf X^\top \mathbf X)^{-1}
    $$

    을 얻는다. 가운데에 $\boldsymbol\Sigma$가 끼인 모양이라 **샌드위치 공식**이라 부른다. $\boldsymbol\Sigma = \sigma^2 \mathbf I$이면 $\sigma^2$이 밖으로 나오고 양쪽의 $(\mathbf X^\top \mathbf X)^{-1}\mathbf X^\top \mathbf X$가 상쇄되어 익숙한 $\sigma^2 (\mathbf X^\top \mathbf X)^{-1}$로 돌아간다.

    OLS가 보고하는 것은 $s^2(\mathbf X^\top\mathbf X)^{-1}$인데, 이것은 **빵만 있고 속이 없는** 셈이다. $\boldsymbol\Sigma$가 $\sigma_i^2$마다 다른데 그것을 하나의 $s^2$으로 뭉갰기 때문이다.

    **어느 쪽으로 틀리는지는 미리 말할 수 없다.** 큰 $\sigma_i^2$이 지렛값이 큰 자리(설계행렬의 끝)에 몰리면 샌드위치의 속이 두꺼워져 참값이 보고값보다 커지고, 가운데에 몰리면 반대가 된다. **같은 자료에서도 계수마다 방향이 다를 수 있다**는 것을 (2)에서 보게 된다. 1절이 t 통계량과 F 통계량이 「지나치게 크거나 작아」진다고 두 방향을 다 적은 까닭이 이것이다.

    WLS의 분산 $(\mathbf X^\top \mathbf W \mathbf X)^{-1}$은 사정이 다르다. $\mathbf W = \boldsymbol\Sigma^{-1}$이면 샌드위치가 $(\mathbf X^\top \mathbf W \mathbf X)^{-1}\mathbf X^\top \mathbf W \boldsymbol\Sigma \mathbf W \mathbf X (\mathbf X^\top \mathbf W \mathbf X)^{-1} = (\mathbf X^\top \mathbf W \mathbf X)^{-1}$로 **저절로 접힌다.** 올바른 가중치를 쓰면 보고값이 곧 참값이다.

    **(2) 수치적으로.**

    ```python
    # 여기서 갈린다. OLS 의 표준오차 공식은 등분산을 전제하므로, 이분산
    # 자료에서는 그 값 자체를 믿을 수 없다.
    resid_ols = y - X @ beta_ols
    s2_ols = np.sum(resid_ols ** 2) / (n - 2)
    se_ols = np.sqrt(np.diag(s2_ols * np.linalg.inv(X.T @ X)))

    # WLS 의 표준오차는 이분산을 제대로 셈에 넣은 값이고, OLS 의 것보다 작다.
    # 같은 자료에서 더 정확한 결론을 얻는다는 뜻이다.
    W = np.diag(w)
    XtWX_inv = np.linalg.inv(X.T @ W @ X)
    se_wls = np.sqrt(np.diag(XtWX_inv))

    print(f"OLS:  intercept={beta_ols[0]:.3f} (SE={se_ols[0]:.3f}), "
          f"slope={beta_ols[1]:.3f} (SE={se_ols[1]:.3f})")
    print(f"WLS:  intercept={beta_wls[0]:.3f} (SE={se_wls[0]:.3f}), "
          f"slope={beta_wls[1]:.3f} (SE={se_wls[1]:.3f})")
    ```

    출력(참값은 절편(intercept) 3.0, 기울기 2.0):

    ```text
    OLS:  intercept=4.083 (SE=1.851), slope=1.842 (SE=0.312)
    WLS:  intercept=3.350 (SE=0.841), slope=2.011 (SE=0.259)
    ```

    이제 샌드위치 공식으로 참값을 구하고 모의실험으로 판정한다.

    ```python
    import numpy as np

    XtX_inv = np.linalg.inv(X.T @ X)
    Sigma = np.diag(sigma ** 2)
    V_true = XtX_inv @ X.T @ Sigma @ X @ XtX_inv      # 샌드위치 공식
    se_true = np.sqrt(np.diag(V_true))

    print(f"{'':>12}{'절편':>12}{'기울기':>12}")
    print(f"{'OLS 보고':>12}{se_ols[0]:>12.4f}{se_ols[1]:>12.4f}")
    print(f"{'OLS 참값':>12}{se_true[0]:>12.4f}{se_true[1]:>12.4f}")
    print(f"{'WLS':>12}{se_wls[0]:>12.4f}{se_wls[1]:>12.4f}")

    # 같은 X 를 고정한 채 y 만 20000번 다시 뽑아 확인한다.
    r = np.random.default_rng(7)
    E = r.normal(0, 1, (20_000, n)) * sigma
    B_ols = (np.linalg.inv(X.T @ X) @ X.T @ E.T).T
    W = np.diag(w)
    B_wls = (np.linalg.inv(X.T @ W @ X) @ X.T @ W @ E.T).T
    print(f"{'모의 OLS':>12}{B_ols[:, 0].std(ddof=1):>12.4f}{B_ols[:, 1].std(ddof=1):>12.4f}")
    print(f"{'모의 WLS':>12}{B_wls[:, 0].std(ddof=1):>12.4f}{B_wls[:, 1].std(ddof=1):>12.4f}")
    ```

    출력:

    ```
                          절편         기울기
          OLS 보고      1.8509      0.3122
          OLS 참값      1.3636      0.3489
             WLS      0.8406      0.2589
          모의 OLS      1.3581      0.3478
          모의 WLS      0.8366      0.2574
    ```

    **샌드위치 공식이 맞는다.** 참값 $1.3636$과 $0.3489$를 모의실험이 $1.3581$과 $0.3478$로 재현한다(차이 $0.4\%$ 이내). WLS도 $0.8406$ 대 $0.8366$으로 맞는다. **보고된 OLS 표준오차만 어느 쪽과도 맞지 않는다.**

    **같은 자료에서 방향이 반대다.** 절편에서는 보고값 $1.8509$가 참값 $1.3636$보다 **$36\%$ 크고**, 기울기에서는 보고값 $0.3122$가 참값 $0.3489$보다 **$11\%$ 작다.** (1)에서 "미리 말할 수 없다"고 한 것의 가장 선명한 예다. 기울기만 보고 "이분산이면 표준오차가 과소평가된다"고 외운 사람은 절편에서 틀리게 된다.

    실질적으로 위험한 쪽은 기울기다. 참 표준오차가 $0.3489$인데 $0.3122$로 보고하면 $t$ 값이 $12\%$ 부풀고 신뢰구간이 그만큼 좁아진다. 절편의 과대평가는 보수적인 쪽이라 덜 위험하다.

    **WLS와 견주는 올바른 비교.** 이 절의 요지는 WLS가 더 효율적이라는 것인데, 그것을 보려면 WLS의 $0.2589$를 OLS **보고값** $0.3122$가 아니라 OLS **참값** $0.3489$와 견주어야 한다. 비는 $0.3489/0.2589 = 1.35$이고 분산으로는 $1.82$배다. 보기 15의 표가 준 $0.121722/0.067012 = 1.82$와 같은 수다. **OLS 보고값은 틀린 수이므로 어떤 비교에도 쓰면 안 된다.**

### 가중치가 하는 일

![가중치를 준 회귀와 주지 않은 회귀의 표집분포 비교](./img/wls_efficiency.png)

왼쪽은 위 보기와 같은 규칙($\sigma_i = 0.5 + 1.5x_i$)으로 뽑은 또 하나의 표본이며, 점의 넓이를 가중치 $w_i = 1/\sigma_i^2$ 에 비례하게 그렸다. 가중치의 차이가 얼마나 큰지 먼저 보자. $x = 1$ 인 관측의 가중치는 $x = 10$ 인 관측의 **60배**다. 왼쪽 끝 점들은 잡음이 $\sigma \approx 2$ 로 작아 직선의 위치를 거의 못 박다시피 하고, 오른쪽 끝 점들은 $\sigma \approx 15.5$ 로 사방에 흩어져 있어 어디를 지나는 직선이든 허용한다. 그런데 OLS 는 이 둘에 똑같은 발언권을 준다. 이 표본에서 OLS 기울기는 $1.294$ 로 참값 $2$ 에서 크게 빗나갔고, 같은 자료에 무게만 준 WLS 는 $2.022$ 를 돌려주었다.

물론 한 번의 표본으로는 운이 좋았다 나빴다를 말할 수 없다. 오른쪽은 같은 실험을 4000번 반복한 결과다. 두 히스토그램의 중심이 모두 $2$ 에 놓인다. OLS 평균 $2.004$, WLS 평균 $2.000$ 으로 **둘 다 불편이다.** 이분산이 계수를 편향시키지는 않는다는 말이 여기서 확인된다. 갈리는 것은 폭이다. OLS 의 표준편차는 $0.361$, WLS 는 $0.264$ 로, 분산으로 보면 OLS 가 **1.87배** 크다. 같은 비용으로 같은 자료를 모았는데 한쪽이 1.87배 더 흔들린다는 뜻이고, 뒤집어 말하면 WLS 가 쓰는 정보를 OLS 는 절반 가까이 버리고 있다는 뜻이다.

이것이 "OLS 는 불편이지만 더 이상 BLUE 가 아니다"라는 문장의 그림판이다. BLUE 는 최량선형불편추정량(best linear unbiased estimator), 곧 선형불편추정량 가운데 분산이 가장 작은 것이다. 가우스–마르코프 정리가 약속한 최소분산은 등분산을 조건으로 한 약속이었고, 그 조건이 깨지자 더 분산이 작은 선형불편추정량 — 곧 WLS — 가 존재하게 되었다. 다만 이 그림은 **참 $\sigma_i$ 를 알고 있을 때**의 이상적인 이득이라는 점을 잊지 말아야 한다. 실제로는 $\sigma_i$ 를 잔차에서 추정해야 하고, 그 추정이 빗나가면 1.87배의 이득은 줄어들거나 사라진다. 7절의 광고 자료에서는 거기에 평균 구조의 어긋남까지 겹쳐, 가중이 이득 대신 다른 계수를 내놓았다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
1절 그림의 수 읽기

1절의 모의실험에서 $\hat\beta_1$ 의 실제 표준편차는 $0.500$, OLS 가 보고한 표준오차는
평균 $0.402$, HC3 은 $0.490$ 이었다. 기각률은 각각 $11.5\%$ 와 $5.6\%$ 였다.

**(a)** OLS 표준오차가 실제보다 몇 퍼센트 작은가?

**(b)** 표준오차가 그만큼 작으면 기각률이 대략 얼마가 되는지 정규근사로 근사하라.

**(c)** 계수 추정값 자체는 세 경우에 모두 같다. 이 사실이 뜻하는 바를 한 줄로 적어라.

</div>

??? success "풀이"

    **(a)** $0.402/0.500 = 0.804$ 이므로 **약 $20\%$ 작다.**

    **(b)** 보고된 표준오차가 실제의 $0.804$ 배이면, $t$ 통계량이 $1/0.804 = 1.244$ 배로
    부풀어 보인다. 참 귀무가설 아래에서 실제 통계량이 $N(0,1)$ 이라면 기각률은

    $$
    2\,\Phi(-1.96 \times 0.804) = 2\,\Phi(-1.576) = 0.115
    $$

    로 **$11.5\%$** 다. 본문의 모의값과 정확히 맞는다.

    **(c)** **이분산은 추정값을 망치지 않고 그 곁의 표준오차만 망친다.** 그래서 처방도
    추정값을 건드리지 않는 쪽(로버스트 표준오차)이 가장 값싸다.

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
이분산이 건드리는 것과 건드리지 않는 것

다음 각 항목이 이분산 아래에서 **유지되는지** 판정하고 한 줄씩 근거를 적어라.

**(a)** $\hat\beta$ 의 불편성

**(b)** $\hat\beta$ 의 일치성

**(c)** 가우스–마르코프 정리의 "최소분산"

**(d)** 통상적인 $t$ 검정의 유의수준

**(e)** $R^2$ 의 계산

</div>

??? success "풀이"

    | 항목 | 유지되는가 | 근거 |
    |---|---|---|
    | (a) 불편성 | **유지** | $E[\hat\beta] = \beta$ 의 증명은 $E[\varepsilon \mid X] = 0$ 만 쓴다 |
    | (b) 일치성 | **유지** | 같은 이유. 분산이 유한하기만 하면 된다 |
    | (c) 최소분산 | **깨짐** | 가중치를 바꾼 WLS 가 더 작은 분산을 갖는다 |
    | (d) 유의수준 | **깨짐** | 표준오차 공식이 틀려 $t$ 의 분포가 어긋난다 |
    | (e) $R^2$ | **계산은 그대로** | SSE 와 SST 라는 두 제곱합의 비일 뿐이라 정의가 바뀌지 않는다 |

    (e)에 단서가 붙는다. $R^2$ **값**은 계산되지만 그 해석("설명된 분산의 비율")은 등분산을
    전제로 한 이야기라 뜻이 흐려진다. 어떤 구간의 관측값이 훨씬 큰 분산을 가지면 $R^2$ 가
    그 구간에 의해 좌우된다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff easy" title="쉬움"></span>
잔차그림의 모양 읽기

1절의 네 패턴(부채꼴, 역부채꼴, 나비넥타이, 집단별)을 쓴다. 다음 상황에서 어느 패턴이
나타날지 고르고 까닭을 적어라.

**(a)** 가구 소득으로 연간 지출을 예측한다.

**(b)** 시·군별 평균 시험점수를 인구로 예측한다(작은 군은 표본이 적다).

**(c)** 백분율(0–100)로 측정한 반응을 예측한다.

**(d)** 세 공장의 제품 무게를 공장 가변수(dummy variable)로 예측한다.

</div>

??? success "풀이"

    **(a) 부채꼴.** 소득이 높을수록 지출의 자유도가 커져 분산이 커진다. 소득이 낮으면 지출이
    필수 항목에 묶여 흩어질 여지가 작다.

    **(b) 역부채꼴.** 집계된 평균의 분산은 $\sigma^2/n_i$ 이므로 **인구가 큰 쪽에서 분산이
    작다.** 적합값이 인구와 함께 커진다면 적합값이 클수록 산포가 줄어드는 꼴로 나타난다. 집계자료에서 거의 언제나
    나타나는 구조이고, 가중치 $n_i$ 를 준 WLS 가 정석 처방이다.

    **(c) 나비넥타이.** 반응이 $0$ 과 $100$ 에 갇혀 있으므로 양 끝에서는 흩어질 공간이 없고
    가운데에서 가장 크다. 이항비율의 분산 $p(1-p)/n$ 이 $p = 0.5$ 에서 최대인 것과 같은
    이유다. 로짓 변환이 자연스러운 처방이다.

    **(d) 집단별.** 설명변수가 범주형이므로 적합값이 세 개뿐이고, 각 적합값 위에 세로로 쌓인
    점들의 산포가 공장마다 다르다. 이 경우는 레빈 검정 같은 집단 기반 검정이 더 알맞다.

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
잔차–적합값 그림에서 잔차가 오른쪽으로 갈수록 넓어지는 뚜렷한 깔때기 모양을 이룬다. 이 시각적 진단을 확인할 형식적 통계검정의 이름과 그 귀무가설을 말하라.

</div>

??? success "풀이"
    **브로이시–페이건 검정**이 적절하다. 귀무가설은 $H_0$: 오차의 분산이 일정하다(등분산성)이다. 이 검정은 제곱잔차를 원래의 설명변수에 회귀시키고 그 $R^2$이 0과 유의하게 다른지 검정한다. 유의한 결과는 이분산을 확인해 준다.

    대안으로 **화이트 검정**을 쓸 수도 있다. 이 검정도 이분산을 검정하지만 제곱항과 교차곱항을 포함하여 비선형성까지 함께 확인한다.

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
이분산을 탐지한 뒤 한 연구자가 반응변수에 로그 변환을 적용했더니 깔때기 패턴이 사라졌다. 표준편차가 평균에 비례하는 자료에서 이 방법이 왜 통하는지 설명하라. 분산이 평균에 비례하는 경우에는 어떤 변환이 적절한가?

</div>

??? success "풀이"
    표준편차가 평균에 비례하면, 곧 $\text{SD}(Y|X) \propto E[Y|X] = \mu$이고 따라서 $\text{Var}(Y|X) \propto \mu^2$이면, 적합값이 클수록 잔차의 산포가 커져 깔때기 모양이 생긴다. 로그 변환은 큰 값을 작은 값보다 더 많이 압축한다.

    델타 방법에 따르면

    $$
    \text{Var}(\log Y) \approx \frac{\text{Var}(Y)}{\mu^2}
    $$

    이므로 $\text{Var}(Y) \propto \mu^2$일 때 $\text{Var}(\log Y)$가 상수가 된다. 이것이 분산을 안정화하여 잔차를 근사적으로 등분산으로 만든다. 변동계수(coefficient of variation)가 일정한 자료(예: 소득, 매출)에서 흔히 나타나는 상황이다.

    반면 **분산이 평균에 비례**하는 경우($\text{Var}(Y) \propto \mu$, 예: 포아송 계수 자료)에는 로그가 아니라 **제곱근 변환**이 적절하다. 델타 방법에서 $\text{Var}(\sqrt{Y}) \approx \text{Var}(Y)/(4\mu)$이므로 $\text{Var}(Y) \propto \mu$일 때 상수가 된다.

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
이분산에 대한 세 가지 대책 (1) 가중최소제곱, (2) 로버스트 표준오차, (3) 변수변환을 비교·대조하라. 각각은 어떤 상황에서 선호되는가?

</div>

??? success "풀이"

    1. **가중최소제곱(WLS):** 오차분산에 반비례하는 가중치를 준다. 이분산의 형태를 아는 경우(예: 분산이 알려진 변수에 비례)에 선호된다. 효율적인 추정을 낳는다.

    2. **로버스트(HC) 표준오차:** OLS 계수 추정값은 그대로 두고 표준오차만 교정한다. 모형을 바꾸거나 분산 구조에 가정을 두지 않고 타당한 추론만 얻는 것이 목적일 때 선호된다.

    3. **변수변환:** $Y$를 (로그, 제곱근 등으로) 변환하여 분산을 안정화한다. 변환이 선형성이나 정규성까지 개선하여 여러 가정 위배를 동시에 해결할 때 선호된다. 다만 계수의 해석이 달라진다.

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
보기 8에서 설명변수가 하나뿐일 때 브로이시–페이건 통계량이 $\mathrm{LM} = n\,\widehat{\operatorname{corr}}(e_i^2, x_i)^2$으로 적힘을 보았다. 9절 합성자료는 $n = 120$이고 보고된 $\mathrm{LM} = 25.4256$이었다.

**(1)** 제곱잔차와 설명변수의 표본상관의 절댓값 $\lvert \widehat{\operatorname{corr}}(e_i^2, x_i) \rvert$을 구하시오.

**(2)** 같은 $n = 120$에서 유의수준 $0.05$로 등분산을 기각하려면 이 상관이 적어도 얼마여야 하는가. $\chi^2_1$의 $0.95$ 분위수(quantile)는 $3.8415$다.

**(3)** $n = 2000$이면 (2)의 임계값은 얼마가 되는가. 「정리하며」의 "표본이 크면 사소한 이분산에도 등분산이 기각된다"를 이 수로 설명하시오.

</div>

??? success "풀이"

    **(1)** $\mathrm{LM} = n r^2$에서 $r^2$을 되돌린다.

    $$
    r^2 = \frac{25.4256}{120} = 0.211880,
    \qquad
    \lvert r \rvert = \sqrt{0.211880} = 0.46030
    $$

    보기 8이 찍은 보조회귀의 $R^2 = 0.2118803813$과 같은 수다. 제곱잔차와 $x$의 상관이 $0.46$이라는 것이 이 자료의 이분산을 요약하는 하나의 수다.

    **(2)** 기각역(rejection region)은 $\mathrm{LM} > 3.8415$이므로

    $$
    120\,r^2 > 3.8415
    \quad\Longleftrightarrow\quad
    r^2 > 0.032012
    \quad\Longleftrightarrow\quad
    \lvert r \rvert > 0.17892
    $$

    이다. 곧 $n = 120$에서는 상관 $0.179$면 이미 기각이다. 이 자료의 $0.4603$은 임계값의 $2.57$배다.

    **(3)** $r^2 > 3.8415/2000 = 0.00192075$이므로 $\lvert r \rvert > 0.043826$이다. 임계값이 $\sqrt{3.8415/n}$이라 $n^{-1/2}$로 줄어든다. $n$이 $120$에서 $2000$으로 $16.7$배 늘면 임계값은 $\sqrt{16.7} = 4.08$배 낮아져 $0.179 \to 0.0438$이 된다.

    **상관 $0.044$는 산점도(scatter plot)에서 눈으로 전혀 보이지 않는 정도다.** 그런데도 브로이시–페이건은 기각한다. 검정이 묻는 것은 "이분산이 심한가"가 아니라 "이분산이 정확히 0인가"이고, 후자는 표본이 커지면 아주 작은 이탈로도 깨진다. 그러므로 p 값과 함께 **크기**를 — 보기 7의 사분위 폭이나 보기 10의 평활선 비처럼 — 반드시 적어야 한다.

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
보기 10에서 척도–위치 그림의 세로축이 $E[\sqrt{\lvert r_i \rvert}] = E[\sqrt{\lvert Z \rvert}]\cdot\sqrt{\sigma_i/s}$를 따라 $\sqrt{\sigma_i}$에 비례함을 보았다. 평활선은 왼쪽 끝에서 $0.4066$, 오른쪽 끝에서 $1.1431$이었고 그 두 자리의 참 $\sigma$는 $0.5131$과 $3.9843$이었다.

**(1)** 세로축이 $\sqrt{\sigma}$에 비례한다는 관계만 믿고, 두 끝점을 각각 기준으로 삼아 $x = 5$ 자리의 평활선 값을 예측하시오. 두 예측이 서로 얼마나 다른가.

**(2)** $\sigma$가 두 배로 커지면 이 그림의 세로 폭은 몇 배로 보이는가. 보기 10 에서 $\sigma$가 $7.77$배 벌어진 것이 그림에서는 $2.81$배로만 보인 것과 함께 묶어, 척도–위치 그림에서 "몇 배"를 읽을 때 조심할 것을 말하시오.

</div>

??? success "풀이"

    **(1)** $x = 5$에서 참 $\sigma$는 $0.5 + 0.35 \times 5 = 2.25$다. 세로축의 값을 $v(x)$라 하면 $v \propto \sqrt{\sigma}$이므로 $v(5) = v(\text{끝점}) \times \sqrt{2.25/\sigma(\text{끝점})}$이다.

    왼쪽 끝을 기준으로 삼으면

    $$
    v(5) = 0.4066 \times \sqrt{\frac{2.25}{0.5131}} = 0.4066 \times \sqrt{4.38511} = 0.4066 \times 2.09406 = 0.85145
    $$

    오른쪽 끝을 기준으로 삼으면

    $$
    v(5) = 1.1431 \times \sqrt{\frac{2.25}{3.9843}} = 1.1431 \times \sqrt{0.564717} = 1.1431 \times 0.75148 = 0.85901
    $$

    두 예측의 차이는 $0.00757$, 비로는 $1.0089$이므로 **$0.9\%$ 안에서 일치한다.** 평활선 양 끝 두 수와 $\sqrt{\sigma}$ 법칙만으로 가운데 값을 $1\%$ 정밀도로 맞출 수 있다는 뜻이고, 이 자료에서 그 법칙이 실제로 성립한다는 확인이다.

    **(2)** $v \propto \sqrt{\sigma}$이므로 $\sigma$가 두 배가 되면 세로 폭은 $\sqrt 2 = 1.4142$배로만 보인다. 거꾸로 그림에서 읽은 비는 **제곱해야** $\sigma$의 비가 된다.

    $$
    2.8111^2 = 7.902 \;\approx\; 7.77 = \frac{3.9843}{0.5131}
    $$

    **제곱근 척도는 왜도를 없애 주는 대가로 이분산의 크기를 제곱근만큼 작게 보여 준다.** 평활선이 두 배 오르면 $\sigma$는 네 배, 표준오차의 재료인 $\sigma^2$은 열여섯 배다. 그래서 "평활선이 조금 올라갔을 뿐"이라는 눈대중은 체계적으로 과소평가가 되며, (1)의 계산처럼 값을 읽고 제곱해 $\sigma$의 비로 옮긴 뒤에 심각성을 판단해야 한다.

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff hard" title="어려움"></span>
보기 6은 9절 합성자료에서 $h_{ii}$가 $0.0083$–$0.0329$로 작아 $1 - h_{ii}$ 가중이 거의 무해하다고 했고, 지렛값이 큰 점이 섞이면 사정이 달라진다고 했다. 그 조건이 깨지는 설계를 하나 만들어 본다. 오차의 구조 $\sigma_i = 0.5 + 0.35x_i$는 그대로 두고 설계만 바꾸어, $n = 10$개의 점 가운데 아홉 개를 $x = 0$에, 하나를 $x = 10$에 둔다. 상수항이 있는 단순회귀($p = 2$)를 적합한다.

**(1)** $h_{ii}$를 모두 구하고 $\operatorname{tr}(H) = 2$를 확인하시오. $x = 10$인 점의 잔차에 대해 무엇을 말할 수 있는가.

**(2)** 보기 6의 공식으로 $E[s^2]$을 구하시오. 답에 $\sigma_{10} = 4.0$이 어떻게 들어가는가.

**(3)** OLS가 보고하는 $\widehat{\operatorname{Var}}(\hat\beta_1) = s^2/S_{xx}$의 기댓값과 참 분산 $\sum_i c_i^2 \sigma_i^2$을 각각 구해 비를 내시오. 표준오차는 몇 배 어긋나는가.

</div>

??? success "풀이"

    **(1)** 단순회귀에서 $h_{ii} = 1/n + (x_i - \bar x)^2/S_{xx}$다. $\bar x = (9 \times 0 + 10)/10 = 1$이고

    $$
    S_{xx} = 9(0-1)^2 + (10-1)^2 = 9 + 81 = 90
    $$

    이므로

    $$
    h_{ii} = \frac{1}{10} + \frac{1}{90} = 0.111111 \ (x_i = 0, \ \text{아홉 개}),
    \qquad
    h_{ii} = \frac{1}{10} + \frac{81}{90} = 1 \ (x_i = 10)
    $$

    이다. 합은 $9 \times 0.111111 + 1 = 1 + 1 = 2 = p$로 멱등성이 지키는 값이다.

    $h_{ii} = 1$이면 $(I-H)$의 그 행이 **영벡터**이므로 $e_{10} = 0$이 항상 성립한다. 적합선이 그 점을 정확히 지난다는 뜻이고, 당연하다. $x = 10$에 점이 하나뿐이어서 기울기를 그 점이 혼자 결정하기 때문이다. **그러므로 이 점은 잔차에 아무 기여도 하지 못한다.**

    **(2)** $\sigma_0 = 0.5$, $\sigma_{10} = 0.5 + 3.5 = 4.0$이다. 보기 6의 식에 넣으면

    $$
    E[s^2] = \frac{1}{10-2}\Big[9(1 - 0.111111)(0.5)^2 + (1 - 1)(4.0)^2\Big]
    = \frac{1}{8}\big(9 \times 0.888889 \times 0.25\big) = \frac{2.0}{8} = 0.25
    $$

    이다. $9 \times 0.888889 = 8 = n - p$가 정확히 나누어떨어져 $E[s^2] = \sigma_0^2 = 0.25$가 된다.

    **$\sigma_{10} = 4.0$은 계수가 $1 - h_{10} = 0$이라 식에서 완전히 사라진다.** $s^2$은 $x = 10$ 자리의 분산을 **전혀 모른다.** 보기 6에서 가중평균 $6.0853$이 단순평균 $6.0916$과 $0.1\%$밖에 다르지 않았던 것과 정반대의 상황이다.

    **(3)** 보고값의 기댓값은

    $$
    \frac{E[s^2]}{S_{xx}} = \frac{0.25}{90} = 0.00277778,
    \qquad
    \sqrt{0.00277778} = 0.052705
    $$

    이다. 참 분산은 $c_i = (x_i - \bar x)/S_{xx}$로 $c = -1/90 = -0.011111$(아홉 개), $c = 9/90 = 0.1$(하나)이므로

    $$
    \sum_i c_i^2 \sigma_i^2 = 9(0.011111)^2(0.25) + (0.1)^2(16) = 0.00027778 + 0.16 = 0.16027778
    $$

    이고 $\sqrt{0.16027778} = 0.400347$이다. 분산의 비는

    $$
    \frac{0.16027778}{0.00277778} = 57.70,
    \qquad
    \sqrt{57.70} = 7.596
    $$

    **보고된 표준오차가 참값의 $1/7.6$이라 $t$ 통계량이 $7.6$배 부풀려진다.** 왜 이렇게까지 어긋나는가. 참 분산의 $99.8\%$인 $0.16$이 $x = 10$의 한 점에서 온다. 그 점은 $c_i = 0.1$로 다른 점의 $9$배 가중치를 받고 있고, 하필 분산이 가장 큰 자리($\sigma = 4.0$)다. 그런데 $s^2$은 $h_{10} = 1$ 때문에 그 점을 보지 못하고 $x = 0$의 조용한 구름만 보고 $0.25$를 보고한다. 보기 6의 "$1 - h_{ii}$ 가중은 거의 무해하다"는 **지렛값이 고를 때만** 참이다.

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
보기 8의 풀이는 $\sigma_i^2$이 $x$에 대해 U자로 움직이면 브로이시–페이건이 아무것도 보지 못한다고 했다. 그 말을 수로 못 박는다. $x_i \sim U(0,10)$은 그대로 두고 오차의 분산만

$$
\sigma^2(x) = 0.25 + 0.63(x-5)^2
$$

으로 바꾼다.

**(1)** $\sigma$의 최솟값과 최댓값을 구해 9절 합성자료($\sigma = 0.5 + 0.35x$)와 이분산의 크기가 비슷함을 보이시오. $E[\sigma^2(X)]$도 구해 견주시오. $X \sim U(0,10)$이면 $E[(X-5)^2] = 100/12$, $E[X^2] = 100/3$이다.

**(2)** $E[e_i^2] \approx \sigma^2(x_i)$로 보아도 좋다고 하자. $\operatorname{Cov}(\sigma^2(X), X) = 0$임을 보이고, 여기서 $\mathrm{LM} = n\,\widehat{\operatorname{corr}}(e^2, x)^2$에 무슨 일이 생기는지 말하시오. $n$을 늘리면 검정력이 $1$로 가는가.

**(3)** 화이트의 보조회귀는 왜 사정이 다른가. $\sigma^2(x)$를 $1, x, x^2$으로 펼쳐서 답하시오.

</div>

??? success "풀이"

    **(1)** $(x-5)^2$은 $x = 5$에서 $0$, $x = 0$과 $x = 10$에서 $25$다. 따라서

    $$
    \sigma_{\min} = \sqrt{0.25} = 0.5 \ (x = 5),
    \qquad
    \sigma_{\max} = \sqrt{0.25 + 0.63 \times 25} = \sqrt{16} = 4.0 \ (x = 0, 10)
    $$

    이다. 9절 합성자료도 $\sigma$가 $0.5$($x=0$)에서 $4.0$($x=10$)으로 움직이므로 **두 설계의 $\sigma$ 범위가 똑같다**($\sigma_{\max}/\sigma_{\min} = 8$).

    평균도 비슷하다. U자 쪽은

    $$
    E[\sigma^2(X)] = 0.25 + 0.63 \times \frac{100}{12} = 0.25 + 5.25 = 5.50
    $$

    이고 9절 합성자료는 $(0.5+0.35x)^2 = 0.25 + 0.35x + 0.1225x^2$이므로

    $$
    E[\sigma^2(X)] = 0.25 + 0.35 \times 5 + 0.1225 \times \frac{100}{3} = 0.25 + 1.75 + 4.0833 = 6.0833
    $$

    이다. 보기 6의 표본평균(sample mean) $6.0916$과 맞는다. **두 자료는 이분산의 크기가 같은 급이고 모양만 다르다.**

    **(2)** $X$가 $5$에서 대칭이므로 홀수 차 중심적률이 $0$이다.

    $$
    \operatorname{Cov}(\sigma^2(X), X) = 0.63\,\operatorname{Cov}\big((X-5)^2,\, X\big) = 0.63\,E\big[(X-5)^2 (X-5)\big] = 0.63\,E[(X-5)^3] = 0
    $$

    그러므로 표본상관 $\widehat{\operatorname{corr}}(e^2, x)$는 $0$으로 확률수렴한다. 모집단 공분산이 정확히 $0$인 자리에서 표본상관은 $O_p(n^{-1/2})$이므로

    $$
    \mathrm{LM} = n\,\widehat{\operatorname{corr}}(e^2, x)^2 = O_p(1)
    $$

    곧 **$\mathrm{LM}$이 $n$과 무관하게 유계다.** 표본을 아무리 늘려도 기각확률이 $1$로 가지 않는다. 표준편차가 $8$배(분산으로는 $64$배)나 벌어져 있는데도 브로이시–페이건은 이 이분산에 대해 일치검정이 아니다. 9절 합성자료에서 $\mathrm{LM} = 25.43$이 나온 것은 이분산이 심해서가 아니라 이분산이 **$x$와 단조로 움직여서**다.

    **(3)** 괄호를 펼치면

    $$
    \sigma^2(x) = 0.25 + 0.63(x^2 - 10x + 25) = 0.63x^2 - 6.3x + 16
    $$

    이다. 곧 $\sigma^2(x)$는 $1, x, x^2$의 **정확한** 선형결합이다. 화이트의 보조회귀는 그 세 열을 모두 쓰므로 $E[e^2]$의 변동을 하나도 남기지 않고 설명한다. 보조회귀의 모집단 $R^2$이 $0$에서 떨어진 양수로 고정되고 따라서 $\mathrm{LM}_{\text{화이트}} = nR^2 \to \infty$이므로 검정력이 $1$로 간다.

    **같은 크기의 이분산인데 한 검정은 결코 보지 못하고 다른 검정은 반드시 본다.** 가르는 것은 이분산의 세기가 아니라 **보조회귀의 열공간이 참 분산함수를 담고 있는가**이며, $x^2$ 열 하나가 "무력"과 "일치검정"을 나눈다. 보기 9에서 9절 합성자료의 화이트 p 값이 더 컸다고 해서 화이트가 못한 검정인 것이 아니다. 한편 잔차–적합값 그림은 이 자료에서 양 끝이 벌어진 나비넥타이 모양을 보여 주므로 제 할 일을 한다. 8절 표가 그림의 탐지 대상을 "모든 분산 패턴"으로 적은 이유가 이것이다.

<div class="drillbox" markdown>

**연습문제 11.** <span class="diff hard" title="어려움"></span>
보기 9에서 화이트의 $\mathrm{LM}$이 브로이시–페이건보다 $0.7997$ 커졌는데도 p 값은 $4.4$배 커졌고, 풀이는 "$\chi^2$에서 자유도 한 칸은 평균 $1$만큼의 값어치가 있다"고 적었다. 그 값어치를 정확히 재 본다. 브로이시–페이건은 $\mathrm{LM} = 25.4256$, $p = 4.5977 \times 10^{-7}$이었다.

**(1)** $P(\chi^2_2 > t) = e^{-t/2}$가 정확히 성립함을 보이시오.

**(2)** 화이트의 p 값이 브로이시–페이건과 같아지려면 $\mathrm{LM}_{\text{화이트}}$가 얼마여야 하는가. 브로이시–페이건의 값보다 얼마나 커야 하며, $n = 120$에서 보조회귀의 $R^2$으로는 얼마를 더 설명해야 하는가. 실제로 $x^2$ 항이 보탠 것($\mathrm{LM}$ $0.7997$, $R^2$ $0.21854 - 0.21188$)과 견주시오.

**(3)** 같은 손익분기를 유의수준 $0.05$의 자리에서 재면 얼마인가($\chi^2_1, \chi^2_2$의 $0.95$ 분위수는 $3.8415$, $5.9915$다). 꼬리에서 $P(\chi^2_1 > t) \approx \sqrt{2/(\pi t)}\,e^{-t/2}$를 쓰면 손익분기가 $\ln(\pi t/2)$로 적힘을 보이고, "자유도 한 칸은 $1$"이라는 말이 어디서 어긋나는지 말하시오.

</div>

??? success "풀이"

    **(1)** $\chi^2_2$의 밀도는 $f(t) = \frac{1}{2}e^{-t/2}$ $(t > 0)$으로 평균 $2$의 지수분포다. 따라서

    $$
    P(\chi^2_2 > t) = \int_t^\infty \tfrac{1}{2} e^{-u/2}\,du = e^{-t/2}
    $$

    자유도 $2$에서만 꼬리확률이 초등함수로 닫힌다. $\square$

    **(2)** $e^{-t/2} = 4.5977 \times 10^{-7}$을 풀면

    $$
    \frac{t}{2} = -\ln(4.5977 \times 10^{-7}) = 14.5925,
    \qquad
    t = 29.1851
    $$

    이다. 필요한 증가분은

    $$
    29.1851 - 25.4256 = 3.7595,
    \qquad
    \frac{3.7595}{120} = 0.031329 \ (\text{추가 } R^2)
    $$

    인데 실제로 $x^2$ 항이 보탠 것은 $R^2$으로 $0.2185444 - 0.2118804 = 0.0066640$, $\mathrm{LM}$으로 $120 \times 0.0066640 = 0.7997$이다. **필요한 양의 $1/4.7$밖에 안 된다.** 그래서 p 값이 $4.6 \times 10^{-7}$에서 $2.0 \times 10^{-6}$으로 올라갔다.

    **(3)** $0.05$ 자리의 손익분기는 두 분위수의 차 $5.9915 - 3.8415 = 2.1500$이다. 일반식을 얻으려면 $\chi^2_1$의 꼬리를 $\chi^2_2$의 꼬리와 맞추면 된다. 통계량이 $t$에서 $t + \delta$로 커졌을 때 p 값이 같다는 조건은

    $$
    e^{-(t+\delta)/2} = \sqrt{\frac{2}{\pi t}}\, e^{-t/2}
    \quad\Longleftrightarrow\quad
    e^{-\delta/2} = \sqrt{\frac{2}{\pi t}}
    \quad\Longleftrightarrow\quad
    \delta = \ln\frac{\pi t}{2}
    $$

    이다. $t = 3.8415$면 $\ln(6.034) = 1.80$(정확값 $2.15$), $t = 25.4256$면 $\ln(39.94) = 3.69$(정확값 $3.76$)로 꼬리로 갈수록 근사가 좋아진다.

    **자유도 한 칸의 값은 상수 $1$이 아니라 $\ln(\pi t/2)$로 자란다.** 유의수준 $0.05$ 근처에서 약 $2.2$, $\mathrm{LM}$이 $25$쯤 되는 깊은 꼬리에서 약 $3.8$이다. 보기 9의 "평균 $1$"은 귀무가설 아래에서 자유도 한 칸이 통계량에 더하는 기댓값($E[\chi^2_1] = 1$)을 말한 것이고, **p 값의 손익분기는 그보다 두세 배 비싸다.** 쓸모없는 항을 보조회귀에 끼워 넣는 대가는 흔히 생각하는 것보다 크고, 깊은 꼬리에서 더 크다.

<div class="drillbox" markdown>

**연습문제 12.** <span class="diff hard" title="어려움"></span>
정의 1은 이분산이면 OLS가 더 이상 BLUE가 아니라고 하고, 보기 6은 9절 합성자료에서 OLS 기울기의 분산이 WLS의 $2.110$배(효율 $47.4\%$)임을 재었다. 그 말이 설계에 달려 있음을 보인다. 아래에서 $\sigma_i = \sigma(x_i)$는 $x$만의 함수라고 한다.

**(1)** 설계에 서로 다른 $x$ 값이 **둘뿐**이면, $x$만의 함수인 양수 가중치 $w_i = w(x_i)$를 어떻게 주어도 가중최소제곱의 기울기 추정량이 OLS와 똑같음을 보이시오. 따라서 이 설계에서는 이분산이 아무리 심해도 효율 손실이 $0$이다.

**(2)** $x \in \{0, 10\}$에 $60$개씩 두고 $\sigma(0) = 0.5$, $\sigma(10) = 4.0$(9절 합성자료의 양 끝 값)으로 할 때 기울기의 분산과 표준오차를 구하시오. 보기 6이 잰 OLS의 $0.082525$와 WLS의 $0.056809$와 견주시오.

**(3)** (2)가 WLS보다도 좋다. 효율 $47.4\%$라는 수가 무엇을 재고 있었던 것인지 다시 말하시오. 또 같은 설계분포에서 $n$만 늘려 OLS가 WLS($n = 120$)를 따라잡으려면 $n$이 얼마여야 하는가.

</div>

??? success "풀이"

    **(1)** 서로 다른 $x$ 값이 $x_A, x_B$ 둘뿐이면 모수가 $2$개, 설계점이 $2$개이므로 모형이 설계를 **포화**한다. 가중최소제곱은 $\sum_i w_i (y_i - b_0 - b_1 x_i)^2$을 최소화하는데, 적합값이 두 설계점에서 자유롭게 정해지므로 최소화는 두 집단에서 따로 일어난다. 집단 $A$에서 적합값 $\hat\mu_A$는

    $$
    \sum_{i \in A} w_i (y_i - \hat\mu_A)^2 \ \text{을 최소화} \quad\Longrightarrow\quad \hat\mu_A = \frac{\sum_{i \in A} w_i y_i}{\sum_{i \in A} w_i}
    $$

    곧 집단 안의 가중평균이다. 그런데 가중치가 $x$만의 함수이므로 집단 안에서 **모두 같고**($\sigma_i$가 $x$만의 함수일 때의 $w_i = 1/\sigma^2(x_i)$가 그 경우다), 가중평균이 단순평균 $\bar y_A$로 떨어진다. 집단 $B$도 같다. 그러므로 $x$만의 함수인 어떤 양수 가중치에서도

    $$
    \hat\beta_1 = \frac{\hat\mu_B - \hat\mu_A}{x_B - x_A} = \frac{\bar y_B - \bar y_A}{x_B - x_A}
    $$

    이고 OLS도 바로 이 추정량이다. 추정량이 **같은 확률변수**이므로 분산도 같고 효율 손실은 $0$이다. 곧 이 설계에서 OLS는 이분산에도 BLUE다. $\square$

    **(2)** $\Delta = x_B - x_A = 10$, 각 집단 $60$개이므로

    $$
    \operatorname{Var}(\hat\beta_1) = \frac{\operatorname{Var}(\bar y_B) + \operatorname{Var}(\bar y_A)}{\Delta^2}
    = \frac{16/60 + 0.25/60}{100} = \frac{0.270833}{100} = 0.00270833
    $$

    이고 $\operatorname{SE}(\hat\beta_1) = 0.052042$다. 보기 6의 공식으로 다시 재도 같다. $\bar x = 5$, $S_{xx} = 60(25) + 60(25) = 3000$, $c_i = \pm 5/3000 = \pm 1/600$이므로

    $$
    \sum_i c_i^2 \sigma_i^2 = \frac{1}{360000}\big(60 \times 0.25 + 60 \times 16\big) = \frac{975}{360000} = 0.00270833
    $$

    WLS 공식으로도 확인된다. $w_A = 4$, $w_B = 0.0625$, $\sum_i w_i = 243.75$, $\bar x_w = 37.5/243.75 = 0.153846$이므로

    $$
    \sum_i w_i (x_i - \bar x_w)^2 = 240(0.153846)^2 + 3.75(9.846154)^2 = 5.6805 + 363.5503 = 369.2308
    $$

    이고 $1/369.2308 = 0.00270833$이다. 세 계산이 모두 같은 수를 준다.

    **이 두 점 설계의 $0.052042$는 균등설계에서 가중치를 올바로 준 WLS의 $0.056809$보다도 작다.**

    **(3)** $47.4\%$는 "주어진 설계행렬 $X$를 고정한 채 가중치만 바르게 주면 얻는 것"을 잰 수다. 설계를 바꿀 수 있다면 셈이 달라진다. 균등설계의 $S_{xx} \approx 120 \times 100/12 = 1000$이 두 점 설계에서 $3000$으로 세 배가 되고, 그 이득이 가중치의 이득보다 크다. **가중치는 설계를 고정했을 때의 둘째 문제다.**

    $n$에 대해서는, OLS와 WLS의 분산이 모두 $1/n$으로 줄어 비 $2.110$이 $n$에 무관하다. 따라서

    $$
    n = 120 \times 2.110 = 253.2 \;\approx\; 253
    $$

    곧 $n \approx 253$에서 OLS가 WLS($n = 120$)를 따라잡는다. 보기 6의 "표본의 절반 이상을 버린 것과 같다"를 수로 적은 것이다.

    정리하면 **"이분산이면 OLS는 BLUE가 아니다"는 설계가 모형을 포화시키지 않을 때의 말이다.** 가중치가 할 일이 남아 있는지는 $1/\sigma_i^2$으로 다시 재가중했을 때 사영이 달라지는가에 달려 있고, 포화설계에서는 달라지지 않는다.

<div class="drillbox" markdown>

**연습문제 13.** <span class="diff hard" title="어려움"></span>
연습문제 5는 $\operatorname{SD}(Y \mid X) \propto \mu$인 자료에서 로그 변환이 분산을 안정시킨다고 했다. 9절 합성자료는 $\mu(x) = 2 + 1.5x$, $\sigma(x) = 0.5 + 0.35x$다.

**(1)** 변동계수 $\sigma(x)/\mu(x)$가 $[0,10]$에서 단조임을 보이고 그 범위를 구하시오. 로그 변환이 이 자료에 통할 만한가.

**(2)** 델타방법으로 $\operatorname{SD}(\log Y)$의 범위를 구하시오. 원래 자료의 $\sigma$ 비 $8.0$이 로그 척도에서 몇 배로 줄어드는가.

**(3)** 그런데 공짜가 아니다. $E[\log Y] \approx \log(2 + 1.5x)$는 $x$의 직선이 아니다. 이 곡선을 $[0,10]$에서 균등하게 가중하여 직선으로 가장 잘 맞춘 것이 $1.1887 + 0.18597x$이고, 곡선에서 그 직선을 뺀 편차는 $x = 0$에서 $-0.4956$, $x \approx 4.04$에서 $+0.1469$, $x = 10$에서 $-0.2152$다. 이 편차를 (2)의 잡음 크기와 견주고, 로그 변환이 등분산성 진단을 어떻게 바꾸는지 말하시오.

</div>

??? success "풀이"

    **(1)** $\mathrm{CV}(x) = (0.5 + 0.35x)/(2 + 1.5x)$를 미분한다.

    $$
    \mathrm{CV}'(x) = \frac{0.35(2 + 1.5x) - 1.5(0.5 + 0.35x)}{(2+1.5x)^2}
    = \frac{0.7 + 0.525x - 0.75 - 0.525x}{(2+1.5x)^2}
    = \frac{-0.05}{(2+1.5x)^2}
    $$

    $x$ 항이 **정확히 지워져** 분자가 상수 $-0.05 < 0$이다. 그러므로 $\mathrm{CV}$는 $[0,10]$에서 단조감소하고

    $$
    \mathrm{CV}(0) = \frac{0.5}{2} = 0.25,
    \qquad
    \mathrm{CV}(10) = \frac{4.0}{17} = 0.235294
    $$

    이다. 범위는 $[0.2353,\, 0.25]$이고 비는 $0.25 \times 17/4 = 17/16 = 1.0625$다. **$\sigma$를 $x$의 1차함수로 적어 넣었을 뿐인데 변동계수가 $6.25\%$ 안에서 거의 일정하다.** 곧 이 자료는 $\operatorname{SD} \propto \mu$ 모형과 사실상 구별되지 않으므로 연습문제 5의 로그 변환이 통할 자료다.

    **(2)** 델타방법으로

    $$
    \operatorname{Var}(\log Y) \approx \frac{\operatorname{Var}(Y)}{\mu^2} = \mathrm{CV}^2
    \quad\Longrightarrow\quad
    \operatorname{SD}(\log Y) \approx \mathrm{CV} \in [0.2353,\, 0.25]
    $$

    원래 $\sigma$는 $0.5 \to 4.0$으로 $8.0$배였는데 로그 척도에서는 $1.0625$배다. **$8$배의 이분산이 $6\%$로 줄어든다.** 연습문제 7의 척도로 보면 $\widehat{\operatorname{corr}}(e^2, x)$가 거의 $0$이 되어 브로이시–페이건이 더 이상 기각하지 않는 수준이다. (다만 $\mathrm{CV} = 0.25$는 아주 작은 값이 아니어서 델타방법 자체가 거칠고, $x = 0$에서 $P(Y < 0) = \Phi(-2/0.5) = \Phi(-4) = 3.2 \times 10^{-5}$로 로그를 취할 수 없는 관측이 아주 드물게 나온다.)

    **(3)** 편차의 폭은 $-0.4956$에서 $+0.1469$까지 $0.6425$이고, 가장 큰 절댓값 $0.4956$은 (2)의 잡음 표준편차 $0.24$의

    $$
    \frac{0.4956}{0.24} = 2.06 \ \text{배}
    $$

    다. **체계적 편차가 잡음보다 두 배 크다.** 이 정도면 변환 뒤의 잔차–적합값 그림에 깔때기 대신 선명한 곡선이 — 양 끝이 아래로 처지고 가운데가 들리는 모양이 — 나타난다. $n = 120$이면 눈으로도 보이고 어떤 적합결여(lack-of-fit) 검정으로도 잡힌다.

    **로그 변환은 깔때기를 지우는 대신 휨을 만든다.** 등분산성을 사려고 선형성을 팔았다는 뜻이다. 보기 7이 "이 그림에서 읽을 것은 세로 폭뿐"이라고 한 것은 평균구조가 맞을 때의 말이고, 변환 뒤에는 $0$선 주위의 **모양**부터 틀어져 그 읽기가 무효가 된다. 8절이 로버스트 표준오차를 가장 간편하고 안전한 처방으로 꼽는 이유가 여기에 있다. 계수의 뜻도, 평균구조도 건드리지 않기 때문이다.

<div class="drillbox" markdown>

**연습문제 14.** <span class="diff hard" title="어려움"></span>
HC0 에서 HC3 까지

이분산 일치 표준오차는 샌드위치 꼴
$\widehat{\operatorname{Var}}(\hat\beta) = (X^\top X)^{-1} X^\top \hat\Omega X (X^\top X)^{-1}$
이고, 판본마다 $\hat\Omega$ 의 대각원소가 다르다($p$ 는 절편까지 센 계수의 개수, 곧 $X$ 의 열 수다).

$$
\text{HC0}: e_i^2, \qquad
\text{HC1}: \frac{n}{n-p}e_i^2, \qquad
\text{HC2}: \frac{e_i^2}{1-h_{ii}}, \qquad
\text{HC3}: \frac{e_i^2}{(1-h_{ii})^2}
$$

**(a)** $E[e_i^2] = (1-h_{ii})\sigma^2$ (등분산일 때)을 써서 HC0 이 왜 아래로 편향되는지
설명하라.

**(b)** HC2 와 HC3 의 보정이 각각 무엇을 겨냥하는지 적어라.

**(c)** 지렛값 $h_{ii}$ 가 큰 관측값이 있을 때 어느 판본이 가장 안전한가? 왜인가?

</div>

??? success "풀이"

    **(a)** 잔차는 참 오차보다 **작다.** 최소제곱이 잔차를 줄이는 방향으로 적합하기 때문이고,
    그 축소량이 정확히 $1 - h_{ii}$ 다. HC0 은 $e_i^2$ 을 그대로 쓰므로 $\sigma_i^2$ 을
    평균적으로 과소추정하고, 따라서 표준오차도 작게 나온다. 표본이 작을수록 $h_{ii}$ 가 커져
    편향이 심해진다.

    **(b)** HC2 는 (a)의 편향을 **정확히** 되돌린다. $e_i^2/(1-h_{ii})$ 의 기댓값이
    등분산일 때 $\sigma^2$ 이기 때문이다. HC3 은 한 번 더 나누어 **잭나이프(jackknife)**
    근사가 된다. 관측값 $i$ 를 빼고 적합한 모형으로 $y_i$ 를 예측한 잔차가 정확히 $e_i/(1-h_{ii})$ 이므로, 그
    제곱을 쓰는 셈이다. HC3 은 의도적으로 **살짝 보수적**이다.

    **(c)** **HC3 이 가장 안전하다.** 지렛값이 큰 관측값은 자기 자신을 끌어당겨 잔차를 아주
    작게 만드는데($h_{ii} \to 1$ 이면 $e_i \to 0$), HC0 은 그 작은 잔차를 그대로 믿어
    "이 관측은 오차가 거의 없다" 고 잘못 읽는다. $(1-h_{ii})^2$ 으로 나누면 그 관측의 몫이
    크게 복원된다. 모의실험에서도 $n$ 이 작거나 지렛값이 고르지 않은 설계에서 HC3 의 포함률이 가장
    명목값에 가깝다. 그래서 **기본값으로 HC3** 을 권한다.

<div class="drillbox" markdown>

**연습문제 15.** <span class="diff hard" title="어려움"></span>
로버스트 표준오차로도 못 고치는 것

로버스트 표준오차는 계수의 추론을 구해 준다. 그러나 구해 주지 못하는 것이 있다.

**(a)** 새 관측값에 대한 **예측구간**(prediction interval)이 이분산 아래에서 왜 틀리는지 설명하라. 로버스트
표준오차가 이것을 고쳐 주는가?

**(b)** 예측구간을 제대로 만들려면 무엇을 추정해야 하는가? 방법을 둘 들어라.

**(c)** 효율성의 손실은 얼마나 되는가? 분산비가 큰 상황에서 OLS 와 WLS 의 차이를 개념적으로
논하라.

**(d)** 이 모든 것을 종합해, 이분산을 발견했을 때의 결정 흐름을 세 줄로 적어라.

</div>

??? success "풀이"

    **(a)** 예측구간의 폭은 $\sqrt{\operatorname{Var}(\hat y_0) + \sigma^2}$ 에 비례하는데,
    둘째 항 $\sigma^2$ 이 **그 지점의 오차분산** $\sigma_0^2$ 이어야 한다. 이분산이면
    $\sigma_0^2$ 이 $x_0$ 마다 다른데 OLS 는 하나의 $\hat\sigma^2$ 을 쓰므로, 분산이 큰 구간
    에서는 구간이 **너무 좁고** 작은 구간에서는 **너무 넓다.**

    **로버스트 표준오차는 이것을 고치지 못한다.** 샌드위치 추정량이 고치는 것은
    $\operatorname{Var}(\hat\beta)$, 곧 첫째 항뿐이다. 둘째 항은 계수의 불확실성이 아니라
    **개별 관측의 변동**이라 전혀 다른 양이다.

    **(b)** 지점별 분산 $\sigma^2(x)$ 를 추정해야 한다.

    1. **분산 함수를 모형화한다.** 제곱잔차(또는 $\log e_i^2$)를 $x$ 에 회귀해
       $\hat\sigma^2(x)$ 를 얻고 예측구간에 넣는다.
    2. **분위수 회귀** 를 쓴다. $0.025$ 와 $0.975$ 분위수를 직접 적합하면 분산 구조를
       모형화하지 않고도 지점별로 폭이 달라지는 구간을 얻는다. 등각예측(conformal
       prediction)의 국소 판본도 같은 자리를 겨냥한다.

    **(c)** WLS 는 분산이 큰 관측값을 덜 믿으므로 정보를 더 효율적으로 쓴다. 분산비가 클수록
    이득이 커지는데, 극단적으로 일부 관측의 분산이 $100$ 배라면 OLS 는 사실상 그 잡음에 끌려
    다니고 WLS 는 그것을 거의 무시한다. 다만 **가중치가 틀리면 손해**다. 잘못된 분산 모형으로
    가중치를 주면 효율도 잃고 추론도 틀린다. 그래서 분산 구조에 확신이 있을 때만 WLS 로
    가고, 아니면 OLS + HC3 에 머무는 것이 보통이다.

    **(d)** 흐름은 이렇다.

    1. **계수 해석이 목적이면** OLS 추정값 + HC3 표준오차. 가장 값싸고 안전하다.
    2. **예측이 목적이면** 분산 함수를 모형화하거나 분위수 회귀로 간다. 로버스트 표준오차는
       도움이 되지 않는다.
    3. **분산 구조를 믿을 만큼 알고 효율이 중요하면** WLS. 집계자료의 $1/n_i$ 처럼 구조가
       설계에서 나오는 경우가 대표적이다.

<div class="drillbox" markdown>

**연습문제 16.** <span class="diff med" title="중간"></span>
원잔차, 표준화 잔차, 스튜던트화(외부 스튜던트화) 잔차의 차이를 설명하라. 이상치(outlier) 탐지에는 어느 것이 가장 적절하며 왜 그런가?

</div>

??? success "풀이"

    - **원잔차:** $e_i = Y_i - \hat{Y}_i$. 분산이 서로 다르므로($\text{Var}(e_i) = \sigma^2(1 - h_{ii})$) 관측값끼리 직접 비교하면 오도할 수 있다.

    - **표준화(내부 스튜던트화) 잔차:** $r_i = e_i / (\hat{\sigma}\sqrt{1 - h_{ii}})$. 각 잔차를 그 추정 표준편차로 나눈다. 모형 가정 아래에서 근사적으로 $N(0,1)$을 따른다.

    - **외부 스튜던트화 잔차:** $t_i = e_i / (\hat{\sigma}_{(i)}\sqrt{1 - h_{ii}})$. 여기서 $\hat{\sigma}_{(i)}$는 관측값 $i$를 뺀 뒤 추정한 값이다. $p$를 절편을 포함한 모수의 수라 하면(보기 11의 $p = 2$와 같은 약속) 오차가 정규이면 자유도 $n - p - 1$의 정확한 $t$ 분포를 따른다.

    이상치 탐지에는 **외부 스튜던트화 잔차**가 가장 적절하다. 문제의 이상치 자체 때문에 부풀려지지 않은 분산 추정을 쓰므로 그 관측값이 정말 극단적인지를 더 정직하게 평가한다.

<div class="drillbox" markdown>

**연습문제 17.** <span class="diff med" title="중간"></span>
척도–위치 그림에 뚜렷한 상승 추세가 나타난다. 이것이 무엇을 나타내며 표준적인 잔차–적합값 그림과 어떻게 다른지 기술하라.

</div>

??? success "풀이"
    **척도–위치 그림**은 $\sqrt{|\text{표준화 잔차}|}$를 적합값에 대해 그린다. 상승 추세는 잔차의 **산포**(절대 크기로 잰 것)가 적합값과 함께 커진다는 뜻이며 **이분산**을 나타낸다.

    표준적인 잔차–적합값 그림과 다른 점은 잔차의 부호가 아니라 **크기**에만 집중한다는 것이다. 표준 그림에서도 이분산이 깔때기 모양으로 나타날 수 있지만, 척도–위치 그림은 부호를 없애 폭 하나만 보게 하고 제곱근으로 절댓값의 왜도를 줄여 평활선을 안정시키므로 분산의 증가를 훨씬 쉽게 탐지할 수 있다(그 대가는 연습문제 19가 따진다).

<div class="drillbox" markdown>

**연습문제 18.** <span class="diff med" title="중간"></span>
보기 11은 $n = 100$, $p = 2$, 참 $\sigma = 10$인 자료에서 잔차제곱평균 $\frac1n\sum_i e_i^2 = 114.171$과 $\hat\sigma = \sqrt{\text{SSE}/(n-p)} = 10.7936$을 함께 출력했다.

**(1)** 두 수가 서로 어떤 관계인지 식으로 적고, $114.171$만 가지고 $\hat\sigma = 10.7936$을 되살려 보시오.

**(2)** 어떤 독자가 $114.171$을 참값 $\sigma^2 = 100$과 견주어 "$14.2\%$ 높다"고 읽었다. 그런데 풀이는 불일치를 $16.5\%$라고 적었다. 두 수가 왜 다른지 설명하고, 그 차이를 식으로 맞추시오.

**(3)** 보기 11 의 자료에서는 둘의 차이가 작다. $n$으로 나눈 값이 $\sigma^2$을 $20\%$나 낮게 잡으려면 $n$과 $p$가 어떤 관계여야 하는가. 그런 $(n, p)$를 하나 들고, 그런 상황에서 잔차 띠의 폭으로 $\sigma$를 눈대중하는 일이 왜 위험한지 한 줄로 쓰시오.

</div>

??? success "풀이"

    **(1) 두 수의 관계.** 분모만 다르다. $\text{SSE} = \sum_i e_i^2$이므로

    $$
    \frac{1}{n}\sum_i e_i^2 = \frac{\text{SSE}}{n}
    = \frac{n-p}{n}\cdot\frac{\text{SSE}}{n-p}
    = \hat\sigma^2\,\frac{n-p}{n}
    $$

    이다. 곧 잔차제곱평균은 $\hat\sigma^2$을 $(n-p)/n = 98/100 = 0.98$배 한 값이다. 거꾸로 풀면

    $$
    \hat\sigma = \sqrt{\frac{n}{n-p}\cdot\frac1n\sum_i e_i^2}
    = \sqrt{\frac{100}{98}\times 114.171}
    = \sqrt{116.5010} = 10.7936
    $$

    으로 출력된 값이 정확히 되살아난다.

    **(2) 분모를 섞어 읽은 탓이다.** $\frac1n\sum e_i^2$이 겨냥하는 것은 $\sigma^2$이 아니라 $(n-p)\sigma^2/n = 98$이다. 그러므로 불일치는

    $$
    \frac{114.171}{98} = 1.16501
    \qquad\text{즉 } 16.5\%
    $$

    이고, 이것은 $\hat\sigma^2/\sigma^2 = 116.5010/100 = 1.16501$과 **같은 수**다. 반면 독자가 계산한 것은

    $$
    \frac{114.171}{100} = 1.14171
    \qquad\text{즉 } 14.2\%
    $$

    이다. 두 비의 관계는 바로 (1)의 인수다.

    $$
    1.16501 \times \frac{n-p}{n} = 1.16501 \times 0.98 = 1.14171
    $$

    곧 독자는 **$2\%$의 구조적 수축을 표집오차로 착각**했다. 부호가 반대 방향이어서 실제 불일치 $16.5\%$를 $14.2\%$로 깎아 보고한 셈이다.

    **(3) $p/n$이 커질 때.** $(n-p)/n = 0.8$, 곧 $p = n/5$여야 한다. 예컨대 $n = 10$, $p = 2$가 그렇다. $n = 20$, $p = 4$도 같다.

    이때 잔차 띠의 폭은 $\sigma$가 아니라 $\sigma\sqrt{0.8} = 0.894\sigma$ 쪽에 맞춰 좁아져 보인다. **적합하는 모수가 많아지면 잔차는 그만큼 수축하므로, 띠의 폭을 그대로 $\sigma$로 읽으면 $\sigma$를 체계적으로 낮게 잡는다.** 이 편향은 $p/n$이 작을 때만 무시할 수 있다. 보기 11처럼 $p/n = 0.02$이면 수축은 $\sqrt{0.98} = 0.99$배로 무시할 만하다 — 거기서 $\pm 2\hat\sigma$ 밖의 점이 기댓값 $5$개보다 적게 세어진 까닭은 이 수축이 아니라 그 표본의 $\hat\sigma$가 부푼 데 있었다.

<div class="drillbox" markdown>

**연습문제 19.** <span class="diff med" title="중간"></span>
보기 13은 척도–위치 그림의 평활선이 $0.7258$에서 $0.6442$로 내려가는 것을 보고 **제곱한 비** $0.7876$을 "$\sigma$의 비"로 읽었다. 보기 10의 이분산 자료에서는 같은 비가 $7.90$이었다.

**(1)** 왜 높이의 비를 **제곱**해야 $\sigma$의 비가 되는지, 세로축이 무엇인지에서 출발해 보이시오. 국소적으로 오차의 표준편차가 $\sigma(x)$라고 두면 된다.

**(2)** 보기 10의 $\sigma$ 비 $7.90$은 척도–위치 그림에서 높이 몇 배로 보이는가. 또 참 $\sigma$가 그림의 왼쪽에서 오른쪽으로 꼭 **두 배**가 되는 자료라면 평활선의 높이는 몇 배가 되는가.

**(3)** (2)의 답을 보고, 척도–위치 그림이 이분산을 **찾기 쉽게** 만든다는 설명과 어떻게 양립하는지 쓰시오.

</div>

??? success "풀이"

    **(1) 세로축이 $\sqrt{\lvert\cdot\rvert}$이기 때문이다.** 세로축은 $v_i = \sqrt{\lvert r_i\rvert}$이고 $r_i$는 표준화 잔차다. 국소 표준편차가 $\sigma(x_i)$이면 $e_i \approx \sigma(x_i) Z_i$이고, 표준화는 자료 전체의 한 수 $\hat\sigma$로 나누므로

    $$
    r_i \approx \frac{\sigma(x_i)}{\hat\sigma} Z_i,
    \qquad
    v_i = \sqrt{\lvert r_i \rvert} \approx \sqrt{\frac{\sigma(x_i)}{\hat\sigma}}\,\sqrt{\lvert Z_i\rvert}
    $$

    이다. 양변의 기댓값을 보기 13 (1)의 상수와 함께 쓰면

    $$
    E[v_i] \approx 0.822179 \sqrt{\frac{\sigma(x_i)}{\hat\sigma}}
    $$

    이므로 두 자리 $x_a, x_b$에서의 높이의 비는 $\sqrt{\sigma(x_b)/\sigma(x_a)}$다. **제곱해야 $\sigma$의 비가 된다.** 전체를 나눈 $\hat\sigma$는 비를 취할 때 약분되어 사라지므로, 표준화를 어떻게 했든 비는 영향을 받지 않는다는 점도 함께 따라온다.

    **(2) 제곱근만큼 눌린다.** $\sigma$ 비 $7.90$은 높이의 비

    $$
    \sqrt{7.90} = 2.811
    $$

    로 보인다. **$0.822$ 를 그대로 곱하면 안 된다** — 그것은 $\sigma$ 가 한결같은 자료의 높이이고, 여기서는 잔차를 **하나의** $\hat\sigma$ 로 표준화하므로 좁은 쪽 끝이 그 아래로 내려간다. 높이는 $0.822\sqrt{\sigma_i/\hat\sigma}$ 이고 $\hat\sigma \approx \sqrt{E[\sigma^2]} = 2.4664$ 이므로 설계상 양 끝의 $\sigma = 0.5$ 와 $4.0$ 에서 높이가 $0.370$ 과 $1.047$ 이다. 비는 $\sqrt{8} = 2.83$ 으로 $2.811$ 과 거의 같되 두 높이가 함께 내려앉은 것이고, 보기 10 이 잰 $0.4066 \to 1.1431$ 이 바로 그 자리다. $\sigma$가 두 배가 되는 자료라면

    $$
    \sqrt{2} = 1.414
    \qquad\text{곧 } 41.4\%
    $$

    만 올라간다. 거꾸로 평활선이 $10\%$ 올라간 것을 보았다면 $\sigma$는 $1.1^2 = 1.21$배, 곧 $21\%$ 늘어난 것이다.

    **(3) 눌리는 대신 깨끗해진다.** 제곱근은 신호를 **줄인다.** 보통의 잔차그림에서는 $\sigma$가 두 배일 때 띠의 폭도 두 배($100\%$ 증가)로 벌어지는데, 척도–위치 그림에서는 같은 일이 $41\%$로 줄어든다. 그러니 "더 잘 보인다"는 말은 신호를 키운다는 뜻이 아니다.

    얻는 것은 **잡음 쪽**이다. 보기 13에서 $\lvert r\rvert$의 왜도 $+0.520$이 $\sqrt{\lvert r\rvert}$에서 $-0.0001$로 떨어졌다. 왜도가 큰 세로축에서는 큰 값 몇 개가 평활선을 끌어당겨 **없는 추세를 만들어 내는데**, 제곱근이 그 꼬리를 눌러 평활선을 믿을 수 있게 한다. 곧 분자(신호)는 제곱근만큼 줄지만 분모(평활선의 변동)가 더 많이 줄어 **신호 대 잡음비가 올라간다.** 부호를 없애 폭 하나만 보게 만든 것도 같은 방향의 이득이다.

<div class="drillbox" markdown>

**연습문제 20.** <span class="diff hard" title="어려움"></span>
보기 13의 코드는 표준화를 `data['Residuals'] / np.std(data['Residuals'])`로, 곧 $n$으로 나눈 표준편차로 했다. 연습문제 16의 정의 $r_i = e_i/(\hat\sigma\sqrt{1-h_{ii}})$와는 다른 식이다.

**(1)** 절편이 있는 적합에서 $\sum_i e_i = 0$임을 쓰면 `np.std`의 값이 $\sqrt{\text{SSE}/n}$이다. 이것이 $\hat\sigma\sqrt{1 - p/n}$과 **정확히** 같음을 보이고, $\operatorname{tr}(H) = p$를 써서 $p/n$이 지렛값의 **평균**임을 보이시오. 보기 11의 수 $\hat\sigma = 10.7936$과 $\frac1n\sum e_i^2 = 114.171$로 확인하시오.

**(2)** 그러므로 코드의 지름길은 어떤 관측값에서 정확하고 어떤 관측값에서 틀리는가. 틀리는 크기를 $h_{ii}$의 함수로 적고, $h_{ii} = 0.10$인 점과 $h_{ii} = 0.5$인 점에서 값을 넣어 보시오. 척도–위치 그림의 **높이**로는 그 불일치가 얼마가 되는가.

**(3)** 보기 13의 그림에서 이 지름길이 문제를 일으켰다고 볼 수 있는가. 판단의 근거를 쓰시오.

</div>

??? success "풀이"

    **(1) 두 분모는 평균 지렛값에서 정확히 일치한다.** 절편이 있으면 $\bar e = 0$이므로 `np.std`(기본 `ddof=0`)는

    $$
    \sqrt{\frac1n\sum_i (e_i - \bar e)^2} = \sqrt{\frac{\text{SSE}}{n}}
    $$

    이다. 한편 $\hat\sigma^2 = \text{SSE}/(n-p)$이므로

    $$
    \hat\sigma\sqrt{1 - \frac{p}{n}}
    = \sqrt{\frac{\text{SSE}}{n-p}\cdot\frac{n-p}{n}}
    = \sqrt{\frac{\text{SSE}}{n}}
    $$

    로 **항등적으로 같다.** 근사가 아니다.

    지렛값의 평균은 $p/n$이다. $H = X(X^\top X)^{-1}X^\top$에서

    $$
    \operatorname{tr}(H) = \operatorname{tr}\big((X^\top X)^{-1} X^\top X\big) = \operatorname{tr}(I_p) = p
    \quad\Longrightarrow\quad
    \frac1n\sum_i h_{ii} = \frac{p}{n}
    $$

    이고, 이것이 보기 11에서 쓴 $\operatorname{tr}(I - H) = n - p$의 다른 얼굴이다. 곧 **코드의 분모는 "모든 점의 $h_{ii}$를 평균값으로 바꿔 치운" 올바른 분모**다.

    수로 확인하면 $\sqrt{114.171} = 10.6851$이고

    $$
    \hat\sigma\sqrt{1 - p/n} = 10.7936 \times \sqrt{0.98} = 10.7936 \times 0.98995 = 10.6851
    $$

    로 일치한다.

    **(2) 지렛값이 평균을 벗어나는 점에서 틀린다.** 두 표준화의 비는

    $$
    \frac{r_i^{\text{코드}}}{r_i^{\text{정의}}}
    = \frac{\hat\sigma\sqrt{1-h_{ii}}}{\hat\sigma\sqrt{1-p/n}}
    = \sqrt{\frac{1-h_{ii}}{1-p/n}}
    $$

    이다. $h_{ii} = p/n$인 점에서는 정확히 $1$이고, $h_{ii} > p/n$이면 $1$보다 작다. 곧 **지렛값이 큰 점은 코드가 실제보다 작게 그린다.** 보기 13은 $p/n = 0.02$이므로

    - $h_{ii} = 0.10$: $\sqrt{0.90/0.98} = \sqrt{0.91837} = 0.9583$, 곧 $4.2\%$ 작게.
    - $h_{ii} = 0.5$: $\sqrt{0.50/0.98} = \sqrt{0.51020} = 0.7143$, 곧 $28.6\%$ 작게.

    세로축은 다시 제곱근을 취하므로 불일치가 또 절반(로그 척도에서)으로 줄어든다. 높이의 비는 $\sqrt{0.9583} = 0.9789$와 $\sqrt{0.7143} = 0.8452$, 곧 $2.1\%$와 $15.5\%$다.

    **(3) 보기 13에서는 문제가 없다.** $n = 100$, $p = 2$인 단순회귀(simple linear regression)이고 $x_i \sim N(0,1)$이라 $h_{ii} = \frac1n + (x_i-\bar x)^2/S_{xx}$가 모두 작다. $\lvert x_i - \bar x\rvert$가 표본표준편차의 $3$배인 극단점이라도 $S_{xx} \approx n$이므로 $h_{ii} \approx 0.01 + 0.09 = 0.10$이고, (2)에서 보았듯 높이로는 $2\%$ 어긋난다. 보기 13의 평활선이 양 끝에서 $0.726$과 $0.644$로 $11\%$ 차이가 난 것에 비하면 **읽기에 영향을 줄 크기가 아니다.**

    위험한 쪽은 반대 상황이다. $n$이 작거나 설명변수가 많아 $p/n$이 크거나, 한두 점이 멀리 떨어져 $h_{ii}$가 $0.5$에 이르는 자료라면 지름길이 **바로 그 점을 작게 그려** 가장 보고 싶은 이상치를 숨긴다. 연습문제 16이 이상치 탐지에 외부 스튜던트화 잔차를 쓰라고 한 것과 같은 까닭이다.

<div class="drillbox" markdown>

**연습문제 21.** <span class="diff hard" title="어려움"></span>
보기 12는 적합값 사분위별 잔차의 표준편차를 $1.6495,\ 2.7632,\ 3.2007,\ 2.1579$(각 구간 $n = 13, 12, 12, 13$)로 재고, 단조가 아니므로 이분산이 아니라고 읽었다.

**(1)** 보기 6의 $\mathbf e = (I - H)\boldsymbol\varepsilon$ 에서 나오는 $\operatorname{Var}(e_i) = \sigma^2(1 - h_{ii})$를 쓰면, 이 자료에서 사분위별 잔차의 폭이 **어느 방향으로** 기울어야 하는지 예측할 수 있다. 방향을 말하고, 그 효과의 크기를 $h_{ii}$의 상한으로 근사하시오.

**(2)** 정규 표본에서 $m$개로 센 표준편차는 $\operatorname{sd}(\log s) \approx 1/\sqrt{2(m-1)}$를 따른다. 가장 넓은 구간과 가장 좁은 구간의 비 $3.2007/1.6495$가 몇 표준오차인지 재고, 네 구간 가운데서 양끝을 **골라낸** 것까지 셈에 넣어 판정하시오.

**(3)** 브로이시–페이건의 $p = 0.418$은 (2)의 물음에 답해 주는가. 이 검정이 무엇에 대해 검정력을 갖는지 생각해 답하시오.

</div>

??? success "풀이"

    **(1) 가운데가 넓어야 한다, 아주 조금.** $\hat y$가 $x$의 증가함수이므로 적합값의 사분위는 곧 $x$의 사분위다. 단순회귀에서

    $$
    h_{ii} = \frac1n + \frac{(x_i - \bar x)^2}{S_{xx}}
    $$

    이므로 $x$가 극단일수록 $h_{ii}$가 크고, $\operatorname{Var}(e_i) = \sigma^2(1-h_{ii})$가 작다. 곧 **Q1과 Q4의 잔차가 Q2, Q3보다 좁은 것이 구조적으로 옳은 방향**이며, 관측된 $1.65,\ 2.76,\ 3.20,\ 2.16$의 모양과 방향이 맞는다.

    크기는 그러나 미미하다. $n = 50$, $S_{xx} = 63.34$이고 가장 먼 점이 $\lvert x - \bar x\rvert \approx 2.5$라 해도

    $$
    h_{ii} \le \frac{1}{50} + \frac{2.5^2}{63.34} = 0.02 + 0.0987 = 0.119
    $$

    이고, 표준편차의 인수는 $\sqrt{1 - 0.119} = 0.939$다. 곧 **가장 극단적인 한 점조차 $\sigma$보다 $6\%$ 좁을 뿐**이고, 구간 평균으로는 그보다 훨씬 작다. $1.65$ 대 $3.20$의 $94\%$ 차이를 이것으로 설명할 수는 없다.

    **(2) 고른 것까지 넣으면 잡음이다.** 비의 로그는

    $$
    \log\frac{3.2007}{1.6495} = \log 1.9404 = 0.6629
    $$

    이고, 두 구간이 독립이라 보면 표준오차가

    $$
    \sqrt{\frac{1}{2(13-1)} + \frac{1}{2(12-1)}}
    = \sqrt{0.04167 + 0.04545} = \sqrt{0.08712} = 0.2952
    $$

    이다. 따라서 $z = 0.6629/0.2952 = 2.25$이고, **미리 정해 둔 한 쌍**이었다면 양측 $p = 0.025$로 유의하다.

    그러나 이 쌍은 네 구간을 다 본 뒤 가장 넓은 것과 가장 좁은 것을 **골라낸** 것이다. 비교 가능한 쌍이 $\binom{4}{2} = 6$개이므로 본페로니로 고치면

    $$
    p_{\text{조정}} \approx 6 \times 0.0247 = 0.148
    $$

    로 유의하지 않다. 범위로 직접 따져도 같다. 한 구간의 $\log s$ 표준오차가 약 $1/\sqrt{2 \times 11.5} = 0.209$ 이므로 관측된 벌어짐 $0.663$ 은 그 $3.2$ 배인데, 표준정규 $4$ 개의 범위는 평균이 $2.06$ 이고 $90$ 번째 백분위수가 약 $3.24$ 다. 곧 이 벌어짐은 열 번에 한 번쯤 나오는, **네 개를 뽑았을 때 흔히 나오는 벌어짐**이다. 따라서 보기 12의 판정이 옳고, 다만 그 근거는 "단조가 아니다"보다 이 다중성 계산이 정확하다.

    **(3) 답해 주지 않는다. 다른 것을 검정한 것이다.** 보기 12가 쓴 것은 설계행렬 $(\mathbf 1, \mathbf x)$에 대한 브로이시–페이건, 곧 $e_i^2$을 $1$과 $x_i$에 회귀한 보조검정이다. 이것은 분산이 $x$에 대해 **단조(선형)로** 변하는 대안에만 검정력을 갖는다.

    그런데 (1)과 (2)가 다룬 모양은 **가운데가 부푼 비단조** 형태다. 그런 모양은 $e_i^2$과 $x_i$의 상관을 거의 0으로 남기므로, 분산이 정말 그렇게 변해도 브로이시–페이건은 통과한다. 이 대안을 잡으려면 보조회귀에 $x^2$을 넣어야 한다.

    요컨대 $p = 0.418$은 **"분산에 $x$ 방향의 기울기가 없다"**는 말이고, "분산이 일정하다"는 말이 아니다. $\operatorname{corr}(\lvert e\rvert, \hat y) = 0.126$도 똑같이 기울기만 본다. 비단조 모양에 대한 판정은 (2)의 구간별 셈과 다중성 보정에서 나왔다. **검정의 $p$를 읽을 때는 그 검정이 어느 대안을 겨누는지 함께 읽어야 한다.**

<div class="drillbox" markdown>

**연습문제 22.** <span class="diff med" title="중간"></span> 반대 패턴, 곧 분산이 $x$에 따라 줄어드는 자료를 생성하라(예: $\sigma_i = 10 - 0.8x_i$). OLS와 WLS를 적합하라. 계수 정확도의 관점에서 WLS가 여전히 OLS보다 나은가?

</div>

??? success "풀이"

    ```python
    sigma_rev = 10 - 0.8 * x
    y_rev = 3.0 + 2.0 * x + np.random.normal(0, sigma_rev)
    w_rev = 1.0 / sigma_rev ** 2
    beta_ols_rev = ols_fit(X, y_rev)
    beta_wls_rev = wls_fit(X, y_rev, w_rev)
    ```

    그렇다. 분산이 커지든 줄어들든 방향과 무관하게, 올바른 가중치를 쓴 WLS의 분산은 OLS보다 크지 않다(연습문제 31의 포화설계처럼 같아지는 경우를 빼면 더 작다). WLS는 올바른 가중치를 쓰므로 이분산 오차로 일반화된 가우스–마르코프 정리 아래에서 최량선형불편추정량(BLUE)이 된다.

<div class="drillbox" markdown>

**연습문제 23.** <span class="diff med" title="중간"></span> 모든 $i$에 대해 가중치가 같으면($w_i = c$) WLS가 OLS로 환원됨을 보여라. 이는 두 방법의 관계에 대해 무엇을 말해 주는가?

</div>

??? success "풀이"

    모든 $i$에 대해 $w_i = c$이면 $\mathbf{W} = c\mathbf{I}$이므로

    $$
    \hat{\boldsymbol{\beta}}_{\text{WLS}} = (\mathbf{X}^\top c\mathbf{I}\,\mathbf{X})^{-1}\mathbf{X}^\top c\mathbf{I}\,\mathbf{y} = (c\mathbf{X}^\top\mathbf{X})^{-1}c\mathbf{X}^\top\mathbf{y} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y} = \hat{\boldsymbol{\beta}}_{\text{OLS}}.
    $$

    OLS는 모든 관측값에 같은 가중치를 주는 WLS의 특수한 경우이며, 등분산 가정이 성립할 때 적절하다.

<div class="drillbox" markdown>

**연습문제 24.** <span class="diff med" title="중간"></span> 실제로는 $\sigma_i^2$을 모른다. 먼저 OLS를 적합하고, $\ln(e_i^2)$을 $x_i$에 회귀시켜 분산함수를 추정한 뒤, 추정된 가중치로 WLS를 적용하는 실행가능 WLS(feasible WLS, FWLS)를 구현하라.

</div>

??? success "풀이"

    ```python
    resid_ols = y - X @ beta_ols
    log_resid_sq = np.log(resid_ols ** 2 + 1e-10)
    gamma = np.linalg.lstsq(X, log_resid_sq, rcond=None)[0]
    sigma_hat = np.sqrt(np.exp(X @ gamma))
    w_feas = 1.0 / sigma_hat ** 2
    beta_fwls = wls_fit(X, y, w_feas)
    ```

    실행가능 WLS는 알려진 가중치 대신 추정된 가중치를 쓴다. 추정량은 일치성을 갖고, **분산함수의 모형이 옳으면** 점근적으로 참 가중치의 WLS만큼 효율적이다(증명은 생략한다). 여기서 쓴 $\sigma^2(x) = e^{\gamma_0 + \gamma_1 x}$ 는 참 분산 $(0.5+1.5x)^2$ 과 꼴이 달라 그 효율에 못 미친다(연습문제 32). 또 가중치를 아는 WLS에 비해 작은 표본에서는 효율이 떨어질 수 있다.

<div class="drillbox" markdown>

**연습문제 25.** <span class="diff med" title="중간"></span> 공분산 구조 $\boldsymbol{\Sigma} = \mathrm{diag}(\sigma_1^2, \ldots, \sigma_n^2)$을 알 때 $\hat{\boldsymbol{\beta}}_{\text{WLS}}$가 BLUE임을 증명하라.

</div>

??? success "풀이"

    변환으로 보통의 가우스–마르코프 정리에 돌려보낸다. $\boldsymbol{\Sigma}^{-1/2} = \mathrm{diag}(1/\sigma_1, \ldots, 1/\sigma_n)$을 양변에 곱하면 $\tilde{\mathbf y} = \tilde{\mathbf X}\boldsymbol\beta + \tilde{\boldsymbol\varepsilon}$이고 $\mathrm{Var}(\tilde{\boldsymbol\varepsilon}) = \boldsymbol{\Sigma}^{-1/2}\boldsymbol{\Sigma}\boldsymbol{\Sigma}^{-1/2} = \mathbf I$로 등분산이다. $\mathbf y$의 선형불편추정량은 $\tilde{\mathbf y}$의 선형불편추정량과 일대일로 대응하므로(가역 선형변환이다), 변환된 모형의 BLUE인 OLS가 원래 모형의 BLUE이기도 하다. 그 OLS를 원래 변수로 적은 것이 일반화 가우스–마르코프 정리의 결론, 곧 $\mathrm{Var}(\boldsymbol{\varepsilon}) = \boldsymbol{\Sigma}$일 때 $\boldsymbol{\beta}$의 BLUE

    $$
    \hat{\boldsymbol{\beta}}_{\text{GLS}} = (\mathbf{X}^\top\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}\mathbf{X}^\top\boldsymbol{\Sigma}^{-1}\mathbf{y}.
    $$

    $\boldsymbol{\Sigma}$가 대각행렬이면 $\boldsymbol{\Sigma}^{-1} = \mathrm{diag}(1/\sigma_1^2, \ldots, 1/\sigma_n^2) = \mathbf{W}$이다. 따라서 $\hat{\boldsymbol{\beta}}_{\text{GLS}} = \hat{\boldsymbol{\beta}}_{\text{WLS}}$이다. "최선"이란 모든 선형불편추정량 가운데 분산이 가장 작다는 뜻으로, 임의의 선형불편 $\tilde{\boldsymbol{\beta}}$와 임의의 방향 $\mathbf{a}$에 대해 $\mathrm{Var}(\mathbf{a}^\top\hat{\boldsymbol{\beta}}_{\text{WLS}}) \leq \mathrm{Var}(\mathbf{a}^\top\tilde{\boldsymbol{\beta}})$이다.

<div class="drillbox" markdown>

**연습문제 26.** <span class="diff med" title="중간"></span> WLS를 OLS + 이분산 일치(HC) 표준오차(화이트의 로버스트 표준오차)와 비교하라. 트레이드오프(trade-off) 관계는 무엇인가?

</div>

??? success "풀이"

    HC 표준오차는 계수 추정값은 그대로 두고 OLS의 표준오차만 교정한다.

    $$
    \widehat{\mathrm{Var}}_{\text{HC}}(\hat{\boldsymbol{\beta}}) = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\hat{\boldsymbol{\Omega}}\mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1},
    $$

    여기서 $\hat{\boldsymbol{\Omega}} = \mathrm{diag}(e_1^2, \ldots, e_n^2)$이다(HC0 형태). 트레이드오프 관계는 이렇다. (1) HC 표준오차는 분산함수를 지정하지 않고도 임의의 이분산 아래에서 타당하지만 OLS 계수 자체는 비효율적이다. (2) WLS는 효율적인 추정을 주지만 올바른 가중함수를 지정해야 한다. (3) 분산 모형이 잘못 설정되면 WLS는 표준오차에 편향을 들여올 수 있는 반면, HC 표준오차는 여전히 로버스트하다. 실무에서 분산함수를 모를 때는 HC 표준오차가 선호된다.

<div class="drillbox" markdown>

**연습문제 27.** <span class="diff med" title="중간"></span>
보기 14(2)는 가중치를 모두 $c$배 하면 $\hat{\boldsymbol\beta}_{\text{WLS}}$는 그대로인데 분산 공식 $(\mathbf X^\top\mathbf W\mathbf X)^{-1}$은 $1/c$배가 되므로, 비율만 맞는 가중치를 쓸 때는 가중잔차에서 척도를 다시 추정해 $\hat s^2(\mathbf X^\top\mathbf W\mathbf X)^{-1}$을 써야 한다고 적었다. 그 보정이 정말로 덫을 메우는지 확인하자. $e_i = y_i - \mathbf x_i^\top\hat{\boldsymbol\beta}_{\text{WLS}}$로 두고 $p$를 모수의 수라 할 때

$$
\hat s^2 = \frac{1}{n-p}\sum_{i=1}^n w_i e_i^2
$$

이라 한다.

**(1)** $\mathbf W \to c\mathbf W$ 아래에서 $\hat s^2(\mathbf X^\top\mathbf W\mathbf X)^{-1}$이 **변하지 않음**을 보이시오.

**(2)** $w_i = 1/\sigma_i^2$일 때 $E[\hat s^2] = 1$임을 보이시오. 이것이 "올바른 가중치에서는 이 보정이 아무것도 망치지 않는다"는 말과 어떻게 이어지는가.

**(3)** 보기 14의 두 수치 — 기울기의 공식 표준오차가 $w$에서 $0.258867$, $1000w$에서 $0.008186$ — 로 (1)을 확인하시오.

</div>

??? success "풀이"

    **(1) 두 조각이 반대로 움직인다.** 보기 14(2)에서 $\hat{\boldsymbol\beta}_{\text{WLS}}$가 $c$에 불변이므로 잔차 $e_i$도 글자 그대로 같다. 그러면

    $$
    \hat s^2(c\mathbf W) = \frac{1}{n-p}\sum_i (c w_i) e_i^2 = c\,\hat s^2(\mathbf W)
    $$

    이고, 한편

    $$
    (\mathbf X^\top c\mathbf W\mathbf X)^{-1} = \tfrac1c (\mathbf X^\top \mathbf W\mathbf X)^{-1}
    $$

    이다. 두 배수가 $c \cdot \tfrac1c = 1$로 상쇄되므로 곱은 불변이다. $\square$

    보기 14(2)의 덫은 분산 공식이 $1/c$배로 혼자 움직인다는 것이었다. 보정인수 $\hat s^2$은 **같은 배수만큼 반대로** 움직이는 양이라 그 움직임을 정확히 지운다.

    **(2) 기댓값이 1이다.** 보기 14(1)의 변환 $\tilde{\mathbf y} = \sqrt{\mathbf w}\odot\mathbf y$, $\tilde{\mathbf X}$로 옮기면 WLS는 변환된 자료의 OLS이고, 가중잔차는 변환된 모형의 OLS 잔차다.

    $$
    \sqrt{w_i}\,e_i = \big[(\mathbf I - \tilde{\mathbf H})\tilde{\mathbf y}\big]_i,
    \qquad \tilde{\mathbf H} = \tilde{\mathbf X}(\tilde{\mathbf X}^\top\tilde{\mathbf X})^{-1}\tilde{\mathbf X}^\top
    $$

    이므로 $\sum_i w_i e_i^2 = \lVert (\mathbf I - \tilde{\mathbf H})\tilde{\mathbf y}\rVert^2$이다. $(\mathbf I - \tilde{\mathbf H})\tilde{\mathbf X}\boldsymbol\beta = \mathbf 0$이라 참값 부분은 사영에 죽고 오차만 남는다. 보기 14(1)에서 본 대로 $w_i = 1/\sigma_i^2$이면 $\operatorname{Var}(\tilde{\boldsymbol\varepsilon}) = \mathbf I$이므로

    $$
    E\big[\tilde{\boldsymbol\varepsilon}^\top(\mathbf I - \tilde{\mathbf H})\tilde{\boldsymbol\varepsilon}\big]
    = \operatorname{tr}\big((\mathbf I - \tilde{\mathbf H})\mathbf I\big) = n - p
    $$

    이고($\mathbf I - \tilde{\mathbf H}$는 대칭이고 멱등이라 대각합(trace)이 계수(rank) $n-p$와 같다), 따라서 $E[\hat s^2] = 1$이다. $\square$

    그래서 **보정판은 늘 써도 된다.** 참 가중치에서는 보정인수의 평균이 $1$이라 $(\mathbf X^\top\mathbf W\mathbf X)^{-1}$을 흔들지 않고($\hat s^2$ 자체가 흔들린다는 것 — 정규오차라면 $(n-p)\hat s^2 \sim \chi^2_{n-p}$ 라 분산이 $2/(n-p)$ — 이 대가의 전부다), 척도가 $c$배 틀어진 가중치에서는 $\hat s^2$의 평균이 $c$가 되어 틀어진 만큼을 자동으로 메운다. 보기 14 의 자료로 실제 계산하면 $\hat s^2 = 0.9774$로 $1$에 가깝다.

    **(3) 수치 확인.** 보기 14의 두 공식 표준오차의 비는

    $$
    \frac{0.258867}{0.008186} = 31.62 = \sqrt{1000}
    $$

    이다. 한편 (1)에서 $\hat s^2(1000\mathbf W) = 1000\,\hat s^2(\mathbf W)$이므로 $\hat s$는 $\sqrt{1000}$배로 **커진다** — 공식 표준오차가 줄어든 배수와 정확히 같은 배수다. 곱 $\hat s \times \text{공식 SE}$는 양쪽에서

    $$
    0.98865 \times 0.258867 = 0.2559,
    \qquad
    31.2639 \times 0.008186 = 0.2559
    $$

    로 같다($\hat s^2(\mathbf W) = 0.9774$, $\hat s^2(1000\mathbf W) = 977.44$). 보기 14가 "서른 배 작아진 표준오차는 거짓"이라 한 그 거짓이 보정 한 번으로 사라진다.

    ```python
    # 보기 14·15 의 자료(x, y, X, sigma)에서 보정인수 s^2 을 w 와 1000 w 로 잰다
    w27 = 1.0 / sigma ** 2
    for c in (1, 1000):
        b27 = wls_fit(X, y, c * w27)
        s2_27 = (c * w27 * (y - X @ b27) ** 2).sum() / (n - 2)
        se27 = np.sqrt(np.linalg.inv(X.T @ np.diag(c * w27) @ X)[1, 1])
        print(f"c = {c:4d} :  s^2 = {s2_27:8.4f},  s = {np.sqrt(s2_27):7.4f},"
              f"  공식 SE = {se27:.6f},  s x SE = {np.sqrt(s2_27) * se27:.4f}")
    ```

    출력:

    ```
    c =    1 :  s^2 =   0.9774,  s =  0.9887,  공식 SE = 0.258867,  s x SE = 0.2559
    c = 1000 :  s^2 = 977.4369,  s = 31.2640,  공식 SE = 0.008186,  s x SE = 0.2559
    ```

<div class="drillbox" markdown>

**연습문제 28.** <span class="diff med" title="중간"></span>
보기 15의 표는 다섯 가중치의 참 분산을 나란히 놓았다. 그 표를 **가중의 세기**라는 한 숫자로 읽어 보자. $x=1$과 $x=10$에 놓인 두 관측이 받는 가중치의 비

$$
\rho = \frac{w(1)}{w(10)}
$$

를 쓴다. 11절이 최적 가중치에 대해 센 "$60$배"가 바로 이 $\rho$다.

**(1)** $\sigma_i = 0.5 + 1.5x_i$에서 최적 가중치가 $w_i \propto (x_i + 1/3)^{-2}$ 꼴임을 보이고, OLS와 $1/\sigma^2$, $1/\sigma$, $1/x$의 $\rho$를 각각 구하시오. 표에서 $1/\sigma$의 $0.080300$과 $1/x$의 $0.077782$가 거의 같고 둘 다 OLS와 최적 사이에 끼는 까닭을 $\rho$로 설명하시오. 또 $1/x^2$의 성능을 예측하시오.

**(2)** $1/\sigma^4$의 $\rho$는 $7.75^4 \approx 3600$이다. 로그 척도에서 OLS의 $\rho = 1$과 $1/\sigma^4$의 $\rho \approx 3600$은 최적의 $\rho \approx 60$에서 거의 같은 거리인데도, 표에서는 $1/\sigma^4$의 $0.195189$가 OLS의 $0.121722$보다 훨씬 나쁘다. 가중을 **모자라게** 주는 쪽과 **지나치게** 주는 쪽의 손실이 왜 대칭이 아닌지 설명하시오. $w_i = \sigma_i^{-2\theta}$로 두고 $\theta\to\infty$로 보내 보라.

</div>

??? success "풀이"

    **(1) $\rho$로 표를 읽는다.** $\sigma_i = 0.5 + 1.5x_i = 1.5\,(x_i + 1/3)$이므로

    $$
    \frac{1}{\sigma_i^2} = \frac{1}{2.25}\,\big(x_i + \tfrac13\big)^{-2} \;\propto\; \big(x_i + \tfrac13\big)^{-2}
    $$

    이다. $\sigma(1) = 2$, $\sigma(10) = 15.5$이므로

    | 가중치 | $\rho$ | 표의 Var |
    |---|---|---|
    | OLS ($w=1$) | $1$ | $0.121722$ |
    | $1/\sigma$ | $15.5/2 = 7.75$ | $0.080300$ |
    | $1/x$ | $10$ | $0.077782$ |
    | $1/\sigma^2$ (최적) | $(15.5/2)^2 = 60.1$ | $0.067012$ |
    | $1/\sigma^4$ | $7.75^4 \approx 3607$ | $0.195189$ |

    이다. $1/\sigma$와 $1/x$는 $\rho$가 $7.75$와 $10$으로 **둘 다 $1$과 $60$ 사이**에 있다. 방향은 맞았으나 세기가 모자란 가중이므로 OLS보다는 좋고 최적보다는 나쁘다. 게다가 두 $\rho$가 서로 $30\%$ 안쪽으로 가까우니 분산도 $0.0803$과 $0.0778$로 $3\%$밖에 다르지 않다. 둘 가운데 $1/x$가 $\rho = 10$으로 $60$에 조금 더 가깝고, 실제로 조금 더 좋다. **"모양만 비슷"한 $1/x$가 왜 꽤 잘 들었는가**의 답이 이것이다. 모양이 아니라 세기가 비슷했다.

    $1/x^2$은 $\rho = 100$으로 로그 거리가 $\lvert\ln(100/60)\rvert = 0.51$이고, $1/x$의 $\lvert\ln(10/60)\rvert = 1.79$보다 훨씬 가깝다. 모양으로도 $(x+1/3)^{-2}$의 $x$가 큰 쪽 근사다. 거의 최적일 것이라고 예측할 수 있고, 실제로 보기 15의 `slope_var`에 `1 / x ** 2`를 넣으면 $0.067801$로 최적 $0.067012$와 $1.2\%$ 차이다.

    **(2) 손실은 비대칭이다.** $\theta$ 척도로 보면 OLS가 $\theta = 0$, 최적이 $\theta = 1$, $1/\sigma^4$이 $\theta = 2$다. 두 끝의 사정이 전혀 다르다.

    $\theta$를 $0$ 쪽으로 내리는 손실은 **OLS로 막혀 있다.** $\theta = 0$에서도 $120$개를 모두 쓰고 $x$가 $(1,10)$ 전체에 퍼져 있으니 기울기를 재는 지레가 온전하다. 분산은 $0.1217$에서 멈춘다.

    $\theta$를 올리면 발언권이 $\sigma$가 작은 쪽으로 쏠린다. 유효 표본크기

    $$
    n_{\text{eff}} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2}
    $$

    가 $\theta = 0$에서 $120$, $\theta = 1$에서 $45.1$, $\theta = 2$에서 $17.6$으로 줄어든다. 그런데 더 치명적인 것은 살아남는 관측이 모두 **$x$가 작은 쪽에 몰려 있다**는 사실이다. 기울기는 $x$의 산포로 재는 양이므로 산포가 줄면 분산이 치솟는다. $\theta\to\infty$의 극한에서는 $\sigma$가 가장 작은 두 점만 남아 그 둘을 잇는 직선이 되고, 이 표본에서 그 두 점은 $x = 1.050$과 $x = 1.185$로 붙어 있어

    $$
    \frac{\sigma_{(1)}^2 + \sigma_{(2)}^2}{(x_{(2)} - x_{(1)})^2}
    = \frac{2.075^2 + 2.278^2}{0.1356^2} \approx 517
    $$

    곧 최적 $0.0670$의 약 $7700$배가 된다. 보기 15의 `slope_var`로 $\theta$를 훑으면 $\theta = 1.73$에서 분산이 OLS와 같아지고, 그보다 세게 주면 가중을 아예 쓰지 않는 편이 낫다.

    **실무 교훈.** 로그 척도의 거리로 두 쪽을 견주는 것은 틀렸다. $\sigma_i$를 모를 때는 **모자란 쪽으로 틀리는 편이 안전하다.** 11절의 "추정이 빗나가면 이득이 줄어들거나 사라진다"는 경고에는 이렇게 방향이 있다. 가중을 덜 주면 최악이 OLS지만, 지나치게 주면 바닥이 없다.

    ```python
    from scipy.optimize import brentq

    print(f"1/x^2 의 Var = {slope_var(1 / x ** 2)[0]:.6f}")
    for th in (0, 1, 2):
        wt = sigma ** (-2.0 * th)
        print(f"theta = {th} :  n_eff = {wt.sum() ** 2 / (wt ** 2).sum():6.1f},  Var = {slope_var(wt)[0]:.6f}")
    i1, i2 = np.argsort(sigma)[:2]                  # sigma 가 가장 작은 두 점
    lim = (sigma[i1] ** 2 + sigma[i2] ** 2) / (x[i2] - x[i1]) ** 2
    print(f"두 점 x = {x[i1]:.3f}, {x[i2]:.3f}  (sigma = {sigma[i1]:.3f}, {sigma[i2]:.3f}) :  극한 Var = {lim:.0f}")
    th_eq = brentq(lambda t: slope_var(sigma ** (-2.0 * t))[0] - slope_var(np.ones(n))[0], 1.2, 3.0)
    print(f"Var 가 OLS 와 같아지는 theta = {th_eq:.2f}")
    ```

    출력:

    ```
    1/x^2 의 Var = 0.067801
    theta = 0 :  n_eff =  120.0,  Var = 0.121722
    theta = 1 :  n_eff =   45.1,  Var = 0.067012
    theta = 2 :  n_eff =   17.6,  Var = 0.195189
    두 점 x = 1.050, 1.185  (sigma = 2.075, 2.278) :  극한 Var = 517
    Var 가 OLS 와 같아지는 theta = 1.73
    ```

<div class="drillbox" markdown>

**연습문제 29.** <span class="diff med" title="중간"></span>
가중치가 왜 분산의 역수인가

관측값마다 $\operatorname{Var}(\varepsilon_i) = \sigma_i^2$ 이라 하자.

**(a)** 각 식의 양변을 $\sigma_i$ 로 나누면 변환된 모형의 오차가 등분산이 됨을 보여라.

**(b)** 그 변환된 모형에 OLS 를 적용하는 것이 원래 모형에 가중치 $w_i = 1/\sigma_i^2$ 를 준
가중최소제곱과 같음을 보여라.

**(c)** $\sigma_i^2$ 를 모를 때 실무에서 무엇을 하는지 두 가지를 적어라.

</div>

??? success "풀이"

    **(a)** $y_i = \mathbf{x}_i^\top\boldsymbol\beta + \varepsilon_i$ 의 양변을 $\sigma_i$ 로
    나누면

    $$
    \frac{y_i}{\sigma_i} = \left(\frac{\mathbf{x}_i}{\sigma_i}\right)^\top\boldsymbol\beta
    + \frac{\varepsilon_i}{\sigma_i}
    $$

    이고 새 오차의 분산은 $\operatorname{Var}(\varepsilon_i)/\sigma_i^2 = 1$ 로 **모든 $i$ 에서
    같다.** 계수 $\boldsymbol\beta$ 는 그대로라는 점이 중요하다.

    **(b)** 변환된 모형의 잔차제곱합은

    $$
    \sum_i \left(\frac{y_i - \mathbf{x}_i^\top\boldsymbol\beta}{\sigma_i}\right)^2
    = \sum_i \frac{1}{\sigma_i^2}\,(y_i - \mathbf{x}_i^\top\boldsymbol\beta)^2
    $$

    로, 가중치 $w_i = 1/\sigma_i^2$ 를 준 가중잔차제곱합과 **같은 식**이다. 그러므로 두 절차의
    해가 같다. 가우스–마르코프 정리를 변환된 모형에 적용하면 이 추정량이 BLUE 다. **분산이 큰
    관측값은 정보가 적으므로 덜 믿는다**는 직관이 수식으로 확인된다.

    **(c)** 둘을 든다.

    1. **분산 구조를 모형화한다.** 제곱잔차(또는 그 로그)를 설명변수에 회귀해 $\hat\sigma_i^2$ 를 얻고
       $w_i = 1/\hat\sigma_i^2$ 를 쓰는 **실행가능 WLS(feasible WLS, FWLS)**(연습문제 24). 분산 모형이 틀리면
       오히려 나빠질 수 있다.
    2. **분산을 모형화하지 않는다.** 계수는 OLS 로 두고 **로버스트 표준오차**만 쓴다. 효율은
       잃지만 분산 모형을 잘못 세울 위험이 없어 실무의 기본값이다.

<div class="drillbox" markdown>

**연습문제 30.** <span class="diff hard" title="어려움"></span>
보기 16은 OLS 보고 표준오차가 절편에서는 참값보다 $36\%$ 크고 기울기에서는 $11\%$ 작다는 것을 보이고 "어느 쪽으로 틀리는지 미리 말할 수 없다"고 했다. 그 부호를 **정확히 판정하는 기준**을 세우자.

$\hat\theta = \sum_i a_i y_i$를 OLS 추정량의 한 성분이라 하자(절편이면 $a_i$가 $(\mathbf X^\top\mathbf X)^{-1}\mathbf X^\top$의 첫 행, 기울기면 둘째 행이다). 보고 분산 안의 $s^2$은 $\bar\sigma^2 = n^{-1}\sum_i \sigma_i^2$으로 갈음한다(이 자료에서 $E[s^2] = 87.14$, $\bar\sigma^2 = 87.28$로 거의 같다).

**(1)** 참 분산에서 보고 분산을 뺀 것이

$$
\sum_i a_i^2\sigma_i^2 - \bar\sigma^2\sum_i a_i^2 = n\cdot\widehat{\operatorname{Cov}}\big(a_i^2,\ \sigma_i^2\big)
$$

임을 보이시오($\widehat{\operatorname{Cov}}$는 $n$개의 쌍 $(a_i^2, \sigma_i^2)$의 표본공분산). 곧 보고값이 참값을 **과소평가하는 것은 $a_i^2$과 $\sigma_i^2$이 양의 상관일 때뿐**이다.

**(2)** 기울기는 $a_i = (x_i - \bar x)/S_{xx}$다. 설계가 $\bar x$에 대해 대칭이고($x_i$들을 $\bar x \pm d$로 짝지을 수 있고) $\sigma^2(\cdot)$이 **볼록 증가**라면 (1)의 공분산이 양수, 곧 기울기의 보고 표준오차가 과소평가임을 보이시오. 11절의 $\sigma_i^2 = (0.5+1.5x_i)^2$이 그 조건을 만족하는가.

**(3)** 대칭 조건을 빼면 (2)가 깨진다. $x = (0, 9, 10, 11)$, $\sigma^2 = (1,2,3,4)$에서 공분산이 음수임을 확인하고, 분산이 $x$에 대해 증가하는데도 과대평가가 되는 이 예를 한 줄로 설명하시오.

**(4)** 절편은 $a_i = 1/n - \bar x(x_i - \bar x)/S_{xx}$다. 보기 16의 자료($\bar x = 5.294$, $S_{xx}/n = 7.125$)에서 $a_i = 0$이 되는 $x$를 구하고, 절편에서 부호가 뒤집혀 **과대평가**가 되는 까닭을 밝히시오.

</div>

??? success "풀이"

    **(1) 표본공분산의 정의를 펼치면 끝난다.** 오차가 독립이므로 참 분산은 $\operatorname{Var}(\sum_i a_i y_i) = \sum_i a_i^2\sigma_i^2$이고, 보고 분산은 $s^2\sum_i a_i^2$을 $\bar\sigma^2 \sum_i a_i^2$으로 갈음한 것이다. 한편

    $$
    \widehat{\operatorname{Cov}}\big(a_i^2, \sigma_i^2\big)
    = \frac1n\sum_i a_i^2\sigma_i^2 - \Big(\frac1n\sum_i a_i^2\Big)\Big(\frac1n\sum_i \sigma_i^2\Big)
    = \frac1n\Big[\sum_i a_i^2\sigma_i^2 - \bar\sigma^2\sum_i a_i^2\Big]
    $$

    이므로 양변에 $n$을 곱하면 바로 주장이 된다. $\square$

    보기 16의 자료로 확인한다. $\bar\sigma^2$으로 갈음한 보고 표준오차는 기울기 $0.3195$, 절편 $1.8943$이다.

    - 기울기: $0.348887^2 - 0.319506^2 = 0.121722 - 0.102084 = 0.019638$이고 $120 \times (+1.636\times10^{-4}) = 0.019638$.
    - 절편: $1.363555^2 - 1.894305^2 = 1.85928 - 3.58839 = -1.72911$이고 $120 \times (-0.0144092) = -1.72911$.

    부호가 공분산의 부호와 정확히 같다. 이제 "지렛값이 큰 자리에 큰 분산이 몰리면"이라는 보기 16의 말이 **$a_i^2$과 $\sigma_i^2$의 표본공분산**이라는 한 숫자로 정확해졌다.

    ```python
    A30 = np.linalg.inv(X.T @ X) @ X.T               # 행이 a_i 다 — 0 은 절편, 1 은 기울기
    sig2_bar = (sigma ** 2).mean()
    h30 = np.einsum('ij,ji->i', X, A30)              # 지렛값
    print(f"E[s^2] = {((1 - h30) * sigma ** 2).sum() / (n - 2):.2f},  sigma^2 의 평균 = {sig2_bar:.2f}")
    for k, name in [(1, '기울기'), (0, '절편')]:
        a2 = A30[k] ** 2
        true_var, rep_var = (a2 * sigma ** 2).sum(), sig2_bar * a2.sum()
        cov = np.cov(a2, sigma ** 2, bias=True)[0, 1]
        print(f"{name} : 참 SE {np.sqrt(true_var):.6f}, 보고 SE {np.sqrt(rep_var):.6f},"
              f"  참 Var - 보고 Var = {true_var - rep_var:+.6f},  n Cov = {n * cov:+.6f}  (Cov = {cov:+.3e})")
    print(f"x 평균 = {x.mean():.3f},  S_xx/n = {((x - x.mean()) ** 2).sum() / n:.3f},"
          f"  a_i = 0 인 x = {x.mean() + ((x - x.mean()) ** 2).sum() / n / x.mean():.3f}")
    ```

    출력:

    ```
    E[s^2] = 87.14,  sigma^2 의 평균 = 87.28
    기울기 : 참 SE 0.348887, 보고 SE 0.319506,  참 Var - 보고 Var = +0.019638,  n Cov = +0.019638  (Cov = +1.636e-04)
    절편 : 참 SE 1.363555, 보고 SE 1.894305,  참 Var - 보고 Var = -1.729109,  n Cov = -1.729109  (Cov = -1.441e-02)
    x 평균 = 5.294,  S_xx/n = 7.125,  a_i = 0 인 x = 6.640
    ```

    **(2) 대칭 설계와 볼록성.** 기울기의 $a_i^2 = (x_i - \bar x)^2/S_{xx}^2$은 $\bar x$에서의 거리만으로 정해지므로 $\bar x$를 축으로 **대칭**이다. 설계가 대칭이라 관측을 $\bar x \pm d$의 짝으로 묶을 수 있으면, 한 짝 안에서 $a_i^2$은 $d^2/S_{xx}^2$으로 같고 $\sigma^2$의 합은 $\sigma^2(\bar x + d) + \sigma^2(\bar x - d)$다. 그러므로 공분산은 짝 단위로

    $$
    \widehat{\operatorname{Cov}}\big(a_i^2, \sigma_i^2\big)
    \;=\; \frac{1}{S_{xx}^2}\,\widehat{\operatorname{Cov}}_{\text{짝}}\Big(d^2,\ \tfrac12\big[\sigma^2(\bar x + d) + \sigma^2(\bar x - d)\big]\Big)
    $$

    로 다시 적힌다. $\sigma^2(\cdot)$이 볼록이면 $d \mapsto \sigma^2(\bar x+d)+\sigma^2(\bar x-d)$는 $d \ge 0$에서 증가하므로(볼록함수의 대칭 두 점 합은 벌어질수록 커진다), 두 양 $d^2$과 짝평균 $\sigma^2$이 모두 $d$의 증가함수다. 증가함수 둘의 표본공분산은 음이 될 수 없으므로(체비쇼프 합 부등식) 공분산은 $\ge 0$이고, $\sigma^2$이 진짜 볼록하면 $> 0$이다. $\square$

    11절의 $\sigma^2(x) = (0.5+1.5x)^2$은 $x > -1/3$에서 증가하는 이차함수이므로 볼록 증가다. 설계는 $x \sim U(1,10)$이라 거의 대칭이다. 그래서 기울기는 과소평가 쪽이고, 다만 대칭성 때문에 공분산이 $1.636\times10^{-4}$로 작아 그 정도가 분산으로 $16\%$($0.1217$ 대 $0.1021$), 표준오차로 $8\%$($0.3489$ 대 $0.3195$)에 머문다. 보기 16이 적은 $11\%$는 이 표본의 $s^2$이 $\bar\sigma^2$보다 조금 작게 나와($0.3122 < 0.3195$) 더해진 몫까지 포함한 것이다.

    주목할 점은 이 논의에 **$\sigma^2$이 증가인지 감소인지가 들어가지 않는다**는 것이다. $\sigma^2$이 볼록이기만 하면 되므로 연습문제 22처럼 분산이 $x$에 따라 **줄어드는** 자료에서도 기울기의 보고 표준오차는 과소평가다. 대칭 설계에서 기울기가 보는 것은 $\sigma^2$의 기울기가 아니라 **양 끝에서의 크기**다.

    **(3) 대칭을 깨면 뒤집힌다.** $x = (0,9,10,11)$이면 $\bar x = 7.5$이고 $(x_i - \bar x)^2 = (56.25,\ 2.25,\ 6.25,\ 12.25)$다. $S_{xx}^2$을 공통으로 떼어 내고 계산하면

    $$
    \frac1n\sum_i (x_i-\bar x)^2\sigma_i^2 = \frac{56.25 + 4.5 + 18.75 + 49}{4} = 32.125,
    $$

    $$
    \Big(\frac1n\sum_i (x_i-\bar x)^2\Big)\Big(\frac1n\sum_i \sigma_i^2\Big) = 19.25 \times 2.5 = 48.125
    $$

    이므로 공분산은 $(32.125 - 48.125)/S_{xx}^2 = -16/S_{xx}^2 < 0$, 곧 **과대평가**다. 한 줄로 말하면, 지렛값이 압도적으로 큰 자리($x=0$, 혼자서 $S_{xx}$의 $73\%$를 낸다)에 분산이 가장 작은 관측이 놓였기 때문이다. $\sigma^2$이 $x$에 대해 증가하더라도 **설계가 비대칭이면 지렛값이 가장 큰 자리가 조용한 쪽에 놓일 수 있다.** 이것이 보기 16이 "미리 말할 수 없다"고 한 까닭이다.

    **(4) 절편은 뒤집힌다.** $a_i = 0$은

    $$
    \frac1n = \frac{\bar x (x_i - \bar x)}{S_{xx}}
    \quad\Longleftrightarrow\quad
    x_i = \bar x + \frac{S_{xx}}{n\,\bar x} = 5.294 + \frac{7.125}{5.294} = 6.640
    $$

    에서다. $a_i$는 $x_i$의 감소함수이고 $x = 6.640$에서 $0$을 지나므로, $a_i^2$은 그 자리에서 최소이고 양쪽으로 갈수록 커진다. 그런데 그 자리가 구간 $(1,10)$의 **오른쪽**에 있어 두 끝의 크기가 다르다. $n a_i$를 재면

    $$
    n a_i\big|_{x=1} = 1 + \frac{5.294 \times 4.294}{7.125} = 4.19,
    \qquad
    n a_i\big|_{x=10} = 1 - \frac{5.294 \times 4.706}{7.125} = -2.50
    $$

    이라 $a_i^2$은 $x$가 작은 끝에서 큰 끝보다 $(4.19/2.50)^2 = 2.8$배 크다. 그리고 $x$가 작은 끝은 $\sigma^2 = 4$로 가장 조용한 쪽, 큰 끝은 $\sigma^2 = 240$으로 가장 시끄러운 쪽이다. 지렛값과 분산이 **반대 방향**이므로 공분산이 음수($-0.0144$)이고 보고값이 과대평가다.

    해석은 이렇다. 절편은 $x = 0$에서의 값을 왼쪽으로 외삽하는 양이라 $x$가 작은 관측에 크게 기댄다. 그쪽이 바로 잡음이 가장 작은 쪽이므로, **OLS 절편은 등분산을 가정한 보고값보다 실제로 더 정확하다.** 기울기와 절편이 같은 자료에서 반대로 틀리는 이유가 여기 있다.

<div class="drillbox" markdown>

**연습문제 31.** <span class="diff hard" title="어려움"></span>
11절은 WLS의 분산이 OLS의 $1/1.87$이라고 셌다. 그 이득이 어디서 오는지 알려면 이득이 **정확히 0이 되는** 설계를 찾아 보는 것이 빠르다.

$x_i$가 서로 다른 두 값 $x_a \ne x_b$만 갖고, 가중치가 $x$의 함수여서 각 그룹 안에서 일정하다고 하자($w_i = w(x_i)$. 이분산이 $\sigma_i = \sigma(x_i)$ 꼴이면 자동이다).

**(1)** 이때 가중치가 **무엇이든** $\hat{\boldsymbol\beta}_{\text{WLS}} = \hat{\boldsymbol\beta}_{\text{OLS}}$임을 보이시오. (연습문제 12 (1)이 기울기에 대해 보인 것과 같은 명제다. 여기서는 절편까지 넣은 계수벡터 전체로 적고, (2)에서 11절의 하한 $1/S_w$ 와 맞댄다.)

**(2)** $x = -1$에 $n/2$개($\sigma = 1$), $x = +1$에 $n/2$개($\sigma = \tau$)인 설계에서 OLS 기울기의 참 분산과 보기 15의 하한 $1/S_w$를 모두 계산해 둘이 같음을 확인하시오. $\tau$를 아무리 키워도 그런가?

**(3)** 이것이 11절의 $1.87$배에 대해 말해 주는 바는 무엇인가. 가중이 값을 하려면 설계에 무엇이 있어야 하는가.

</div>

??? success "풀이"

    **(1) 포화설계에서는 가중치가 들어갈 자리가 없다.** 설계점이 둘이고 모수가 둘이라 모형이 **포화**다. 어떤 $(m_a, m_b)$에 대해서도 $\hat y(x_a) = m_a$, $\hat y(x_b) = m_b$인 직선이 유일하게 있으므로, $\boldsymbol\beta$를 고르는 일은 $(m_a, m_b)$를 고르는 일과 같다. 가중제곱합은

    $$
    \sum_i w_i\big(y_i - \hat y(x_i)\big)^2
    = w_a \sum_{i \in a}(y_i - m_a)^2 + w_b \sum_{i \in b}(y_i - m_b)^2
    $$

    로 $m_a$와 $m_b$에 대해 **완전히 분리**된다. 각 항은 양수 $w_g$를 곱한 것뿐이므로 최소점이 $m_g = \bar y_g$(그룹의 산술평균)로 $w_g$와 무관하다. 따라서 적합선은 가중치에 상관없이 두 점 $(x_a, \bar y_a)$, $(x_b, \bar y_b)$를 잇는 직선이고

    $$
    \hat\beta_1 = \frac{\bar y_b - \bar y_a}{x_b - x_a},
    \qquad
    \hat\beta_0 = \bar y_a - \hat\beta_1 x_a
    $$

    이다. $w \equiv 1$도 특수한 경우이므로 OLS와 같다. $\square$

    연습문제 23이 "$w_i$가 모두 같으면 WLS $=$ OLS"를 보였는데, 포화설계에서는 **가중치가 모두 달라도** 같아진다.

    **(2) 하한이 OLS에서 이미 달성된다.** $\bar x = 0$, $S_{xx} = n$이므로 OLS 기울기의 선형가중치는 $a_i = x_i/n$이고

    $$
    \operatorname{Var}(\hat\beta_1^{\text{OLS}}) = \sum_i a_i^2\sigma_i^2
    = \frac{1}{n^2}\Big[\frac n2 \cdot 1 + \frac n2 \cdot \tau^2\Big]
    = \frac{1 + \tau^2}{2n}
    $$

    이다. 한편 $w_a = 1$, $w_b = 1/\tau^2$이므로

    $$
    \bar x_w = \frac{\frac n2(1)(-1) + \frac n2\big(\tfrac1{\tau^2}\big)(+1)}{\frac n2\big(1 + \tfrac1{\tau^2}\big)}
    = \frac{1 - \tau^2}{1 + \tau^2}
    $$

    이고, 두 설계점에서의 중심거리는

    $$
    x_a - \bar x_w = \frac{-2}{1+\tau^2},
    \qquad
    x_b - \bar x_w = \frac{2\tau^2}{1+\tau^2}
    $$

    이다. 그러면

    $$
    S_w = \frac n2\left[1 \cdot \frac{4}{(1+\tau^2)^2} + \frac{1}{\tau^2}\cdot\frac{4\tau^4}{(1+\tau^2)^2}\right]
    = \frac n2 \cdot \frac{4(1+\tau^2)}{(1+\tau^2)^2}
    = \frac{2n}{1+\tau^2}
    $$

    이므로 하한은 $1/S_w = (1+\tau^2)/(2n)$으로 OLS의 참 분산과 **정확히 같다.** $\square$

    $\tau$를 아무리 키워도 그렇다. 한쪽 그룹의 잡음이 $1000$배가 되어 가중치 비가 $10^6$이 되어도, OLS가 이미 BLUE다. 이분산의 **크기**가 아무리 커도 이득이 생기지 않는다.

    **(3) 이득은 "적합되지 않고 남는 자유도"에서 온다.** 포화설계에서는 각 설계점의 값이 그 그룹 안에서만 추정되고 그룹 안에서는 정밀도가 모두 같으니, 어느 관측을 더 믿을지 **고를 여지가 없다.** 가중의 이득은 "관측들의 분산이 다르다"는 사실만으로 생기지 않고, 같은 직선에 대해 서로 다른 정밀도의 증언이 **겹쳐 들어올 때** 비로소 생긴다.

    11절의 $1.87$배는 $x$가 $(1,10)$에 $120$개로 흩어져 있어 설계점 수($120$)가 모수 수($2$)보다 훨씬 많기 때문에 가능했다. 일반적으로 서로 다른 설계점이 모수보다 많아야, 곧 적합 뒤에 자유도가 남아야 가중이 값을 한다. 뒤집어 보면 자료를 설계점 두 개에 몰아 모으는 실험계획(experimental design)은 이분산을 걱정할 필요가 없는 대신 선형성을 검증할 길도 잃는다.

    한 가지 조건을 놓치지 말자. (1)은 **가중치가 그룹 안에서 일정할 때**의 이야기다. 분산이 $x$만의 함수가 아니어서 같은 $x_a$에 놓인 관측들끼리 정밀도가 다르면, WLS는 그 그룹의 가중평균 $\bar y_{w,a}$를 쓰므로 다시 OLS와 갈라지고 이득이 돌아온다.

<div class="drillbox" markdown>

**연습문제 32.** <span class="diff hard" title="어려움"></span>
11절은 이득을 분산으로 $1.87$배라 세고, "실제로는 $\sigma_i$를 잔차에서 추정해야 하고 그 추정이 빗나가면 이득이 줄어들거나 사라진다"고 적었다. 연습문제 24가 구현한 실행가능 WLS는 그 가운데 **얼마를 지키는가.**

설계 $\mathbf X$를 고정하고 $y$만 $4000$번 다시 뽑아, 기울기 추정값의 평균과 표준편차를 (가) OLS, (나) 참 가중치 WLS, (다) 연습문제 24의 방식으로 $\log e_i^2$을 $x_i$에 회귀시켜 가중치를 추정하는 실행가능 WLS에 대해 재시오.

이어서 손실을 둘로 가르시오. 연습문제 24가 쓰는 분산 모형 $\sigma^2(x) = e^{\gamma_0 + \gamma_1 x}$는 참값 $\sigma^2(x) = (0.5+1.5x)^2$과 **다른 꼴**이므로, 가중치를 잡음 없이 완벽하게 추정해도 최적에 못 미친다. 그 **천장**을 보기 15의 분산 공식으로 구해 모의실험 값과 견주고, 연습문제 28의 $\rho$로 왜 천장이 그 자리인지 설명하시오.

마지막으로, $\log$ 회귀의 절편이 $E[\log \chi^2_1] = -1.2704$만큼 편향되는 것이 추정값에 아무 해가 없는 까닭을 보기 14(2)로 설명하시오.

</div>

??? success "풀이"

    ```python
    import numpy as np

    np.random.seed(42)
    n = 120
    x = np.random.uniform(1, 10, n)
    sigma = 0.5 + 1.5 * x
    X = np.column_stack([np.ones(n), x])
    w = 1.0 / sigma ** 2

    A = np.linalg.inv(X.T @ X) @ X.T          # OLS 의 선형가중치. X 가 고정이라 한 번만 만든다.

    rng = np.random.default_rng(0)
    R = 4000
    out = np.empty((R, 3))
    for r in range(R):
        y = 3.0 + 2.0 * x + rng.normal(0, sigma)
        b_ols = A @ y

        # 연습문제 24 의 실행가능 WLS: 잔차에서 분산함수를 추정해 가중치를 만든다.
        e = y - X @ b_ols
        gamma = A @ np.log(e ** 2 + 1e-10)
        w_hat = np.exp(-X @ gamma)            # 1 / sigma_hat^2

        out[r] = [b_ols[1], wls_fit(X, y, w)[1], wls_fit(X, y, w_hat)[1]]

    v0 = out[:, 0].var(ddof=1)
    print(f"{'':>16}{'평균':>10}{'SD':>10}{'OLS 대비':>10}")
    for j, lab in enumerate(["OLS", "WLS (참 w)", "FWLS (추정 w)"]):
        print(f"{lab:>16}{out[:, j].mean():>10.4f}{out[:, j].std(ddof=1):>10.4f}"
              f"{v0 / out[:, j].var(ddof=1):>10.2f}")

    # 참 분산과, 지수 분산모형이 올릴 수 있는 천장을 공식으로 구한다.
    def true_var(v):
        xv = (v * x).sum() / v.sum()
        S = (v * (x - xv) ** 2).sum()
        return (((v * (x - xv) / S) ** 2) * sigma ** 2).sum()

    g = A @ np.log(sigma ** 2)                # 잡음 없이 log(sigma^2) 을 x 에 회귀
    w_exp = np.exp(-X @ g)
    V_ols, V_opt, V_exp = true_var(np.ones(n)), true_var(w), true_var(w_exp)
    print(f"\n{'공식 참값':>16}{'rho':>10}{'SD':>10}{'OLS 대비':>10}")
    print(f"{'참 w':>16}{((0.5 + 1.5 * 10) / (0.5 + 1.5 * 1)) ** 2:>10.1f}"
          f"{np.sqrt(V_opt):>10.4f}{V_ols / V_opt:>10.2f}")
    print(f"{'지수모형 천장':>16}{np.exp(9 * g[1]):>10.1f}"
          f"{np.sqrt(V_exp):>10.4f}{V_ols / V_exp:>10.2f}")
    ```

    출력:

    ```text
                            평균        SD    OLS 대비
                 OLS    1.9942    0.3547      1.00
           WLS (참 w)    1.9943    0.2608      1.85
         FWLS (추정 w)    1.9939    0.2722      1.70

               공식 참값       rho        SD    OLS 대비
                 참 w      60.1    0.2589      1.82
             지수모형 천장      38.7    0.2655      1.73
    ```

    **셋 다 불편이다.** 평균이 $1.9942$, $1.9943$, $1.9939$로 모두 참값 $2$에서 $0.0061$ 이하로 떨어져 있고, 이는 모의오차($0.2722/\sqrt{4000} = 0.0043$)의 한두 배라 편향이라 할 수 없다(세 추정량이 같은 $y$를 쓰므로 셋이 함께 같은 쪽으로 밀린 것이다). FWLS는 가중치가 $y$에 의존하므로 더 이상 $y$의 선형함수가 아니고 따라서 불편성이 보장되지 않는데도, 이 표본크기에서는 편향이 잡힐 만큼 크지 않다.

    **이득은 대부분 지켜진다.** 모의실험의 표준편차는 OLS $0.3547$, WLS $0.2608$로 보기 16의 참값 $0.3489$와 $0.2589$를 $2\%$ 안쪽으로 재현한다. FWLS는 $0.2722$로, 분산비가 OLS 대비 $1.70$배다. 같은 모의실험에서 참 가중치가 얻은 $1.85$배(공식으로는 $1.82$배) 가운데 $1.70$을 지킨 셈이고, 참 가중치에 대한 손해는 $(0.2722/0.2608)^2 = 1.09$, 곧 $9\%$다.

    **손실을 둘로 가른다.** 공식으로 구한 천장이 이 가름을 정확히 해 준다.

    - $1.82 \to 1.73$: **모형이 어긋나서** 잃는 몫이다. $\log\sigma^2(x) = 2\log(0.5+1.5x)$는 $x$의 선형함수가 아니므로, 잡음 없이 완벽하게 추정해도 지수모형이 줄 수 있는 최선은 $0.2655$($1.73$배)다.
    - $1.73 \to 1.70$: **가중치를 유한한 자료에서 추정해서** 잃는 몫이다. 놀랍도록 작다.

    왜 천장이 거기에 있는가는 연습문제 28의 $\rho$가 말해 준다. 지수모형의 최선은 $\rho = e^{9\hat\gamma_1} = 38.7$을 주는데, 이는 최적 $60.1$에 못 미치는 **모자란 가중**이다. 로그 거리로 $\lvert \ln(38.7/60.1)\rvert = 0.44$로 가까우니 손해가 $0.2589 \to 0.2655$, 곧 분산으로 $5\%$에 그친다. 모양은 틀렸지만 세기는 거의 맞은 것이다. 그리고 연습문제 28이 말한 대로 모자란 쪽으로 틀렸으므로 안전한 방향이다.

    **$-1.2704$는 왜 무해한가.** $e_i \approx \varepsilon_i = \sigma_i z_i$라면 $\log e_i^2 = \log\sigma_i^2 + \log z_i^2$이고 $E[\log z_i^2] = E[\log\chi^2_1] = -1.2704$다. 이 편향은 $x_i$에 의존하지 않는 상수이므로 $\hat\gamma_1$에는 들어가지 않고 **$\hat\gamma_0$에만** 들어간다. 그러면 추정된 가중치가 모두 같은 상수 $e^{1.2704} = 3.56$배로 틀리는데, 보기 14(2)에서 본 대로 $\hat{\boldsymbol\beta}_{\text{WLS}}$는 가중치의 절대 크기가 아니라 **비율만** 보므로 추정값은 한 자리도 바뀌지 않는다.

    다만 바로 그 상수가 공식 분산 $(\mathbf X^\top\mathbf W\mathbf X)^{-1}$을 $3.56$배(표준오차로는 $\sqrt{3.56} = 1.89$배) 작게 만든다. 보기 14(2)의 덫이 실행가능 WLS에서는 **반드시** 작동한다는 뜻이고, 연습문제 27의 $\hat s^2$ 보정을 써야 하는 자리가 바로 여기다.

---

## 정리하며

**빗나가는 폭이 고르지 않으면 무엇이 틀리는가?** 계수는 틀리지 않는다. 같은 실험을 $4{,}000$ 번 되풀이하면 기울기의 평균이 $1.992$ 로 참값 $2$ 와 거의 같다. 틀리는 것은 **표준오차**다. 실제로는 $0.500$ 만큼 흔들리는데 표에는 $0.402$ 로 적힌다. 그래서 $5\%$ 만 잘못 기각하겠다던 검정이 $11.5\%$ 를 잘못 기각한다. 로버스트 표준오차를 쓰면 계수는 그대로 두고 이 칸만 고칠 수 있고, 잘못 기각하는 비율이 $5.6\%$ 로 돌아온다.

이분산 확인은 **그림과 검정을 함께** 쓰고, 검정이 기각하면 **무엇을 따라** 변하는지까지 잰다.

- **적합값 대 잔차 그림의 부채꼴이 전형적 신호다.** 척도–위치 그림($\sqrt{|\text{표준화 잔차}|}$ 대 적합값)은 평활선을 얹기 좋아 더 읽기 쉽다. 광고 자료의 M2 는 반대 모양, 곧 적합값이 작을수록 폭이 넓은 역부채꼴이었다(보기 1).
- **브로이시–페이건은 쾬커 판을 읽는다.** 원판은 정규 오차의 $2\sigma^4$ 를 박아 두어 잔차의 첨도 $K$ 에 따라 $(K-1)/2$ 배 부푼다. M2 에서 $1.78$ 배였고, 그 몫은 시장 130 이 만든 첨도였다. 그 시장을 빼도 쾬커 판은 $p = 0.008$ 로 기각한다(보기 2).
- **기각한 뒤에는 방향을 잰다.** 보조회귀의 설명변수를 하나씩 넣으면 M2 의 분산은 TV 를 따라 줄고 Radio 와는 무관하다. 적합값을 축으로 삼으면 그 신호가 $\operatorname{corr}(z, \hat y)^2$ 만큼 깎인다(보기 3). **화이트 검정**은 더 일반적이되 방향을 알려 주지 않는다.
- **처방의 기본값은 로버스트(HC3) 표준오차다.** 계수는 그대로 두고 표준오차만 고친다. M2 에서는 $1.35$–$1.82$ 배 커졌고 결론은 그대로였다(보기 4). 고전 표준오차가 작게 나온 것은 큰 잔차가 지렛값이 큰 가장자리에 몰렸기 때문이다.
- **가중최소제곱은 평균 구조가 맞을 때의 처방이다.** M2 에 실행가능 WLS 를 걸자 가중잔차는 등분산이 되었으나 계수가 OLS 에서 $\lvert z\rvert = 2.3$–$3.1$ 만큼 옮겨 갔고 시험 시장의 오차는 줄지 않았다(보기 5). 두 추정량이 갈리면 가중치보다 평균 구조를 먼저 의심한다.
- **이분산은 계수를 편향시키지 않는다.** 고쳐야 할 것은 표준오차와 그에 기반한 추론이다.
- **표본이 크면 사소한 이분산에도 등분산이 기각된다.** 다른 모든 가정 검정과 같은 문제이며, 그림에서 보이는 정도를 함께 판단해야 한다.
- **등분산 자료에서도 그림은 들쭉날쭉하다.** 점 $50$ 개를 사분위로 자르면 폭이 두 배 가까이 벌어지는 일이 흔하다(10절). 판정은 $\operatorname{corr}(\lvert e\rvert, \hat y)$ 같은 수와, 척도–위치 그림이 평평할 때의 높이 $0.822$ 를 기준선으로 삼는다.
- **참 가중치를 알면 가중최소제곱은 효율을 되찾는다.** 6.3절 [평균의 추정](../../ch06/quality/sample_mean.md) 정리 3 의 역분산 가중과 같은 원리로, 가중치가 $1/\sigma_i^2$ 에 비례하면 분산이 하한에 닿는다(11절에서 OLS 대비 $1.87$ 배). 다만 가중치의 **절대 크기**가 공식 표준오차를 흔들므로 척도를 다시 추정해야 하고, 가중을 지나치게 주면 OLS 보다 나빠진다.

이 쪽이 남긴 모형은 여전히 M2 `Sales ~ np.sqrt(TV) + Radio + np.sqrt(TV):Radio` 이고, 추론은 HC3 표준오차로 한다. 남은 가정은 하나다 — 다음 절 **[독립성 확인](checking_independence.md)**으로 넘어간다.
