# statsmodels 최소제곱 인터페이스

<div class="leadbox" markdown>

**들어가는 이야기** — 오류도 없이 틀린 답이 나온다

참 기울기가 $1.4$ 인 자료를 만들어 `statsmodels` 에 넣었다. 오류 없이 잘 돌아갔고 표도 깔끔하게 나왔다. 그런데 기울기가 $3.167$ 이다. 참값의 두 배가 넘는다.

**무엇을 잘못했는가?** 표에는 경고도 없다. 표의 칸마다 무엇이 적혀 있는지 알아야 이상한 점을 알아챌 수 있다. 1절에서 회귀를 돌리는 법을 익히며 들어가는 이야기의 실수를 찾고, 2절에서 표를 칸칸이 읽는다. 3절에서는 이런 실수가 생기지 않는 방법을 배운다.

<figure markdown>
![두 칸짜리 그림. 왼쪽은 설명변수의 평균 위치에 따라 절편을 빠뜨린 기울기가 어떻게 달라지는지로, 평균이 0 이면 참 기울기와 같고 멀어질수록 크게 부풀었다가 다시 내려온다. 오른쪽은 평균을 11 로 못 박고 설명변수의 산포만 키울 때 참 기울기에서 벗어난 비율이 130 퍼센트 남짓에서 20 퍼센트 아래로 줄어드는 곡선으로, 이 쪽의 자료가 놓인 자리가 점으로 찍혀 있다](./img/when_the_trap_bites.png){ width="980" }
  <figcaption markdown>절편(intercept)을 빼면 기울기가 $\sum xy / \sum x^2$ 가 되고, 그 기댓값이 $\beta_1 + \beta_0\bar x/(\bar x^2 + s^2)$ 다. **왼쪽.** 그래서 $x$ 의 평균이 $0$ 이면 **아예 어긋나지 않고**, $0$ 에서 벗어나면 절편이 기울기로 새어 들어온다. 새는 양 $\beta_0\bar x/(\bar x^2 + s^2)$ 는 $\bar x = s$ 에서 가장 크고($\beta_0/(2s)$), 더 멀어지면 $\beta_0/\bar x$ 꼴로 줄지만 $0$ 이 되지는 않는다. **오른쪽.** 평균을 못 박고 산포만 키우면 덫이 무뎌진다 — $x$ 의 변동이 그 위치에 견주어 클수록 기울기가 제 일을 하게 되기 때문이다. 참 절편 $20$ 과 참 기울기 $1.4$ 는 아래 「add_constant 를 빠뜨리면」의 자료와 같고, 점이 그 자료의 자리(평균 $11$, 표준편차 $1.73$)다. 그 자리의 기댓값 $1.4 + 20 \cdot 11/(11^2 + 1.73^2) = 3.17$ 이 거기서 적합해 얻은 $3.167$ 과 맞고, 참 기울기에서 $127\%$ 벗어난 값이다. 어느 쪽이든 **패키지는 오류를 내지 않는다.** 언제 아프고 언제 아프지 않은지를 알아야 표를 믿을 수 있다.</figcaption>
</figure>

_확인한 곳 — 이 쪽 보기 1 의 출력과 「add_constant 를 빠뜨리면」 절의 수. 그림의 수는 모두 직접 계산한 값이다_

</div>

`statsmodels` 라이브러리는 회귀에서 통계적 추론을 수행하는 Python의 대표적인 도구이다. 예측에 초점을 맞추는 기계학습 라이브러리와 달리 `statsmodels`는 계수 추정값, 표준오차, t 통계량, p 값, 신뢰구간을 담은 상세한 요약표를 제공한다. 통계 분석에서 기대하는 표준적인 출력이다.

---

## 1. OLS 클래스

최소제곱 회귀의 핵심 인터페이스는 `statsmodels.api.OLS`이다. 이 클래스는 사용자가 설명변수(explanatory variable) 행렬에 상수(절편) 열을 명시적으로 추가할 것을 요구한다.

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> [OLS](../../glossary.md#ols) 적합과 출력표. 참 절편 $2.0$, 참 계수 $(3.0,\ 1.5)$, 잡음 $N(0, 0.5^2)$ 인 자료 $100$ 개에 `sm.OLS`를 적합하고 요약표를 인쇄한다.

**(1)** `std err`, `t`, `[0.025  0.975]` 세 열을 손으로 계산해 표와 맞추시오. 쓰는 재료는 잔차와 $(\mathbf{X}^\top\mathbf{X})^{-1}$ 뿐이다.

**(2)** 위 블록의 `F-statistic`, `Adj. R-squared`, `Log-Likelihood`, `AIC`, `BIC`, `Cond. No.` 를 모두 복원하시오. [AIC](../../glossary.md#aic) 가 세는 모수의 개수는 몇인가.

</div>

??? success "풀이"

    **(1) 가운데 블록.** 오차가 등분산이고 서로 무상관이면($\operatorname{Var}(\boldsymbol\varepsilon) = \sigma^2\mathbf{I}$) $\operatorname{Var}(\hat{\boldsymbol\beta}) = \sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$ 이고, 그 추정량이

    $$
    \widehat{\operatorname{Var}}(\hat{\boldsymbol\beta}) = s^2 (\mathbf{X}^\top\mathbf{X})^{-1},
    \qquad
    s^2 = \frac{\mathrm{SSE}}{n - p}
    $$

    이고 $p$ 는 절편을 포함한 모수의 개수다. 여기서는 $p = 3$, $n - p = 97$ 이다. 세 열은 차례로

    $$
    \mathrm{SE}(\hat\beta_j) = s\sqrt{[(\mathbf{X}^\top\mathbf{X})^{-1}]_{jj}},
    \qquad
    t_j = \frac{\hat\beta_j}{\mathrm{SE}(\hat\beta_j)},
    \qquad
    \hat\beta_j \pm t_{0.975,\,n-p}\,\mathrm{SE}(\hat\beta_j)
    $$

    이다. $t$ 열의 분자가 $\hat\beta_j - 0$ 인 것은 귀무가설(null hypothesis)이 $H_0: \beta_j = 0$ 이기 때문이다. 표준오차까지는 정규성이 필요 없고, $t_j$ 가 $H_0$ 아래에서 정확히 $t_{n-p}$ 를 따르고 구간의 포함확률이 정확히 $95\%$ 가 되는 데에 오차의 정규성 $\boldsymbol\varepsilon \sim N(\mathbf{0}, \sigma^2\mathbf{I})$ 가 쓰인다.

    **(2) 위 블록.** 전체 $F$ 검정은 "모든 기울기가 $0$" 을 검정하며 $R^2$ 로 적을 수 있다.

    $$
    F = \frac{R^2/(p-1)}{(1 - R^2)/(n-p)}
    $$

    수정 $R^2$ 는

    $$
    R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n-1}{n-p}
    $$

    이다. 로그가능도는 정규 최대가능도에 $\hat\sigma^2 = \mathrm{SSE}/n$ 을 넣어 정리하면

    $$
    \log L = -\frac{n}{2}\left[\log(2\pi) + \log\frac{\mathrm{SSE}}{n} + 1\right]
    $$

    이 된다. 그리고

    $$
    \text{AIC} = -2\log L + 2k, \qquad \text{BIC} = -2\log L + k\log n
    $$

    인데 **$k$ 를 몇으로 세는지가 구현마다 다르다.** $\sigma^2$ 도 추정한 모수이니 $k = p + 1 = 4$ 로 셀 수도 있다. statsmodels 가 어느 쪽인지는 수로 가린다.

    `Cond. No.` 는 설계행렬의 조건수, 곧 최대 특잇값과 최소 특잇값의 비다.

    ```python
    import numpy as np
    import statsmodels.api as sm

    # 참 계수가 [3.0, 1.5], 절편이 2.0 인 자료다.
    np.random.seed(42)
    n = 100
    X = np.random.randn(n, 2)
    beta_true = np.array([3.0, 1.5])
    y = X @ beta_true + 2.0 + np.random.randn(n) * 0.5

    # statsmodels 는 절편을 자동으로 넣지 않는다. 이 줄을 빠뜨리면 원점을
    # 지나는 회귀가 되므로 sklearn 과의 가장 흔한 차이가 여기서 생긴다.
    X_with_const = sm.add_constant(X)

    # OLS(y, X) 순서다. sklearn 의 fit(X, y) 와 반대이니 헷갈리기 쉽다.
    model = sm.OLS(y, X_with_const)
    results = model.fit()

    def print_summary(res):
        """summary()에서 실행 날짜와 시각만 지우고 인쇄한다.

        statsmodels의 summary()는 표 머리에 Date와 Time을 함께 찍는다.
        그대로 두면 실행할 때마다 출력이 달라져 문서에 싣기 어렵다.
        같은 줄에 있는 다른 값(Prob (F-statistic), Log-Likelihood)은 남긴다.
        """
        lines = []
        for line in str(res.summary()).split("\n"):
            if line.startswith(("Date:", "Time:")):
                label, rest = line[:19], line[19:]
                lines.append(label.ljust(19) + " " * 19 + rest[19:])
            else:
                lines.append(line)
        print("\n".join(lines))

    print_summary(results)
    ```

    출력:

    ```
                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                      y   R-squared:                       0.971
    Model:                            OLS   Adj. R-squared:                  0.970
    Method:                 Least Squares   F-statistic:                     1603.
    Date:                                   Prob (F-statistic):           4.97e-75
    Time:                                   Log-Likelihood:                -77.799
    No. Observations:                 100   AIC:                             161.6
    Df Residuals:                      97   BIC:                             169.4
    Df Model:                           2                                         
    Covariance Type:            nonrobust                                         
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    const          2.0464      0.054     37.884      0.000       1.939       2.154
    x1             3.0954      0.063     49.281      0.000       2.971       3.220
    x2             1.4139      0.054     26.258      0.000       1.307       1.521
    ==============================================================================
    Omnibus:                        4.136   Durbin-Watson:                   2.212
    Prob(Omnibus):                  0.126   Jarque-Bera (JB):                3.956
    Skew:                           0.266   Prob(JB):                        0.138
    Kurtosis:                       3.817   Cond. No.                         1.23
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
    ```

    이제 표의 모든 수를 손으로 만들어 본다.

    ```python
    from scipy import stats

    p = X_with_const.shape[1]
    e = results.resid
    rss = (e ** 2).sum()
    s = np.sqrt(rss / (n - p))
    XtX_inv = np.linalg.inv(X_with_const.T @ X_with_const)

    se = s * np.sqrt(np.diag(XtX_inv))
    print(f"s = sqrt(SSE/(n-p)) = {s:.6f}")
    print("SE  손계산:", se.round(6), "  statsmodels:", results.bse.round(6))
    t = results.params / se
    print("t   손계산:", t.round(4), "  statsmodels:", results.tvalues.round(4))
    t_crit = stats.t.ppf(0.975, n - p)
    ci = np.column_stack([results.params - t_crit * se, results.params + t_crit * se])
    print(f"t 임계값 t_(0.975, {n - p}) = {t_crit:.5f},  신뢰구간 최대 차이 = {np.abs(ci - results.conf_int()).max():.3e}")

    R2 = results.rsquared
    print(f"F   손계산 = {(R2 / (p - 1)) / ((1 - R2) / (n - p)):.4f}   statsmodels = {results.fvalue:.4f}")
    print(f"adj 손계산 = {1 - (1 - R2) * (n - 1) / (n - p):.10f}   statsmodels = {results.rsquared_adj:.10f}")
    print(f"logL 손계산 = {-n / 2 * (np.log(2 * np.pi) + np.log(rss / n) + 1):.6f}   statsmodels = {results.llf:.6f}")
    print(f"AIC 손계산 = {-2 * results.llf + 2 * p:.6f}   statsmodels = {results.aic:.6f}")
    print(f"BIC 손계산 = {-2 * results.llf + p * np.log(n):.6f}   statsmodels = {results.bic:.6f}")
    print(f"조건수 손계산 = {np.linalg.cond(X_with_const):.4f}   statsmodels = {results.condition_number:.4f}")
    ```

    출력:

    ```
    s = sqrt(SSE/(n-p)) = 0.534875
    SE  손계산: [0.054017 0.06281  0.053847]   statsmodels: [0.054017 0.06281  0.053847]
    t   손계산: [37.8844 49.2813 26.2585]   statsmodels: [37.8844 49.2813 26.2585]
    t 임계값 t_(0.975, 97) = 1.98472,  신뢰구간 최대 차이 = 2.220e-16
    F   손계산 = 1602.5775   statsmodels = 1602.5775
    adj 손계산 = 0.9700195786   statsmodels = 0.9700195786
    logL 손계산 = -77.798698   statsmodels = -77.798698
    AIC 손계산 = 161.597396   statsmodels = 161.597396
    BIC 손계산 = 169.412907   statsmodels = 169.412907
    조건수 손계산 = 1.2339   statsmodels = 1.2339
    ```

    **(1) 세 열이 모두 맞는다.** $s = 0.534875$ 에서 출발해 표준오차 $(0.054017,\ 0.062810,\ 0.053847)$ 가 `std err` 열의 $0.054,\ 0.063,\ 0.054$ 와 같고, $t$ 값 $(37.8844,\ 49.2813,\ 26.2585)$ 가 표의 $37.884,\ 49.281,\ 26.258$ 과 같다. 신뢰구간의 최대 차이는 $2.2 \times 10^{-16}$ 으로 반올림 한계다.

    임계값 $t_{0.975,\,97} = 1.98472$ 가 $1.96$ 보다 조금 큰 것도 읽어 둘 만하다. 자유도 $97$ 이면 정규근사와 차이가 $1\%$ 남짓이다.

    **(2) 위 블록도 전부 맞는다.** $F = 1602.5775$, 수정 $R^2 = 0.9700195786$, $\log L = -77.798698$ 이 statsmodels 와 소수 자리까지 같다.

    **AIC 는 $k = 3$ 을 쓴다.** $-2\log L + 2 \cdot 3 = 161.597396$ 이 보고된 값과 같다. $k = 4$ 로 세면 $163.597$ 이 되어 맞지 않는다. 곧 **statsmodels 는 회귀계수(regression coefficient)만 세고 $\sigma^2$ 는 세지 않는다.** [BIC](../../glossary.md#bic) 도 $-2\log L + 3\log 100 = 169.412907$ 로 같은 $k$ 를 쓴다.

    이 관례가 보편적이지 않다는 점이 중요하다. 12.10절 [일반화가법모형](../splines_gams/generalized_additive_models.md) 보기 2 의 `pygam` 은 AIC 에 $\text{eDoF} + 1$ 을 썼다. 그러므로 **다른 패키지가 찍은 AIC 를 서로 견주면 안 된다.** AIC 는 모형들 사이의 **차이**만 뜻을 가지며, 그 차이가 옳으려면 같은 상수 규약으로 계산되어야 한다.

    `Cond. No.` $= 1.2339$ 도 재현되었다. 설명변수를 독립으로 만들었으므로 다중공선성(multicollinearity)이 없고, 그래서 조건수가 $1$ 에 가깝다. 흔히 $30$ 을 넘으면 공선성을 의심하라고 하지만, 아래 상자에서 보듯 척도를 맞추지 않은 설계행렬의 조건수는 공선성보다 설명변수의 위치에 더 크게 흔들린다.

    아래 블록은 보기 4 에서 다룬다. 더빈–왓슨 $2.21$ 은 자기상관의 징후가 없음을, 자크–베라 $p = 0.138$ 은 정규성(normality) 이탈의 증거 없음을 뜻한다.

`sm.add_constant(X)` 함수는 설명변수 행렬 앞에 1로 채운 열을 붙인다. 이는 모형 $Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \varepsilon$의 절편항 $\beta_0$에 대응한다.

!!! warning "상수를 빠뜨리면"
    `sm.add_constant()`를 호출하지 않고 `X`를 그대로 넘기면 모형이 원점을 지나는 회귀(절편 없음)를 적합한다. 이는 거의 언제나 원하는 바가 아니다. 절편을 의도적으로 없앨 특별한 이유가 없다면 항상 상수를 추가하라.

---

### add_constant 를 빠뜨리면

![절편 열을 빠뜨린 회귀와 넣은 회귀](./img/no_intercept_trap.png)

들어가는 이야기의 실수가 이것이다. 위 코드에서 `sm.add_constant(X)` 한 줄이 왜 그렇게 강조되는지 보자. 참 모형이 $y = 20 + 1.4x + \varepsilon$이고 $x$가 $8$과 $14$ 사이에 있는 자료 $80$개를 두 가지로 적합했다.

왼쪽 그림에서 두 직선은 회색 음영으로 표시한 자료 구간 안에서 얼핏 비슷해 보인다. 그러나 붉은 직선은 **원점을 반드시 지나야 한다**는 제약을 받고 있고, 그래서 자료를 지나가려면 기울기를 훨씬 가파르게 세울 수밖에 없다. 기울기가 $3.167$로 참값 $1.4$의 **두 배가 넘는다.** 절편을 넣은 파란 직선은 절편 $19.482$, 기울기 $1.445$로 참값 $(20,\ 1.4)$을 제대로 맞힌다. 이것이 `add_constant`를 빠뜨렸을 때 계수 해석이 통째로 무너지는 이유다. $x$가 $0$ 근처에 오는 자료였다면 차이가 작았겠지만, 나이·소득·면적처럼 $0$에서 멀리 떨어진 변수에서는 대개 이렇게 크게 어긋난다(맨 위 그림의 오른쪽 판처럼 위치에 견주어 산포가 아주 크면 덜하다).

오른쪽이 더 위험한 대목이다. 출력표에 찍히는 $R^2$이 $0.827$에서 $0.993$으로 **올라간다.** 적합이 나빠졌는데 지표가 좋아지는 것은 `statsmodels`가 절편 없는 모형에서 중심화하지 않은 $R^2$, 곧 $1 - \sum e_i^2 / \sum y_i^2$을 찍기 때문이다. 분모가 $\sum (y_i - \bar{y})^2$가 아니라 $\sum y_i^2$이므로 $y$의 평균이 클수록 저절로 $1$에 가까워진다. 잔차의 합도 신호를 준다. 절편이 있으면 정규방정식(normal equations)이 $\sum e_i = 0$을 보장하지만, 절편이 없으면 $31.96$으로 $0$에서 한참 벗어난다.

실전에서 이 실수를 잡아내는 방법은 간단하다. **요약표의 첫 행에 `const`가 있는지 확인하는 것**이다. 없는데 $R^2$이 $0.99$처럼 수상하게 높다면 거의 틀림없이 절편을 빠뜨린 것이다. `smf.ols('y ~ x', data=df)` 식 API를 쓰면 절편이 자동으로 들어가므로 이 함정 자체가 사라진다. `sklearn`의 `LinearRegression`도 기본값이 `fit_intercept=True`라 같은 문제가 없다.

---

## 2. 요약표 읽기

`results.summary()` 출력은 세 개의 패널로 이루어진다. 가장 중요한 항목은 다음과 같다.

### 위 패널 (모형 정보)

| 항목 | 의미 |
|---|---|
| R-squared | 설명된 분산의 비율 ($R^2$) |
| Adj. R-squared | 수정 $R^2$ (설명변수 개수를 반영해 고친 $R^2$) |
| F-statistic | 회귀의 유의성에 대한 전체 F 검정 |
| Prob (F-statistic) | F 검정의 p 값 |
| AIC / BIC | 모형 비교를 위한 정보기준 |

### 가운데 패널 (계수)

| 열 | 의미 |
|---|---|
| coef | 추정된 회귀계수 $\hat{\beta}_j$ |
| std err | $\hat{\beta}_j$의 표준오차 |
| t | t 통계량: $t = \hat{\beta}_j / \text{SE}(\hat{\beta}_j)$ |
| P>\|t\| | $H_0: \beta_j = 0$에 대한 양측 p 값 |
| [0.025, 0.975] | $\beta_j$의 95% 신뢰구간 |

p 값이 0.05보다 작으면 — 같은 말로, 95% 신뢰구간이 0을 포함하지 않으면 — 그 설명변수는 유의수준 5%에서 통계적으로 유의하다.

### 아래 패널 (진단)

| 항목 | 의미 |
|---|---|
| Omnibus / Prob(Omnibus) | 잔차의 정규성 검정 |
| Durbin-Watson | 더빈–왓슨 통계량. 잔차의 1차 자기상관을 재는 수($\approx 2(1-\hat\rho)$ 이므로 2 근처면 $\hat\rho \approx 0$) |
| Jarque-Bera (JB) / Prob(JB) | 자크–베라 검정. 왜도와 첨도에 기초한 또 다른 정규성 검정 |
| Cond. No. | 설계행렬의 조건수. 값이 크면 수치적으로 불안정하다는 신호인데, 다중공선성 때문일 수도 설명변수의 척도와 위치 때문일 수도 있다(아래 상자) |

**요약표의 Omnibus·자크–베라는 잔차의 정규성 검정이다.** 두 검정의 유도와 서로 견줌은 14.3절 [다고스티노 K 제곱 검정](../../ch14/descriptive_statistics/dagostino.md)(Omnibus 가 이것이다)과 [자크–베라 검정](../../ch14/descriptive_statistics/jarque_bera.md)에 있고, **표본이 크면 사소한 이탈에도 기각되므로 그 $p$ 값을 기계적으로 따르면 안 된다**는 것은 14.5절 [정규성 검정의 한계와 함정](../../ch14/limitations/limitations.md)이 다룬다.

<div class="storybox" markdown id="storybox-1">

**그림으로 보는 통계학 1.** 아무도 읽지 않는 각주 두 줄

위 표의 마지막 줄이 `Cond. No.`, 곧 설계행렬의 조건수다. 그 수가 크면 `summary()` 는 표 아래에 각주를 하나 더 붙이고, 그 각주는 **다중공선성**을 의심하라고 말한다.

```
Notes:
[1] Standard Errors assume that the covariance matrix of the errors is
    correctly specified.
[2] The condition number is large, 1.84e+04. This might indicate that
    there are strong multicollinearity or other numerical problems.
```

이 책 안에서도 그 각주가 여러 쪽의 출력에 찍혀 있다. 그런데 **그 경고가 정말 공선성을 재는가.** 재어 보면 아니다.

![설명변수 하나짜리 자료에 상수를 더하기만 해도 조건수 경고가 켜지고, 상관 0.99 인 두 변수에서는 켜지지 않는 것을 보인 그림](./img/cond_no_warning.png)

네 자료를 만들어 `statsmodels` 가 돌려주는 조건수와 [VIF](../../glossary.md#vif) 를 나란히 적었다.

| 자료 | 조건수 | 최대 VIF | 각주가 |
|---|---|---|---|
| 설명변수 하나, $x \sim U(0, 10)$ | $13.6$ | $1.00$ | 붙지 않는다 |
| **같은 자료에 $1000$ 을 더하기만 했다** | $3.5 \times 10^{5}$ | $1.00$ | **붙는다** |
| 중심화해 되돌렸다 | $2.9$ | $1.00$ | 붙지 않는다 |
| **상관 $0.99$ 인 두 변수 (평균 $0$)** | $15.2$ | $55.6$ | **붙지 않는다** |

둘째 줄은 설명변수가 **하나뿐**이라 공선성이라는 것이 있을 수 없는 자료다. 자료의 모양을 하나도 건드리지 않고 $x$ 에 상수만 더했는데 각주가 붙는다. 넷째 줄은 반대다. 두 변수의 상관이 $0.99$ 이고 VIF 가 $55.6$ 인 **진짜 공선성**인데 조건수는 $15.2$ 로 조용하다.

오른쪽 판이 그 사정을 한 줄로 보여 준다. $x$ 에 더하는 상수를 $0$ 에서 키우면 조건수가 함께 자라 **$c = 50$ 에서 기준값 $1000$ 을 넘는다.** 그동안 VIF 는 줄곧 $1.00$ 이다. 나이를 「태어난 해」로 적거나, 온도를 섭씨 대신 켈빈으로 적거나, 금액의 단위를 바꾸는 것만으로 이 각주가 켜진다는 뜻이다.

까닭은 조건수가 **절편 열을 포함한 설계행렬 전체**의 척도를 재기 때문이다. $x$ 의 평균이 크면 상수 열 $\mathbf 1$ 과 $x$ 열이 거의 같은 방향을 가리키게 되어 조건수가 치솟는다. 그것은 자료의 성질이 아니라 **좌표를 어디에 두었는가**의 성질이고, 중심화 한 번으로 사라진다. 공선성을 물으려면 조건수가 아니라 VIF 를 보아야 하고, 그 VIF 에도 [고유한 함정](../../ch18/motivation/multicollinearity.md)이 있다.

기준값 $1000$ 은 어디서 왔는가. `statsmodels` 의 소스에 그 줄이 그대로 있다.

```python
# verify: noexec — 소스에서 그 한 줄만 떼어 온 것이라 파이썬으로 성립하지 않는다.
elif condno > 1000:  # TODO: what is recommended?
```

**주석까지 함께 있다.** 회귀표를 찍는 사람마다 보게 되는 경고의 기준값을 두고 만든 사람들이 「무엇이 권장되는지 모르겠다」고 적어 둔 것이다. 각주 `[1]` 도 읽어 둘 값이 있다 — 「표준오차는 오차의 공분산행렬이 바르게 지정되었다고 가정한다」는 말은, 이분산이 있으면 **표에 찍힌 표준오차와 $p$ 값이 틀렸다**는 뜻이다. 그 가정을 푸는 법은 12.6절 [등분산성](../assumptions/checking_homoscedasticity.md)에 있다.

_확인한 곳 — `statsmodels` $0.14.2$ 의 `OLSResults.summary` 소스를 `inspect.getsource` 로 직접 읽어 `elif condno > 1000:  # TODO: what is recommended?` 와 각주 문구를 확인했다. 표와 그림의 수는 모두 그 판으로 직접 계산한 값이다_

</div>

---

## 3. 식(formula) API

`statsmodels`의 식 API는 `patsy` 식을 이용해 R과 비슷한 문법을 제공한다. 이 인터페이스는 절편을 자동으로 추가하고 범주형 변수를 알아서 처리한다.

<div class="exbox" markdown>

**보기 2.** <span class="diff easy" title="쉬움"></span> 식 API. 같은 자료를 `smf.ols('y ~ x1 + x2', data=df)` 로 적합한다.

**(1)** 두 API 가 "완전히 같은 결과" 를 준다는 말을 **설계행렬 수준에서** 설명하고, 어느 양까지 같은지 수로 확인하시오.

**(2)** 식 `'y ~ x1 + x2 - 1'` 은 절편을 없앤다. 그때 statsmodels 가 찍는 $R^2$ 의 **정의가 달라진다.** 그 정의를 적고 수로 확인하시오.

</div>

??? success "풀이"

    **(1) 설계행렬이 같으면 모든 것이 같다.** patsy 는 식 `y ~ x1 + x2` 를 보고 절편 열 하나와 `x1`, `x2` 열을 이어 붙인 행렬을 만든다. `sm.add_constant(X)` 가 만드는 것과 **원소 하나까지 같은 행렬**이다. 열의 순서도 절편이 맨 앞이라 같다.

    최소제곱의 모든 산출물($\hat{\boldsymbol\beta}$, 표준오차, $t$, $p$, $R^2$, $F$, $\log L$, AIC, BIC)은 $(\mathbf{X}, \mathbf{y})$ 만의 함수다. 그러므로 두 API 의 결과는 **수학적으로 같을 뿐 아니라 같은 부동소수점 연산을 거치므로 비트 단위로 같아야 한다.** 달라지는 것은 `exog_names` 하나뿐이고, `const` 가 `Intercept` 로 바뀐다.

    **(2) `- 1` 은 절편을 지우고 $R^2$ 의 분모를 바꾼다.** statsmodels 는 모형에 상수 열이 있는지를 `k_constant` 로 기억해 두고, 없으면 **중심화하지 않은** 결정계수(coefficient of determination)를 찍는다.

    $$
    R^2_{\text{uncentered}} = 1 - \frac{\sum_i e_i^2}{\sum_i y_i^2}
    \qquad\text{(절편 없음)}
    $$

    $$
    R^2 = 1 - \frac{\sum_i e_i^2}{\sum_i (y_i - \bar y)^2}
    \qquad\text{(절편 있음)}
    $$

    두 분모의 관계는 $\sum y_i^2 = \sum (y_i - \bar y)^2 + n\bar y^2$ 이다. 곧 **분모가 $n\bar y^2$ 만큼 커지므로 중심화하지 않은 $R^2$ 는 언제나 더 크다.** $\bar y$ 가 $y$ 의 산포에 비해 크면 거의 $1$ 이 된다.

    또 하나. 절편이 있으면 정규방정식의 첫 줄이 $\mathbf{1}^\top\mathbf{e} = 0$, 곧 $\sum e_i = 0$ 을 보장한다. 절편을 지우면 그 보장이 사라진다. 잔차의 합을 찍어 보는 것이 절편 누락을 잡아내는 간단한 방법이다.

    **(1)과 (2)를 함께 확인한다.**

    ```python
    import pandas as pd
    import statsmodels.formula.api as smf

    # 식 API 는 R 의 문법을 따른다. 이쪽에서는 절편이 자동으로 들어가고,
    # 범주형 변수도 알아서 가변수로 바뀐다.
    df = pd.DataFrame({
        'y': y,
        'x1': X[:, 0],
        'x2': X[:, 1]
    })

    results_formula = smf.ols('y ~ x1 + x2', data=df).fit()
    print_summary(results_formula)
    ```

    출력:

    ```
                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                      y   R-squared:                       0.971
    Model:                            OLS   Adj. R-squared:                  0.970
    Method:                 Least Squares   F-statistic:                     1603.
    Date:                                   Prob (F-statistic):           4.97e-75
    Time:                                   Log-Likelihood:                -77.799
    No. Observations:                 100   AIC:                             161.6
    Df Residuals:                      97   BIC:                             169.4
    Df Model:                           2                                         
    Covariance Type:            nonrobust                                         
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    Intercept      2.0464      0.054     37.884      0.000       1.939       2.154
    x1             3.0954      0.063     49.281      0.000       2.971       3.220
    x2             1.4139      0.054     26.258      0.000       1.307       1.521
    ==============================================================================
    Omnibus:                        4.136   Durbin-Watson:                   2.212
    Prob(Omnibus):                  0.126   Jarque-Bera (JB):                3.956
    Skew:                           0.266   Prob(JB):                        0.138
    Kurtosis:                       3.817   Cond. No.                         1.23
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
    ```

    ```python
    print(f"설계행렬의 최대 차이 = {np.abs(np.asarray(results_formula.model.exog) - X_with_const).max():.3e}")
    print("열 이름:", results_formula.model.exog_names, "대", results.model.exog_names)
    for attr in ['params', 'bse', 'tvalues', 'pvalues']:
        d = np.abs(np.asarray(getattr(results_formula, attr)) - np.asarray(getattr(results, attr))).max()
        print(f"  {attr:9s} 최대 차이 = {d:.3e}")
    for attr in ['rsquared', 'fvalue', 'llf', 'aic', 'bic']:
        d = abs(getattr(results_formula, attr) - getattr(results, attr))
        print(f"  {attr:9s} 차이 = {d:.3e}")

    # 절편을 지우면 R^2 의 정의가 바뀐다.
    no_int = smf.ols('y ~ x1 + x2 - 1', data=df).fit()
    print(f"'- 1' 모형: 설명변수 {no_int.model.exog_names},  k_constant = {no_int.k_constant}")
    print(f"  statsmodels 가 찍는 R^2        = {no_int.rsquared:.6f}")
    print(f"  1 - sum e^2 / sum y^2          = {1 - (no_int.resid ** 2).sum() / (y ** 2).sum():.6f}")
    print(f"  같은 모형을 중심화해 다시 계산  = {1 - (no_int.resid ** 2).sum() / ((y - y.mean()) ** 2).sum():.6f}")
    print(f"  잔차의 합: 절편 있음 {results.resid.sum():.3e},  절편 없음 {no_int.resid.sum():.4f}")
    ```

    출력:

    ```
    설계행렬의 최대 차이 = 0.000e+00
    열 이름: ['Intercept', 'x1', 'x2'] 대 ['const', 'x1', 'x2']
      params    최대 차이 = 0.000e+00
      bse       최대 차이 = 0.000e+00
      tvalues   최대 차이 = 0.000e+00
      pvalues   최대 차이 = 0.000e+00
      rsquared  차이 = 0.000e+00
      fvalue    차이 = 0.000e+00
      llf       차이 = 0.000e+00
      aic       차이 = 0.000e+00
      bic       차이 = 0.000e+00
    '- 1' 모형: 설명변수 ['x1', 'x2'],  k_constant = 0
      statsmodels 가 찍는 R^2        = 0.648290
      1 - sum e^2 / sum y^2          = 0.648290
      같은 모형을 중심화해 다시 계산  = 0.535991
      잔차의 합: 절편 있음 2.204e-14,  절편 없음 200.6488
    ```

    **(1) 설계행렬이 글자 그대로 같다.** 최대 차이가 $0$ 이고, 그 결과 계수·표준오차·$t$·$p$·$R^2$·$F$·$\log L$·AIC·BIC 의 차이가 **모두 정확히 $0$** 이다. 반올림 오차조차 없다. 유도한 대로 같은 입력에 같은 계산이다.

    그러므로 두 API 사이의 선택은 **편의의 문제**다. 식 API 는 절편을 자동으로 넣어 주므로 `add_constant` 를 빠뜨리는 실수를 막아 주고, 범주형 변수를 가변수로 바꿔 주며, 계수에 변수 이름을 붙여 준다. 배열 API 는 설계행렬을 직접 만들어 넘기는 경우(스플라인 기저 등)에 쓴다.

    **(2) 중심화하지 않은 $R^2$ 가 확인된다.** `- 1` 모형이 찍는 $0.648290$ 이 손으로 계산한 $1 - \sum e^2/\sum y^2$ 과 소수 여섯째 자리까지 같다. 그리고 **같은 모형을 보통의 중심화 $R^2$ 로 다시 재면 $0.535991$** 이다. 차이가 $0.112$ 다. 곧 정의를 바꾸는 것만으로 $R^2$ 가 $0.11$ 부풀었다.

    잔차의 합도 유도한 대로다. 절편이 있으면 $2.2 \times 10^{-14}$ 로 사실상 $0$ 이고, 절편을 지우면 $200.6488$ 로 한참 벗어난다. 관측값당 $2.0$ 이니 바로 절편의 참값 $2.0$ 이다. **절편이 설명해야 했던 것을 잔차가 떠안은 것**이다.

    주의할 것은 $0.648290$ 을 절편 있는 모형의 $0.970625$ 와 나란히 놓고 "절편을 지우니 $R^2$ 가 내려갔다" 고 읽어서는 안 된다는 점이다. 두 수는 **분모가 다른 양**이다. 이 자료에서는 $\bar y \approx 1.74$ 가 $y$ 의 표준편차 $3.07$ 보다 작아 $n\bar y^2$ 의 팽창이 작았고, 그래서 정의의 이득이 적합의 손실을 못 메웠다. 위 그림의 보기처럼 $\bar y \approx 35$ 쯤 되면 팽창이 적합의 손실을 가려 $R^2$ 가 오히려 **올라간다.**

식 API가 앞의 배열 API와 **완전히 같은 결과**를 준다. 계수 이름이 `const, x1, x2`에서 `Intercept, x1, x2`로 바뀐 것뿐이다.

식 `'y ~ x1 + x2'`는 모형 $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \varepsilon$을 지정한다. 절편은 기본으로 포함된다. 없애려면 `'y ~ x1 + x2 - 1'`을 쓴다.

### 식 문법

| 식 | 모형 |
|---|---|
| `y ~ x1 + x2` | $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2$ |
| `y ~ x1 * x2` | $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_1 x_2$ |
| `y ~ x1 + I(x1**2)` | $y = \beta_0 + \beta_1 x_1 + \beta_2 x_1^2$ |
| `y ~ C(group)` | 범주형 변수의 가변수 부호화(기준범주 하나를 뺀다) |
| `y ~ x1 + x2 - 1` | 절편 없음 |

`I()` 감싸기는 `patsy`에게 그 식을 식 연산자가 아니라 산술로 해석하라고 알린다. 이것이 없으면 `x1**2`가 "x1의 제곱"으로 인식되지 않는다.

---

## 4. 결과를 프로그램으로 다루기

적합된 `results` 객체는 이후 분석에 필요한 모든 양을 담고 있다.

<div class="exbox" markdown>

**보기 3.** <span class="diff easy" title="쉬움"></span> 결과에서 값 꺼내기. `results` 객체의 속성으로 요약표의 각 열을 배열로 꺼낸다.

**(1)** 꺼낸 값들 사이의 **관계식**을 세 개 적고 수로 확인하시오. `conf_int()`와 `bse`, `pvalues`와 `tvalues`, `rsquared_adj`와 `rsquared` 의 관계다.

**(2)** `resid`와 `fittedvalues`가 만족해야 하는 두 등식을 적고 확인하시오.

</div>

??? success "풀이"

    **(1) 세 관계식.** 보기 1 에서 유도한 것들을 꺼낸 배열로 다시 쓰면 된다.

    $$
    \texttt{conf_int()} = \texttt{params} \pm t_{0.975,\,n-p}\cdot\texttt{bse}
    $$

    $$
    \texttt{pvalues} = 2\,P\bigl(T_{n-p} > |\texttt{tvalues}|\bigr)
    $$

    $$
    \texttt{rsquared_adj} = 1 - (1 - \texttt{rsquared})\frac{n-1}{n-p}
    $$

    둘째 식에서 $2$ 가 붙는 것은 **양측검정**(two-sided test)이기 때문이다. `P>|t|` 라는 열 이름이 그것을 말한다.

    **(2) 두 등식.** 절편이 있는 OLS 는 정규방정식 $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\boldsymbol\beta}) = \mathbf{0}$ 을 만족한다. 그 첫 줄이 상수 열에 대한 것이므로

    $$
    \sum_{i=1}^n e_i = 0
    $$

    이다. 그리고 잔차의 정의에서 곧바로

    $$
    \texttt{fittedvalues} + \texttt{resid} = \mathbf{y}
    $$

    가 성립한다. 둘째 것은 당연해 보이지만, 가중최소제곱이나 변환을 쓴 모형에서는 `fittedvalues` 가 어느 척도의 값인지 헷갈리기 쉬우므로 확인해 두는 습관이 좋다.

    ```python
    # 적합 결과에서 꺼낼 수 있는 것들을 한자리에 모았다.
    print("Coefficients:", results.params)

    # 표준오차
    print("Standard errors:", results.bse)

    # p 값
    print("P-values:", results.pvalues)

    # 신뢰구간
    print("95% CI:\n", results.conf_int(alpha=0.05))

    # 결정계수와 수정결정계수
    print("R-squared:", results.rsquared)
    print("Adjusted R-squared:", results.rsquared_adj)

    # 잔차
    residuals = results.resid

    # 적합값
    fitted = results.fittedvalues

    # AIC and BIC
    print("AIC:", results.aic)
    print("BIC:", results.bic)
    ```

    출력:

    ```
    Coefficients: [2.04639669 3.09536017 1.41392895]
    Standard errors: [0.05401682 0.06281005 0.05384654]
    P-values: [6.18804800e-60 1.81607514e-70 7.11568582e-46]
    95% CI:
     [[1.93918825 2.15360513]
     [2.9706996  3.22002073]
     [1.30705847 1.52079942]]
    R-squared: 0.9706252436321817
    Adjusted R-squared: 0.9700195785524329
    AIC: 161.5973963941535
    BIC: 169.41290695211777
    ```

    ```python
    print(f"신뢰구간 = params +- t_crit * bse  최대 차이 = "
          f"{np.abs(np.column_stack([results.params - t_crit * results.bse, results.params + t_crit * results.bse]) - results.conf_int()).max():.3e}")
    pv = 2 * stats.t.sf(np.abs(results.tvalues), n - p)
    print(f"p 값 = 2 * P(T_{n - p} > |t|)      최대 상대차이 = {np.abs(pv / results.pvalues - 1).max():.3e}")
    print(f"adj R^2 = 1 - (1-R^2)(n-1)/(n-p) = {1 - (1 - results.rsquared) * (n - 1) / (n - p):.10f}")
    print(f"잔차의 합 = {results.resid.sum():.3e},  적합값 + 잔차 = y 인가: "
          f"{np.abs(results.fittedvalues + results.resid - y).max():.3e}")
    ```

    출력:

    ```
    신뢰구간 = params +- t_crit * bse  최대 차이 = 0.000e+00
    p 값 = 2 * P(T_97 > |t|)      최대 상대차이 = 0.000e+00
    adj R^2 = 1 - (1-R^2)(n-1)/(n-p) = 0.9700195786
    잔차의 합 = 2.204e-14,  적합값 + 잔차 = y 인가: 2.776e-17
    ```

    **다섯 등식이 모두 성립한다.** 신뢰구간과 $p$ 값은 차이가 정확히 $0$ 이다. statsmodels 가 바로 그 식으로 계산한다는 뜻이다. 수정 $R^2$ 도 보고된 $0.9700195785524329$ 와 소수 열째 자리까지 같다.

    잔차의 합은 $2.2 \times 10^{-14}$ 다. **정확한 $0$ 이 아니라 부동소수점의 $0$** 이다. 관측값 $100$ 개를 $10^0$ 규모로 더하는 동안 쌓인 반올림 오차이며, 값의 규모($y$ 가 $10^0 \sim 10^1$)에 비하면 $10^{-15}$ 상대오차다. 절편을 빼면 이 수가 $200$ 이 된다는 것을 보기 2 에서 보았다. 곧 **이 값의 자리 수를 보는 것만으로 절편의 유무를 알 수 있다.**

    적합값과 잔차의 합이 $\mathbf{y}$ 를 되돌려 주는 것도 $2.8 \times 10^{-17}$ 로 확인된다.

    `params`, `bse`, `pvalues`, `conf_int()` 로 요약표의 각 열을 배열로 꺼낼 수 있다. 보고서를 자동 생성하거나 여러 모형을 비교할 때 이 접근이 필요하다. **요약표의 글자를 파싱하지 말고 속성을 쓰라**는 것이 요점이며, 위에서 보았듯 그 속성들 사이의 관계가 교과서의 식 그대로이므로 어느 것을 꺼내도 서로 어긋나지 않는다.

---

## 5. 진단 메서드

`results` 객체는 모형 진단을 위한 메서드를 제공한다.

<div class="exbox" markdown>

**보기 4.** <span class="diff easy" title="쉬움"></span> 진단 도구들. 영향 측도, 브로이시–페이건 등분산 검정, 자크–베라 정규성 검정, VIF 를 차례로 구한다.

**(1)** 브로이시–페이건 통계량과 자크–베라 통계량의 **식**을 적고, 그 식으로 계산한 값이 statsmodels 의 출력과 맞는지 확인하시오.

**(2)** 설명변수가 둘뿐일 때 VIF 는 두 변수의 표본상관 $r$ 만으로 정해진다. 그 식을 유도하고 출력의 $1.00$ 을 설명하시오. 쿡 거리(Cook's distance)와 지렛값(leverage)도 식으로 복원하시오.

</div>

??? success "풀이"

    **(1) 두 검정의 식.**

    **브로이시–페이건** 은 "잔차의 크기가 설명변수에 의존하는가" 를 묻는다. 잔차의 제곱을 설명변수에 회귀하는 **보조회귀**

    $$
    e_i^2 = \gamma_0 + \gamma_1 x_{i1} + \cdots + \gamma_q x_{iq} + u_i
    $$

    를 적합하고, 그 보조회귀의 결정계수 $R^2_{\text{aux}}$ 로

    $$
    \mathrm{BP} = n\,R^2_{\text{aux}} \;\stackrel{H_0}{\sim}\; \chi^2_q
    $$

    를 쓴다. 등분산이면 $e_i^2$ 가 $x$ 로 설명되지 않아 $R^2_{\text{aux}} \approx 0$ 이고 통계량이 작다. 자유도 $q$ 는 절편을 뺀 설명변수의 개수이므로 여기서는 $2$ 다. 이 $nR^2$ 꼴은 쾬커(Koenker) 판이고, 정규 오차를 전제하는 원판과의 차이는 12.6절 [등분산성](../assumptions/checking_homoscedasticity.md)이 다룬다.

    **자크–베라** 는 왜도(skewness) $S$ 와 첨도(kurtosis) $K$ 가 정규분포의 값 $0$ 과 $3$ 에서 얼마나 벗어났는지를 한 수로 묶는다.

    $$
    \mathrm{JB} = \frac{n}{6}\left(S^2 + \frac{(K-3)^2}{4}\right) \;\stackrel{H_0}{\sim}\; \chi^2_2
    $$

    두 항이 각각 왜도와 첨도의 몫이고, 정규분포에서 점근적으로 $S \approx N(0, 6/n)$, $K - 3 \approx N(0, 24/n)$ 이고 둘이 서로 독립이라는 사실에서 계수 $n/6$ 과 $1/4$ 가 나온다.

    **(2) VIF 의 닫힌 꼴.** 변수 $j$ 의 VIF 는 정의상

    $$
    \mathrm{VIF}_j = \frac{1}{1 - R_j^2}
    $$

    이고 $R_j^2$ 는 $x_j$ 를 **나머지 설명변수와 절편**에 회귀한 결정계수다. 설명변수가 둘뿐이면 나머지가 하나이므로 그 단순회귀(simple linear regression)의 결정계수는 상관계수의 제곱이다.

    $$
    R_1^2 = R_2^2 = r_{12}^2
    \qquad\Longrightarrow\qquad
    \mathrm{VIF}_1 = \mathrm{VIF}_2 = \frac{1}{1 - r_{12}^2}
    $$

    **두 VIF 가 서로 같다**는 것이 식에서 바로 나온다. 설명변수를 독립으로 만들었으므로 $r_{12} \approx 0$ 이고 VIF 는 $1$ 에 가까워야 한다.

    **쿡 거리와 지렛값.** 모자행렬 $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$ 의 대각원소 $h_i$ 가 지렛값이고

    $$
    D_i = \frac{e_i^2\, h_i}{p\, s^2\, (1 - h_i)^2},
    \qquad
    \sum_{i=1}^n h_i = \operatorname{tr}\mathbf{H} = p
    $$

    이다. 둘째 식은 사영행렬의 대각합이 그 상(사영해 들어가는 공간, 여기서는 $\mathbf{X}$ 의 열공간)의 차원이라는 사실이다. 그러므로 지렛값의 합이 정확히 $3$ 이어야 한다.

    ```python
    # 진단 도구가 갖춰져 있다는 점이 statsmodels 를 쓰는 큰 이유다.
    # sklearn 에는 이런 것이 아예 없다.
    influence = results.get_influence()
    cooks_d = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag

    # 등분산성 검정
    from statsmodels.stats.diagnostic import het_breuschpagan
    bp_stat, bp_pval, _, _ = het_breuschpagan(results.resid, results.model.exog)
    print(f"Breusch-Pagan p-value: {bp_pval:.4f}")

    # 잔차의 정규성 검정
    from statsmodels.stats.stattools import jarque_bera
    jb_stat, jb_pval, skew, kurtosis = jarque_bera(results.resid)
    print(f"Jarque-Bera p-value: {jb_pval:.4f}")

    # 다중공선성 점검. 상수항 열은 건너뛴다.
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    for i in range(1, X_with_const.shape[1]):
        vif = variance_inflation_factor(X_with_const, i)
        print(f"VIF for variable {i}: {vif:.2f}")
    ```

    출력:

    ```
    Breusch-Pagan p-value: 0.7942
    Jarque-Bera p-value: 0.1383
    VIF for variable 1: 1.00
    VIF for variable 2: 1.00
    ```

    ```python
    bp_stat, bp_pval, _, _ = het_breuschpagan(results.resid, X_with_const)
    aux = sm.OLS(results.resid ** 2, X_with_const).fit()
    print(f"BP 통계량 = {bp_stat:.6f},  n * R^2(보조회귀) = {n * aux.rsquared:.6f}")
    print(f"BP p 값   = {bp_pval:.6f},  chi2(2) 의 꼬리 = {stats.chi2.sf(n * aux.rsquared, 2):.6f}")

    jb_stat, jb_pval, skew, kurtosis = jarque_bera(results.resid)
    print(f"왜도 = {skew:.6f},  첨도 = {kurtosis:.6f}")
    print(f"JB 통계량 = {jb_stat:.6f},  손계산 = {n / 6 * (skew ** 2 + (kurtosis - 3) ** 2 / 4):.6f}")

    r12 = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
    for i in [1, 2]:
        others = [j for j in range(p) if j != i]
        aux2 = sm.OLS(X_with_const[:, i], X_with_const[:, others]).fit()
        print(f"VIF{i} = {variance_inflation_factor(X_with_const, i):.6f},  "
              f"1/(1 - R^2) = {1 / (1 - aux2.rsquared):.6f},  1/(1 - r^2) = {1 / (1 - r12 ** 2):.6f}")

    inf = results.get_influence()
    h = inf.hat_matrix_diag
    cooks_d2 = inf.cooks_distance[0]
    s2 = rss / (n - p)
    cooks_hand = results.resid ** 2 * h / (p * s2 * (1 - h) ** 2)
    print(f"Cook 거리 최대 차이 = {np.abs(cooks_d2 - cooks_hand).max():.3e}")
    print(f"지렛값의 합 = {h.sum():.6f}  (= p = {p}),  최대 Cook D = {cooks_d2.max():.4f} (4/n = {4 / n:.3f})")
    ```

    출력:

    ```
    BP 통계량 = 0.460940,  n * R^2(보조회귀) = 0.460940
    BP p 값   = 0.794160,  chi2(2) 의 꼬리 = 0.794160
    왜도 = 0.265727,  첨도 = 3.816738
    JB 통계량 = 3.956269,  손계산 = 3.956269
    VIF1 = 1.001046,  1/(1 - R^2) = 1.001046,  1/(1 - r^2) = 1.001046
    VIF2 = 1.001046,  1/(1 - R^2) = 1.001046,  1/(1 - r^2) = 1.001046
    Cook 거리 최대 차이 = 5.551e-17
    지렛값의 합 = 3.000000  (= p = 3),  최대 Cook D = 0.1961 (4/n = 0.040)
    ```

    **(1) 두 식이 모두 맞는다.**

    - $\mathrm{BP} = n R^2_{\text{aux}} = 0.460940$ 이 statsmodels 의 값과 소수 여섯째 자리까지 같고, $p$ 값도 $\chi^2_2$ 의 꼬리확률 $0.794160$ 과 같다. 보조회귀의 $R^2$ 가 $0.0046$ 밖에 안 된다. **잔차의 제곱이 설명변수로 거의 설명되지 않는다**, 곧 이분산의 증거가 없다(자료를 등분산으로 만들었으니 맞는 결론이지만, 기각하지 못한 것이 등분산의 증명은 아니다).
    - $\mathrm{JB} = 3.956269$ 가 손계산과 소수 여섯째 자리까지 같다. 왜도 $0.265727$, 첨도 $3.816738$ 로 요약표의 `Skew: 0.266`, `Kurtosis: 3.817` 과 일치한다. $\chi^2_2$ 에서 $p = 0.138$ 이니 기각하지 못한다.

    [JB](../../glossary.md#jb) 의 두 항 가운데 어느 쪽이 큰지도 보아 두자. 왜도 항이 $0.2657^2 = 0.0706$, 첨도 항이 $0.8167^2/4 = 0.1668$ 이니 **첨도가 두 배 이상 기여한다.** 첨도 $3.82$ 는 정규보다 꼬리가 조금 두껍다는 뜻이지만 $n = 100$ 에서는 흔한 변동이다.

    **(2) VIF 의 닫힌 꼴이 확인된다.** 세 값이 모두 $1.001046$ 으로 같다. 곧 `variance_inflation_factor` 가 돌려주는 값 $=$ $1/(1-R_j^2)$ $=$ $1/(1-r_{12}^2)$ 다. 두 VIF 가 같은 것도 유도대로다. 쪽의 출력이 $1.00$ 으로 찍히는 것은 소수 둘째 자리까지만 인쇄했기 때문이고, 실제로는 $1.001$ 이다. $r_{12} = 0.0323$ 이므로 $r_{12}^2 = 0.00105$ 이고 $1/(1-0.00105) = 1.00105$ 다.

    **쿡 거리도 식 그대로다.** 최대 차이가 $5.6 \times 10^{-17}$ 이다. 지렛값의 합이 정확히 $3.000000$ 으로 $p$ 와 같아, 모자행렬이 $3$ 차원 공간으로의 사영임을 수로 확인했다.

    가장 큰 쿡 거리는 $0.1961$ 이다. 흔히 쓰는 기준 $4/n = 0.040$ 을 넘으므로 "살펴볼 점" 으로 걸린다. 그러나 **자료를 가정에 완전히 맞게 만들었으니 그 점에 이상한 것은 없다.** $4/n$ 이 아주 느슨한 기준이어서 깨끗한 자료에서도 몇 점이 걸린다는 뜻이다. 쿡 거리는 $1$ 에 가까울 때 걱정하는 것이 보통이다.

    브로이시–페이건과 자크–베라 모두 기각하지 못하고 VIF 도 $1.00$ 이다. 자료를 가정에 맞게 만들었으니 당연한 결과이며, **진단 도구가 제대로 작동한다는 확인**이기도 하다. 참값을 아는 자료로 도구를 먼저 시험해 보는 것은 좋은 습관이다.

!!! note "VIF 반복문에서 상수 열은 건너뛴다"
    `X_with_const`의 0번 열은 절편을 위한 상수이다. 여기에 `variance_inflation_factor`를 호출해도 오류는 나지 않지만 그 값에는 아무 의미가 없다. 위 코드처럼 `range(1, ...)`로 시작해 실제 설명변수만 다루어야 한다.

!!! tip "언제 statsmodels를 쓰는가"
    주된 목표가 통계적 추론일 때 `statsmodels`를 쓴다. 곧 계수에 대한 가설검정, 신뢰구간 구성, 모형 가정 진단이 목적일 때이다. 추론이 필요 없는 순수 예측 작업에는 `sklearn.linear_model.LinearRegression`이 더 간단한 인터페이스를 제공한다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
다음은 `statsmodels` 패키지로 선형회귀(linear regression) 분석을 수행한 결과이다. **TV**, **라디오**, **신문** 매체에 배정한 광고비로 **매출**을 예측한다.

```text
                            OLS Regression Results                            
==============================================================================
Dep. Variable:                  Sales   R-squared:                       0.894
Model:                            OLS   Adj. R-squared:                  0.891
Method:                 Least Squares   F-statistic:                     381.2
Date:                Mon, 11 Nov 2024   Prob (F-statistic):           5.60e-66
Time:                        02:39:45   Log-Likelihood:                -273.89
No. Observations:                 140   AIC:                             555.8
Df Residuals:                     136   BIC:                             567.5
Df Model:                           3                                         
Covariance Type:            nonrobust                                         
==============================================================================
                 coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
Intercept      3.0451      0.391      7.782      0.000       2.271       3.819
TV             0.0470      0.002     27.653      0.000       0.044       0.050
Radio          0.1797      0.011     16.665      0.000       0.158       0.201
Newspaper     -0.0030      0.007     -0.428      0.669      -0.017       0.011
==============================================================================
Omnibus:                       50.782   Durbin-Watson:                   2.089
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              131.355
Skew:                          -1.459   Prob(JB):                     3.00e-29
Kurtosis:                       6.741   Cond. No.                         457.
==============================================================================
```

**(a)** TV, 라디오, 신문 광고비를 각각 $x_1$, $x_2$, $x_3$으로, 매출을 $y$로 나타낼 때, 회귀 결과에 근거한 예측값 $\hat{y}$은 무엇인가?

**(b)** 신문 광고의 계수는 $-0.0030$이다. 이를 신문 광고가 매출을 줄인다는 뜻으로 해석할 수 있는가? $p$ 값에 근거하여 그 타당성을 논하라.

**(c)** 자크–베라(JB) 통계량 131.355와 그 $p$ 값 3.00e-29는 무엇을 뜻하는가?

</div>

??? success "풀이"

    **(a)** 매출의 예측값은

    $$
    \hat{y} = 3.0451 + 0.0470 \cdot x_1 + 0.1797 \cdot x_2 - 0.0030 \cdot x_3
    $$

    절편과 각 광고 매체의 계수를 결합하여 매출을 예측한다.

    **(b)** 신문 계수의 $p$ 값은 $0.669$로 표준 유의수준 0.05보다 훨씬 크다. 곧 계수가 0이라는 귀무가설을 기각하지 못한다. 그러므로 「신문 광고가 매출을 줄인다」고 해석할 근거는 없다. 그렇다고 「효과가 0 이다」라는 결론도 아니다 — 95% 신뢰구간 $(-0.017, 0.011)$은 0을 포함하되 작은 음의 값과 작은 양의 값을 함께 허용한다(연습문제 8 이 이 읽기를 다시 다룬다). 그리고 이것은 관찰자료이므로 계수 $-0.0030$ 자체도 TV·라디오 광고비가 같은 시장끼리 견준 매출의 차이일 뿐, 신문 광고비를 늘렸을 때의 인과효과가 아니다.

    **(c)** 자크–베라 검정은 잔차가 정규분포를 따르는지 평가한다. $p$ 값이 $3.00 \times 10^{-29}$로 극히 작으므로 귀무가설(잔차가 정규분포를 따른다)이 강하게 기각된다. 정규분포에서라면 이만큼 큰 JB 가 나오기 극히 어렵다는 뜻이며, 비정규 오차나 이상치(outlier)의 존재 같은 모형 문제를 시사할 수 있다. 실제로 왜도 $-1.459$와 첨도 $6.741$은 정규분포의 값(0과 3)에서 크게 벗어나 있어, 왼쪽 꼬리가 길고 꼬리가 두꺼운 잔차 분포임을 보여준다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
요약표의 수들은 서로 묶여 있다

연습문제 1 의 광고 회귀 출력을 쓴다.

**(a)** TV 행에서 $t = \text{coef}/\text{se}$를 확인하고, 반대로 $t$와 coef 로 se 를
역산하라(표에 찍힌 $0.002$는 반올림된 값이다).

**(b)** 각 행의 $95\%$ 신뢰구간 폭이 대략 $2 \times 1.96 \times \text{se}$임을 신문 행에서
확인하라.

**(c)** $R^2 = 0.894$, $n = 140$, $p = 3$(여기서는 절편을 뺀 설명변수의 개수)에서 수정 $R^2$를 계산해 표의 $0.891$과 맞춰라.

</div>

??? success "풀이"

    **(a)** $t = 0.0470/0.002 = 23.5$로 표의 $27.653$과 어긋난다. 표의 se 가 세 자리로
    반올림되었기 때문이다. 거꾸로 역산하면

    $$
    \text{se} = \frac{0.0470}{27.653} = 0.00170
    $$

    이고 이것이 $0.002$로 반올림된 것이다. **요약표의 수로 손계산할 때는 반올림된 열이
    아니라 유효숫자가 가장 많은 열에서 출발해야 한다.**

    **(b)** 신문 행은 se $= 0.007$이므로 $2 \times 1.96 \times 0.007 = 0.0274$이고, 표의
    구간 $(-0.017,\ 0.011)$의 폭은 $0.028$이다. 맞는다. 잔차 자유도가 $n - p - 1 = 140 - 3 - 1 = 136$이라 $t_{0.975,\,136}
    = 1.978$로 $1.96$과 거의 같다.

    **(c)**

    $$
    \bar R^2 = 1 - (1 - R^2)\frac{n-1}{n-p-1}
    = 1 - 0.106 \times \frac{139}{136} = 1 - 0.1083 = 0.8917
    $$

    로 표의 $0.891$과 셋째 자리에서 하나 다르다. $R^2 = 0.894$ 자체가 반올림된 값이기 때문이다.
    거꾸로 $\bar R^2 = 0.891$(곧 $[0.8905,\ 0.8915)$)에서 풀면 $R^2 = 1 - (1 - \bar R^2)\cdot 136/139 \in [0.8929,\ 0.8938)$ 이고, 표의 $R^2 = 0.894$ 가 뜻하는 $[0.8935,\ 0.8945)$ 와 $[0.8935,\ 0.8938)$ 에서 겹치므로 둘은 반올림 범위 안에서 맞는다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff easy" title="쉬움"></span>
식 문법이 만드는 모형

본문 3절의 식 문법 표를 쓴다. 다음 각 식이 몇 개의 계수를 추정하는지 적고(절편 포함),
설계행렬의 열이 무엇인지 쓰라. `group` 은 수준이 셋인 범주형이다.

**(a)** `y ~ x1 * x2`

**(b)** `y ~ x1 + I(x1**2) - 1`

**(c)** `y ~ C(group) + x1`

</div>

??? success "풀이"

    **(a)** `*` 는 주효과와 교호작용(interaction)을 모두 넣으므로 열이
    $[1,\ x_1,\ x_2,\ x_1x_2]$로 **계수 4 개**다. `:` 를 쓰면 교호작용만 들어간다
    (`y ~ x1 + x2 + x1:x2` 가 `y ~ x1 * x2` 와 같다).

    **(b)** `- 1` 이 절편을 빼므로 열이 $[x_1,\ x_1^2]$로 **계수 2 개**다. `I()` 가 없으면
    `x1**2` 가 식 연산자로 해석되어 $x_1$ 하나만 남는다. 절편을 뺀 것이 무엇을 바꾸는지는
    연습문제 4 와 10 에서 다룬다.

    **(c)** `C(group)` 은 기준범주 하나를 빼고 가변수(dummy variable) 둘을 만드므로 열이
    $[1,\ g_2,\ g_3,\ x_1]$로 **계수 4 개**다. 기준범주는 기본적으로 사전순 첫 번째이고,
    `C(group, Treatment("B"))` 로 바꿀 수 있다. 수준이 $G$개면 가변수는 $G-1$개다. 셋 다
    넣으면 절편과 완전공선이 되어 설계행렬의 계수(rank)가 떨어진다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
절편을 빠뜨리면 무슨 일이 생기는가

본문 1절의 그림과 같은 설정으로 직접 만든다(난수 시드가 달라 수는 본문과 조금 다르다). $y = 20 + 1.4x + \varepsilon$, $x \in [8, 14]$, $n = 80$인
자료에 절편을 넣은 모형과 빼먹은 모형을 적합해 **기울기·$R^2$·잔차합**을 견주어라.
$R^2$ 는 중심화·비중심화 두 정의로 각각 계산해 `summary` 가 찍는 값이 어느 쪽인지 밝혀라.

</div>

??? success "풀이"

    ```python
    import numpy as np
    import statsmodels.api as sm

    rng = np.random.default_rng(0)
    n = 80
    x = rng.uniform(8, 14, n)
    y = 20 + 1.4 * x + rng.normal(0, 1.5, n)

    with_c = sm.OLS(y, sm.add_constant(x)).fit()
    without = sm.OLS(y, x).fit()                      # 절편 열을 빠뜨린 경우

    print("절편 있음:  절편 %.3f  기울기 %.3f  R^2 %.3f  잔차합 %+.4f"
          % (with_c.params[0], with_c.params[1], with_c.rsquared, with_c.resid.sum()))
    print("절편 없음:  절편  ----   기울기 %.3f  R^2 %.3f  잔차합 %+.4f"
          % (without.params[0], without.rsquared, without.resid.sum()))
    print()
    # R^2 의 정의가 달라진다. 직접 두 가지로 계산해 본다.
    for name, res in (("절편 있음", with_c), ("절편 없음", without)):
        e = res.resid
        centered = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
        uncentered = 1 - e @ e / (y @ y)
        print(f"{name}:  중심화 R^2 {centered:.3f}   비중심화 R^2 {uncentered:.3f}"
              f"   (summary 가 찍는 값 {res.rsquared:.3f})")
    ```

    출력:

    ```text
    절편 있음:  절편 21.032  기울기 1.305  R^2 0.732  잔차합 -0.0000
    절편 없음:  절편  ----   기울기 3.156  R^2 0.990  잔차합 +41.7907

    절편 있음:  중심화 R^2 0.732   비중심화 R^2 0.998   (summary 가 찍는 값 0.732)
    절편 없음:  중심화 R^2 -0.777   비중심화 R^2 0.990   (summary 가 찍는 값 0.990)
    ```

    **세 가지가 한꺼번에 어긋난다.**

    1. **기울기가 $1.305 \to 3.156$으로 두 배 넘게 부풀었다.** 직선이 원점을 지나야 하므로
       자료 구간($x \in [8,14]$)에 닿으려면 가파르게 설 수밖에 없다. 참값은 $1.4$다.
    2. **$R^2$ 가 $0.732 \to 0.990$으로 올라갔다.** 적합이 나빠졌는데 지표는 좋아진다.
       마지막 두 줄이 그 까닭을 보인다. `summary` 는 절편이 있으면 중심화 $R^2$를, 없으면
       비중심화 $R^2$를 찍는다. **같은 이름으로 다른 양을 찍는 것**이라 두 모형의 $R^2$ 를
       견주는 일 자체가 성립하지 않는다. 절편 없는 모형을 중심화 정의로 재면 $-0.777$,
       곧 **평균으로 예측하는 것보다 못하다.**
    3. **잔차합이 $0$ 이 아니다.** 절편이 있으면 정규방정식의 첫 줄이 $\sum e_i = 0$을
       강제하지만, 절편을 빼면 그 식이 사라진다. $41.79$ 라는 양수가 "직선이 대체로 자료보다
       아래에 놓여 있다" 는 사실을 그대로 말해 준다.

    **잡아내는 법은 하나다.** 요약표 첫 행에 `const` 가 있는지 본다. 없는데 $R^2$ 가
    $0.99$ 처럼 수상하게 높으면 거의 틀림없다. 식 API(`smf.ols`)를 쓰면 절편이 자동으로
    들어가 이 함정이 사라진다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
로버스트 표준오차가 고치는 것

분산이 $x$ 와 함께 커지는 자료($n = 200$)를 만들어 기본 표준오차와 `cov_type='HC0'`,
`'HC3'` 를 견주고, 어느 쪽 신뢰구간이 약속한 포함률을 내는지 모의로 확인하라.

</div>

??? success "풀이"

    ```python
    import numpy as np
    import statsmodels.api as sm

    rng = np.random.default_rng(3)
    n = 200
    x = rng.uniform(0, 10, n)
    y = 1 + 0.5 * x + rng.normal(0, 0.3 + 0.5 * x)      # 분산이 x 와 함께 커진다
    X = sm.add_constant(x)
    fit = sm.OLS(y, X).fit()

    print("표준오차 세 가지")
    print(f"  기본(등분산 가정)  절편 {fit.bse[0]:.4f}   기울기 {fit.bse[1]:.4f}")
    for ct in ("HC0", "HC3"):
        r = fit.get_robustcov_results(cov_type=ct)
        print(f"  {ct}               절편 {r.bse[0]:.4f}   기울기 {r.bse[1]:.4f}")
    print()
    # 포함률을 모의로 재어 어느 쪽이 맞는지 본다
    REP = 4000
    cov_ols = cov_hc0 = cov_hc3 = 0
    for _ in range(REP):
        xx = rng.uniform(0, 10, n)
        yy = 1 + 0.5 * xx + rng.normal(0, 0.3 + 0.5 * xx)
        XX = sm.add_constant(xx)
        f = sm.OLS(yy, XX).fit()
        lo, hi = f.conf_int()[1]
        cov_ols += lo <= 0.5 <= hi
        g = f.get_robustcov_results(cov_type="HC0")
        lo, hi = g.conf_int()[1]
        cov_hc0 += lo <= 0.5 <= hi
        g = f.get_robustcov_results(cov_type="HC3")
        lo, hi = g.conf_int()[1]
        cov_hc3 += lo <= 0.5 <= hi
    print(f"기울기 95% 구간의 포함률 (R = {REP})")
    print(f"  기본 : {cov_ols / REP:.3f}")
    print(f"  HC0  : {cov_hc0 / REP:.3f}")
    print(f"  HC3  : {cov_hc3 / REP:.3f}")
    ```

    출력:

    ```text
    표준오차 세 가지
      기본(등분산 가정)  절편 0.4562   기울기 0.0795
      HC0               절편 0.2777   기울기 0.0741
      HC3               절편 0.2813   기울기 0.0751

    기울기 95% 구간의 포함률 (R = 4000)
      기본 : 0.933
      HC0  : 0.950
      HC3  : 0.954
    ```

    **방향이 한쪽으로만 가지 않는다는 점**이 먼저 눈에 띈다. 이 자료에서는 로버스트
    표준오차가 기본값보다 **작다**(절편에서 $0.456 \to 0.281$). 흔히 "이분산이면 표준오차가
    과소평가된다" 고 외우지만, 어느 쪽으로 틀릴지는 분산이 $x$ 의 어느 구간에서 커지는지와
    설계점의 배치가 함께 정한다. 여기서는 큰 분산이 $x$ 가 큰 쪽에 몰려 있어 절편의 정보가
    실제로는 더 정확하다.

    기울기는 이 자료 한 벌에서 로버스트 쪽이 조금 작게 나왔지만($0.0795$ 대 $0.0751$) 그것은 표본 하나의 변동이다.
    설계에서 직접 계산하면($x \sim U(0,10)$, $\sigma(x) = 0.3 + 0.5x$) 기울기의 참 표준편차는
    $\sqrt{E[(x-5)^2\sigma^2(x)]/(n\operatorname{Var}(x)^2)} = \sqrt{96.58/13889} \approx 0.083$ 이고, 등분산 식이 평균적으로 내는 값은
    $\sqrt{E[\sigma^2(x)]/(n\operatorname{Var}(x))} = \sqrt{9.923/1667} \approx 0.077$ 이다. 곧 기본 표준오차는 기울기에서 **평균적으로 작다.**
    그러면 기본 구간의 포함률은 $P(\lvert Z\rvert < 1.96 \times 0.077/0.083) \approx 0.93$ 이어야 한다.

    포함률이 판정을 내린다. 기본 구간은 $0.933$으로 명목 $0.95$에 못 미치고(위에서 셈한 $0.93$ 과 맞는다), HC0 구간은 $0.950$,
    [HC3](../../glossary.md#hc3) 구간은 $0.954$로 둘 다 맞는다. **HC3 가 유한표본 보정을 넣은 판본**이라
    HC0 보다 약간 넓고, $n = 200$ 에서는 그 차이가 포함률 $0.004$ 에 그치지만(모의 표준오차 $\sqrt{0.95 \times 0.05/4000} \approx 0.003$ 과 같은 크기다) 표본이
    작을수록 그 차이가 중요해진다.

    실무 권고는 간단하다. **이분산이 의심되면 `cov_type='HC3'` 을 기본으로 쓴다.**
    등분산이 참이어도 손해가 거의 없고(표준오차가 조금 커질 뿐), 깨졌을 때 얻는 것이 크다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
`results` 객체 안의 항등식

본문 보기 3 이 꺼낸 속성들 사이에는 정확한 관계식이 있다. 다음을 식으로 적어라.

**(a)** `tvalues` 와 `params`, `bse`

**(b)** `conf_int()` 와 `params`, `bse`

**(c)** `rsquared_adj` 와 `rsquared`, `nobs`, `df_model`

**(d)** 절편이 있는 모형에서 `resid` 와 설계행렬이 만족하는 두 등식

</div>

??? success "풀이"

    **(a)** $t_j = \hat\beta_j / \text{se}(\hat\beta_j)$. 곧
    `tvalues == params / bse` 다.

    **(b)** $\hat\beta_j \pm t_{1-\alpha/2,\,\nu}\,\text{se}(\hat\beta_j)$이고
    $\nu = n - p - 1$ = `df_resid` 다. 여기서 $p$ 는 절편을 뺀 설명변수의 개수(`df_model`)로,
    보기 1 의 $p$(절편 포함)보다 하나 작다. 곧

    ```text
    conf_int()[j] == params[j] ± t.ppf(0.975, df_resid) * bse[j]
    ```

    **(c)** $\bar R^2 = 1 - (1-R^2)\dfrac{n-1}{n-p-1}$이고 $p$ = `df_model`,
    $n$ = `nobs` 다.

    **(d)** 정규방정식 $X^\top e = 0$ 의 두 줄이다.

    $$
    \sum_i e_i = 0 \quad (\text{절편 열}), \qquad \sum_i x_{ij} e_i = 0 \quad (\text{각 설명변수 열})
    $$

    첫 식이 **절편이 있을 때만** 성립한다는 것이 연습문제 4 의 잔차합 $41.79$ 가 말한
    바다. 두 식을 합치면 $\hat y = X\hat\beta$ 이므로 $\sum_i \hat y_i e_i = 0$ 이고 $\bar e = 0$ 이어서
    $\operatorname{Corr}(e, \hat y) = 0$ 도 따라 나온다. 그래서 잔차를 적합값에 대해 그린 그림에는
    **직선 추세가 생길 수 없고**, 거기서 보이는 휘어짐이나 깔때기 모양은 **모형의 결함**을
    가리킨다는 진단 원칙이 여기서 나온다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
조건수와 다중공선성

연습문제 1 의 출력에서 `Cond. No.` 가 $457$ 이다.

**(a)** 조건수가 무엇의 비인지 적어라.

**(b)** 조건수가 큰 것이 반드시 다중공선성을 뜻하지는 않는다. 다른 흔한 원인 하나를 들고,
그 경우의 처방을 적어라.

**(c)** VIF 와 조건수는 무엇이 다른가? 어느 쪽이 "어느 변수가 문제인지" 를 말해 주는가?

</div>

??? success "풀이"

    **(a)** 설계행렬 $X$ 의 **최대 특잇값과 최소 특잇값의 비** $\sigma_{\max}/\sigma_{\min}$
    이다. $X^\top X$ 의 고윳값으로 쓰면 그 비의 제곱근이다. 이 값이 크면 $X^\top X$ 를
    뒤집는 계산이 수치적으로 불안정해진다. 계수의 분산까지 커지는지는 원인에 달렸다 —
    공선성이면 커지지만, 설명변수의 평균이 $0$ 에서 먼 탓이면 상수를 더하든 빼든 기울기의
    분산은 그대로다((b)와 이 쪽의 「아무도 읽지 않는 각주 두 줄」 상자).

    **(b)** **변수들의 척도가 크게 다를 때**도 조건수가 커진다. TV 광고비가 수백 단위이고
    다른 변수가 $0$–$1$ 이면 그것만으로 조건수가 수백이 된다. 처방은 **중심화와 표준화**다.
    `statsmodels` 는 절편 열(모두 $1$)을 포함해 조건수를 재므로, 설명변수의 평균이 $0$ 에서
    멀면 그 자체로 값이 부풀려진다. 실제로 광고 자료의 $457$ 은 공선성보다 척도 차이의
    기여가 크다. 광고 자료 $200$ 개 전체로 재면 원래 단위에서 $454$ 인 조건수가, 세 변수를
    표준화하면 $1.46$ 으로 떨어진다(`np.linalg.cond` 로 절편 열을 붙여 잰 값이다).

    ```python
    import numpy as np
    import pandas as pd

    adv = pd.read_csv("https://www.statlearning.com/s/Advertising.csv", index_col=0)
    Xa = adv[["TV", "radio", "newspaper"]].to_numpy()
    ones = np.ones((len(Xa), 1))
    Za = (Xa - Xa.mean(axis=0)) / Xa.std(axis=0)
    print(f"n = {len(Xa)}")
    print(f"원래 단위의 조건수 = {np.linalg.cond(np.hstack([ones, Xa])):.2f}")
    print(f"표준화한 뒤의 조건수 = {np.linalg.cond(np.hstack([ones, Za])):.2f}")
    ```

    출력:

    ```
    n = 200
    원래 단위의 조건수 = 454.37
    표준화한 뒤의 조건수 = 1.46
    ```

    **(c)** VIF 는 **변수마다** 하나씩 나오는 양으로, $j$ 번째 변수를 나머지로 회귀했을 때의
    $R_j^2$ 로 $1/(1-R_j^2)$ 다. 조건수는 **설계행렬 전체**에 하나뿐인 요약값이다. 그래서
    "어느 변수가 문제인가" 를 말해 주는 것은 **VIF** 이고, 조건수는 "어딘가 문제가 있다" 까지만
    말한다. 둘을 함께 보되 진단은 VIF 로, 수치적 경고는 조건수로 읽는 것이 보통이다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
쓸모없는 변수의 $p$ 값은 어떻게 흩어지는가

연습문제 1 의 신문 계수는 $p = 0.669$ 였다. 결과와 아무 관계가 없는 변수를 넣으면 그 $p$ 값이
어떤 분포를 따르는지 모의로 확인하고, $0.669$ 라는 값이 특별한지 판단하라.

</div>

??? success "풀이"

    ```python
    import numpy as np
    import statsmodels.api as sm
    from scipy import stats

    rng = np.random.default_rng(7)
    n, REP = 140, 5000
    p = np.empty(REP)
    for i in range(REP):
        x1 = rng.normal(size=n)
        x3 = rng.normal(size=n)                 # 결과와 아무 관계가 없는 변수
        y = 3 + 0.5 * x1 + rng.normal(size=n)
        X = sm.add_constant(np.c_[x1, x3])
        p[i] = sm.OLS(y, X).fit().pvalues[2]    # 쓸모없는 변수의 p 값

    print(f"쓸모없는 변수의 p 값 (R = {REP})")
    for a in (0.05, 0.10, 0.50, 0.90):
        print(f"  P(p <= {a:.2f}) = {np.mean(p <= a):.4f}")
    print(f"  평균 {p.mean():.4f}   콜모고로프-스미르노프 대 균등: "
          f"p = {stats.kstest(p, 'uniform').pvalue:.3f}")
    print(f"  0.669 보다 큰 비율 = {np.mean(p > 0.669):.4f}")
    ```

    출력:

    ```text
    쓸모없는 변수의 p 값 (R = 5000)
      P(p <= 0.05) = 0.0534
      P(p <= 0.10) = 0.1020
      P(p <= 0.50) = 0.4866
      P(p <= 0.90) = 0.9046
      평균 0.5035   콜모고로프-스미르노프 대 균등: p = 0.248
      0.669 보다 큰 비율 = 0.3394
    ```

    **귀무가설이 참이고 모형의 가정이 맞으면 $p$ 값은 $[0,1]$ 위의 균등분포(uniform distribution)를 따른다.** $P(p \le a) = a$ 가 네
    지점에서 모두 맞고, 콜모고로프–스미르노프 검정도 균등과 다르다고 하지 못한다($p = 0.248$).

    그러므로 $0.669$ 라는 값은 **전혀 특별하지 않다.** 쓸모없는 변수의 $p$ 값이 그보다 큰
    경우가 $34\%$ 다. "$p = 0.669$ 이므로 신문 광고는 효과가 없다" 가 아니라 **"이 자료로는
    신문 계수가 $0$ 인지 아닌지 가릴 수 없다"** 가 정확한 읽기다. 자료가 말해 주는 것은 연습문제 1 의
    신뢰구간 $(-0.017,\ 0.011)$ 이 허용하는 범위까지다.

    덤으로 얻는 것이 있다. 쓸모없는 변수라도 $5\%$ 의 확률로 $p < 0.05$ 가 나온다
    ($0.0534$). 변수를 $20$ 개 넣으면 그 중 하나쯤은 "유의" 하게 나오는 것이 정상이며,
    이것이 변수 선택에서 다중비교(multiple comparisons) 보정이 필요한 까닭이다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff hard" title="어려움"></span>
요약표 아래 패널의 세 진단이 서로 다른 것을 본다

연습문제 1 의 출력에서 Omnibus $= 50.78$($p < 0.001$), 더빈–왓슨 $= 2.089$,
자크–베라 $= 131.4$($p = 3 \times 10^{-29}$), 왜도 $-1.459$, 첨도 $6.741$ 이다.

**(a)** JB 통계량을 왜도와 첨도로 직접 계산해 $131.4$ 와 맞춰라
($\text{JB} = \frac n6\bigl(S^2 + \frac{(K-3)^2}{4}\bigr)$, $S$ 는 왜도, $K - 3$ 은 초과첨도 — 보기 4 의 식이다).

**(b)** Omnibus 와 JB 가 같은 가설을 검정하는데 값이 다른 까닭을 적어라.

**(c)** 더빈–왓슨이 $2.089$ 로 깨끗한데 정규성 검정은 강하게 기각한다. 이 조합이
가리키는 모형 문제는 무엇이며, 14장의 틀로 보면 실질적으로 심각한가?

</div>

??? success "풀이"

    **(a)** 초과첨도는 $6.741 - 3 = 3.741$ 이므로

    $$
    \text{JB} = \frac{140}{6}\left(1.459^2 + \frac{3.741^2}{4}\right)
    = 23.333\,(2.129 + 3.499) = 23.333 \times 5.628 = 131.3
    $$

    로 표의 $131.355$ 와 맞는다. **왜도의 기여가 $2.13$, 첨도의 기여가 $3.50$** 으로 둘 다
    크다.

    **(b)** 둘 다 "잔차가 정규인가" 를 묻지만 통계량의 구성이 다르다. JB 는 왜도와 초과첨도를
    위 식으로 결합한 적률 기반 검정이고, Omnibus(다고스티노–피어슨)는 왜도와 첨도를 각각
    **정규화 변환**한 뒤 제곱합(sum of squares)을 만든다. 그 변환이 소표본에서 분포를 더 잘 맞추므로 두 값이
    일치하지 않는다. 자유도는 둘 다 $2$ 이고, 큰 표본에서는 가까워진다.

    **(c)** 더빈–왓슨이 $2$ 근처라는 것은 **이웃한 잔차 사이에 1차 자기상관의 증거가 없다**는
    뜻이므로(행의 순서가 뜻을 가질 때의 이야기다) 시간 구조의 문제로 볼 근거는 없다. 남는 후보는 **왜도와 두꺼운 꼬리**, 곧 이상치나 설정 오류(빠진
    비선형 항, 빠진 변수)다. 왜도가 $S = -1.46$ 으로 왼쪽 꼬리가 길므로 아래쪽에 멀리 떨어진
    관측이 몇 개 있을 가능성이 크다.

    **실질적 심각성은 목적이 정한다.** $n = 140$ 이고 목적이 계수의 신뢰구간이라면
    중심극한정리(central limit theorem)가 상당 부분 돌봐 준다. 다만 왜도 $\lvert S\rvert = 1.46$ 은 14.5절 [민감도와 실질적 유의성](../../ch14/limitations/sensitivity_practical.md)의 4단계 틀에서 "더
    살펴볼 필요가 있다"(왜도의 절댓값 $> 1$) 구간이지만, $\lvert S\rvert/\sqrt n = 1.46/11.8 = 0.12$ 로
    그 쪽이 「1차 오차가 작다」고 보는 대략 $0.2$ 보다 아래다. 계수의 신뢰구간에는 큰 걱정이 없다는 뜻이다. 예측구간(prediction interval)을 쓸 계획이라면 이야기가 달라진다. **예측구간은 평균이 아니라 개별 관측의
    분포를 쓰므로 중심극한정리의 보호를 받지 못한다.** 잔차의 비정규성이 그대로 들어온다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
절편 없는 모형의 $R^2$ 를 식으로

연습문제 4 에서 `summary` 가 절편 유무에 따라 다른 $R^2$ 를 찍는 것을 보았다.

**(a)** 중심화 $R^2$ 가 $[0,1]$ 에 들려면 어떤 조건이 필요한지 보이고, 절편이 없으면 그 조건이
깨지는 까닭을 적어라.

**(b)** 연습문제 4 에서 중심화 $R^2$ 가 $-0.777$ 이었다. 이 값을 "평균 모형과의 비교" 로
해석하라.

**(c)** 절편 없는 모형이 **정당한** 상황을 하나 들고, 그 경우 어떤 지표를 보고해야 하는지
적어라.

</div>

??? success "풀이"

    **(a)** 중심화 $R^2 = 1 - \text{SSE}/\text{SST}$ 이고 $\text{SST} = \sum(y_i - \bar y)^2$
    다. $R^2 \ge 0$ 이려면 $\text{SSE} \le \text{SST}$, 곧 **모형이 적어도 $\bar y$ 로
    예측하는 것만큼은 해야** 한다. 절편이 있으면 이것이 자동으로 보장된다. 상수 모형
    $\hat y = \bar y$ 가 모형공간 안에 들어 있어 최소제곱해가 그보다 나쁠 수 없기 때문이다.
    절편을 빼면 상수 모형이 선택지에서 사라지므로 이 보장이 깨진다.

    **(b)** $R^2 = -0.777$ 은 $\text{SSE} = 1.777\,\text{SST}$ 라는 뜻이다. 곧 **$x$ 를
    쓴 이 직선이 "무조건 $\bar y$ 라고 답하기" 보다 제곱오차를 $78\%$ 더 낸다.** 설명변수에
    실제 정보가 있는데도 그렇다. 원점을 지나라는 제약 하나가 그만큼 비싼 것이다.

    **(c)** 물리적으로 $x = 0$ 이면 $y = 0$ 이어야 하는 경우가 있다. 예컨대 **원점을 지나는
    교정곡선**(농도 $0$ 이면 신호 $0$)이나, 지출이 $0$ 이면 반응도 $0$ 인 모형이다.

    그 경우 보고할 것은 $R^2$ 가 아니다. $R^2$ 는 정의가 달라져 다른 모형과 견줄 수 없으므로,
    **잔차 표준오차([RMSE](../../glossary.md#rmse))와 예측오차**를 쓰는 것이 낫다. 굳이 비율 지표가 필요하면 중심화
    정의로 직접 계산해 함께 적되, 그것이 음수가 될 수 있다는 사실도 밝힌다. 그리고 제약이
    정말 필요한지 **절편을 넣은 모형을 함께 적합해 절편이 $0$ 과 다른지 검정**해 보는 것이
    언제나 먼저다.

---

<div class="drillbox" markdown>

**연습문제 11.** <span class="diff easy" title="쉬움"></span>
출력의 빈칸을 채우고 읽기

매장 $30$ 곳의 매출 `Sales`($Y$)를 두 광고비 `Online`($X_1$, 온라인)과 `Flyer`($X_2$, 전단)에
회귀시켰다. 자료는 연습을 위해 꾸며 낸 것이고, 다섯 자리를 지웠다.

```text
                            OLS Regression Results
==============================================================================
Dep. Variable:                  Sales   R-squared:                       0.730
Model:                            OLS   Adj. R-squared:                  0.710
Method:                 Least Squares   F-statistic:                     36.50
No. Observations:                  30   Prob (F-statistic):           2.11e-08
Df Residuals:                     (c)   AIC:                             157.1
Df Model:                           2   BIC:                             161.3
==============================================================================
                 coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
Intercept     12.0000      3.000      4.000      0.000       5.845      18.155
Online         0.5000      0.100        (a)      0.000       0.295       0.705
Flyer          0.9000      0.500        (b)      0.083         (d)         (e)
==============================================================================
Omnibus:                        2.630   Durbin-Watson:                   2.193
Prob(Omnibus):                  0.269   Jarque-Bera (JB):                1.665
Skew:                           0.569   Prob(JB):                        0.435
Kurtosis:                       3.191   Cond. No.                         197.
==============================================================================
```

**(1)** (a)–(e)를 채워라. $t_{0.975,\,27} = 2.052$ 를 써도 좋다.

**(2)** 최소제곱 추정량이 만족하는 정규방정식(normal equations)을 쓰고, 그 해가 출력의 어디에
있는지 짚어라. 정규방정식에서 잔차의 합이 $0$ 임을 보여라.

**(3)** 이 출력으로 잔차의 정규성에 대해 무엇을 말할 수 있는가? `Prob(JB)` 는 어떤 분포에서
나온 수인가?

</div>

??? success "풀이"
    **(1)** $t$ 는 계수를 표준오차로 나눈 값이다. 잔차 자유도는 관측 수에서 계수의 수(절편 포함 $3$)를 뺀다.

    - (a) $0.5000/0.100 = 5.000$, (b) $0.9000/0.500 = 1.800$, (c) $30 - 3 = 27$
    - (d), (e) $0.9 \pm 2.052 \times 0.5 = 0.9 \pm 1.026$ 이므로 $-0.126$ 과 $1.926$

    `Flyer` 의 구간이 $0$ 을 담는 것과 $p = 0.083 > 0.05$ 는 같은 말이다. $n = 30$ 에서 $2.052$ 대신
    $1.96$ 을 쓰면 $(-0.080,\ 1.880)$ 이 되어 표와 어긋난다. 연습문제 2 (b)처럼 $1.96$ 으로 어림해도
    되는 것은 자유도가 클 때다.

    `Flyer` 의 계수가 `Online` 보다 큰데 유의하지 않다는 점도 보아 두자. $t$ 는 계수의 크기가 아니라
    **표준오차에 견준** 크기를 잰다.

    **(2)** 잔차를 $e_i = y_i - \hat\beta_0 - \hat\beta_1 x_{i1} - \hat\beta_2 x_{i2}$ 라 하고 잔차제곱합을 세
    계수로 각각 미분해 $0$ 으로 두면

    $$
    \sum_i e_i = 0, \qquad \sum_i x_{i1} e_i = 0, \qquad \sum_i x_{i2} e_i = 0
    $$

    이다. 행렬로 적으면 $\mathbf X^\top\mathbf X\hat{\boldsymbol\beta} = \mathbf X^\top\mathbf y$ 다. 그 해가
    `coef` 열, 곧 $\hat\beta_0 = 12$, $\hat\beta_1 = 0.5$, $\hat\beta_2 = 0.9$ 다.

    잔차의 합이 $0$ 이라는 것은 첫째 식 그 자체다. 절편으로 미분한 식이므로 **절편이 모형에 있을 때만**
    성립한다(연습문제 4 가 절편을 빠뜨린 경우를 본다).

    **(3)** 왜도 $0.569$ 와 첨도 $3.191$ 을 정규분포의 값 $0$, $3$ 과 견주면 오른쪽 꼬리가 조금 길고 첨도는
    거의 같다. 두 검정의 p 값이 $0.269$ 와 $0.435$ 로 모두 $0.05$ 보다 크므로 정규성을 **기각하지 못한다.**
    정규라는 증거를 얻은 것은 아니다. 관측이 $30$ 개뿐이라 이 검정들의 검정력이 낮다.

    `Prob(JB)` 는 자유도 $2$ 인 카이제곱분포(chi-squared distribution) $\chi^2_2$ 의 오른쪽 꼬리 확률이다. JB 가 왜도의 몫과 첨도의 몫
    둘을 더한 것이고, 정규성 아래에서 표본이 크면 두 몫이 서로 독립인 표준정규의 제곱에 가까워지기
    때문이다. 자유도 $2$ 에서는 꼬리 확률이 $e^{-JB/2}$ 로 닫히므로 손으로 확인할 수 있다.

    $$
    e^{-1.665/2} = e^{-0.8325} = 0.435
    $$

    이 분포는 표본이 클 때의 근사이므로 $n = 30$ 에서 $0.435$ 의 뒷자리까지 믿을 것은 아니다.

---

## 정리하며

**무엇을 잘못했는가?** 절편을 넣지 않았다. `statsmodels` 에 자료를 그대로 넣으면 절편이 없는 모형, 곧 원점을 반드시 지나는 직선을 맞춘다. `sm.add_constant` 로 $1$ 로 채운 열을 붙이자 기울기가 $1.445$ 로 돌아왔다. 식으로 적는 방법(`smf.ols('y ~ x', …)`)을 쓰면 절편이 저절로 들어가 이런 실수가 없다. 표를 받으면 먼저 절편(`const` 나 `Intercept`) 줄이 있는지부터 본다.

`statsmodels` 는 **추론**을 위한 도구다.

- **요약표가 핵심 산출물이다.** 계수·표준오차·$t$·$p$ 값·신뢰구간이 한 번에 나오며, 이 쪽에서 손으로 계산한 것들이 그대로 들어 있다.
- **절편을 직접 넣어야 한다.** `sm.add_constant()` 를 빠뜨리면 절편 없는 모형이 적합되며, **$R^2$ 의 정의까지 달라진다.** 가장 흔한 실수다.
- **식 인터페이스가 편하다.** `ols("y ~ x1 + C(g)", data)` 는 절편을 자동으로 넣고 범주형을 가변수로 바꿔 준다.
- **진단이 함께 제공된다.** 잔차, 영향 측도, 이분산 검정, 로버스트 표준오차(`cov_type='HC3'`)까지 모형 객체에서 바로 얻는다.
- **1장 [예측 대 추론](../../ch01/modern/prediction_vs_inference.md)의 구분이 도구 선택으로 나타난다.** 계수를 해석할 생각이면 이쪽이다.

다음 절 **[sklearn](sklearn.md)** 으로 넘어간다.
