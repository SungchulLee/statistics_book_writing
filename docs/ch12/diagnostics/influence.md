# 영향점과 지렛값

## 1. 이상치와 영향점 찾아내기

<div class="leadbox" markdown>

**들어가는 이야기** — 네 점을 빼고 다시 돌리고 싶다

관측 $100$ 개에 직선을 맞추었다. 산점도(scatter plot)를 보니 네 점이 멀리 떨어져 있다. 이 점들을 빼고 다시 돌리면 결과가 훨씬 깔끔해질 것 같다.

**이 네 점은 결과를 얼마나 바꾸고 있는가? 그리고 빼도 되는가?** 눈에 띈다고 해서 꼭 결과를 크게 바꾸는 것은 아니다. 1절에서 멀리 떨어진 점과 결과를 바꾸는 점을 구별하고, 2절에서 점 하나를 뺐을 때 결과가 움직이는 정도를 재는 쿡 거리를 만든다. 보기 1에서 들어가는 이야기의 네 점을 직접 넣고 빼 본다.

<figure markdown>
![두 칸짜리 그림. 왼쪽은 이상치 넷을 심은 뒤 네 가지 값이 얼마나 변했는지를 막대로 그린 것으로, 기울기는 1.2 퍼센트만 움직이는데 잔차의 표준편차와 구간의 반폭은 53.4 퍼센트 커진다. 오른쪽은 관측 백 개의 쿡 거리 막대로, 심은 넷만 기준 0.04 위로 올라오고 다섯째로 큰 값은 0.0355 로 기준 아래다](./img/precision_not_coefficient.png){ width="980" }
  <figcaption markdown>**왼쪽.** 위아래로 짝을 맞춰 심었으므로 기울기는 $+1.2\%$ 만 움직인다. 그런데 잔차의 표준편차와 기울기 구간의 반폭은 **둘 다 $+53.4\%$** 다 — 같은 수인 것이 우연이 아니라, 반폭이 $t^*\hat\sigma/\sqrt{S_{xx}}$ 라 $\hat\sigma$ 에 그대로 비례하기 때문이다. **오른쪽.** 어느 관측이 적합을 쥐고 있는지는 **다시 적합하지 않고** 쿡 거리(Cook's distance)로 잰다. 심은 넷만 $4/n = 0.04$ 위로 올라오고 다섯째로 큰 값은 $0.0355$ 로 기준 아래다 — 넷을 정확히 집어낸 것이다.</figcaption>
</figure>

</div>

이상치(outlier)와 영향점은 회귀 결과에 큰 영향을 줄 수 있다. 이들을 이해하는 일은 모형을 다듬는 데 필수적이다.

- **이상치**는 잔차가 유난히 큰 관측값으로, 모형의 예측에서 크게 벗어난다. 자료 기록 오류일 수도 있고 모형이 담지 못한 특수한 조건 때문일 수도 있다.
- **영향점**은 적합된 회귀모형에 지나치게 큰 영향을 주는 관측값이다. 이 점을 빼면 추정된 계수가 크게 달라진다.

---

## 2. 쿡 거리

**쿡 거리**는 잔차(예측값이 실제값에서 얼마나 떨어져 있는가)와 지렛값(leverage) $h_{ii}$ 를 결합하여 각 관측값이 회귀에 미치는 전반적 영향을 측정한다. 지렛값은 모자행렬(hat matrix) $H = X(X^\top X)^{-1}X^\top$ 의 $i$ 번째 대각원소 $h_{ii} = \mathbf x_i^\top (X^\top X)^{-1}\mathbf x_i$ 로, 관측 $i$ 의 설명변수(explanatory variable) 값이 설명변수들의 중심에서 얼마나 떨어져 있는가를 잰다. $\hat{\mathbf y} = H\mathbf y$ 이므로 $h_{ii}$ 는 $y_i$ 가 자기 적합값 $\hat y_i$ 에 주는 몫이고, $0 \le h_{ii} \le 1$, $\sum_i h_{ii} = \operatorname{tr}(H) = p$ 다. 여기서 $p$ 는 $X$ 의 열의 수, 곧 절편(intercept)을 포함한 모수의 개수다.

<div class="defn" markdown>

### 정의 1. 쿡 거리 { .dfn }

각 관측값 $i$에 대해 쿡 거리(Cook's distance) $D_i$는

$$
D_i = \frac{\sum_{j=1}^n (\hat{y}_{j} - \hat{y}_{j(i)})^2}{p \cdot s^2}
$$

이다. 여기서

- $\hat{y}_j$는 모든 자료를 써서 얻은 $j$번째 관측값의 예측값,
- $\hat{y}_{j(i)}$는 $i$번째 관측값을 뺀 뒤 얻은 $j$번째 관측값의 예측값,
- $p$는 절편을 포함한 추정 모수의 개수,
- $s^2$은 모형의 평균제곱오차(mean squared error)이다.

</div>

!!! note "이 쪽의 $p$ 표기"
    이 절에서 $p$는 **절편을 포함한 모수의 개수**이다. 단순선형회귀에서는 $p = 2$(기울기 하나 + 절편)이다. 설명변수의 개수만 셀 때와 혼동하지 않도록 주의하라.

### s 제곱의 계산

잔차분산은 분모로 $n - p$를 써서 계산한다.

$$
s^2 = \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{n - p}
$$

이는 모수 $p$개를 추정하면서 잃은 자유도를 반영한다. 단순선형회귀($p = 2$)에서는 $n - 2$가 된다. 다중회귀에서는 추정한 모든 모수를 포함한 $p$를 써서 $n - p$를 쓴다.

### 큰 잔차와 큰 지렛값이 함께 있을 때

정의 1 은 관측을 하나씩 빼고 $n$ 번 다시 적합하라는 꼴이지만, 실제로는 한 번의 적합에서 나온 잔차 $e_i$ 와 지렛값만으로 계산된다. 내부 스튜던트화 잔차를 $r_i = e_i/\big(s\sqrt{1-h_{ii}}\big)$ 라 하면

$$
D_i = \frac{r_i^2}{p}\cdot\frac{h_{ii}}{1-h_{ii}}
$$

이다(유도는 연습문제 9). 곧 쿡 거리가 크다는 것은 그 관측값이 큰 잔차와 큰 지렛값을 함께 갖고 있어 적합값에 강한 영향을 준다는 뜻이다. 흔히 쓰는 기준은 다음과 같다.

- **$D_i > 4/n$**: 표본크기로 조정한 흔한 경험칙이다. $n$이 커지면 한 관측의 지렛값과 쿡 거리 자체가 대략 $1/n$ 비율로 작아지므로, 기준도 그에 맞춰 작아지게 한 것이다. 지렛값이 평균인 점이라면 잔차의 말로 옮겨 $n$과 거의 무관하게 「$\lvert r_i \rvert > 2$ 쯤」이 된다(연습문제 7).
- **$D_i > 1.0$**: 일부 문헌에서 쓰는 더 단순한 고정 기준이다. 정의 1 의 분자는 $(\hat{\boldsymbol\beta}_{(i)}-\hat{\boldsymbol\beta})^\top X^\top X(\hat{\boldsymbol\beta}_{(i)}-\hat{\boldsymbol\beta})$ 와 같으므로, $D_i$ 를 $F_{p,\,n-p}$ 분포의 분위수(quantile)와 견주면 $\hat{\boldsymbol\beta}_{(i)}$ 가 $\hat{\boldsymbol\beta}$ 둘레의 몇 퍼센트 신뢰타원체 경계에 놓이는지가 된다. $F_{p,\,n-p}$ 의 중앙값은 $p$ 가 크면 $1$ 에 가깝고 $p$ 가 작으면 그보다 조금 작으므로($F_{2,\,98}$ 에서 $49\,(2^{1/49}-1) = 0.698$) $D_i > 1$ 은 「한 점을 빼면 추정값이 $50\%$ 신뢰타원체 밖으로 밀려난다」는 뜻에 가깝다(그래서 그 중앙값 자체를 기준으로 쓰기도 한다).
- **시각적 점검**: 쿡 거리 값을 그려 뚜렷이 튀는 관측값을 찾는다.

$4/n$ 기준은 실용적인 출발점으로 널리 쓰인다. 자료 크기에 따라 이상치 민감도를 조정해 주지만, 시각적 점검과 분야 지식으로 보완해야 한다.

### 구현: 쿡 거리로 이상치 제거하기

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 이상치를 넣고 뺀 회귀 비교. 깨끗한 선형 자료에 $y$값만 $+80, -80, +60, -60$으로 넷을 흔들어 심는다.

**(1)** 관측 $i$의 $y$를 $\delta_i$만큼 바꾸면 단순회귀(simple linear regression)의 계수가 **정확히**

$$
\Delta\hat\beta_1 = \sum_i c_i \delta_i\ \ \Big(c_i = \tfrac{x_i-\bar x}{S_{xx}}\Big),
\qquad
\Delta\hat\beta_0 = \bar\delta - \bar x\,\Delta\hat\beta_1
$$

만큼 움직임을 보이시오. 교란을 **위아래로 짝지어** 넣으면 기울기가 거의 움직이지 않는 까닭도 밝히시오.

**(2)** 공식을 확인하고, 쿡 거리가 심은 넷을 정확히 집어내는지, 그것을 빼면 무엇이 회복되는지 보시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** [OLS](../../glossary.md#ols) 추정량 $\hat{\boldsymbol\beta} = (X^\top X)^{-1}X^\top \mathbf y$는 $\mathbf y$의 **선형함수**다. 그러므로 $\mathbf y \to \mathbf y + \boldsymbol\delta$로 바꾸면

    $$
    \Delta\hat{\boldsymbol\beta} = (X^\top X)^{-1}X^\top \boldsymbol\delta
    $$

    로 변화량이 정확히 적힌다. 자료의 나머지 부분은 전혀 들어오지 않는다. 단순회귀에서 이것을 성분으로 풀어쓰면 [12.6절 보기 6](../assumptions/checking_normality.md)에서 본 $\hat\beta_1 = \sum_i c_i y_i$에서

    $$
    \Delta\hat\beta_1 = \sum_i c_i \delta_i,
    \qquad
    \Delta\hat\beta_0 = \overline{(y+\delta)} - (\hat\beta_1 + \Delta\hat\beta_1)\bar x - (\bar y - \hat\beta_1 \bar x) = \bar\delta - \bar x\,\Delta\hat\beta_1
    $$

    이다.

    **짝지어 넣으면 왜 기울기가 덜 움직이는가.** 크기가 같고 부호가 반대인 두 교란 $+a$(관측 $j$)와 $-a$(관측 $k$)를 생각하자. 그 몫은

    $$
    a\,c_j - a\,c_k = \frac{a\big[(x_j - \bar x) - (x_k - \bar x)\big]}{S_{xx}} = \frac{a\,(x_j - x_k)}{S_{xx}}
    $$

    로 **$\bar x$가 사라지고 두 $x$의 차이만 남는다.** 두 점의 $x$가 가까우면 기여가 거의 0이다. 절편 쪽에서는 $\bar\delta = 0$이 되어 더욱 그렇다.

    **그렇다고 해가 없는 것은 아니다.** 계수는 멀쩡해도 잔차제곱합은 반드시 커지고, 그러면 $\hat\sigma$가 부풀어 모든 표준오차와 구간이 함께 부푼다. **"기울기가 안 움직였으니 괜찮다"가 아니라 "추정의 정밀도를 잃었다"로 읽어야 한다.**

    ```python
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_regression

    # 깨끗한 선형 자료를 먼저 만든다.
    np.random.seed(0)
    X, y = make_regression(n_samples=100, n_features=1, noise=10)
    data = pd.DataFrame({'X': X.flatten(), 'y': y})

    # 여기에 이상치 넷을 일부러 심는다. 위아래로 짝을 맞춰 넣었으므로
    # 기울기보다는 잔차의 산포가 크게 흔들린다.
    data.loc[95, 'y'] += 80
    data.loc[96, 'y'] -= 80
    data.loc[97, 'y'] += 60
    data.loc[98, 'y'] -= 60

    # 이상치가 든 채로 적합한다.
    X_with_const = sm.add_constant(data['X'])
    model = sm.OLS(data['y'], X_with_const).fit()

    # 쿡 거리는 그 관측값 하나를 뺐을 때 적합값 전체가 얼마나 움직이는지를
    # 잰다. 잔차가 크다고 다 영향점인 것은 아니다 — 지렛값도 함께 커야 한다.
    influence = model.get_influence()
    cooks_d, _ = influence.cooks_distance

    # 4/n 은 널리 쓰이는 경험칙일 뿐 검정이 아니다.
    n = len(data)
    threshold = 4 / n
    outliers = np.where(cooks_d > threshold)[0]

    # 이상치가 있을 때와 없을 때를 나란히 그린다
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 윗줄: 이상치가 든 자료. 회귀선과 잔차 그림을 나란히 본다.
    axes[0, 0].scatter(data['X'], data['y'], alpha=0.7, label='Data Points')
    axes[0, 0].plot(data['X'], model.fittedvalues, color='orange', label='Regression Line')
    axes[0, 0].set_title('Regression Plot (With Outliers)')
    axes[0, 0].set_xlabel('Predictor (X)')
    axes[0, 0].set_ylabel('Response (y)')
    axes[0, 0].legend()

    axes[0, 1].scatter(model.fittedvalues, model.resid, alpha=0.7)
    axes[0, 1].axhline(0, color='red', linestyle='--')
    axes[0, 1].set_title('Residual Plot (With Outliers)')
    axes[0, 1].set_xlabel('Fitted Values')
    axes[0, 1].set_ylabel('Residuals')

    # 아랫줄: 기준을 넘은 관측값을 뺀 뒤 다시 적합한 결과다.
    # 두 줄을 견주는 것이 이 그림의 목적이지, 이상치를 지우라는 뜻이 아니다.
    # 지울지 말지는 그 값이 왜 생겼는지를 알아본 뒤에 정할 일이다.
    data_no_outliers = data.drop(index=outliers)
    X_with_const_no_outliers = sm.add_constant(data_no_outliers['X'])
    model_no_outliers = sm.OLS(data_no_outliers['y'], X_with_const_no_outliers).fit()

    axes[1, 0].scatter(data_no_outliers['X'], data_no_outliers['y'], alpha=0.7, label='Data Points')
    axes[1, 0].plot(data_no_outliers['X'], model_no_outliers.fittedvalues, color='orange', label='Regression Line')
    axes[1, 0].set_title('Regression Plot (Without Outliers)')
    axes[1, 0].set_xlabel('Predictor (X)')
    axes[1, 0].set_ylabel('Response (y)')
    axes[1, 0].legend()

    axes[1, 1].scatter(model_no_outliers.fittedvalues, model_no_outliers.resid, alpha=0.7)
    axes[1, 1].axhline(0, color='red', linestyle='--')
    axes[1, 1].set_title('Residual Plot (Without Outliers)')
    axes[1, 1].set_xlabel('Fitted Values')
    axes[1, 1].set_ylabel('Residuals')

    plt.tight_layout()
    plt.show()
    ```

    ![이상치를 넣은 적합과 뺀 적합](./img/influence_54.png)

    윗줄이 이상치가 든 자료, 아랫줄이 뺀 자료다. 왼쪽은 회귀 그림, 오른쪽은 잔차 그림이다. 이제 (1)의 공식과 맞춰 본다.

    ```python
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from sklearn.datasets import make_regression

    # 교란하기 전의 적합
    np.random.seed(0)
    X0, y0 = make_regression(n_samples=100, n_features=1, noise=10)
    clean = sm.OLS(y0, sm.add_constant(X0)).fit()

    x = data['X'].values
    xbar, Sxx = x.mean(), ((x - x.mean()) ** 2).sum()
    c = (x - xbar) / Sxx
    delta = np.zeros(len(x))
    delta[[95, 96, 97, 98]] = [80, -80, 60, -60]

    print(f"S_xx = {Sxx:.4f}")
    print(f"공식  d_beta1 = sum c_i delta_i = {(c * delta).sum():.12f}")
    print(f"실제        = {model.params.iloc[1] - clean.params[1]:.12f}")
    print(f"공식  d_beta0 = {delta.mean() - xbar * (c * delta).sum():.12f}")
    print(f"실제        = {model.params.iloc[0] - clean.params[0]:.12f}")

    # 짝을 이루면 x 의 차만 남는다
    print(f"\n두 쌍의 기여:  80(x95 - x96)/S_xx = "
          f"{80 * (x[95] - x[96]) / Sxx:+.4f},  60(x97 - x98)/S_xx = "
          f"{60 * (x[97] - x[98]) / Sxx:+.4f}")

    print(f"\n{'':>12}{'절편':>10}{'기울기':>10}{'sigma_hat':>12}{'R^2':>9}")
    for name, m in [('교란 전', clean), ('교란 후', model), ('제거 후', model_no_outliers)]:
        b0, b1 = np.asarray(m.params)
        print(f"{name:>12}{b0:>10.4f}{b1:>10.4f}"
              f"{np.sqrt(m.mse_resid):>12.4f}{m.rsquared:>9.4f}")

    print(f"\nCook 기준 {threshold} 을 넘은 관측 = {list(outliers)}")
    print(f"다섯째로 큰 Cook 거리 = {np.sort(cooks_d)[-5]:.4f}")
    ```

    출력:

    ```
    S_xx = 101.5827
    공식  d_beta1 = sum c_i delta_i = 0.531814777033
    실제        = 0.531814777033
    공식  d_beta0 = -0.031806786446
    실제        = -0.031806786446

    두 쌍의 기여:  80(x95 - x96)/S_xx = -0.6319,  60(x97 - x98)/S_xx = +1.1637

                        절편       기울기   sigma_hat      R^2
            교란 전   -0.8142   42.6194     10.7936   0.9417
            교란 후   -0.8460   43.1512     16.5534   0.8757
            제거 후   -1.1852   43.0230     10.7420   0.9430

    Cook 기준 0.04 을 넘은 관측 = [95, 96, 97, 98]
    다섯째로 큰 Cook 거리 = 0.0355
    ```

    **공식이 소수점 열두째 자리까지 맞는다.** 기울기 변화 $0.531814777033$, 절편 변화 $-0.031806786446$이 공식과 실제에서 같다. 선형성이므로 당연하지만, **"이 관측을 이만큼 바꾸면 계수가 얼마나 움직이나"를 재적합 없이 답할 수 있다**는 뜻이다.

    **짝지음이 실제로 들었다.** 두 쌍의 기여가 $-0.6319$와 $+1.1637$로 부호가 반대여서 서로 상쇄되고 합이 $0.5318$이 되었다. 기울기 $42.62$에 견주면 $1.2\%$다. 절댓값 합으로 $280$만큼의 교란을 심었는데도 그 정도다.

    **대신 $\hat\sigma$가 무너졌다.** $10.79$에서 $16.55$로 **$53\%$ 커지고** $R^2$이 $0.9417$에서 $0.8757$로 떨어진다. (1)에서 말한 "계수는 멀쩡해도 정밀도를 잃는다"가 이 두 수다. 표준오차가 $1.53$배가 되었으니 신뢰구간도 그만큼 넓어진다.

    **쿡 거리가 심은 넷을 정확히 집어낸다.** 기준 $4/n = 0.04$를 넘은 것이 $[95, 96, 97, 98]$ 넷뿐이고, 다섯째로 큰 쿡 거리는 $0.0355$로 기준 아래다. 거짓 양성도 거짓 음성도 없다.

    **빼면 $\hat\sigma$가 돌아온다.** $16.55 \to 10.74$로 교란 전의 $10.79$와 사실상 같다. 기울기가 $43.02$로 교란 전의 $42.62$와 완전히 같지는 않은데, 이는 교란을 덜 지웠기 때문이 아니라 **멀쩡한 관측 넷을 함께 잃었기 때문**이다. 제거 뒤의 적합은 손대지 않은 $96$개에 대한 적합과 정확히 같고, 표본이 $100$개에서 $96$개로 줄었으니 추정값이 그만큼 흔들린다.

    **이 보기가 성공한 것은 심은 값을 우리가 알기 때문이다.** 실제 자료에서는 어느 점이 "심어진" 것인지 알 수 없다. 게다가 큰 잔차를 지우고 같은 자료로 다시 검정하면 $s$ 가 작아져 $t$ 가 부푼다. 참 기울기가 $0$ 인 자료로 $4000$ 번 되풀이해 보면 $5\%$ 로 약속한 검정이 $9$–$12\%$ 로 기각한다. 그러니 빼기 전과 뺀 뒤를 **둘 다 보고해야 한다.**

!!! warning "이상치를 함부로 버리지 말 것"
    위 코드는 방법을 보이기 위해 $D_i > 4/n$인 점을 모두 제거한다. 실무에서는 각 점을 개별적으로 조사해야 한다. 기록 오류라면 고치거나 빼는 것이 옳지만, 타당하지만 극단적인 관측값이라면 남겨 두고 로버스트 회귀를 쓰는 편이 낫다. 이상치를 기계적으로 지우면 잔차가 인위적으로 작아져 모형이 실제보다 좋아 보이게 된다.

---

## 3. 다중공선성은 앞 쪽이 맡는다

지렛값이 **한 관측값**이 적합에 끼치는 힘을 잰다면, 다중공선성(multicollinearity)은 **설명변수들끼리**의 상관이 계수에 끼치는 힘이다. 둘은 서로 다른 축인데 진단에서 함께 보는 일이 많아 이 쪽에 묶여 있었다. 탐지(상관행렬·분산팽창인자(variance inflation factor)·조건수), 결과, 대처(중복 제거·결합·정칙화·주성분)를 모두 바로 앞 쪽인 12.7절 [다중공선성과 분산팽창인자](multicollinearity.md)가 보기 일곱과 함께 다룬다. 조건수가 왜 그렇게 커지는지는 그 쪽의 「그림으로 보는 통계학 1」이 $1967$ 년 롱리 자료로 보인다.

아래 연습문제 8 이 쓰는 기준 하나만 여기 적어 둔다. **[VIF](../../glossary.md#vif) 가 $5$–$10$을 넘으면 문제가 되는 다중공선성을 시사한다.** 그 기준이 상관의 말로는 얼마인지가 그 문항이다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
설명변수가 3개이고 관측값이 $n = 50$개인 회귀에서 어떤 관측값의 지렛값이 $h_{ii} = 0.18$이다. 흔히 쓰는 기준으로 이것이 지렛값이 큰 점인지 판정하고, 큰 지렛값이 기하학적으로 무엇을 뜻하는지 설명하라.

</div>

??? success "풀이"
    절편을 포함한 모수의 개수는 $k = 3 + 1 = 4$이다. 지렛값에 흔히 쓰는 기준은 $2k/n = 2 \times 4/50 = 0.16$이다. $h_{ii} = 0.18 > 0.16$이므로 이는 지렛값이 큰 점이다.

    (기준 $2k/n$은 지렛값의 평균이 정확히 $k/n$이라는 사실에서 온다. $\sum_i h_{ii} = \text{tr}(H) = k$이기 때문이다. 곧 평균의 두 배를 기준으로 삼는 것이다. 더 보수적으로 $3k/n$ 을 쓰기도 한다.)

    기하학적으로 지렛값은 어떤 관측값의 설명변수 값이 설명변수 공간의 중심에서 얼마나 떨어져 있는지를 잰다. 정확히는 절편이 있을 때 $h_{ii} = 1/n + d_i^2/(n-1)$ 이고, $d_i$ 는 관측 $i$ 의 설명변수 벡터와 그 표본평균 사이의 마할라노비스 거리(표본공분산행렬로 잰다)다. 단순회귀에서는 $h_{ii} = 1/n + (x_i - \bar x)^2/S_{xx}$ 다. 지렛값이 큰 점은 회귀직선을 자기 쪽으로 끌어당길 **잠재력**이 크다. 실제로 끌어당기는지는 그 점의 $y$ 가 나머지 점들의 추세에서 벗어나 있는지에 달려 있다(연습문제 3).

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
$n = 30$이고 설명변수가 2개인 회귀에서 17번 관측값의 쿡 거리가 $D_{17} = 0.95$이다. 기준 $D > 4/n$을 써서 그 영향을 평가하고, 이 관측값을 빼면 회귀가 어떻게 달라질지 기술하라.

</div>

??? success "풀이"
    기준은 $4/n = 4/30 = 0.133$이다. $D_{17} = 0.95 \gg 0.133$이므로 이 관측값은 매우 영향력이 크다. 더 단순한 고정 기준 $D > 1$에는 조금 못 미치지만 그에 가까운 값이다.

    17번 관측값을 빼면 추정된 회귀계수(regression coefficient) $\hat{\beta}$가 상당히 달라진다. 변화의 방향과 크기는 그 관측값이 큰 잔차를 가져 직선을 자기 쪽으로 끌어당기고 있는지, 아니면 현재의 추세 위에 놓여 있는지에 달려 있다. 연구자는 이 점이 자료 오류인지, 다른 모집단에서 온 이상치인지, 타당하지만 극단적인 관측값인지 조사해야 한다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
지렛값($h_{ii}$), 스튜던트화 잔차($r_i$), 쿡 거리($D_i$)의 관계를 설명하라. 어떤 관측값이 쿡 거리는 크면서 지렛값은 작을 수 있는가?

</div>

??? success "풀이"
    쿡 거리는 지렛값과 잔차 크기를 결합한다. 절편을 포함한 모수의 개수를 $k$라 하면

    $$
    D_i = \frac{r_i^2}{k} \cdot \frac{h_{ii}}{1 - h_{ii}}
    $$

    여기서 $r_i$는 내부 스튜던트화 잔차, $h_{ii}$는 지렛값이다.

    스튜던트화 잔차가 아주 크면(설명변수 공간의 중심 근처에 있는 뚜렷한 이상치) 지렛값이 중간 정도여도 $D_i$가 클 수 있다. 그러나 실무에서 정말로 큰 쿡 거리는 대개 최소한 중간 이상의 지렛값을 동반한다. $X$의 중심 근처에 있는 관측값은 잔차가 커도 회귀직선 전체를 움직이는 힘이 제한적이기 때문이다. 위 공식에서 $h_{ii} \to 0$이면 인자 $h_{ii}/(1-h_{ii}) \to 0$이 되어 $D_i$도 0으로 간다는 점이 이를 보여준다.

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
보기 1 의 출력에는 $S_{xx} = 101.5827$, $\Delta\hat\beta_1 = 0.531814777033$, $\Delta\hat\beta_0 = -0.031806786446$, 그리고 두 쌍의 기여 $-0.6319$와 $+1.1637$이 적혀 있다. 교란은 관측 $95, 96, 97, 98$의 $y$에 각각 $+80, -80, +60, -60$이었다. **자료를 보지 않고 이 수들만으로** 다음을 구하라.

**(1)** $\bar x$.

**(2)** $x_{95} - x_{96}$과 $x_{97} - x_{98}$.

**(3)** $S_{xx}$에서 $x$의 표준편차를 구하고, 둘째 쌍이 교란의 크기는 더 작은데도 기울기를 더 많이 움직인 까닭을 (2)의 수로 설명하라.

</div>

??? success "풀이"
    **(1)** 보기 1 의 공식 $\Delta\hat\beta_0 = \bar\delta - \bar x\,\Delta\hat\beta_1$에서 교란의 평균은

    $$
    \bar\delta = \frac{80 - 80 + 60 - 60}{100} = 0
    $$

    이므로 $\Delta\hat\beta_0 = -\bar x\,\Delta\hat\beta_1$이고

    $$
    \bar x = -\frac{\Delta\hat\beta_0}{\Delta\hat\beta_1} = \frac{0.031806786446}{0.531814777033} = 0.0598080
    $$

    이다. 두 변화량의 비 하나로 $\bar x$가 나오는 것은 절편이 $\bar y - \hat\beta_1\bar x$라는 단순회귀의 구조 때문이다.

    **(2)** 짝지은 두 교란의 기여는 보기 1 에서 본 대로 $\delta\,(x_j - x_k)/S_{xx}$이다. 첫 쌍($\delta = 80$, 관측 $95$와 $96$)에서

    $$
    \frac{80\,(x_{95} - x_{96})}{101.5827} = -0.6319
    \quad\Longrightarrow\quad
    x_{95} - x_{96} = \frac{-0.6319 \times 101.5827}{80} = -0.8024
    $$

    둘째 쌍($\delta = 60$, 관측 $97$과 $98$)에서

    $$
    \frac{60\,(x_{97} - x_{98})}{101.5827} = +1.1637
    \quad\Longrightarrow\quad
    x_{97} - x_{98} = \frac{1.1637 \times 101.5827}{60} = 1.9702
    $$

    검산으로 두 기여의 합 $-0.6319 + 1.1637 = 0.5318$이 $\Delta\hat\beta_1 = 0.53181$과 맞는다.

    **(3)** $x$의 표준편차는 $\sqrt{S_{xx}/n} = \sqrt{101.5827/100} = 1.0079$이다. 두 쌍의 $x$ 간격은 각각 표준편차의 $0.80$배와 $1.95$배다. 기여의 분자를 견주면

    $$
    80 \times 0.8024 = 64.2,
    \qquad
    60 \times 1.9702 = 118.2
    $$

    로 둘째 쌍이 거의 두 배다. 짝지은 교란에서 기울기를 움직이는 것은 **교란의 크기가 아니라 두 점의 $x$가 얼마나 떨어져 있는가**다. $x$가 같은 두 점에 $+a$와 $-a$를 넣으면 기울기는 한 치도 움직이지 않는다.

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
보기 1 의 표에서 기울기는 교란 전 $42.6194$, 제거 후 $43.0230$이었다. 풀이는 이 차이가 "멀쩡한 관측 넷을 함께 잃었기 때문"이라고 말한다. 이것을 수로 확인하자.

**(1)** 제거 후의 적합이 손대지 않은 $96$개 관측에 대한 적합과 **정확히** 같다고 말할 수 있는 근거가 출력의 어느 줄인가.

**(2)** 부분집합의 $S_{xx}$는 전체의 $S_{xx}$를 넘을 수 없음을 보이고, 이를 써서 제거 후 기울기의 표준오차의 **하한**을 $\hat\sigma = 10.7420$과 $S_{xx} = 101.5827$만으로 구하라. 차이 $43.0230 - 42.6194$는 그 하한의 몇 배인가.

**(3)** "빼면 $\hat\sigma$가 돌아온다"와 "빼면 기울기가 돌아온다" 가운데 어느 주장이 자료로 더 강하게 뒷받침되는가.

</div>

??? success "풀이"
    **(1)** 출력의 마지막에서 둘째 줄 "Cook 기준 $0.04$ 을 넘은 관측 $= [95, 96, 97, 98]$"이다. 제거된 집합이 교란을 심은 집합과 글자 그대로 같고, 교란은 이 넷의 $y$만 바꾸었다. 그러므로 넷을 뺀 자료의 모든 값이 교란 전 자료에서 같은 넷을 뺀 것과 완전히 일치하고, OLS 는 남은 $96$개만 보므로 두 적합은 같은 수를 낸다. 거짓 양성이 하나라도 있었다면 이 말은 깨진다.

    **(2)** 부분집합 $S$에 대하여 표본평균(sample mean)이 제곱합(sum of squares)을 최소로 한다는 성질에서

    $$
    \sum_{i \in S}(x_i - \bar x_S)^2 = \min_a \sum_{i \in S}(x_i - a)^2 \le \sum_{i \in S}(x_i - \bar x)^2 \le \sum_{i=1}^{100}(x_i - \bar x)^2 = 101.5827
    $$

    이다. 첫 부등호는 $a = \bar x$를 넣은 것이고, 둘째는 항이 음수가 아닌 것을 넷 더 더한 것이다. 따라서 단순회귀의 표준오차 $\mathrm{SE}(\hat\beta_1) = \hat\sigma/\sqrt{S_{xx}}$는

    $$
    \mathrm{SE}(\hat\beta_1) \ge \frac{10.7420}{\sqrt{101.5827}} = 1.0658
    $$

    로 아래가 막힌다. 한편 기울기의 차이는 $43.0230 - 42.6194 = 0.4036$이므로 하한의

    $$
    \frac{0.4036}{1.0658} = 0.379
    $$

    배, 곧 표준오차의 **절반도 되지 않는다**.

    **(3)** $\hat\sigma$는 $10.7936 \to 16.5534 \to 10.7420$으로 움직였다. 교란이 만든 변화 $+5.76$에 비해 회복 후의 차이 $-0.05$는 $1\%$ 이하이니, 이 회복은 뚜렷하다. 반면 기울기는 애초에 표준오차가 $1.07$쯤인 양이어서 $0.40$의 차이를 "돌아왔다/못 돌아왔다"로 가릴 분해능이 없다. 제거가 회복한 것은 **정밀도**이고, 기울기는 처음부터 크게 망가지지 않았으므로 회복을 말할 거리가 없는 것이다.

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
연습문제 3 의 공식 $D_i = \dfrac{r_i^2}{p}\cdot\dfrac{h_{ii}}{1 - h_{ii}}$에서($p$는 연습문제 3 의 $k$와 같은 것, 곧 절편을 포함한 모수의 개수다) 보기 1 과 같이 $n = 100$, $p = 2$이고 지렛값(leverage)이 정확히 평균인 $h_{ii} = p/n = 0.02$인 관측값을 생각하자.

**(1)** $D_i = 4/n$이 되는 $\lvert r_i \rvert$와 $D_i = 1$이 되는 $\lvert r_i \rvert$를 각각 구하라.

**(2)** $e_i^2 \le \mathrm{SSE}$에서 $r_i^2 \le (n - p)/(1 - h_{ii})$를 보이고, $h_{ii} = 0.02$에서 $D_i$의 상한을 구하라. 이 상한은 더 조일 수 있는가.

**(3)** 두 기준 가운데 어느 쪽이 중심 근처의 점에 대해 사실상 소용이 없는가.

</div>

??? success "풀이"
    **(1)** $h_{ii} = 0.02$, $p = 2$에서 공식의 인자는

    $$
    \frac{1}{p}\cdot\frac{h_{ii}}{1 - h_{ii}} = \frac{1}{2}\cdot\frac{0.02}{0.98} = 0.0102041
    $$

    이므로 $D_i = 0.0102041\,r_i^2$이다. 따라서

    $$
    D_i = \frac{4}{n} = 0.04 \ \Longrightarrow\ r_i^2 = 3.92,\ \lvert r_i \rvert = 1.9799,
    \qquad
    D_i = 1 \ \Longrightarrow\ r_i^2 = 98,\ \lvert r_i \rvert = 9.8995
    $$

    **(2)** 내부 스튜던트화 잔차의 정의와 $s^2 = \mathrm{SSE}/(n - p)$에서

    $$
    r_i^2 = \frac{e_i^2}{s^2(1 - h_{ii})} = \frac{(n - p)\,e_i^2}{\mathrm{SSE}\,(1 - h_{ii})} \le \frac{n - p}{1 - h_{ii}}
    $$

    이다. 마지막 부등호는 $e_i^2 \le \sum_j e_j^2 = \mathrm{SSE}$에서 온다. $n = 100$, $p = 2$, $h_{ii} = 0.02$를 넣으면 $r_i^2 \le 98/0.98 = 100$이고

    $$
    D_i \le \frac{100}{2}\cdot\frac{0.02}{0.98} = 1.0204
    $$

    이다. 다만 이 상한은 닿을 수 없다. 잔차는 $X$ 의 열과 직교해야 하므로 나머지 잔차가 모두 $0$ 일 수 없기 때문이다. 조인 상한은 이렇게 얻는다. $\mathbf e = (I - H)\mathbf y$ 이고 $I - H$ 가 멱등이므로 $\mathbf e = (I - H)\mathbf e$, 곧 $e_i = \sum_j (I - H)_{ij}\,e_j$ 다. 코시–슈바르츠 부등식과 $\sum_j (I - H)_{ij}^2 = \big[(I - H)^2\big]_{ii} = 1 - h_{ii}$ 에서

    $$
    e_i^2 \le (1 - h_{ii})\,\mathrm{SSE}
    \quad\Longrightarrow\quad
    r_i^2 \le n - p,
    \qquad
    D_i \le \frac{n - p}{p}\cdot\frac{h_{ii}}{1 - h_{ii}}
    $$

    이다. 등호는 $\mathbf e$ 가 $I - H$ 의 $i$ 번째 열에 비례할 때 성립하므로 이 상한은 닿는다. $h_{ii} = 0.02$ 에서 $\lvert r_i \rvert \le \sqrt{98} = 9.8995$, $D_i \le 49 \times 0.02/0.98 = 1$ 이다. 지렛값이 평균 $p/n$ 인 점에서는 $n$, $p$ 가 무엇이든 이 상한이 **정확히 $1$** 이다.

    **(3)** $D_i > 1$은 $\lvert r_i \rvert > 9.8995$를 요구하는데, (2)에서 $\lvert r_i \rvert \le 9.8995$ 이고 $D_i \le 1$ 이다. 곧 지렛값이 평균인 점은 잔차가 아무리 커도 고정 기준 $1$ 을 **넘을 수 없다.** 반면 $4/n$이 요구하는 $1.98$은 표준정규의 양쪽 $5\%$ 분위점 $1.96$과 사실상 같아서, 눈에 띄는 잔차를 실제로 집어낸다. 고정 기준 $D_i > 1$은 잔차를 묻는 기준이 아니라 **지렛값이 큰 점에만 작동하는 기준**이다.

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff hard" title="어려움"></span>
연습문제 6 을 일반화하자. 지렛값이 정확히 평균인 $h_{ii} = p/n$인 관측값을 생각한다.

**(1)** $D_i = \dfrac{r_i^2}{n - p}$임을 보이고, 기준 $D_i > 4/n$이 $r_i^2 > 4(1 - p/n)$과 같은 말임을 보이라.

**(2)** $n \gg p$에서 이 기준이 무엇으로 수렴하는가. 정규 가정 아래 평균 지렛값을 가진 관측값 하나가 $4/n$에 걸릴 확률을 근사하고, 보기 1 의 코드 주석이 $4/n$을 "검정이 아니다"라고 한 까닭과 이어서 말하라.

**(3)** 보기 1 의 "다섯째로 큰 쿡 거리 $= 0.0355$"를, 그 점이 평균 지렛값을 가졌다고 보고 $\lvert r_i \rvert$로 옮기라. 본문은 "거짓 양성도 거짓 음성도 없다"고 했는데, 이 수는 그 판정에 대해 무엇을 덧붙이는가.

**(4)** $p = 2$에서 $\lvert r_i \rvert = 2$인 관측값이 $D_i = 1$에 닿으려면 지렛값이 얼마여야 하는가. 보기 1 의 $n = 100$에서 평균 지렛값의 몇 배인가.

</div>

??? success "풀이"
    **(1)** $h_{ii} = p/n$을 넣으면 $1 - h_{ii} = (n - p)/n$이므로

    $$
    D_i = \frac{r_i^2}{p}\cdot\frac{p/n}{(n - p)/n} = \frac{r_i^2}{p}\cdot\frac{p}{n - p} = \frac{r_i^2}{n - p}
    $$

    로 $p$가 약분되어 사라진다. 따라서

    $$
    D_i > \frac{4}{n}
    \iff
    r_i^2 > \frac{4(n - p)}{n} = 4\Big(1 - \frac{p}{n}\Big)
    $$

    **(2)** $n \gg p$면 우변이 $4$로 가므로 기준은 $\lvert r_i \rvert > 2$가 된다. 기준값 $4/n$이 $n$에 따라 작아지는 것은 **지렛값의 평균도 함께 작아지기 때문**이고, 잔차의 말로 옮겨 적으면 기준은 표본크기와 거의 무관한 "$\lvert r_i \rvert > 2$"다. 정규 가정에서

    $$
    P(\lvert r_i \rvert > 2) \approx 2\big(1 - \Phi(2)\big) = 0.0455
    $$

    이니, 어떤 $n$에서도 중심 근처 관측값의 약 $4.6\%$가 $4/n$을 넘는다. 자료가 완전히 깨끗해도 $n = 100$이면 네다섯 개가 걸린다는 뜻이다. 그래서 $4/n$을 넘은 점의 개수 자체는 아무 증거가 되지 못하고, 그 점에 눈길을 주라는 신호로만 읽어야 한다.

    **(3)** $n = 100$, $p = 2$에서 (1)을 뒤집으면 $r_i^2 = D_i\,(n - p) = 0.0355 \times 98 = 3.479$이므로 $\lvert r_i \rvert = 1.865$이다. 기준에 해당하는 $1.980$의 $94\%$로, 바로 아래에 붙어 있다. 즉 이 보기에서 쿡 거리가 심은 넷을 정확히 집어낸 것은 사실이지만 **여유가 거의 없었다**. 교란의 크기를 조금만 줄이거나 다섯째 점이 조금만 더 튀었더라면 판정이 흐려진다. 넷과 다섯째가 $0.0355$ 대 $0.04$로 갈린 것은 깔끔한 분리라기보다 간신히 지나간 것이다.

    **(4)** $p = 2$, $\lvert r_i \rvert = 2$를 공식에 넣으면

    $$
    1 = \frac{4}{2}\cdot\frac{h_{ii}}{1 - h_{ii}}
    \iff
    \frac{h_{ii}}{1 - h_{ii}} = \frac{1}{2}
    \iff
    h_{ii} = \frac{1}{3}
    $$

    이다. 평균 지렛값은 $p/n = 0.02$이므로 $16.7$배다. 연습문제 1 의 기준 $2p/n = 0.04$에 견주어도 $8$배가 넘는다. 흔한 크기의 잔차로 $D_i = 1$에 닿으려면 관측값 하나가 $X$ 공간에서 거의 혼자 떨어져 있어야 한다. 이것이 (3)과 연습문제 6 이 가리키는 같은 결론이다 — 두 기준은 같은 것을 재는 두 척도가 아니라, 서로 다른 종류의 점을 잡는 장치다.

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff hard" title="어려움"></span>
본문은 "VIF 가 $5$–$10$을 넘으면 문제가 되는 다중공선성을 시사한다"고 했다. 이 기준이 상관의 말로는 얼마인지 보자. 설명변수가 둘인 모형 $y = \beta_0 + \beta_1x_1 + \beta_2x_2 + \varepsilon$을 생각하고, $x_1$과 $x_2$의 표본상관을 $r$이라 한다.

**(1)** VIF 의 정의 $\mathrm{VIF}_j = 1/(1 - R_j^2)$($R_j^2$는 $x_j$를 나머지 설명변수에 회귀한 결정계수(coefficient of determination))에서 $\mathrm{VIF}_1 = \mathrm{VIF}_2 = 1/(1 - r^2)$임을 보이라.

**(2)** $\mathrm{VIF} = 5$와 $\mathrm{VIF} = 10$에 대응하는 $\lvert r \rvert$를 구하고, 계수의 표준오차가 무상관인 경우의 몇 배인지 적으라.

**(3)** $r = 0.99$이고, 같은 $\sigma$와 같은 $\sum_i (x_{i1} - \bar x_1)^2$ 아래 무상관이었다면 두 계수의 $t$ 값이 각각 $10$이었을 상황을 생각하자. 실제 $t$ 값은 얼마인가. 다중공선성이 있으면 모형 전체는 잘 맞는데도 개별 설명변수의 유의성이 가려질 수 있다는 말을 이 수로 설명하고, 앞 쪽 [다중공선성과 분산팽창인자](multicollinearity.md)가 드는 대처 가운데 "중복된 설명변수 제거"와 "정칙화"가 각각 무엇을 해결하는지 말하라.

</div>

??? success "풀이"
    **(1)** 설명변수가 둘이므로 $x_1$에 대한 보조회귀의 설명변수는 $x_2$ 하나뿐이다. 단순회귀의 결정계수는 두 변수의 표본상관의 제곱이므로 $R_1^2 = r^2$이고, 대칭으로 $R_2^2 = r^2$이다. 따라서

    $$
    \mathrm{VIF}_1 = \mathrm{VIF}_2 = \frac{1}{1 - r^2}
    $$

    이 이름이 "분산팽창"인 까닭은 설명변수가 둘일 때 계수의 분산이

    $$
    \mathrm{Var}(\hat\beta_1) = \frac{\sigma^2}{\sum_i (x_{i1} - \bar x_1)^2\,(1 - r^2)}
    = \frac{\sigma^2}{\sum_i (x_{i1} - \bar x_1)^2}\cdot\mathrm{VIF}_1
    $$

    로, $r = 0$일 때의 분산에 정확히 VIF 가 곱해진 꼴이기 때문이다.

    **(2)** $1/(1 - r^2) = 5$에서 $r^2 = 0.8$, $\lvert r \rvert = 0.8944$. $1/(1 - r^2) = 10$에서 $r^2 = 0.9$, $\lvert r \rvert = 0.9487$. 표준오차는 분산의 제곱근이므로 $\sqrt{\mathrm{VIF}}$배, 곧 각각 $\sqrt{5} = 2.236$배와 $\sqrt{10} = 3.162$배다. 본문의 기준 $5$–$10$은 상관으로 옮기면 $0.89$에서 $0.95$ 사이라는 **아주 높은** 상관이다. 상관이 $0.7$ 정도면 $\mathrm{VIF} = 1/(1 - 0.49) = 1.96$으로 기준에 한참 못 미친다. "상관이 좀 높다"와 "다중공선성이 문제다"는 꽤 다른 말이다.

    **(3)** $\mathrm{VIF} = 1/(1 - 0.99^2) = 1/0.0199 = 50.25$이므로 표준오차는 $\sqrt{50.25} = 7.089$배가 되고

    $$
    t = \frac{10}{7.089} = 1.411
    $$

    로 떨어진다. 양쪽 $p$ 값이 $0.16$쯤이니 어느 계수도 유의하지 않다. 그런데 두 변수가 거의 같은 변수이므로 $\hat\beta_1 + \hat\beta_2$ 방향, 곧 **둘을 합친 효과**는 여전히 정확하게 추정되고 적합값과 $R^2$, 모형 전체의 $F$ 검정은 멀쩡하다. 결정되지 않는 것은 $\hat\beta_1 - \hat\beta_2$ 방향, 곧 **합친 효과를 둘에게 어떻게 나눌지**다. 앞 쪽의 두 처방은 바로 여기에 대응한다. 중복된 설명변수를 지우는 것은 나눌 필요 자체를 없애는 일이고, 정칙화의 대표인 능형회귀(ridge regression)는 $L_2$ 벌점으로 "둘에게 고르게 나눈다"는 규칙을 외부에서 넣어 주어 결정되지 않던 방향을 결정해 주는 일이다. 어느 쪽도 자료가 갖지 못한 정보를 만들어 내지는 못한다.

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff hard" title="어려움"></span>
정의 1 은 쿡 거리를 적합값 전체의 이동으로 정의했고, 연습문제 3 은 같은 양을 $D_i = \dfrac{r_i^2}{p}\cdot\dfrac{h_{ii}}{1 - h_{ii}}$로 적었다. 이 쪽은 두 식을 모두 적어 놓고 잇지는 않았다. 이어 보자. $A = X^\top X$, $H = XA^{-1}X^\top$, $h_{ii} = \mathbf x_i^\top A^{-1}\mathbf x_i$, $e_i = y_i - \hat y_i$, $r_i = e_i/\big(s\sqrt{1 - h_{ii}}\big)$라 쓴다.

**(1)** 관측 $i$를 뺀 추정량이

$$
\hat{\boldsymbol\beta}_{(i)} = \hat{\boldsymbol\beta} - \frac{A^{-1}\mathbf x_i\,e_i}{1 - h_{ii}}
$$

임을 보이라. (힌트: $(A - \mathbf x_i\mathbf x_i^\top)^{-1} = A^{-1} + \dfrac{A^{-1}\mathbf x_i\mathbf x_i^\top A^{-1}}{1 - h_{ii}}$)

**(2)** 이를 정의 1 에 넣어 연습문제 3 의 공식을 얻으라.

**(3)** 정의 1 의 $s^2$이 **전체 자료**의 평균제곱오차인 것이 왜 중요한가. 대신 관측 $i$를 뺀 $s_{(i)}^2$을 쓰면 무엇이 되는가. 정리하며에 나온 DFFITS(difference in fits) 와 이어 말하라.

</div>

??? success "풀이"
    **(1)** 관측 $i$를 빼면 $X_{(i)}^\top X_{(i)} = A - \mathbf x_i\mathbf x_i^\top$이고 $X_{(i)}^\top \mathbf y_{(i)} = X^\top\mathbf y - \mathbf x_i y_i$이다. 힌트의 항등식을 곱하면

    $$
    \hat{\boldsymbol\beta}_{(i)} = \left(A^{-1} + \frac{A^{-1}\mathbf x_i\mathbf x_i^\top A^{-1}}{1 - h_{ii}}\right)\big(X^\top\mathbf y - \mathbf x_i y_i\big)
    $$

    네 항으로 펼치고 $\mathbf x_i^\top A^{-1}X^\top\mathbf y = \mathbf x_i^\top\hat{\boldsymbol\beta} = \hat y_i$와 $\mathbf x_i^\top A^{-1}\mathbf x_i = h_{ii}$를 쓰면

    $$
    \hat{\boldsymbol\beta}_{(i)} = \hat{\boldsymbol\beta} + \frac{A^{-1}\mathbf x_i\,\hat y_i}{1 - h_{ii}} - A^{-1}\mathbf x_i y_i - \frac{A^{-1}\mathbf x_i\,h_{ii}y_i}{1 - h_{ii}}
    = \hat{\boldsymbol\beta} + A^{-1}\mathbf x_i\cdot\frac{\hat y_i - (1 - h_{ii})y_i - h_{ii}y_i}{1 - h_{ii}}
    $$

    이고 분자가

    $$
    \hat y_i - (1 - h_{ii})y_i - h_{ii}y_i = \hat y_i - y_i = -e_i
    $$

    로 정리된다. 곧 $\hat{\boldsymbol\beta}_{(i)} = \hat{\boldsymbol\beta} - A^{-1}\mathbf x_i e_i/(1 - h_{ii})$이다. 재적합 없이 $e_i$와 $h_{ii}$만으로 빼고 난 뒤의 계수를 알 수 있다는 뜻이다.

    **(2)** 정의 1 의 분자는 적합값 벡터의 이동의 제곱길이다. $\hat{\mathbf y} - \hat{\mathbf y}_{(i)} = X(\hat{\boldsymbol\beta} - \hat{\boldsymbol\beta}_{(i)})$이므로

    $$
    \sum_{j=1}^n (\hat y_j - \hat y_{j(i)})^2
    = \frac{e_i^2}{(1 - h_{ii})^2}\,\mathbf x_i^\top A^{-1}\,X^\top X\,A^{-1}\mathbf x_i
    = \frac{e_i^2}{(1 - h_{ii})^2}\,\mathbf x_i^\top A^{-1}\mathbf x_i
    = \frac{e_i^2\,h_{ii}}{(1 - h_{ii})^2}
    $$

    가운데 등호는 $A^{-1}(X^\top X)A^{-1} = A^{-1}$이기 때문이다. 이를 $p\,s^2$으로 나누고 $e_i^2/\big(s^2(1 - h_{ii})\big) = r_i^2$로 묶으면

    $$
    D_i = \frac{e_i^2}{p\,s^2}\cdot\frac{h_{ii}}{(1 - h_{ii})^2}
    = \frac{1}{p}\cdot\frac{e_i^2}{s^2(1 - h_{ii})}\cdot\frac{h_{ii}}{1 - h_{ii}}
    = \frac{r_i^2}{p}\cdot\frac{h_{ii}}{1 - h_{ii}}
    $$

    $\square$

    **(3)** 전체 자료의 $s^2$을 쓰므로 $r_i$가 **내부** 스튜던트화 잔차가 된다. 그러면 재는 잔차가 자기를 재는 척도 안에 들어 있어서 연습문제 6 의 상한 $r_i^2 \le n - p$ 가 생기고, 그 때문에 지렛값이 평균 이하인 점의 $D_i$는 $1$을 넘지 못한다. $s_{(i)}^2$을 쓰면 잔차와 척도가 독립이 되어 외부 스튜던트화 잔차 $r_i^*$가 되고 상한이 사라진다(정규오차 가정 아래 $r_i^*$는 $t_{n-p-1}$ 분포를 따른다). 그 외부 잔차로 같은 조합을 만든 것이

    $$
    \mathrm{DFFITS}_i = r_i^*\sqrt{\frac{h_{ii}}{1 - h_{ii}}}
    $$

    이고, 따라서 $D_i$와 DFFITS 는 척도만 다른 사실상 같은 양이다. $s^2$과 $s_{(i)}^2$의 차이를 무시하면 $D_i \approx \mathrm{DFFITS}_i^2/p$다. 정리하며가 DFFITS 를 "더 세밀하다"고 한 것은 이 척도 차이와, 부호가 살아 있어 어느 쪽으로 끌려가는지까지 보인다는 뜻이다.

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
보기 1 은 크기 $\sum_i \delta_i^2 = 80^2 + 80^2 + 60^2 + 60^2 = 20000$의 교란을 넣고도 기울기를 $0.5318$밖에 움직이지 못했다. 같은 크기를 **$100$개 관측 어디에나** 나누어 넣을 수 있다면 기울기를 최대 얼마나 움직일 수 있는지 묻자.

**(1)** $\sum_i c_i^2 = 1/S_{xx}$를 보이고, 코시–슈바르츠 부등식으로 제약 $\sum_i \delta_i^2 = 20000$ 아래 $\lvert \Delta\hat\beta_1 \rvert$의 상한과 등호 조건을 구하라.

**(2)** $S_{xx} = 101.5827$을 넣어 상한을 수로 구하라. 교란 전 기울기 $42.6194$의 몇 퍼센트인가. 보기 1 의 교란은 최악의 몇 퍼센트를 달성했는가.

**(3)** 등호를 주는 $\boldsymbol\delta$에 대해 잔차 $\mathbf e$, $\hat\sigma$, 모든 $D_i$, 그리고 $R^2$는 어떻게 되는가. (힌트: 그 $\boldsymbol\delta$는 $X$의 열공간 안에 있다.) 보기 1 이 준 교훈과 견주어 한 줄로 정리하라.

</div>

??? success "풀이"
    **(1)** $c_i = (x_i - \bar x)/S_{xx}$이므로

    $$
    \sum_i c_i^2 = \frac{\sum_i (x_i - \bar x)^2}{S_{xx}^2} = \frac{S_{xx}}{S_{xx}^2} = \frac{1}{S_{xx}}
    $$

    이다. (이것은 $\mathrm{Var}(\hat\beta_1) = \sigma^2\sum_i c_i^2 = \sigma^2/S_{xx}$라는 낯익은 식과 같은 사실이다.) 코시–슈바르츠로

    $$
    \lvert \Delta\hat\beta_1 \rvert = \Big\lvert \sum_i c_i\delta_i \Big\rvert
    \le \sqrt{\sum_i c_i^2}\,\sqrt{\sum_i \delta_i^2}
    = \sqrt{\frac{20000}{S_{xx}}}
    $$

    이고 등호는 $\boldsymbol\delta$가 $\mathbf c$에 비례할 때, 곧 $\delta_i \propto x_i - \bar x$일 때다.

    **(2)**

    $$
    \sqrt{\frac{20000}{101.5827}} = \sqrt{196.884} = 14.0315
    $$

    교란 전 기울기 $42.6194$의 $32.9\%$다. 보기 1 이 실제로 얻은 $0.5318$은 그 $3.79\%$에 지나지 않는다(최악의 $26.4$분의 $1$). 등호를 주는 교란은 $\lambda = \sqrt{20000\,S_{xx}}$로 두어

    $$
    \delta_i = \lambda c_i = 14.0315\,(x_i - \bar x)
    $$

    곧 $x$가 큰 쪽은 올리고 작은 쪽은 내리는 **비틀기**다. 보기 1 의 교란은 네 점에만, 그것도 부호를 짝지어 넣었으니 $\mathbf c$ 방향과 거의 어긋났던 것이다.

    **(3)** $\delta_i = 14.0315(x_i - \bar x)$는 $\mathbf x$와 $\mathbf 1$의 선형결합이므로 $X$의 열공간 안에 있고, 따라서 $(I - H)\boldsymbol\delta = \mathbf 0$이다. 그러면 새 잔차는

    $$
    (I - H)(\mathbf y + \boldsymbol\delta) = (I - H)\mathbf y = \mathbf e
    $$

    로 **한 성분도 바뀌지 않는다.** 잔차가 그대로이니 $\mathrm{SSE}$도, $\hat\sigma = 10.7936$도 그대로다. $D_i$는 $e_i$와 $h_{ii}$만으로 정해지고 $h_{ii}$는 $X$만의 함수이므로 **모든 쿡 거리가 한 치도 움직이지 않는다.** 잔차의 값과 그 분포, QQ그림도 글자 그대로 같다(적합값은 $\delta_i$만큼 함께 옮겨 가므로 잔차–적합값 그림만 가로로 늘어난 모습이 된다). 한편 $\mathrm{SST}$는 커지므로 $R^2 = 1 - \mathrm{SSE}/\mathrm{SST}$는 오히려 **올라간다**(실제로 $0.9417 \to 0.9662$). 기울기는 $42.6194$에서 $56.6510$으로 $14.03$만큼 간다.

    한 줄로 정리하면 이렇다. 보기 1 의 교란은 계수를 거의 못 건드리면서 $\hat\sigma$를 $53\%$ 부풀렸고, 최악의 교란은 $\hat\sigma$와 잔차그림과 쿡 거리를 전혀 건드리지 않으면서 기울기를 $33\%$ 옮긴다. 진단통계량은 모두 잔차 공간에서 계산되므로 **열공간 방향의 오염에는 구조적으로 눈을 감는다.** 본문이 "시각적 점검과 분야 지식으로 보완해야 한다"고 한 까닭이 여기에 있다 — 어떤 쿡 거리도 이 교란을 알려 주지 못한다.

---

## 정리하며

**네 점은 결과를 얼마나 바꾸고 있었는가?** 기울기는 $1.2\%$ 밖에 바꾸지 않았다. 대신 잔차의 표준편차를 $53\%$ 키워 구간을 그만큼 넓혔다. 쿡 거리는 $100$ 개 가운데 이 네 점만 정확히 집어냈다. **빼도 되는가?** 기록이 잘못된 것이 확인되면 고치거나 뺀다. 그렇지 않은데 멀리 있다는 이유만으로 빼면, $R^2$ 과 $p$ 값이 좋아지는 것이 당연해서 모형이 나아졌다는 증거가 되지 않는다. 넣은 결과와 뺀 결과를 함께 보고한다.

**이상치와 영향점은 다르다.**

| | 무엇이 특이한가 | 결과에 미치는 영향 |
|---|---|---|
| 이상치 | $y$ 값 (큰 잔차) | 반드시 크지는 않음 |
| 지렛값이 큰 점 | $x$ 값 (큰 $h_{ii}$) | 반드시 크지는 않음 |
| **영향점** | 둘의 조합 | **크다** |

- **둘 다여야 위험하다.** $x$ 가 극단이지만 직선 위에 있으면 영향이 작고, 잔차가 크지만 $x$ 가 중심 근처면 역시 작다. **극단적인 $x$ 에서 크게 벗어난 점**이 계수를 끌고 간다.
- **쿡 거리가 그 둘을 합친 척도다.** 그 점을 뺐을 때 적합값 전체가 얼마나 움직이는지를 재며, $D_i>1$ 또는 $4/n$ 을 기준으로 삼는다.
- **지렛값 $h_{ii}$(모자행렬의 대각원소)가 $x$ 쪽의 극단성을 잰다.** 합이 $p$ 이므로($p$ 는 절편을 포함한 모수의 개수다) 평균이 $p/n$ 이고, 그 두세 배를 넘으면 주목한다.
- **DFFITS 와 DFBETAS 가 더 세밀하다.** 앞의 것은 그 점 자신의 적합값의 변화(연습문제 9), 뒤의 것은 **개별 계수**의 변화 $\mathrm{DFBETAS}_{j,i} = (\hat\beta_j - \hat\beta_{j(i)})/\big(s_{(i)}\sqrt{[(X^\top X)^{-1}]_{jj}}\big)$ 를 본다. 둘 다 연습문제 9 (1)의 식으로 재적합 없이 계산된다.
- **찾았다고 지우지 않는다.** 원인을 확인하고, 지운 경우와 아닌 경우를 모두 보고하는 민감도 분석이 정직한 방법이다.

다음 절 **[다중회귀 진단](multi_reg_diag.md)**으로 넘어간다.
