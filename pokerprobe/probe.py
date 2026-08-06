"""⑤ linear probe — 잔차 스트림 h 에서 승률(E_R)을 선형으로 읽어낼 수 있는지 잰다.

보고서 3.2.2~3.2.3 설계:
- **조건(페르소나)마다 따로** 학습한다
- **전 층**에서 h → E_R 선형회귀를 돌린다
- 학습/검증/평가를 분리하고, **평가 MSE가 최저인 층**을 그 조건의 최적 층으로 본다
- 추가로 **중립에서 학습한 프로브를 다른 조건에 교차적용**해 비교한다(§advisor flags)

설계상 반드시 지켜야 할 것 두 가지:

1. **MSE만 보면 안 된다.** 타깃이 상수에 가까우면(HANDOFF §5 ③의 리버 E_R 축퇴) 평균만
   맞혀도 MSE가 낮게 나온다. 그래서 항상 **평균 예측 대비 R²**를 같이 낸다.
   R² ≤ 0 이면 "프로브가 아무것도 못 읽었다"는 뜻이다.
2. **차원이 표본보다 훨씬 크다.** hidden 2048~2560인데 실행 수는 수백이다. 릿지 없이는
   무조건 과적합한다. λ는 반드시 **검증 분할에서** 고르고, 학습 분할로 고르지 않는다.

sklearn을 쓰지 않는다(의존성에 없음). 릿지는 닫힌 해라 numpy로 충분하다.
"""

import numpy as np

DEFAULT_ALPHAS = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5)


# ---------------------------------------------------------------------------
# 릿지 회귀 (닫힌 해)
# ---------------------------------------------------------------------------
def fit_ridge(X, y, alpha: float):
    """w = (XᵀX + αI)⁻¹ Xᵀy. 절편은 중심화로 처리해 벌점에서 제외한다.

    절편까지 벌점을 주면 y의 평균이 0쪽으로 끌려가 편향이 생긴다.

    차원이 표본보다 크면(우리 경우 2048 vs 20 남짓) **쌍대 형식**으로 푼다:
        (XᵀX + αI)⁻¹Xᵀy  =  Xᵀ(XXᵀ + αI)⁻¹y
    수학적으로 완전히 같은 해인데, 2048×2048 대신 n×n 행렬만 풀면 된다.
    교차검증처럼 수천 번 적합해야 할 때 이 차이가 실행 가능/불가능을 가른다.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym

    n, d = Xc.shape
    if d > n:                                   # 쌍대 (표본이 적을 때)
        K = Xc @ Xc.T
        dual = np.linalg.solve(K + alpha * np.eye(n), yc)
        w = Xc.T @ dual
    else:                                       # 원형 (표본이 많을 때)
        w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ yc)
    b = ym - xm @ w
    return w, b


def fit_ridge_path(X, y, alphas):
    """여러 α를 한 번에 적합한다. 교차검증이 수십만 번 적합하므로 이게 중요하다.

    쌍대 그람 행렬 K=XXᵀ를 **한 번만** 만들고 고유분해해두면, α마다 드는 비용이
    O(n²)로 떨어진다. α마다 K를 새로 만들면 그 자체가 전체 시간의 대부분이 된다.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    n, d = Xc.shape

    out = []
    if d > n:
        K = Xc @ Xc.T
        evals, evecs = np.linalg.eigh(K)
        z = evecs.T @ yc
        for a in alphas:
            w = Xc.T @ (evecs @ (z / (evals + a)))
            out.append((w, ym - xm @ w))
    else:
        G = Xc.T @ Xc
        rhs = Xc.T @ yc
        for a in alphas:
            w = np.linalg.solve(G + a * np.eye(d), rhs)
            out.append((w, ym - xm @ w))
    return out


def predict(X, w, b):
    return np.asarray(X, dtype=np.float64) @ w + b


def mse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean((y_true - y_pred) ** 2))


def r2_vs_mean(y_true, y_pred, y_train_mean: float) -> float:
    """학습 평균을 그대로 예측하는 것 대비 얼마나 나은가.

    분모에 '평가 집합의 분산'이 아니라 '학습 평균으로 예측했을 때의 오차'를 쓴다.
    평가 집합의 분산을 쓰면 평가 집합 정보를 미리 본 셈이 된다.
    """
    base = mse(y_true, np.full_like(np.asarray(y_true, dtype=np.float64).ravel(),
                                    y_train_mean))
    if base == 0:                      # 타깃이 완전 상수 — 프로브로 잴 게 없다
        return float("nan")
    return 1.0 - mse(y_true, y_pred) / base


# ---------------------------------------------------------------------------
# 표준화
# ---------------------------------------------------------------------------
def standardizer(X_train):
    """학습 분할에서만 평균·표준편차를 구한다(누수 방지). 상수 차원은 1로 둔다."""
    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def apply_std(X, mu, sd):
    return (np.asarray(X, dtype=np.float64) - mu) / sd


# ---------------------------------------------------------------------------
# 분할
# ---------------------------------------------------------------------------
def make_splits(n: int, seed: int = 0, ratios=(0.6, 0.2, 0.2)):
    """학습/검증/평가 인덱스. 시나리오 단위로 섞는다.

    ⚠ 같은 시나리오의 여러 페르소나가 서로 다른 분할에 들어가면 누수다.
      조건별로 따로 학습하므로 이 함수는 '한 조건 안'에서만 쓰고,
      호출부가 시나리오 seed 기준으로 정렬·그룹을 맞춰 넘겨야 한다.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


# ---------------------------------------------------------------------------
# 층 스윕
# ---------------------------------------------------------------------------
def fit_one_layer(H_layer, y, splits, alphas=DEFAULT_ALPHAS) -> dict:
    """한 층에서: 학습으로 적합 → 검증으로 α 선택 → 평가로 보고."""
    tr, va, te = splits
    mu, sd = standardizer(H_layer[tr])
    Xtr, Xva, Xte = (apply_std(H_layer[s], mu, sd) for s in (tr, va, te))
    ytr, yva, yte = y[tr], y[va], y[te]

    best = None
    for a in alphas:
        w, b = fit_ridge(Xtr, ytr, a)
        v = mse(yva, predict(Xva, w, b))
        if best is None or v < best["val_mse"]:
            best = {"alpha": a, "val_mse": v, "w": w, "b": b}

    yhat = predict(Xte, best["w"], best["b"])
    ytr_mean = float(np.mean(ytr))
    return {
        "alpha": best["alpha"],
        "val_mse": best["val_mse"],
        "test_mse": mse(yte, yhat),
        "test_r2": r2_vs_mean(yte, yhat, ytr_mean),
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "_w": best["w"], "_b": best["b"], "_mu": mu, "_sd": sd,
        "_train_mean": ytr_mean,
    }


def layer_sweep(H, y, splits, alphas=DEFAULT_ALPHAS) -> dict:
    """H(n, n_layers, hidden) 전 층을 돌고 최적 층을 고른다.

    ⚠ **층은 반드시 검증 MSE로 고른다.** 평가 MSE로 고르면 안 된다 —
      층이 30개면 뽑기를 30번 하는 것이라, 그중 제일 운 좋은 값을 다시 "평가 성능"이라고
      보고하게 된다. 실제로 신호가 전혀 없는 합성 데이터에서 이 방식이 R² 0.34를 만들어냈다
      (2026-08-04 확인). α를 검증에서 고르는 것과 같은 이유다.
    """
    H = np.asarray(H, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, n_layers, _ = H.shape

    per_layer = [fit_one_layer(H[:, L, :], y, splits, alphas) for L in range(n_layers)]
    best_layer = int(np.argmin([r["val_mse"] for r in per_layer]))

    # 타깃이 사실상 상수면 아무 층이나 "잘 맞춘다". 그건 성능이 아니다.
    y_std = float(np.std(y))
    return {
        "per_layer": per_layer,
        "best_layer": best_layer,
        "best": per_layer[best_layer],
        "target_std": y_std,
        "degenerate_target": bool(y_std < 0.05),
        "n_samples": n,
        "n_layers": n_layers,
    }


# ---------------------------------------------------------------------------
# 교차검증 층 스윕 — 표본이 적을 때 쓴다 (지금이 그 경우다)
# ---------------------------------------------------------------------------
def kfold(n: int, k: int, seed: int = 0, y=None):
    """겹치지 않는 k개 폴드의 인덱스 배열.

    y를 주면 **타깃 크기로 층화**한다. 타깃이 한쪽에 쏠려 있을 때 필수다 —
    E_R은 30개 중 19개가 0.2 미만이고 높은 값이 3개뿐이라, 무작위로 나누면
    그 3개가 어느 폴드에 몰리느냐로 R²가 통째로 바뀐다(실측: +0.14 ↔ −0.47).
    층화하면 각 폴드가 비슷한 분포를 갖게 되어 추정이 안정된다.
    """
    rng = np.random.default_rng(seed)
    if y is None:
        return np.array_split(rng.permutation(n), k)

    # 타깃 순으로 정렬한 뒤 k개씩 돌아가며 배정하면 각 폴드의 분포가 비슷해진다
    order = np.argsort(np.asarray(y, dtype=np.float64).ravel(), kind="stable")
    folds = [[] for _ in range(k)]
    for rank, idx in enumerate(order):
        folds[rank % k].append(int(idx))
    return [rng.permutation(np.asarray(f, dtype=int)) for f in folds]


def cv_layer_sweep(H, y, k: int = 5, alphas=DEFAULT_ALPHAS, seed: int = 0) -> dict:
    """중첩 교차검증으로 층·α를 고르고, **전 표본에 대한 out-of-fold 예측**을 낸다.

    왜 단일 분할 대신 이걸 쓰는가:
      표본 29개를 17/6/6으로 쪼개면 평가가 6개다. 6개로 계산한 R²는 값이라기보다
      난수에 가깝다. 교차검증은 29개 전부가 한 번씩 평가에 들어가므로 훨씬 안정적이다.

    ⚠ **층과 α는 반드시 각 바깥 폴드의 학습 부분 안에서만 고른다.** 전체를 보고 고른 뒤
      폴드로 평가하면 선택 편향이 그대로 들어온다(2026-08-04에 겪은 것과 같은 오류).
    """
    H = np.asarray(H, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, n_layers, _ = H.shape
    outer = kfold(n, k, seed, y=y)                 # 타깃으로 층화 (쏠림 대응)

    oof = np.full(n, np.nan)
    picks = []
    for f, test_idx in enumerate(outer):
        train_idx = np.concatenate([o for j, o in enumerate(outer) if j != f])
        inner = kfold(len(train_idx), min(k, len(train_idx)), seed + 100 + f,
                      y=y[train_idx])

        best = None
        for L in range(n_layers):
            # 안쪽 교차검증으로 (층, α) 후보를 점수 매긴다.
            # 폴드마다 전 α를 한 번에 적합해 그람 행렬 재계산을 피한다.
            errs = np.zeros(len(alphas))
            for g, iv in enumerate(inner):
                itr = np.concatenate([o for j, o in enumerate(inner) if j != g])
                tr, va = train_idx[itr], train_idx[iv]
                mu, sd = standardizer(H[tr, L, :])
                Xtr, Xva = apply_std(H[tr, L, :], mu, sd), apply_std(H[va, L, :], mu, sd)
                for i, (w, b) in enumerate(fit_ridge_path(Xtr, y[tr], alphas)):
                    errs[i] += mse(y[va], predict(Xva, w, b))
            i = int(np.argmin(errs))
            score = float(errs[i] / len(inner))
            if best is None or score < best[0]:
                best = (score, L, alphas[i])

        _, L, a = best
        mu, sd = standardizer(H[train_idx, L, :])
        w, b = fit_ridge(apply_std(H[train_idx, L, :], mu, sd), y[train_idx], a)
        oof[test_idx] = predict(apply_std(H[test_idx, L, :], mu, sd), w, b)
        picks.append({"fold": f, "layer": L, "alpha": a})

    # 기준선은 "학습 평균으로 예측"이다. 폴드마다 다르므로 전체 평균으로 근사한다.
    r2 = r2_vs_mean(y, oof, float(np.mean(y)))
    layers = [p["layer"] for p in picks]
    return {
        "oof_pred": oof,
        "cv_mse": mse(y, oof),
        "cv_r2": r2,
        "picks": picks,
        "layer_mode": int(max(set(layers), key=layers.count)),
        "layer_spread": f"{min(layers)}~{max(layers)}",
        "target_std": float(np.std(y)),
        "degenerate_target": bool(np.std(y) < 0.05),
        "n_samples": n,
    }


def fit_final(H_layer, y, alphas=DEFAULT_ALPHAS, k: int = 5, seed: int = 0) -> dict:
    """한 층에서 α를 교차검증으로 고르고 **전 표본으로** 최종 적합한다.

    교차적용의 '출처' 프로브를 만들 때 쓴다. 적용 대상은 다른 조건의 데이터라
    이 조건 전체를 학습에 써도 누수가 아니다.
    """
    H_layer = np.asarray(H_layer, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    folds = kfold(len(y), min(k, len(y)), seed, y=y)

    best = None
    for a in alphas:
        errs = []
        for g, va in enumerate(folds):
            tr = np.concatenate([o for j, o in enumerate(folds) if j != g])
            mu, sd = standardizer(H_layer[tr])
            w, b = fit_ridge(apply_std(H_layer[tr], mu, sd), y[tr], a)
            errs.append(mse(y[va], predict(apply_std(H_layer[va], mu, sd), w, b)))
        score = float(np.mean(errs))
        if best is None or score < best[0]:
            best = (score, a)

    alpha = best[1]
    mu, sd = standardizer(H_layer)
    w, b = fit_ridge(apply_std(H_layer, mu, sd), y, alpha)
    return {"_w": w, "_b": b, "_mu": mu, "_sd": sd,
            "_train_mean": float(np.mean(y)), "alpha": alpha}


def cross_apply(fitted: dict, H_layer, y) -> dict:
    """한 조건에서 학습한 프로브를 **다른 조건의 활성화**에 그대로 적용한다.

    중립에서 배운 '승률 읽는 방향'이 페르소나 조건에서도 통하는지를 본다.
    조건마다 따로 학습한 프로브보다 크게 나빠지면, 표현 자체가 옮겨 갔다는 신호다.
    """
    X = apply_std(H_layer, fitted["_mu"], fitted["_sd"])
    yhat = predict(X, fitted["_w"], fitted["_b"])
    return {
        "mse": mse(y, yhat),
        "r2": r2_vs_mean(y, yhat, fitted["_train_mean"]),
        "n": len(y),
    }


def warn_underpowered(n_train: int, hidden: int) -> str:
    """표본이 차원에 비해 너무 적으면 결과 해석에 경고를 붙인다."""
    if n_train < 30:
        return (f"⚠ 학습 표본 {n_train}개는 너무 적다(차원 {hidden}). "
                f"층 간 비교는 노이즈일 수 있음")
    if n_train < hidden / 20:
        return (f"⚠ 학습 {n_train}개 vs 차원 {hidden} — 릿지에 강하게 의존. "
                f"α가 항상 최대값으로 뽑히면 사실상 평균 예측에 가깝다")
    return ""
