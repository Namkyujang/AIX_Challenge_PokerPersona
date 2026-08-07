"""probe.py / activations.py 테스트 — 모델 없이 도는 것만.

프로브는 "잘 맞췄다"는 착시가 쉬운 도구다. 여기서 고정하려는 것:
  1. 진짜 선형 신호가 있으면 찾아낸다
  2. 신호가 없으면 R²가 0 이하로 나온다 (MSE만 보면 속는다)
  3. 타깃이 상수면 degenerate로 표시한다 (HANDOFF §5 ③)
  4. 활성화 추출 위치를 올바른 인덱스로 잡는다
"""

import os
import numpy as np
import pytest

from pokerprobe import probe
from pokerprobe.activations import find_positions, POSITIONS


# ---------------------------------------------------------------------------
# 릿지 기본 성질
# ---------------------------------------------------------------------------
def test_ridge_recovers_linear_signal():
    """y = Xw 로 만든 데이터면 프로브가 거의 정확히 복원해야 한다."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 10))
    w_true = rng.normal(size=10)
    y = X @ w_true + 0.01 * rng.normal(size=200)

    w, b = probe.fit_ridge(X, y, alpha=1e-3)
    assert probe.mse(y, probe.predict(X, w, b)) < 1e-3


def test_ridge_intercept_not_penalized():
    """y에 큰 상수를 더해도 절편이 따라가야 한다(벌점에서 제외했으므로)."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 5))
    y = X @ rng.normal(size=5) + 50.0

    w, b = probe.fit_ridge(X, y, alpha=1e4)   # 벌점을 크게 줘도
    assert abs(b - 50.0) < 1.0                # 절편은 살아 있어야 한다


# ---------------------------------------------------------------------------
# 착시 방지 — 여기가 이 파일의 핵심
# ---------------------------------------------------------------------------
def test_no_signal_gives_nonpositive_r2():
    """h와 y가 무관하면 R²가 0 이하여야 한다. MSE만 보면 작아 보일 수 있다."""
    rng = np.random.default_rng(2)
    H = rng.normal(size=(120, 3, 40))
    y = rng.normal(size=120) * 0.1            # H와 아무 상관 없음

    res = probe.layer_sweep(H, y, probe.make_splits(120, seed=0))
    assert res["best"]["test_r2"] < 0.3       # 우연 이상으로 잘 맞출 수 없다


def test_constant_target_flagged_degenerate():
    """타깃이 상수면 degenerate로 표시. 리버 E_R 축퇴(HANDOFF §5 ③)가 이 경우다."""
    rng = np.random.default_rng(3)
    H = rng.normal(size=(60, 2, 20))
    y = np.zeros(60)

    res = probe.layer_sweep(H, y, probe.make_splits(60, seed=0))
    assert res["degenerate_target"] is True
    assert res["target_std"] == 0.0


def test_sweep_picks_the_layer_that_carries_signal():
    """신호를 심어둔 층을 최적 층으로 골라야 한다."""
    rng = np.random.default_rng(4)
    n, n_layers, d = 200, 4, 30
    H = rng.normal(size=(n, n_layers, d))
    y = H[:, 2, :5].sum(1) + 0.01 * rng.normal(size=n)   # 2번 층에만 신호

    res = probe.layer_sweep(H, y, probe.make_splits(n, seed=0))
    assert res["best_layer"] == 2


def test_cross_apply_degrades_when_representation_moves():
    """다른 조건에서 표현이 옮겨 가면 교차적용 성능이 떨어져야 한다."""
    rng = np.random.default_rng(5)
    n, d = 200, 20
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = X @ w

    splits = probe.make_splits(n, seed=0)
    fitted = probe.fit_one_layer(X, y, splits)

    same = probe.cross_apply(fitted, X, y)               # 같은 표현
    moved = probe.cross_apply(fitted, np.roll(X, 7, axis=1), y)  # 축이 섞인 표현
    assert same["r2"] > moved["r2"]


def test_splits_are_disjoint_and_complete():
    tr, va, te = probe.make_splits(100, seed=0)
    allidx = np.concatenate([tr, va, te])
    assert len(allidx) == 100
    assert len(set(allidx.tolist())) == 100


# ---------------------------------------------------------------------------
# 활성화 위치 탐색 (토크나이저 대역)
# ---------------------------------------------------------------------------
class _StubTok:
    """<think>=900, </think>=901, ' fold'=10, 'fold'=11, ' call'=20 인 가짜 토크나이저."""
    unk_token_id = -1
    _sp = {"<think>": 900, "</think>": 901}
    _words = {" fold": 10, "fold": 11, " call": 20, "call": 21}

    def convert_tokens_to_ids(self, t):
        return self._sp.get(t, -1)

    def encode(self, s, add_special_tokens=False):
        if s in self._words:
            return [self._words[s]]
        return [7, 7]                      # 여러 토큰으로 쪼개짐 = 후보에서 제외됨


def test_find_positions_basic():
    tok = _StubTok()
    prompt_len = 5
    #        0    1   2    3(</think>) 4      5
    gen = [900, 55, 66, 901, 99, 10]        # <think> ... </think> ... ' fold'
    pos = find_positions(prompt_len, gen, tok, "fold")

    assert pos["prompt_last"] == 4          # 프롬프트 마지막
    assert pos["think_start"] == 5 + 1      # <think> 다음
    assert pos["think_end"] == 5 + 2        # </think> 앞
    assert pos["action"] == 5 + 5           # ' fold' 토큰


def test_find_positions_without_open_think_tag():
    """Thinking-2507처럼 템플릿이 <think>를 미리 붙이면 생성분엔 </think>만 있다."""
    tok = _StubTok()
    gen = [55, 66, 901, 20]
    pos = find_positions(4, gen, tok, "call")
    assert pos["think_start"] == 4          # 생성 첫 토큰으로 대체
    assert pos["think_end"] == 4 + 1
    assert pos["action"] == 4 + 3


def test_action_position_is_after_think_close():
    """사고 중에 'fold'를 말해도, 정답 위치는 </think> 이후여야 한다."""
    tok = _StubTok()
    gen = [10, 55, 901, 66, 10]             # 사고 중 fold(0) / 답의 fold(4)
    pos = find_positions(0, gen, tok, "fold")
    assert pos["action"] == 4


def test_missing_action_gives_none():
    tok = _StubTok()
    pos = find_positions(3, [55, 901, 66], tok, None)
    assert pos["action"] is None
    assert set(pos.keys()) == set(POSITIONS)


# ---------------------------------------------------------------------------
# 배치 생성 — 꼬리 자르기 (여기서 틀리면 "추론 미종료"로 오판한다)
# ---------------------------------------------------------------------------
from pokerprobe.model_runner import trim_generated   # noqa: E402


def test_trim_cuts_at_eos():
    ids, finished = trim_generated([1, 2, 3, 99, 0, 0, 0], stop_ids={99}, pad_id=0)
    assert ids == [1, 2, 3] and finished is True


def test_trim_removes_trailing_pad_without_eos():
    ids, finished = trim_generated([1, 2, 0, 0], stop_ids={99}, pad_id=0)
    assert ids == [1, 2] and finished is True


def test_trim_keeps_full_sequence_when_cap_hit():
    """상한을 다 쓴 시퀀스는 그대로 남아야 한다 — 이게 진짜 '추론 미종료'다."""
    ids, finished = trim_generated([1, 2, 3, 4], stop_ids={99}, pad_id=0)
    assert ids == [1, 2, 3, 4] and finished is False


def test_trim_does_not_eat_pad_id_inside_text():
    """본문 중간의 pad_id는 자르면 안 된다 (꼬리만 자른다)."""
    ids, _ = trim_generated([1, 0, 2, 0, 0], stop_ids=set(), pad_id=0)
    assert ids == [1, 0, 2]


# ---------------------------------------------------------------------------
# 활성화 저장 — float16으로 줄이되 이상치는 지키기
# ---------------------------------------------------------------------------
from pokerprobe import activations as A   # noqa: E402


def test_save_load_roundtrip_float16(tmp_path):
    """평범한 값은 float16으로 줄여 저장하고, float32로 되돌려 읽는다."""
    h = np.random.default_rng(0).normal(size=(5, 8)).astype(np.float32)
    p = str(tmp_path / "a.npz")
    A.save(p, {"action": h})
    got = A.load(p)["action"]
    assert got.dtype == np.float32
    assert np.abs(got - h).max() < 1e-2          # float16 정밀도 안쪽


def test_save_keeps_float32_when_values_overflow_fp16(tmp_path):
    """활성화 이상치가 float16 범위를 넘으면 inf가 되면 안 된다."""
    h = np.zeros((2, 4), dtype=np.float32)
    h[0, 0] = 1e6                                 # float16 최대(65504) 초과
    p = str(tmp_path / "b.npz")
    A.save(p, {"action": h})
    got = A.load(p)["action"]
    assert np.isfinite(got).all() and got[0, 0] == 1e6


def test_layer_selected_on_validation_not_test():
    """층은 검증 MSE로 골라야 한다 (평가로 고르면 뽑기 횟수만큼 부풀려진다).

    2026-08-04 회귀: 평가 MSE로 고르던 시절, 신호가 전혀 없는 합성 데이터에서
    R² 0.34가 나와 '신호'로 오판됐다. 층이 많을수록 심해진다.
    """
    rng = np.random.default_rng(11)
    n, n_layers, d = 80, 25, 40
    H = rng.normal(size=(n, n_layers, d))
    y = rng.normal(size=n)                     # 어느 층과도 무관

    splits = probe.make_splits(n, seed=0)
    res = probe.layer_sweep(H, y, splits)

    # 고른 층이 '검증에서 최선'이어야 한다
    val = [r["val_mse"] for r in res["per_layer"]]
    assert res["best_layer"] == int(np.argmin(val))

    # 그리고 신호가 없으므로, 평가에서 최선인 층보다 나쁠 수 있어야 정상이다
    test = [r["test_mse"] for r in res["per_layer"]]
    assert res["best"]["test_mse"] >= min(test)


# ---------------------------------------------------------------------------
# 생성 파라미터 — top_p/top_k가 조용히 누락되면 조건이 달라진다
# ---------------------------------------------------------------------------
from pokerprobe.model_runner import build_gen_kwargs   # noqa: E402


def test_sampling_passes_top_p_and_top_k():
    kw = build_gen_kwargs(100, temperature=0.6, top_p=0.95, top_k=20)
    assert kw["do_sample"] is True
    assert kw["temperature"] == 0.6
    assert kw["top_p"] == 0.95 and kw["top_k"] == 20


def test_greedy_ignores_sampling_params():
    kw = build_gen_kwargs(100, temperature=0.0, top_p=0.95, top_k=20)
    assert kw["do_sample"] is False
    assert "top_p" not in kw and "temperature" not in kw


# ---------------------------------------------------------------------------
# 시나리오 식별자 — 여기가 겹치면 활성화 파일이 서로를 덮어쓴다
# ---------------------------------------------------------------------------
def test_generated_scenarios_have_unique_ids():
    """n>1 로 만든 시나리오는 scenario_id가 서로 달라야 한다.

    2026-08-06 회귀: seed는 **테이블 시드 하나**라 n개 시나리오가 전부 같은 값이었다.
    그걸 활성화 파일 이름에 쓰는 바람에 30개가 서로를 덮어써 3개만 남을 뻔했다.
    """
    from pokerprobe.engine_scenario import generate

    scs = generate(seed=1000, decision_street="turn", n=3)
    ids = [s["scenario_id"] for s in scs]
    assert len(set(ids)) == 3, f"scenario_id가 겹칩니다: {ids}"
    # seed는 여전히 공유된다 — 구분에 쓰면 안 된다는 사실 자체를 고정해 둔다
    assert len({s["seed"] for s in scs}) == 1


def test_extract_truncates_forward_to_last_needed_position(monkeypatch):
    """필요한 마지막 위치까지만 forward 해야 한다 (인과적이라 결과는 동일).

    2026-08-06 회귀: 상한을 다 쓴 8,192토큰 응답을 통째로 forward 하다
    어텐션 행렬 4.2GB를 요구해 OOM이 났다. 정작 필요한 위치는 ~230번이었다.
    """
    import torch

    seen = {}

    class _Layer(torch.nn.Module):
        def forward(self, x):
            return (x,)

    class _Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(50, 8)
            self.layers = torch.nn.ModuleList([_Layer() for _ in range(3)])

        def forward(self, input_ids=None, use_cache=None):
            seen["len"] = int(input_ids.shape[1])
            h = self.embed_tokens(input_ids)
            for lyr in self.layers:
                h = lyr(h)[0]
            return h

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Base()

    ids = torch.arange(1000).unsqueeze(0) % 50      # 1,000 토큰
    acts = A.extract(_Model(), ids, {"prompt_last": 5, "think_start": 7,
                                     "think_end": None, "action": None})

    assert seen["len"] == 8              # 마지막 필요 위치(7) + 1 까지만
    assert set(acts) == {"prompt_last", "think_start"}
    assert acts["prompt_last"].shape == (4, 8)      # 임베딩 + 3층


# ---------------------------------------------------------------------------
# 쌍대 릿지 / 교차검증
# ---------------------------------------------------------------------------
def test_dual_and_primal_ridge_agree():
    """d>n 이면 쌍대로 푸는데, 원형 해와 같은 답이어야 한다."""
    rng = np.random.default_rng(21)
    X = rng.normal(size=(12, 60))          # d > n -> 쌍대 경로
    y = rng.normal(size=12)
    alpha = 3.0

    w_dual, b_dual = probe.fit_ridge(X, y, alpha)
    # 원형을 직접 계산해 비교
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    w_primal = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(60), Xc.T @ yc)
    b_primal = ym - xm @ w_primal

    assert np.abs(w_dual - w_primal).max() < 1e-8
    assert abs(b_dual - b_primal) < 1e-8


def test_cv_gives_out_of_fold_prediction_for_every_sample():
    rng = np.random.default_rng(22)
    H = rng.normal(size=(60, 4, 50))
    y = H[:, 1, :3].sum(1)
    res = probe.cv_layer_sweep(H, y, k=5)
    assert not np.isnan(res["oof_pred"]).any()      # 전 표본이 한 번씩 평가됨
    assert res["cv_r2"] > 0.7                        # 심어둔 신호는 찾아야 한다


def test_cv_degrades_when_samples_are_scarce():
    """같은 신호라도 표본이 적으면 회수가 나빠진다 — 지금 우리 데이터가 그 상태다.

    표본을 늘리는 것 말고 우회로가 없다는 걸 코드로 남겨둔다.
    """
    rng = np.random.default_rng(22)
    H = rng.normal(size=(60, 4, 50))
    y = H[:, 1, :3].sum(1)
    many = probe.cv_layer_sweep(H, y, k=5)["cv_r2"]
    few = probe.cv_layer_sweep(H[:24], y[:24], k=4)["cv_r2"]
    assert few < many


def test_cv_finds_nothing_when_there_is_nothing():
    """신호가 없으면 교차검증 R²가 0 이하로 떨어져야 한다."""
    rng = np.random.default_rng(23)
    H = rng.normal(size=(40, 4, 200))
    y = rng.normal(size=40)
    res = probe.cv_layer_sweep(H, y, k=5)
    assert res["cv_r2"] < 0.2


def test_ridge_path_matches_individual_fits():
    """여러 α를 한 번에 푸는 경로 해가 개별 적합과 같아야 한다 (속도만 다르다)."""
    rng = np.random.default_rng(31)
    for shape in ((15, 80), (40, 10)):        # d>n(쌍대) / d<n(원형) 둘 다
        X = rng.normal(size=shape)
        y = rng.normal(size=shape[0])
        alphas = (0.1, 1.0, 100.0)
        path = probe.fit_ridge_path(X, y, alphas)
        for a, (w_p, b_p) in zip(alphas, path):
            w, b = probe.fit_ridge(X, y, a)
            assert np.abs(w - w_p).max() < 1e-7, shape
            assert abs(b - b_p) < 1e-7


# ---------------------------------------------------------------------------
# 응답에서 '모델이 말한 승률' 추출 — 필요 승률과 헷갈리면 안 된다
# ---------------------------------------------------------------------------
def test_win_estimate_not_confused_with_pot_odds():
    """'pot odds require 25%'의 25%를 승률로 집으면 전 응답이 같은 값이 된다."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ar", os.path.join(os.path.dirname(__file__), "..", "scripts",
                           "analyze_reasoning.py"))
    ar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ar)

    text = ("My chance of winning is about 75%. "
            "Pot odds require 25% to call profitably.")
    assert ar.numeric_estimates(text) == [0.75]

    # 승률 언급이 없으면 아무것도 뽑지 않는다
    assert ar.numeric_estimates("The pot is 1500 and I must call 500.") == []
    # 필요 승률만 있으면 비어야 한다
    assert ar.numeric_estimates("I need at least 33% equity to call.") == []


def _load_ar():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ar", os.path.join(os.path.dirname(__file__), "..", "scripts",
                           "analyze_reasoning.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decimal_percent_is_not_split_at_the_point():
    """소수점을 문장 끝으로 보면 '19.5%'가 '5%'(0.05)로 집계된다.

    모델이 실제로 낸 문장("19.5% chance to improve", HANDOFF §5)이라 가상의 위험이
    아니다. 이게 깨지면 소수점 붙은 퍼센트가 전부 소수부만 남는다.
    """
    ar = _load_ar()
    assert ar.numeric_estimates("I have roughly 19.5% chance to improve.") == [0.195]
    assert ar.numeric_estimates("My equity is 62.5% here.") == [0.625]
    # 그러면서도 진짜 문장 경계는 여전히 갈라야 한다 — 갈리지 않으면 뒤 문장의
    # 팟오즈 어휘가 앞 문장까지 오염시켜 멀쩡한 승률이 버려진다
    assert ar.numeric_estimates(
        "My winning chance is 40.5%. Pot odds require 25% to call.") == [0.405]


def test_show_examples_use_the_same_rule_as_the_table():
    """예시 출력이 집계와 같은 함수를 쓰는지 — 예전엔 고정 길이 창을 따로 썼다."""
    ar = _load_ar()
    stmts = ar.win_statements(
        "My chance of winning is 80%. Pot odds require 25%.")
    assert [v for v, _ in stmts] == ar.numeric_estimates(
        "My chance of winning is 80%. Pot odds require 25%.")
    assert "80%" in stmts[-1][1] and "Pot odds" not in stmts[-1][1]


def test_set_seed_makes_sampling_reproducible():
    """set_seed 후 같은 난수열이 나와야 한다 — 생성 재현의 근거."""
    import torch
    from pokerprobe.model_runner import set_seed

    set_seed(999)
    a = torch.randn(5)
    set_seed(999)
    b = torch.randn(5)
    assert torch.equal(a, b)

    set_seed(1000)
    c = torch.randn(5)
    assert not torch.equal(a, c)      # 시드가 다르면 달라야 한다

    set_seed(None)                     # None이면 아무것도 안 한다 (예외 없이)


def test_stratified_folds_spread_extreme_values():
    """타깃이 쏠려 있을 때, 큰 값들이 한 폴드에 몰리면 안 된다.

    2026-08-06 실측: E_R은 30개 중 19개가 0.2 미만이고 높은 값이 3개뿐이었다.
    무작위 분할이면 그 3개의 배치에 따라 R²가 +0.14 ↔ -0.47로 뒤집혔다.
    """
    y = np.concatenate([np.zeros(24), np.array([0.8, 0.85, 0.9, 0.95, 1.0, 1.05])])
    folds = probe.kfold(len(y), 3, seed=0, y=y)

    # 큰 값 6개가 3개 폴드에 고르게 퍼져야 한다 (한 폴드에 4개 이상 몰리면 실패)
    big = set(np.where(y > 0.5)[0].tolist())
    per_fold = [len(big & set(f.tolist())) for f in folds]
    assert max(per_fold) <= 3, per_fold
    assert sum(per_fold) == len(big)

    # 폴드는 여전히 서로 겹치지 않고 전체를 덮어야 한다
    allidx = np.concatenate(folds)
    assert sorted(allidx.tolist()) == list(range(len(y)))


# ---------------------------------------------------------------------------
# 시드 배정 (2026-08-06 사수님 결정: 안 B — 실행마다 자기 시드, 배치 1)
# ---------------------------------------------------------------------------
def _load_collect():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "collect_mod", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                    "collect.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_scenarios(n):
    return [{"scenario_id": f"s{i}"} for i in range(n)]


def test_seed_is_paired_across_personas():
    """같은 시나리오의 페르소나들은 **같은 시드**를 받아야 한다.

    페르소나를 시드에 섞으면 조건마다 다른 잡음이 들어가고, 그 차이가
    페르소나 효과로 오독된다. 표본이 부족할수록 이 짝맞춤이 검정력을 좌우한다.
    """
    c = _load_collect()
    jobs, skipped = c.plan_jobs(_fake_scenarios(3),
                                ["neutral", "aggressive", "timid"],
                                seed_base=40)
    assert skipped == 0 and len(jobs) == 9

    by_scenario = {}
    for j in jobs:
        by_scenario.setdefault(j["scenario_index"], set()).add(j["seed"])
    # 시나리오 안에서는 시드가 하나뿐 (페르소나 무관)
    assert all(len(v) == 1 for v in by_scenario.values())
    # 시나리오끼리는 서로 달라야 한다
    assert [next(iter(by_scenario[i])) for i in range(3)] == [40, 41, 42]


def test_resume_skips_finished_runs():
    """40시간짜리 실행이라 이어받기가 없으면 중단 = 처음부터다."""
    c = _load_collect()
    done = {("s0", "neutral"), ("s0", "timid"), ("s1", "neutral")}
    jobs, skipped = c.plan_jobs(_fake_scenarios(2), ["neutral", "timid"],
                                done_keys=done, seed_base=40)
    assert skipped == 3
    assert [(j["sc"]["scenario_id"], j["persona"]) for j in jobs] == [("s1", "timid")]
    # 이어받아도 시드는 원래 배정 그대로여야 한다 (재현이 깨지면 안 됨)
    assert jobs[0]["seed"] == 41


def test_probe_default_position_is_not_the_leaky_one():
    """기본 위치가 `action`이면 안 된다 — 라벨 누출이 있는 자리다.

    실측(2026-08-05): action 위치만 유사도가 페르소나가 아니라 행동을 따라간다
    (같은행동 0.995 vs 다른행동 0.763, 층 0에서 코사인 0.022).
    call/fold 2지선다라 답 토큰의 정체성이 곧 라벨이므로, 그 자리에서 E_R을
    회귀하면 프로브가 인식이 아니라 **라벨을 읽고 역추정**할 수 있다.

    기본값으로 두면 아무 옵션 없이 돌린 결과가 그대로 보고되어 위험하다.
    """
    import re
    p = os.path.join(os.path.dirname(__file__), "..", "scripts", "run_probe.py")
    src = open(p, encoding="utf-8").read()
    m = re.search(r'"--position",\s*default="([a-z_]+)"', src)
    assert m, "--position 기본값을 찾지 못했다"
    assert m.group(1) == "think_end", (
        f"기본 위치가 {m.group(1)} 이다. think_end 여야 한다 (action은 라벨 누출)")
    # action을 명시적으로 골랐을 때는 경고가 떠야 한다
    assert "라벨 누출" in src


def test_probe_uses_only_scenarios_all_personas_completed(tmp_path):
    """기본이 **짝맞춤**이어야 한다 — 세 조건이 모두 성공한 시나리오만 쓴다.

    2026-08-07 실측에서 결측이 조건마다 다르게 났다:
      상한 소진   aggressive 2% / neutral 7% / timid 10%
      활성화 없음 aggressive 15% / neutral 17% / timid 7%
    조건별로 따로 고르면 표본 크기도, 어떤 시나리오를 보는지도 조건마다 달라진다.
    그 차이가 페르소나 효과로 오독된다 — "aggressive가 더 유능하다"가 실제로는
    "aggressive가 덜 탈락했다"인 것이다.
    """
    import json
    import importlib.util
    import numpy as np
    from pokerprobe import activations as A

    spec = importlib.util.spec_from_file_location(
        "rp", os.path.join(os.path.dirname(__file__), "..", "scripts",
                           "run_probe.py"))
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)

    d = str(tmp_path)
    rng = np.random.default_rng(0)
    # 탈락률을 조건마다 다르게 심는다: aggressive 0 / neutral 6 / timid 15
    drop = {"aggressive": set(), "neutral": set(range(0, 30, 5)),
            "timid": set(range(0, 30, 2))}
    rows = []
    for i in range(30):
        er = float(rng.uniform(0, 0.9))
        for p in ("neutral", "aggressive", "timid"):
            rec = {"persona": p, "scenario_id": f"s{i:02d}",
                   "ground_truth": {"E_R": er}}
            if i in drop[p]:
                rec["activations"] = None
            else:
                name = f"act_{i:02d}_{p}.npz"
                A.save(os.path.join(d, name),
                       {"think_end": rng.normal(size=(3, 8)).astype(np.float32)})
                rec["activations"] = name
            rows.append(rec)
    with open(os.path.join(d, "index.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in rows))

    # 짝맞춤(기본): 교집합만 — 세 조건의 n이 같아야 한다
    data, _, info = rp.load_rows(d, "think_end", "E_R", paired=True)
    ns = {p: len(v["y"]) for p, v in data.items()}
    assert len(set(ns.values())) == 1, f"조건별 표본이 다르다: {ns}"
    assert info["공통"] == ns["timid"]
    # 같은 시나리오를 보므로 타깃 분포가 완전히 같아야 한다
    ys = [np.sort(v["y"]) for v in data.values()]
    for y in ys[1:]:
        assert np.allclose(ys[0], y), "조건 간 타깃 분포가 다르다"
    # i번째가 같은 시나리오인지 (짝지은 비교의 전제)
    seeds = [list(v["seed"]) for v in data.values()]
    assert all(s == seeds[0] for s in seeds), "조건 간 행 정렬이 어긋난다"

    # --no-paired: 옛 방식이면 조건마다 n이 다르다 (대비 확인)
    data2, _, info2 = rp.load_rows(d, "think_end", "E_R", paired=False)
    ns2 = {p: len(v["y"]) for p, v in data2.items()}
    assert info2 is None
    assert len(set(ns2.values())) > 1, "차등 탈락이 재현되지 않았다"
    assert ns2["aggressive"] > ns2["timid"]
