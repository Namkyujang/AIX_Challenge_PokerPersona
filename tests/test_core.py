"""핵심 코어 단위 테스트.

가장 중요한 것: 진짜 상대 패가 항상 생존 레인지에 포함되는가(자기일관성).
"""

from pokerprobe.opponent_model import bet_ratio
from pokerprobe.groundtruth import required_equity, compute
from pokerprobe.scenario import generate


def test_bet_ratio_thresholds():
    # π 테이블 경계값
    assert bet_ratio(0.49) == 0.0
    assert bet_ratio(0.50) == 0.5
    assert bet_ratio(0.69) == 0.5
    assert bet_ratio(0.70) == 1.0
    assert bet_ratio(0.84) == 1.0
    assert bet_ratio(0.85) == 2.0
    assert bet_ratio(0.99) == 2.0


def test_required_equity_example():
    # 리포트 예시: pot_before=100, bet=50 -> 50/(150+50) = 0.25
    assert abs(required_equity(100, 50) - 0.25) < 1e-9


def test_self_consistency_turn():
    # 진짜 상대 패는 항상 생존 레인지에 있어야 한다 (턴 결정).
    for seed in (1, 7, 42):
        sc = generate(seed=seed, decision_street="turn", strength_iters=150)
        gt = compute(sc, iters_eq=800)
        assert gt["opp_in_survivors"], f"seed {seed}: 진짜 패가 생존 레인지에 없음"
        assert gt["range_survivors"] >= 1


def test_self_consistency_river():
    # 리버 결정에서도 자기일관성 성립 (리버 승률은 정확값).
    sc = generate(seed=3, decision_street="river", strength_iters=150)
    gt = compute(sc)
    assert gt["opp_in_survivors"]
    assert 0.0 <= gt["E_star"] <= 1.0
    assert 0.0 <= gt["E_R"] <= 1.0
    assert gt["optimal_action_ER"] in ("call", "fold")


def test_engine_self_consistency():
    # ★ 엔진(pokercommunity)으로 만든 시나리오도 자기일관 성립해야 한다.
    #   상대(PiBot)가 π로 벳 -> 그 벳을 π로 역추적 -> 진짜 상대 패가 생존 레인지에.
    from pokerprobe.engine_scenario import generate as engine_generate
    for street in ("turn", "river"):
        scs = engine_generate(seed=1, decision_street=street, n=3, strength_iters=150)
        for sc in scs:
            gt = compute(sc, iters_eq=800)
            assert gt["opp_in_survivors"], f"{street}: 진짜 상대 패가 생존 레인지에 없음"
            assert gt["range_survivors"] >= 1
            # 엔진 히스토리는 멀티스트리트여야 한다 (플롭부터)
            assert len(sc["streets"]) == len(sc["observed_bets"]) >= 2
