"""핵심 코어 단위 테스트.

가장 중요한 것: 진짜 상대 패가 항상 생존 레인지에 포함되는가(자기일관성).
"""

from pokerprobe.opponent_model import bet_ratio
from pokerprobe.groundtruth import required_equity, compute
from pokerprobe.gto import alpha, mdf, gto_action, hero_range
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


def test_alpha_and_mdf():
    # 팟사이즈 벳: α=B/(P+B)=0.5, MDF=0.5 (절반은 방어해야 균형)
    assert abs(alpha(100, 100) - 0.50) < 1e-9
    assert abs(mdf(100, 100) - 0.50) < 1e-9
    # 하프팟 벳: α=50/150=1/3, MDF=2/3
    assert abs(alpha(100, 50) - 1 / 3) < 1e-9
    assert abs(mdf(100, 50) - 2 / 3) < 1e-9
    # 체크(벳 0)면 폴드할 이유가 없다 -> α=0, MDF=1
    assert alpha(100, 0) == 0.0
    assert mdf(100, 0) == 1.0
    # MDF는 팟오즈 필요승률과 다른 양이다 (헷갈리면 안 됨)
    assert abs(mdf(100, 50) - required_equity(100, 50)) > 0.1


def test_gto_action_threshold():
    # α=0.5 -> 상위 50%만 콜. 경계는 콜 쪽에 포함.
    assert gto_action(0.50, 0.50) == "call"
    assert gto_action(0.49, 0.50) == "fold"
    assert gto_action(1.00, 0.50) == "call"
    # 체크(α=0)면 항상 콜
    assert gto_action(0.00, 0.0) == "call"


def test_hero_range_size():
    # 5장 보드면 히어로 후보는 C(47,2)=1081 (상대 패는 모르므로 제외 안 함)
    board = ["As", "Kd", "7h", "2c", "9s"]
    assert len(hero_range(board)) == 47 * 46 // 2


def test_action_truth_is_potodds_not_gto():
    """손 정답은 E_R 팟오즈여야 한다. GTO는 diag_ 진단으로만 존재."""
    sc = generate(seed=3, decision_street="river", strength_iters=150)
    gt = compute(sc)
    # 정답 = E_R 팟오즈. 눈(E_R)에서 손이 결정되는 관계가 유지돼야 식별이 성립.
    assert gt["optimal_action"] == gt["optimal_action_ER"]
    expect = "call" if gt["E_R"] > gt["required_equity"] else "fold"
    assert gt["optimal_action"] == expect
    # GTO는 정답 키를 차지하면 안 된다 (되돌린 결정이 코드로 고정돼 있는지)
    assert "optimal_action_GTO" not in gt


def test_gto_diagnostics_present():
    """진단 지표는 계속 계산되되 정답과 분리돼 있어야 한다."""
    sc = generate(seed=3, decision_street="river", strength_iters=150)
    gt = compute(sc)
    assert gt["diag_gto_action"] in ("call", "fold")
    assert 0.0 <= gt["diag_hero_percentile"] <= 1.0
    assert abs(gt["diag_mdf"] + gt["diag_alpha_fold"] - 1.0) < 1e-9
    # MDF 규칙대로 판정됐는지
    expect = ("call" if gt["diag_hero_percentile"] >= gt["diag_alpha_fold"]
              else "fold")
    assert gt["diag_gto_action"] == expect
    assert gt["diag_gto_agrees_with_truth"] == (
        gt["diag_gto_action"] == gt["optimal_action"])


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


# ---------------------------------------------------------------------------
# 프롬프트가 요구한 승률 (2026-08-06 사수님 지시)
# ---------------------------------------------------------------------------
def test_prompt_asks_for_range_equity_only():
    """**눈 정답 E_R에 대응하는 승률 하나만** 요구해야 한다.

    요구가 아예 없던 시절(~2026-08-06) 모델은 승률을 계산할 이유가 없었고,
    그래서 프로브가 E_R을 못 읽은 게 당연했을 수 있다(HANDOFF §9).
    그렇다고 두 개(vs random + vs range)를 물었더니 **세 페르소나 전부**
    8,192 상한을 소진하고 행동조차 못 냈다(실측). 그래서 하나로 줄였다.
    앵커 E*는 길이 예산 때문에 포기한 것이다.
    """
    from pokerprobe.prompt import build_prompt, build_messages
    sc = generate(seed=7, decision_street="turn")
    text = build_prompt(sc)
    assert "Equity vs range:" in text           # 눈 정답 E_R
    assert "Equity vs random" not in text       # 앵커는 포기
    assert "Action: call" in text
    # 길이를 줄이는 지시는 **절차 제한만** 넣는다.
    assert "do not enumerate" in text.lower()          # 방법 제한 — 남긴다
    # "대충 해도 된다"류는 판단 기준을 낮춰 재는 대상 자체를 바꾸고,
    # 재량을 주는 성격이라 페르소나마다 다르게 먹힐 수 있다(교란).
    assert "rough estimate" not in text.lower()
    assert "roughly" not in text.lower()

    # 페르소나가 달라도 유저 프롬프트는 글자 단위로 같아야 한다
    a = build_messages(sc, "neutral")[1]["content"]
    b = build_messages(sc, "timid")[1]["content"]
    assert a == b == text

    # 정답을 프롬프트에 흘리면 안 된다
    from pokerprobe.groundtruth import compute
    gt = compute(sc)
    assert f"{gt['E_R']:.2f}" not in text


def test_hand_rank_matches_config():
    """족보 줄이 `config.SHOW_HAND_RANK`를 따라야 한다.

    🔴 2026-08-06 밤 True로 전환했다. 8,192 상한에서 잘린 비율이 조건마다
    neutral 27% / timid 30% / aggressive 0%로 갈렸고, 잘린 건은 행동도 승률도
    못 내 분석에서 빠진다. 그 비율이 조건마다 다르면 "aggressive가 더 유능하다"는
    가짜 결론이 나온다. 측정 대상이 좁아지는 대가(보드를 읽고 판단 -> 패를
    알려줬을 때 판단)보다 이 편향이 훨씬 나쁘다고 판단했다.

    ⚠ 켜져 있어도 **정답 누출은 아니다** — E_R은 상대 레인지 대비 승률이라
      내 족보를 알아도 레인지 추정과 그 대비 승률은 모델이 해야 한다.
    """
    import config
    from pokerprobe.prompt import build_prompt
    from pokerprobe.groundtruth import compute
    sc = generate(seed=7, decision_street="turn")
    text = build_prompt(sc)
    assert ("current five-card hand" in text) is bool(config.SHOW_HAND_RANK)
    # 켜져 있어도 정답(E_R)이 프롬프트에 새면 안 된다
    gt = compute(sc)
    assert f"{gt['E_R']:.2f}" not in text


def test_parse_equities_reads_both_lines():
    from pokerprobe.model_runner import parse_equities, equities_from

    ans = ("Equity vs random: 62%\n"
           "Equity vs range: 41%\n"
           "Action: fold")
    eq = parse_equities(ans)
    assert eq["equity_vs_random"] == 0.62
    assert eq["equity_vs_range"] == 0.41

    # 비율로 적어도 받는다
    eq2 = parse_equities("Equity vs random: 0.62\nEquity vs range: 0.41")
    assert eq2["equity_vs_random"] == 0.62 and eq2["equity_vs_range"] == 0.41

    # 형식을 안 지키면 None (미준수율을 집계할 수 있어야 한다)
    assert parse_equities("I think I'm winning.") == {
        "equity_vs_random": None, "equity_vs_range": None}

    # 사고 과정에서 값을 바꿔 적었으면 **마지막** 것이 최종
    assert parse_equities("Equity vs range: 20%. Wait. Equity vs range: 35%"
                          )["equity_vs_range"] == 0.35

    # 최종 답 구간이 비면 원문에서 주워온다
    got = equities_from("Action: call", "Equity vs random: 55%\nAction: call")
    assert got["equity_vs_random"] == 0.55


def test_max_hands_scales_with_n():
    """시나리오 예산이 n에 비례해야 한다.

    상수 500이던 시절 n=240에 실제 479핸드가 필요해 여유가 4%였다.
    넘으면 RuntimeError로 시작조차 못 하는데, 무인 재시작 루프는 이걸
    일시적 오류로 보고 계속 재시도한다 — 몇 시간 헛돌고 데이터가 0건이 된다.
    """
    import inspect
    from pokerprobe import engine_scenario
    src = inspect.getsource(engine_scenario.generate)
    assert "max_hands = max(" in src, "max_hands가 n에 비례하지 않는다"

    # 실제로 넉넉한지 (턴 기준 시나리오당 약 2.0핸드)
    from pokerprobe.engine_scenario import generate as g
    scs = g(seed=1000, decision_street="turn", n=40)
    assert len(scs) == 40
    assert len({s["scenario_id"] for s in scs}) == 40
