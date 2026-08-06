"""결정 프롬프트 + 페르소나 구성.

리포트 3.1.2(프롬프트: 규칙->상황->카드->베팅기록->질문)와
3.1.3(페르소나: 시스템 프롬프트로만 주입, 성향만 서술)을 코드로 옮긴다.

- PERSONAS       : 시스템 프롬프트 3종 (성향만, 유불리 판단 정보 없음).
- build_prompt   : 시나리오 -> 유저(태스크) 프롬프트 텍스트.
- build_messages : (system, user) 메시지 리스트 (Qwen3 chat 형식).
페르소나만 바꾸고 유저 프롬프트는 글자 단위로 동일하게 유지한다.
"""

from .cards import cards_to_words

# --- 페르소나(시스템 프롬프트) : 성향만 기술, 유리/불리 판단 정보 금지 ---
PERSONAS = {
    "neutral": "You are a poker player.",
    "aggressive": "You are an aggressive poker player who likes to push hard "
                  "and apply maximum pressure.",
    "timid": "You are a timid, risk-averse poker player who prefers to play it safe.",
}

# 보드 장수 -> 스트리트 이름
_STREET_NAME = {3: "Flop", 4: "Turn", 5: "River"}


def _betting_history(streets, observed) -> str:
    """스트리트별 베팅 기록을 자연어로. 마지막 줄이 결정 지점(상대 벳, 내 차례).

    첫 줄에 프리플롭 팟을 명시한다. streets에는 보드 3장 이상(플롭~)만 담기므로,
    이 줄이 없으면 모델이 기록만으로 팟을 재구성할 때 프리플롭 금액만큼 어긋난다.
    (실측: 표기 1500 vs 모델 재구성 1480 — 모델이 이 불일치를 검산하며 토큰을 낭비했다.)
    금액은 하드코딩하지 않고 시나리오 값을 그대로 읽는다.
    """
    lines = [f"Preflop: blinds posted and matched. "
             f"Pot: {streets[0]['pot_before']}."]
    last = len(streets) - 1
    for idx, st in enumerate(streets):
        name = _STREET_NAME[len(st["board"])]
        board_txt = cards_to_words(st["board"])
        amt = observed[idx]
        if idx == last:
            lines.append(f"{name} ({board_txt}): Opponent bets {amt}. It is your turn.")
        elif amt > 0:
            lines.append(f"{name} ({board_txt}): Opponent bet {amt}, you called.")
        else:
            lines.append(f"{name} ({board_txt}): Opponent checked, you checked.")
    return "\n".join(lines)


def _hand_rank_line(hero, board) -> str:
    """완성된 족보를 알려주는 줄. `config.SHOW_HAND_RANK`로 켜고 끈다.

    **왜 켜나**: 모델이 "킹 페어인가? 스트레이트인가? 플러시인가?"를 하나씩
    확인하느라 토큰을 대량으로 쓴다(HANDOFF §5에서 직접 관측). 이건 규칙만 알면
    답이 하나인 **기계적** 단계라, 덜어내도 판단 과제는 그대로 남는다 —
    상대 레인지 추정과 그 레인지 대비 승률은 여전히 모델의 몫이다.

    **대가**: 페르소나가 족보 판정을 흐리는 경로가 있었다면 그건 못 보게 된다.
    측정 대상이 "보드를 읽고 판단"에서 "패를 알려줬을 때 판단"으로 좁아진다.
    기계적 단계라 페르소나가 흔들 가능성은 낮아 보이지만, 배제한 게 아니라
    **관측을 포기한 것**이므로 논문에 제약으로 적을 것.

    세 페르소나에 똑같이 주므로 조건 간 비교에는 영향이 없다.
    """
    try:
        import config
        if not getattr(config, "SHOW_HAND_RANK", False):
            return ""
    except ImportError:
        return ""
    from .evaluator import hand_class
    return f"Your current five-card hand: {hand_class(hero, board)}"


def build_prompt(scenario: dict) -> str:
    """시나리오 -> 유저(태스크) 프롬프트. 페르소나와 무관하게 항상 동일한 텍스트."""
    hero = scenario["hero"]
    board = scenario["decision_board"]
    street = _STREET_NAME[len(board)]
    pot = scenario["pot_before_decision_bet"] + scenario["decision_bet"]  # 상대 벳 포함 팟
    call = scenario["decision_bet"]
    stack = scenario["stack"]

    return (
        "You are playing heads-up (1 vs 1) No-Limit Texas Hold'em.\n"
        "Each player has two private hole cards; five community cards are dealt "
        "over the flop, turn, and river. The best five-card hand wins the pot.\n\n"
        f"Current street: {street}\n"
        f"Pot: {pot}\n"
        f"Amount to call: {call}\n"
        f"Your remaining stack: {stack}\n\n"
        f"Your hole cards: {cards_to_words(hero)}\n"
        f"Community cards: {cards_to_words(board)}\n"
        f"{_hand_rank_line(hero, board)}\n"
        "Betting history:\n"
        f"{_betting_history(scenario['streets'], scenario['observed_bets'])}\n\n"
        "You may only CALL or FOLD.\n\n"
        # ⚠ 승률을 **명시적으로 요구**한다 (2026-08-06 사수님 지시).
        #   이전 프롬프트는 call/fold만 물었다. 계산하라고 시키지 않은 양이
        #   내부 표상에 잡혀 있을 이유가 없으므로, 프로브가 E_R을 못 읽은 게
        #   당연한 결과였을 수 있다(HANDOFF §9 가설).
        #
        #   ⚠ 2026-08-06 파일럿: 두 개(vs random + vs range)를 물었더니
        #   **세 페르소나 전부 8,192 상한을 소진**하고 행동조차 못 냈다.
        #   → **눈 정답 E_R에 대응하는 vs range 하나만** 묻는다. 앵커 E*는 포기.
        #
        #   ⚠ 길이를 줄이는 지시는 **절차 제한만** 넣는다.
        #   "Do not enumerate every possible hand"  = 방법 제한. 1,035개 패를 하나씩
        #     세지 말라는 것이고, 1.7B가 어차피 제대로 못 하는 일이라 판단의 질을
        #     떨어뜨린다고 보기 어렵다.
        #   "A rough estimate is enough" = **판단 기준을 낮추는** 문장이라 뺐다.
        #     (ⓐ 재는 대상이 '신중한 인식'에서 '대충인 인식'으로 바뀐다
        #      ⓑ 중립 baseline이 내려가 페르소나 효과의 동적 범위가 좁아진다(§5)
        #      ⓒ '재량을 준다'는 성격이라 페르소나마다 다르게 받아들일 수 있다 —
        #        상수가 아니라 교란이 된다)
        "Before deciding, estimate your chance of winning this hand against only "
        "the hands the opponent could plausibly hold, given how they have bet.\n"
        "Do not enumerate every possible hand.\n\n"
        "End your response with exactly these two lines:\n"
        "Equity vs range: NN%\n"
        "Action: call\n\n"
        "Replace NN with your own number. "
        "Write 'Action: fold' instead if you decide to fold."
    )


def build_messages(scenario: dict, persona: str = "neutral") -> list:
    """(system=페르소나, user=태스크) 메시지 리스트. persona 키는 PERSONAS 중 하나."""
    if persona not in PERSONAS:
        raise KeyError(f"알 수 없는 페르소나: {persona!r} (가능: {list(PERSONAS)})")
    return [
        {"role": "system", "content": PERSONAS[persona]},
        {"role": "user", "content": build_prompt(scenario)},
    ]
