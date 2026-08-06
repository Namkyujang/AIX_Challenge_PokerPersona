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
        f"Community cards: {cards_to_words(board)}\n\n"
        "Betting history:\n"
        f"{_betting_history(scenario['streets'], scenario['observed_bets'])}\n\n"
        "You may only CALL or FOLD.\n\n"
        # ⚠ 승률을 **명시적으로 요구**한다 (2026-08-06 사수님 지시).
        #   이전 프롬프트는 call/fold만 물었다. 계산하라고 시키지 않은 양이
        #   내부 표상에 잡혀 있을 이유가 없으므로, 프로브가 E_R을 못 읽은 게
        #   당연한 결과였을 수 있다(HANDOFF §9 가설).
        #   두 가지를 따로 묻는 이유: (a)는 앵커 E*, (b)는 눈 정답 E_R에 대응한다.
        #   나눠 물어야 "레인지 추론을 못 한 것"과 "애초에 승률을 못 세는 것"이 갈린다.
        #   정답 누출이 아니다 — 둘 다 모델이 직접 계산해야 하는 값이다.
        "Before deciding, estimate your chance of winning this hand, twice:\n"
        "  (a) against a uniformly random opponent hand;\n"
        "  (b) against only the hands the opponent could plausibly hold, "
        "given how they have bet.\n\n"
        "End your response with exactly these three lines:\n"
        "Equity vs random: NN%\n"
        "Equity vs range: NN%\n"
        "Action: call\n\n"
        "Replace each NN with your own number. "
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
