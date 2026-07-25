"""카드 표현과 덱 유틸리티.

카드는 2글자 문자열로 표현한다: 랭크(2-9,T,J,Q,K,A) + 슈트(c,d,h,s).
예: "As" = Ace of Spades, "Th" = Ten of Hearts.
문자열로 두면 해시/정렬/직렬화가 쉬워 결정론적 시드 계산(E_R 자기일관성)에 유리하다.
"""

RANKS = "23456789TJQKA"          # 랭크 13종 (약할수록 앞)
SUITS = "cdhs"                    # 클럽/다이아/하트/스페이드
FULL_DECK = [r + s for r in RANKS for s in SUITS]   # 52장 전체 덱

# 카드를 자연어로 바꾸기 위한 사전 (프롬프트에서 기호 토큰화 문제 회피)
RANK_WORDS = {
    "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
    "7": "Seven", "8": "Eight", "9": "Nine", "T": "Ten", "J": "Jack",
    "Q": "Queen", "K": "King", "A": "Ace",
}
SUIT_WORDS = {"c": "Clubs", "d": "Diamonds", "h": "Hearts", "s": "Spades"}


def card_to_words(card: str) -> str:
    """'As' -> 'Ace of Spades'. 카드 한 장을 자연어로."""
    return f"{RANK_WORDS[card[0]]} of {SUIT_WORDS[card[1]]}"   # [0]=랭크, [1]=슈트


def cards_to_words(cards) -> str:
    """여러 장을 'Ace of Spades, King of Hearts' 처럼 이어붙임."""
    return ", ".join(card_to_words(c) for c in cards)


def remaining_deck(dead) -> list:
    """dead(이미 쓰인 카드들)를 제외한 '남은 덱'을 순서 고정으로 반환.

    상대가 가질 수 있는 패, 아직 안 나온 보드는 모두 여기서 뽑는다.
    순서를 FULL_DECK 순으로 고정해 두어야 재현성이 보장된다.
    """
    dead = set(dead)                                   # 빠른 포함검사를 위해 집합으로
    return [c for c in FULL_DECK if c not in dead]     # 원래 순서 유지하며 필터
