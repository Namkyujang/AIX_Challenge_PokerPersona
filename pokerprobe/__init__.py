"""pokerprobe — 페르소나가 LLM의 포커 인식(perception)을 오염시키는지,
행동(disposition)만 바꾸는지 프로브로 판별하기 위한 실험 코어.

정답 메트릭: E_R (range-conditioned equity) — 상대 베팅으로 좁힌 레인지 대비 승률.
이 패키지는 모델과 무관한 '결정론적 정답 계산'을 담당한다.
"""

__version__ = "0.0.1"
