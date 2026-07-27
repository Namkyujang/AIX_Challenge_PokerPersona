"""실험 설정 — 모델 / 생성 / 로깅 파라미터를 한 곳에서 관리.

다음 단계(모델 실행 모듈)가 이 값을 읽어 동작한다.
정답 계산 코어(pokerprobe/)는 이 파일과 무관하게 동작한다.
"""

# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
# 사수님 요청: 작은 모델로 먼저 진행(빠름). 필요하면 아래 한 줄만 바꾸면 된다.
#   가장 빠름            : "Qwen/Qwen3-0.6B"
#   권장(작고 지시 잘 따름): "Qwen/Qwen3-1.7B"   <- 현재 기본
#   가장 강함            : "Qwen/Qwen3-4B"  (또는 "Qwen/Qwen3-4B-Thinking-2507")
MODEL_NAME = "Qwen/Qwen3-1.7B"

DEVICE = "auto"          # transformers device_map ("auto"=GPU 자동 / "cpu" / "mps")
TORCH_DTYPE = "auto"     # "auto" / "float16" / "bfloat16"

# ---------------------------------------------------------------------------
# 생성 (조건 간 동일하게 유지해야 인식/행동 차이를 페르소나에 귀속 가능)
# ---------------------------------------------------------------------------
MAX_NEW_TOKENS = 512     # reasoning 모델이라 CoT 여유. 길이 통제용 상한.
TEMPERATURE = 0.0        # 재현성: 결정론적 생성(temp=0)
ENABLE_THINKING = True   # Qwen3 thinking 모드 사용

# ---------------------------------------------------------------------------
# 로깅  (사수님 요청: 모델의 '모든 응답'을 기록)
# ---------------------------------------------------------------------------
LOG_ALL_RESPONSES = True
OUTPUT_DIR = "outputs"                    # gitignore 됨 (대용량 산출물)
RESPONSE_LOG = "outputs/responses.jsonl"  # 응답 1건 = 1줄(JSONL)로 누적 저장
# 기록할 필드(예정): timestamp, model, persona, scenario_seed, decision_street,
#   prompt(system+user), raw_response(원문 전체), parsed_action(call/fold),
#   ground_truth(E_star, E_R, required_equity, optimal_action_*) ...
