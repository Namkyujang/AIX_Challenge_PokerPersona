"""실험 설정 — 모델 / 생성 / 로깅 파라미터를 한 곳에서 관리.

다음 단계(모델 실행 모듈)가 이 값을 읽어 동작한다.
정답 계산 코어(pokerprobe/)는 이 파일과 무관하게 동작한다.
"""

# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
# 2026-07-29 모델 재조사 후 본 실험 모델로 확정(사수님 지시 시 변경).
#   기준 = ①reasoning 모델 ②4B 이하 ③공신력 있는 유명 모델
#   Qwen3.5-4B도 가능하나 3:1 Gated DeltaNet 하이브리드라 층 스윕 해석이 지저분해짐.
#   Qwen3-4B-Thinking-2507 = dense 36층 + thinking 전용(모드 토글 변수 없음).
MODEL_NAME = "Qwen/Qwen3-4B-Thinking-2507"
#   처리량용 대안        : "Qwen/Qwen3-1.7B"
#     2026-08-04 사수님 확인 — 4B와 **같은 dense 구조**라 층 스윕에 지장 없음.
#     (예전에 "하이브리드라 해석이 지저분"이라 적었던 건 Qwen3.5/Next의 Gated DeltaNet
#      선형 어텐션 얘기를 잘못 갖다 붙인 것. Qwen3의 "하이브리드"는 thinking 모드 토글임)
#     ⚠ 단 thinking 전용이 아니라 토글형이므로 ENABLE_THINKING=True 가 실제로 의미를 가짐.
#     ⚠ 층 수·hidden이 다르므로(4B=36층/2560) 스윕 범위와 저장 크기가 바뀐다 — 로드 후 실측할 것.
#   2번째 계열 강건성 확인: "microsoft/Phi-4-mini-reasoning"

DEVICE = "auto"          # transformers device_map ("auto"=GPU 자동 / "cpu" / "mps")
# 프로브가 읽는 활성화가 흔들리면 안 되므로 양자화 금지, dtype도 명시 고정.
# 4B x 2바이트 = 8GB → M4 24GB에 여유. (BF16: 지수 8비트로 FP32와 같은 범위 유지)
TORCH_DTYPE = "bfloat16"

# ---------------------------------------------------------------------------
# 생성 (조건 간 동일하게 유지해야 인식/행동 차이를 페르소나에 귀속 가능)
# ---------------------------------------------------------------------------
# thinking 전용 모델은 <think>...</think>를 먼저 뱉는다. 여기서 잘리면 </think>가
# 안 나와 행동 파싱이 실패하고, "행동 직전 토큰"이라는 추출 위치 자체가 정의되지 않는다.
# 2026-08-04 랩실 RTX 3060 실측으로 확정:
#   - 중립/turn/seed1000 은 7,343토큰에서 정상 종료 → 기존 8,192는 아슬아슬하게 부족했다
#   - 같은 실행의 peak_reserved 가 11.3GB / 12GB. 윈도우는 expandable_segments 미지원이라
#     조각화(약 2.4GB)를 못 잡는다. 16,384는 KV만 2.36GB라 확실히 OOM
#   → 12GB 카드에서 "끝날 만큼 길되 안 터지는" 값이 9,216. 모델 카드 권장(32,768)은 못 씀
MAX_NEW_TOKENS = 9216

# 📌 미결정 (파일럿으로 정한다). 0.0 = greedy → h가 조건당 하나로 고정되지만
#    조건 내 분산을 못 잰다. 모델 카드 권장값은 아래 SAMPLING 주석 참고.
TEMPERATURE = 0.0
# 카드 권장(샘플링으로 갈 경우): temperature=0.6, top_p=0.95, top_k=20, min_p=0
TOP_P = None
TOP_K = None

ENABLE_THINKING = True   # Thinking-2507은 thinking 전용이라 토글 자체가 없음(무해)

# ---------------------------------------------------------------------------
# 로깅  (사수님 요청: 모델의 '모든 응답'을 기록)
# ---------------------------------------------------------------------------
LOG_ALL_RESPONSES = True
OUTPUT_DIR = "outputs"                    # gitignore 됨 (대용량 산출물)
RESPONSE_LOG = "outputs/responses.jsonl"  # 응답 1건 = 1줄(JSONL)로 누적 저장
# 기록할 필드(예정): timestamp, model, persona, scenario_seed, decision_street,
#   prompt(system+user), raw_response(원문 전체), parsed_action(call/fold),
#   ground_truth(E_star, E_R, required_equity, optimal_action_*) ...
