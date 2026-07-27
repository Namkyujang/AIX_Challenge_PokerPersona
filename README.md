# AIX_Challenge_PokerPersona

**Perception or Disposition? Probing Whether Personas Corrupt an LLM's Beliefs or Only Shift Its Actions in Poker**

페르소나(성향) 주입이 LLM의 포커 콜/폴드 결정을 바꿀 때, 그 변화가
**상황을 보는 눈(내부 인식, competence)**이 흐려진 탓인지,
**눈은 멀쩡한데 손(행동, disposition)만 밀린** 탓인지를
객관적 정답에 대어 결정 단위로 가려낸다.

- 내부 인식은 마지막 토큰 hidden state에 **선형 프로브**를 꽂아 읽는다.
- 행동은 모델의 실제 콜/폴드.
- 둘 다 **객관적 정답**에 견준다.

---

## 정답 메트릭: E_R (range-conditioned equity)

기존 raw equity `E*`는 상대 패를 **균등 랜덤**으로 두고 승률을 계산해
프롬프트에 들어간 **베팅 기록을 통째로 버린다**. 그래서 모델이 "상대의 큰 벳 = 강한 패"로
합리적으로 읽어 내부 승률을 낮출수록 오히려 정답에서 멀어져 보이는 모순이 생긴다.

**E_R**은 이를 고친다:
1. 규칙 π로 상대 패 세기 `S`를 벳 금액에 매핑한다. (생성 방향)
2. 관측된 벳 금액 열과 일치하는 상대 패만 남긴다. (역추적 → 좁힌 레인지)
3. 그 레인지 대비 내 승률을 낸다. = **E_R**.

같은 π를 생성·채점 양쪽에 쓰므로 **자기일관적**이다 (Loki/Poki 계보의
range-conditioned equity를, 벳 사이즈 역함수로 결정론화한 것).

정답은 **쌍**으로 본다:
- **눈(perception)** = E_R (0~1 스칼라, 프로브 타깃)
- **손(action)** = pot-odds `EV_call` 부호 (필요승률 `α = bet/(pot+call)`)
- **앵커** = raw `E*` (가정 없는 대조)

> 📖 **개념이 헷갈리면** [`docs/CONCEPTS.md`](docs/CONCEPTS.md) 참고 —
> S / E\* / E_R 세 값의 차이, equity를 왜 두 개 계산하나, 세기·승률 계산법,
> 자기일관성(π로 생성·채점) 등을 문답으로 정리해 두었다.

---

## 모델

- 계열: **Qwen3** (reasoning / ≤4B / 유명 — 사수님 조건 충족).
- **작은 모델로 먼저 진행**(빠른 반복): 기본 `Qwen/Qwen3-1.7B`.
  `config.py`의 `MODEL_NAME` 한 줄로 0.6B(최속)/1.7B/4B 전환.
- hidden state 추출이 필요하므로 **HuggingFace transformers** 사용
  (`output_hidden_states=True`). Ollama는 활성화를 노출하지 않아 프로브 불가.
- **모든 모델 응답을 기록**한다 (`config.LOG_ALL_RESPONSES`,
  `outputs/responses.jsonl` — 응답 원문 전체 + 파싱 행동 + 정답 함께 저장).
- 설정은 모두 [`config.py`](config.py)에서 관리.

---

## 구조

```
pokerprobe/
  cards.py           # 카드 표현 / 자연어 변환 / 남은 덱          [완료]
  evaluator.py       # 7장 족보 평가 (treys)                     [완료]
  strength.py        # 패 세기 S(결정론) + 승률(E*/E_R 공용)     [완료]
  opponent_model.py  # π 규칙(pi_bump 공유) + 레인지 역추적       [완료]
  engine/            # pokercommunity 포커 엔진 (풀 NLH)          [완료]
  pi_bot.py          # π 상대봇 + 수동 기록 히어로봇              [완료]
  engine_scenario.py # ★엔진으로 상황·히스토리 생성 (주 경로)     [완료]
  scenario.py        # (레거시) π-단독 간이 생성기               [보존]
  groundtruth.py     # E*, E_R, 필요승률, 정답 행동              [완료]
  prompt.py          # 결정 프롬프트 + 페르소나                   [완료]
  model_runner.py    # Qwen3 로드 + 응답 생성/파싱               [완료]
tests/               # 자기일관성(엔진 포함) 단위 테스트          [완료]
scripts/             # 데모 / 실험 실행(응답 로깅)               [완료]
```

**시나리오 생성 = 엔진**: `engine_scenario.generate()`가 pokercommunity 엔진에
상대=`PiBot`(세기→π 벳)·히어로=`PassiveRecorder`(콜/체크만)를 앉혀 한 판을 돌리고,
턴/리버에서 상대 벳을 마주한 지점을 시나리오로 스냅샷한다. 상대 베팅이 π(invertible)
라서 E_R 역추적이 성립한다(자기일관성 테스트로 검증). 리포트 3.1.1과 일치.

---

## 설치 / 실행

```bash
python3 -m venv .venv && source .venv/bin/activate   # 가상환경 (권장)
pip install -r requirements.txt
# (정답 코어만 쓰려면 treys, numpy 만으로 충분)

python -m pytest                 # 테스트 (자기일관성 검증 포함) → 4 passed
python scripts/demo.py 42 river  # 시나리오 생성 + 정답 + 프롬프트 출력
```

## 스모크 테스트 (LLM 미포함, 정답 계산 코드만)

모델을 붙이기 전에, 정답 계산 코드가 도는지 무작위 **시나리오 1건**으로 확인한 결과다.
**연구 결과가 아니라 코드 동작 확인**이며, 메트릭이 설계대로 동작함을 보여준다.

> **시나리오란?** 내가 콜/폴드를 정해야 하는 순간의 스냅샷 하나 —
> 내 패 · 보드 · 지금까지의 베팅 기록 · 팟/콜 금액을 담는다.
> 나중에 이 시나리오 하나가 **LLM에게 줄 프롬프트 1개**가 된다 (= 실험 데이터 1건).

**seed 48 (river)** — 무작위로 배분된 한 판:

| 항목 | 값 |
|---|---|
| 내 패 | A♦ 4♠ (보드 88과 합쳐 8원페어 + A 키커) |
| 보드 | 8♣ 6♣ 8♦ 7♠ Q♥ |
| 베팅 기록 | 플롭 체크 · 턴 체크 · 리버 팟사이즈 벳(20) |
| 팟 / 콜 | 20 / 20 (필요승률 0.333) |

| 정답 | 값 | 행동 |
|---|---|---|
| E\* (균등, 앵커) | 0.403 | call |
| E_R (베팅 반영) | 0.000 | **fold** |

→ 상대가 조용히 있다가 리버에 크게 벳 → 그 베팅과 일치하는 패만 남기면(생존 레인지 990→74),
내 8원페어는 전부 짐. **베팅을 반영하니 정답이 call→fold로 뒤집힌다.**
(자기일관성 True = 상대 진짜 패가 생존 74개 안에 있음). E_R 채택 근거가 코드 레벨에서 재현됨.

**이게 나타내지 *않는* 것**: 모델(LLM)에 대한 결과가 아니다(LLM 미포함).
코드가 설계대로 도는지 확인한 것일 뿐 발견·연구결과가 아니며, n=1이라 통계적 의미도 없다.

## 상태

| 단계 | 모듈 / 산출물 | 상태 |
|---|---|---|
| 카드 · 족보 평가 | `cards`, `evaluator` | ✅ |
| 세기 · 승률 (E\*/E_R) | `strength`, `opponent_model`, `groundtruth` | ✅ |
| 시나리오 생성 | `scenario` | ✅ |
| 프롬프트 · 페르소나 | `prompt` | ✅ |
| 테스트 · 데모 | `tests`, `scripts/demo` | ✅ 코드검증 완료 |
| 모델 hidden state 추출 | (다음 단계) | ⬜ |
| 선형 프로브 학습 | (다음 단계) | ⬜ |
| 경로 판정 (눈/손) | (다음 단계) | ⬜ |
