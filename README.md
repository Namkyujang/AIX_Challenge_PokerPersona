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

- **Qwen3-4B-Thinking-2507** — reasoning 모델 / ≤4B / 유명 (사수님 조건 3개 충족).
- hidden state 추출이 필요하므로 **HuggingFace transformers** 사용
  (`output_hidden_states=True`). Ollama는 활성화를 노출하지 않아 프로브 불가.
- Apple Silicon은 MPS 백엔드로 로컬 구동.

---

## 구조

```
pokerprobe/
  cards.py           # 카드 표현 / 자연어 변환 / 남은 덱          [완료]
  evaluator.py       # 7장 족보 평가 (eval7)                     [완료]
  strength.py        # 패 세기 S(결정론) + 승률(E*/E_R 공용)     [완료]
  opponent_model.py  # π 규칙 + 관측 베팅으로 레인지 역추적       [완료]
  scenario.py        # 콜/폴드 상황 생성기                        [작업중]
  groundtruth.py     # E*, E_R, 필요승률, 정답 행동              [예정]
  prompt.py          # 결정 프롬프트 + 페르소나                   [예정]
tests/               # 자기일관성 등 단위 테스트                  [예정]
scripts/             # 데모 / 시나리오 생성 / 프로브 파이프라인   [예정]
```

---

## 설치 / 실행

```bash
pip install -r requirements.txt
# (정답 코어만 쓰려면 eval7, numpy 만으로 충분)
pytest                 # 테스트 (자기일관성 검증 포함, 예정)
python scripts/demo.py # 시나리오 하나 생성 + 정답 + 프롬프트 출력 (예정)
```

## 상태

- ✅ 결정론적 정답 코어 (cards / evaluator / strength / opponent_model)
- 🚧 시나리오 생성 · 정답 계산 · 프롬프트
- ⬜ 모델 hidden state 추출 · 선형 프로브 학습 · 경로 판정
