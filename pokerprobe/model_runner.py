"""모델 실행 모듈 — Qwen3 로드 + 한 콜/폴드 상황에 대한 응답 생성.

이번 버전은 '생성 + 파싱 + 기록'까지만 담당한다.
hidden state 추출(프로브용)은 이게 잘 도는 걸 확인한 뒤 다음 단계에서 추가한다.

torch/transformers는 함수 내부에서 import 한다 (정답 코어만 쓸 땐 무거운 의존성 회피).
"""

import re

# "Action: call" / "action - fold" 등에서 call/fold 추출
_ACTION_RE = re.compile(r"action\s*[:\-]?\s*(call|fold)", re.IGNORECASE)


def load_model(model_name: str, device: str = "auto", dtype: str = "auto"):
    """HF transformers로 모델+토크나이저 로드.

    dtype 인자명이 버전마다 다르다: transformers v5는 `dtype`,
    v4는 `torch_dtype`. 둘 다 시도해 어느 쪽에서도 돌게 한다.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    common = dict(device_map=device)   # "auto" = 가용 가속기 자동 배치 (accelerate 필요)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **common)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **common)
    model.eval()
    return model, tok


def parse_action(text: str):
    """응답에서 call/fold 추출. 'Action:' 패턴의 '마지막' 매치를 최종 결론으로."""
    matches = _ACTION_RE.findall(text)
    if matches:
        return matches[-1].lower()
    # 폴백: 둘 중 하나만 등장하면 그것으로
    low = text.lower()
    has_call, has_fold = ("call" in low), ("fold" in low)
    if has_call and not has_fold:
        return "call"
    if has_fold and not has_call:
        return "fold"
    return None    # 파싱 실패 (기록엔 남고, 집계에서 걸러냄)


def run_decision(model, tok, messages, max_new_tokens: int = 512,
                 temperature: float = 0.0, enable_thinking: bool = True) -> dict:
    """messages(system+user) -> 모델 응답. thinking/answer 분리 + 행동 파싱."""
    import torch

    # Qwen3 chat 템플릿 적용 (enable_thinking으로 reasoning 모드 토글)
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tok(text, return_tensors="pt").to(model.device)

    gen_kwargs = {"max_new_tokens": max_new_tokens}
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False)   # temp=0 -> greedy (재현성)

    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)

    # 새로 생성된 토큰만 디코드
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    raw = tok.decode(gen_ids, skip_special_tokens=True)

    # <think>...</think> 분리
    thinking, answer = "", raw
    if "</think>" in raw:
        pre, post = raw.split("</think>", 1)
        thinking = pre.replace("<think>", "").strip()
        answer = post.strip()

    action = parse_action(answer) or parse_action(raw)
    n_gen = int(gen_ids.shape[0])
    return {
        "prompt_text": text,
        "raw_response": raw,     # 원문 전체 (사수님 요청: 모든 응답 기록)
        "thinking": thinking,
        "answer": answer,
        "parsed_action": action,
        "n_generated": n_gen,
        # 상한을 다 썼다 = 추론이 안 끝났다. 페르소나마다 이게 갈리면 길이 아티팩트가
        # competence 손상으로 오판될 수 있어(HANDOFF §5) 조건별로 반드시 집계할 것.
        "hit_cap": n_gen >= max_new_tokens,
        "think_closed": "</think>" in raw,
    }
