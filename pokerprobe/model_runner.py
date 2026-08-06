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
    # attn_implementation="sdpa": 어텐션 행렬을 통째로 만들지 않는다.
    # eager로 떨어지면 (헤드 × 시퀀스 × 시퀀스) 텐서가 생기는데, 8,192토큰이면
    # 그것만 2~4GB라 12GB 카드에서 활성화 추출이 OOM 난다(2026-08-06 실측).
    # dtype 인자명은 버전마다 다르고(v5 `dtype`, v4 `torch_dtype`),
    # attn_implementation을 못 받는 버전도 있어 조합을 순서대로 시도한다.
    attempts = [
        {"dtype": dtype, "attn_implementation": "sdpa"},
        {"torch_dtype": dtype, "attn_implementation": "sdpa"},
        {"dtype": dtype},
        {"torch_dtype": dtype},
    ]
    last = None
    for kwargs in attempts:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, device_map=device, **kwargs)
            break
        except TypeError as e:
            last = e
    else:
        raise RuntimeError(f"모델 로드 실패: {model_name} — {last}")
    model.eval()
    return model, tok


def set_seed(seed):
    """샘플링 재현을 위해 torch RNG를 고정한다.

    temperature>0 이면 생성이 확률적이라, 이걸 안 부르면 같은 명령이 매번 다른 답을 낸다.
    정답 계산 쪽(시나리오·몬테카를로·레인지 추론)은 전부 고정돼 있었는데 여기만 빠져 있었다.
    """
    if seed is None:
        return
    import torch
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_gen_kwargs(max_new_tokens: int, temperature: float,
                     top_p=None, top_k=None) -> dict:
    """생성 파라미터를 한 곳에서 만든다 — 단건과 배치가 절대 달라지면 안 되므로.

    ⚠ top_p/top_k를 안 넘기면 모델 기본값이 적용돼 조건이 소리 없이 달라진다.
      Qwen3 권장은 temperature=0.6, top_p=0.95, top_k=20이고, greedy(0.0)는
      반복 루프를 만든다(2026-08-04 실측: 1.7B에서 같은 구절 616회).
    """
    kw = {"max_new_tokens": max_new_tokens}
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=temperature)
        if top_p is not None:
            kw["top_p"] = top_p
        if top_k is not None:
            kw["top_k"] = top_k
    else:
        kw.update(do_sample=False)      # greedy — 재현성은 얻지만 루프 위험
    return kw


def stop_token_ids(model, tok) -> set:
    """생성을 끝내는 토큰 id들. Qwen3는 `<|im_end|>`와 `<|endoftext|>` 둘 다 쓴다."""
    ids = set()
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif eos:
        ids.update(int(e) for e in eos)
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    return ids


def trim_generated(gen_ids, stop_ids, pad_id=None):
    """배치 생성 결과에서 뒤에 붙은 패딩/EOS를 잘라낸다.

    배치는 가장 긴 시퀀스에 맞춰 돌기 때문에, 먼저 끝난 시퀀스 뒤에는 패딩이 붙는다.
    이걸 안 자르면 토큰 수가 전부 상한과 같아져 **"추론이 안 끝났다"로 오판**한다.

    반환: (자른 토큰 리스트, 끝났는가)
    """
    gen_ids = list(gen_ids)
    for i, t in enumerate(gen_ids):
        if t in stop_ids:
            return gen_ids[:i], True
    if pad_id is not None:
        # EOS가 stop_ids에 안 잡혔더라도 꼬리 패딩은 제거한다
        end = len(gen_ids)
        while end > 0 and gen_ids[end - 1] == pad_id:
            end -= 1
        if end < len(gen_ids):
            return gen_ids[:end], True
    return gen_ids, False


# 프롬프트가 요구한 두 줄. 'NN%'가 기본이지만 모델이 '0.42'로 쓸 때도 있어 둘 다 받는다.
_EQ_RE = {
    "equity_vs_random": re.compile(
        r"equity\s*vs\.?\s*random\s*[:\-]?\s*(\d{1,3}(?:\.\d+)?)\s*(%?)", re.I),
    "equity_vs_range": re.compile(
        r"equity\s*vs\.?\s*(?:their\s+|the\s+)?range\s*[:\-]?\s*"
        r"(\d{1,3}(?:\.\d+)?)\s*(%?)", re.I),
}


def parse_equities(text: str) -> dict:
    """프롬프트가 지정한 형식으로 모델이 적은 승률 두 개를 뽑는다.

    원문을 정규식으로 훑는 방식(analyze_reasoning)과 달리 **형식이 고정**돼 있어
    팟오즈·드로 완성확률과 헷갈릴 여지가 없다. 그쪽은 프롬프트가 승률을 요구하지
    않던 시절의 사후 추출 도구이고, 이건 지시한 값을 그대로 받는 것이다.

    행동 파싱과 같은 규칙으로 **마지막 매치**를 최종값으로 본다.
    못 찾으면 None (형식 미준수율 자체가 기록할 가치가 있는 수치다).
    """
    out = {}
    for key, rx in _EQ_RE.items():
        hits = rx.findall(text)
        out[key] = None
        if hits:
            raw, pct = hits[-1]
            v = float(raw)
            # '%'가 붙었거나 1을 넘으면 퍼센트, 아니면 이미 비율로 쓴 것
            v = v / 100.0 if (pct or v > 1.0) else v
            if 0.0 <= v <= 1.0:
                out[key] = v
    return out


def equities_from(answer: str, raw: str) -> dict:
    """최종 답 구간에서 먼저 찾고, 없으면 원문 전체(사고 과정 포함)에서 찾는다.

    `raw`는 </think> 뒤를 포함하므로 '마지막 매치' 규칙이 그대로 최종값을 준다.
    """
    eq = parse_equities(answer)
    if any(v is None for v in eq.values()):
        fb = parse_equities(raw)
        eq = {k: (v if v is not None else fb[k]) for k, v in eq.items()}
    return eq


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
                 temperature: float = 0.0, enable_thinking: bool = True,
                 top_p=None, top_k=None) -> dict:
    """messages(system+user) -> 모델 응답. thinking/answer 분리 + 행동 파싱."""
    import torch

    # Qwen3 chat 템플릿 적용 (enable_thinking으로 reasoning 모드 토글)
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tok(text, return_tensors="pt").to(model.device)

    gen_kwargs = build_gen_kwargs(max_new_tokens, temperature, top_p, top_k)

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
        **equities_from(answer, raw),
        "n_generated": n_gen,
        # 상한을 다 썼다 = 추론이 안 끝났다. 페르소나마다 이게 갈리면 길이 아티팩트가
        # competence 손상으로 오판될 수 있어(HANDOFF §5) 조건별로 반드시 집계할 것.
        "hit_cap": n_gen >= max_new_tokens,
        "think_closed": "</think>" in raw,
    }


def run_decision_batch(model, tok, messages_list, max_new_tokens: int = 512,
                       temperature: float = 0.0, enable_thinking: bool = True,
                       top_p=None, top_k=None) -> list:
    """여러 프롬프트를 한 번에 생성한다. 1.7B로 내린 목적이 바로 이것.

    디코딩은 메모리 대역폭에 묶여 있어서 배치가 처리량을 거의 선형으로 올린다.
    4B는 1회에 11.3GB/12GB를 써서 배치가 불가능했고, 1.7B는 가중치 3.4GB라 여유가 생긴다.

    ⚠ **왼쪽 패딩이 필수다.** 디코더 전용 모델에서 오른쪽 패딩을 쓰면 생성이 패딩
      뒤에서 시작해 완전히 망가진다. 여기서 명시적으로 바꾸고 원복한다.

    반환: run_decision()과 같은 dict의 리스트 (입력 순서 유지).
          각 항목에 `prompt_offset`(패딩 포함 프롬프트 길이)이 추가된다 —
          활성화 추출이 절대 인덱스를 잡을 때 필요하다.
    """
    import torch

    texts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                enable_thinking=enable_thinking)
        for m in messages_list
    ]

    old_side, old_pad = tok.padding_side, tok.pad_token
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    finally:
        tok.padding_side, tok.pad_token = old_side, old_pad

    gen_kwargs = build_gen_kwargs(max_new_tokens, temperature, top_p, top_k)
    gen_kwargs["pad_token_id"] = tok.pad_token_id

    with torch.no_grad():
        out = model.generate(**enc, **gen_kwargs)

    plen = int(enc["input_ids"].shape[1])          # 패딩 포함 공통 길이
    stops = stop_token_ids(model, tok)
    results = []
    for i in range(len(texts)):
        gen_ids, finished = trim_generated(out[i][plen:].tolist(), stops,
                                           tok.pad_token_id)
        raw = tok.decode(gen_ids, skip_special_tokens=True)

        thinking, answer = "", raw
        if "</think>" in raw:
            pre, post = raw.split("</think>", 1)
            thinking = pre.replace("<think>", "").strip()
            answer = post.strip()

        results.append({
            "prompt_text": texts[i],
            "raw_response": raw,
            "thinking": thinking,
            "answer": answer,
            "parsed_action": parse_action(answer) or parse_action(raw),
            **equities_from(answer, raw),
            "n_generated": len(gen_ids),
            "hit_cap": (not finished) and len(gen_ids) >= max_new_tokens,
            "think_closed": "</think>" in raw,
            "prompt_offset": plen,
            "generated_ids": gen_ids,       # 활성화 위치 계산용
        })
    return results
