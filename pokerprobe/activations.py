"""④ hidden state 추출 — 프로브가 읽을 잔차 스트림을 필요한 위치에서만 뽑는다.

설계 근거 (HANDOFF §3, 검증 완료):
- `generate()`가 끝난 뒤 전체 시퀀스를 **한 번 더 forward** 해서 층별 활성화를 받는다.
- 위치를 4개만 남긴다. 전 위치를 저장하면 실행당 1,527MB라 불가능하고, 선별하면 555KB다.
- 주 위치는 **`call`/`fold` 토큰**. Orgad et al. (ICLR 2025)이 "exact answer token"에
  정보가 집중된다고 보였고, 프롬프트 끝 토큰은 생성 결과를 반영하지 못해 부적절하다.

메모리 주의 두 가지:
1. `model(...)`을 그대로 부르면 lm_head가 붙어 (시퀀스 × 어휘 151k) 로짓이 생긴다.
   8k 토큰이면 그것만 2.4GB다. 그래서 **lm_head 없는 `model.model`만** 부른다.
2. `output_hidden_states=True`는 전 위치를 다 물고 있는다(8k 토큰이면 1.5GB).
   그래서 **훅으로 필요한 위치만** 슬라이스해 CPU로 내린다.
"""

import numpy as np

# 저장할 위치 이름 (순서 고정 — 저장 파일의 키가 된다)
POSITIONS = ("prompt_last", "think_start", "think_end", "action")


def _single_token_ids(tok, words) -> set:
    """주어진 표기들 중 '한 토큰으로 쪼개지는' 것들의 id 집합.

    'call'은 앞 공백 유무·대소문자에 따라 다른 토큰이 된다. 행동 토큰을 찾으려면
    이 변종들을 모두 후보로 둬야 한다.
    """
    ids = set()
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    return ids


def _variants(word: str):
    return [word, " " + word, word.capitalize(), " " + word.capitalize(),
            word.upper(), " " + word.upper()]


def find_positions(prompt_len: int, gen_ids, tok, parsed_action: str = None) -> dict:
    """전체 시퀀스(prompt+generated) 기준의 절대 인덱스 4개를 찾는다.

    반환값의 각 항목은 인덱스(int) 또는 None(그 위치가 없으면).
    - prompt_last : 프롬프트 마지막 토큰
    - think_start : `<think>` 바로 다음 토큰 (없으면 생성 첫 토큰)
    - think_end   : `</think>` 바로 앞 토큰 (= 사고의 마지막 토큰)
    - action      : 최종 답의 call/fold 토큰. `</think>` 이후의 **마지막** 매치를 쓴다
                    (`model_runner.parse_action`이 마지막 매치를 결론으로 보는 것과 맞춘다)

    ⚠ Thinking-2507은 채팅 템플릿이 `<think>`를 이미 붙여줘서 생성분에는 `</think>`만
      나올 수 있다. 그 경우 think_start는 생성 첫 토큰으로 잡는다.
    """
    gen_ids = list(gen_ids)
    n_total = prompt_len + len(gen_ids)
    pos = {k: None for k in POSITIONS}

    if prompt_len > 0:
        pos["prompt_last"] = prompt_len - 1

    open_id = tok.convert_tokens_to_ids("<think>")
    close_id = tok.convert_tokens_to_ids("</think>")
    unk = getattr(tok, "unk_token_id", None)

    # <think> — 생성분에 있으면 그 다음, 없으면 생성 첫 토큰
    if open_id is not None and open_id != unk and open_id in gen_ids:
        i = gen_ids.index(open_id)
        if i + 1 < len(gen_ids):
            pos["think_start"] = prompt_len + i + 1
    elif gen_ids:
        pos["think_start"] = prompt_len

    # </think> — 그 앞 토큰이 사고의 끝
    close_at = None
    if close_id is not None and close_id != unk and close_id in gen_ids:
        close_at = gen_ids.index(close_id)
        if close_at > 0:
            pos["think_end"] = prompt_len + close_at - 1

    # 행동 토큰 — </think> 이후 구간에서 마지막 매치
    if parsed_action in ("call", "fold"):
        cand = _single_token_ids(tok, _variants(parsed_action))
        start = (close_at + 1) if close_at is not None else 0
        for i in range(len(gen_ids) - 1, start - 1, -1):
            if gen_ids[i] in cand:
                pos["action"] = prompt_len + i
                break

    # 범위 밖은 버린다 (방어)
    for k, v in pos.items():
        if v is not None and not (0 <= v < n_total):
            pos[k] = None
    return pos


def extract(model, input_ids, positions: dict) -> dict:
    """전체 시퀀스를 한 번 forward 하고, 지정한 위치의 층별 활성화만 돌려준다.

    input_ids : (1, T) 텐서 — 프롬프트+생성 전체
    positions : find_positions()의 반환값

    반환: {위치이름: np.ndarray(shape=(n_layers+1, hidden), dtype=float32)}
          0번 행이 임베딩 출력, 1..n이 각 디코더 층 출력.
          위치가 None이면 그 키는 생략된다.
    """
    import torch

    wanted = {k: v for k, v in positions.items() if v is not None}
    if not wanted:
        return {}
    idx = sorted(set(wanted.values()))
    idx_of = {p: i for i, p in enumerate(idx)}

    # 필요한 마지막 위치까지만 forward 한다. 인과적 어텐션이라 위치 p의 은닉 상태는
    # 0..p 토큰에만 의존하므로, 뒤를 잘라도 **결과가 완전히 동일하다**.
    # 이게 큰 차이를 만든다: 상한을 다 쓴 8,192토큰 응답이라도 `</think>`가 없으면
    # 필요한 위치가 프롬프트 근처(~230)뿐이라 233토큰만 돌리면 된다.
    # (2026-08-06: 전체를 돌리다 어텐션 행렬 4.2GB를 요구해 OOM이 났다)
    input_ids = input_ids[:, :idx[-1] + 1]

    base = getattr(model, "model", model)          # lm_head를 태우지 않기 위해
    layers = base.layers
    captured = []                                   # [층] -> (len(idx), hidden)

    def _hook(_module, _inp, out):
        h = out[0] if isinstance(out, (tuple, list)) else out
        # 필요한 위치만 떼어 즉시 CPU로. 여기서 안 떼면 8k×2560이 층마다 남는다.
        captured.append(h[0, idx, :].detach().float().cpu())

    handles = [base.embed_tokens.register_forward_hook(_hook)]
    handles += [lyr.register_forward_hook(_hook) for lyr in layers]
    try:
        with torch.no_grad():
            base(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    stack = torch.stack(captured, dim=0).numpy()    # (n_layers+1, len(idx), hidden)
    return {name: np.ascontiguousarray(stack[:, idx_of[p], :], dtype=np.float32)
            for name, p in wanted.items()}


# float16으로 저장하면 용량이 절반이 된다(4B 기준 실행당 1,480KB → 740KB,
# 4,500회면 6.7GB → 3.3GB). 프로브는 로드할 때 float32로 올려서 쓰므로 손해가 없다.
# 다만 LLM 활성화에는 이상치 차원이 있어 float16 범위(±65504)를 넘을 수 있다.
# 넘치면 그 배열만 float32로 저장한다 — 조용히 inf가 되는 것보다 낫다.
_F16_MAX = 65504.0


def save(path: str, acts: dict, meta: dict = None):
    """위치별 활성화를 하나의 .npz로."""
    payload = {}
    for k, v in acts.items():
        v = np.asarray(v)
        payload[k] = v.astype(np.float16) if np.abs(v).max() < _F16_MAX else v.astype(np.float32)
    if meta:
        payload["_meta"] = np.array([repr(meta)], dtype=object)
    np.savez_compressed(path, **payload)


def load(path: str) -> dict:
    """프로브가 쓸 수 있게 float32로 올려서 돌려준다."""
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k].astype(np.float32) for k in z.files if not k.startswith("_")}
