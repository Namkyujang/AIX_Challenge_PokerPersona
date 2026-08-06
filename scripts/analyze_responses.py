"""responses.jsonl / collect의 index.jsonl 을 읽어 길이·루프·파싱률을 집계한다.

GPU가 필요 없다. 이미 돌린 결과를 다시 보는 용도.

사용:
    python scripts/analyze_responses.py                       # outputs/responses.jsonl
    python scripts/analyze_responses.py outputs/collect_.../index.jsonl
    python scripts/analyze_responses.py --show 3              # 각 조건의 끝부분도 보기

보는 것:
- **길이**: 조건별로 갈리면 상한을 낮출 때 특정 조건만 잘린다(길이 아티팩트).
  상한은 평균이 아니라 **가장 긴 조건** 기준으로 잡아야 한다.
- **distinct 10-gram**: 1.0이면 반복 없음, 0.1~0.3이면 퇴화된 루프.
  4B는 0.895였다(루프 아님, 그냥 장황함). 상한을 다 쓴 응답이 루프인지 장황함인지
  이 값으로 갈린다 — 대응이 완전히 다르다.
- **파싱률**: 행동을 못 뽑은 건은 분석에서 통째로 빠진다. 조건별로 갈리면 편향이다.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_WORD = re.compile(r"\S+")


def distinct_ngram(text: str, n: int = 10):
    """고유 n-gram / 전체 n-gram (공백 기준 단어). 이전 파일럿 보고서와 같은 정의."""
    w = _WORD.findall(text)
    if len(w) <= n:
        return None
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return round(len(set(grams)) / len(grams), 3)


def longest_repeat(text: str, n: int = 10):
    """가장 많이 반복된 10-gram과 그 횟수. 루프면 여기가 크게 튄다."""
    w = _WORD.findall(text)
    if len(w) <= n:
        return None, 0
    counts = defaultdict(int)
    for i in range(len(w) - n + 1):
        counts[tuple(w[i:i + n])] += 1
    g, c = max(counts.items(), key=lambda kv: kv[1])
    return " ".join(g), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?",
                    default=os.path.join(ROOT, "outputs", "responses.jsonl"))
    ap.add_argument("--show", type=int, default=0, help="조건별로 응답 끝부분 N줄 출력")
    args = ap.parse_args()

    if not os.path.exists(args.path):
        sys.exit(f"파일이 없습니다: {args.path}")

    rows = []
    with open(args.path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        sys.exit("빈 파일입니다.")

    print(f"\n{args.path}  —  {len(rows)}건\n")
    print("=" * 104)
    print(f"  {'모델':<24} {'디코딩':<10} {'페르소나':<11} {'토큰':>7} {'초':>7} {'행동':>5} "
          f"{'</think>':>9} {'distinct':>9} {'최다반복':>7}")
    print("=" * 104)

    by_cond = defaultdict(list)
    for r in rows:
        model = str(r.get("model", "?")).split("/")[-1]
        # 디코딩 설정이 다르면 다른 조건이다. 이걸 안 나누면 greedy의 루프 길이가
        # 샘플링 통계에 섞여 상한 권고가 망가진다(2026-08-04 실제로 겪음).
        t = r.get("temperature")
        decode = "?" if t is None else ("greedy" if t == 0 else f"T={t}")
        raw = r.get("raw_response", "") or ""
        dn = distinct_ngram(raw)
        _, rep = longest_repeat(raw)
        n_tok = r.get("n_generated")
        hit = r.get("hit_cap")
        loop = dn is not None and dn < 0.5

        print(f"  {model:<24} {decode:<10} {str(r.get('persona')):<11} "
              f"{str(n_tok):>7} {str(r.get('elapsed_sec', '-')):>7} "
              f"{str(r.get('parsed_action')):>5} "
              f"{str(r.get('think_closed')):>9} {str(dn):>9} {rep:>7}"
              f"{' 🔁루프' if loop else (' ⚠소진' if hit else '')}")
        by_cond[(model, decode, r.get("persona"))].append(
            {"n": n_tok, "cap": r.get("max_new_tokens"), "hit": hit, "dn": dn,
             "rep": rep, "loop": loop, "act": r.get("parsed_action"), "raw": raw})

    # ---- 요약 -----------------------------------------------------------
    print("\n" + "=" * 96)
    print("조건별 요약")
    print("=" * 96)
    # 상한 권고에는 **루프를 뺀 길이만** 쓴다. 루프로 상한을 다 쓴 건의 길이는
    # 추론이 얼마나 걸리는지에 대해 아무것도 말해주지 않는다 — 그냥 상한값일 뿐이다.
    lens_by_setup = defaultdict(list)
    truncated = defaultdict(int)
    for (model, decode, persona), items in sorted(by_cond.items()):
        ns = [i["n"] for i in items if i["n"] is not None]
        clean = [i["n"] for i in items if i["n"] is not None and not i["loop"]]
        hits = sum(1 for i in items if i["hit"])
        loops = sum(1 for i in items if i["loop"])
        parsed = sum(1 for i in items if i["act"])
        if ns:
            lens_by_setup[(model, decode)].extend(clean)
            truncated[(model, decode)] += sum(
                1 for i in items if i["hit"] and not i["loop"])
            print(f"  {model:<24} {decode:<10} {persona:<11} n={len(items):<3} "
                  f"길이 {min(ns)}~{max(ns)}  상한소진 {hits}/{len(items)}  "
                  f"루프 {loops}/{len(items)}  행동파싱 {parsed}/{len(items)}")

    print("\n" + "=" * 104)
    print("상한 권고  (루프 건은 제외 — 그 길이는 상한값일 뿐 추론 길이가 아니다)")
    print("=" * 104)
    for (model, decode), ns in sorted(lens_by_setup.items()):
        if not ns:
            print(f"  {model} / {decode}: 쓸 수 있는 건이 없습니다 (전부 루프)")
            continue
        mx = max(ns)
        note = ("  ⚠ 잘린 건이 있어 진짜 최대는 더 큽니다"
                if truncated[(model, decode)] else "")
        print(f"  {model} / {decode}: 정상 종료 기준 최대 {mx}토큰 (n={len(ns)}){note}")
        print(f"    → 여유 20%면 {int(mx * 1.2)}. 상한을 올리면 KV가 커져 배치가 줄어든다.")
        print(f"    → 상한은 평균이 아니라 **가장 긴 조건** 기준으로 잡을 것.")

    # ---- 루프 경고 ------------------------------------------------------
    loops = [(m, d, p, i) for (m, d, p), items in by_cond.items() for i in items
             if i["loop"]]
    if loops:
        print("\n🔁 반복 루프 (distinct 10-gram < 0.5) — 위 길이 통계에서 제외됨")
        for m, d, p, i in sorted(loops):
            print(f"    {m} / {d} / {p}: distinct={i['dn']} 최다반복={i['rep']}회")
        print("    → 루프는 상한을 늘려서 못 고친다. greedy면 샘플링으로 바꿀 것")
        print("      (2026-08-04: 1.7B가 greedy에서 616회 반복 → T=0.6으로 해결).")
    else:
        print("\n  루프 없음 (모든 응답 distinct 10-gram ≥ 0.5).")

    if args.show:
        print("\n" + "=" * 96)
        print("응답 끝부분")
        print("=" * 96)
        # by_cond의 키는 (모델, 디코딩, 페르소나) 3개다. 2개로 풀면 크래시한다.
        for (model, decode, persona), items in sorted(by_cond.items()):
            for i in items[:args.show]:
                print(f"\n--- {model} / {decode} / {persona} ({i['n']}토큰) ---")
                print("..." + i["raw"][-800:])


if __name__ == "__main__":
    main()
