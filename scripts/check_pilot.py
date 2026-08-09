"""파일럿 판정 — 본 수집 720건을 걸어도 되는지 한 번에 답한다. GPU 불필요, 1초.

왜 필요한가 (2026-08-06):
720건 x 배치1이면 40시간대다. 잘못 걸면 되돌릴 시간이 없다. 그런데 눈으로 로그를
훑으면 놓친다 — 특히 **상한 소진은 조건별로 갈릴 때만 위험**한데, 전체 비율만 보면
안 보인다. timid만 잘리면 "timid 조건에서 성능이 무너졌다"는 결론이 나오고,
그건 competence 손상이 아니라 잘린 것이다(HANDOFF §5).

사용:
    python scripts/check_pilot.py outputs/pilot/index.jsonl
    python scripts/check_pilot.py outputs/pilot/index.jsonl --target 720
"""

import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OK, WARN, BAD = "OK  ", "주의", "실패"


def corr(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((x - mb) ** 2 for x in b) ** 0.5
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--target", type=int, default=720, help="본 수집 건수")
    ap.add_argument("--cap", type=int, default=None, help="토큰 상한 (기본 config)")
    args = ap.parse_args()

    cap = args.cap
    if cap is None:
        import config
        cap = config.MAX_NEW_TOKENS

    # 디렉터리를 줘도 받는다. run_probe/check_integrity 는 디렉터리를 받는데
    # 여기만 파일을 받아서 헷갈리기 쉽다(실제로 PermissionError로 죽었다).
    path = args.path
    if os.path.isdir(path):
        path = os.path.join(path, "index.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"기록을 찾을 수 없습니다: {path}")

    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        raise SystemExit("기록이 비어 있습니다.")

    by_p = defaultdict(list)
    for r in rows:
        by_p[r.get("persona")].append(r)

    verdicts = []      # (수준, 메시지)
    print(f"\n{path} — {len(rows)}건, 페르소나 {len(by_p)}개, 상한 {cap}\n")

    # ---- 1. 상한 소진 : 조건별로 갈리면 치명적 --------------------------
    print("=" * 78)
    print("1. 길이와 상한  (조건별로 갈리는지가 핵심)")
    print("=" * 78)
    print(f"  {'조건':<12} {'n':>3} {'평균토큰':>9} {'최대토큰':>9} {'여유':>7} "
          f"{'상한소진':>9} {'</think>':>9}")
    means, maxes = {}, {}
    total_cap_hits = 0
    for p in sorted(by_p):
        sub = by_p[p]
        toks = [r.get("n_generated", 0) for r in sub]
        hits = sum(1 for r in sub if r.get("hit_cap"))
        closed = sum(1 for r in sub if r.get("think_closed"))
        total_cap_hits += hits
        means[p], maxes[p] = sum(toks) / len(toks), max(toks)
        print(f"  {p:<12} {len(sub):>3} {means[p]:>9.0f} {maxes[p]:>9} "
              f"{1 - maxes[p]/cap:>6.0%} {hits:>9} {closed}/{len(sub):<9}")

    if total_cap_hits:
        hit_p = [p for p in by_p if any(r.get("hit_cap") for r in by_p[p])]
        verdicts.append((BAD, f"상한 소진 {total_cap_hits}건 (조건: {', '.join(hit_p)}). "
                              f"잘린 조건은 성능이 무너진 것처럼 보인다 — 상한을 올리거나 "
                              f"프롬프트를 줄이고 다시 파일럿"))
    else:
        head = 1 - max(maxes.values()) / cap
        if head < 0.15:
            verdicts.append((WARN, f"최대 토큰이 상한의 {1-head:.0%}까지 찼다 "
                                   f"(여유 {head:.0%}). 720건이면 더 긴 게 나온다"))
        else:
            verdicts.append((OK, f"상한 여유 {head:.0%}"))

    if len(means) > 1:
        ratio = max(means.values()) / min(means.values())
        lvl = WARN if ratio > 1.5 else OK
        verdicts.append((lvl, f"조건 간 평균 길이 격차 {ratio:.2f}배"))

    # ---- 2. 형식 준수 : 새 프롬프트가 먹히는가 ---------------------------
    print()
    print("=" * 78)
    print("2. 승률 두 줄을 형식대로 냈는가  (2026-08-06 신규 프롬프트)")
    print("=" * 78)
    print(f"  {'조건':<12} {'n':>3} {'vs random':>11} {'vs range':>11} {'행동파싱':>9}")
    got_rand = got_rng = 0
    for p in sorted(by_p):
        sub = by_p[p]
        a = sum(1 for r in sub if r.get("equity_vs_random") is not None)
        b = sum(1 for r in sub if r.get("equity_vs_range") is not None)
        act = sum(1 for r in sub if r.get("parsed_action"))
        got_rand += a
        got_rng += b
        print(f"  {p:<12} {len(sub):>3} {a/len(sub):>10.0%} {b/len(sub):>10.0%} "
              f"{act/len(sub):>8.0%}")

    rate = got_rng / len(rows)
    if rate < 0.5:
        verdicts.append((BAD, f"'Equity vs range'를 낸 비율이 {rate:.0%}뿐. "
                              f"프롬프트 문구를 고쳐야 한다 — 이게 눈 정답의 관측치다"))
    elif rate < 0.8:
        verdicts.append((WARN, f"'Equity vs range' 준수율 {rate:.0%}"))
    else:
        verdicts.append((OK, f"'Equity vs range' 준수율 {rate:.0%}"))

    # ---- 3. 모델이 말한 승률 vs 정답 : 연구 가설의 1차 답 ----------------
    print()
    print("=" * 78)
    print("3. 모델이 말한 승률 vs 정답  (§9 가설: 모델이 승률을 세기는 하는가)")
    print("=" * 78)
    for key, truth in (("equity_vs_range", "E_R"), ("equity_vs_random", "E_star")):
        said, gt = [], []
        for r in rows:
            v, t = r.get(key), (r.get("ground_truth") or {}).get(truth)
            if v is not None and t is not None:
                said.append(float(v))
                gt.append(float(t))
        c = corr(said, gt)
        if c is None:
            print(f"  {key:<18} vs {truth:<7} 표본 부족 ({len(said)}건)")
        else:
            print(f"  {key:<18} vs {truth:<7} 상관 {c:+.3f}  "
                  f"(n={len(said)}, 모델평균 {sum(said)/len(said):.3f} / "
                  f"정답평균 {sum(gt)/len(gt):.3f})")
    print("\n  ※ 파일럿 표본으로는 방향만 본다. 상관이 0 근처면 모델 안에 승률이 없다는 뜻.")

    # ---- 4. 속도와 ETA ---------------------------------------------------
    print()
    print("=" * 78)
    print("4. 속도와 720건 환산")
    print("=" * 78)
    secs = [r["gen_sec"] for r in rows if r.get("gen_sec")]
    if not secs:
        print("  gen_sec 기록이 없습니다 (구버전 collect.py). ETA를 못 냅니다.")
        verdicts.append((WARN, "소요 시간 기록이 없어 ETA를 못 냄"))
    else:
        per = sum(secs) / len(secs)
        toks = sum(r.get("n_generated", 0) for r in rows)
        print(f"  건당 평균 {per:.0f}초   처리량 {toks/sum(secs):.1f} tok/s")
        eta_h = per * args.target / 3600
        print(f"  {args.target}건 환산 = {eta_h:.1f}시간 ({eta_h/24:.1f}일)")
        lvl = OK if eta_h <= 48 else (WARN if eta_h <= 72 else BAD)
        verdicts.append((lvl, f"{args.target}건에 {eta_h:.0f}시간"))

    # ---- 판정 -----------------------------------------------------------
    print()
    print("=" * 78)
    print("판정")
    print("=" * 78)
    for lvl, msg in verdicts:
        print(f"  [{lvl}] {msg}")
    bad = sum(1 for l, _ in verdicts if l == BAD)
    print()
    if bad:
        print("  >>> 본 수집을 걸지 말 것. 위 [실패] 항목을 먼저 고칠 것.")
    else:
        print("  >>> 본 수집 진행 가능:  scripts\\run_collect.bat 240 main720")
    print()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
