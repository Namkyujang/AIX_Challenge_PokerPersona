"""수집 결과의 **무결성**을 본다 — 통계 이전에 "데이터가 성립하는가".

check_pilot.py 가 "본 수집을 걸어도 되는가"(길이·형식·속도)를 본다면,
이쪽은 **정답 구조와 활성화가 온전한가**를 본다. 둘은 겹치지 않는다.

특히 `opp_in_survivors` 는 이 연구 전체가 걸린 값이다. 진짜 상대 패가 생존
레인지에 없으면 π 역추적이 깨진 것이고, 그러면 E_R(눈 정답)이 통째로 무의미하다.
하나라도 False면 즉시 멈춰야 한다.

사용:
    python scripts/check_integrity.py outputs/pilot2
    python scripts/check_integrity.py outputs/main720
"""

import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="collect 산출 디렉터리")
    args = ap.parse_args()

    d = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(ROOT, args.run_dir)
    index = os.path.join(d, "index.jsonl")
    if not os.path.exists(index):
        raise SystemExit(f"index.jsonl 이 없습니다: {index}")

    rows = [json.loads(l) for l in open(index, encoding="utf-8") if l.strip()]
    print(f"\n{index} — {len(rows)}건\n")
    fatal, warn = [], []

    # ---- 1. 자기일관성 : 이게 깨지면 정답이 통째로 무의미하다 --------------
    print("=" * 74)
    print("1. 자기일관성 — 진짜 상대 패가 생존 레인지에 있는가")
    print("=" * 74)
    bad = [r for r in rows if not (r.get("ground_truth") or {}).get("opp_in_survivors")]
    print(f"  통과 {len(rows) - len(bad)}/{len(rows)}")
    if bad:
        fatal.append(f"자기일관성 실패 {len(bad)}건 — π 역추적이 깨졌다. "
                     f"E_R 정답 전체가 무의미해진다. 예: "
                     f"{[r.get('scenario_id') for r in bad[:3]]}")
    else:
        print("  ✅ 전부 통과 — π 생성/역추적이 같은 함수를 쓰고 있다")

    surv = [(r.get("ground_truth") or {}).get("range_survivors") for r in rows]
    surv = [s for s in surv if s]
    if surv:
        print(f"  생존 레인지 크기: 최소 {min(surv)}  중앙 {sorted(surv)[len(surv)//2]}  "
              f"최대 {max(surv)}")
        if min(surv) <= 1:
            warn.append(f"생존 레인지가 1개뿐인 시나리오가 있다 (E_R이 0/1로 축퇴)")

    # ---- 2. 활성화 : 프로브의 입력이 실제로 저장됐는가 --------------------
    print()
    print("=" * 74)
    print("2. 활성화 — 프로브 입력이 저장됐는가")
    print("=" * 74)
    miss = [r for r in rows if not r.get("activations")]
    have = len(rows) - len(miss)
    print(f"  파일 경로 기록됨: {have}/{len(rows)}")
    on_disk = sum(1 for r in rows if r.get("activations")
                  and os.path.exists(os.path.join(d, r["activations"])))
    print(f"  디스크에 실제 존재: {on_disk}/{have}")
    if on_disk < have:
        fatal.append(f"기록은 있는데 파일이 없는 건 {have - on_disk}건")
    if miss:
        errs = defaultdict(int)
        for r in miss:
            errs[str(r.get("activation_error", "이유 없음"))[:60]] += 1
        lvl = fatal if len(miss) > len(rows) * 0.2 else warn
        lvl.append(f"활성화 없는 건 {len(miss)}/{len(rows)} ({len(miss)/len(rows):.0%})")
        for e, c in sorted(errs.items(), key=lambda x: -x[1])[:3]:
            print(f"    - {c}건: {e}")

    # 추출 위치가 잡혔는가 (think_end 가 주 위치)
    #
    # ⚠ 위치 결측을 **원인별로 나눠 센다.** 예전엔 뭉뚱그려 세고 하나라도 있으면
    #   치명으로 띄웠는데, 그러면 이미 알고 있는 두 가지가 합산돼 과잉 경보가 난다:
    #     · 활성화가 아예 없는 건(OOM) — positions 자체가 비어 모든 위치가 결측으로 잡힘
    #     · 상한 소진 건 — 잘려서 </think>가 없으니 think_end 가 정의되지 않는다(정상)
    #   둘 다 짝맞춤 필터가 처리하므로 무결성 문제가 아니다.
    #   진짜 문제는 **활성화가 있는데도 위치를 못 잡은 것**이다.
    pos_missing = defaultdict(int)
    pos_missing_with_act = defaultdict(int)
    for r in rows:
        p = r.get("positions") or {}
        has_act = bool(r.get("activations"))
        for k in ("prompt_last", "think_start", "think_end", "action"):
            if p.get(k) is None:
                pos_missing[k] += 1
                if has_act:
                    pos_missing_with_act[k] += 1
    if pos_missing:
        n_cap = sum(1 for r in rows if r.get("hit_cap"))
        print(f"  위치 결측 (활성화 없는 {len(miss)}건 포함 / 활성화는 있는데 못 잡은 건):")
        for k in ("prompt_last", "think_start", "think_end", "action"):
            mark = "  ← 주 위치" if k == "think_end" else ""
            print(f"    {k:<14} {pos_missing[k]:>4}/{len(rows)}"
                  f"  (활성화 있는데 못 잡음 {pos_missing_with_act[k]}){mark}")
        print(f"  참고: 상한 소진 {n_cap}건은 </think>가 없어 think_end 가 "
              f"정의되지 않는 게 정상이다")
        # 잘리지도 않았는데 think_end 를 못 잡았다면 그건 진짜 이상이다
        unexplained = pos_missing_with_act["think_end"] - n_cap
        if unexplained > max(3, 0.02 * len(rows)):
            fatal.append(f"상한 소진으로 설명되지 않는 think_end 결측 {unexplained}건 "
                         f"— 위치 탐색 로직을 확인할 것")

    # ---- 3. 조건별 결측 : 페르소나별로 갈리면 편향이다 --------------------
    print()
    print("=" * 74)
    print("3. 조건별 결측 — 페르소나마다 갈리면 그 자체가 편향")
    print("=" * 74)
    by_p = defaultdict(list)
    for r in rows:
        by_p[r.get("persona")].append(r)
    print(f"  {'조건':<12} {'n':>4} {'상한소진':>9} {'</think>없음':>12} "
          f"{'행동없음':>9} {'승률없음':>9} {'활성화없음':>11}")
    rates = {}
    for p in sorted(by_p):
        sub = by_p[p]
        n = len(sub)
        cap = sum(1 for r in sub if r.get("hit_cap"))
        nothink = sum(1 for r in sub if not r.get("think_closed"))
        noact = sum(1 for r in sub if not r.get("parsed_action"))
        noeq = sum(1 for r in sub if r.get("equity_vs_range") is None)
        nohid = sum(1 for r in sub if not r.get("activations"))
        rates[p] = cap / n
        print(f"  {p:<12} {n:>4} {cap/n:>8.0%} {nothink/n:>11.0%} "
              f"{noact/n:>8.0%} {noeq/n:>8.0%} {nohid/n:>10.0%}")
    if len(rates) > 1 and max(rates.values()) - min(rates.values()) > 0.10:
        fatal.append(f"상한 소진율이 조건마다 {min(rates.values()):.0%}~"
                     f"{max(rates.values()):.0%}로 갈린다 — 잘린 것을 "
                     f"competence 손상으로 오판하게 된다")

    # ---- 4. 짝맞춤 : 시나리오마다 세 조건이 다 있는가 ---------------------
    print()
    print("=" * 74)
    print("4. 짝맞춤 — 시나리오마다 세 조건이 갖춰졌는가")
    print("=" * 74)
    by_sc = defaultdict(set)
    seeds = defaultdict(set)
    for r in rows:
        by_sc[r.get("scenario_id")].add(r.get("persona"))
        seeds[r.get("scenario_id")].add(r.get("seed"))
    full = sum(1 for v in by_sc.values() if len(v) == len(by_p))
    print(f"  세 조건이 다 있는 시나리오: {full}/{len(by_sc)}")
    bad_seed = {k: v for k, v in seeds.items() if len(v) > 1}
    if bad_seed:
        fatal.append(f"같은 시나리오인데 조건마다 시드가 다른 건 {len(bad_seed)}개 "
                     f"— 짝맞춤이 깨졌다")
    else:
        print("  ✅ 시나리오 안에서 시드가 하나 — 짝맞춤 성립")
    schemes = {r.get("seed_scheme") for r in rows}
    print(f"  시드 방식: {schemes}  배치: {({r.get('batch_size') for r in rows})}")
    if schemes - {"per-run"}:
        warn.append(f"per-run 이 아닌 시드 방식이 섞여 있다: {schemes}")

    # ---- 판정 ------------------------------------------------------------
    print()
    print("=" * 74)
    print("판정")
    print("=" * 74)
    for m in fatal:
        print(f"  [치명] {m}")
    for m in warn:
        print(f"  [주의] {m}")
    if not fatal and not warn:
        print("  문제 없음")
    print()
    print("  >>> " + ("데이터 무결성 문제 — 아래를 해결하기 전엔 분석하지 말 것"
                      if fatal else "무결성 통과"))
    print()
    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(main())
