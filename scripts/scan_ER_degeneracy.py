"""E_R 축퇴 점검 — 결정 스트리트별로 E_R이 0/1로 몰리는지 센다.

발견(2026-08-03): river 결정 지점에서 E_R이 사실상 항상 0 또는 1이 된다.
π가 세기 S의 단조 계단함수라 생존 레인지가 좁은 세기 구간에 몰리고, 리버는
런아웃이 없어 히어로가 그 구간 전체보다 위이거나 아래이거나 둘 중 하나가 되기 때문.
눈(perception) 정답이 상수가 되면 linear probe의 회귀 타깃이 사라진다.
turn 결정 지점은 리버 1장이 남아 있어 연속값이 나온다.

사용:
    python scripts/scan_ER_degeneracy.py            # river/turn 각 60시드
    python scripts/scan_ER_degeneracy.py 20 river   # 시드 수 / 스트리트 지정

GTO diag 지표는 느리고 여기서 필요 없으므로 groundtruth.compute()를 쓰지 않고
E*, E_R, 팟오즈만 직접 계산한다.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pokerprobe.scenario import generate
from pokerprobe.groundtruth import full_range, required_equity
from pokerprobe.strength import equity_vs_range
from pokerprobe.opponent_model import infer_range


def scan(n_seeds: int, street: str) -> list:
    """seed 1..n_seeds 로 시나리오를 만들어 E*/E_R을 계산. 중복 시나리오는 제거."""
    rows, seen = [], set()
    for seed in range(1, n_seeds + 1):
        sc = generate(seed=seed, decision_street=street)
        if sc["seed"] in seen:            # generate는 실패 시 seed+t로 재시도 -> 겹칠 수 있음
            continue
        seen.add(sc["seed"])

        hero, board = sc["hero"], sc["decision_board"]
        survivors = infer_range(hero, sc["streets"], sc["observed_bets"],
                                iters=sc["strength_iters"])
        e_star = equity_vs_range(hero, board, full_range(hero, board), seed=1)
        e_r = equity_vs_range(hero, board, survivors, seed=2)
        req = required_equity(sc["pot_before_decision_bet"], sc["decision_bet"])

        rows.append({
            "seed": sc["seed"], "E_star": e_star, "E_R": e_r, "req": req,
            "act_Estar": "call" if e_star > req else "fold",
            "act_ER": None if e_r is None else ("call" if e_r > req else "fold"),
            "n_surv": len(survivors),
        })
        r = rows[-1]
        print(f"  seed{r['seed']:>4}  E*={r['E_star']:.3f}  E_R={r['E_R']:.3f}  "
              f"req={r['req']:.3f}  {r['act_Estar']}/{r['act_ER']}  "
              f"surv={r['n_surv']}", flush=True)
    return rows


def report(rows: list, street: str) -> None:
    n = len(rows)
    deg = [r for r in rows if r["E_R"] in (0.0, 1.0)]
    flip = [r for r in rows if r["act_Estar"] != r["act_ER"]]
    print(f"\n[{street}] 서로 다른 시나리오 {n}개")
    print(f"  E_R이 정확히 0 또는 1 : {len(deg)}/{n} ({100 * len(deg) / n:.0f}%)")
    print(f"  E*와 E_R의 정답 행동 불일치 : {len(flip)}/{n}")
    print(f"  E_R 값: {sorted(round(r['E_R'], 3) for r in rows)}\n")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    streets = [sys.argv[2]] if len(sys.argv) > 2 else ["river", "turn"]
    for st in streets:
        print(f"=== {st} · seed 1~{n} ===")
        report(scan(n, st), st)
