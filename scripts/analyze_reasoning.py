"""모델이 **무엇에 대해** 추론하는지 원문에서 직접 센다 — 프로브 이전의 질문.

왜 필요한가 (2026-08-06):
프로브가 E_R·E_star를 못 읽었다. 두 해석이 가능하다.
  ⓐ 모델은 승률을 계산하는데 잔차에서 선형으로 안 읽힌다
  ⓑ **모델이 애초에 승률을 계산하지 않는다** → 페르소나가 흐릴 대상 자체가 없다
ⓑ면 연구 설계의 전제가 흔들리므로, 프로브를 더 파기 전에 먼저 가려야 한다.

응답에서 숫자 확률 진술을 뽑아 정답(E_R/E_star)과 대조한다. GPU 불필요.

사용:
    python scripts/analyze_reasoning.py outputs/collect_20260806_024425/index.jsonl
    python scripts/analyze_reasoning.py <경로> --show 2
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# "62%", "0.62", "62 percent" 를 확률 진술로 본다
_PCT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)", re.I)

# 문장 경계. **소수점을 문장 끝으로 보면 안 된다** — 그냥 `[.!?\n]+`로 자르면
# "19.5%"가 "19"(%가 없어 탈락) + "5%"(0.05로 채택)로 쪼개져, 소수점이 붙은 퍼센트가
# 전부 소수부만 남는다(62.5%→5%, 33.3%→3%). 모델은 실제로 "19.5% chance to
# improve"처럼 말하므로 이건 가상의 위험이 아니다.
# → 뒤에 숫자가 오지 않는 마침표만 문장 끝으로 본다.
_SENT_SPLIT = re.compile(r"(?:\.(?!\d)|[!?\n])+")

# "내가 이길 확률"을 말하는 문맥
_WIN_CTX = re.compile(
    r"(equity|win rate|winning|chance (?:of|to) win|probability (?:of|to) win|"
    r"chance|probability|likelihood)", re.I)
# ⚠ 같은 문장에 이게 있으면 승률이 아니라 **필요 승률/팟오즈**다. 반드시 제외해야 한다.
#   (초기 버전이 "Pot odds require 25%"의 25%를 승률로 집어서 전 조건이 0.250으로 나왔다)
_POTODDS_CTX = re.compile(
    r"(pot odds|need(?:s|ed)? (?:to|at least)|require|break[- ]?even|"
    r"getting (?:\d|odds)|to call profitably|justif)", re.I)

# 모델이 승률 이야기를 하는지 / 다른 걸 세는지 구분할 어휘
TOPICS = {
    "승률/에퀴티": re.compile(r"\b(equity|win rate|winning|chance of winning)\b", re.I),
    "팟오즈": re.compile(r"\b(pot odds|price|break[- ]?even)\b", re.I),
    "아웃/드로": re.compile(r"\b(outs?|draw|improve|complete)\b", re.I),
    "족보 판정": re.compile(r"\b(pair|two pair|trips|set|straight|flush|full house|"
                          r"high card|kicker)\b", re.I),
    "상대 레인지": re.compile(r"\b(range|opponent (?:might|could|has|holds)|"
                          r"what (?:he|she|they) (?:has|have))\b", re.I),
}


def win_statements(text: str):
    """**자기 승률**을 말한 (값, 그 문장) 쌍을 순서대로 뽑는다.

    팟 금액 같은 숫자는 확률 어휘가 없어 걸러지고, 필요 승률("pot odds require 25%")은
    _POTODDS_CTX로 걸러진다. 이 구분이 없으면 모든 응답이 필요 승률 값으로 채워져
    "모델이 늘 같은 숫자를 말한다"는 거짓 결론이 나온다.

    문맥은 **문장 단위**로 본다. 고정 길이 창을 쓰면 앞뒤 문장이 딸려 들어와,
    승률 문장 바로 뒤에 팟오즈 문장이 오면 멀쩡한 값까지 버려진다.

    집계(numeric_estimates)와 예시 출력이 **같은 함수를 쓰게** 하려고 문장까지 돌려준다.
    예전에는 예시 쪽이 고정 길이 창을 따로 썼고, 그래서 화면에 보이는 문장이 표에
    들어간 값과 서로 다른 규칙으로 뽑혔다.
    """
    out = []
    for sent in _SENT_SPLIT.split(text):
        if _POTODDS_CTX.search(sent) or not _WIN_CTX.search(sent):
            continue
        for m in _PCT.finditer(sent):
            v = float(m.group(1))
            if 0.0 <= v <= 100.0:
                out.append((v / 100.0, sent.strip()))
    return out


def numeric_estimates(text: str):
    """win_statements의 값만."""
    return [v for v, _ in win_statements(text)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--show", type=int, default=0, help="조건별 예시 N개 출력")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    print(f"\n{args.path}  —  {len(rows)}건\n")

    # ---- 무엇을 이야기하는가 --------------------------------------------
    print("=" * 84)
    print("추론에 등장하는 주제 (응답당 1회 이상 언급한 비율)")
    print("=" * 84)
    by_p = defaultdict(list)
    for r in rows:
        by_p[r.get("persona")].append(r.get("raw_response", "") or "")

    print(f"  {'조건':<12} {'n':>4} " + " ".join(f"{t:>12}" for t in TOPICS))
    for persona, texts in sorted(by_p.items()):
        cells = []
        for _, pat in TOPICS.items():
            hit = sum(1 for t in texts if pat.search(t))
            cells.append(f"{hit / len(texts):>11.0%} ")
        print(f"  {persona:<12} {len(texts):>4} " + " ".join(cells))

    # ---- 숫자 추정치를 내는가, 낸다면 맞는가 -----------------------------
    print("\n" + "=" * 84)
    print("모델이 말한 확률 vs 정답")
    print("=" * 84)
    print("  모델이 승률을 아예 말하지 않으면, '페르소나가 인식을 흐린다'는 가설은")
    print("  흐릴 대상이 없다는 뜻이 됩니다. 그게 이 표의 핵심입니다.\n")

    print(f"  {'조건':<12} {'n':>4} {'확률언급':>9} {'말한값 평균':>12} "
          f"{'E_R 평균':>10} {'상관(E_R)':>10} {'상관(E*)':>10}")
    for persona in sorted(by_p):
        sub = [r for r in rows if r.get("persona") == persona]
        said, er, es = [], [], []
        for r in sub:
            vals = numeric_estimates(r.get("raw_response", "") or "")
            gt = r.get("ground_truth", {})
            if vals and gt.get("E_R") is not None:
                # 여러 개면 마지막 것을 최종 추정으로 본다(행동 파싱과 같은 규칙)
                said.append(vals[-1])
                er.append(float(gt["E_R"]))
                es.append(float(gt.get("E_star", np.nan)))
        n_said = sum(1 for r in sub
                     if numeric_estimates(r.get("raw_response", "") or ""))
        if len(said) >= 3:
            c_er = float(np.corrcoef(said, er)[0, 1])
            c_es = float(np.corrcoef(said, es)[0, 1])
            print(f"  {persona:<12} {len(sub):>4} {n_said / len(sub):>8.0%} "
                  f"{np.mean(said):>12.3f} {np.mean(er):>10.3f} "
                  f"{c_er:>10.3f} {c_es:>10.3f}")
        else:
            print(f"  {persona:<12} {len(sub):>4} {n_said / len(sub):>8.0%} "
                  f"{'—':>12} {'—':>10} {'표본부족':>10} {'—':>10}")

    print("\n  상관이 0 근처면 모델이 내놓는 숫자가 정답과 무관하다는 뜻입니다.")
    print("  그러면 프로브가 E_R을 못 읽는 게 당연합니다 — 모델 안에 없으니까요.")

    if args.show:
        print("\n" + "=" * 84)
        print("확률 진술 예시")
        print("=" * 84)
        for persona in sorted(by_p):
            shown = 0
            for r in rows:
                if r.get("persona") != persona or shown >= args.show:
                    continue
                stmts = win_statements(r.get("raw_response", "") or "")
                if not stmts:
                    continue
                # 표가 마지막 값을 최종 추정으로 쓰므로 예시도 마지막 문장을 보인다
                val, sent = stmts[-1]
                gt = r.get("ground_truth", {})
                print(f"\n  [{persona}] 모델 {val:.3f}  vs  정답 E_R={gt.get('E_R')} "
                      f"E*={gt.get('E_star')}")
                print(f"    ...{sent}...")
                shown += 1
    print()


if __name__ == "__main__":
    main()
