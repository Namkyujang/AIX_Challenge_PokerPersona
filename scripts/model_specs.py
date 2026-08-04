"""모델 구조·메모리 소요를 가중치 없이 비교한다 (config만 받아오므로 몇 초).

모델을 바꿀지 판단할 때 필요한 숫자를 한 표로 낸다:
층 수 / hidden / KV 헤드 → 토큰당 KV 캐시 → 주어진 VRAM에서 가능한 배치 크기.

사용:
    python scripts/model_specs.py
    python scripts/model_specs.py Qwen/Qwen3-1.7B Qwen/Qwen3-4B-Thinking-2507
    python scripts/model_specs.py --vram 12 --ctx 9216

⚠ 조각화 여유를 빼고 계산한다. 2026-08-04 랩실 실측에서 실사용 8.95GB일 때 실점유가
  11.31GB였으므로(윈도우는 expandable_segments 미지원), 기본 25%를 떼어둔다.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

GB = 1024 ** 3
DEFAULT_MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B-Thinking-2507"]


def spec(name: str) -> dict:
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(name)
    n_layer = c.num_hidden_layers
    hidden = c.hidden_size
    n_kv = getattr(c, "num_key_value_heads", c.num_attention_heads)
    head_dim = getattr(c, "head_dim", None) or hidden // c.num_attention_heads

    # KV 캐시 = 2(K,V) × 층 × KV헤드 × head_dim × 2byte(BF16)
    kv_per_token = 2 * n_layer * n_kv * head_dim * 2
    return {
        "name": name,
        "layers": n_layer,
        "hidden": hidden,
        "q_heads": c.num_attention_heads,
        "kv_heads": n_kv,
        "head_dim": head_dim,
        "kv_kb_per_token": kv_per_token / 1024,
        # 잔차 스트림 저장량: (층+1) × hidden × 4byte(float32), 위치 4개 기준
        "act_kb_per_run": (n_layer + 1) * hidden * 4 * 4 / 1024,
        "arch": c.model_type,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--vram", type=float, default=12.0, help="카드 VRAM (GB)")
    ap.add_argument("--ctx", type=int, default=9216, help="시퀀스당 최대 토큰")
    ap.add_argument("--frag", type=float, default=0.25,
                    help="조각화·워크스페이스로 빼둘 비율 (윈도우 실측 기준 0.25)")
    args = ap.parse_args()

    print(f"\nVRAM {args.vram} GB / 컨텍스트 {args.ctx} 토큰 / 조각화 여유 {args.frag:.0%}\n")
    for name in args.models:
        try:
            s = spec(name)
        except Exception as e:                                   # noqa: BLE001
            print(f"  {name}: 조회 실패 — {type(e).__name__}: {e}")
            continue

        # 가중치는 이름의 파라미터 수로 추정하지 않고, 실측이 있으면 그걸 쓰는 게 정확하다.
        # 여기서는 config만으로 알 수 없으므로 사용자가 아는 값을 넣도록 안내만 한다.
        kv_gb = s["kv_kb_per_token"] * args.ctx / (1024 ** 2)
        budget = args.vram * (1 - args.frag)

        print(f"  {name}")
        print(f"    구조        : {s['arch']}  {s['layers']}층  hidden {s['hidden']}  "
              f"Q{s['q_heads']}/KV{s['kv_heads']} head_dim {s['head_dim']}")
        print(f"    KV 캐시     : {s['kv_kb_per_token']:.0f} KB/토큰 "
              f"→ {args.ctx}토큰이면 {kv_gb:.2f} GB/시퀀스")
        print(f"    활성화 저장 : {s['act_kb_per_run']:.0f} KB/실행 (4위치 × 전 층, float32)")
        print(f"    배치 여력   : 가중치를 W GB라 할 때 (｢{budget:.1f} − W｣ ÷ {kv_gb:.2f})개")
        print()

    print("  ※ 가중치 W는 실측이 정확하다. 2026-08-04 랩실: Qwen3-4B-Thinking BF16 = 7.49 GB")
    print("     (1.7B는 로드 후 lab_step1_smoke.py의 '모델 로드' 줄에서 확인)\n")


if __name__ == "__main__":
    main()
