#!/usr/bin/env python3
"""
Single-scenario simulation for Appendix B.3:
PPS vs PPSS under a demand-burst setting.

Outputs:
  - per_round.csv
  - summary.csv
  - trends.png (optional, if matplotlib is available)
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


@dataclass
class Miner:
    capacity: float
    r_linear: float
    r_quadratic: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Appendix B.3 PPS/PPSS simulation")
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--miners", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("results/zkmarket_appendix"))

    parser.add_argument("--grid-steps", type=int, default=8, help="Best-response action grid granularity")
    parser.add_argument("--window", type=int, default=30, help="Eligibility window N")
    parser.add_argument("--lambda-threshold", type=float, default=0.8, help="Eligibility threshold lambda")

    parser.add_argument("--kappa", type=float, default=2.0, help="Expected work multiplier k")
    parser.add_argument("--price", type=float, default=1.0, help="Platform price p per demand unit")
    parser.add_argument("--base-reward", type=float, default=0.9, help="PPS base reward b")

    parser.add_argument("--demand-base", type=float, default=700.0)
    parser.add_argument("--demand-burst", type=float, default=950.0)
    parser.add_argument("--demand-sigma", type=float, default=0.20)
    parser.add_argument("--burst-start", type=int, default=900)
    parser.add_argument("--burst-length", type=int, default=400)

    parser.add_argument("--max-subsidy-multiplier", type=float, default=1.5)
    parser.add_argument("--min-k-term", type=float, default=0.20)
    return parser.parse_args()


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def regime_name(round_idx: int, args: argparse.Namespace) -> str:
    if round_idx < args.burst_start:
        return "normal"
    if round_idx < args.burst_start + args.burst_length:
        return "burst"
    return "recovery"


def sample_miners(count: int, rng: random.Random) -> List[Miner]:
    miners: List[Miner] = []
    for _ in range(count):
        capacity = clamp(rng.lognormvariate(math.log(1.8), 0.35), 0.4, 4.0)
        r_linear = rng.uniform(0.8, 1.15)
        r_quadratic = rng.uniform(0.4, 1.0)
        miners.append(Miner(capacity=capacity, r_linear=r_linear, r_quadratic=r_quadratic))
    return miners


def generate_demands(args: argparse.Namespace, rng: random.Random) -> List[float]:
    demands: List[float] = []
    for r in range(args.rounds):
        regime = regime_name(r, args)
        mean = args.demand_burst if regime == "burst" else args.demand_base
        demand = rng.lognormvariate(math.log(mean), args.demand_sigma)
        demands.append(max(1e-6, demand))
    return demands


def cost(miner: Miner, action: float) -> float:
    return miner.r_linear * action + miner.r_quadratic * (action * action) / max(miner.capacity, 1e-9)


def subsidy_per_unit(
    miner: Miner,
    own_work: float,
    args: argparse.Namespace,
) -> float:
    # c_tilde ~= C'(A) for C(a) = r*a + q*a^2/A.
    c_tilde = miner.r_linear + 2.0 * miner.r_quadratic
    base_component = max(0.0, (c_tilde / args.kappa) - args.base_reward)

    ratio = (args.lambda_threshold * miner.capacity * args.kappa) / max(own_work, 1e-9)
    k_term = 1.0 - ratio * math.exp(1.0 - ratio)
    k_term = clamp(k_term, args.min_k_term, 1.0)

    subsidy = base_component / k_term
    subsidy_cap = args.max_subsidy_multiplier * args.base_reward
    return min(subsidy, subsidy_cap)


def eligible(history_work: List[float], miner: Miner, args: argparse.Namespace) -> bool:
    if len(history_work) < args.window:
        return False
    recent = history_work[-args.window :]
    avg_recent_work = sum(recent) / len(recent)
    threshold = args.lambda_threshold * miner.capacity * args.kappa
    return avg_recent_work >= threshold


def utility_for_action(
    action: float,
    miner: Miner,
    others_total_action: float,
    demand: float,
    mechanism: str,
    miner_is_eligible: bool,
    args: argparse.Namespace,
) -> float:
    own_work = args.kappa * action
    total_work = args.kappa * (others_total_action + action)
    if total_work <= 1e-12:
        expected_reward = 0.0
    else:
        shared_work = min(total_work, demand)
        share = own_work / total_work
        expected_reward = share * shared_work * args.base_reward
        if mechanism == "ppss" and miner_is_eligible:
            expected_reward += share * shared_work * subsidy_per_unit(miner, own_work, args)

    return expected_reward - cost(miner, action)


def best_response(
    miner: Miner,
    others_total_action: float,
    demand: float,
    mechanism: str,
    miner_is_eligible: bool,
    args: argparse.Namespace,
) -> float:
    best_action = 0.0
    best_utility = float("-inf")
    for step in range(args.grid_steps + 1):
        action = miner.capacity * step / args.grid_steps
        utility = utility_for_action(
            action=action,
            miner=miner,
            others_total_action=others_total_action,
            demand=demand,
            mechanism=mechanism,
            miner_is_eligible=miner_is_eligible,
            args=args,
        )
        if utility > best_utility:
            best_utility = utility
            best_action = action
    return best_action


def gamma_work(shape: float, rng: random.Random) -> float:
    if shape <= 1e-12:
        return 0.0
    return rng.gammavariate(shape, 1.0)


def simulate_mechanism(
    mechanism: str,
    miners: List[Miner],
    demands: List[float],
    args: argparse.Namespace,
    seed_offset: int,
) -> List[Dict[str, float]]:
    rng = random.Random(args.seed + seed_offset)
    n = len(miners)
    total_capacity = sum(m.capacity for m in miners)

    prev_actions = [0.8 * m.capacity for m in miners]
    history_work: List[List[float]] = [[] for _ in miners]
    rows: List[Dict[str, float]] = []

    for round_idx, demand in enumerate(demands):
        elig_flags = [eligible(history_work[i], miners[i], args) for i in range(n)]
        elig_share = sum(1 for flag in elig_flags if flag) / n

        prev_total_action = sum(prev_actions)
        actions: List[float] = []
        for i, miner in enumerate(miners):
            others_action = prev_total_action - prev_actions[i]
            action = best_response(
                miner=miner,
                others_total_action=others_action,
                demand=demand,
                mechanism=mechanism,
                miner_is_eligible=elig_flags[i],
                args=args,
            )
            actions.append(action)

        works = [gamma_work(args.kappa * a, rng) for a in actions]
        total_action = sum(actions)
        total_work = sum(works)
        shared_work = min(total_work, demand)

        rewards: List[float] = []
        utilities: List[float] = []
        for i, miner in enumerate(miners):
            share = works[i] / total_work if total_work > 1e-12 else 0.0
            reward = share * shared_work * args.base_reward
            if mechanism == "ppss" and elig_flags[i]:
                reward += share * shared_work * subsidy_per_unit(miner, works[i], args)
            rewards.append(reward)
            utilities.append(reward - cost(miner, actions[i]))

        payout = sum(rewards)
        revenue = args.price * demand
        payout_ratio = payout / revenue if revenue > 1e-12 else 0.0
        operator_margin = revenue - payout
        utilization = total_action / total_capacity if total_capacity > 1e-12 else 0.0

        rows.append(
            {
                "round": float(round_idx + 1),
                "regime": regime_name(round_idx, args),
                "mechanism": mechanism.upper(),
                "demand": demand,
                "total_action": total_action,
                "total_capacity": total_capacity,
                "utilization": utilization,
                "total_work": total_work,
                "revenue": revenue,
                "payout": payout,
                "payout_ratio": payout_ratio,
                "operator_margin": operator_margin,
                "eligible_share": elig_share,
                "avg_miner_utility": sum(utilities) / n,
            }
        )

        for i in range(n):
            history_work[i].append(works[i])
        prev_actions = actions

    return rows


def summarize(rows: List[Dict[str, float]]) -> List[Dict[str, str]]:
    groups: Dict[Tuple[str, str], List[Dict[str, float]]] = {}
    for row in rows:
        key = (row["mechanism"], row["regime"])
        groups.setdefault(key, []).append(row)
        overall_key = (row["mechanism"], "overall")
        groups.setdefault(overall_key, []).append(row)

    summary_rows: List[Dict[str, str]] = []
    for (mechanism, regime), chunk in sorted(groups.items()):
        summary_rows.append(
            {
                "mechanism": mechanism,
                "regime": regime,
                "rounds": str(len(chunk)),
                "mean_utilization": f"{statistics.mean(r['utilization'] for r in chunk):.6f}",
                "mean_payout_ratio": f"{statistics.mean(r['payout_ratio'] for r in chunk):.6f}",
                "mean_operator_margin": f"{statistics.mean(r['operator_margin'] for r in chunk):.6f}",
                "mean_eligible_share": f"{statistics.mean(r['eligible_share'] for r in chunk):.6f}",
                "mean_avg_miner_utility": f"{statistics.mean(r['avg_miner_utility'] for r in chunk):.6f}",
            }
        )
    return summary_rows


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def moving_average(values: List[float], window: int) -> List[float]:
    out: List[float] = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(sum(values[lo : i + 1]) / (i - lo + 1))
    return out


def maybe_plot(rows: List[Dict[str, float]], output_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    by_mechanism: Dict[str, List[Dict[str, float]]] = {}
    for row in rows:
        by_mechanism.setdefault(row["mechanism"], []).append(row)

    plt.figure(figsize=(10, 6))
    ax1 = plt.subplot(2, 1, 1)
    for mech, chunk in sorted(by_mechanism.items()):
        x = [int(r["round"]) for r in chunk]
        y = moving_average([r["utilization"] for r in chunk], 25)
        ax1.plot(x, y, label=mech)
    ax1.set_ylabel("Utilization (25-round MA)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2 = plt.subplot(2, 1, 2)
    for mech, chunk in sorted(by_mechanism.items()):
        x = [int(r["round"]) for r in chunk]
        y = moving_average([r["payout_ratio"] for r in chunk], 25)
        ax2.plot(x, y, label=mech)
    ax2.set_xlabel("Round")
    ax2.set_ylabel("Payout ratio (25-round MA)")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    miners = sample_miners(args.miners, rng)
    demands = generate_demands(args, rng)

    pps_rows = simulate_mechanism("pps", miners, demands, args, seed_offset=101)
    ppss_rows = simulate_mechanism("ppss", miners, demands, args, seed_offset=202)
    all_rows = pps_rows + ppss_rows

    per_round_fields = [
        "round",
        "regime",
        "mechanism",
        "demand",
        "total_action",
        "total_capacity",
        "utilization",
        "total_work",
        "revenue",
        "payout",
        "payout_ratio",
        "operator_margin",
        "eligible_share",
        "avg_miner_utility",
    ]
    write_csv(args.out_dir / "per_round.csv", all_rows, per_round_fields)

    summary_rows = summarize(all_rows)
    summary_fields = [
        "mechanism",
        "regime",
        "rounds",
        "mean_utilization",
        "mean_payout_ratio",
        "mean_operator_margin",
        "mean_eligible_share",
        "mean_avg_miner_utility",
    ]
    write_csv(args.out_dir / "summary.csv", summary_rows, summary_fields)

    maybe_plot(all_rows, args.out_dir / "trends.png")

    print(f"Wrote {args.out_dir / 'per_round.csv'}")
    print(f"Wrote {args.out_dir / 'summary.csv'}")
    if (args.out_dir / "trends.png").exists():
        print(f"Wrote {args.out_dir / 'trends.png'}")
    print("Done.")


if __name__ == "__main__":
    main()
