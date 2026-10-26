"""Small CPU checks of the published model and simulator."""

import argparse
import json

import torch

from pig.planning.cem import GtaOracle
from pig.replay import replay_report, sample_starts
from pig.sim.duel import GtaDuelEnv


def planner_step():
    starts = sample_starts()
    env = GtaDuelEnv(
        [next(iter(starts))],
        starts=starts,
        agent_arm="T2",
        target_arm="T2",
        opponents=["D-GTA2"],
        plant="learned_lazer",
        collision_distance_m=10,
        crippled_health=400,
        cannon_axes_m=(4.5, 1.5, 8),
        device="cpu",
    )
    teacher = GtaOracle(env, use_graph=False)
    # This tiny search demonstrates the API; reported experiments use the full search.
    teacher.horizon = 2
    teacher.blocks = 1
    teacher.iterations = 1
    action = teacher.act(env)
    env.step(action)
    return {
        "action": action.tolist(),
        "elapsed_s": env.time_s.tolist(),
        "finite": bool(torch.isfinite(env.state.p_m).all()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", action="store_true", help="also run a tiny CEM step")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {"replay": replay_report()}
    if args.planner:
        result["planner"] = planner_step()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
