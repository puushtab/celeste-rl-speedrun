"""Watch an agent play a room of the real game at normal speed (60 frames per second).

    python scripts/realgame_watch.py                                   # random agent
    python scripts/realgame_watch.py --model runs/realgame_dqn_room1/model   # trained SB3 DQN
"""
import argparse

from celeste_rl.realgame.gym_env import CelesteRealEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default="1")
    ap.add_argument("--model", default=None, help="SB3 DQN checkpoint (without .zip); random agent if omitted")
    ap.add_argument("--frameskip", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of taking the greedy one")
    a = ap.parse_args()
    env = CelesteRealEnv(room=a.room, frameskip=a.frameskip, realtime=True)
    model = None
    if a.model:
        from stable_baselines3 import DQN
        model = DQN.load(a.model, device="cpu")
    try:
        for ep in range(a.episodes):
            obs, _ = env.reset()
            done, info = False, {}
            while not done:
                if model is None:
                    act = env.action_space.sample()
                else:
                    act, _ = model.predict(obs, deterministic=not a.sample)
                obs, r, term, trunc, info = env.step(int(act))
                done = term or trunc
            print(f"episode {ep + 1}: " + (f"cleared in {info['clear_time']} frames" if info["clear_time"]
                                            else "did not clear") + f", deaths {info['deaths']}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
