"""Anti-Overfitting Mario Environment: Random No-Op Starts + Action Memory + Multi-Stage Workers."""

import multiprocessing as mp
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from src.week06_mario_env.mario_wrappers import MarioEnv


class GeneralistMarioEnv:
    """
    Adds two critical capabilities to MarioEnv:
    1. Random No-Op Starts (0..28 NES frames) so enemy positions shift every episode.
    2. Proprioceptive Controller Memory (appends 7-dim one-hot of previous action -> 839 dims)
       so the network learns to release the NES 'A' jump latch 100% on its own!
    """

    def __init__(self, stage_id="SuperMarioBros-1-1-v0", max_noop_frames=28, seed=42):
        self.mario = MarioEnv(stage_id=stage_id, skip_frames=4, num_stack=4, render_mode=None)
        self.num_actions = self.mario.num_actions  # 7
        self.state_dim = self.mario.state_dim + self.num_actions  # 832 + 7 = 839
        self.ACTION_MEANINGS = self.mario.ACTION_MEANINGS
        self.max_noop_frames = max_noop_frames
        self.rng = np.random.default_rng(seed)
        self.last_rgb = None

    def _augment(self, vis_state, last_action):
        act_onehot = np.zeros(self.num_actions, dtype=np.float32)
        act_onehot[int(last_action)] = 1.0
        return np.concatenate((vis_state.astype(np.float32), act_onehot))

    def reset(self, fixed_noop=None):
        vis_state, info = self.mario.reset()

        noop_count = (
            int(self.rng.integers(0, self.max_noop_frames + 1))
            if fixed_noop is None
            else int(fixed_noop)
        )

        # Advance enemies by `noop_count` single NES frames so timing can't be memorized!
        rgb = self.mario.last_rgb
        for _ in range(noop_count):
            step_out = self.mario.env.step(0)
            rgb = step_out[0]

        if noop_count > 0:
            vis_state, grid = self.mario.stacker.reset(rgb)
            self.mario.last_rgb = rgb
            self.mario.last_grid = grid

        self.last_rgb = self.mario.last_rgb
        return self._augment(vis_state, last_action=0), info

    def step(self, action):
        action = int(action)
        vis_state, reward, terminated, truncated, info = self.mario.step(action)
        self.last_rgb = self.mario.last_rgb
        return self._augment(vis_state, last_action=action), reward, terminated, truncated, info

    def close(self):
        self.mario.close()


def _worker_loop(remote, parent_remote, stage_id, seed):
    parent_remote.close()
    env = GeneralistMarioEnv(stage_id=stage_id, max_noop_frames=28, seed=seed)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                next_s, rew, term, trunc, info = env.step(int(data))
                done = term or trunc
                x_pos = int(info.get("x_pos", 0))
                flag = bool(info.get("flag_get", False))
                if done:
                    next_s, _ = env.reset()
                remote.send((next_s, rew, term, done, x_pos, flag, stage_id))
            elif cmd == "reset":
                s, _ = env.reset()
                remote.send(s)
            elif cmd == "close":
                env.close()
                remote.close()
                break
    except EOFError:
        env.close()


class MultiStageVecEnv:
    """Runs 6 NES emulators in parallel across Overworld (1-1, 2-1) & Underground (1-2)."""

    DEFAULT_STAGES = (
        "SuperMarioBros-1-1-v0",
        "SuperMarioBros-1-1-v0",
        "SuperMarioBros-1-1-v0",
        "SuperMarioBros-1-1-v0",
        "SuperMarioBros-1-2-v0",  # Underground regularizer
        "SuperMarioBros-2-1-v0",  # New obstacle layouts regularizer
    )

    def __init__(self, stages=DEFAULT_STAGES):
        self.stages = stages
        self.num_envs = len(stages)
        self.state_dim = 839
        self.num_actions = 7
        ctx = mp.get_context("spawn")

        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.procs = [
            ctx.Process(target=_worker_loop, args=(wr, r, stg, 100 + i), daemon=True)
            for i, (wr, r, stg) in enumerate(zip(self.work_remotes, self.remotes, stages))
        ]
        for p in self.procs:
            p.start()
        for wr in self.work_remotes:
            wr.close()

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", int(a)))
        out = [r.recv() for r in self.remotes]
        ns, rews, terms, dones, xs, flags, stgs = zip(*out)
        return (
            np.stack(ns),
            np.array(rews, dtype=np.float32),
            np.array(terms, dtype=np.float32),
            dones,
            xs,
            flags,
            stgs,
        )

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join()
