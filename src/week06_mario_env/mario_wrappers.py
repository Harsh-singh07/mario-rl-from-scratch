"""Super Mario Bros environment wrapper with Frame-Skip, Single-Life, and Stuck Detection."""

import numpy as np

# Compatibility shim for legacy gym + NumPy 2.x
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from nes_py.wrappers import JoypadSpace

from src.week06_mario_env.state_extractor import FrameStacker


def _patch_smb_numpy2():
    """Fixes uint8 scalar overflow in gym-super-mario-bros 7.4.0 on NumPy 2.x."""
    if not hasattr(SuperMarioBrosEnv, "_read_mem"):
        SuperMarioBrosEnv._x_position = property(
            lambda self: int(self.ram[0x6D]) * 0x100 + int(self.ram[0x86])
        )
        SuperMarioBrosEnv._left_x_position = property(
            lambda self: (int(self.ram[0x86]) - int(self.ram[0x071C])) % 256
        )


def _make_raw_mario(stage_id="SuperMarioBros-1-1-v0", render_mode=None):
    _patch_smb_numpy2()

    # Try modern Gymnasium API first (gym-super-mario-bros >= 8.x), fallback to 7.4.0
    try:
        import gymnasium as gym

        env = gym.make(stage_id, render_mode=render_mode)
    except Exception:
        try:
            env = gym_super_mario_bros.make(
                stage_id, apply_api_compatibility=True, disable_env_checker=True
            )
        except TypeError:
            env = gym_super_mario_bros.make(stage_id)

    return JoypadSpace(env, SIMPLE_MOVEMENT)


class MarioEnv:
    """Clean, Gymnasium-style Mario interface returning 832-dim pure-NumPy state vectors."""

    ACTION_MEANINGS = [
        "NOOP", "Right", "Right+A (Jump)", "Right+B (Run)",
        "Right+A+B (Run+Jump)", "A (Jump)", "Left",
    ]

    def __init__(
        self,
        stage_id="SuperMarioBros-1-1-v0",
        skip_frames=4,
        num_stack=4,
        max_stuck_steps=150,
        render_mode=None,
    ):
        self.render_mode = render_mode
        self.env = _make_raw_mario(stage_id=stage_id, render_mode=render_mode)
        self.skip_frames = skip_frames
        self.max_stuck_steps = max_stuck_steps
        self.stacker = FrameStacker(num_stack=num_stack)

        self.num_actions = len(SIMPLE_MOVEMENT)  # 7 actions
        self.state_dim = num_stack * 13 * 16     # 832 floats

        self.best_x = 0
        self.stuck_counter = 0
        self.last_rgb = None
        self.last_grid = None
    def reset(self):
        raw_out = self.env.reset()
        if isinstance(raw_out, tuple) and len(raw_out) == 2:
            rgb_frame, info = raw_out
        else:
            rgb_frame, info = raw_out, {}

        self.best_x = int(info.get("x_pos", 40))
        self.stuck_counter = 0
        self.last_rgb = rgb_frame

        state_vec, grid = self.stacker.reset(rgb_frame)
        self.last_grid = grid
        return state_vec, info


    def step(self, action):
        action = int(action)
        total_raw_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        # Repeat chosen button across `skip_frames` NES frames (essential for high jumps!)
        for _ in range(self.skip_frames):
            step_out = self.env.step(action)
            if len(step_out) == 5:
                rgb_frame, reward, term, trunc, info = step_out
            else:
                rgb_frame, reward, done, info = step_out
                term, trunc = bool(done), False

            if self.render_mode == "human":
                try:
                    self.env.render()
                except Exception:
                    pass

            self.last_rgb = rgb_frame
            total_raw_reward += float(reward)

            # End episode immediately on first life lost (Mario starts at life == 2)
            died = int(info.get("life", 2)) < 2
            flag_get = bool(info.get("flag_get", False))

            if term or died or flag_get:
                terminated = True
                break
            if trunc:
                truncated = True
                break

        # Track forward X progress to prevent camping in front of tall pipes
        current_x = int(info.get("x_pos", self.best_x))
        if current_x > self.best_x:
            self.best_x = current_x
            self.stuck_counter = 0
        else:
            self.stuck_counter += 1

        if not terminated and self.stuck_counter >= self.max_stuck_steps:
            truncated = True
            total_raw_reward -= 5.0  # Small penalty for stalling out

        # Scale raw (-15, 15) step rewards into ~[-1.0, +1.0] + flagpole bonus
        scaled_reward = total_raw_reward / 15.0
        if info.get("flag_get", False):
            scaled_reward += 2.0

        state_vec, grid = self.stacker.step(self.last_rgb)
        self.last_grid = grid
        return state_vec, scaled_reward, terminated, truncated, info

    def close(self):
        self.env.close()
