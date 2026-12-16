"""10x10 Trap GridWorld with instant-death lava pits."""


class HardGridWorld:
    ACTIONS = {
        0: (-1, 0),  # up
        1: (1, 0),   # down
        2: (0, -1),  # left
        3: (0, 1),   # right
    }

    def __init__(self, rows=10, cols=10, max_steps=100):
        self.rows = rows
        self.cols = cols
        self.max_steps = max_steps
        self.start = (0, 0)
        self.goal = (rows - 1, cols - 1)

        # Deadly lava pits (-1.0 reward & instant episode termination)
        self.lava_pits = {
            (2, 0), (2, 1), (2, 2),  # Blocks running straight down from start
            (0, 4), (1, 4),          # Blocks running straight right on top edge
            (5, 5), (5, 6), (6, 5),  # Central lava cluster
            (7, 8), (8, 8),          # Final guard pits right before (9, 9)
        }
        self.position = self.start
        self.steps = 0

    def reset(self):
        self.position = self.start
        self.steps = 0
        return self.position, {"steps": self.steps}

    def step(self, action):
        dr, dc = self.ACTIONS[action]
        next_r = max(0, min(self.rows - 1, self.position[0] + dr))
        next_c = max(0, min(self.cols - 1, self.position[1] + dc))

        self.position = (next_r, next_c)
        self.steps += 1

        if self.position in self.lava_pits:
            return self.position, -1.0, True, False, {"steps": self.steps, "died": True}

        if self.position == self.goal:
            return self.position, 1.0, True, False, {"steps": self.steps, "died": False}

        truncated = self.steps >= self.max_steps
        return self.position, -0.01, False, truncated, {"steps": self.steps, "died": False}
