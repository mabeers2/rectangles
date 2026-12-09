"""
This file contains a bunch of class definitions that the project is based on:
(1) class Rectangle
(2) class Program
(3) class RandomProgram , inherits from Program
(4) class OptimalProgram, inherits from Program
(5) ***class UserProgram, inherits from Program, saves timing & actions. Not yet implemented
        because depends on experiment.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import asdict, dataclass, field
from functools import cached_property
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Rectangle:
    row_min: int
    row_max: int
    col_min: int
    col_max: int
    color: int

    @cached_property
    def pixels(self):
        px = set()
        for i in range(self.row_min, self.row_max):
            for j in range(self.col_min, self.col_max):
                px.add((i, j))
        return px

    @property
    def height(self):
        return self.row_max - self.row_min

    @property
    def width(self):
        return self.col_max - self.col_min

    @property
    def area(self):
        return self.width * self.height

    def contains_pixel(self, i: int, j: int):
        return (self.row_min <= i < self.row_max) & (self.col_min <= j < self.col_max)

    def overlaps(self, rect: Rectangle):
        column_overlap = (
            (self.col_min <= rect.col_min < self.col_max)
            or (self.col_min < rect.col_max < self.col_max)
            or (rect.col_min <= self.col_min < rect.col_max)
            or (rect.col_min < self.col_max < rect.col_max)
        )
        row_overlap = (
            (self.row_min <= rect.row_min < self.row_max)
            or (self.row_min < rect.row_max < self.row_max)
            or (rect.row_min <= self.row_min < rect.row_max)
            or (rect.row_min < self.row_max < rect.row_max)
        )
        return row_overlap & column_overlap

    def union(self, rect: Rectangle):
        if self.color != rect.color:
            raise ValueError("Colors do not match")
        return Rectangle(
            min(self.row_min, rect.row_min),
            max(self.row_max, rect.row_max),
            min(self.col_min, rect.col_min),
            max(self.col_max, rect.col_max),
            self.color
        )


@dataclass(frozen=True)
class Program:
    height: int
    width: int
    steps: list[Rectangle]
    program_type: str = "base"
    img_id: str = ""

    def __post_init__(self):
        if self.program_type not in ["user", "random", "optimal", "base"]:
            raise ValueError(
                "Program type must be one of ['user', 'random', 'optimal', 'base'] "
            )

    def paint(self, pad=0) -> NDArray:
        h = self.height + 2 * pad
        w = self.width + 2 * pad
        canvas = -np.ones((h, w), dtype=int)
        for r in self.steps:
            rmin = r.row_min + pad
            rmax = r.row_max + pad
            cmin = r.col_min + pad
            cmax = r.col_max + pad
            canvas[rmin:rmax, cmin:cmax] = r.color
        return canvas

    def __len__(self):
        return len(self.steps)

    @cached_property
    def description(self):
        x = []
        for r in self.steps:
            x.append([r.row_min, r.row_max, r.col_min, r.col_max, r.color])
        return np.array(x)

    def save(self, path: Path):
        with open(path, "w") as output_file:
            json.dump(asdict(self), output_file, indent=4)

    @classmethod
    def load(cls, path: Path):
        with open(path, "r") as file:
            dct = json.load(file)
        steps = [Rectangle(**r) for r in dct["steps"]]
        dct["steps"] = steps
        return cls(**dct)


@dataclass(frozen=True)
class RandomProgram(Program):
    seed: int | None = None

    @staticmethod
    def build(
        height,
        width,
        program_length,
        max_width,
        max_height,
        color_options,
        seed=None,
        img_id="",
    ):
        """
        Rectangle ADD operations are randomly generated with 2 constraints.

        (1) The image must change after every ADD operation. For instance it is not allowed to set the
                background to red and immediately put a red rectangle on top of it.
        (2) ADD operation k+1 must leave at least one pixel visible from each of add operations 1,2, ..., k.

        These constraints result in a reasonably strong correlation between program length and difficulty.
        Programs that, say, add 10 rectangles which are then all covered by rectangle 11 are avoided.
        """

        def get_two_numbers_within_bounds_and_radius(bounds, radius):
            """
            returns 2 random numbers (x1, x2) so that:
            (1) bounds[0] <= x1 < bounds[1]
            (2) bounds[0] <= x2 < bounds[1]
            (3) 0 < |x1 - x2| < radius
            """
            x1 = rng.choice(range(bounds[0], bounds[1]))
            low = max(0, x1 - radius)
            high = min(bounds[1], x1 + radius)
            options = [x for x in range(low, high) if x != x1]
            x2 = rng.choice(options)
            return x1, x2

        if seed is not None:
            rng = np.random.default_rng(seed=seed)
        else:
            rng = np.random.default_rng()
        steps = np.ones((program_length, 5), dtype=int)
        steps[0] = np.array([0, height, 0, width, rng.choice(color_options)])
        S = [{(i, j) for i, j in product(range(height), range(width))}]
        i = 1
        current_image = Program(height, width, [Rectangle(*r) for r in steps]).paint()
        while i < len(steps):
            x1, x2 = get_two_numbers_within_bounds_and_radius(
                bounds=(0, width), radius=max_width
            )
            y1, y2 = get_two_numbers_within_bounds_and_radius(
                bounds=(0, height), radius=max_height
            )
            ylow = min(y1, y2)
            yhigh = max(y1, y2)
            xlow = min(x1, x2)
            xhigh = max(x1, x2)
            steps[i] = np.array(
                [ylow, yhigh, xlow, xhigh, int(rng.choice(color_options))]
            )
            proposal_image = Program(height, width, [Rectangle(*r) for r in steps[: i + 1]]).paint()
            S_proposal = {(i, j) for i, j in product(range(ylow, yhigh), range(xlow, xhigh))}
            n_visible_px_per_add = [len(S[j].difference(*S[j + 1 :], S_proposal)) for j in range(len(S))]
            if np.any(proposal_image != current_image) and not any(nvpx == 0 for nvpx in n_visible_px_per_add):
                current_image = proposal_image
                S.append(S_proposal)
                i += 1

        RP = RandomProgram(
            height=height,
            width=width,
            steps=[Rectangle(*r) for r in steps.tolist()],
            program_type="random",
            img_id=img_id,
            seed=seed,
        )
        return RP


@dataclass(frozen=True)
class OptimalProgram(Program):
    solve_time_seconds: int = -1
    program_type: str = "optimal"
    nodes_explored: int = 0


@dataclass(frozen=True)
class UserProgram(Program):
    solve_time_seconds: int = -1
    program_type: str = "optimal"
    actions: dict = field(default_factory=dict)


class Tests(unittest.TestCase):
    def test_overlaps(self):
        from itertools import combinations
        from utils import get_all_possible_rects

        R = get_all_possible_rects(10, 10, 1)
        rects = [Rectangle(*r) for r in R]
        for r1, r2 in combinations(rects, 2):
            self.assertEqual(
                r1.overlaps(r2), len(r1.pixels.intersection(r2.pixels)) > 0
            )


if __name__ == "__main__":
    unittest.main(exit=False)

    RP = RandomProgram.build(
        height=30,
        width=30,
        program_length=12,
        max_width=20,
        max_height=20,
        color_options=list(range(10)),
        seed=234,
        img_id="test example",
    )

    # P = RandomProgram.load(Path.cwd().parent / "data" / "test_experiment2" / "example_4_len_8.json")
