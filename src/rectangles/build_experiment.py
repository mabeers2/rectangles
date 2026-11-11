import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from pprint import pprint

from rectangles.base import Program, RandomProgram
from rectangles.colors import Colors, get_tab10
from rectangles.program_plotting import show


@dataclass
class ExperimentDescription:
    qtys: list[int]
    program_lengths: list[int]
    destination_folder: Path
    seeds: list[int]
    colors: Colors
    height: int = 30
    width: int = 30
    max_width: int = 20
    max_height: int = 20
    img_id_func: Callable[[int, int], str] = lambda x, y: ""

    def __post_init__(self):
        self.dir_img_program = self.destination_folder / "img_program"
        self.dir_programs = self.destination_folder / "programs"
        self.dir_img_other = self.destination_folder / "img_other"
        self.dir_optimal = self.destination_folder / "optimal"
        if len(self.qtys) != len(self.program_lengths):
            raise ValueError("Required that len(qtys) == len(program_lengths)")

        if sum(self.seeds) < sum(self.qtys):
            S = (
                f"With {sum(self.qtys)} programs, requires {sum(self.qtys)}"
                f"seeds but only provided {len(self.seeds)}"
            )
            raise ValueError(S)

    def make_directories(self):
        self.destination_folder.mkdir(exist_ok=True)
        self.dir_img_program.mkdir(exist_ok=True)
        self.dir_programs.mkdir(exist_ok=True)
        self.dir_img_other.mkdir(exist_ok=True)
        self.dir_optimal.mkdir(exist_ok=True)
       


def build_experiment(exp: ExperimentDescription):
    """
    Given the experiment description given in exp:
    (1) save program examples as jsons in exp.destination_folder
    (2) save images of programs in exp.destination_folder/img
    """
    counter = 0
    for qty, program_length in zip(exp.qtys, exp.program_lengths):
        for i in range(qty):
            rp = RandomProgram.build(
                height=exp.height,
                width=exp.width,
                program_length=program_length,
                max_width=exp.max_width,
                max_height=exp.max_height,
                color_options=range(len(exp.colors)),
                seed=exp.seeds[counter],
                img_id=exp.img_id_func(counter + 1, program_length),
            )
            title = exp.img_id_func(counter + 1, program_length)
            rp.save(exp.destination_folder / "programs" / f"{title}.json") # save program
            img_path = exp.destination_folder / "img_program" / f"{title}.png"
            show(P=rp, colors=exp.colors, title=title, save=img_path)  # save program image
            counter += 1
    print("Built Experiment With the following properties:")
    print("-----------------------------------------------")
    pprint(exp, width=1)


