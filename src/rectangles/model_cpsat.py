import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from ortools.sat.python import cp_model

from rectangles.base import OptimalProgram, Program, RandomProgram, Rectangle
from rectangles.ILP_rectangles import get_all_rectangles, rectangle_counts


def get_preceders(rects):
    overlapping_rects = []
    px = [r.pixels for r in rects]
    for i in range(1, len(rects)):
        pxi = px[i]
        for j in range(i):
            pxj = px[j]
            if pxj.issubset(pxi) or pxi.issubset(pxj):
                if len(pxi) < len(pxj):
                    overlapping_rects.append([i, j])
                else:
                    overlapping_rects.append([j, i])
    return overlapping_rects


def get_pixelwise_overlaps(img, rects):
    G = []
    B = []
    height, width = img.shape
    for i in range(height):
        for j in range(width):
            img_ij = img[i, j]
            for k, r in enumerate(rects):
                pixel_covered_by_rect = r.contains_pixel(i, j)
                color_is_correct = r.color == img_ij
                if pixel_covered_by_rect & color_is_correct:
                    G.append((i + 1, j + 1, k + 1))
                elif pixel_covered_by_rect & ~color_is_correct:
                    B.append((i + 1, j + 1, k + 1))
    return G, B


@dataclass
class ModelInputs:
    P: Program
    R: NDArray
    G: NDArray
    B: NDArray
    overlaps: set[tuple[int, int]]
    preceders: list[list[int, int, int]]

@dataclass 
class WarmStart:
    layer: list[int]
    inclusion: list[int]
    max_good: int

def compute_model_inputs(P: Program):
    start1 = time.time()
    R = get_all_rectangles(P)
    rectangle_counts(R)
    G, B = get_pixelwise_overlaps(P.paint(), R)
    overlaps = [
        (i + 1, j + 1) for i, j in combinations(range(len(R)), 2) if R[i].overlaps(R[j])
    ]
    preceders = get_preceders(R)
    print(f"Done Prepping Model Inputs! Time = {time.time() - start1:.02f} seconds")
    return ModelInputs(P, R, np.array(G), np.array(B), overlaps, preceders)


def build_model(x: ModelInputs, num_layers: int):
    ncr = len(x.R)  # ncr = number of candidate rectangles
    weights = [1] * ncr
    n_pixels = x.P.height * x.P.width
    model = cp_model.CpModel()

    # Define Variables
    layer_of_rect = [model.NewIntVar(0, num_layers, f"l_{i}") for i in range(ncr)]
    is_part_of_soln_rect = [model.NewBoolVar(f"b_{i}") for i in range(ncr)]
    max_good = [model.NewIntVar(0, num_layers, f"G_{i}") for i in range(n_pixels)]
    max_bad = [model.NewIntVar(0, num_layers, f"B_{i}") for i in range(n_pixels)]




    # Add background constraint
    index_bg = x.R.index(x.P.steps[0])
    model.add(layer_of_rect[index_bg] == 1)
    model.add(is_part_of_soln_rect[index_bg] == 1)

    # Add Indicator Constraint encoding that if layer > 0, then rectangle is included
    for i in range(ncr):
        model.Add(layer_of_rect[i] >= 1).OnlyEnforceIf(is_part_of_soln_rect[i])
        model.Add(layer_of_rect[i] == 0).OnlyEnforceIf(is_part_of_soln_rect[i].Not())

    # Add Objective to Minimize
    objective_expr = sum(
        weights[i] * is_part_of_soln_rect[i] for i in range(ncr)
    )  # + sum(layer_of_rect)
    model.Minimize(objective_expr)

    # Add constraint preventing rectangles from overlapping
    for i, j in x.overlaps:
        model.Add(layer_of_rect[i - 1] != layer_of_rect[j - 1]).OnlyEnforceIf(
            [is_part_of_soln_rect[i - 1], is_part_of_soln_rect[j - 1]]
        )

    # Add constraint preventing a small rectangle being covered by a large rectangle
    # for i, j in x.preceders:
    #     model.Add(layer_of_rect[i - 1] >= layer_of_rect[j - 1] + 1).OnlyEnforceIf(
    #         [is_part_of_soln_rect[i - 1], is_part_of_soln_rect[j - 1]]
    #     )

    # Add constraint ensuring that for each pixel in image,
    # At least one rectangle that could have produced that pixel is
    # included in solution.
    tmp = (x.G[:, 0] - 1) * x.P.width + (x.G[:, 1] - 1)
    for i in range(n_pixels):
        good_idx = x.G[tmp == i, 2] - 1
        model.add(sum(is_part_of_soln_rect[k] for k in good_idx) >= 1)

    # Add maximum equalities for reprojection
    tmp_bad = (x.B[:, 0] - 1) * x.P.width + (x.B[:, 1] - 1)
    for i in range(n_pixels):
        good_idx = x.G[tmp == i, 2] - 1
        bad_idx = x.B[tmp_bad == i, 2] - 1
        if len(bad_idx) > 0:
            model.AddMaxEquality(max_bad[i], [layer_of_rect[k] for k in bad_idx])
            model.AddMaxEquality(max_good[i], [layer_of_rect[k] for k in good_idx])

    # Add maximum comparison constraints
    for i in range(n_pixels):
        model.Add(max_good[i] >= max_bad[i] + 1)

    return model, layer_of_rect


def run_experiment_cpsat(save_path: Path, programs: list[Program]):
    global_start = time.time()

    # run through examples
    for P in programs:
        print(f"Starting Program {P.img_id}")
        print("-------------------------------------------")
        start = time.time()

        # Load model
        model_inputs = compute_model_inputs(P)
        model, layer_of_rect = build_model(model_inputs, len(P))

        # Run optimization
        solver = cp_model.CpSolver()
        solver.parameters.log_search_progress = True
        status = solver.Solve(model)

        # Extract results & save
        soln = [
            (i, solver.value(l))
            for i, l in enumerate(layer_of_rect)
            if solver.value(l) > 0
        ]
        soln = sorted(soln, key=lambda x: x[1])
        steps_optimal = [model_inputs.R[index] for index, layer in soln]

        Popt = OptimalProgram(
            P.height,
            P.width,
            steps_optimal,
            img_id=P.img_id,
            solve_time_seconds=time.time() - start,
        )
        Popt.save(save_path / f"{P.img_id}_optimal.json")

    print(f"ALL DONE: total time was {time.time() - global_start:.02f} seconds")


def construct_bad_example(h,w,n_colors, step_size):
    img = np.zeros((h,w))
    row_min = 0 
    col_min = 0
    row_max = h
    col_max = w
    color_counter = 0
    rectangles = []
    while (row_max > 0) & (col_max > 0):
        rectangles.append(Rectangle(row_min, row_max, col_min, col_max, color_counter % n_colors + 1))
        img[row_min:row_max, col_min:col_max] = color_counter % n_colors + 1
        color_counter += 1
        row_max -= step_size
        col_max -= step_size
    return Program(h,w,rectangles)




if __name__ == "__main__":
    # run_experiment_cpsat(
    #     dir=Path.cwd().parent / "data" / "test_experiment2", num_layers=6
    # )

    # Load Example program
    start = time.time()
    # rp = RandomProgram.load(Path.cwd().parent.parent / "test_experiment" / "programs" /"example_36_len_12.json")
    rp = construct_bad_example(30,30,2,3)

    model_inputs = compute_model_inputs(rp)
    model, layer_of_rect = build_model(model_inputs, len(rp))

    ### Do Optimization
    solver = cp_model.CpSolver()
    solver.parameters.log_search_progress = True
    # solver.parameters.max_time_in_seconds = 3600
    status = solver.Solve(model)

    #### Extract Solution
    soln = [(i, solver.value(l)) for i, l in enumerate(layer_of_rect) if solver.value(l) > 0]
    soln = sorted(soln, key = lambda x: x[1])
    steps_optimal = [model_inputs.R[index] for index,layer in soln]

    Popt = OptimalProgram(
        rp.height,
        rp.width,
        steps_optimal,
        img_id = rp.img_id,
        solve_time_seconds = time.time() - start)


    from rectangles.colors import get_tab10, BORDER_COLORS
    from rectangles.program_plotting import show_steps, upscale
    tab10 = get_tab10(BORDER_COLORS.GREEN)
    show_steps(Popt, tab10)

    pink = [r for r in model_inputs.R if r.color == 6]

    import matplotlib.pyplot as plt
    fig, axs= plt.subplots(1, len(pink), figsize=(10,1))
    for i in range(len(pink)):
        axs[i].imshow(tab10.colors[upscale(rp, 10, pink[i], 2)])
        axs[i].axis("off")


    fig.tight_layout()
    fig.show()







