"""
This file contains a variety of useful utility functions.
"""
from rectangles.base import Program, Rectangle
from dataclasses import dataclass, replace
from numpy.typing import NDArray

def get_all_possible_rects(
    height: int, width: int, color: None | int = None
) -> list[list[int, ...]]:
    s = []
    for rect_height in range(1, height + 1):
        for rect_width in range(1, width + 1):
            for start_row in range(height - rect_height + 1):
                for start_col in range(width - rect_width + 1):
                    rect = [
                        start_row,
                        start_row + rect_height,
                        start_col,
                        start_col + rect_width,
                    ]
                    if color is not None:
                        rect.append(color)
                    s.append(rect)
    return s


def count_rects(height: int, width: int, n_colors: int) -> int:
    """
    Counts how many rectangles are possible
    """
    s = 0
    for rect_height in range(1, height + 1):
        for rect_width in range(1, width + 1):
            s += (height + 1 - rect_height) * (width + 1 - rect_width)
    return s * n_colors


def compute_layers(P: Program) -> list[int]:
    """
    Program has steps organized serially. This function returns the layering
    of the rectangles if we simulated dropping them.
    e.g. suppose program defined by serially dropping rectangles [R1, R2, R3].
    This is represented in the program by [R1, R2, R3]. Suppose R1 is the background
    and R2 and R3 do not overlap. Then, the layers returned by this function would
    be [1,2,2].
    """
    if len(P) == 0:
        return []
    layer_representation = [1]
    for i in range(1, len(P)):
        rect_i = P.steps[i]
        for j in range(i - 1, -1, -1):
            rect_j = P.steps[j]
            if rect_i.overlaps(rect_j):
                layer_representation.append(layer_representation[j] + 1)
                break
    return layer_representation


def _assign_pixel_to_rectangle(i: int, j:int, steps: list[Rectangle], img: NDArray):
    """
    Returns index of rectangle in P.steps that's 
    responsible for producing color of pixel i,j
    """
    candidate = None
    for k in range(len(steps)-1, -1, -1):
        if (steps[k].color == img[i,j]) & (steps[k].contains_pixel(i,j)):
            candidate = k
            continue
        if (candidate is not None) and (steps[k].contains_pixel(i,j)): 
            break
    return candidate 



def _shrink(P: Program) -> Program:
    """
    Returns a program of equivalent length to input program but whose 
    rectangles are as small as possible. This works by:
    (1) For every pixel, assign the rectangle that produced in its color 
        in the image
    (2) Then, every rectangle is associated with a series of pixels it is 
        responsible for. The smallest rectangle is given by 
        [min(row_px), max(row_px), min(col_px), max(col_px)]
    """

    # Get pixel assignments
    img = P.paint()
    steps = P.steps
    pixel_assignments = {i:[] for i in range(len(P))}
    for i in range(P.height):
        for j in range(P.width):
            rectangle_index = _assign_pixel_to_rectangle(i,j, steps, img)
            pixel_assignments[rectangle_index].append((i,j))

    # Build series of rects that recreates same image with smaller rects.
    new_steps = []
    for i in range(len(P)):
        px = pixel_assignments[i]
        rows = [pixel[0] for pixel in px]
        cols = [pixel[1] for pixel in px]
        new_steps.append(
            Rectangle(
                min(rows), 
                max(rows)+1, 
                min(cols), 
                max(cols)+1, 
                steps[i].color
            )
        )

    # Make identical new program with smaller rectangles. 
    new_program = replace(P, steps=new_steps)
    return new_program


def shrink_rectangles(P: Program) -> Program:
    current_area = float('inf')
    next_area = sum(r.area for r in P.steps)
    while current_area > next_area:
        P = _shrink(P)
        current_area = next_area
        next_area = sum(r.area for r in P.steps)
    return P



if __name__ == "__main__":
    height = 30
    width = 30
    n_colors = 10
    S = (
        f"In a {height}x{width} grid, with {n_colors} possible colors, "
        f"{count_rects(height, width, n_colors):,} rectangles are possible."
    )
    print(S)

    tmp = get_all_possible_rects(30, 30, 1)

    # Visually check compute layers function
    from pathlib import Path

    from rectangles.base import RandomProgram, OptimalProgram
    from rectangles.colors import get_tab10
    from rectangles.program_plotting import BORDER_COLORS, show_steps

    rp = RandomProgram.load(
        Path.cwd().parent.parent / "test_experiment" / "programs" /"example_36_len_12.json"
    )
    tab10 = get_tab10(BORDER_COLORS.PINK)
    # show_steps(rp, tab10)
    print(f"layers are: {compute_layers(rp)}")



    shrunk_rp = shrink_rectangles(rp)
    show_steps(rp, tab10)
    show_steps(shrunk_rp, tab10)
    area_original = sum(r.area for r in rp.steps)
    area_shrunk = sum(r.area for r in shrunk_rp.steps)
    print(f"After shrinking, total area drops from {area_original} -> {area_shrunk}")
    print(f"shrunk layers are: {compute_layers(shrunk_rp)}")


    from pathlib import Path
    dir = Path.cwd().parent.parent / "test_experiment" / "optimal"
    rp_dir = Path.cwd().parent.parent / "test_experiment" / "programs"
    from rectangles.base import RandomProgram, OptimalProgram
    from rectangles.ILP_rectangles import get_all_rectangles

    for path in dir.glob("*.json"):
        P = OptimalProgram.load(path)
        RP = RandomProgram.load(rp_dir / path.name.replace("_optimal.", "."))
        if len(P) != len(RP):
            print(f"{path.name}: len(optimal) = {len(P)}, len(generating) = {len(RP)}")
        # R = get_all_rectangles(P)
        # cond1 = sum(1 for r in R if r.color == 3) == 1212
        # cond2 = sum(1 for r in R if r.color == 6) == 497
        # if cond1 and cond2:
        #     print(path)





