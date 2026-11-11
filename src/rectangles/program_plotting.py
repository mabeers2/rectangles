from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np

from rectangles.base import Program, RandomProgram, Rectangle, OptimalProgram
from rectangles.colors import BORDER_COLORS, Colors, get_tab10


def show(
    P: Program,
    colors: Colors,
    title: str = "",
    size: tuple[int, int] = (6, 6),
    save: Path | bool = False,
):
    fig, ax = plt.subplots(1, 1, figsize=size)
    ax.imshow(colors.colors[P.paint()])
    if title == "":
        title = P.img_id
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()


def _upscale_image_only(P, scaling):
    """
    if scaling is s, then turns every pixel into (s x s) pixels in a new image. 
    """
    big_img = np.ones((scaling * P.height, scaling * P.width), dtype=int)
    small_img = P.paint()
    for i in range(P.height):
        for j in range(P.width):
            big_img[
                scaling * i : scaling * (i + 1), scaling * j : scaling * (j + 1)
            ] = small_img[i, j]
    return big_img


def upscale(
    P: Program,
    scaling: int,
    highlight: list[Rectangle] | Rectangle | None = None,
    highlight_colors: list[int] | int = -1, 
    border_width: int = 5,
):
    big_img = _upscale_image_only(P, scaling)
    if highlight is None:
        return big_img
    if isinstance(highlight, Rectangle):
        highlight = [highlight]
    if isinstance(highlight_colors, int):
        highlight_colors = [highlight_colors] * len(highlight)
    for r, color in zip(highlight, highlight_colors):
        ymin = r.row_min
        ymax = r.row_max
        xmin = r.col_min
        xmax = r.col_max
        big_img[
            scaling * ymin : scaling * ymin + border_width,
            scaling * xmin : scaling * xmax,
        ] = color  # top
        big_img[
            scaling * ymax - border_width : scaling * ymax,
            scaling * xmin : scaling * xmax,
        ] = color  # bottom
        big_img[
            scaling * ymin : scaling * ymax,
            scaling * xmin : scaling * xmin + border_width,
        ] = color  # left
        big_img[
            scaling * ymin : scaling * ymax,
            scaling * xmax - border_width : scaling * xmax,
        ] = color  # right
    return big_img


def show_steps(
    P: Program,
    colors: Colors,
    scaling: int = 10,
    border_width: int = 2,
    ncol: int = 4,
    title: str = "",
    save: Path | bool = False,
):
    nrow = max(2, np.ceil((len(P) + 1) / ncol).astype(int))
    fig, axs = plt.subplots(nrow, ncol, figsize=(8, 2 * nrow))
    k = 0
    for i in range(nrow):
        for j in range(ncol):
            axs[i, j].axis("off")
            if k < len(P):
                tmp_program = Program(P.height, P.width, P.steps[: k + 1])
                highlight_rectangle = tmp_program.steps[-1]
                img = upscale(
                    P = tmp_program, 
                    scaling=scaling, 
                    highlight=highlight_rectangle, 
                    highlight_colors=-1,
                    border_width=border_width)
                axs[i, j].imshow(colors.colors[img])
                axs[i, j].set_title(f"Step {k + 1}")
            elif (i == nrow - 1) & (j == ncol - 1):
                axs[i, j].imshow(colors.colors[P.paint()])
                axs[i, j].set_title("Full Image")
            k += 1
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()




    

def plot_solution_times(programs: list[Program], time_attribute: str, save: Path|bool = False):

    from rectangles.ILP_rectangles import get_all_rectangles
    n_rectangles = [len(get_all_rectangles(p)) for p in programs]
    times_in_minutes = [getattr(p, time_attribute) / 60 for p in programs]
    fig,ax = plt.subplots(1,1, figsize=(6,6))
    ax.scatter(n_rectangles, times_in_minutes)
    ax.set_xlabel("Number of Rectangles Solver has to Select From")
    ax.set_ylabel("Time to Optimal Solution (Minutes)")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()




def show_examples_grid(
    programs: list[Program], 
    colors: Colors,
    figsize: tuple[int,int] = (10,10),
    grid_dimensions: tuple[int,int] = (5,5),
    save: Path | None = None
):
    counter = 0
    fig,axs = plt.subplots(*grid_dimensions, figsize=figsize)
    for i in range(grid_dimensions[0]):
        for j in range(grid_dimensions[1]):
            try:
                img = colors.colors[programs[counter].paint()]
                axs[i,j].imshow(img)
            except IndexError:
                pass
            axs[i,j].axis("off")
            counter += 1
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()



def _inferred_corner_helper(corners, corner_types, target_color, corner_colors):
    """Build rectangles from pixels"""
    highlight = []
    highlight_colors = []
    for corner_type,color in zip(corner_types, corner_colors):
        pixels = corners[(target_color, corner_type)]
        highlight.extend([Rectangle(px[0], px[0]+1, px[1], px[1]+1, color) for px in pixels])
        highlight_colors.extend([color] * len(pixels))
    return highlight, highlight_colors


def plot_inferred_corners(
    P: Program, 
    C: Colors, 
    target_color: int, 
    corner_type: str,
    save: Path|bool=False):

    from rectangles.ILP_rectangles import get_corner_squares, infer_corners
    corners = get_corner_squares(P)
    corners2 = infer_corners(corners, P.paint()) # inferred corners

    corner_types = [corner_type]#['upper left', 'upper right', 'lower left', 'lower right']
    corner_colors = [-1,-2,-3,-4]
    highlight, highlight_colors = _inferred_corner_helper(corners, corner_types, target_color,corner_colors)
    highlight2, highlight_colors2 = _inferred_corner_helper(corners2, corner_types, target_color,corner_colors)
    img_corners = upscale(P,10,highlight, [-1]*len(highlight), 2)
    img_corners2 = upscale(P,10,highlight2, [-1]*len(highlight2), 2)

    fig,(ax1, ax2) = plt.subplots(1,2, figsize=(10,5.5))
    ax1.imshow(C.colors[img_corners])
    ax1.axis("off")
    ax1.set_title(f"{corner_type} corners, color {C.names[target_color]}")
    ax2.imshow(C.colors[img_corners2])
    ax2.axis('off')
    ax2.set_title(f"Additional inferred {corner_type} corners, color {C.names[target_color]}")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()






if __name__ == "__main__":
    # P = Program.load(Path.cwd().parent / "data" / "test_experiment" / "example_6_len_12.json")
    P = RandomProgram.load(
        Path.cwd().parent.parent / "test_experiment" / "programs" / "example_36_len_12.json"
    )
    tab10 = get_tab10(BORDER_COLORS.YELLOW)

    # show(P, tab10)
    # show_steps(P, tab10, border_width=2)


    plot_inferred_corners(P, tab10, 5, 'lower left',False)
    tab102 = get_tab10(BORDER_COLORS.GREEN)
    plot_inferred_corners(P, tab102, 5, 'upper right',False)
    # path_to_optimal_solutions = Path.cwd().parent.parent / "test_experiment" / "optimal"
    # plot_solution_times(
    #     programs = [OptimalProgram.load(path) for path in path_to_optimal_solutions.glob("*.json")],
    #     time_attribute = "solve_time_seconds",
    #     save = False
    # )

    # path_to_programs = Path.cwd().parent.parent / "test_experiment" / "programs"
    # show_examples_grid(
    #     programs = [RandomProgram.load(p) for p in path_to_programs.glob('*.json')],
    #     colors = tab10,
    # )

    from rectangles.ILP_rectangles import get_all_rectangles, rectangle_counts
    R = get_all_rectangles(P)
    rectangle_counts(R)



