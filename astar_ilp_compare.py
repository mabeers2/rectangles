import numpy as np 
import matplotlib.pyplot as plt
from pathlib import Path
from rectangles.base import OptimalProgram, Program, RandomProgram, Rectangle
import pandas as pd
import seaborn as sns
from rectangles.colors import get_tab10, BORDER_COLORS
# from rectangles.program_plotting import upscale

def extract_attributes(p: Program, attr_list: list[str]):
    dct =  {a:getattr(p, a, 0) for a in attr_list}
    dct['length'] = len(p)
    return dct


def build_df(paths: list[Path], col_names:list[str])-> pd.DataFrame:
    programs = [OptimalProgram.load(p) for p in paths]
    df = pd.DataFrame([extract_attributes(p, col_names) for p in programs])
    return df

def load_data():
    # Load ILP results
    df_ilp = build_df(
        paths = (Path.cwd() / "test_experiment" / "optimal").glob("*.json"), 
        col_names = ['img_id', 'solve_time_seconds']
        ).rename(columns={
            "solve_time_seconds":"solve_time_ilp",
            "length":"len_ilp"
    })
    # Load Astar results
    df_astar = build_df(
        paths = (Path.cwd() / "test_experiment" / "optimal_astar").glob("*.json"), 
        col_names = ['img_id', 'solve_time_seconds', 'nodes_explored']
        ).rename(columns={
            "solve_time_seconds":"solve_time_astar",
            "length":"len_astar",
            "nodes_explored":"nodes_explored_astar"
    })
    # Merge
    df = pd.merge(df_ilp, df_astar, on = 'img_id')
    return df


def cdf_solve_times_plot(save=False):
    fig,ax = plt.subplots(1,1, figsize=(8,5))
    sns.ecdfplot(
        data = df.loc[:, ["solve_time_ilp", "solve_time_astar"]].rename(
            columns={"solve_time_ilp":"ILP (CP-SAT)", "solve_time_astar":"A*"}),
        log_scale=(True, False),
        ax=ax
    )
    ax.grid(True,which="major",ls="--",c='gray')
    # ax.set_facecolor("#e0e0e0")
    ax.set_xlabel("Time to Find Fewest Number of Rectangles Needed to Generate Image (Seconds)")
    ax.set_title("ECDFs of Optimization Times")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()


def example5(tab10, save=False):
    rp = RandomProgram.load(Path.cwd() / "test_experiment" / "programs" / "example_5_len_6.json")
    cmap = np.vstack((tab10.colors, np.ones(3)))
    img = rp.paint()
    for color in [2,5,6]:
        i,j = np.where(img == color)
        img[i,j] = -1
    fig,ax = plt.subplots(1,1)
    ax.imshow(cmap[img])
    ax.set_xticks([])
    ax.set_xticklabels([])
    ax.set_yticks([])
    ax.set_yticklabels([])
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()



def find_all_maximal_rectangles(binary_image: np.ndarray, color: int):
    """Finds all maximal rectangular subarrays of 1s in a 2D binary numpy array.

    A rectangle is 'maximal' if it cannot be extended in any of the 4 directions
    (up, down, left, or right) without including a 0 or going out of bounds.

    Returns:
      List of tuples: (top_row, left_col, bottom_row, right_col) inclusive.
    """
    if binary_image.size == 0:
        return []

    # Ensure boolean or integer 0/1 array
    grid = (binary_image > 0).astype(int)
    # grid = binary_image.copy()
    rows, cols = grid.shape

    # 1. Precompute vertical consecutive 1s ending at each cell (histogram heights)
    heights = np.zeros_like(grid)
    heights[0] = grid[0]
    for r in range(1, rows):
        heights[r] = (heights[r - 1] + 1) * grid[r]

    maximal_rectangles = []

    # 2. Process each row as the bottom edge of candidate rectangles
    for r in range(rows):
    # Append a 0 sentinel at the end to flush the stack
        h_row = np.append(heights[r], 0)
        stack = []  # Stores tuples of (start_col, height)

        for c, h in enumerate(h_row):
            start_col = c
            while stack and stack[-1][1] > h:
                left_col, rect_h = stack.pop()
                right_col = c - 1
                top_row = r - rect_h + 1

                # A rectangle is guaranteed maximal horizontally and upward by the stack.
                # To be maximal downward, it must either be at the bottom of the grid
                # OR at least one cell directly below it must be 0.
                if r == rows - 1 or not np.all(grid[r + 1, left_col : right_col + 1]):
                    maximal_rectangles.append(Rectangle(int(top_row), r+1, left_col, right_col+1, color))

                start_col = left_col

          # Only push non-zero heights; avoid duplicate heights on the stack
            if h > 0 and (not stack or stack[-1][1] < h):
                stack.append((start_col, h))

    return maximal_rectangles




def _upscale_image_only(binary_image, scaling):
    """
    if scaling is s, then turns every pixel into (s x s) pixels in a new image. 
    """
    h,w = binary_image.shape
    big_img = np.ones((scaling * h, scaling * w), dtype=int)
    for i in range(h):
        for j in range(w):
            big_img[
                scaling * i : scaling * (i + 1), scaling * j : scaling * (j + 1)
            ] = binary_image[i, j]
    return big_img


def upscale_binary(binary_image, scaling, r, color=2,border_width = 3):
    big_img = _upscale_image_only(binary_image, scaling)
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
    ] = color 
    return big_img


def example_maximal_rectangles(save=False):
    rp = RandomProgram.load(Path.cwd() / "test_experiment" / "programs" / "example_5_len_6.json")
    cmap = np.vstack((tab10.colors, np.ones(3)))
    img = rp.paint()
    for color in [2,5,6]:
        i,j = np.where(img == color)
        img[i,j] = -1

    blue = (img == -1) | (img == 0)
    bright_blue = np.array([0, 150, 255])/255.
    cmap = np.vstack((np.zeros(3), np.ones(3), bright_blue))
    R = find_all_maximal_rectangles(blue, 1)
    fig,axs = plt.subplots(2,3)
    counter =0 
    for i in range(2):
        for j in range(3):
            if counter < len(R):
                blue_hl = upscale_binary(blue, 10, R[counter])
                axs[i,j].imshow(cmap[blue_hl])
                axs[i,j].set_xticks([])
                axs[i,j].set_xticklabels([])
                axs[i,j].set_yticks([])
                axs[i,j].set_yticklabels([])
            else:
                axs[i,j].axis("off")
            counter += 1


    fig.suptitle("Maximal Rectangles for union(blue, erased)")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()





tab10 = get_tab10(BORDER_COLORS.GREEN)
df = load_data()
# cdf_solve_times_plot("./test_experiment/img_other/cdf_solve_times.png")
# example5(tab10, save='./test_experiment/img_other/state2.png')
example_maximal_rectangles('./test_experiment/img_other/maximal_rects_blue.png')

