import numpy as np 
import matplotlib.pyplot as plt
from pathlib import Path
from rectangles.base import OptimalProgram, Program, RandomProgram, Rectangle
import pandas as pd
import seaborn as sns
from itertools import combinations
import networkx as nx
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


def nodes_explored_cdf(save=False):
    fig,ax = plt.subplots(1,1)
    sns.ecdfplot(
        data = df.loc[:, ['nodes_explored_astar']].rename(
            columns={"nodes_explored_astar":"Nodes Explored"}),
        log_scale=(True, False),
        ax=ax
    )
    ax.grid(True,which="major",ls="--",c='gray')
    ax.set_xlabel("Nodes Explored")
    ax.set_title("ECDF of Number of Nodes Explored by A* in test experiment")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()



def is_acyclic(vertices, edges):
    """Test whether the directed graph induced by vertices is acyclic."""
    vertices = set(vertices)
    indegree = {v: 0 for v in vertices}
    adjacency = {v: [] for v in vertices}

    for u, v in edges:
        if u in vertices and v in vertices:
            adjacency[u].append(v)
            indegree[v] += 1

    queue = [v for v in vertices if indegree[v] == 0]
    visited = 0

    while queue:
        u = queue.pop()
        visited += 1

        for v in adjacency[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)

    return visited == len(vertices)


def color_dependency_bound(state, erased=-1):
    """
    Compute |C| + minimum feedback vertex set size.

    Returns
    -------
    lower_bound : int
    fvs : set
        A minimum feedback vertex set.
    edges : set
        Directed color dependency edges (d, c).
    """
    state = np.asarray(state)
    colors = [
        c for c in np.unique(state)
        if c != erased
    ]

    if not colors:
        return 0, set(), set()

    # Compute bounding box for each visible color.
    boxes = {}

    for c in colors:
        positions = np.argwhere(state == c)
        y0, x0 = positions.min(axis=0)
        y1, x1 = positions.max(axis=0)
        boxes[c] = (y0, y1, x0, x1)

    # d -> c means some visible d pixel is inside bbox(c).
    edges = set()

    for c in colors:
        y0, y1, x0, x1 = boxes[c]
        region = state[y0:y1 + 1, x0:x1 + 1]

        for d in colors:
            if d == c:
                continue

            if np.any(region == d):
                edges.add((d, c))

    # Find a minimum feedback vertex set by enumeration.
    # This is inexpensive for a small color palette.
    fvs = None

    for size in range(len(colors) + 1):
        for subset in combinations(colors, size):
            remaining = set(colors) - set(subset)

            if is_acyclic(remaining, edges):
                fvs = set(subset)
                break

        if fvs is not None:
            break

    lower_bound = len(colors) + len(fvs)

    return lower_bound, fvs, edges


def make_color_dependency_graph1(save=False):
    rp = RandomProgram.load(Path.cwd() / "test_experiment" / "programs" / "example_23_len_10.json")

    lb, fvs,edges = color_dependency_bound(rp.paint())
    G = nx.DiGraph()
    G.add_edges_from(edges)
    cmap = np.vstack((tab10.colors, np.ones(3)))

    fig,(ax1,ax2) = plt.subplots(1,2, figsize=(8,4),layout="constrained")
    # pos = nx.spring_layout(G, seed=42)
    pos = nx.circular_layout(G)
    nx.draw(
         G,
         pos,
         with_labels=False,
         # node_color="lightblue",
         node_color = [cmap[c] for c in list(G.nodes)],
         node_size=1500,
         font_weight="bold",
         arrows=True,
         arrowsize=20,
         edge_color="gray",
         ax=ax1
    )
    ax2.imshow(cmap[rp.paint()])
    ax2.set_title("Original Image")
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()


def construct_bad_example(h,w,n_colors, step_size):
    img = np.zeros((h,w),dtype=int)
    row_min = 0 
    col_min = 0
    row_max = h
    col_max = w
    color_counter = 0
    while (row_max > 0) & (col_max > 0):
        img[row_min:row_max, col_min:col_max] = color_counter % n_colors + 1
        color_counter += 1
        row_max -= step_size
        col_max -= step_size
    return img



def easy_hard_overlays(save=False):
    OP = OptimalProgram.load("./test_experiment/img_other/hard_example.json")
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(6,3))
    easy = construct_bad_example(30,30,10,3) - 1
    lb, fvs,edges = color_dependency_bound(easy)
    G = nx.DiGraph()
    G.add_edges_from(edges)
    cmap = np.vstack((tab10.colors, np.ones(3)))
    ax1.imshow(cmap[easy])
    ax1.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False,labelbottom=False, labelleft=False)
    ax1.set_title("Easy Example")
    ax1.set_xlabel(f"Nodes Explored: {1}")
    hard = construct_bad_example(30,30,2,3) - 1
    lb, fvs,edges = color_dependency_bound(hard)
    G = nx.DiGraph()
    G.add_edges_from(edges)
    cmap = np.vstack((tab10.colors, np.ones(3)))
    ax2.imshow(cmap[hard])
    ax2.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False,labelbottom=False, labelleft=False)
    ax2.set_title("Difficult Example")
    ax2.set_xlabel(f"Nodes Explored: {OP.nodes_explored:,}")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()


def hard_example_steps(save=False):
    from rectangles.program_plotting import show_steps
    OP = OptimalProgram.load("./test_experiment/img_other/hard_example.json")
    show_steps(OP, tab10, save=save)




tab10 = get_tab10(BORDER_COLORS.GREEN)
df = load_data()
# cdf_solve_times_plot("./test_experiment/img_other/cdf_solve_times.png")
# example5(tab10, save='./test_experiment/img_other/state2.png')
# example_maximal_rectangles('./test_experiment/img_other/maximal_rects_blue.png')
# nodes_explored_cdf("./test_experiment/img_other/nodes_explored.png")
# nodes_explored_cdf()
# make_color_dependency_graph1("./test_experiment/img_other/cdg1.png")
# easy_hard_overlays("./test_experiment/img_other/easy_hard.png")
# hard_example_steps("./test_experiment/img_other/hard_steps.png")



