from pathlib import Path
from collections import defaultdict
from itertools import product, combinations
from copy import deepcopy
from typing import NamedTuple

import numpy as np
import pyomo.environ as pyo
from numpy.typing import NDArray
import matplotlib.pyplot as plt

from rectangles.base import Program, RandomProgram, Rectangle
from rectangles.colors import Colors

def get_corner_squares(P: Program) -> dict[tuple[int,str], set[tuple[int,int]]]:
    """
    Apply function over all 2x2 patches in image where the patch labelling is below.
    A corner exists if the 2x2 grid has a variety of patterns.
    [[A, B],
     [C, D]]
    """
    img = P.paint(1).tolist()
    h, w = len(img), len(img[0])
    corners = defaultdict(set)
    for r in range(h - 1):
        for c in range(w - 1):
            A = img[r][c]
            B = img[r][c + 1]
            C = img[r + 1][c]
            D = img[r + 1][c + 1]

            # Check 4 Exterior Corners
            if (A != B) & (A != C) & (A != -1):
                corners[(A, "lower right")].add((r - 1, c - 1))
            if (B != A) & (B != D) & (B != -1):
                corners[(B, "lower left")].add((r - 1, c))
            if (C != A) & (C != D) & (C != -1):
                corners[(C, "upper right")].add((r, c - 1))
            if (D != C) & (D != B) & (D != -1):
                corners[(D, "upper left")].add((r, c))

            # Check 4 Interior Corners
            if (A == B) & (A == C) & (A != D) & (A != -1):
                corners[(A, "upper right")].add((r, c - 1))
                corners[(A, "lower left")].add((r - 1, c))
                corners[(A, "lower right")].add((r - 1, c - 1))
            if (B == A) & (B == D) & (B != C) & (B != -1):
                corners[(B, "upper left")].add((r, c))
                corners[(B, "lower right")].add((r - 1, c-1))
                corners[(B, "lower left")].add((r - 1, c))
            if (C == A) & (C == D) & (C != B) & (C != -1):
                corners[(C, "upper left")].add((r, c))
                corners[(C, "lower right")].add((r - 1, c-1))
                corners[(C, "upper right")].add((r, c-1))
            if (D == B) & (D == C) & (D != A) & (D != -1):
                corners[(D, "lower left")].add((r-1, c))
                corners[(D, "upper right")].add((r, c-1))
                corners[(D, "upper left")].add((r, c))
    return corners



def infer_corners(
    corners: dict[tuple[int,str], set[tuple[int,int]]],
    img: NDArray
) -> dict[tuple[int,str], set[tuple[int,int]]]:
    
    colors = {key[0] for key in corners.keys()}
    new_corners = deepcopy(corners)
    for color in colors:
        try:
            C = corners[(color, "upper left")]
            for c1, c2 in combinations(C, 2):
                candidate_corner = (min(c1[0], c2[0]) , min(c1[1], c2[1]))
                if img[*candidate_corner] != color:
                    new_corners[(color, 'upper left')].add(candidate_corner)
        except KeyError: 
            continue
        try:
            C = corners[(color, "upper right")]
            for c1, c2 in combinations(C, 2):
                candidate_corner = (min(c1[0], c2[0]) , max(c1[1], c2[1]))
                if img[*candidate_corner] != color:
                    new_corners[(color, 'upper right')].add(candidate_corner)
        except KeyError: 
            continue
        try:
            C = corners[(color, "lower left")]
            for c1, c2 in combinations(C, 2):
                candidate_corner = (max(c1[0], c2[0]) , min(c1[1], c2[1]))
                if img[*candidate_corner] != color:
                    new_corners[(color, 'lower left')].add(candidate_corner)
        except KeyError: 
            continue
        try:
            C = corners[(color, "lower right")]
            for c1, c2 in combinations(C, 2):
                candidate_corner = (max(c1[0], c2[0]) , max(c1[1], c2[1]))
                if img[*candidate_corner] != color:
                    new_corners[(color, 'lower right')].add(candidate_corner)
        except KeyError: 
            continue
    return new_corners


def build_rectangles_from_corners(
    corners:dict[tuple[int,str], set[tuple[int,int]]]
) -> list[Rectangle]:

    rectangles = []
    pairs = [('upper left', 'lower right'), ('upper right', 'lower left')]
    colors = {key[0] for key in corners.keys()}

    for color in colors: 
        upper_left_corners = corners[(color, 'upper left')]
        lower_right_corners = corners[(color, 'lower right')]
        for r1,c1 in upper_left_corners:
            for r2,c2 in lower_right_corners: 
                if (r1 <= r2) & (c1 <= c2):
                    rectangles.append(Rectangle(r1, r2+1, c1, c2+1, color))
        upper_right_corners = corners[(color, 'upper right')]
        lower_left_corners = corners[(color, 'lower left')]
        for r1,c1 in upper_right_corners:
            for r2,c2 in lower_left_corners: 
                if (r1 <= r2) & (c1 >= c2):
                    rectangles.append(Rectangle(r1, r2+1, c2, c1+1, color))
    return rectangles


def rectangle_counts(rectangles: list[Rectangle], colors: Colors | None = None):
    print(f"Total Number of Rectangles is: {len(rectangles)}")
    print("----------------------------------------------------")
    out = {}
    for r in rectangles:
        if r.color not in out:
            out[r.color] = 0
        out[r.color] += 1
    for color, count in out.items():
        if colors is not None:
            print(f"Color {colors.names[color]:12} contributes {count:5d} rectangles")
        else:
            print(f"Color {color} contributes {count:5d} rectangles")



def apply_filter_1(
    R: list[Rectangle], img_px: dict[int, set[tuple[int, int]]]
) -> list[Rectangle]:
    """
    Considering the provided rectangles, evaluate each rectangles explanatory power,
    meaning the set of pixels it explains in the image.
    ** If two rectangles have identical explanatory power, keep only the smallest **
    ** also remove any rectangle with zero explanatory power **
    """
    smallest = {}
    for i, rectangle in enumerate(R):
        explained_pixels = frozenset(
            rectangle.pixels.intersection(img_px[rectangle.color])
        )
        if len(explained_pixels) == 0:
            continue
        if explained_pixels not in smallest:
            smallest[explained_pixels] = rectangle
        else:
            if rectangle.area < smallest[explained_pixels].area:
                smallest[explained_pixels] = rectangle
    return [value for key, value in smallest.items()]



def apply_filter_4(R: list[Rectangle], img_px: dict[int, set[tuple[int, int]]]):
    impure = []
    pure = {}
    pure_lst = []
    for r in R:
        if r.pixels.issubset(img_px[r.color]):
            pure_lst.append(r)
            if r.color not in pure:
                pure[r.color] = set()
            pure[r.color].add(r)
        else:
            impure.append(r)

    rejected = set()
    for color_rectangles in pure.values():
        for r1, r2 in combinations(color_rectangles, 2):
            if r1.pixels.issubset(r2.pixels):
                rejected.add(r1)
            elif r2.pixels.issubset(r1.pixels):
                rejected.add(r2)
    pure_lst = [r for r in pure_lst if r not in rejected]
    pure_lst.extend(impure)
    return pure_lst



def get_pixel_dictionary(img: NDArray) -> dict[int, set[tuple[int, int]]]:
    """
    Given a Program that makes an image, return a dictionary of the form:
    {
            color_1: set( (i,j), ...),
            color_2: set( (i,j), ...)
    }
    where i,j are the pixels in the image that have the corresponding color.
    """
    height, width = img.shape
    img = img.tolist()
    img_px = {}
    for i, j in product(range(height), range(width)):
        color_ij = img[i][j]
        if color_ij not in img_px:
            img_px[color_ij] = set()
        img_px[color_ij].add((i, j))
    return img_px


def get_all_rectangles(P: Program) -> list[Rectangle]:
    corners = get_corner_squares(P)
    corners2 = infer_corners(corners, P.paint())
    pixel_dct = get_pixel_dictionary(P.paint())
    R = build_rectangles_from_corners(corners2)
    R1 = apply_filter_1(R, pixel_dct)
    R2 = apply_filter_4(R1, pixel_dct)
    # rectangle_counts(R2)
    return R2




if __name__ == "__main__":
    P = RandomProgram.load(
        Path.cwd().parent.parent / "test_experiment" / "programs" / "example_45_len_14.json"
    )
    corners = get_corner_squares(P)
    corners2 = infer_corners(corners, P.paint())
    pixel_dct = get_pixel_dictionary(P.paint())
    R = build_rectangles_from_corners(corners2)
    R1 = apply_filter_1(R, pixel_dct)
    R2 = apply_filter_4(R1, pixel_dct)
    rectangle_counts(R2)

    # from program_plotting import upscale2
    # from colors import get_tab10, BORDER_COLORS
    # import matplotlib.pyplot as plt

    # tab10 = get_tab10(BORDER_COLORS.GREEN)
    # color = 1
    # upper_left = [Rectangle(i,i+1, j,j+1, color) for i,j in corners2[(color, "upper left")]]
    # img = upscale2(P, 10, upper_left, 2)
    # fig,ax = plt.subplots(1,1)
    # ax.imshow(tab10.colors[img])
    # fig.tight_layout()
    # fig.show()

    # upper_left = [Rectangle(i,i+1, j,j+1, color) for i,j in corners[(color, "upper left")]]
    # img = upscale2(P, 10, upper_left, 2)
    # fig,ax = plt.subplots(1,1)
    # ax.imshow(tab10.colors[img])
    # ax.set_title("original")
    # fig.tight_layout()
    # fig.show()














