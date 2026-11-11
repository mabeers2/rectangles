"""
This file contains functions and classes related to specifying the colors of
rectangles in an image of overlapping rectangles.
"""

from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import hex2color
from numpy.typing import NDArray


class Colors:
    def __init__(self, names, colors, title=""):
        assert len(names) == len(colors)
        self.title = title
        self.n = len(names)
        self.names = names
        self.color_dct = {name: color for name, color in zip(names, colors)}
        self.colors = colors

    def show(self, size=(10, 5), save=False):
        ncol = 5
        nrow = np.ceil(self.n / 5).astype(int)
        fig, axs = plt.subplots(nrow, ncol, figsize=size)
        counter = 0
        for i in range(nrow):
            for j in range(ncol):
                if counter < self.n:
                    color_name = self.names[counter]
                    axs[i, j].set_title(color_name)
                    axs[i, j].imshow(self.color_dct[color_name].reshape(1, 1, 3))
                    axs[i, j].axis("off")
                else:
                    axs[i, j].axis("off")
                counter += 1
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=300)
        else:
            fig.show()

    def __getitem__(self, key):
        if type(key) == str:
            assert key in self.names, f"{key} not in {self.names}"
            return self.color_dct[key]
        elif type(key) == int:
            assert 0 <= key <= self.n - 1, f"{key} not in {list(range(self.n))}"
            return self.colors[key]

    def __str__(self):
        s = f"\nColormap named {self.title} with {self.n} colors\n"
        bar = "----------------------------------------\n"
        s += bar
        for i in range(self.n):
            s += f"Color ({i}): {self.names[i]}\n"
        s += bar
        return s

    def __repr__(self):
        return self.__str__()

    def __len__(self):
        return self.n


def get_tab10(border_color: NDArray | None = None):
    n = 256
    gradient = np.linspace(0, 1, n)
    colors = (colormaps["tab10"](gradient)[:, :3] * 255).astype(int)
    _arr, index = np.unique(colors, axis=0, return_index=True)
    colors = colors[np.sort(index)] / 255
    if border_color is None:
        tab10 = Colors(
            title="tab10",
            names=[
                "dark_blue",
                "orange",
                "green",
                "red",
                "purple",
                "brown",
                "pink",
                "grey",
                "yellow",
                "light_blue",
            ],
            colors=colors,
        )
    else:
        tab10 = Colors(
            title="tab10",
            names=[
                "dark_blue",
                "orange",
                "green",
                "red",
                "purple",
                "brown",
                "pink",
                "grey",
                "yellow",
                "light_blue",
                "border",
            ],
            colors=np.vstack((colors, border_color)),
        )
    return tab10


def get_tab11():
    """
    tab10 + Black
    """
    n = 256
    gradient = np.linspace(0, 1, n)
    colors = (colormaps["tab10"](gradient)[:, :3] * 255).astype(int)
    _arr, index = np.unique(colors, axis=0, return_index=True)
    colors = colors[np.sort(index)] / 255
    colors = np.vstack((colors, np.zeros(3)))
    tab10 = Colors(
        title="tab11",
        names=[
            "dark_blue",
            "orange",
            "green",
            "red",
            "purple",
            "brown",
            "pink",
            "grey",
            "yellow",
            "light_blue",
            "black",
        ],
        colors=colors,
    )
    return tab10


def get_marks_colormap():
    # similar to tab10 but more saturated, picked colors by hand
    names = [
        "red",
        "pink",
        "orange",
        "yellow",
        "green",
        "light_blue",
        "dark_blue",
        "purple",
        "brown",
        "grey",
    ]
    hex_colors = [
        "#ed1509",
        "#e307d8",
        "#f2970f",
        "#adb00c",
        "#0cab0f",
        "#08cccc",
        "#1118d9",
        "#8f07e3",
        "#784210",
        "#7e8281",
    ]
    mark = Colors(
        title="mark", names=names, colors=np.array([hex2color(h) for h in hex_colors])
    )
    return mark


class BorderColors(NamedTuple):
    YELLOW: NDArray = np.array([252, 248, 3.0]) / 255
    GREEN: NDArray = np.array([50, 205.0, 50]) / 255
    PINK: NDArray = np.array([255.0, 87, 210]) / 255
    BLACK: NDArray = np.zeros(3)


BORDER_COLORS = BorderColors()


if __name__ == "__main__":
    tab10 = get_tab10()
    mark = get_marks_colormap()
    # mark.show()
    tab11 = get_tab11()
    tab11.show()
