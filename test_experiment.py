from pathlib import Path
import random
import argparse

from rectangles.base import RandomProgram
from rectangles.model_cpsat import run_experiment_cpsat
from rectangles.build_experiment import ExperimentDescription, build_experiment
from rectangles.colors import get_tab10
from rectangles.ILP_rectangles import *


def define_test_experiment_description(destination_folder: Path):
    # Define Color Scheme
    tab10 = get_tab10()
    random.seed(123456789)

    # Specify Experiment Description
    qtys=[10,10,10,10,10]
    program_lengths=[6, 8, 10,12,14]
    exp = ExperimentDescription(
        qtys=qtys, 
        program_lengths=program_lengths,
        destination_folder=destination_folder,
        seeds=[random.randint(1,100000000) for k in range(sum(qtys))],
        colors=tab10,
        img_id_func=lambda counter, prog_len: f"example_{counter}_len_{prog_len}",
    )
    return exp



def plot_brown_candidate_rectangles(figsize:tuple[float,float], save: Path | bool=False ):
    P = RandomProgram.load(
        Path.cwd() / "test_experiment" / "programs" / "example_36_len_12.json"
    )
    tab10 = get_tab10(BORDER_COLORS.GREEN)
    R = get_all_rectangles(P)
    brown = [r for r in R if r.color == 5]
    fig,axs = plt.subplots(3,5,figsize=figsize)
    counter = 0
    for i in range(3):
        for j in range(5):
            img = upscale(P, 10, brown[counter], -1,2)
            axs[i,j].imshow(tab10.colors[img])
            axs[i,j].axis('off')
            counter += 1
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    else:
        fig.show()




if __name__ == "__main__":

    # Define Experiment
    build_location = Path.cwd() / "test_experiment"
    exp = define_test_experiment_description(build_location)


    # Build/Optimal/Summarize Experiment
    parser = argparse.ArgumentParser(prog='Test Experiment Argument Parser')
    parser.add_argument("--build", action="store_true", help="Define and save the Random Programs & their images.")
    parser.add_argument("--optimal", action="store_true", help="Compute Shortest that generate the images. (SLOW)")
    parser.add_argument("--plots", action="store_true", help="Make plots summarizing output of experiment.")
    args = parser.parse_args()

    if args.build:
        exp.make_directories() # Make empty directories to save things in
        build_experiment(exp) # Populate directories

    if args.optimal:
        programs = []
        lengths = []
        for path in exp.dir_programs.glob("*.json"):
            rp = RandomProgram.load(path)
            optimal_solution_path = exp.dir_optimal / path.name.replace(".","_optimal.")
            if not optimal_solution_path.is_file():
                programs.append(rp)
                lengths.append(len(rp))
        run_experiment_cpsat(
            save_path=exp.dir_optimal, 
            programs=programs 
        )

    if args.plots:
        from rectangles.program_plotting import *
        from rectangles.colors import get_tab10, BORDER_COLORS

        # GRID 
        tab10 = get_tab10(BORDER_COLORS.GREEN)
        path_to_programs = Path.cwd() / "test_experiment" / "programs"
        show_examples_grid(
            programs = [RandomProgram.load(p) for p in path_to_programs.glob('*.json')],
            colors = tab10,
            save=Path.cwd() / "test_experiment" / "img_other" / "example_grid.png"
        )

        # CORNERS 
        P = RandomProgram.load(
            Path.cwd() / "test_experiment" / "programs" / "example_36_len_12.json"
        )
        tab10 = get_tab10(BORDER_COLORS.YELLOW)
        plot_inferred_corners(P, tab10, 5, 'lower left',Path.cwd() / "test_experiment" / "img_other" / "lower_left.png")
        tab102 = get_tab10(BORDER_COLORS.GREEN)
        plot_inferred_corners(P, tab102, 5, 'upper right',Path.cwd() / "test_experiment" / "img_other" / "upper_right.png")



        # plot_brown_candidate_rectangles((10,6), save=Path.cwd() / "test_experiment" / "img_other" / "brown_rects.png")

        P2 = OptimalProgram.load(
            Path.cwd() / "test_experiment" / "optimal" / "example_36_len_12_optimal.json"
        )

        show_steps(P2, tab10, save= Path.cwd() / "test_experiment" / "img_other" / "optimal_soln.png")

        programs = [OptimalProgram.load(p) for p in (Path.cwd() / "test_experiment" / "optimal").glob("*.json")]
        plot_solution_times(programs, "solve_time_seconds", Path.cwd() / "test_experiment" / "img_other" / "solve_time.png")















