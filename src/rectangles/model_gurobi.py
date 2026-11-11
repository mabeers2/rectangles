from rectangles.base import RandomProgram, Program, OptimalProgram
from rectangles.colors import get_tab10, BORDER_COLORS
import pyomo.environ as pyo
import time
from collections import defaultdict
from numpy.typing import NDArray
from pathlib import Path
from rectangles.ILP_rectangles2 import get_all_rectangles,rectangle_counts#,convert_rect_list_to_numpy
from itertools import combinations
import numpy as np


def get_C(R, height, width, max_program_length):
    C = dict()
    for k in range(len(R)):
        rectangle_area = (R[k,1] - R[k, 0]) * (R[k, 3] - R[k, 2])
        rectangle_inclusion_cost = max_program_length * height * width
        C[k+1] = rectangle_inclusion_cost + rectangle_area
    return C


def get_objective_fn_weights(k:int, R:NDArray, height:int, width:int, max_program_length:int, area_weight: bool):
    if area_weight: 
        rectangle_area = (R[k,1] - R[k, 0]) * (R[k, 3] - R[k, 2])
        rectangle_inclusion_cost = max_program_length * height * width
        return rectangle_inclusion_cost + rectangle_area
    else:
        return 1


def convert_to_dict(S):
    G = dict()
    for i,j,k in S:
        idx = (i,j)
        if idx not in G:
            G[idx] = []
        G[idx].append(k)
    return G

def convert_to_overlap_k(ij):
    dct = defaultdict(list)
    for i,j in ij:
        ii = int(i)
        jj = int(j)
        dct[ii].append(jj)
        dct[jj].append(ii)
    return dct



def get_pixelwise_overlaps(img, rects):
    G = []
    B = []
    height, width = img.shape
    for i in range(height):
        for j in range(width):
            img_ij = img[i,j]
            for k, r in enumerate(rects):
                pixel_covered_by_rect = r.contains_pixel(i,j)
                color_is_correct = r.color == img_ij
                if pixel_covered_by_rect & color_is_correct:
                    G.append((i+1,j+1,k+1))
                elif pixel_covered_by_rect & ~color_is_correct:
                    B.append((i+1,j+1,k+1))
    return G, B


###########################################
#### Define Quantities Model Depends On ###
###########################################
# tab10 = get_tab10()
# BORDER_COLOR = np.array([252, 248, 3]) / 256
# rp = RandomProgram(
#   height=30,  # grid height = 30
#   width=30,  # grid width = 30
#   program_length=5,  # 8 add operations, first one always sets entire background to a random color
#   max_width=20,  # each added rectange can have width at most 20
#   max_height=20, # each added rectangle can have height at most 20
#   color_options=range(len(tab10)), # painted grid will only contain numbers present here. 
#   seed=25916, # set seed to something for reproducibility 
#   img_id=f'asdf'
# ) 

# rp = RandomProgram.load(Path.cwd().parent / "data" / "test_experiment" / "example_6_len_12.json")
rp = RandomProgram.load(Path.cwd().parent.parent / "test_experiment" / "programs" / "example_45_len_14.json")

# rp.show(tab10.colors, title=f'seed = {rand}') 
# rp.show_steps(tab10.colors, border_color=BORDER_COLOR) # 'border_color = None' removes border

start1 = time.time()
n_layers = 10
R = get_all_rectangles(rp)
rectangle_counts(R)

overlaps = [(i+1,j+1) for i,j in combinations(range(len(R)), 2) if R[i].overlaps(R[j])]
G,B = get_pixelwise_overlaps(rp.paint(), R)
G_dct = convert_to_dict(G)
overlap_k = convert_to_overlap_k(overlaps)
print(f"Done Prepping Model Inputs! Time = {time.time() - start1:.02f} seconds")

###########################################
######## Model Definition #################
###########################################
start2 = time.time()
model = pyo.ConcreteModel()
model.l = pyo.RangeSet(n_layers)
model.k = pyo.RangeSet(len(R))
model.x = pyo.Var(model.l, model.k, domain=pyo.Binary)
model.C = pyo.Param(model.k, 
    initialize=lambda model, k: get_objective_fn_weights(k-1, R, rp.height, rp.width, len(rp), False))
model.overlaps = pyo.Set(dimen=2, initialize=overlaps)
model.i = pyo.RangeSet(rp.height)
model.j = pyo.RangeSet(rp.width)
model.good_dct = pyo.Set(model.i, model.j, initialize=G_dct)
model.good_lst = pyo.Set(dimen=3, initialize=G)
model.bad_lst = pyo.Set(dimen=3, initialize=B)
model.overlap_k = pyo.Set(model.k, initialize=overlap_k)
model.max_index_occluded = pyo.Var(model.i, model.j, within=pyo.NonNegativeIntegers, initialize=0, bounds=(0, n_layers-1))
model.BigM = n_layers + 1
model.y = pyo.Var(model.good_lst, domain = pyo.Binary)


@model.Objective(sense=pyo.minimize) 
def objective_rule(model):
    return sum(model.C[k] * model.x[l,k] for l in model.l for k in model.k)

@model.Constraint(model.k)
def single_usage_of_rectangle(model, k):
    return sum(model.x[l,k] for l in model.l) <= 1


@model.Constraint(model.l, model.overlaps)
def overlap_constraint(model, l, k1, k2):
    return model.x[l, k1] + model.x[l, k2] <= 1


@model.Constraint(model.i, model.j)
def set_cover_constraint(model, i,j):
    return sum(model.x[l,k] for l in model.l for k in model.good_dct[i,j]) >= 1


@model.Constraint(model.good_lst)
def max_index_correctly_colored_rectangle(model, i,j, k):   
    layer = sum(model.l.at(l) * model.x[l,k] for l in model.l)
    return layer + model.BigM * (1 - model.y[i,j,k]) >= model.max_index_occluded[i,j] + 1


@model.Constraint(model.bad_lst)
def max_index_miscolored_rectangle(model, i, j, k):
    return model.max_index_occluded[i,j] >= sum(model.l.at(l) * model.x[l,k] for l in model.l)


@model.Constraint(model.i, model.j)
def y_sum_constraint(model, i,j):
    return sum(model.y[i,j,k] for k in model.good_dct[i,j]) >= 1

# @model.Constraint(model.l, model.k)
# def compression_constraint(model, l,k):
#   if l > 1:
#       return model.x[l,k] <= sum(model.x[l-1, j] for j in model.overlap_k[k])
#   else:
#       return pyo.Constraint.Skip




print(f"Finished Building Model in {time.time() - start2:.02f} seconds")

# solver = pyo.SolverFactory('ipopt') 
# results = solver.solve(model, tee=True, warmstart=False)


solver = pyo.SolverFactory('gurobi')
# solver.options['Symmetry'] = 2
solver.options["MIPFocus"] = 3
# solver.options['Presolve'] = 2
# solver.options['PreSparsify'] = 1
results = solver.solve(model, tee=True, warmstart=False)



soln = np.array([key for key, value in model.x.extract_values().items() if value > .5]) - 1
print("SOLUTION\n------------")
rnp = convert_rect_list_to_numpy([R[i] for i in soln[:, 1]])
print(rnp)
# print(R[soln[:, 1]]) 
# print(np.hstack((soln[:, 0][:, None]+1,R[soln[:, 1]])))


P_opt = OptimalProgram(
    height=rp.height, 
    width=rp.width, 
    steps=[R[i] for i in soln[:, 1]],
    img_id=rp.img_id,
    solve_time_seconds = time.time() - start1)
assert np.all(rp.paint() == P_opt.paint()), "Program did not produce input image"
# P_opt.show_steps(tab10.colors, border_color=BORDER_COLOR, title='Optimal')#, save='./images/slides_example_optimal_4.png')
# print(f"Total time all included = {time.time() - start1}")
# P_opt.save("./problems/test_problems/example4_optimal.json")
# rp.save("./problems/test_problems/example4_random.json")

# P_opt.save(Path.cwd().parent / "data" / "test_experiment2" / "example_1_len_6_optimal.json")




from program_plotting import show_steps, BORDER_COLORS
tab10 = get_tab10(BORDER_COLORS.PINK)
show_steps(Popt, tab10)

