include("basic.jl")
include("astar.jl")


function difficult_examples(h,w,n_colors,step_size)
    img = zeros(Int, h,w)
    row_min = 1 
    col_min = 1
    row_max = h
    col_max = w
    color_counter = 0
    while (row_max > 0) && (col_max > 0)
        img[row_min:row_max, col_min:col_max] .= color_counter % n_colors
        color_counter += 1
        row_max -= step_size
        col_max -= step_size
    end
    return img
end

easy = difficult_examples(30,30,10,3)
hard = difficult_examples(30,30,2,3)
astar_easy = find_shortest_program(easy)

astar_hard = find_shortest_program(hard)



OP = OptimalProgram(
    30,
    30,
    astar_hard.steps,
    "optimal",
    "hard_example",
    astar_hard.solve_time_seconds,
    astar_hard.nodes_explored
)

save("./../../test_experiment/img_other/hard_example.json",OP)