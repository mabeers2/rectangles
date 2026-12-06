using JSON 

# Rectangle Definition
struct Rectangle
    row_min::Int
    row_max::Int
    col_min::Int
    col_max::Int
    color::Int
end

# Each state is a Matrix of Integers
const State = Matrix{Int}
const Steps = Vector{Rectangle}

# Program Definitions 
abstract type Program end
Base.length(p::Program) = length(p.steps)

struct RandomProgram <: Program
    height::Int
    width::Int
    steps::Vector{Rectangle}
    program_type::String
    img_id::String
    seed::Int
end

struct AstarSolution
    steps::Steps
    solve_time_seconds::Float64
    nodes_explored::Int
end


@kwdef mutable struct OptimalProgram <: Program
    height::Int
    width::Int
    steps::Vector{Rectangle}
    program_type::String
    img_id::String
    solve_time_seconds::Float64
    nodes_explored::Union{Int, Missing} = missing
end

function load(path::String, type::Type{T})::Program where T <: Program
    P = JSON.parsefile(path, type);
    for i in 1:length(P.steps)
        r = P.steps[i]
        P.steps[i] = Rectangle(
            r.row_min+1, 
            r.row_max, 
            r.col_min+1, 
            r.col_max, 
            r.color
        )
    end
    return P
end

function save(path::String, P::Program)
    p = deepcopy(P)
    for i in 1:length(p.steps)
        r = p.steps[i]
        p.steps[i] = Rectangle(
            r.row_min-1, 
            r.row_max, 
            r.col_min-1, 
            r.col_max, 
            r.color
        )        
    end
    json_string = JSON.json(p, 4)
    write(path, json_string)
end


function paint(
    height::Int, 
    width::Int, 
    steps::Steps,
    default::Int = -1
)::State
    img = default * ones(Int, height, width);
    for r in steps
        img[r.row_min:r.row_max, r.col_min:r.col_max] .= r.color
    end
    return img
end


if abspath(PROGRAM_FILE) == @__FILE__
    path = joinpath(pwd(), "..", "..", "test_experiment", "programs", "example_23_len_10.json");
    rp = load(path, RandomProgram);
    img = paint(rp.height, rp.width, rp.steps);
    opt_path = joinpath(pwd(), "..", "..", "test_experiment", "optimal", "example_23_len_10_optimal.json");
    op = load(opt_path, OptimalProgram);
end




