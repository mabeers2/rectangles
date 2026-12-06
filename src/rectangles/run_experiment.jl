include("basic.jl")
include("astar.jl")
using JSON
using Graphs
using BenchmarkTools
using Combinatorics: powerset
using DataStructures: PriorityQueue
using Test
using Base.Threads


# Get paths to programs & setup
filenames = readdir(joinpath(pwd(), "..", "..", "test_experiment", "programs"))
OPs = Vector{OptimalProgram}(undef, length(filenames))
RPs = Vector{RandomProgram}(undef, length(filenames))


# Compute All Shortest Programs 
start_time = time_ns() 
@threads :greedy for (i, filename) in enumerate(filenames)
    path = joinpath(pwd(), "..", "..", "test_experiment", "programs", filename); 
    rp = load(path, RandomProgram);
    img = paint(rp.height, rp.width, rp.steps)
    RPs[i] = rp
    astar = find_shortest_program(img)
    OPs[i] = OptimalProgram(
        rp.height,
        rp.width,
        astar.steps,
        "optimal",
        split(filename, ".")[1],
        astar.solve_time_seconds,
        astar.nodes_explored
    )
    println("$filename | nodes expanded: $(OPs[i].nodes_explored) " * 
        "| min length program has $(length(OPs[i].steps)) steps " *
        "| time = $(OPs[i].solve_time_seconds)")
end
println("Total Time = $((time_ns() - start_time) / 1e9)")


# Confirm that shortest programs recreate the input image.  
@testset "paint(OptimalProgram) == paint(GenerativeProgram)?" begin
    for i in eachindex(filenames)
        @test paint(OPs[i].height, OPs[i].width, OPs[i].steps) == paint(RPs[i].height, RPs[i].width, RPs[i].steps)
    end
end

# Confirm that shortest programs are indeed shorter than generative programs. 
@testset "len(OptimalProgram) <= len(GenerativeProgram)?" begin
    for i in eachindex(filenames)
        @test length(OPs[i].steps) <= length(RPs[i].steps)
    end
end


# Save solutions
save_folder = joinpath(pwd(), "..", "..", "test_experiment", "optimal_astar")
mkpath(save_folder)
for (filename, P) in zip(filenames, OPs)
    img_id, ext = split(filename, ".")
    img_id *= "_astar"
    fname = join([img_id, ext], ".")
    save_path = joinpath(save_folder, fname)
    save(save_path, P)
end






