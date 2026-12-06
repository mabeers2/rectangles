include("basic.jl")
using JSON
using Graphs
using BenchmarkTools
using Combinatorics: powerset
using DataStructures: PriorityQueue
using Test


function _get_aabbs_by_color(img::Matrix{Int}, colors::Vector{Int})::Dict{Int, Rectangle}
    bounding_boxes = Dict{Int, Rectangle}()
    for c in colors
        ij = findall(img .== c)
        row_min, row_max = extrema(rc -> rc[1], ij)
        col_min, col_max = extrema(rc -> rc[2], ij)
        bounding_boxes[c] = Rectangle(row_min, row_max, col_min, col_max, c)
    end
    return bounding_boxes
end


function _build_graph(img::Matrix{Int}, aabbs::Dict{Int, Rectangle}, colors::Vector{Int})::SimpleDiGraph{Int64}
    G = SimpleDiGraph(length(colors))
    for (i, c) in enumerate(colors)
        r = aabbs[c]
        colors_in_aabb = Set(img[r.row_min:r.row_max, r.col_min:r.col_max])
        for (j,d) in enumerate(colors)
            if (c != d) & (d in colors_in_aabb)
                add_edge!(G, j, i)
            end
        end
    end
    return G
end


function _get_min_length_feedback_vertex_set(G::SimpleDiGraph{Int64})::Vector{Int}
    all_verts = 1:nv(G)
    for excluded_verts in powerset(all_verts)
        included_verts = [v for v in all_verts if v ∉ excluded_verts]
        sub_graph, vmap = induced_subgraph(G, included_verts)
        if ~is_cyclic(sub_graph)
            return excluded_verts
        end
    end
end


function get_color_graph(img::Matrix{Int}, erased::Int=-1)::Tuple{Vector{Int64}, SimpleDiGraph{Int64}}
    colors = [c for c in Set(img) if c != erased]
    aabbs = _get_aabbs_by_color(img, colors)
    color_graph = _build_graph(img, aabbs, colors)
    return colors, color_graph
end


function color_heuristic(img::Matrix{Int}, erased::Int = -1)::Int
    colors, color_graph = get_color_graph(img, erased)
    if isempty(colors)
        return 0
    end
    fvs = _get_min_length_feedback_vertex_set(color_graph)
    return length(fvs) + sum(c != erased for c in colors)
end



function do_deterministic_steps(s::State, erased::Int=-1)::Tuple{State, Steps}
    steps = Rectangle[]
    s2 = deepcopy(s)
    colors, G = get_color_graph(s2)
    while true
        greedy_removal_colors = [colors[i] for (i, inDegree) in enumerate(indegree(G)) if inDegree == 0]
        if isempty(greedy_removal_colors)
            return s2, steps
        end
        aabbs = _get_aabbs_by_color(s2, greedy_removal_colors)
        for r in values(aabbs)
            s2[r.row_min:r.row_max, r.col_min:r.col_max] .= erased
            push!(steps, r)
        end
        colors, G = get_color_graph(s2)
    end
end

function _get_maximal_rects_from_binary_img(binary_img::Matrix{Bool}, color::Int)::Steps
    maximal_rectangles = Rectangle[]
    H, W = size(binary_img)
    heights = zeros(Int, W+1)
    for r in 1:H
        heights = [binary_img[r,c] ? heights[c] + 1 : 0 for c in 1:W]
        push!(heights, 0)
        stack = Vector{Tuple{Int,Int}}()
        for c in 1:W+1
            start_col = c
            while (~isempty(stack)) && (heights[stack[end][1]] > heights[c])
                idx, col_min = pop!(stack)
                h = heights[idx]
                col_max = c - 1
                row_min = r - h + 1
                if (r == H) || ~all(binary_img[r + 1, col_min:col_max])
                    push!(maximal_rectangles, Rectangle(row_min, r, col_min, col_max, color))
                end
                start_col = col_min
            end
            if (heights[c] > 0) && (isempty(stack) || heights[stack[end][1]] < heights[c])
                push!(stack, (c, start_col))
            end
        end
    end
    return maximal_rectangles
end


function get_neighbors(s::State, erased::Int=-1)::Dict{State, Steps}
    neighbors = Dict{State, Vector{Rectangle}}()
    colors = [c for c in Set(s) if c != erased]
    for c in colors
        binary_img = collect((s .== c) .| (s .== -1))
        color_rects = _get_maximal_rects_from_binary_img(binary_img, c)
        for r in color_rects
            if all(s[r.row_min:r.row_max, r.col_min:r.col_max] .== -1)
                continue
            end
            img = deepcopy(s)
            img[r.row_min:r.row_max, r.col_min:r.col_max] .= erased 
            new_state, steps = do_deterministic_steps(img, erased)
            neighbors[new_state] = vcat(r, steps)
        end
    end
    return neighbors
end


function reconstruct_path(current_state, edge_rectangles, came_from)
    steps = Rectangle[]
    while came_from[current_state] != current_state
        previous_state = came_from[current_state]
        rects = edge_rectangles[(previous_state, current_state)]
        steps = vcat(rects, steps)
        current_state = previous_state
    end  
    return reverse(steps)
end


function find_shortest_program(img::State, erased::Int=-1)::AstarSolution
    start_time = time_ns()
    start_state, deterministic_first_steps = do_deterministic_steps(img)

    g_score = Dict{State, Int}()
    g_score[start_state] = length(deterministic_first_steps)

    open_set = PriorityQueue{State, Float64}()
    push!(open_set, start_state => 0.0)

    closed_set = Set{State}()

    edge_rectangles = Dict{Tuple{State,State}, Steps}()
    edge_rectangles[(img, start_state)] = deterministic_first_steps

    came_from = Dict{State, State}()
    came_from[img] = img
    came_from[start_state] = img

    nodes_explored, steps = a_star!(g_score, open_set, closed_set, edge_rectangles, came_from)
    total_time = (time_ns() - start_time) / 1e9
    return AstarSolution(steps, total_time, nodes_explored)
end

function a_star!(
    g_score,
    open_set, 
    closed_set,
    edge_rectangles,
    came_from,
    erased::Int = -1
    )::Tuple{Int, Steps}

    nodes_explored = 1
    alpha = 1 + 1e-6
    while !isempty(open_set)
        current_state, priority = popfirst!(open_set)
        if all(current_state .== erased)
            return nodes_explored, reconstruct_path(current_state, edge_rectangles, came_from)
        end

        push!(closed_set, current_state)
        for (neighbor_state, rects) in get_neighbors(current_state)
            nodes_explored += 1
            tentative_g_score = g_score[current_state] + length(rects)
            if tentative_g_score < get(g_score, neighbor_state, Inf)

                (neighbor_state in closed_set) && continue
                g_score[neighbor_state] = tentative_g_score
                priority = tentative_g_score + color_heuristic(neighbor_state, erased) * alpha
                open_set[neighbor_state] = priority
                edge_rectangles[(current_state, neighbor_state)] = rects
                came_from[neighbor_state] = current_state
            end 
        end
    end
end


if abspath(PROGRAM_FILE) == @__FILE__
    path = joinpath(pwd(), "..", "..", "test_experiment", "programs", "example_36_len_12.json"); #35
    rp = load(path, RandomProgram);
    img = paint(rp.height, rp.width, rp.steps)
    astar = find_shortest_program(img)

    @testset "Reprojection Test" begin
        @test paint(rp.height, rp.width, astar.steps) == img
    end
end







