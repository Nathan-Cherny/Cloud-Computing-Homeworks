import random
from math import dist
from multiprocessing import Pool, cpu_count
import matplotlib.pyplot as plt
import time

# kind of arbitrary, just the range for points
X_RANGE = [-100, 100]
Y_RANGE = [-100, 100]
CLUSTER_NOISE = [-5, 5]

# for labels, i thought having colors as labels for the k-NN was the most practical 
def generateRandomColor():
    r = random.randint(0, 255)
    g = random.randint(0, 255)
    b = random.randint(0, 255)
    
    return '#{:02X}{:02X}{:02X}'.format(r, g, b)

# generate a random point, woah
def generateRandomPoint():
    x = random.randint(X_RANGE[0], X_RANGE[1])
    y = random.randint(Y_RANGE[0], Y_RANGE[1])
    return (x, y)

# generate n points using the generate random point, random queries + data
def generateRandomPoints(n):
    centroid = generateRandomPoint() # ideal "centroid" for this cluster
    x = centroid[0]
    y = centroid[1]
    
    # literally just, make a couple points around that centroid and that's the cluster
    points = [] 
    for _ in range(n):
        point_x = round(x + random.uniform(CLUSTER_NOISE[0], CLUSTER_NOISE[1]), 4)
        point_y = round(y + random.uniform(CLUSTER_NOISE[0], CLUSTER_NOISE[1]), 4)
        points.append([point_x, point_y])
        
    return points
        
# display the points and queries on a matplotlib graph, will be ran at every step to see progression
def display(points, queries, title, query_colors=None):
    plt.cla()
    for color in points.keys():
        xs = list(map(lambda x: x[0], points[color]))
        ys = list(map(lambda x: x[1], points[color]))
        
        plt.scatter(xs, ys, color=color)
    
    xs = list(map(lambda x: x[0][0], queries))
    ys = list(map(lambda x: x[0][1], queries))
    query_colors = ['red'] * len(queries) if not query_colors else query_colors
    
    plt.scatter(xs, ys, color=query_colors, s=75, marker='s')
    for point, ID in queries:
        plt.annotate(ID, point, textcoords="offset points", xytext=(0, 5), ha="center")
    
    # graph stuff
    plt.title(title)
    
    # oh yeah
    plt.show()

# the mapper will take a subset of points and then compare the distances to the queries
def mapper(points, queries):
    distances = []
    
    for point in points:
        for query in queries:
            distance = int(dist((point[0], point[1]), query[0]))
            plt.plot((point[0], query[0][0]), (point[1], query[0][1]), color=point[2])
            distances.append((query[1], (distance, point[2])))
    distances.sort()
            
    return distances
            
# make data points
def initializeDataPoints(clusters=5, n_points_per_cluster=20):
    points = {}
    for _ in range(clusters):
        color = generateRandomColor()
        points[color] = generateRandomPoints(n_points_per_cluster)
    return points

# take a dictionary and "flatten" it (cluster wise -> point wise)
def get1DDataPoints(points):
    points1D = []
    for color in points.keys():
        for point in points[color]:
            points1D.append((point[0], point[1], color))
    return points1D

# divide a list in x parts, for mappers to work the points
def chunk_list_by_size(data_list, x):
    return [data_list[i:i + x] for i in range(0, len(data_list), x)]

# for list comprehension shenanigans
def mapper_wrapper(args):
    cluster_points, queries = args
    return mapper(cluster_points, queries)
    
# main function, runs everything
# n_clusters = number of clusters (also number of mappers, 1 mapper per cluster)
# n_points_per_cluster = how many points per cluster. yeah
# n_queries = number of test points
# random_queries = if false, you can set where exactly you want the query points. defaults to randomly place
def runMapReducedKNN(n_clusters=5, n_points_per_cluster=20, n_queries=4, random_queries=True, parallel=True, doDisplay=True):    
    # get your data and queries
    points = initializeDataPoints(n_clusters, n_points_per_cluster)
    points1DArray = get1DDataPoints(points)
    
    # get queries, added option for user putting in queries just for non random testing
    if random_queries or not doDisplay:
        queries = [(generateRandomPoint(), chr(65 + i)) for i in range(n_queries)]
    else:
        queries = []
        plt.ion()
        display(points, queries, "Data Points")
        for i in range(n_queries):
            x_query = float(input(f"Query {i+1} x: "))
            y_query = float(input(f"Query {i+1} y: "))
            queries.append(((x_query, y_query), chr(65 + i)))
        plt.ioff()
        
    # display first random points and everything
    if doDisplay:
        display(points, queries, "Initial Random Points")
    
    # --- k-NN algorithm!!! ---
        
    # Mapping step (parallel)
    # divide up list by number of clusters (one mapper per cluster, seems fair)
    points_to_map = chunk_list_by_size(points1DArray, n_points_per_cluster)
    
    # all distances
    
    if parallel:
        # parallel
        distances = []
        
        with Pool(cpu_count()) as pool:
            results = pool.map(mapper_wrapper, [(cluster_points, queries) for cluster_points in points_to_map])
            
        for r in results:
            distances.extend(r)
    else:
        # sequential
        distances = []
        for cluster_points in points_to_map:
            result = mapper(cluster_points, queries)
            distances.extend(result)
    
    print(distances)
    
    # get intermediate key value pairs, sort by query ID
    distances.sort()
    sorted_distances = {}
    for key, value in distances:
        if key not in sorted_distances:
            sorted_distances[key] = [value]
        else:
            sorted_distances[key].append(value)
            
    print(sorted_distances)
            
    # reduce!
    # n_reducers is always 1 here
    colors = []
    for query in sorted_distances.keys():
        # get the closest 3 distances, then vote! (majority wins)
        voting = {}
        closest_colors = sorted_distances[query][:3]
        for _, color in closest_colors:
            if color not in voting:
                voting[color] = 1
            else:
                voting[color] += 1
        color = max(voting, key=voting.get)
        colors.append(color)
        
    # show final results (queries linked to clusters)
    if doDisplay:
        display(points, queries, f"Final", colors)
    
    for i, query in enumerate(queries):
        print(query[1], colors[i])
    
def test_time_parallel_or_sequential():
    print("Running map reduced knn with 500 clusters, NO parallelization")
    record_sequential = []
    for i in range(3):
        start = time.perf_counter()
        runMapReducedKNN(n_clusters=10, n_queries=5, random_queries=True, parallel=False, doDisplay=False)
        end = time.perf_counter()
        time_it_took = end-start
        record_sequential.append(time_it_took)
        print(f"{i}: {time_it_took} seconds\n")
    
    print("Running map reduced knn with 500 clusters, in parallel")
    record_parallel = []
    for i in range(3):
        start = time.perf_counter()
        runMapReducedKNN(n_clusters=10, n_queries=5, random_queries=True, doDisplay=False)
        end = time.perf_counter()
        time_it_took = end-start
        record_parallel.append(time_it_took)
        print(f"{i}: {time_it_took} seconds\n")
        
    print(f"sequentially: {sum(record_sequential)/len(record_sequential)}")
    print(f"in parallel: {sum(record_parallel)/len(record_parallel)}")
    
    
if __name__ == "__main__": # never wrote this line before but boy howdy does this make me feel fancy
    runMapReducedKNN()
    # test_time_parallel_or_sequential()
    
