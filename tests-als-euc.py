import numpy as np
import pickle
import alsEuc

# set up the test data
w = np.load('matrix/w-weights.npy')   # load the weights matrix
a = np.load('matrix/netflix-data.npy')    # load the movie rating matrix
m = len(w)      # number of rows
n = len(w[0])       # number of columns

sigma_base = 1/(m*n)
iteration_numbers = 1000
k = 32
armijo_params = {"beta": 0.5,
                 "sigma": sigma_base*(1.1), # optimal armijo parameter
                 "alpha": 1}
threshold = 100
lmbda = 0.0001

# run Algorithm D.17 with different lambda values

iterations, time_elapsed_list, _, _, _, costs_unreg = alsEuc.optimize_iterations_deterministic(a, w, k, lmbda, armijo_params, iteration_numbers, threshold)
# checkpoint
print("number of iterations is: ", iterations)
print("time elapsed is: ", time_elapsed_list[-1])

# create a list to store the output from the experiment
als_euclidean = [iterations, time_elapsed_list, costs_unreg]
# open a file and use dump()
with open('pickles/als_euclidean.pkl', 'wb') as file:
    # create a new file
    pickle.dump(als_euclidean, file)


# use large lambda value
lmbda_large = 0.01
# use different amrjo parameters for the large lambda value
armijo_params_l = {"beta": 0.5,
                   "sigma": sigma_base*(10**4)*(1.08),   # optimal armijo parameter
                   "alpha": 1}
# run Algorithm D.17 with large lambda value
iterations_l, time_elapsed_list_l, _, _, _, costs_unreg_l = alsEuc.optimize_iterations_deterministic(a, w, k, lmbda_large, armijo_params_l, iteration_numbers, threshold)

# create a list to store the output from the experiment with large lambda value
als_euclidean_large_lmbda = [iterations_l, time_elapsed_list_l, costs_unreg_l]
# open a file and use dump()
with open('pickles/als_euclidean_large_lmbda.pkl', 'wb') as file:
    # create a new file
    pickle.dump(als_euclidean_large_lmbda, file)


# use small lambda value
lmbda_small = 0.000001
# use different amrjo parameters for the small lambda value
armijo_params_s = {"beta": 0.5,
                   "sigma": sigma_base/2000,    # optimal armijo parameter
                   "alpha": 1}
# run Algorithm D.17 with small lambda value
iterations_s, time_elapsed_list_s, _, _, _, costs_unreg_s = alsEuc.optimize_iterations_deterministic(a, w, k, lmbda_small, armijo_params_s, iteration_numbers, threshold)

# create a list to store the output from the experiment with small lambda value
als_euclidean_small_lmbda = [iterations_s, time_elapsed_list_s, costs_unreg_s]
# open a file and use dump()
with open('pickles/als_euclidean_small_lmbda.pkl', 'wb') as file:
    # create a new file
    pickle.dump(als_euclidean_small_lmbda, file)

print("finished")
