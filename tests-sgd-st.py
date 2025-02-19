import numpy as np
import pickle
import sgdSt

# open the pickle file storing the 'list_of_index' in binary mode
with open('pickles/list_of_index.pkl', 'rb') as file:
    # deserialize the results
    list_of_index = pickle.load(file)

# set up the test data for confined sgd
w = np.load('matrix/w-weights.npy')   # load the weights matrix
a = np.load('matrix/netflix-data.npy')    # load the movie rating matrix
m = len(w)      # number of rows
n = len(w[0])       # number of columns

# set up the parameters
iteration_numbers = 5000
k = 32
lmbda = 0.0001
phi_min_modifier = 3 

# run Algorithm 3.13
iterations, time_elapsed_list, _, _, _, costs_unreg = sgdSt.optimize_iterations_stochastic(a, w, k, lmbda, iteration_numbers, list_of_index, phi_min_modifier)
print("number of iterations is: ", iterations)
print("time elapsed is: ", time_elapsed_list[-1])

# create a list to store the output from the experiment
sgd_stiefel = [iterations, time_elapsed_list, costs_unreg]
# open a file and use dump()
with open('pickles/sgd_stiefel.pkl', 'wb') as file:
    # create a new file
    pickle.dump(sgd_stiefel, file)

# use large lambda value
lmbda_large = 0.01
# run Algorithm 3.13 with large lambda value
iterations_l, time_elapsed_list_l, _, _, _, costs_unreg_l = sgdSt.optimize_iterations_stochastic(a, w, k, lmbda_large, iteration_numbers, list_of_index, phi_min_modifier)

# create a list to store the output from the experiment with large regularization coefficient
sgd_stiefel_large_lmbda = [iterations_l, time_elapsed_list_l, costs_unreg_l]
# open a file and use dump()
with open('pickles/sgd_stiefel_large_lmbda.pkl', 'wb') as file:
    # create a new file
    pickle.dump(sgd_stiefel_large_lmbda, file)

# use small lambda value
lmbda_small = 0.000001
# use different K in Equation (3.11) for the small lambda value
phi_min_modifier_s = 4
# run Algorithm 3.13 with small lambda value
iterations_s, time_elapsed_list_s, _, _, _, costs_unreg_s = sgdSt.optimize_iterations_stochastic(a, w, k, lmbda_small, iteration_numbers, list_of_index, phi_min_modifier_s)

# create a list to store the output from the experiment with small regularization coefficient
sgd_stiefel_small_lmbda = [iterations_s, time_elapsed_list_s, costs_unreg_s]
# open a file and use dump()
with open('pickles/sgd_stiefel_small_lmbda.pkl', 'wb') as file:
    # create a new file
    pickle.dump(sgd_stiefel_small_lmbda, file)

print("finished")