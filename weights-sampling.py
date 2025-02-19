import numpy as np
import pickle

w = np.load('matrix/w-weights.npy')   # load the weights matrix
m = len(w)      # number of rows
n = len(w[0])       # number of columns

np.random.seed(1234)   # set up the random seed
                       # random seed = 1, 9 lead to similar figures

num_of_ones = 0     # number of non-zero entries
for i in range(m):
    for j in range(n):
        if w[i][j] > 0:
            num_of_ones = num_of_ones + 1
print("m = ", m, "n = ", n, "number of ones =", num_of_ones)

# store the positive weights
list_ones_index = [(i, j) for i in range(m) for j in range(n) if w[i][j] != 0]

# generate the sampled weights
# sampling weights following the empirical distribution is equivalent to sampling positive weights following the uniform distribution with replacement
number_of_iterations = 5100
list_sampled_index = np.random.randint(low=0, high=num_of_ones, size=number_of_iterations)
list_of_index = []
for i in list_sampled_index:
    list_of_index.append(list_ones_index[i])
print(len(list_of_index))    # checkpoint

# store the sampled weights
with open('pickles/list_of_index.pkl', 'wb') as file:
    # create a new file
    pickle.dump(list_of_index, file)

print("finished")