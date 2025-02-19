import pickle
import numpy as np
from matplotlib import pyplot as plt

# open the pickle file storing the outputs from Algorithm 3.13
with open('pickles/sgd_stiefel.pkl', 'rb') as file:
    # deserialize the results
    vars_list_sgd_stiefel = pickle.load(file)
with open('pickles/sgd_stiefel_large_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_sgd_stiefel_l = pickle.load(file)
with open('pickles/sgd_stiefel_small_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_sgd_stiefel_s = pickle.load(file)

# open the pickle file storing the outputs from Algorithm D.13
with open('pickles/sgd_euclidean.pkl', 'rb') as file:
    # deserialize the results
    vars_list_sgd_euclidean = pickle.load(file)
with open('pickles/sgd_euclidean_large_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_sgd_euclidean_l = pickle.load(file)
with open('pickles/sgd_euclidean_small_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_sgd_euclidean_s = pickle.load(file)

# open the pickle file storing the outputs from Algorithm C.8
with open('pickles/als_stiefel.pkl', 'rb') as file:
    # deserialize the results
    vars_list_als_stiefel = pickle.load(file)
with open('pickles/als_stiefel_large_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_als_stiefel_l = pickle.load(file)
with open('pickles/als_stiefel_small_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_als_stiefel_s = pickle.load(file)

# open the pickle file storing the outputs from Algorithm D.17
with open('pickles/als_euclidean.pkl', 'rb') as file:
    # deserialize the results
    vars_list_als_euclidean = pickle.load(file)
with open('pickles/als_euclidean_large_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_als_euclidean_l = pickle.load(file)
with open('pickles/als_euclidean_small_lmbda.pkl', 'rb') as file:
    # deserialize the results
    vars_list_als_euclidean_s = pickle.load(file)

# retrieve the values of the costs functions with regularizations removed
# for Algorithm 3.13
costs_unreg_sgd_stiefel = vars_list_sgd_stiefel[2]
costs_unreg_sgd_stiefel_l = vars_list_sgd_stiefel_l[2]
costs_unreg_sgd_stiefel_s = vars_list_sgd_stiefel_s[2]
# for Algorithm D.13
costs_unreg_sgd_euclidean = vars_list_sgd_euclidean[2]
costs_unreg_sgd_euclidean_l = vars_list_sgd_euclidean_l[2]
costs_unreg_sgd_euclidean_s = vars_list_sgd_euclidean_s[2]
# for Algorithm C.8
costs_unreg_als_stiefel = vars_list_als_stiefel[2]
costs_unreg_als_stiefel_l = vars_list_als_stiefel_l[2]
costs_unreg_als_stiefel_s = vars_list_als_stiefel_s[2]
# for Algorithm D.17
costs_unreg_als_euclidean = vars_list_als_euclidean[2]
costs_unreg_als_euclidean_l = vars_list_als_euclidean_l[2]
costs_unreg_als_euclidean_s = vars_list_als_euclidean_s[2]

# retrieve the runtime
# for Algorithm 3.13
time_elapsed_sgd_stiefel = vars_list_sgd_stiefel[1]
time_elapsed_sgd_stiefel_l = vars_list_sgd_stiefel_l[1]
time_elapsed_sgd_stiefel_s = vars_list_sgd_stiefel_s[1]
# for Algorithm D.13
time_elapsed_csgd_euclidean = vars_list_sgd_euclidean[1]
time_elapsed_csgd_euclidean_l = vars_list_sgd_euclidean_l[1]
time_elapsed_csgd_euclidean_s = vars_list_sgd_euclidean_s[1]
# for Algorithm C.8
time_elapsed_als_stiefel = vars_list_als_stiefel[1]
time_elapsed_als_stiefel_l = vars_list_als_stiefel_l[1]
time_elapsed_als_stiefel_s = vars_list_als_stiefel_s[1]
# for Algorithm D.17
time_elapsed_als_euclidean = vars_list_als_euclidean[1]
time_elapsed_als_euclidean_l = vars_list_als_euclidean_l[1]
time_elapsed_als_euclidean_s = vars_list_als_euclidean_s[1]

# for Algorithm 3.13: clip the lists of the number of iterations and values of cost function with regularization removed
costs_unreg_sgd_stiefel_clipped = costs_unreg_sgd_stiefel[:1001]
costs_unreg_sgd_stiefel_l_clipped = costs_unreg_sgd_stiefel_l[:1001]
costs_unreg_sgd_stiefel_s_clipped = costs_unreg_sgd_stiefel_s[:1001]

## generate Figure 1 in Section 5
fig = plt.figure(figsize=(15, 5), constrained_layout=True)
# fig.suptitle('Stochastic Gradient Descent Algorithms for Netflix Data')

# create 1-by-3 subfigs
subfigs = fig.subfigures(nrows=1, ncols=3, wspace=0.07, width_ratios=[1., 1., 1.])

axs0 = subfigs[0].subplots(1)
subfigs[0].suptitle(r'(a) $\lambda = 10^{-2}$')
axs0.plot(costs_unreg_sgd_stiefel_l_clipped, color='red', label=r'SGD on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs0.plot(costs_unreg_sgd_euclidean_l, color='blue', label=r'SGD on $R^{m\times k}\times R^{n\times k}$')
axs0.set_title('cost functions with regularization removed')
axs0.set_xlabel('log(t): log of number of iterations')
axs0.set_xscale('log')
axs0.set_ylim(0.4994925, 0.49951)
axs0.legend()

axs1 = subfigs[1].subplots(1)
subfigs[1].suptitle(r'(b) $\lambda = 10^{-4}$')
axs1.plot(costs_unreg_sgd_stiefel_clipped, color='red', label=r'SGD on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs1.plot(costs_unreg_sgd_euclidean, color='blue', label=r'SGD on $R^{m\times k}\times R^{n\times k}$')
axs1.set_title('cost functions with regularization removed')
axs1.set_xlabel('log(t): log of number of iterations')
axs1.set_xscale('log')
axs1.set_ylim(0.4994925, 0.49951)
axs1.legend()

axs2 = subfigs[2].subplots(1)
subfigs[2].suptitle(r'(c) $\lambda = 10^{-6}$')
axs2.plot(costs_unreg_sgd_stiefel_s_clipped, color='red', label=r'SGD on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs2.plot(costs_unreg_sgd_euclidean_s, color='blue', label=r'SGD on $R^{m\times k}\times R^{n\times k}$')
axs2.set_title('cost function with regularization removed')
axs2.set_xlabel('log(t): log of number of iterations')
axs2.set_xscale('log')
axs2.set_ylim(0.4994925, 0.49951)
axs2.legend()

plt.savefig('figures/figure1.png')


# for Algorithm 3.13: slice the lists of elapsed time and values of cost function with regularization removed
time_elapsed_sgd_stiefel_sliced = []
costs_unreg_sgd_stiefel_sliced = []
for i in range(len(time_elapsed_sgd_stiefel)):
    if time_elapsed_sgd_stiefel[i] <= 500:
        time_elapsed_sgd_stiefel_sliced.append(time_elapsed_sgd_stiefel[i])
        costs_unreg_sgd_stiefel_sliced.append(costs_unreg_sgd_stiefel[i])

time_elapsed_sgd_stiefel_l_sliced = []
costs_unreg_sgd_stiefel_l_sliced = []
for i in range(len(time_elapsed_sgd_stiefel_l)):
    if time_elapsed_sgd_stiefel_l[i] <= 500:
        time_elapsed_sgd_stiefel_l_sliced.append(time_elapsed_sgd_stiefel_l[i])
        costs_unreg_sgd_stiefel_l_sliced.append(costs_unreg_sgd_stiefel_l[i])

time_elapsed_sgd_stiefel_s_sliced = []
costs_unreg_sgd_stiefel_s_sliced = []
for i in range(len(time_elapsed_sgd_stiefel_s)):
    if time_elapsed_sgd_stiefel_s[i] <= 500:
        time_elapsed_sgd_stiefel_s_sliced.append(time_elapsed_sgd_stiefel_s[i])
        costs_unreg_sgd_stiefel_s_sliced.append(costs_unreg_sgd_stiefel_s[i])

# for Algorithm C.8: slice the lists of elapsed time and values of cost function with regularization removed
time_elapsed_als_stiefel_sliced = []
costs_unreg_als_stiefel_sliced = []
for i in range(len(time_elapsed_als_stiefel)):
    if time_elapsed_als_stiefel[i] <= 500:
        time_elapsed_als_stiefel_sliced.append(time_elapsed_als_stiefel[i])
        costs_unreg_als_stiefel_sliced.append(costs_unreg_als_stiefel[i])

time_elapsed_als_stiefel_l_sliced = []
costs_unreg_als_stiefel_l_sliced = []
for i in range(len(time_elapsed_als_stiefel_l)):
    if time_elapsed_als_stiefel_l[i] <= 500:
        time_elapsed_als_stiefel_l_sliced.append(time_elapsed_als_stiefel_l[i])
        costs_unreg_als_stiefel_l_sliced.append(costs_unreg_als_stiefel_l[i])

time_elapsed_als_stiefel_s_sliced = []
costs_unreg_als_stiefel_s_sliced = []
for i in range(len(time_elapsed_als_stiefel_s)):
    if time_elapsed_als_stiefel_s[i] <= 500:
        time_elapsed_als_stiefel_s_sliced.append(time_elapsed_als_stiefel_s[i])
        costs_unreg_als_stiefel_s_sliced.append(costs_unreg_als_stiefel_s[i])

# for Algorithm D.17: slice the lists of elapsed time and cost function value with regularization removed
time_elapsed_als_euclidean_sliced = []
costs_unreg_als_euclidean_sliced = []
for i in range(len(time_elapsed_als_euclidean)):
    if time_elapsed_als_euclidean[i] <= 500:
        time_elapsed_als_euclidean_sliced.append(time_elapsed_als_euclidean[i])
        costs_unreg_als_euclidean_sliced.append(costs_unreg_als_euclidean[i])

time_elapsed_als_euclidean_l_sliced = []
costs_unreg_als_euclidean_l_sliced = []
for i in range(len(time_elapsed_als_euclidean_l)):
    if time_elapsed_als_euclidean_l[i] <= 500:
        time_elapsed_als_euclidean_l_sliced.append(time_elapsed_als_euclidean_l[i])
        costs_unreg_als_euclidean_l_sliced.append(costs_unreg_als_euclidean_l[i])

time_elapsed_als_euclidean_s_sliced = []
costs_unreg_als_euclidean_s_sliced = []
for i in range(len(time_elapsed_als_euclidean_s)):
    if time_elapsed_als_euclidean_s[i] <= 500:
        time_elapsed_als_euclidean_s_sliced.append(time_elapsed_als_euclidean_s[i])
        costs_unreg_als_euclidean_s_sliced.append(costs_unreg_als_euclidean_s[i])

# checkpoints
print(len(time_elapsed_sgd_stiefel))
print(len(time_elapsed_sgd_stiefel_sliced))
print(len(time_elapsed_als_stiefel))
print(len(time_elapsed_als_stiefel_sliced))
print(len(time_elapsed_als_euclidean))
print(len(time_elapsed_als_euclidean_sliced))


# generate Figure 2 in Section 5
fig = plt.figure(figsize=(15, 5), constrained_layout=True)
# fig.suptitle('Runtimes of SGD and ALS with Netflix Data')

# create 1-by-3 subfigs
subfigs = fig.subfigures(nrows=1, ncols=3, wspace=0.07, width_ratios=[1., 1., 1.])

axs0 = subfigs[0].subplots(1)
subfigs[0].suptitle(r'(a) $\lambda = 10^{-2}$')
axs0.plot(time_elapsed_sgd_stiefel_l_sliced, costs_unreg_sgd_stiefel_l_sliced, color = 'red', label=r'SGD on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs0.plot(time_elapsed_als_stiefel_l_sliced, costs_unreg_als_stiefel_l_sliced, color = 'green', label=r'ALS on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs0.plot(time_elapsed_als_euclidean_l_sliced, costs_unreg_als_euclidean_l_sliced, color = 'black', label=r'ALS on $R^{m\times k}\times R^{n\times k}$')
axs0.set_title('cost functions with regularization removed')
axs0.set_xlabel('runtime (seconds)')
axs0.set_ylim(0.4, 0.5)
axs0.legend()

axs1 = subfigs[1].subplots(1)
subfigs[1].suptitle(r'(b) $\lambda = 10^{-4}$')
axs1.plot(time_elapsed_sgd_stiefel_sliced, costs_unreg_sgd_stiefel_sliced, color = 'red', label=r'SGD on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs1.plot(time_elapsed_als_stiefel_sliced, costs_unreg_als_stiefel_sliced, color = 'green', label=r'ALS on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs1.plot(time_elapsed_als_euclidean_sliced, costs_unreg_als_euclidean_sliced, color = 'black', label=r'ALS on $R^{m\times k}\times R^{n\times k}$')
axs1.set_title('cost functions with regularization removed')
axs1.set_xlabel('runtime (seconds)')
axs1.set_ylim(0.4, 0.5)
axs1.legend()

axs2 = subfigs[2].subplots(1)
subfigs[2].suptitle(r'(c) $\lambda = 10^{-6}$')
axs2.plot(time_elapsed_sgd_stiefel_s_sliced, costs_unreg_sgd_stiefel_s_sliced, color = 'red', label=r'SGD on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs2.plot(time_elapsed_als_stiefel_s_sliced, costs_unreg_als_stiefel_s_sliced, color ='green', label=r'ALS on $V_k(R^m)\times R^k \times V_k(R^n)$')
axs2.plot(time_elapsed_als_euclidean_s_sliced, costs_unreg_als_euclidean_s_sliced, color ='black', label=r'ALS on $R^{m\times k}\times R^{n\times k}$')
axs2.set_title('cost function with regularization removed')
axs2.set_xlabel('runtime (seconds)')
axs2.set_ylim(0.4, 0.5)
axs2.legend()

plt.savefig('figures/figure2.png')

print("finished")