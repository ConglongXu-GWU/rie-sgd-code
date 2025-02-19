import numpy as np
import copy
import time
import math


def cost_regularized(a, w, x, yh, lmbda):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # x: left multiplying matrix [m x k]
    # yh: right multiplying matrix [k x n]
    # lmbda: regularization parameter (scalar)
    # Output:
    # the value of the cost function in Problem 3.2
    p = np.dot(x, yh)
    cost = np.sum(w*((a - p)**2)) + lmbda*np.linalg.norm(x, 'fro')**2 + lmbda*np.linalg.norm(yh, 'fro')**2
    return cost


def cost_unregularized(a, w, x, yh):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # x: left multiplying matrix [m x k]
    # yh: right multiplying matrix [k x n]
    # Output:
    # the value of the cost function in Problem 4.1
    p = np.dot(x, yh)
    cost = np.sum(w*((a - p)**2))
    return cost

# use reduced SVD to generate Eckart-Young initialization
def initial(a, k):    # k = the low rank
    # Inputs:
    # a: target matrix [m x n]
    # k: low rank constraint (scalar)
    # Outputs:
    # x: Eckart-Young solution in x direction [m x k]
    # yh: Eckart-Young solution in y direction [k x n]

    # reduced SVD of A
    u, s, vh = np.linalg.svd(a, full_matrices=False)

    # generate the Eckart-Young solution
    u = u[:, : k]
    s = s[: k]
    vh = vh[: k, :]

    # generate the Eckart-Young solution with x and y
    s_diagonal = np.sqrt(np.diag(s))
    x = np.dot(u, s_diagonal)
    yh = np.dot(s_diagonal, vh)

    return x, yh


def stochastic_gradient(a, w, x, yh, lmbda, list_of_index, iterations):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # x: left multiplying matrix [m x k]
    # yh: right multiplying matrix [k x n]
    # lmbda: regularization parameter (scalar)
    # list_of_index: list of the sampled indices for SGD (list(1000))
    # iterations: the number of iteration (scalar)
    # Outputs:
    # dx: the gradient on x direction [m x k]
    # dyh: the gradient on yh direction [k x n]
    # the cost function value with regularization at the input point (x, yh)
    # the cost function value with regularization removed at the input point (x, yh)

    # compute the cost functions
    cost = cost_regularized(a, w, x, yh, lmbda)
    cost_unreg = cost_unregularized(a, w, x, yh)

    # achieve the sampled entry
    (eta, gamma) = list_of_index[iterations]
    a_eta_gamma = a[eta][gamma]
    p_eta_gamma = np.dot(x[eta], yh[:, gamma])
    diff_eta_gamma = a_eta_gamma - p_eta_gamma

    # generate the derivative of x
    first_term_x = np.zeros_like(x)
    first_term_x[eta] = yh[:, gamma]
    dx = -2*diff_eta_gamma*first_term_x + 2*lmbda*x
    # generate the derivative of yh
    first_term_yh = np.zeros_like(yh)
    first_term_yh[:, gamma] = x[eta]
    dyh = -2*diff_eta_gamma*first_term_yh + 2*lmbda*yh

    grads ={"dx": dx,
            "dyh": dyh}
    return grads, cost, cost_unreg


def step_with_confinement(a, lmbda, x_initial, yh_initial, phi_min_modifier):
    # Inputs:
    # a: target matrix [m x n]
    # k: low rank constraint (scalar)
    # lmbda: regularization parameter (scalar)
    # x_initial: the initial value of the left multiplying matrix of the updating step [m x k]
    # y_initial: the initial value of the right multiplying matrix of the updating step [k x n]
    # phi_min_modifier: a modifier applied to the confinement (scalar)
    # Output:
    # phi_step: step size with the confinement (scalar)

    # set up the parameters
    alpha = np.max(np.square(a))
    x_norm = np.linalg.norm(x_initial)
    yh_norm = np.linalg.norm(yh_initial)
    rho_0 = max(x_norm**2 + yh_norm**2, alpha/(2*lmbda))    # Equation E.5

    # compute phi-min (Equation E.21)
    im_value_1 = 2*alpha*math.sqrt(alpha) + (alpha**2)/(2*lmbda) + 2*lmbda*alpha
    im_value_2 = math.sqrt(((2*math.sqrt(alpha) + rho_0 + (12 + math.pi**2)/(12*lmbda))**2 + 4*lmbda**2)*(2*lmbda*rho_0 + (12 + math.pi**2)/6))
    phi_min = max(im_value_1, im_value_2)

    # adjust phi-min using modifier
    phi_step = phi_min*(10**phi_min_modifier)

    return phi_step


def optimize_iterations_stochastic(a, w, k, lmbda, iteration_numbers, list_of_index, phi_min_modifier):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # k: low rank constraint (scalar)
    # lmbda: regularization parameter (scalar)
    # iteration_numbers: number of descent iterations (integer)
    # phi_min_modifier: a scalar multiplied to the step size to accelerate the convergence speed and reduce the stability (scalar)
    # Outputs:
    # iterations: total number of descent steps (integer)
    # time_elapsed: total time used on the descent iterations (scalar)
    # params: last iterate step (dictionary)
    # grads: gradient in the last iterate step (dictionary)
    # costs: the value of cost function along the descent process (list)

    # set up the cost function recorder
    costs = []
    costs_unreg = []
    iterations = 0

    # generate initial values: 'initial_func' controls the initialization method
    x, yh = initial(a, k)
    x = copy.deepcopy(x)
    yh = copy.deepcopy(yh)

    # generate step-size modifier
    phi_step = step_with_confinement(a, lmbda, x, yh, phi_min_modifier)

    # compute descent steps
    # set up the runtime recorder
    time_elapsed_list = []
    # record the initial time
    time_start = time.time()

    while iterations <= iteration_numbers:
        # computing the gradients and cost function values
        grads, cost, cost_unreg = stochastic_gradient(a, w, x, yh, lmbda, list_of_index, iterations)

        # retrieve the gradients
        dx = grads["dx"]
        dyh = grads["dyh"]

        # computing the step size with confinement
        iterations = iterations + 1
        step = (1/iterations)/phi_step

        # updating the step
        x = x - step * dx
        yh = yh - step * dyh

        # computing the runtime
        time_stamp = time.time()
        time_elapsed = time_stamp - time_start

        # record the costs, unregularized costs, and runtime
        costs.append(cost)
        costs_unreg.append(cost_unreg)
        time_elapsed_list.append(time_elapsed)

    params = {"x": x,
              "yh": yh}

    grads = {"dx": dx,
             "dyh": dyh}

    return iterations, time_elapsed_list, params, grads, costs, costs_unreg