import numpy as np
import copy
import time


def cost_regularized(a, w, x, yh, lmbda):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # x: left multiplying matrix [m x k]
    # yh: right multiplying matrix [k x n]
    # lmbda: regularization parameter (scalar)
    # Output:
    # value of the cost function in Problem 5.1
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
    # value of the cost function in Problem 1.1
    p = np.dot(x, yh)
    cost = np.sum(w*((a - p)**2))
    return cost


# generate the initial values given in Equation (5.3)
def initial(a, k):    # k = the low rank
    # Inputs:
    # a: target matrix [m x n]
    # k: low rank constraint (scalar)
    # Outputs:
    # x: initial value in x direction [m x k]
    # yh: initial value in yh direction [k x n]

    # reduced SVD
    u, s, vh = np.linalg.svd(a, full_matrices=False)

    # generate the initial values
    u = u[:, : k]
    s = s[: k]
    vh = vh[: k, :]

    s_diagonal = np.sqrt(np.diag(s))
    x = np.dot(u, s_diagonal)
    yh = np.dot(s_diagonal, vh)

    return x, yh


# generate the gradient of the cost function in Problem 5.1 following Corollary D.16
def deterministic_gradient(a, w, x, yh, lmbda):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # x: left multiplying matrix [m x k]
    # yh: right multiplying matrix [k x n]
    # lmbda: regularization parameter (scalar)
    # Outputs:
    # dx: the gradient on x direction in Corollary D.16 [m x k]
    # dyh: the gradient on y direction in Corollary D.16 [k x n]
    # the cost function value at the input (u, s, vh)
    # the cost function value with regularization removed at the input (u, s, vh)

    # set up
    p = np.dot(x, yh)
    cost = cost_regularized(a, w, x, yh, lmbda)
    cost_unreg = cost_unregularized(a, w, x, yh)

    # compute df/dx, [m x k]
    dx = -2*np.dot(w*(a - p), np.transpose(yh)) + 2*lmbda*x

    # compute df/dy, [k x n]
    dyh = -2*np.dot(np.transpose(x), w*(a - p)) + 2*lmbda*yh

    grads = {"dx": dx,
             "dyh": dyh}
    return grads, cost, cost_unreg


# generate the Armijo's rule step size in Definition C.2
def armijo_step(a, w, x, yh, armijo_params, lmbda, threshold):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # x: left multiplying matrix [m x k]
    # yh: right multiplying matrix [k x n]
    # armijo_params: the values of parameters in Armijo's rule -- beta, sigma, alpha (dictionary)
    # lmbda: regularization parameter (scalar)
    # threshold: the maximum number of Armijo's iterations allowed -- to avoid overflow caused by power of beta (scalar)
    # Outputs:
    # step: the armijo's rule step size (scalar)
    # armijo_fail: record whether the Armijo's rule fails due to exceed the threshold (binary)

    # retrieve the parameters for the armijo's rule
    beta = armijo_params.get("beta")
    sigma = armijo_params.get("sigma")
    alpha = armijo_params.get("alpha")

    # compute the gradient
    grads, cost, cost_unreg = deterministic_gradient(a, w, x, yh, lmbda)
    dx = grads["dx"]
    dyh = grads["dyh"]

    i = 0

    while i <= threshold:

        beta_alpha = np.power(beta, i)*alpha

        # compute the potential next step
        x_next = x - beta_alpha * dx
        yh_next = yh - beta_alpha * dyh

        # compute the Riemannian metric
        metric_x = np.linalg.norm(x, 'fro')**2
        metric_yh = np.linalg.norm(yh, 'fro')**2
        metric = metric_x + metric_yh

        # check the Armijo's rule
        if cost_regularized(a, w, x_next, yh_next, lmbda) <= cost - sigma*beta_alpha*metric:    # the inequality in B.2, with eta = -grad f(x)
            break
        i = i + 1

    step = np.power(beta, i)

    # record whether Armijo's rule fails
    armijo_fail = False
    if i >= threshold:
        armijo_fail = True

    # checkpoint
    print("i=", i)

    return step, armijo_fail


# generate the interates of Algorithm D.17
def optimize_iterations_deterministic(a, w, k, lmbda, armijo_params, iteration_numbers, threshold):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # k: low rank constraint (scalar)
    # lmbda: regularization parameter (scalar)
    # armijo_params: the values of parameters in Armijo's rule -- beta, sigma, alpha (dictionary)
    # iteration_numbers: number of descent iterations (integer)
    # threshold: the maximum number of Armijo's iterations allowed -- to avoid overflow caused by power of beta (scalar)
    # Outputs:
    # iterations: total number of descent steps (integer)
    # time_elapsed_list: runtime on the descent iterations (list)
    # params: last iterate step (dictionary)
    # grads: gradient in the last iterate step (dictionary)
    # costs: values of the cost function (list)
    # costs_unreg: values of the cost function value with regularization removed (list)

    # set up
    costs = []
    costs_unreg = []
    iterations = 0

    # generate initial values
    x, yh = initial(a, k)
    x = copy.deepcopy(x)
    yh = copy.deepcopy(yh)

    # set up the runtime recorder
    time_elapsed_list = []
    # record the initial time
    time_start = time.time()

    while iterations <= iteration_numbers:
        iterations = iterations + 1
        step, armijo_fail = armijo_step(a, w, x, yh, armijo_params, lmbda, threshold)

        grads, cost, cost_unreg = deterministic_gradient(a, w, x, yh, lmbda)

        # retrieve the gradients
        dx = grads["dx"]
        dyh = grads["dyh"]

        # updating the step
        x = x - step * dx
        yh = yh - step * dyh

        # computing the runtime
        time_stamp = time.time()
        time_elapsed = time_stamp - time_start

        # Record the costs
        costs.append(cost)
        costs_unreg.append(cost_unreg)
        time_elapsed_list.append(time_elapsed)

        if armijo_fail:
            print("Armijo's rule fails at", iterations, "iteration")

    params = {"x": x,
              "yh": yh}

    grads = {"dx": dx,
             "dyh": dyh}

    return iterations, time_elapsed_list, params, grads, costs, costs_unreg