import numpy as np
import copy
import time


def cost_regularized(a, w, u, s, vh, lmbda):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # u: left multiplying matrix in SVD [m x k]
    # vh: right multiplying matrix in SVD [k x n]
    # s: vector of singular values in SVD [k]
    # lmbda: regularization parameter (scalar)
    # Output:
    # value of the cost function in Problem 1.4

    s = np.diag(s)
    p = np.dot(np.dot(u, s), vh)
    cost = np.sum(w*((a - p)**2)) + lmbda*np.linalg.norm(p, 'fro')**2
    return cost


def cost_unregularized(a, w, u, s, vh):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # u: left multiplying matrix in SVD [m x k]
    # vh: right multiplying matrix in SVD [k x n]
    # s: vector of singular values in SVD [k]
    # Output:
    # value of the cost function in Problem 1.1

    s = np.diag(s)
    p = np.dot(np.dot(u, s), vh)
    cost = np.sum(w*((a - p)**2))
    return cost


# generate the initial values given in Equation (5.2)
def initial(a, k):  # k = the rank constraint
    # Inputs:
    # a: target matrix [m x n]
    # k: low rank constraint (scalar)
    # Outputs:
    # u: initial value in u direction [m x k]
    # vh: initial value in vh direction [k x n]
    # s: initial value in s direction [k]

    # reduced SVD
    u, s, vh = np.linalg.svd(a, full_matrices=False)

    # generate the initial values
    u = u[:, : k]
    s = s[: k]
    vh = vh[: k, :]

    return u, s, vh


# QR decomposition in Definition 3.2 -- the retraction map on Stiefel manifold
def qr(x):
    # Input:
    # x: matrix for QR decomposition [m x k]
    # Output:
    # q: orthogonal matrix Q from QR decomposition [m x k]

    if len(x) >= len(x[0]):
        q, r = np.linalg.qr(x)
        for i in range(len(r)): # scan for the negative diagonal entries in R
            if r[i][i] < 0:
                q[:,i] = -q[:,i]
    else:   # take transpose of flat matrix
        q, r = np.linalg.qr(np.transpose(x))
        for i in range(len(r)): # scan for the negative diagonal entries in R
            if r[i][i] < 0:
                q[:,i] = -q[:,i]
        q = np.transpose(q)
    return q


# orthogonal projection in Lemma 3.9
def projector(x, z):
    # Inputs:
    # x: the point on the Stiefel manifold [m x n]
    # z: the tangent vector in the tangent space at x [m x n]
    # Output:
    # projection of z onto the tangent space at x [m x n]

    m = np.matmul(np.transpose(x), z)
    symmetric = (m + np.transpose(m))/2
    projected = z - np.matmul(x, symmetric)
    return projected


# generate gradient of the cost function in Problem 1.4 following Corollary C.7
def deterministic_gradient(a, w, u, s, vh, lmbda):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # u: left multiplying matrix in SVD [m x k]
    # vh: right multiplying matrix in SVD [k x n]
    # s: vector of singular values in SVD [k]
    # lmbda: regularization parameter (scalar)
    # Outputs:
    # du: the gradient on u direction in formula (4.6) [m x k]
    # dvh: the gradient on v direction in formula (4.6) [k x n]
    # ds: the gradient on s direction in formula (4.6) [k]
    # cost: the cost function value with regularization at the input (u, s, vh)
    # cost_unreg: the cost function value with regularization removed at the input (u, s, vh)

    # set up
    p = np.dot(u*s, vh)
    cost = cost_regularized(a, w, u, s, vh, lmbda)
    cost_unreg = cost_unregularized(a, w, u, s, vh)

    # compute the df/dp
    dp = -2*w*(a - p) + 2*lmbda*p

    # compute the dp/du by chain rule
    dpu = np.transpose(vh)*s
    # apply the chain rule
    gradu = np.dot(dp, dpu)

    # compute the dp/dv by chain rule
    dpv = u*s
    # apply the chain rule
    gradvh = np.dot(np.transpose(dpv), dp)

    # apply the orthogonal projection in Lemma 3.9
    du = projector(u, gradu)
    dvh = projector(vh, gradvh)

    # compute the ds by chain rule
    ds = np.diag(np.dot(np.dot(np.transpose(u), dp), np.transpose(vh)))

    grads = {"du": du,
             "ds": ds,
             "dvh": dvh}
    return grads, cost, cost_unreg


# generate the Armijo's rule step size in Definition C.2
def armijo_step(a, w, u, s, vh, armijo_params, lmbda, threshold):
    # Inputs:
    # a: target matrix [m x n]
    # w: weight matrix [m x n]
    # u: left multiplying matrix in SVD [m x k]
    # vh: right multiplying matrix in SVD [k x n]
    # s: vector of singular values in SVD [k]
    # armijo_params: the values of parameters in Armijo's rule -- beta, sigma, alpha (dictionary)
    # lmbda: regularization parameter (scalar)
    # threshold: the maximum number of Armijo's iterations allowed -- to avoid overflow caused by power of beta (scalar)
    # Outputs:
    # step: the Armijo's rule step size (scalar)
    # armijo_fail: record whether the Armijo's rule fails due to exceed the thershold (binary)

    # retrieve the parameters for the Armijo's rule
    beta = armijo_params.get("beta")
    sigma = armijo_params.get("sigma")
    alpha = armijo_params.get("alpha")

    # compute the gradient
    grads, cost, cost_unreg = deterministic_gradient(a, w, u, s, vh, lmbda)
    du = grads["du"]
    ds = grads["ds"]
    dvh = grads["dvh"]

    i = 0

    while i <= threshold:

        beta_alpha = np.power(beta, i)*alpha

        # compute the potential next step
        u_next = qr(u - beta_alpha * du)
        s_next = s - beta_alpha * ds
        vh_next = qr(vh - beta_alpha * dvh)

        # compute the Riemannian metric
        metric_u = np.linalg.norm(u, 'fro')**2
        metric_s = np.linalg.norm(s, 2)**2
        metric_vh = np.linalg.norm(vh, 'fro')**2
        metric = metric_u + metric_s + metric_vh

        # check the Armijo's rule
        if cost_regularized(a, w, u_next, s_next, vh_next, lmbda) <= cost - sigma*beta_alpha*metric:    # the inequality in B.2, with eta = -grad f(x)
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


# generate the interates of Algorithm C.8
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
    # time_elapsed: total time used on the descent iterations (scalar)
    # params: last iterate step (dictionary)
    # grads: gradient in the last iterate step (dictionary)
    # costs: values of the cost function (list)
    # costs_unreg: values of the cost function value with regularization removed (list)

    # set up
    costs = []
    costs_unreg = []
    iterations = 0

    # generate initial values
    u, s, vh = initial(a, k)
    u = copy.deepcopy(u)
    s = copy.deepcopy(s)
    vh = copy.deepcopy(vh)

    # set up the runtime recorder
    time_elapsed_list = []
    # record the initial time
    time_start = time.time()

    # compute descent steps
    while iterations <= iteration_numbers:
        # computing the step size with the Armijo's rule
        iterations = iterations + 1
        step, armijo_fail = armijo_step(a, w, u, s, vh, armijo_params, lmbda, threshold)

        # computing the gradients and cost function values
        grads, cost, cost_unreg = deterministic_gradient(a, w, u, s, vh, lmbda)

        # retrieve the gradients
        du = grads["du"]
        ds = grads["ds"]
        dvh = grads["dvh"]

        # updating the step
        u = qr(u - step * du)
        s = s - step * ds
        vh = qr(vh - step * dvh)

        # computing the runtime
        time_stamp = time.time()
        time_elapsed = time_stamp - time_start

        # record the costs, unregularized costs, and runtime
        costs.append(cost)
        costs_unreg.append(cost_unreg)
        time_elapsed_list.append(time_elapsed)

        if armijo_fail:
            print("Armijo's rule fails at", iterations, "iteration")

    params = {"u": u,
              "s": s,
              "vh": vh}

    grads = {"du": du,
             "ds": ds,
             "dvh": dvh}

    return iterations, time_elapsed_list, params, grads, costs, costs_unreg
