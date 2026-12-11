
import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    # Step 0: Convert Python lists into NumPy arrays.
    # Why? NumPy allows element-wise mathematical operations.
    # For example, [1, 2] + [3, 4] as arrays gives [4, 6],
    # whereas Python lists concatenate them.
    param = np.array(param, dtype=float)
    grad = np.array(grad, dtype=float)
    m = np.array(m, dtype=float)
    v = np.array(v, dtype=float)

    # Step 1: Calculate the first moment.
    # It stores the weighted average of past and current gradients.
    m_new = beta1 * m + (1 - beta1) * grad

    # Step 2: Calculate the second moment.
    # It stores the weighted average of squared gradients.
    v_new = beta2 * v + (1 - beta2) * (grad ** 2)

    # Step 3: Correct the initial bias caused by zero initialization.
   # because m0=0 and vo=0 in start
    m_hat = m_new / (1 - beta1 ** t)
    v_hat = v_new / (1 - beta2 ** t)

    # Step 4: Update the parameters using corrected moments.
    param_new = param - lr * m_hat / (np.sqrt(v_hat) + eps)

    # Return updated parameters and both updated moments.
    return param_new, m_new, v_new
