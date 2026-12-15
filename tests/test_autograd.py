#!/usr/bin/env python3
try:
    from .test_utils import setup_module_path, handle_cli_args
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tests.test_utils import setup_module_path, handle_cli_args
setup_module_path()
import numpy as np
import autograd
import random
from autograd import Tensor, Linear, LeakyReLU, MeanSquaredError
import torch
from torch import nn
from torch.nn import functional as F
import tensorflow as tf


"""
TESTING FILE FOR BERAS.PY

The tests in this file are for your layers, losses, activations, and metrics! 
However, these are the minimal set of tests to ensure your code is correct.

In fact, you are responsible for implementing the basic tests for sigmoid,
softmax, and CCE loss! You should add more tests to ensure your code is correct.

Note: All test functions should start with 'test_' to be automatically discovered
by our testing framework.
"""

def test_dense_forward():
    """Test the forward pass of your Dense layer"""

    # Instantiate your Dense layer and Keras Dense layer
    your_dense = Linear(10, 5)
    torch_linear = nn.Linear(10, 5)

    # Generate a random test input
    test_input = np.random.randn(10, 10)

    # Compute the forward pass of your Dense layer and Keras Dense layer
    your_out = your_dense(test_input)
    torch_out = torch_linear(torch.tensor(test_input).float())
    
    # Compare the shapes of the output
    assert torch_out.shape == your_out.shape, f"Shapes differ: {torch_out.shape} vs {your_out.shape}"
    print("Forward pass successful")

def test_leaky_relu():
    """
    Test the forward pass of the LeakyReLU activation function.
    """

    # Instantiate your LeakyReLU activation function and Keras LeakyReLU activation function
    student_leaky_relu = autograd.LeakyReLU()
    leaky_relu = nn.LeakyReLU(negative_slope=0.3)

    # Generate a random test array
    test_arr = np.array(np.arange(-8,8),np.float64)

    # Compare the forward pass of your LeakyReLU activation function and Keras LeakyReLU activation function
    assert(all(np.isclose(student_leaky_relu(test_arr),leaky_relu(torch.tensor(test_arr)))))
    print("Leaky ReLU test passed!")


def test_sigmoid():
    """Use the Leaky ReLU test as a guide to test your Sigmoid activation!"""

    # TODO: Implement this test
    student_sigmoid = autograd.activations.Sigmoid()
    sigmoid = nn.Sigmoid()
    test_arr = np.array(np.arange(-8,8),np.float32)
    assert(all(np.isclose(student_sigmoid(test_arr),sigmoid(torch.tensor(test_arr).float()))))
    print("Sigmoid test passed!")

def test_softmax():
    """Use the Leaky ReLU test as a guide to test your Softmax activation!"""

    # TODO: Implement this test
    student_softmax = autograd.activations.Softmax()

    test_arr = np.random.rand(3, 4)

    assert(np.all(np.isclose(student_softmax(test_arr), F.softmax(torch.tensor(test_arr).float(), dim=-1))))
    print("Softmax test passed!")

def test_mse_forward():
    """
    Test the forward pass of the MeanSquaredError loss function. 
    """

    # Instantiate your MeanSquaredError loss function
    beras_mse = autograd.MeanSquaredError()

    # Generate random test cases
    x = np.random.randint(0, 10, size=(2, 3))
    y = np.random.randint(0, 10, size=(2, 3))

    solution_mse = nn.MSELoss()(torch.tensor(x).float(), torch.tensor(y).float())

    # Compare the solution MSE and your MSE
    assert np.allclose(solution_mse, beras_mse(x, y))

    print("MSE test passed!")

def test_cce():
    """
    Test the forward pass of the CategoricalCrossentropy loss function.
    """
    # Generate random test cases
    batch_size, num_classes = 5, 4

    true_labels = np.random.randint(0, num_classes, batch_size)
    y_true = np.eye(num_classes)[true_labels]
    
    # Random predictions (softmax normalized)
    logits = np.random.randn(batch_size, num_classes)
    y_pred = autograd.activations.Softmax()(logits)
    
    # Our implementation
    our_loss = autograd.losses.CategoricalCrossEntropy()(y_pred, y_true)

    torch_cce = nn.CrossEntropyLoss()
    
    # Torch implementation. Notice that torch expects unsoft-maxed logits -> fusing the ops is faster
    torch_loss = torch_cce(torch.tensor(logits), torch.tensor(true_labels)).numpy()
    
    # Should be very close
    np.testing.assert_allclose(our_loss, torch_loss)
    print("CCE test passed")

def test_categorical_accuracy():
    y_true = [[0, 0, 1], [0, 1, 0]]
    y_pred = np.random.uniform(0, 1, size=(2, 3))
    student_acc = autograd.metrics.CategoricalAccuracy()(y_pred,y_true)
    acc = tf.keras.metrics.categorical_accuracy(y_true,y_pred)
    assert(student_acc == np.mean(acc))
    print("Categorical accuracy test passed")

# ============================================================================
# TEST RUNNERS! DO NOT EDIT THIS SECTION!
# ============================================================================
try:
    from .test_utils import run_single_test, list_available_tests, run_all_tests
except ImportError:
    from tests.test_utils import run_single_test, list_available_tests, run_all_tests

# Convenience functions that wrap the utilities with this module's context
def run_test(test_name: str):
    """Run a single test by name. Usage: run_test('test_dense_forward')"""
    return run_single_test(test_name, globals(), 'test_beras')

def list_tests():
    """List all available tests in this module."""
    return list_available_tests(globals(), 'test_beras')

def run_all():
    """Run all tests in this module."""
    return run_all_tests(globals(), 'test_beras')

if __name__ == "__main__":
    handle_cli_args(globals(), 'test_beras')


# def test_copied():
#     Tensor.debug_print = True

#     model1 = soln.Sequential(
#         soln.Linear(3, 2),
#         soln.LeakyReLU(),
#         soln.Linear(2, 1),
#         soln.LeakyReLU()
#     )
#     loss_fn = soln.MeanSquaredError()

#     model2 = soln.Sequential(
#         stud.Linear(3, 2),
#         stud.LeakyReLU(),
#         stud.Linear(2, 1),
#         stud.LeakyReLU()
#     )
#     for i in [0,2]:
#         model2.layers[i].w = model1.layers[i].w
#         model2.layers[i].b = model1.layers[i].b

#     x = soln.Tensor(np.random.rand(1, 3))
#     y = soln.Tensor(np.random.rand(1, 1))

#     y_pred = model1(x)
#     loss = loss_fn(y, y_pred)
#     loss.backward()

#     y_pred = model2(x)
#     loss = loss_fn(y, y_pred)
#     loss.backward()

#     for sol_var in model1.trainable_variables:
#         grads = [stu_var.grad for stu_var in model2.trainable_variables  #list of student gradients which match the solution grad
#                     if sol_var.grad.shape == sol_var.grad.shape 
#                     and np.allclose(sol_var.grad.shape, sol_var.grad.shape)]
#         assert len(grads) > 0, f"Gradient not found in student implementation: {sol_var.grad}"

#     dense = soln.Linear(2, 1)
#     x = soln.Tensor([[1.0, 2.0]])
    
#     y1 = dense(x)  # First use of dense.w
#     y2 = dense(x)  # Second use of same weights
#     # Simple addition that should accumulate gradients
#     combined = soln.Tensor(y1 + y2)
#     loss = loss_fn(combined, soln.Tensor([[5.0]]))
#     assert dense.w.grad is not None


# def test_dense_forward():
#     dense = soln.Linear(10,5)
#     dense2 = soln.Linear(5,2)
#     loss_fn = soln.MeanSquaredError()
#     x = np.random.randn(10, 10)
#     input = soln.Tensor(x)
#     input = dense(input)
#     input = dense2(input)
#     loss = loss_fn(input, np.random.randn(10, 2))
#     loss.backward()

#     input = soln.Tensor(x)
#     sdense = stud.Linear(10,5)
#     sdense.w = dense.w
#     sdense.b = dense.b
#     sdense2 = stud.Linear(5,2)
#     sdense2.w = dense2.w
#     sdense2.b = dense2.b
#     input = sdense(input)
#     input = sdense2(input)
#     loss = loss_fn(input, np.random.randn(10, 2))
#     loss.backward()

#     assert dense.w.grad is not None and dense2.w.grad is not None and dense.w.grad.shape != dense2.w.grad.shape

#     assert np.allclose(dense.w.grad, sdense.w.grad)
#     assert np.allclose(dense2.w.grad, sdense2.w.grad)

# def test_branch():
#     """GradientTape: Branching computation"""
#     # Use a simpler branching case that the basic gradient tape can handle
#     dense1 = Linear(2, 2, name = "dense1")
#     dense2 = Linear(2, 1, name = "dense2") 
#     dense3 = Linear(2, 1, name = "dense3") 
#     dense2_act = LeakyReLU()
#     loss = MeanSquaredError()
    
#     x = Tensor([[1.0, 2.0]])
    
#     h = dense1(x)
#     y1 = dense2(h)
#     # Simple path that reuses h
#     y2 = dense2_act(h)  # Apply activation to same h
#     y3 = dense3(h)
#     loss = loss(y1, Tensor([[1.0]]))
    
#     loss.backward()

#     for sol_var in (dense1.parameters + dense2.parameters):
#         assert sol_var.grad is not None

#     for sol_var in (dense3.parameters + [y2, y3]):
#         assert sol_var.grad is None
