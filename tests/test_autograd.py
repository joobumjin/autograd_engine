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
from autograd import Tensor, Linear, LeakyReLU, MeanSquaredError, CategoricalCrossEntropy
import torch
from torch import nn
from torch.nn import functional as F
import tensorflow as tf


"""
TESTING FILE FOR AUTOGRAD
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

    sigmoid = autograd.activations.Sigmoid()
    nn_sigmoid = nn.Sigmoid()
    test_arr = np.array(np.arange(-8,8),np.float32)
    assert(all(np.isclose(sigmoid(test_arr),nn_sigmoid(torch.tensor(test_arr).float()))))
    print("Sigmoid test passed!")

def test_softmax():
    """Use the Leaky ReLU test as a guide to test your Softmax activation!"""

    softmax = autograd.activations.Softmax()
    test_arr = np.random.rand(3, 4)
    assert(np.all(np.isclose(softmax(test_arr), F.softmax(torch.tensor(test_arr).float(), dim=-1))))
    print("Softmax test passed!")

def test_mse_forward():
    """
    Test the forward pass of the MeanSquaredError loss function. 
    """

    # Instantiate your MeanSquaredError loss function
    mse = autograd.MeanSquaredError()

    # Generate random test cases
    x = np.random.randint(0, 10, size=(2, 3))
    y = np.random.randint(0, 10, size=(2, 3))

    solution_mse = nn.MSELoss()(torch.tensor(x).float(), torch.tensor(y).float())

    assert np.allclose(solution_mse, mse(x, y))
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
    cce = autograd.losses.CategoricalCrossEntropy()(y_pred, y_true)

    torch_cce = nn.CrossEntropyLoss()
    
    # Torch implementation. Notice that torch expects unsoft-maxed logits -> fusing the ops is faster
    torch_loss = torch_cce(torch.tensor(logits), torch.tensor(true_labels)).numpy()
    
    # Should be very close
    np.testing.assert_allclose(cce, torch_loss)
    print("CCE test passed")

def test_categorical_accuracy():
    y_true = [[0, 0, 1], [0, 1, 0]]
    y_pred = np.random.uniform(0, 1, size=(2, 3))
    acc = autograd.metrics.CategoricalAccuracy()(y_pred,y_true)
    tf_acc = tf.keras.metrics.categorical_accuracy(y_true,y_pred)
    assert(acc == np.mean(tf_acc))
    print("Categorical accuracy test passed")

def test_branch():
    """GradientTape: Branching computation"""
    # Use a simpler branching case that the basic gradient tape can handle
    dense1 = Linear(2, 2, name = "dense1")
    dense2 = Linear(2, 1, name = "dense2") 
    dense3 = Linear(2, 1, name = "dense3") 
    dense2_act = LeakyReLU()
    loss_fn = MeanSquaredError()

    x = Tensor([[1.0, 2.0]])
    
    h = dense1(x)
    y1 = dense2(h)
    # Simple path that reuses h
    y2 = dense2_act(h)  # Apply activation to same h
    y3 = dense3(h)
    y_true = Tensor([[1.0]])
    loss = loss_fn(y1, y_true)
    
    loss.backward()

    for sol_var in (dense1.parameters + dense2.parameters):
        assert sol_var.grad is not None, f"Expected grad in {sol_var}, found {sol_var.grad}"

    for sol_var in (dense3.parameters + [y2, y3]):
        assert sol_var.grad is None, f"Did not expect grad in {sol_var}, found {sol_var.grad}"


# ============================================================================
# TEST RUNNERS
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