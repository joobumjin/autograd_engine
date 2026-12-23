import numpy as np
from typing import List, Optional

from autograd.core import Diffable, Tensor, BackwardOp

class Activation(Diffable):

    @property
    def parameters(self) -> List[Tensor]: 
        return []

class ActivationBackwards(BackwardOp):

    def weight_grads(self) -> List[Tensor]:
        """
        The activations I implement don't have trainable weights
        """
        return []


################################################################################
## Intermediate Activations To Put Between Layers

class LeakyReLU(Activation):
    def __init__(self, alpha: float = 0.3, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        """Leaky ReLu forward propagation"""
        out = np.copy(x)
        out[x < 0] *= self.alpha
        return Tensor(out)

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs

        y.grad_fn = LeakyReLUBackwards(
            [[x.grad_fn], []], 
            x, self.alpha
        )

class ReLU(LeakyReLU):
    def __init__(self, **kwargs) -> None:
        super().__init__(alpha=0, **kwargs)

class LeakyReLUBackwards(ActivationBackwards):
    """Manages input gradients for LeakyReLU"""

    def __init__(self, next_fns: List[BackwardOp], x: Tensor, alpha: float):
        super().__init__(next_fns)
        self._x = x.copy()
        self._alpha = alpha
    
    def compose_input_gradient(self, input_grad: Tensor, J: Tensor) -> Tensor:
        return input_grad * J
    
    def input_grads(self) -> List[Tensor]:
        return [Tensor(np.where(self._x > 0, 1, self._alpha), name="leaky_relu_grad")]

class Swish(Activation):
    """
    Swish Activation
    Gets smoother behaviour around x=0 
    Using x * sigmoid, we get asymptotic behavior with 
        lim x->-inf = -1/e^(-x)
        lim x->inf = x
    """
    def __init__(self, beta: float, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta
        self.cached_sig = None

    def forward(self, x: Tensor) -> Tensor:
        sig = 1 / (1 + np.exp(-self.beta * x))
        self.cached_sig = sig
        return Tensor(x * sig)

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs

        y.grad_fn = SwishBackards([[x.grad_fn], []], x, y, self.cached_sig, self.beta)
        self.cached_sig = None

class SwishBackards(ActivationBackwards):
    def __init__(self, next_fns: List[BackwardOp], x: Tensor, y: Tensor, cached_sig: Tensor, beta: float):
        super().__init__(next_fns)
        self._x = x.copy()
        self._y = y.copy()
        self._sig = cached_sig.copy()
        self._beta = beta

    def compose_input_gradient(self, input_grad: Tensor, J: Tensor) -> Tensor:
        return input_grad * J
    
    def input_grads(self) -> List[Tensor]:
        return [self._beta * self._y + self._sig * (1 - self._beta * self._y)]

################################################################################
## Output Activations For Probability-Space Outputs

class Sigmoid(Activation):
    def forward(self, x: Tensor) -> Tensor:
        return Tensor(1/(1 + np.exp(-x)))

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs

        y.grad_fn = SigmoidBackwards([[x.grad_fn], []], y)

class SigmoidBackwards(ActivationBackwards):
    """Manages input gradients for Sigmoid"""

    def __init__(self, next_fns: List[BackwardOp], y: Tensor):
        super().__init__(next_fns)
        self._y = y.copy()

    def compose_input_gradient(self, input_grad: Tensor, J: Tensor) -> Tensor:
        return input_grad * J
    
    def input_grads(self) -> List[Tensor]:
        return [Tensor(self._y * (1 - self._y), name="sigmoid_grad")]


class Softmax(Activation):
    def forward(self, x: Tensor) -> Tensor:
        """Softmax forward propagation!"""
        ## Stable softmax, which subtracts maximum from
        ## all entries to prevent overflow/underflow issues
        shiftx = x - np.max(x, axis=-1, keepdims=True)
        exps = np.exp(shiftx)
        outs = exps / np.sum(exps, axis=-1, keepdims=True)
        return Tensor(outs)

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs

        y.grad_fn = SoftmaxBackwards([[x.grad_fn], []], y)

class SoftmaxBackwards(ActivationBackwards):
    """Manages input gradients for Softmax"""

    def __init__(self, next_fns: List[BackwardOp], y: Tensor):
        super().__init__(next_fns)
        self._y = y
    
    def input_grads(self) -> List[Tensor]:
        bn, n = self._y.shape
        x_grad = np.zeros(shape=(bn, n, n), dtype=self._y.dtype)
        for b in range(bn):
            out = self._y[b]
            x_grad[b] = -np.outer(out, out)
            np.fill_diagonal(x_grad[b], out * (1 - out))

        return [Tensor(x_grad, name="softmax_grad")]

if __name__ == "__main__":
    leaky = LeakyReLU(alpha=.5)