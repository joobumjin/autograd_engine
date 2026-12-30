import numpy as np
from typing import List, Optional

from autograd.core import Diffable, Tensor, BackwardOp

class Activation(Diffable):

    @property
    def parameters(self) -> List[Tensor]: 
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
            [x.grad_fn], 
            x, self.alpha
        )

class ReLU(LeakyReLU):
    def __init__(self, **kwargs) -> None:
        super().__init__(alpha=0, **kwargs)

class LeakyReLUBackwards(BackwardOp):
    """Manages input gradients for LeakyReLU"""

    def __init__(self, next_fns: List[BackwardOp], x: Tensor, alpha: float):
        super().__init__(next_fns)
        self._x = x
        self._alpha = alpha
    
    def compose_grads(self, J = None):
        x_grad = np.where(self._x > 0, 1, self._alpha)
        if J is not None: x_grad *= J

        self._x = None

        return [Tensor(x_grad, name="LeakyReLU_xgrad")]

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

        y.grad_fn = SwishBackards([x.grad_fn], x, y, self.cached_sig, self.beta)
        self.cached_sig = None

class SiLu(Swish):
    def __init__(self, **kwargs) -> None:
        super().__init__(beta=1.0, **kwargs)

class SwishBackards(BackwardOp):
    def __init__(self, next_fns: List[BackwardOp], x: Tensor, y: Tensor, cached_sig: Tensor, beta: float):
        super().__init__(next_fns)
        self._x = x
        self._y = y
        self._sig = cached_sig
        self._beta = beta

    def compose_grads(self, J = None) -> Tensor:
        x_grad = (self._beta * self._y + self._sig * (1 - self._beta * self._y))
        if J is not None: x_grad *= J

        self._x = None
        self._y = None
        self._sig = None

        return [Tensor(x_grad, name="Swish_xgrad")]

################################################################################
## Output Activations For Probability-Space Outputs

class Sigmoid(Activation):
    def forward(self, x: Tensor) -> Tensor:
        return Tensor(1/(1 + np.exp(-x)))

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs

        y.grad_fn = SigmoidBackwards([x.grad_fn], y)

class SigmoidBackwards(BackwardOp):
    """Manages input gradients for Sigmoid"""

    def __init__(self, next_fns: List[BackwardOp], y: Tensor):
        super().__init__(next_fns)
        self._y = y

    def compose_grads(self, J = None) -> Tensor:
        x_grad = (self._y * (1 - self._y))
        if J is not None: x_grad *= J
        
        self._y = None

        return [Tensor(x_grad, name="Sigmoid_xgrad")]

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

        y.grad_fn = SoftmaxBackwards([x.grad_fn], y)

class SoftmaxBackwards(BackwardOp):
    """Manages input gradients for Softmax"""

    def __init__(self, next_fns: List[BackwardOp], y: Tensor):
        super().__init__(next_fns)
        self._y = y
    
    def compose_grads(self, J = None) -> Tensor:
        bn, n = self._y.shape
        x_grad = Tensor(np.zeros(shape=(bn, n, n), dtype=self._y.dtype), name="Softmax_xgrad")
        for b in range(bn):
            out = self._y[b]
            x_grad[b] = -np.outer(out, out)
            np.fill_diagonal(x_grad[b], out * (1 - out))
        x_grad = self.left_compose(x_grad, J)

        self._y = None
        return [x_grad]

if __name__ == "__main__":
    leaky = LeakyReLU(alpha=.5)