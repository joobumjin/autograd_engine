import numpy as np
from typing import List, Optional

from autograd.core import Diffable, Tensor, BackwardOp


class Loss(Diffable):

    @property
    def parameters(self) -> List[Tensor]:
        """Losses have no parameters"""
        return []


################################################################################

class MeanSquaredError(Loss):
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        """MSE forward pass: mean((y_true - y_pred)^2)"""
        mse_total = np.mean((y_true - y_pred) ** 2, axis=-1)
        return Tensor(np.mean(mse_total, axis=0))

    def _configure_backwards(self, inputs, outputs):
        y_pred, y_true, loss = inputs + outputs

        loss.grad_fn = MSEBackwards(
            [y_pred.grad_fn, y_true.grad_fn], 
            y_true, y_pred
        )

class MSEBackwards(BackwardOp):
    def __init__(self, next_fns: List[BackwardOp], y_true: Tensor, y_pred: Tensor):
        super().__init__(next_fns)
        self._y_true = y_true
        self._y_pred = y_pred
    
    def compose_grads(self, J = None):
        """
        MSE gradient w.r.t. inputs.
        Returns [grad_y_pred, grad_y_true]
        Typically only grad_y_pred is used 
        """
        grad = 2 * (self._y_pred - self._y_true) / np.prod(self._y_pred.shape)
        if J is not None: grad *= J

        self._y_true = None
        self._y_pred = None
        return [grad, -grad]


class CategoricalCrossEntropy(Loss):
    def __init__(self, epsilon: float = 1e-12, **kwargs) -> None:
        super().__init__(**kwargs)
        self.epsilon = epsilon
        
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        """
        Categorical cross entropy forward pass.
        Loss = -mean(sum(y_true * log(y_pred)))
        """
        prod = y_true * np.log(np.clip(y_pred, self.epsilon, 1 - self.epsilon))
        prod_total = -np.sum(prod, axis=-1)
        return Tensor(np.mean(prod_total, axis=0))

    def _configure_backwards(self, inputs, outputs):
        y_pred, y_true, loss = inputs + outputs

        loss.grad_fn = CCEBackwards(
            [y_pred.grad_fn, y_true.grad_fn], 
            y_true, y_pred, self.epsilon
        )

class CCEBackwards(BackwardOp):
    def __init__(self, next_fns: List[BackwardOp], y_true: Tensor, y_pred: Tensor, epsilon: float):
        super().__init__(next_fns)
        self._y_true = y_true
        self._y_pred = y_pred
        self.epsilon = epsilon
    
    def compose_grads(self, J = None):
        """
        Categorical cross entropy gradient.
        Returns [grad_y_pred, grad_y_true]
        grad_y_pred = -y_true / y_pred / n
        """
        n = self._y_pred.shape[0]
        y_pred = np.clip(self._y_pred, self.epsilon, 1 - self.epsilon)
        pred_grad = -(self._y_true / y_pred) / n
        true_grad = -np.log(y_pred) / n
        if J is not None:
            pred_grad *= J
            true_grad *= J

        self._y_true = None
        self._y_pred = None
        return [pred_grad, true_grad]