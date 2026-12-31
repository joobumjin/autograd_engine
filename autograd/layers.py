import numpy as np

from typing import Literal, get_args, List, Tuple, Optional
from autograd.core import Diffable, Tensor, BackwardOp, AccumulateGrad, MMBackwards, AddMMBackwards

INITIALIZERS = Literal["zero", "normal", "xavier", "kaiming", "xavier uniform", "kaiming uniform"]

@staticmethod
def _initialize_weight(initializer: INITIALIZERS, shape: Tuple[int], name: Optional[str] = None) -> Tensor:
    """
    Initializes the values of weights

    Details on each weight initialization option:
        - Zero: Weights and biases contain only 0's. Generally a bad idea since the gradient update
        will be the same for each weight so all weights will have the same values.
        - Normal: Weights are initialized according to a normal distribution.
        - Xavier: Goal is to initialize the weights so that the variance of the activations are the
        same across every layer. This helps to prevent exploding or vanishing gradients. Typically
        works better for layers with tanh or sigmoid activation.
        - Kaiming: Similar purpose as Xavier initialization. Typically works better for layers
        with ReLU activation.
    """
    initializer = initializer.lower()
    assert initializer in set(get_args(INITIALIZERS)), f"Unknown dense weight initialization strategy '{initializer}' requested"

    match initializer:
        case "zero":
            w_init = np.zeros(shape)
        case "normal":
            w_init = np.random.normal(size=shape)
        case "xavier":
            std = np.sqrt(2 / sum(shape))
            w_init = np.random.normal(size=shape) * std
        case "kaiming":
            std = np.sqrt(2 / shape[0])
            w_init = np.random.normal(size=shape) * std
        case "xavier uniform":
            std = np.sqrt(6 / sum(shape))
            w_init = np.random.uniform(-std, std, size=shape)
        case "kaiming uniform":
            std = np.sqrt(6 / shape[0])
            w_init = np.random.uniform(-std, std, size=shape)
    w_init = Tensor(w_init)
    w_init.requires_grad = True

    if name is not None: w_init.name = name
    return w_init


class Linear(Diffable):
    def __init__(self, input_size: int, output_size: int, initializer: INITIALIZERS = "normal", bias = True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.w = _initialize_weight(initializer, (input_size, output_size), name=f"{str(self)}:W")
        if bias:
            self.b = _initialize_weight("zero", (1, output_size), name=f"{str(self)}:b")
        else:
            self.b = None

    @property
    def parameters(self) -> List[Tensor]:
        p = [self.w]
        if self.b is not None: p += [self.b]
        return p

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass for a dense layer! Refer to lecture slides for how this is computed.
        """
        out = x @ self.w
        if self.b is not None: out = out + self.b
        return out

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs
        if self.b is not None:
            y.grad_fn = AddMMBackwards(
                [x.grad_fn, AccumulateGrad(self.w), AccumulateGrad(self.b)], 
                x, self.w, self.b
            )
        else:
            y.grad_fn = MMBackwards(
                [x.grad_fn, AccumulateGrad(self.w)], 
                x, self.w
            )

class SwiGLU(Diffable):
    def __init__(self, model_dim: int, hidden_dim: Optional[int] = None, initializer: INITIALIZERS = "normal", **kwargs) -> None:
        super().__init__(**kwargs)
        if hidden_dim is None:
            hidden_dim = int(8 * model_dim / 3)

        #could do a funky fuse on w_g and w_d, and chunk on forward + stack on backward
        self.w_g = _initialize_weight(initializer, (model_dim, hidden_dim)) #gate projector
        self.w_v = _initialize_weight(initializer, (model_dim, hidden_dim)) #value projection
        self.w_d = _initialize_weight(initializer, (hidden_dim, model_dim)) #down projection
        self.w_g.name, self.w_v.name, self.w_d.name = f"{str(self)}:W_g", f"{str(self)}:W_v", f"{str(self)}:W_d"

    @property
    def parameters(self) -> List[Tensor]:
        return [self.w_g, self.w_v, self.w_d]

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass for a dense layer! Refer to lecture slides for how this is computed.
        """
        self.cached_g = x @ self.w_g
        sig = 1 / (1 + np.exp(-1 * self.cached_g))
        gate = self.cached_g * sig
        self.cached_v = x @ self.w_v
        
        return (gate * self.cached_v) @ self.w_d

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs

        y.grad_fn = SwiGLUBackward(
            [x.grad_fn, AccumulateGrad(self.w_g), AccumulateGrad(self.w_v), AccumulateGrad(self.w_d)], 
            x, self.cached_g, self.cached_v, self.w_g, self.w_v, self.w_d
        )

class SwiGLUBackward(BackwardOp):
    def __init__(self, next_fns: List[BackwardOp], x, g, v, w_g, w_v, w_d):
        """
        """
        super().__init__(next_fns)
        self._x = x
        self._g = g
        self._v = v
        self._w_g = w_g 
        self._w_v = w_v 
        self._w_d = w_d

    def compose_grads(self, J = None):
        """
        """
        sig = 1 / (1 + np.exp(-1 * self._g))
        gate = self._g * sig

        y = gate * self._v

        wd_grad = self.right_compose(y.T, J)
        dy = self.left_compose(self._w_d.T, J)

        dgate = sig * (1 + self._g * (1 - sig))
        dg = dy * self._v * dgate
        wg_grad = self.right_compose(self._x.T, dg)
        dx_g = self.left_compose(self._w_g.T, dg)
        
        dv = dy * gate
        wv_grad = self.right_compose(self._x.T, dv)
        dx_v = self.left_compose(self._w_v.T, dg)

        return [dx_g + dx_v, wg_grad, wv_grad, wd_grad]