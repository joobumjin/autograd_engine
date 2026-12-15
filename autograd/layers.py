import numpy as np

from typing import Literal, List, Tuple, Optional
from autograd.core import Diffable, Tensor, BackwardOp, AccumulateGrad

LINEAR_INITIALIZERS = Literal["zero", "normal", "xavier", "kaiming", "xavier uniform", "kaiming uniform"]

class Linear(Diffable):
    def __init__(self, input_size: int, output_size: int, initializer: LINEAR_INITIALIZERS = "normal", **kwargs) -> None:
        super().__init__(**kwargs)
        self.w, self.b = self._initialize_weight(initializer, input_size, output_size)
        self.w.name, self.b.name = f"{str(self)}:W", f"{str(self)}:b"

    @property
    def parameters(self) -> List[Tensor]:
        return [self.w, self.b]

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass for a dense layer! Refer to lecture slides for how this is computed.
        """
        return Tensor(x @ self.w + self.b)

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        x, y = inputs + outputs

        y.grad_fn = LinearBackward(
            [[x.grad_fn], [AccumulateGrad(self.w), AccumulateGrad(self.b)]], 
            x, self.w
        )

    @staticmethod
    def _initialize_weight(initializer: LINEAR_INITIALIZERS, input_size: int, output_size: int) -> Tuple[Tensor, Tensor]:
        """
        Initializes the values of the weights and biases. The bias weights should always start at zero.
        However, the weights should follow the given distribution defined by the initializer parameter
        (zero, normal, xavier, or kaiming). You can do this with an if statement
        cycling through each option!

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
        assert initializer in (
            "zero",
            "normal",
            "xavier",
            "kaiming",
            "xavier uniform",
            "kaiming uniform",
        ), f"Unknown dense weight initialization strategy '{initializer}' requested"

        io_size = (input_size, output_size)
        w_init = np.zeros(io_size)
        b_init = np.zeros((1, output_size))

        if initializer == "normal":
            w_init = np.random.normal(size=io_size)
        if initializer == "xavier":
            std = np.sqrt(2 / sum(io_size))
            w_init = np.random.normal(size=io_size) * std
        if initializer == "kaiming":
            std = np.sqrt(2 / input_size)
            w_init = np.random.normal(size=io_size) * std
        if initializer == "xavier uniform":
            std = np.sqrt(6 / sum(io_size))
            w_init = np.random.uniform(-std, std, size=io_size)
        if initializer == "kaiming uniform":
            std = np.sqrt(6 / input_size)
            w_init = np.random.uniform(-std, std, size=io_size)

        return Tensor(w_init), Tensor(b_init)

class LinearBackward(BackwardOp):
    def __init__(self, next_fns: List[BackwardOp], x: Tensor, w: Tensor):
        """
        We strongly assume here that next_fns has structure

        [
            0: x backwards
            1: w backwards
            2: b backwards
        ]
        """
        super().__init__(next_fns)
        self._saved_x = x.copy()
        self._saved_w = w.copy()

    def input_grads(self):
        return [Tensor(self._saved_w, name="LinearX_grad")]

    def weight_grads(self):
        """
        Lots of shortcuts here
        Note that technically, the full form of dy/dw should have shape (N, out, in, out)
        However, we can prove equivalence considering the diagonal format of 4D dy/dw
        """
        w_grad = Tensor(self._saved_x, name="LinearW_grad")
        b_grad = Tensor(np.ones((len(self._saved_x), 1)), name="LinearB_grad")

        return [w_grad, b_grad]
        