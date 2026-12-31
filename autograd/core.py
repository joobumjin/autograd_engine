from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np

from typing import TypedDict, Dict, Union, Any, Optional, List, Iterable, Tuple
from collections import defaultdict


class Tensor(np.ndarray):

    """
    Subclassing NumPy arrays is funky:
    https://numpy.org/doc/stable/user/basics.subclassing.html
    """

    requires_grad = True  ## Class variable; accessible by Tensor.requires_grad
    debug_print = False

    def __new__(cls, input_array, name: Optional[str] = None):

        obj = np.asarray(input_array).view(cls)
        obj.grad_fn = None              ## Gradient computation fn starts as None, gets assigned later
        obj.grad = None                 ## Gradient starts as None, gets computed later
        obj.requires_grad = False       ## Don't store gradients by default
        obj.to = lambda x: obj          ## We don't handle special device support... yet
        obj.name = name
        return obj

    def __array_finalize__(self, obj):
        if obj is None: return
        self.grad_fn        = getattr(obj, 'grad_fn',       None)
        self.to             = getattr(obj, 'to',            lambda x: obj)
        self.grad           = getattr(obj, 'grad',          None)
        self.requires_grad  = getattr(obj, 'requires_grad', None)
        self.name           = getattr(obj, 'name',          None)

    def get_name(self) -> str:
        return self.name if self.name else self.__class__.__name__

    def __str__(self):
        if self.name is not None:
            return f"{super.__str__(self)[:-1]}, '{self.name}')"
        return super.__str__(self)

    def assign(self, value: Union[Tensor, np.ndarray]):
        """Assigns a new value to the tensor in-place"""
        self[:] = value

    def backward(self):
        if self.grad_fn is None: raise ValueError(f"Attempting to run backwards on Tensor {self} with no grad_fn set")

        #start backprop
        self.grad_fn.backprop()
        self.grad_fn = None

    def __add__(self, other):
        if isinstance(other, np.ndarray) and not isinstance(other, Tensor): 
            other = Tensor(other)

        if not isinstance(other, Tensor): return NotImplemented

        y = Tensor(self.view(np.ndarray) + other.view(np.ndarray))
        grad_fns = [AccumulateGrad(t) if t.grad_fn is None and t.requires_grad else t.grad_fn for t in [self, other]]
        y.grad_fn = AddBackwards(grad_fns, self, other)

        return y

    def __mul__(self, other):
        if isinstance(other, np.ndarray) and not isinstance(other, Tensor): 
            other = Tensor(other)

        if isinstance(other, int) or isinstance(other, float): 
            other = Tensor(np.array(other))

        if isinstance(other, Tensor):     
            y = Tensor(self.view(np.ndarray) * other.view(np.ndarray))
            grad_fns = [AccumulateGrad(t) if t.grad_fn is None and t.requires_grad else t.grad_fn for t in [self, other]]
            if other.ndim > 0:
                y.grad_fn = ProdBackwards(grad_fns, self, other)
            else:
                y.grad_fn = ScalarProdBackwards(grad_fns, self, other)
            return y

        return NotImplemented
        
    def __matmul__(self, other):
        if isinstance(other, np.ndarray) and not isinstance(other, Tensor): 
            other = Tensor(other)

        if not isinstance(other, Tensor): return NotImplemented

        y = Tensor(self.view(np.ndarray) @ other.view(np.ndarray))
        grad_fns = [AccumulateGrad(t) if t.grad_fn is None and t.requires_grad else t.grad_fn for t in [self, other]]
        y.grad_fn = MMBackwards(grad_fns, self, other)

        return y

    class no_grad():

        '''
        Synergizes with Tensor: By entering the with scope of a no_grad object, 
        the Tensor.requires_grad singleton will swap to False. 
        '''

        def __enter__(self):
            # When tape scope is entered, let Diffable start recording to self.operation
            Tensor.requires_grad = False
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            # When tape scope is exited, stop asking Tensors to allow gradients
            Tensor.requires_grad = True


class Named:

    registered = defaultdict(int)

    def __init__(self, name: Optional[str] = None):

        if name is None:
            post = str(Named.registered[self.__class__]) if self.__class__ in Named.registered else ""
            name = f"{self.__class__.__name__}{post}"
        self.name = name
        Named.registered[self.__class__] += 1

    def __str__(self):
        return self.name


class Callable(Named, ABC):
    """
    Modules that can be called like functions.
    """
    def __init__(self, *args, **kwargs):
        name = kwargs.get("name", None)
        super().__init__(name=name)

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        """
        Ensures `self()` and `self.forward()` be the same

        NOTE: This behavior can (and will) be overridden by Callable subclasses, 
                    in particular, the `Diffable` class
        """
        return Tensor(self.forward(*args, **kwargs))

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        """
        Pass inputs through function.
        """
        pass


class Weighted(ABC):
    """
    Modules that have weights.
    """

    @property
    @abstractmethod
    def parameters(self) -> List[Tensor]:
        pass

    @property
    def trainable_variables(self) -> List[Tensor]:
        """Collects all trainable variables in the module"""
        return [w for w in self.parameters if w.requires_grad]

    @property
    def non_trainable_variables(self) -> List[Tensor]:
        """Collects all non-trainable variables in the module"""
        return [w for w in self.parameters if not w.requires_grad]

    @property
    def trainable(self) -> bool:
        """Returns true if any of the weights are trainable"""
        return len(self.trainable_variables) > 0

    @trainable.setter
    def trainable(self, trainable: bool) -> None:
        """Sets the trainable status of all weights to trainable"""
        if trainable:
            for w in self.non_trainable_variables:
                w.requires_grad = True
        else:
            for w in self.trainable_variables:
                w.requires_grad = trainable 


class Diffable(Callable, Weighted, ABC):

    def to(self, device):
        return self         # Just there to ignore device setting calls

    def __call__(self, *args, **kwargs):

        ## The call method keeps track of method inputs and outputs
        argnames = self.forward.__code__.co_varnames[1:]
        named_args = {argnames[i] : args[i] for i in range(len(args))}
        ins = {**named_args, **kwargs}
        inputs = list(ins.values())
        inputs = [Tensor(inp) if isinstance(inp, np.ndarray) and not hasattr(inp, "grad_fn") else inp for inp in inputs]

        layer_output = self.forward(*args, **kwargs)
        if isinstance(layer_output, Tensor): 
            layer_output.name = f"{self}:out"
        elif isinstance(layer_output, list):
            for i, out in enumerate(layer_output):
                out.name = f"{self}:out{i}"
        outputs = [layer_output] if not isinstance(layer_output, list) else layer_output

        ## Set up the backwards call operator with the gathered inputs and outputs
        self._configure_backwards(inputs, outputs)

        ## And then finally, it returns the output, thereby wrapping the forward
        return layer_output

    @property
    def parameters(self):
        """Returns a list of parameters"""
        return ()

    @abstractmethod
    def forward(self, x):
        """Pass inputs through function."""
        pass

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        """
        Configure the backwards gradient hooks onto tensors

        Some of them will just use default tensor op backwards
        so no need to do anything
        """
        pass

class BackwardOp(ABC):

    def __init__(self, next_fns: List[BackwardOp]):
        """
        Parameters
        ----------
        next_fns : List[BackwardOp
            The list of tensor backwards computation function objects
            which will manage the backpropagation
        """
        self.next_fns = next_fns

    def left_compose(self, grad: Tensor, J: Optional[Tensor]) -> Tensor:
        """
        Compose the inputted cumulative jacobian with the given input gradient.

        Assumes gradient of left multiplicand
        Requires `grad` to provide either batched or overall jacobian.
        Assumes input/cumulative jacobians are matrix multiplied

        Parameters
        ----------
        grad : Tensor
            The current gradient to be composed with the Jacobian
        J : Optional[Tensor]
            The upstream Jacobian to do composition with (None if there is no upstream)
        """
        # If J is None, then we have no upstream gradient to compose with
        #  so we just return the input gradients
        if J is None:
            return Tensor(grad, name="dL/dy")
        
        batched_grad = grad.ndim == 3

        if batched_grad:
            try:
                j_comp = Tensor(np.einsum('bo,bio->bi', J, grad))
            except ValueError as e:
                raise ValueError(
                    f"Error occured trying to perform `j[b] @ g[b]` with {grad.shape[1:]} and {J.shape[1:]}:\n{e}"
                )
        else:
            try:
                j_comp = J @ grad #(batch, out) @ (out, in)
            except ValueError as e:
                raise ValueError(
                    f"Error occured trying to perform `J @ g` with {J.shape} and {grad.shape}:\n{e}"
                )
            
        # return composed jacobian
        j_comp.name = f"J_{grad.name}"
        return j_comp

    def right_compose(self, grad: Tensor, J: Optional[Tensor]) -> Tensor:
        """
        Compose the inputted cumulative jacobian with the given input gradient.

        Assumes gradient of right multiplicand
        Implemented with batch-level vectorization.

        Requires `grad` to provide either batched or overall jacobian.

        A key distinction here is that we assume that weights are right multiplied,
        giving composition grad @ J 

        Parameters
        ----------
        grad : Tensor
            The current input gradient to be composed with the Jacobian
            Shape (n, batch)
        J : Optional[Tensor]
            The upstream Jacobian to do composition with (None if there is no upstream)
        """
        # Returns weights gradients if no apriori cumulative jacobians are provided.
        if J is None:
            return grad

        batched_grad = grad.ndim == 3

        if batched_grad:
            try:
                j_comp = Tensor(np.einsum('boi,bo->bi', grad, J))
            except ValueError as e:
                raise ValueError(
                    f"Error occured trying to perform `g_b @ j[b]` with {grad.shape[1:]} and {J.shape[1:]}:\n{e}"
                )
        else:
            try:
                ## this is a short cut that is equivalent to standard matmul composition
                ## when using shortcut linear layer gradient = x -> see note in layers for more details

                ## the weird jacobian transposes here are a consequence of x@w instead of w@x or x@w.T
                # (in, batch) @ (batch, out)
                j_comp = grad @ J
            except ValueError as e:
                raise ValueError(
                    f"Error occured trying to perform `g @ J` with {grad.shape} and {J.shape}:\n{e}"
                )

        j_comp.name = f"J_{grad.name}"
        return j_comp

    def backprop(self, J: Optional[Tensor] = None):
        if Tensor.debug_print: print(f"Composing Jacobians with {self.__class__.__name__}")

        grads = self.compose_grads(J)
        for next_fn, grad in zip(self.next_fns, grads):
            if next_fn is not None:
                next_fn.backprop(grad)

    @abstractmethod
    def compose_grads(self, J: Optional[Tensor] = None):
        """
        Abstract method which composes J to the relevant local variables
        and returns in the same order as the variables represented
        in self.next_fns
        """
        pass

class AccumulateGrad(BackwardOp):
    """
    Backwards Operation for a Leaf Node which wants to accumulate gradients.

    This class effectively just mimics a BackwardOp, but uses it to accumulate
    gradients at a trainable parameter. 

    This BackwardOp is the only one which actually stores a pointer to a Tensor,
    as it needs to accumulate to the Tensor's gradient field.
    Other child classes can save on memory without this pointer.
    """

    def __init__(self, variable: Tensor):
        self.variable = variable

    def input_grads(self) -> List[Tensor]:
        return []

    def weight_grads(self) -> List[Tensor]:
        return []

    def backprop(self, J: Tensor):
        if J.shape != self.variable.shape: 
            raise ValueError(
                f"AccumulateGrad received unexpected gradient shape {J.shape} for variable of shape {self.variable.shape}"
            )

        if self.variable.grad is None: self.variable.grad = np.zeros_like(self.variable)
        self.variable.grad += J

    def compose_grads(self, J = None): 
        """Doesn't compose gradients"""
        return

class AddBackwards(BackwardOp):
    """
    Backwards Operation for Matrix Addition A+B ( (i,j) + (i,j) -> (i,j) )
    """

    def __init__(self, next_fns: List[BackwardOp], a: Tensor, b: Tensor):
        """
        next_fns has structure
        [
            0: a backwards
            1: b backwards
        ]
        """
        super().__init__(next_fns)
        self._a_shape = a.shape
        self._b_shape = b.shape

    def compose_grads(self, J = None):
        a_grad = Tensor(J, name="Add_A_grad")
        for dim, dim_size in enumerate(self._a_shape): #broadcasting :(
            if dim_size == 1 and a_grad.shape[dim] != 1:
                a_grad = a_grad.sum(dim, keepdims=True)

        b_grad = Tensor(J, name="Add_B_grad")
        for dim, dim_size in enumerate(self._b_shape): #broadcasting :(
            if dim_size == 1 and b_grad.shape[dim] != 1:
                b_grad = b_grad.sum(dim, keepdims=True)

        self._a_shape = None
        self._b_shape = None

        return [a_grad, b_grad]


class ScalarProdBackwards(BackwardOp):
    """
    Backwards Operation for Hadamard Product a*B ( (,) * (i,j) -> (i,j) )
    """

    def __init__(self, next_fns: List[BackwardOp], a: Tensor, b: Tensor):
        """
        next_fns has structure
        [
            0: a backwards
            1: b backwards
        ]
        """
        super().__init__(next_fns)
        self._a = a
        self._b = b

    def compose_grads(self, J = None):
        a_grad = Tensor(np.sum(J * self._b), name="ScalarProd_A_grad")
        b_grad = Tensor(self._a * J, name="ScalarProd_B_grad")

        self._a = None
        self._b = None

        return [a_grad, b_grad]


class ProdBackwards(BackwardOp):
    """
    Backwards Operation for Hadamard Product A*B ( (i,j) * (i,j) -> (i,j) )
    """

    def __init__(self, next_fns: List[BackwardOp], a: Tensor, b: Tensor):
        """
        next_fns has structure
        [
            0: a backwards
            1: b backwards
        ]
        """
        super().__init__(next_fns)
        self._a = a
        self._b = b

    def compose_grads(self, J = None):
        a_grad = Tensor(J * self._b, name="Prod_A_grad")
        b_grad = Tensor(self._a * J, name="Prod_B_grad")

        self._a = None
        self._b = None

        return [a_grad, b_grad]


class MMBackwards(BackwardOp):
    """
    Backwards Operation for Matrix Multiplication A@B ( (i,j) @ (j,k) -> (i,k) )
    """

    def __init__(self, next_fns: List[BackwardOp], a: Tensor, b: Tensor):
        """
        next_fns has structure
        [
            0: a backwards
            1: b backwards
        ]
        """
        super().__init__(next_fns)
        self._a = a
        self._b = b

    def compose_grads(self, J = None):
        a_grad = self.left_compose(Tensor(self._b.T, name="MM_A_grad"), J)
        b_grad = self.right_compose(Tensor(self._a.T, name="MM_B_grad"), J)

        self._a = None
        self._b = None

        return [a_grad, b_grad]


class AddMMBackwards(BackwardOp):
    """
    Backwards Operation for Fused Addition + Matrix Multiplication A@B + C ( (i,j) @ (j,k) + (i,k) -> (i,k) )
    """

    def __init__(self, next_fns: List[BackwardOp], a: Tensor, b: Tensor, c: Tensor):
        """
        next_fns has structure
        [
            0: a backwards
            1: b backwards
            2: c backwards
        ]
        """
        super().__init__(next_fns)
        self._a = a
        self._b = b
        self._c_shape = c.shape

    def compose_grads(self, J = None):
        a_grad = self.left_compose(Tensor(self._b.T, name="AddMM_A_grad"), J)
        b_grad = self.right_compose(Tensor(self._a.T, name="AddMM_B_grad"), J)
        
        c_grad = Tensor(J, name="AddMM_C_grad")
        for dim, dim_size in enumerate(self._c_shape): #broadcasting :(
            if dim_size == 1 and c_grad.shape[dim] != 1:
                c_grad = c_grad.sum(dim, keepdims=True)

        self._a = None
        self._b = None
        self._c_shape = None

        return [a_grad, b_grad, c_grad]
