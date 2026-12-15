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
        obj.requires_grad = True        ## By default, we'll want to compute gradient for new tensors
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

    @abstractmethod
    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        """Configure the backwards gradient hooks onto tensors"""
        pass

class BackwardOp(ABC):

    def __init__(self, next_fns: List[List[BackwardOp]]):
        """
        Parameters
        ----------
        next_fns : List[List[BackwardOp]
            The list of input and weight backwards computation function objects
            which will manage the backpropagation
            [input backward ops]
            [param backward ops]
        """
        self.inp_next_fns, self.w_next_fns = next_fns

    def compose_input_gradient(self, input_grad: Tensor, J: Optional[Tensor]) -> Tensor:
        """
        Compose the inputted cumulative jacobian with the input given input gradient.

        Requires `input_gradients` to provide either batched or overall jacobian.
        Assumes input/cumulative jacobians are matrix multiplied

        Note: This and compose_to_weight are generalized to handle a wide array of architectures
                so it handles a lot of edge cases that you may not need to worry about for this
                assignment. That being said, it's very close to how this really works in Tensorflow 

        Parameters
        ----------
        input_grad : Tensor
            The current input gradient to be composed with the Jacobian
        J : Optional[Tensor]
            The upstream Jacobian to do composition with (None if there is no upstream)
        """
        # If J is None, then we have no upstream gradient to compose with
        #  so we just return the input gradients
        if J is None:
            return Tensor(input_grad, name="Loss")
        
        batched_grad = len(input_grad.shape) == 3

        if batched_grad:
            try:
                j_wrt_lay_inp = Tensor(np.einsum('bo,bio->bi', J, input_grad))
            except ValueError as e:
                raise ValueError(
                    f"Error occured trying to perform `g_b @ j[b]` with {input_grad.shape[1:]} and {J.shape[1:]}:\n{e}"
                )
        else:
            try:
                j_wrt_lay_inp = J @ input_grad.T #(batch, out) @ (in, out).T
            except ValueError as e:
                raise ValueError(
                    f"Error occured trying to perform `J @ g` with {J.shape} and {input_grad.shape}:\n{e}"
                )
            
        # return composed jacobian
        j_wrt_lay_inp.name = f"J_{input_grad.name}"
        return j_wrt_lay_inp

    def compose_weight_gradient(self, w_grad: Tensor, J: Optional[Tensor]) -> Tensor:
        """
        Compose the inputted cumulative jacobian with the weight jacobian for the layer.
        Implemented with batch-level vectorization.

        Requires `weight_gradients` to provide either batched or overall jacobian.
        Assumes weight/cumulative jacobians are element-wise multiplied (w/ broadcasting)
        and the resulting per-batch statistics are averaged together for avg per-param gradient.

        Parameters
        ----------
        w_grad : Tensor
            The current input gradient to be composed with the Jacobian
            Shape (batch, n)
        J : Optional[Tensor]
            The upstream Jacobian to do composition with (None if there is no upstream)
        """
        # Returns weights gradients if no apriori cumulative jacobians are provided.
        if J is None:
            return w_grad

        try:
            ## this is a short cut that is equivalent to standard matmul composition
            ## when using shortcut linear layer gradient = x -> see note in layers for more details

            ## the weird jacobian transposes here are a consequence of x@w instead of w@x or x@w.T
            j_wrt_lay_w = (J.T @ w_grad).T
        except ValueError as e:
            raise ValueError(
                f"Error occured trying to perform `j.T @ g` with {J.T.shape} and {w_grad.shape}:\n{e}"
            )

        j_wrt_lay_w.name = f"J_{w_grad.name}"
        ## return composed weight gradient
        return j_wrt_lay_w

    @abstractmethod
    def input_grads(self) -> List[Tensor]:
        """
        Abstract method to be implemented in child classes.
        Returns a list of gradients, one for each input in the input next_fns
        """
        pass

    @abstractmethod
    def weight_grads(self) -> List[Tensor]:
        """
        Abstract method to be implemented in child classes.
        Returns a list of gradients, one for each weight in the param next_fns
        """
        pass

    def backprop(self, J: Optional[Tensor] = None):
        """
        Effectively, do all the backpropagation for the forward operation (layer)
        linked to this BackwardOp, and send it back down the chain

        Gets and composes all the input and weight grads, and then sends them back

        Parameters
        ----------
        J : Optional[Tensor]
            The upstream Jacobian matrix.
        """
        for next_fns, get_grads, compose_fn in zip(
            [self.inp_next_fns, self.w_next_fns], 
            [self.input_grads, self.weight_grads], 
            [self.compose_input_gradient, self.compose_weight_gradient] 
        ):
            for b_fn, grad in zip(next_fns, get_grads()):
                if b_fn is None: continue
                comp = compose_fn(grad, J)

                if Tensor.debug_print: print(f"{self.__class__.__name__} passing a {comp.name} to {b_fn}")
                b_fn.backprop(comp)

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