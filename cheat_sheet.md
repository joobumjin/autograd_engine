# AutoGrad Explanation

This is the handy-dandy AutoGrad `core.py` cheat sheet that will help explain the code in AutoGrad. 

## **Core Class Hierarchy**

First, we have the breakdown of our core classes in AutoGrad and how they connect with one another. The file `core.py` defines the `Callable`, `Weighted`, and `Diffable` parent classes which serve as the building blocks for all of AutoGrad.

The next section will explain these classes more in-depth, but it is important to understand how they relate to understand which attributes and functions you have access to.
```
        Callable           Weighted
        (can call)      (has weights)
            │               │
            └───────┬───────┘
                    │
                 Diffable
     (callable + weighted + gradients)
                    │
        ┌───────────┼───────────┐
        │           │           │
     Dense      Activation    Loss
   (layers)   (ReLU, Sigmoid) (MSE, CCE)
```


## **Core Classes Explained**

You'll notice, many of these preliminary constructs are simply wrappers around basic concepts that exist in TensorFlow.

### **Tensor**: Our Enhanced NumPy Array

*What it is:* Our version of a PyTorch tensor, which is a numpy array with gradient tracking capabilities
```python
my_tensor = Tensor([[1, 2], [3, 4]])
my_tensor.requires_grad = True
```

**Key Properties:**
- `.requires_grad` - Boolean flag indicating if gradients should be computed for this tensor
- `.grad` - Stores the gradient of the loss with respect to this tensor (populated by `.backward()`)
- `.backward()` - Method to trigger backpropagation from this tensor

### **Variable**: Our *Special* Tensor for Weights

*What it is:* A Tensor specifically for model parameters (weights, biases)

```python
weights = Variable(np.random.normal(size=(10, 5)))
weights.assign(new_values)
```

**Key Methods:**
- `.assign(value)` - Update the variable's values in-place

### **Callable**: "Something you can call like a function"

You implemented this in Assignment 1 (I told you it would come back)
```python
# Abstract base class - defines the contract:
# "If you inherit from me, you must implement forward()"

def __call__(self, *args):  
    # Makes obj() work like obj.forward() (THIS IS WRITTEN FOR YOU)
    return self.forward(*args)

@abstractmethod
def forward(self, *args):   # YOU WILL implement this in child classes
    pass
```

### **Weighted**: "Something that has learnable parameters"
```python
# Abstract base class - defines the contract:
# "If you inherit from me, you must have weights property"

@property
@abstractmethod
def weights(self) -> list[Tensor]:  # YOU implement this
    pass

# Provides useful utilities:
.trainable_variables    # Only parameters with requires_grad=True
.non_trainable_variables # Only parameters with requires_grad=False
.trainable = True/False  # Set all parameters' requires_grad status
```

### **Diffable** - "The Heart of the Framework"
This is where the magic happens! This is the class that brings everything together and makes it work with backpropagation. Think of Diffable as the **gradient computation engine** that:

1. **Tracks inputs and outputs during forward pass**
2. **Knows how to compute its own local gradients**
3. **Can compose gradients using the chain rule via `.backward()`**


## **How Backward Propagation Works**

Backward propagation is the heart of deep learning training. It computes gradients of the loss with respect to all parameters by recursively applying the chain rule. Let's look at the following diagram to understand the algorithm:

### Gradients

![image](https://hackmd.io/_uploads/Sy6wvfGogl.png)

The diagram illustrates both the forward and backward passes, where each node represent a layer in our network. During the forward pass, data flows from left to right through the operation. During the backward pass, gradients flow from right to left, shown by the blue arrows.

Therefore, we can assume that this node represents our dense layer (just for example sake). This shows a single operation where inputs `W` and `x` are combined (via the * operation) to produce output `z`, representing one step in the forward pass of a neural network. `s` is the final output of the entire network (likely the loss during training).

### **The Forward Pass**

In the forward pass, inputs `x` and parameters `W` flow into a computation that produces `z`. Each `Diffable` layer stores its inputs and outputs so it can compute gradients during the backward pass.


```python
# Forward pass - layers automatically track inputs and outputs
x = layer1(inputs)              # layer1 stores inputs and x
y = layer2(x)                   # layer2 stores x and y  
loss = loss_fn(y, targets)      # loss_fn stores y and loss
```

### **The Backward Pass**

When you call `loss.backward()`, it triggers recursive backpropagation through the computational graph. In the diagram above, you can see three types of gradients: **upstream**, **downstream**, and **local** gradients. 

- The **upstream gradient** `(∂s/∂z)` represents the **cumulative gradient**, *excluding this layer's*, flowing into this operation from later layers in the network (closer to the loss). Remember, in backpropagation we go **backwards** so we traverse the computation graph from later layers back to the input.
    -  This gradient tells us how the final loss `s` changes with respect to this operation/layer's **output** `z`.
- The **downstream gradients** `(∂s/∂W)` and `(∂s/∂x)` represent the **cumulative gradients**, *including this layer's*, flowing out of this operation to earlier layers (closer to the input)
    - This gradient tells us how the final loss `s` changes with respect to this operation/layer's **inputs** `x` and `W` (since the computation graph sees both `x` and `W` as inputs to function `f(x, W) = x @ W + b`) 
        - The downstream gradient is computed by chaining the upstream gradient, `(∂s/∂z)`, with the local gradients `(∂z/∂W)` and `(∂z/∂x)` to obtain the local effects on the final loss, `s`
- The **local gradients** `(∂z/∂W)` and `(∂z/∂x)` capture how this specific operation/layer's output changes with respect to its inputs. Specifically, the local impact of changes in this operation's inputs, `x` and `W` in our case, affect this operation's output, `z`.
    - These depend only on the operation itself, not on the broader network.

This process repeats for every operation in the network. Each layer receives upstream gradients from later layers, computes its local gradients, and produces downstream gradients for earlier layers. 

**The `BackwardOp.backprop()` method you'll implement orchestrates this process:**


##  Understanding the Compose Functions

These functions are the **most confusing part** but also the **most important**. Let me break them down with concrete examples.

These two methods live on every `BackwardOp` (you already have access to them):
- `compose_input_gradient(J)`
- `compose_weight_gradient(J)`

They apply the chain rule by combining the incoming upstream gradient(s), `J`, with the layer’s local Jacobians (which the layer provides via its own `input_grads()` and `weight_grads()`).

### Connecting Local and Cumulative Gradients

Each layer exposes local Jacobians via `input_grads()` and `w_grads()`. These are answering our question of: “How does this  output of the layer change if I wiggle this input or weight, holding everything else fixed?”

However, this is the key bit, alone those local Jacobians are **not the gradients you want**. Backprop needs cumulative gradients that include what has happened after this layer. That’s *exactly* what the compose functions produce for you.

#### Upstream vs. Downstream

When backprop reaches a layer’s output, it brings an upstream gradient `J` with shape `(B, M)`
- This is $\frac{\partial s}{\partial \text{output}}$ from later ops (the change in the final output with respect to the current layer's output)
- The layer must turn that into downstream gradients for its inputs and weights

Now, for each of the functions:
- `compose_input_gradient(J)` takes `J` and the local input Jacobians $\frac{\partial \text{output}}{\partial x_i}$ (the change in the layer's output with respect to the input $x_i$) and applies the chain rule per sample
    - It returns one tensor per input $x_i$, each shaped like the input $(B, d_i)$ which are the new upstream gradients for the previous layers (later in backprop)
    - **NOTE:** In our case, we likely will only ever have one input at each layer, but we are generalizing here where in some cases, such as input optimization, the model may take in multiple inputs at each layer

- `compose_weight_gradient(J)`: This function takes in `J`, the upstream gradient, and a `w_grads()` to get the local weight gradients. The computation then loops over it chains the local gradient with the upstream gradient to compute $\frac{\partial \text{output}}{\partial w_k}$. **Ask yourself, what does this gradient represent and how to use it.**
    - Internally, the function takes the mean of the gradients over the batches to yield a single gradient value per parameter.


### **Why the Difference?**
- **Input gradients:** Each sample gets its own gradient for the next layer, so we do not average across the batch
- **Weight gradients:** Summed across batch since weights are shared across all samples





