from abc import abstractmethod
from collections import defaultdict
from typing import Union, Dict, List, Tuple, Optional

from autograd.core import Diffable, Tensor
from autograd.losses import Loss
from autograd.metrics import Metric
import numpy as np
import wandb

def print_stats(stat_dict: Dict[str, float], batch_num: Optional[int] = None, num_batches: Optional[int] = None, epoch: Optional[int] = None, avg: bool = False) -> None:
    """
    Given a dictionary of names statistics and batch/epoch info,
    print them in an appealing manner. If avg, display stat averages.

    :param stat_dict: dictionary of metrics to display
    :param batch_num: current batch number
    :param num_batches: total number of batches
    :param epoch: current epoch number
    :param avg: whether to display averages
    """
    title_str = " - "
    if epoch is not None:
        title_str += f"Epoch {epoch+1:2}: "
    if batch_num is not None:
        title_str += f"Batch {batch_num+1:3}"
        if num_batches is not None:
            title_str += f"/{num_batches}"
    if avg:
        title_str += f"Average Stats"
    print(f"\r{title_str} : ", end="")
    op = np.mean if avg else lambda x: x
    print({k: np.round(op(v), 4) for k, v in stat_dict.items()}, end="")
    print("   ", end="" if not avg else "\n")


def update_metric_dict(super_dict: Dict[str, List[float]], sub_dict: Dict[str, float]) -> None:
    """
    Appends the average of the sub_dict metrics to the super_dict's metric list

    :param super_dict: dictionary of metrics to append to
    :param sub_dict: dictionary of metrics to average and append
    """
    for k, v in sub_dict.items():
        super_dict[k] += [np.mean(v)]


class Model(Diffable):

    def __init__(self, *args) -> None:
        """
        Initialize all trainable parameters and take layers as inputs
        """
        super().__init__()
        # Initialize all trainable parameters
        if len(args) == 1 and isinstance(args[0], list):
            self.layers = args[0]
        else:
            self.layers = list(args)

    def __call__(self, *args, **kwargs):
        """
        Override Diffable call so that we don't actually have to
        implement backwards for the model
        And instead implicitly call backwards down the model stack
        """
        return self.forward(*args, **kwargs)

    @property
    def parameters(self) -> List[Tensor]:
        """
        Return the weights of the model by iterating through the layers
        """
        params = []
        for layer in self.layers:
            params += layer.parameters
        return params

    def compile(self, optimizer, loss_fn: Loss, acc_fn: Metric) -> None:
        """
        "Compile" the model by taking in the optimizers, loss, and accuracy functions.
        
        Note: The optimizer should already be initialized with the model's parameters.
        
        Parameters
        ----------
        optimizer : autograd.Optimizer 
            optimizer instance (already initialized with parameters)
        loss_fn : autograd.Loss
        :param acc_fn: Accuracy function
        """
        self.optimizer      = optimizer
        self.compiled_loss  = loss_fn
        self.compiled_acc   = acc_fn

    def fit(self, x: Tensor, y: Union[Tensor, np.ndarray], epochs: int, batch_size: int, epoch_start: int = 0, wandb_run: Optional[wandb.Run] = None) -> Dict[str, List[float]]:
        """
        Trains the model by iterating over the input dataset and feeding input batches
        into the batch_step method with training. At the end, the metrics are returned.
        """
        agg_metrics = defaultdict(lambda: [])
        num_batches = x.shape[0] // batch_size
        for e in range(epochs):
            epoch_metrics = defaultdict(lambda: [])
            for b, b1 in enumerate(range(batch_size, x.shape[0] + 1, batch_size)):
                b0 = b1 - batch_size
                batch_metrics = self.batch_step(x[b0:b1], y[b0:b1], training=True)
                update_metric_dict(epoch_metrics, batch_metrics)
                print_stats(batch_metrics, b, num_batches, e + epoch_start)
            update_metric_dict(agg_metrics, epoch_metrics)
            print_stats(epoch_metrics, epoch=e+epoch_start, avg=True)
            if wandb_run is not None: 
                train_epoch_metrics = {f"Train {name}": np.round(np.mean(val),4) for name, val in epoch_metrics.items()}
                wandb_run.log(train_epoch_metrics)
        return agg_metrics

    def evaluate(self, x: Tensor, y: Union[Tensor, np.ndarray], batch_size: int, wandb_run: Optional[wandb.Run] = None) -> Tuple[Dict[str, float], np.ndarray]:
        """
        X is the dataset inputs, Y is the dataset labels.
        Evaluates the model by iterating over the input dataset in batches and feeding input batches
        into the batch_step method. At the end, the metrics are returned. Should be called on
        the testing set to evaluate accuracy of the model using the metrics output from the fit method.
        """
        agg_metrics = defaultdict(lambda: [])
        predictions = []
        batch_num = x.shape[0] // batch_size
        batch_num += 1 if x.shape[0] % batch_size != 0 else 0
        for b in range(batch_num):
            b0 = b*batch_size
            b1 = (b+1)*batch_size
            batch_metrics, preds = self.batch_step(x[b0:b1], y[b0:b1], training=False)
            update_metric_dict(agg_metrics, batch_metrics)
            print_stats(batch_metrics, b, batch_num)
            predictions.extend(np.argmax(preds, axis=1))

        agg_metrics = {k: np.mean(v) for k, v in agg_metrics.items()}
        print_stats(agg_metrics, avg=True)
        if wandb_run is not None: 
            val_metrics = {f"Validation {name}": val for name, val in agg_metrics.items()}
            wandb_run.log(val_metrics)
        return agg_metrics, np.reshape(predictions, (-1,))

    def _configure_backwards(self, inputs: List[Tensor], outputs: List[Tensor]):
        """Just a placeholder as a Diffable - the handle all the backwards"""
        pass
    
    def forward(self, inputs: Tensor) -> Tensor:
        """Forward pass through the model - to be implemented by subclasses"""
        pass
    
    @abstractmethod
    def batch_step(self, x: Tensor, y: Tensor, training: bool = True) -> Union[Dict[str, float], Tuple[Dict[str, float], Tensor]]:
        """
        Computes loss and accuracy for a batch. This step consists of both a forward and backward pass.
        If training=false, don't apply gradients to update the model!
        """
        raise NotImplementedError("batch_step method must be implemented in child class")


class Sequential(Model):
    def forward(self, inputs: Tensor) -> Tensor:
        """
        Forward pass in sequential model. 
        Passes input through each layer sequentially.
        """
        x = inputs
        for layer in self.layers:
            x = layer(x)
        return x

    def batch_step(self, x: Tensor, y: Tensor, training: bool = True) -> Union[Dict[str, float], Tuple[Dict[str, float], Tensor]]:
        """
        Computes loss and accuracy for a batch using PyTorch-style backprop.
        
        Training flow:
        1. Zero gradients from previous step
        2. Forward pass computes predictions
        3. Loss is computed
        4. loss.backward() triggers backpropagation (populates .grad attributes)
        5. Optimizer.step() updates parameters using their .grad values
        
        Parameters
        ----------
        x : Tensor
            input batch
        y : Tensor
            label batch
        training : bool
            whether to update weights
        
        Returns
        ----------
        metrics dict, or (metrics dict, predictions) if not training
        """
        # Convert to Tensors if needed
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if not isinstance(y, Tensor):
            y = Tensor(y)
        x.name, y.name = "Input", "Ground Truth"
           
        self.optimizer.zero_grad()
        if training:

            # Forward pass
            pred = self.forward(x)
            loss = self.compiled_loss(pred, y)

            # Backward pass - this populates .grad for all parameters
            loss.backward()
            
            # Update parameters using optimizer
            self.optimizer.step()
            self.optimizer.zero_grad()
        else:
            with Tensor.no_grad():
                pred = self.forward(x)
                loss = self.compiled_loss(pred, y)
        
        # Compute accuracy
        acc = self.compiled_acc(pred, y)
        
        if training:
            return {"loss": loss, "acc": acc}
        else:
            return {"loss": loss, "acc": acc}, pred