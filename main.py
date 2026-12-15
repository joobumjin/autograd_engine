from types import SimpleNamespace
from autograd.activations import ReLU, LeakyReLU, Softmax
from autograd.layers import Linear
from autograd.losses import CategoricalCrossEntropy, MeanSquaredError
from autograd.metrics import CategoricalAccuracy
from autograd.onehot import OneHotEncoder
from autograd.optimizers import Adam
from preprocess import load_and_preprocess_data
from visualize import visualize_predictions
import numpy as np
import wandb

from utils import mem
from autograd.model import Sequential
from autograd.core import Tensor

def get_model() -> Sequential:
    model = Sequential(
        Linear(784, 64, initializer="kaiming"),
        LeakyReLU(),
        Linear(64, 10, initializer="kaiming"),
        Softmax(),
    )

    return model

def get_optimizer(model):
    """
    Create optimizer with model's trainable parameters.
    
    :param model: The model whose parameters will be optimized
    :return: Adam optimizer initialized with model parameters
    """
    return Adam(model.trainable_variables, learning_rate=0.01)

def get_loss_fn():
    return CategoricalCrossEntropy()

def get_acc_fn():
    return CategoricalAccuracy()


if __name__ == '__main__':
    ### Use this area to test your implementation!
    Tensor.debug_print = True
    trackMem = True
    if trackMem:
        import tracemalloc
        tracemalloc.start()
    
    # config = {"Opt": "Adam",
    #           "lr": 0.01,
    #           "Loss": "CCE",
    #           "# Layers": 2,
    #           "Batch Size": 512}
    # run = wandb.init(entity="brown-university-deep-learning", project=f"BERAS", name=f"Beras Test", config=config)
    run = None

    # 1. Create a SequentialModel
    model = get_model()

    # 2. Compile the model (optimizer now requires model parameters)
    model.compile(
        optimizer=get_optimizer(model),  # Pass model to get_optimizer
        loss_fn=get_loss_fn(),
        acc_fn=get_acc_fn(),
    )
    
    # 3. Load and preprocess the data
    train_inputs, train_labels, test_inputs, test_labels = load_and_preprocess_data()
    ohe = OneHotEncoder()
    concat_labels = np.unique(np.concatenate([train_labels, test_labels], axis=-1))
    ohe.fit(concat_labels)
    
    for _ in range(5):
        # 4. Train the model
        model.fit(train_inputs, ohe(train_labels), epochs=1, batch_size=512, wandb_run=run)

        # 5. Evaluate the model
        metrics, predictions = model.evaluate(test_inputs, ohe(test_labels), batch_size=512, wandb_run=run)
    
    # 6. save the predictions using np.save
    # np.save('predictions_.npy', predictions)
    
    # visualize_predictions(model, train_inputs, train_labels)

    if run is not None: run.finish()

    if trackMem:
        snapshot = tracemalloc.take_snapshot()
        mem.display_top(snapshot, limit=10)
