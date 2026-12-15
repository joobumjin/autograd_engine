import numpy as np
from typing import Tuple
from autograd import Tensor
from keras.datasets import mnist


def load_and_preprocess_data() -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    '''This is where we load in and preprocess our data! We load in the data 
        for you but you'll need to flatten the images, normalize the values and 
        convert the input images from numpy arrays into tensors
    Return the preprocessed training and testing data and labels!'''
    
    #Load in the training and testing data from the MNIST dataset
    (train_inputs, train_labels), (test_inputs, test_labels) = mnist.load_data()

    train_inputs = train_inputs.reshape(-1, 784) / 255.
    test_inputs = test_inputs.reshape(-1, 784) / 255.

    train_inputs = Tensor(train_inputs)
    train_labels = Tensor(train_labels)
    test_inputs = Tensor(test_inputs)
    test_labels = Tensor(test_labels)
    return train_inputs, train_labels, test_inputs, test_labels