"""
Main Training Script
Entry point for training neural networks with command-line arguments
"""

import argparse
import numpy as np
from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data
import pickle
import wandb

def parse_arguments():
    """
    Parse command-line arguments.
    
    TODO: Implement argparse with the following arguments:
    - dataset: 'mnist' or 'fashion_mnist'
    - epochs: Number of training epochs
    - batch_size: Mini-batch size
    - learning_rate: Learning rate for optimizer
    - optimizer: 'sgd', 'momentum', 'nag', 'rmsprop', 'adam', 'nadam'
    - hidden_layers: List of hidden layer sizes
    - num_neurons: Number of neurons in hidden layers
    - activation: Activation function ('relu', 'sigmoid', 'tanh')
    - loss: Loss function ('cross_entropy', 'mse')
    - weight_init: Weight initialization method
    - wandb_project: W&B project name
    - model_save_path: Path to save trained model (do not give absolute path, rather provide relative path)
    """
    #Implementation of argparse with the listed arguments
    parser = argparse.ArgumentParser(description='Train a neural network')
    parser.add_argument(
    "--dataset",
    type=str,
    default="mnist",
    choices=["mnist", "fashion_mnist"],
    help="Dataset to use"
)
    parser.add_argument(
    "--input_size",
    type=int,
    default=784,
    help="Input size (28x28 images flattened)"
)
    parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="Number of training epochs"
)
    parser.add_argument(
    "--batch_size",
    type=int,
    default=64,
    help="Mini-batch size"
)
    parser.add_argument(
    "--learning_rate",
    type=float,
    default=0.001,
    help="The learning rate for optimizer"
)
    parser.add_argument(
    "--optimizer",
    type=str,
    default="sgd",
    choices=["sgd", "momentum", "nag", "rmsprop", "adam", "nadam"],
    help="Optimizer type"
)
    parser.add_argument(
    "--hidden_layers",
    type=int,
    default=2,
    help="Number of hidden layers"
)
    parser.add_argument(
    "--num_neurons",
    type=int,
    default=128,
    help="Number of neurons in each hidden layer"
)
    parser.add_argument(
    "--hidden_sizes",
    type=int,
    nargs="+",
    default="128" "128",
    help="Hidden layer sizes"
)
    parser.add_argument(
    "--output_size",
    type=int,
    default=10,
    help="Number of output classes"
)
    parser.add_argument(
    "--activation",
    type=str,
    default="relu",
    choices=["relu", "sigmoid", "tanh"],
    help="Activation function"
)
    parser.add_argument(
    "--loss",
    type=str,
    default="cross_entropy",
    choices=["cross_entropy", "mse"],
    help="Loss function"
)
    parser.add_argument(
    "--weight_init",
    type=str,
    default="xavier",
    help="Weight initialization method"
)
    parser.add_argument(
    "--wandb_project",
    type=str,
    default="DA6401_assignment",
    help="Weights & Biases project name"
)
    parser.add_argument(
    "--model_save_path",
    type=str,
    default="models/model.pkl",
    help="Path to save trained model"
)
    args = parser.parse_args()

    return args


def main():
    """
    Main training function.
    """
    args = parse_arguments()
    wandb.init(
        project=args.wandb_project,
        config=vars(args)
    )
    print("Loading dataset...")
    X_train, y_train, X_test, y_test = load_data(args.dataset)
    print("Initializing neural network...")

    model = NeuralNetwork(args)
    print("Starting training...")
    model.train(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size
    )

    print("Evaluating model...")
    accuracy = model.evaluate(X_test, y_test)

    print("Test Accuracy:", accuracy)
    wandb.log({"test_accuracy": accuracy})
    print("Saving model...")

    best_weights = model.get_weights()
    np.save("best_model.npy", best_weights)
    print("Model saved as best_model.npy")
    print("Training complete!")


if __name__ == '__main__':
    main()
