"""
Inference Script
Evaluate trained models on test sets
"""

import argparse
import argparse
import numpy as np
from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def parse_arguments():
    """
    Parse command-line arguments for inference.
    
    TODO: Implement argparse with:
    - model_path: Path to saved model weights(do not give absolute path, rather provide relative path)
    - dataset: Dataset to evaluate on
    - batch_size: Batch size for inference
    - hidden_layers: List of hidden layer sizes
    - num_neurons: Number of neurons in hidden layers
    - activation: Activation function ('relu', 'sigmoid', 'tanh')
    """
    parser = argparse.ArgumentParser(description='Run inference on test set')
    parser.add_argument(
        "--model_path",
        type=str,
        default="best_model.npy",
        help="Path to saved model weights"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=["mnist", "fashion_mnist"],
        help="Dataset to evaluate on"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for inference"
    )

    parser.add_argument(
        "--hidden_sizes",
        type=int,
        nargs="+",
        default=[128, 128],
        help="List of hidden layer sizes"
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
        "--optimizer",
        type=str,
        default="sgd",
        help="Optimizer (required for model initialization)"
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001,
        help="Learning rate (required for model initialization)"
    )
    parser.add_argument(
    "--hidden_layers",
    type=int,
    default=4,
    help="Number of hidden layers"
    )

    parser.add_argument(
    "--num_neurons",
    type=int,
    default=64,
    help="Number of neurons in hidden layers"
    )
    return parser.parse_args()
    


def load_model(model_path):
    """
    Load trained model from disk.
    """
    data = np.load(model_path, allow_pickle=True).item()
    return data


def evaluate_model(model, X_test, y_test): 
    """
    Evaluate model on test data.
        
    TODO: Return Dictionary - logits, loss, accuracy, f1, precision, recall
    """
    logits = model.forward(X_test.T)

    predictions = np.argmax(logits, axis=0)
    labels = np.argmax(y_test.T, axis=0)

    num_images = 10

    plt.figure(figsize=(12,5))

    for i in range(num_images):

        plt.subplot(2,5,i+1)

        image = X_test[i].reshape(28,28)

        pred = predictions[i]
        true = labels[i]

        plt.imshow(image, cmap="gray")
        plt.title(f"P:{pred} T:{true}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("sample_predictions.png")
    plt.show()

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="macro")
    recall = recall_score(labels, predictions, average="macro")
    f1 = f1_score(labels, predictions, average="macro")

    results = {
        "logits": logits,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    return results


def main():
    """
    Main inference function.

    TODO: Must return Dictionary - logits, loss, accuracy, f1, precision, recall
    """
    args = parse_arguments()
    print("Loading dataset...")
    X_train, y_train, X_test, y_test = load_data(args.dataset)

    print("Loading model...")
    model = NeuralNetwork(args)

    weights = load_model(args.model_path)
    model.set_weights(weights)

    print("Evaluating model...")
    results = evaluate_model(model, X_test, y_test)

    print("Accuracy:", results["accuracy"])
    print("Precision:", results["precision"])
    print("Recall:", results["recall"])
    print("F1 Score:", results["f1"])

    
    print("Evaluation complete!")


if __name__ == '__main__':
    main()
