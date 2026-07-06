# Machine Learning From Scratch

Core machine-learning algorithms implemented **from scratch in Python/NumPy** — no scikit-learn, no
high-level ML frameworks. The goal was to really understand each algorithm by building it end to end:
the math, the training loop, and the gradients/updates by hand.

## Algorithms

| Folder | Algorithm | Highlights |
|---|---|---|
| `decision-tree/` | **Decision Tree** classifier | Recursive tree building with mutual-information / entropy splitting; label inspection utilities |
| `logistic-regression/` | **Logistic Regression** | Binary classifier trained with gradient descent; feature engineering from raw text/data |
| `neural-network/` | **Neural Network** | Fully from scratch: Linear layers, Sigmoid, Softmax + cross-entropy, manual **backpropagation**, SGD training |
| `hidden-markov-model/` | **Hidden Markov Model** | Learns transition/emission parameters; **forward–backward** algorithm for inference |
| `reinforcement-learning/` | **Q-Learning** | Value-function RL with linear approximation on MountainCar / GridWorld |

## What "from scratch" means here

- **Neural network** — the forward pass, loss, and full backprop (gradients for softmax-cross-entropy,
  sigmoid, and linear layers) are all implemented by hand and trained with stochastic gradient descent.
- **Decision tree** — recursive splitting on the feature that maximizes information gain, implemented
  directly (no library tree).
- **HMM** — the forward and backward passes are implemented explicitly for probabilistic inference.
- **Q-learning** — temporal-difference updates with a linear function approximator.

## Tech Stack

Python · NumPy

## Notes

Each script is a standalone command-line program (see the `argparse` block at the bottom of each file
for the expected arguments and data format). Course-provided datasets are not included; each algorithm
expects standard CSV-formatted train/test splits. The Q-learning script targets a standard
MountainCar/GridWorld environment interface.
