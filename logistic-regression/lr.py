import numpy as np
import argparse
import matplotlib.pyplot as plt


def sigmoid(x : np.ndarray):
    """
    Implementation of the sigmoid function.

    Parameters:
        x (str): Input np.ndarray.

    Returns:
        An np.ndarray after applying the sigmoid function element-wise to the
        input.
    """
    e = np.exp(x)
    return e / (1 + e)

# calculate the gradient of objective function of binary logistic regression
def gradient(
    theta : np.ndarray, # shape (D+1,) where D is feature dim
    attr : np.ndarray, # shape (1, D+1) where N is num of examples
    label : int # shape (1,)
) -> np.ndarray:
    
    predicted = sigmoid(np.dot(attr, theta))
    return attr.T * (predicted - label)


def train(
    theta : np.ndarray, # shape (D+1,) where D is feature dim
    attr : np.ndarray,     # shape (N, D+1) where N is num of examples
    label : np.ndarray,     # shape (N,)
    num_epoch : int, 
    learning_rate : float
) -> None:
    # get the number of data points in attr
    N = attr.shape[0]
    # loop through the number of epochs
    for epoch in range(num_epoch):
        # for each epoch, go through every single data point
        for i in range(N):
            # get the ith data point
            attr_i = attr[i]
            label_i = label[i]
            # calculate the gradient of the objective function
            grad = gradient(theta, attr_i, label_i)
            # update theta
            theta -= learning_rate * grad

def predict(
    theta : np.ndarray,
    attr : np.ndarray
) -> np.ndarray:
    # initialize an empty np array that will hold int values of 0 or 1
    # the length of the array should be the number of rows in attr
    label_pred = np.zeros(attr.shape[0])
    # calculate the predicted probability of each example in attr
    predicted = sigmoid(np.matmul(attr, theta))
    # loop through the predicted probability
    for i in range(len(predicted)):
        # if the predicted probability is greater than 0.5, set the value in
        # label_pred to 1
        if predicted[i] > 0.5:
            label_pred[i] = 1
    return label_pred


def compute_error(
    label_pred : np.ndarray, 
    label : np.ndarray
) -> float:
    # initialize the error as 0
    error = 0
    label_pred_len = len(label_pred)
    # loop through the predicted label and the actual label
    for i in range(label_pred_len):
        # if predicted label is not equal to actual label, increment
        # the error by 1
        if label_pred[i] != label[i]:
            error += 1
    # divide the error by the number of examples
    error = error / len(label_pred)
    return error


# load the tsv file and return the label and feature index
def load_data(path):
    data = np.loadtxt(path, delimiter='\t')
    label = data[:, 0]
    attr = data[:, 1:]
    return label, attr

# define the average negative log-likelihood of binary logistic regression
def avg_log_likelihood(
    theta : np.ndarray, # shape (D+1,) where D is feature dim
    attr : np.ndarray, # shape (N, D+1) where N is num of examples
    label : np.ndarray # shape (N,)
) -> float:
    # initialize likelihood to be 0
    likelihood = 0
    N = len(label)
    for i in range(N):
        # get the ith data point
        attr_i = attr[i]
        label_i = label[i]
        # predicted probability
        predicted = sigmoid(np.dot(attr_i, theta))
        # update negative log-likelihood
        likelihood -= (label_i * np.log(predicted) + 
                        (1 - label_i) * np.log(1 - predicted))
    # divide the negative log-likelihood by the number of examples
    likelihood = likelihood / N
    return likelihood

if __name__ == '__main__':
    # This takes care of command line argument parsing for you!
    # To access a specific argument, simply access args.<argument name>.
    # For example, to get the learning rate, you can use `args.learning_rate`.
    parser = argparse.ArgumentParser()
    parser.add_argument("train_input", type=str, help='path to formatted training data')
    parser.add_argument("validation_input", type=str, help='path to formatted validation data')
    parser.add_argument("test_input", type=str, help='path to formatted test data')
    parser.add_argument("train_out", type=str, help='file to write train predictions to')
    parser.add_argument("test_out", type=str, help='file to write test predictions to')
    parser.add_argument("metrics_out", type=str, help='file to write metrics to')
    parser.add_argument("num_epoch", type=str, 
                        help='number of epochs of gradient descent to run')
    parser.add_argument("learning_rate", type=str, 
                        help='learning rate for gradient descent')

    args = parser.parse_args()

    # change the following two lines to inputs later
    learning_rate = float(args.learning_rate)
    num_epoch = int(args.num_epoch)
    metrics_out = args.metrics_out

    # TRAIN SET

    train_input = args.train_input
    train_out = args.train_out

    train_label, train_attr = load_data(train_input)
    # prepend 1 to the beginning of each row in train_attr
    train_attr = np.insert(train_attr, 0, 1, axis=1)

    # initialize theta as np array of zeros that has shape (D+1,)
    # has to plus one because prepend the bias term
    train_theta = np.zeros(train_attr.shape[1])

    # train the model
    train(train_theta, train_attr, train_label, num_epoch, learning_rate)
    # predict the label
    train_label_pred = predict(train_theta, train_attr)
    # calculate the error
    train_error = compute_error(train_label_pred, train_label)

    # write the predictions to the train_output file (txt file)
    np.savetxt(train_out, train_label_pred, fmt='%d')

################################################################################

    # TEST SET

    test_input = args.test_input
    test_out = args.test_out

    test_label, test_attr = load_data(test_input)
    # prepend 1 to the beginning of each row in test_attr
    test_attr = np.insert(test_attr, 0, 1, axis=1)

    # HERE DON'T TRAIN AGAIN, JUST USE THE train_theta FOR PREDICTION

    # predict the label
    test_label_pred = predict(train_theta, test_attr)
    # calculate the error
    test_error = compute_error(test_label_pred, test_label)

    # write the predictions to the test_output file (txt file)
    np.savetxt(test_out, test_label_pred, fmt='%d')

################################################################################

    # WRITE ERRORS

    # round train_error and test_error to 6 decimal places
    train_error = round(train_error, 6)
    test_error = round(test_error, 6)
    # write the errors to the metrics_output file (txt file)
    with open(metrics_out, 'w') as f:
        f.write('error(train): ' + f'{train_error:.6f}' + '\n')
        f.write('error(test): ' + f'{test_error:.6f}')
        f.close()


