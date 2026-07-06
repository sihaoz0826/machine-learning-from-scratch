import argparse
import numpy as np

def get_inputs():
    """
    Collects all the inputs from the command line and returns the data. To use this function:

        validation_data, words_to_indices, tags_to_indices, hmminit, hmmemit, hmmtrans, predicted_file, metric_file = parse_args()

    Where above the arguments have the following types:

        validation_data --> A list of validation examples, where each element is a list:
            validation_data[i] = [(word1, tag1), (word2, tag2), (word3, tag3), ...]
        
        words_to_indices --> A dictionary mapping words to indices

        tags_to_indices --> A dictionary mapping tags to indices

        hmminit --> A np.ndarray matrix representing the initial probabilities

        hmmemit --> A np.ndarray matrix representing the emission probabilities

        hmmtrans --> A np.ndarray matrix representing the transition probabilities

        predicted_file --> A file path (string) to which you should write your predictions

        metric_file --> A file path (string) to which you should write your metrics
    """

    parser = argparse.ArgumentParser()
    
    parser.add_argument("validation_data", type=str)
    parser.add_argument("index_to_word", type=str)
    parser.add_argument("index_to_tag", type=str)
    parser.add_argument("hmminit", type=str)
    parser.add_argument("hmmemit", type=str)
    parser.add_argument("hmmtrans", type=str)
    parser.add_argument("predicted_file", type=str)
    parser.add_argument("metric_file", type=str)

    args = parser.parse_args()

    validation_data = list()
    with open(args.validation_data, "r") as f:
        examples = f.read().strip().split("\n\n")
        for example in examples:
            xi = [pair.split("\t") for pair in example.split("\n")]
            validation_data.append(xi)
    
    with open(args.index_to_word, "r") as g:
        words_to_indices = {w: i for i, w in enumerate(g.read().strip().split("\n"))}
    
    with open(args.index_to_tag, "r") as h:
        tags_to_indices = {t: i for i, t in enumerate(h.read().strip().split("\n"))}
    
    hmminit = np.loadtxt(args.hmminit, dtype=float, delimiter=" ")
    hmmemit = np.loadtxt(args.hmmemit, dtype=float, delimiter=" ")
    hmmtrans = np.loadtxt(args.hmmtrans, dtype=float, delimiter=" ")

    return validation_data, words_to_indices, tags_to_indices, hmminit, hmmemit, hmmtrans, args.predicted_file, args.metric_file

# You should implement a logsumexp function that takes in either a vector or matrix
# and performs the log-sum-exp trick on the vector, or on the rows of the matrix.
def logsumexp(x):
    # x is a vector
    if x.ndim == 1:
        c = np.max(x)
        return c + np.log(np.sum(np.exp(x - c)))
    # x is a matrix
    else:
        c = np.max(x, axis=1, keepdims=True)
        return c + np.log(np.sum(np.exp(x - c), axis=1, keepdims=True))



def forwardbackward(seq, loginit, logtrans, logemit, words_to_indices, tags_to_indices):
    """
    Your implementation of the forward-backward algorithm.

        seq is an input sequence, a list of words (represented as strings)

        loginit is a np.ndarray matrix containing the log of the initial matrix

        logtrans is a np.ndarray matrix containing the log of the transition matrix

        logemit is a np.ndarray matrix containing the log of the emission matrix

        words_to_indices --> A dictionary mapping words to indices

        tags_to_indices --> A dictionary mapping tags to indices

    You should compute the log-alpha and log-beta values and predict the tags for this sequence.
    """
    L = len(seq)
    M = len(loginit)

    # Initialize log_alpha and fill it in - feel free to use words_to_indices to index the specific word
    # initialize a matrix of zeros that have dimensions (L, M)
    log_alpha = np.zeros((L, M))
    # fill the first row (alpha_1) 
    log_alpha[0] = loginit + logemit[:, words_to_indices[seq[0][0]]]
    # fill the rest of the rows by using the recurrence relation
    for t in range(1, L):
        # calculate the log_alpha value for each row

        # B.T (regular multiply) alpha(t-1) -> use logsumexp
        # B.T (regular multiply) alpha(t-1) = logsumexp(logtrans.T + log_alpha[t-1])

        # B.T (regular multiply) alpha(t-1) = temp
        # A(t) (element wise multiply) temp -> just add the log values
        # res = logemit[:,t] + temp
        log_alpha[t] = logemit[:, words_to_indices[seq[t][0]]]+ logsumexp(logtrans.T + log_alpha[t-1]).flatten()
    
    # print first 10 rows of log_alpha
    #print(log_alpha[:10])

    # Initialize log_beta and fill it in - feel free to use words_to_indices to index the specific word
    # initialize a matrix of ones that have dimensions (L, M)
    log_beta = np.ones((L, M))
    # we dont need to fill the last row (beta_L-1) because it is already filled with ones
    # fill the rest of the rows by using the recurrence relation
    for t in range(L-2, -1, -1):
        # calculate the log_beta value for each row

        # A and beta(t+1) element wise multiplication -> just add the log values
        # A (element wise multiply) beta(t+1) = log(A) + log(beta(t+1))

        # A (element wise multiply) beta(t+1) = temp
        # B (regular multiply) temp -> use logsumexp
        # res = logsumexp(logtrans + temp)

        # res is the final result
        # set beta(t) to the result
        # flatten at the end to make sure (2,)
        log_beta[t] = logsumexp(logtrans + (logemit[:, words_to_indices[seq[t+1][0]]] + log_beta[t+1])).flatten()

    
    # print first 10 rows of log_beta
    #print(log_beta[:10])
    

    # Compute the log-probability of the sequence
    log_prob_seq = logsumexp(log_alpha[L-1])
    #print(log_prob_seq)

    # Compute the predicted tags for the sequence - tags_to_indices can be used to index to the required tag
    # initialize a list to store the predicted tags
    predicted_tags = []
    # loop through all the time steps
    for t in range(L):
        # for each time step, we want alpha(t) * beta(t) / P(X)
        # convert that into log space
        # the equation will be log(alpha(t)) + log(beta(t)) - log(P(X))

        # for each time step, we want alpha and beta of the specific tags
        # the number of tags is number of columns in alpha and beta
        num_tags = log_alpha.shape[1]
        # initialize a np list to store the probabilities of the tags
        log_prob_t = []
        # loop through all the tags
        for tag in range(num_tags):
            # calculate the probability of the specific tag
            log_prob_t.append(log_alpha[t][tag] + log_beta[t][tag] - log_prob_seq)
        # find the index of the tag with the highest probability
        tag_index = np.argmax(log_prob_t)
        # get the tag from tags_to_indices
        predicted_tag = list(tags_to_indices.keys())[tag_index]
        # add the predicted tag to the list
        predicted_tags.append(predicted_tag)

    # Return the predicted tags and the log-probability
    return predicted_tags, log_prob_seq
    

    
    
if __name__ == "__main__":
    # Get the input data
    validation, words2idx, tags2idx, hmminit, hmmemit, hmmtrans, predicted_file, metric_file = get_inputs()

    # take the logs of hmminit, hmmemit, and hmmtrans
    log_init = np.log(hmminit)
    log_emit = np.log(hmmemit)
    log_trans = np.log(hmmtrans)


    # For each sequence, run forward_backward to get the predicted tags and 
    # the log-probability of that sequence.
    
    # initailize the list to store the predicted tags
    predicted_tags_all = []
    # initialize the list to store the log-probability of each sequence
    log_prob_all = []
    # loop through all the sequences
    for seq in validation:
        predicted_tags, log_prob = forwardbackward(seq, log_init, log_trans, log_emit, words2idx, tags2idx)
        # add the predicted tags to the list
        predicted_tags_all.append(predicted_tags)
        # add the log-probability to the list
        log_prob_all.append(log_prob)


    # Compute the average log-likelihood and the accuracy. The average log-likelihood 
    # is just the average of the log-likelihood over all sequences. The accuracy is 
    # the total number of correct tags across all sequences divided by the total number 
    # of tags across all sequences.
    
    # average log likelihood
    avg_log_likelihood = np.mean(log_prob_all)
    # total number of correct tags
    total_correct_tags = 0
    # total number of tags
    total_tags = 0
    # loop through all the sequences
    for i in range(len(validation)):
        # get the sequence
        seq = validation[i]
        # get the predicted tags
        predicted_tags = predicted_tags_all[i]
        # sequence tags would be the second element of every item in the sequence
        seq_tags = [item[1] for item in seq]
        # loop through all the tags in the sequence
        for j in range(len(seq_tags)):
            # if the predicted tag is the same as the actual tag, increment the total correct tags
            if predicted_tags[j] == seq_tags[j]:
                total_correct_tags += 1
            # increment the total number of tags
            total_tags += 1
    # accuracy
    accuracy = total_correct_tags / total_tags


    # Write the predicted tags to the output file
    with open(predicted_file, "w") as f:
        # loop through all the sequences
        for i in range(len(validation)):
            # get the sequence
            seq = validation[i]
            # get the predicted tags
            predicted_tags = predicted_tags_all[i]
            # loop through all the words in the sequence
            for j in range(len(seq)):
                # write the word and the predicted tag to the file
                f.write(seq[j][0] + "\t" + predicted_tags[j] + "\n")
            # write a new line to the file
            f.write("\n")
    # write the average log likelihood and accuracy to the metric file
    with open(metric_file, "w") as f:
        f.write("Average Log-Likelihood: " + str(avg_log_likelihood) + "\n")
        f.write("Accuracy: " + str(accuracy) + "\n")

