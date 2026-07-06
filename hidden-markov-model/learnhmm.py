import argparse
import numpy as np


def get_inputs():
    """
    Collects all the inputs from the command line and returns the data. To use this function:

        train_data, words_to_index, tags_to_index, init_out, emit_out, trans_out = get_inputs()
    
    Where above the arguments have the following types:

        train_data --> A list of training examples, where each training example is a list
            of tuples train_data[i] = [(word1, tag1), (word2, tag2), (word3, tag3), ...]
        
        words_to_indices --> A dictionary mapping words to indices

        tags_to_indices --> A dictionary mapping tags to indices

        init_out --> A file path to which you should write your initial probabilities

        emit_out --> A file path to which you should write your emission probabilities

        trans_out --> A file path to which you should write your transition probabilities
    
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("train_input", type=str)
    parser.add_argument("index_to_word", type=str)
    parser.add_argument("index_to_tag", type=str)
    parser.add_argument("hmmprior", type=str)
    parser.add_argument("hmmemit", type=str)
    parser.add_argument("hmmtrans", type=str)

    args = parser.parse_args()

    train_data = list()
    with open(args.train_input, "r") as f:
        examples = f.read().strip().split("\n\n")
        for example in examples:
            xi = [pair.split("\t") for pair in example.split("\n")]
            train_data.append(xi)
    
    with open(args.index_to_word, "r") as g:
        words_to_indices = {w: i for i, w in enumerate(g.read().strip().split("\n"))}
    
    with open(args.index_to_tag, "r") as h:
        tags_to_indices = {t: i for i, t in enumerate(h.read().strip().split("\n"))}
    
    return train_data, words_to_indices, tags_to_indices, args.hmmprior, args.hmmemit, args.hmmtrans


if __name__ == "__main__":
    # Collect the input data
    train, words, tags, hmminit, hmmemit, hmmtrans = get_inputs()

    # Initialize the initial, emission, and transition matrices
    # get the length of the words and tags
    len_words = len(words)
    len_tags = len(tags)
    # initialize the matrices
    init = np.zeros(len_tags)
    emit = np.zeros((len_tags, len_words))
    trans = np.zeros((len_tags, len_tags))


    # Increment the matrices
    # loop through the training data
    for row in train:
        # loop through column index and item in each row
        for idx, item in enumerate(row):
            # if the index is 0, we should increment the initial matrix
            if idx == 0:
                # get the tag
                tag = item[1]
                # get the index of the tag
                tag_index = tags[tag]
                # increment the initial matrix
                init[tag_index] += 1

            # now deal with the emission matrix and transition matrix
            # get word and tag from each item
            word = item[0]
            tag = item[1]
            # get the index of the word and tag
            word_index = words[word]
            tag_index = tags[tag]

            # increment the emission matrix
            emit[tag_index, word_index] += 1

            # increment the transition matrix
            # if the index is not the last item in the row
            if idx != len(row) - 1:
                # get the next item
                next_item = row[idx + 1]
                # get the next tag and word
                next_word = next_item[0]
                next_tag = next_item[1]
                # get the index of the next word and tag
                next_word_index = words[next_word]
                next_tag_index = tags[next_tag]
                # increment the transition matrix
                trans[tag_index, next_tag_index] += 1


    # Add a pseudocount
    # add one to every entry in the initial matrix
    init += 1
    # add one to every entry in the emission matrix
    emit += 1
    # add one to every entry in the transition matrix
    trans += 1

    # Normalize the matrices
    # normalize the initial matrix
    init = init / np.sum(init)
    # normalize the emission matrix
    emit = emit / np.sum(emit, axis=1, keepdims=True)
    # normalize the transition matrix
    trans = trans / np.sum(trans, axis=1, keepdims=True)

    # Save your matrices to the output files --- the reference solution uses 
    # np.savetxt (specify delimiter=" " for the matrices)
    np.savetxt(hmminit, init, delimiter=" ")
    np.savetxt(hmmemit, emit, delimiter=" ")
    np.savetxt(hmmtrans, trans, delimiter=" ")

