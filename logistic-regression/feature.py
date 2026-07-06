import csv
import numpy as np
import argparse

VECTOR_LEN = 300   # Length of glove vector
MAX_WORD_LEN = 64  # Max word length in dict.txt and glove_embeddings.txt

################################################################################
# We have provided you the functions for loading the tsv and txt files. Feel   #
# free to use them! No need to change them at all.                             #
################################################################################


def load_tsv_dataset(file):
    """
    Loads raw data and returns a tuple containing the reviews and their ratings.

    Parameters:
        file (str): File path to the dataset tsv file.

    Returns:
        An np.ndarray of shape N. N is the number of data points in the tsv file.
        Each element dataset[i] is a tuple (label, review), where the label is
        an integer (0 or 1) and the review is a string.
    """
    dataset = np.loadtxt(file, delimiter='\t', comments=None, encoding='utf-8',
                         dtype='l,O')
    return dataset


def load_feature_dictionary(file):
    """
    Creates a map of words to vectors using the file that has the glove
    embeddings.

    Parameters:
        file (str): File path to the glove embedding file.

    Returns:
        A dictionary indexed by words, returning the corresponding glove
        embedding np.ndarray.
    """
    glove_map = dict()
    with open(file) as f:
        read_file = csv.reader(f, delimiter='\t')
        for row in read_file:
            word, embedding = row[0], row[1:]
            glove_map[word] = np.array(embedding, dtype=float)
    return glove_map

# function that creates frequency dict from an np array
def create_freq_dict(array):
    freq_dict = dict()
    for word in array:
        if word not in freq_dict:
            freq_dict[word] = 1
        else:
            freq_dict[word] += 1
    return freq_dict


if __name__ == '__main__':
    # This takes care of command line argument parsing for you!
    # To access a specific argument, simply access args.<argument name>.
    # For example, to get the train_input path, you can use `args.train_input`.
    parser = argparse.ArgumentParser()
    parser.add_argument("train_input", type=str, help='path to training input .tsv file')
    
    parser.add_argument("validation_input", type=str, help='path to validation input .tsv file')

    parser.add_argument("test_input", type=str, help='path to the input .tsv file')

    parser.add_argument("feature_dictionary_in", type=str, 
                        help='path to the GloVe feature dictionary .txt file')
    
    parser.add_argument("train_out", type=str, 
                        help='path to output .tsv file to which the feature extractions on the training data should be written')
    
    parser.add_argument("validation_out", type=str, 
                        help='path to output .tsv file to which the feature extractions on the validation data should be written')

    parser.add_argument("test_out", type=str, 
                        help='path to output .tsv file to which the feature extractions on the test data should be written')

    args = parser.parse_args()
    # LOAD THE GLOVE DICTIONARY
    glove_dict = load_feature_dictionary(args.feature_dictionary_in)

    # LOAD THE TRAINING DATASET
    train_input = load_tsv_dataset(args.train_input)
    train_out = args.train_out
    trim_train_input =  np.empty((0,2), dtype=object)
    train_out_dataset = []

    # GET THE TRIMMED DATASET
    for example in train_input:
        label = example[0]
        review = example[1]
        # change review into an np array of words
        review = np.array(review.split())
        # check if word is in glov_dict, if so remove it
        for word in review:
            if word not in glove_dict:
                review = np.delete(review, np.where(review == word))
        # put label and review together as a tuple and append it to trim_train_input
        trim_train_input = np.append(trim_train_input, np.array([(label, review)], dtype=object), axis=0)


    # DO THE EMBEDDING

    # loop through trimmed dataset
    for example in trim_train_input:
        label = example[0]
        review = example[1]
        # create a frequency dict from the review
        freq_dict = create_freq_dict(review)

        # initialize an np array that contains 300 zeros (int)
        embedding = np.zeros(VECTOR_LEN, dtype=int)
        # loop thorugh the frequency dict
        for word in freq_dict:
            freq = freq_dict[word]
            # get glove vector of the word
            glove_vector = glove_dict[word]
            # multiply the glove vector by the frequency and add to embedding
            embedding = embedding + (glove_vector * freq)
        # divide the embedding by the length of review
        embedding = embedding / len(review)
        # round every item in embedding by 6 decimal places
        embedding = np.round(embedding, 6)
        # change the label to a float with 6 decimal places
        label = np.round(label, 6)
        # prepend the label to the embedding
        embedding = np.insert(embedding, 0, label)
        # append the embedding to the train_out_dataset
        train_out_dataset.append(embedding)

    # WRITE IN THE TRAIN_OUT FILE, FORMAT WITH 6 DECIMAL PLACES
    with open(train_out, 'w') as f:
        np.savetxt(f, train_out_dataset, delimiter='\t', fmt='%.6f')


################################################################################

    # LOAD THE VALIDATION DATASET
    vali_input = load_tsv_dataset(args.validation_input)
    vali_out = args.validation_out
    trim_vali_input =  np.empty((0,2), dtype=object)
    vali_out_dataset = []

    # GET THE TRIMMED DATASET
    for example in vali_input:
        label = example[0]
        review = example[1]
        # split the review into an np array of words
        review = np.array(review.split())
        # check if each word is in glove_dict and if so, delete it
        for word in review:
            if word not in glove_dict:
                review = np.delete(review, np.where(review == word))
        # put label and review together as a tuple and append it to trim_vali_input
        trim_vali_input = np.append(trim_vali_input, np.array([(label, review)], dtype=object), axis=0)


    # DO THE EMBEDDING

    # loop through trimmed dataset
    for example in trim_vali_input:
        label = example[0]
        review = example[1]
        # create a frequency dict from the review
        freq_dict = create_freq_dict(review)

        # initialize an np array that contains 300 zeros (int)
        embedding = np.zeros(VECTOR_LEN, dtype=int)
        # loop thorugh the frequency dict
        for word in freq_dict:
            freq = freq_dict[word]
            glove_vector = glove_dict[word]
            # multiply the glove vector by the frequency and add to embedding
            embedding = embedding + (glove_vector * freq)
        # divide the embedding by the length of review
        embedding = embedding / len(review)
        # round every item in embedding by 6 decimal places
        embedding = np.round(embedding, 6)
        # change the label to a float with 6 decimal places
        label = np.round(label, 6)
        # prepend the label to the embedding
        embedding = np.insert(embedding, 0, label)
        # append the embedding to the vali_out_dataset
        vali_out_dataset.append(embedding)

    # WRITE IN THE vali_OUT FILE
    with open(vali_out, 'w') as f:
        np.savetxt(f, vali_out_dataset, delimiter='\t', fmt='%.6f')
    
################################################################################

    # LOAD THE TEST DATASET
    test_input = load_tsv_dataset(args.test_input)
    test_out = args.test_out
    trim_test_input =  np.empty((0,2), dtype=object)
    test_out_dataset = []

    # GET THE TRIMMED DATASET
    for example in test_input:
        label = example[0]
        review = example[1]
        # split the review into an np array of words
        review = np.array(review.split())
        # check if each word is in the glove dictionary and if so, delete it
        for word in review:
            if word not in glove_dict:
                review = np.delete(review, np.where(review == word))
        # put label and review together as a tuple and append it to trim_test_input
        trim_test_input = np.append(trim_test_input, np.array([(label, review)], dtype=object), axis=0)


    # DO THE EMBEDDING

    # loop through trimmed dataset
    for example in trim_test_input:
        label = example[0]
        review = example[1]
        # create a frequency dict from the review
        freq_dict = create_freq_dict(review)

        # initialize an np array that contains 300 zeros (int)
        embedding = np.zeros(VECTOR_LEN, dtype=int)
        # loop thorugh the frequency dict
        for word in freq_dict:
            freq = freq_dict[word]
            glove_vector = glove_dict[word]
            # multiply the glove vector by the frequency and add to embedding
            embedding = embedding + (glove_vector * freq)
        # divide the embedding by the length of review
        embedding = embedding / len(review)
        # round every item in embedding by 6 decimal places
        embedding = np.round(embedding, 6)
        # change the label to a float with 6 decimal places
        label = np.round(label, 6)
        # prepend the label to the embedding
        embedding = np.insert(embedding, 0, label)
        # append the embedding to the test_out_dataset
        test_out_dataset.append(embedding)

    # WRITE IN THE test_OUT FILE, FORMAT WITH 6 DECIMAL PLACES
    with open(test_out, 'w') as f:
        np.savetxt(f, test_out_dataset, delimiter='\t', fmt='%.6f')
