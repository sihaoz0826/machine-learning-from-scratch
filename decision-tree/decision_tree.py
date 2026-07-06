import numpy as np
import math
import sys

# creates node class
class Node:
    def __init__(self, train_data, depth_cur, attr, attr_used, majority_vote = None, label_above = None):
        self.train_data = train_data # should it be every thing except for the attibute names?????? numpy 2d array!!!!!
        self.depth_cur = depth_cur  # current node depth
        self.attr = attr # list of total attributes
        self.attr_used = attr_used  # list of total attributes used
        self.attr_divide = None # attribute used to divide on current node
        self.label_dict = self.create_label_dict(train_data) # dictionary of counts of labels at current node
        self.majority_vote = majority_vote # majority vote value on current node, only invoked on leaf nodes
        self.distinct_val = None # a numpy array that contains the distinct values of attributes that it's splitting on
        self.left = None # left child of the node
        self.right = None # right child of the node
        self.label_above = label_above # stores the values the above node is splitting on

    # creates a dictionary of counts of labels at current node
    def create_label_dict(self, train_data):
        label_dict = dict()
        for row in train_data:
            label = row[-1]
            if label not in label_dict:
                label_dict[label] = 1
            else:
                label_dict[label] += 1
        return label_dict

# print the tree
def print_tree(node):
    if (node == None):
        return
    print(node.depth_cur * "| " + str(node.attr_divide) + " = " 
            + str(node.label_above) + ": " + str(node.label_dict))
            # uncomment the following line and it prints out majority vote
            #+ " majority vote: " + str(node.majority_vote))
    if (node.left):
        print_tree(node.left)
    if (node.right):
        print_tree(node.right)
    
# creates the majority vote at current node
def majority_vote(label_dict):
    max_count = 0
    majority_vote = None
    for item in label_dict:
        if (label_dict[item] > max_count):
            majority_vote = item
            max_count = label_dict[item]
        if (max_count == label_dict[item]):
            if (item > majority_vote):
                majority_vote = item
    return majority_vote
    
# calculate the entropy only for the current node
def current_node_entropy(label_dict):
    entropy = 0
    total_length = sum(label_dict.values())
    for item in label_dict:
        prob = label_dict[item]/total_length
        entropy -= prob * math.log2(prob)
    return entropy
    
# calculate the conditional entropy at the current node
# attr_only_data is a numpy array that only contains column values (attribute, label)
def conditional_entropy(attr_only_data):
    # construct dictionary of dictionary to store number of attributes and labels
    attr_label_dict = dict()
    total_length = len(attr_only_data)
    for item in attr_only_data:
        attr = item[0]
        label = item[1]
        if (attr not in attr_label_dict):
            attr_label_dict[attr] = dict()
            if (label not in attr_label_dict[attr]):
                attr_label_dict[attr][label] = 1
            else:
                attr_label_dict[attr][label] += 1
        elif (attr in attr_label_dict):
            if (label not in attr_label_dict[attr]):
                attr_label_dict[attr][label] = 1
            else:
                attr_label_dict[attr][label] += 1
        
    # calculate conditional entropy
    conditional_entropy = 0
    for attr in attr_label_dict:
        attr_length = sum(attr_label_dict[attr].values())
        attr_prob = attr_length / total_length
        attr_entropy = 0
        for label in attr_label_dict[attr]:
            label_prob = attr_label_dict[attr][label] / attr_length
            attr_entropy -= label_prob * math.log2(label_prob)
        conditional_entropy += attr_prob * attr_entropy
    return conditional_entropy
    
# form the decision tree here
def train(node, depth_max):

    # when max depth is 0, return a node that carry majority vote
    if (depth_max == 0):
        node.majority_vote = majority_vote(node.label_dict)
        return node

    # the pure node has entropy value of 0
    cur_node_entropy_val = current_node_entropy(node.label_dict)
    if (cur_node_entropy_val == 0):
        return Node(node.train_data, node.depth_cur+1, node.attr, 
                    node.attr_used, majority_vote(node.label_dict), node.label_above)

    # stop when current depth is at maximum depth
    if (node.depth_cur == depth_max):
        return Node(node.train_data, node.depth_cur+1, node.attr, 
                    node.attr_used, majority_vote(node.label_dict), node.label_above)
    
    # stop when all the attributes are used
    if (len(node.attr) == len(node.attr_used)):
        return Node(node.train_data, node.depth_cur+1, node.attr, 
                    node.attr_used, majority_vote(node.label_dict), node.label_above)
    
    max_mutual_info = 0
    # decide which attributes to divide on
    for i in range(len(node.attr)):
        attr = node.attr[i]
        if (attr in node.attr_used):
            continue
        attr_only_data = node.train_data[:, [i,-1]]
        cur_node_entropy_val = current_node_entropy(node.label_dict)
        conditional_entropy_val = conditional_entropy(attr_only_data)
        # mutual information calculated over here and keep updating max mutual info and divide attribute
        cur_mutual_info = cur_node_entropy_val - conditional_entropy_val
        if (cur_mutual_info > max_mutual_info):
            max_mutual_info = cur_mutual_info
            node.attr_divide = node.attr[i]
            divide_attr_idx = i

    # now subset different values from the divide attribute and push subsetted data into children nodes
    node.distinct_val = np.unique(node.train_data[:,divide_attr_idx])
    attr_used = node.attr_used + [node.attr_divide]

    # setup the left child
    child_data_left = node.train_data[np.where(node.train_data[:,divide_attr_idx] == node.distinct_val[0])]
    node.left = train(Node(child_data_left, node.depth_cur+1, node.attr, attr_used, None, node.distinct_val[0]), depth_max)

    # setup the right child
    child_data_right = node.train_data[np.where(node.train_data[:,divide_attr_idx] == node.distinct_val[1])]
    node.right = train(Node(child_data_right, node.depth_cur+1, node.attr, attr_used, None, node.distinct_val[1]), depth_max)

    return node

# predicts the result from the root of the tree
# example is a dictionary that contains the attributes of a single row
def predict(node, example):
    if (node.left == None and node.right == None):
        return node.majority_vote
    elif (node.left and node.right):
        if (example[node.attr_divide] == node.distinct_val[0]):
            return predict(node.left, example)
        if (example[node.attr_divide] == node.distinct_val[1]):
            return predict(node.right, example)
    elif (node.left and node.right == None):
        return predict(node.left, example)
    elif (node.right and node.left == None):
        return predict(node.right, example)

# runs the functions
def main():
    args = sys.argv
    assert(len(args) == 7)

    # TAKE IN THE ARGUMENTS 
    train_input = args[1]
    test_input = args[2]
    max_depth = int(args[3])
    train_out = args[4]
    test_out = args[5]
    metrics_out = args[6]

    # GET THE TRAIN_DATA AND ATTRIBUTES
    train_whole_data = np.genfromtxt(train_input, delimiter="\t", dtype=None, encoding=None)
    train_attributes = list(train_whole_data[0,:-1])
    train_data = train_whole_data[1:,]

    # CREATE ROOT NODE AND TRAIN AND PRINT
    root = Node(train_data, 0, train_attributes, [], None)
    train(root, max_depth)
    print()
    print("The following is the tree:")
    print()
    print_tree(root)
    print()
    
    # TRAIN 
    attr_length = len(train_attributes)
    total_train_errors = 0
    total_train_rows = len(train_data)
    with open(train_out, 'w') as f_out:
        for j in range(len(train_data)):
            row = train_data[j]
            # construct example dicionary for prediction function
            example = dict()
            for i in range(attr_length):
                example[train_attributes[i]] = row[i]
            # do the prediction and check against label in the training data
            predict_val = predict(root, example)
            # write the predicted value in train_out
            f_out.write(str(predict_val) + '\n')  
            # if predicted value not equal to label, increase the error count
            if (predict_val != row[-1]):
                total_train_errors += 1
    
        train_error_decimal = total_train_errors/total_train_rows
        print("error(train): " + str(train_error_decimal))
        f_out.close()


    # GET THE TEST DATA AND ATTRIBUTES
    test_whole_data = np.genfromtxt(test_input, delimiter="\t", dtype=None, encoding=None)
    test_attributes = list(test_whole_data[0,:-1])
    test_data = test_whole_data[1:,]

    # TEST 
    attr_length = len(test_attributes)
    total_test_errors = 0
    total_test_rows = len(test_data)
    with open(test_out, 'w') as f_out:
        for j in range(len(test_data)):
            row = test_data[j]
            # construct example dicionary for prediction function
            example = dict()
            for i in range(attr_length):
                example[test_attributes[i]] = row[i]
            # do the prediction and check against label in the testing data
            predict_val = predict(root, example)
            # write the predicted value in test_out
            f_out.write(str(predict_val) + '\n')  
            # if predicted value not equal to label, increase error count
            if (predict_val != row[-1]):
                total_test_errors += 1

        test_error_decimal = total_test_errors/total_test_rows
        print("error(test): " + str(test_error_decimal))
        f_out.close()
    
    # WRITE THE FINAL ERROR IN THE METRICS FILE
    with open(metrics_out, 'w') as f_out:
        # round the error decimal numbers to 6 decimal digits
        train_error_decimal = round(train_error_decimal, 6)
        test_error_decimal = round(test_error_decimal, 6)
        # write the decimal numbers into the output file
        f_out.write("error(train): " + str(train_error_decimal) + '\n')
        f_out.write("error(test): " + str(test_error_decimal) + '\n')
        f_out.close()

# calls the main function 
if __name__ == "__main__":
	main()
        

            
        


    


    
