import numpy as np
import sys
import math
np.random.seed(0)

args = sys.argv
assert(len(args) == 3)

# TAKE IN THE ARGUMENTS 
small_train = args[1]
small_inspect = args[2]
#print(args[0])

# GET NP ARRAY
train = np.genfromtxt(small_train, delimiter="\t", dtype=None, encoding=None)

train_title = train[0,:]
train_data = train[1:,]

#print(train_title)
#print(train_data)

# INITIALIZE DICTIONARY
label_dict = dict()
total_length = 0
for row in train_data:
    total_length += 1
    label = row[-1]
    if label not in label_dict:
        label_dict[label] = 1
    else:
        label_dict[label] += 1
#print(label_dict)

# ENTROPY AND ERROR
entropy = float(0)
max_count = 0
majority_vote = None
for item in label_dict:
    # DETERMINE MAJORITY VOTE
    # when multiple max counts, majority vote will be 1 instead of 0
    if (label_dict[item] > max_count):
        majority_vote = item
        max_count = label_dict[item]
    if (max_count == label_dict[item]):
        if (item > majority_vote):
            majority_vote = item
    
    # CALCULATE ENTROPY
    prob = label_dict[item]/total_length
    entropy -= prob * math.log2(prob)

error = (total_length-max_count)/total_length
#print(type(error))
#print(error)
#print(entropy)
#print(type(entropy))
#print('\n')
#print(majority_vote)
#print(max_count)
print(label_dict)

# WRITE STUFF IN OUTPUT FILE
with open(small_inspect, 'w') as f_out:
    f_out.write('entropy: '+ str(entropy)+'\n')
    f_out.write('error: '+ str(error))














