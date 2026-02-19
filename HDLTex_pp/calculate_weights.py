# -*- coding: utf-8 -*-
""" This module provides a function for calculating class weights. """

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# def calculating_class_weights(y_true):
#     """
#     Calculates weights given to positive and negative examples of each class.

#     Parameters
#     ----------
#     y_true : NumPy array
#         label (indicator) matrix.

#     Returns
#     -------
#     weights : NumPy array
#         array of weights.

#     """
#     number_dim = np.shape(y_true)[1]
    
    
    
#     weights = np.empty([number_dim, 2])
#     for i in range(number_dim):
#         classes = np.array([0, 1.])
        
#         weights[i] = compute_class_weight(
#             class_weight='balanced', 
#             classes=classes, 
#             y=y_true[:, i].toarray().ravel())
        
#     return weights


# import numpy as np
# from sklearn.utils.class_weight import compute_class_weight


def calculating_class_weights(y_true):
    """
    y_true : sparse matrix (n_samples, n_labels) with 0/1 entries
    returns: (n_labels, 2) array with weights for class 0 and 1
    """
    number_dim = y_true.shape[1]
    weights = np.empty((number_dim, 2), dtype=np.float32)

    for i in range(number_dim):
        # get the i-th label column as a dense 1D array
        y_i = y_true[:, i].toarray().ravel()
        unique = np.unique(y_i)

        if len(unique) == 2:
            # both 0 and 1 present
            classes = np.array([0, 1])
            w = compute_class_weight(
                class_weight='balanced',
                classes=classes,
                y=y_i
            )
            weights[i] = w

        else:
            # only one class present in this column
            if unique[0] == 0:
                # only negatives
                w0 = compute_class_weight(
                    class_weight='balanced',
                    classes=np.array([0]),
                    y=y_i
                )[0]
                weights[i] = np.array([w0, 1.0], dtype=np.float32)
            else:
                # only positives
                w1 = compute_class_weight(
                    class_weight='balanced',
                    classes=np.array([1]),
                    y=y_i
                )[0]
                weights[i] = np.array([1.0, w1], dtype=np.float32)

    return weights