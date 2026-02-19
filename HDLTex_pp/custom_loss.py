# -*- coding: utf-8 -*-
""" This module contains the function for calculating the weighted loss function. """

from tensorflow.python.keras import backend as K

def get_weighted_loss(weights):
    """
    Calculates the weighted binary cross-entropy loss function.

    Parameters
    ----------
    weights : NumPy array
        array of weights.

    Returns
    -------
    float
        weighted loss.

    """
    def weighted_loss(y_true, y_pred):
        y_true_f = K.cast(y_true, K.floatx())
        w = K.cast(weights, K.floatx())
        
        return K.mean(
            (weights[:,0]**(1.0-y_true_f))*
            (weights[:,1]**(y_true_f))*
            K.binary_crossentropy(y_true_f, y_pred)
            , axis=-1)
    return weighted_loss