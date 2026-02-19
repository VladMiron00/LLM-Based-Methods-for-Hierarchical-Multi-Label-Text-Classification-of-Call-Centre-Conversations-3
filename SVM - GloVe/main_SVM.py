# -*- coding: utf-8 -*-
""" Code for running the SVM models. """
import sys, os
os.environ["KERAS_BACKEND"]="tensorflow"
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from scipy.sparse import csr_matrix
from sklearn.metrics import precision_recall_fscore_support
from scipy.special import expit
import pandas as pd
import pickle

import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.abspath(r'<address>'))
from embedding.glove_sentence_embeddings import GloVeEmbeddingTransformer
from data.data_helper import load_instances, load_subsets, load_bert_instances
from metrics.hierarchical_performance_measures import hierarchical_eval, get_performance

sys.path.insert(0, os.path.abspath(r'<address>'))
from hierarchicalSVM import hierSVM, get_predictions

from collections import Counter
import re
import numpy as np

import logging
logging.basicConfig(filename = r'<address>',
                    level = logging.DEBUG,
                    format = '%(asctime)s:%(levelname)s:%(name)s:%(message)s')


if __name__ == "__main__":

    # Data parameters
    holdout = False
    bert = False
    pooling = 'mean'
    # Classifier parameters
    c_flat = 0.1 #orig 1e-3 #or try 1
    thresh_flat = 0.8
    c_hier = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10]#1e-3 #1e-3 orig
    THRESH_GRID_L1 = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]   # NEW
    THRESH_GRID_L2 = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] 
    # c_hier = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]#1e-3 #1e-3 orig
    # THRESH_GRID_L1 = [0, 0.1, 0.2, 0.3, 0.4, 0.5]   # NEW
    # THRESH_GRID_L2 = [0, 0.1, 0.2, 0.3, 0.4, 0.5]   # NEW
    #c_hier = 1e-3 #1e-3 orig
    thresh_hier = [0,  0.5] #was [0, 0.5]
    class_weight = 'balanced'
    loss = 'hinge'
    tol = 1e-3 #1e-1 orig #or try 1e-3
    max_iter = 10000
    
    logging.info(f"starting SVM GloVe with pooling {pooling}")

    if bert:
        X_train, X_test = load_bert_instances(holdout, pooling)
    else:
        # convert text to Glove embeddings
        train, test = load_instances(holdout)
        glove_emb = GloVeEmbeddingTransformer(pooling=pooling)
        glove_emb.fit(train)
        X_train = glove_emb.transform(train)
        X_test = glove_emb.transform(test)
    
    (y_train_lvl1, y_train_lvl2,
            y_test_lvl1, y_test_lvl2,
            encoder_lvl1, encoder_lvl2,
            number_of_classes_L1, number_of_classes_L2,
            L2_train_ind, L2_test_ind, L2_y_labels, L2_y_col_ind) = load_subsets(holdout)
    
    # Scale datay_train_lvl1
    scaler = MinMaxScaler()
    scaler.fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    # best performance params
    # c_hier_val=1
    # t1=0.5
    # t2=0.5
    # hier_clf1, hier_clf2 = hierSVM(X_train_sc
    #                                , y_train_lvl1
    #                                , y_train_lvl2,
    #                                 number_of_classes_L1, number_of_classes_L2,
    #                                 L2_train_ind, L2_y_col_ind,
    #                                 c_hier_val, class_weight='balanced', max_iter=max_iter, tol=tol, loss=loss)
    # y_pred_lvl1, y_pred_lvl2 = get_predictions(X_test_sc, hier_clf1, hier_clf2, [t1, t2])
    # hier_performance = get_performance(y_test_lvl1, y_test_lvl2,
    #                                    y_pred_lvl1, y_pred_lvl2,
    #                                    encoder_lvl1, encoder_lvl2)
    
    
    # uncomment for fine tuning 
    
    best_score = -1.0
    best_chier = None
    best_t1 = None
    best_t2 = None
    best_performance = None
    for c_hier_val in c_hier:
        hier_clf1, hier_clf2 = hierSVM(X_train_sc
                                   , y_train_lvl1
                                   , y_train_lvl2,
                                              number_of_classes_L1, number_of_classes_L2,
                                              L2_train_ind, L2_y_col_ind,
                                              c_hier_val, class_weight='balanced', max_iter=max_iter, tol=tol, loss=loss)
        for t1 in THRESH_GRID_L1:
            for t2 in THRESH_GRID_L2:
                y_pred_lvl1, y_pred_lvl2 = get_predictions(X_test_sc, hier_clf1, hier_clf2, [t1, t2])
    
    # Evaluate performance
                hier_performance = get_performance(y_test_lvl1, y_test_lvl2,
                                       y_pred_lvl1, y_pred_lvl2,
                                       encoder_lvl1, encoder_lvl2)
                
                overall_dict = hier_performance[-1]
                score = overall_dict["MacrohF1"]

                if score > best_score:
                    best_score = score
                    best_chier = c_hier_val
                    best_t1, best_t2 = t1, t2
                    best_performance = hier_performance
    
    logging.info(f"ending SVM GLoVe with pooling {pooling}")
    # logging.info(f"best performance: {hier_performance}")
    logging.info(f"best performance: {best_performance}")
    logging.info(f"best score: {best_score}")
    logging.info(f"best t1: {best_t1}")    
    logging.info(f"best t2: {best_t2}")   
    logging.info(f"best c_hier: {best_chier}")   

    
    print(f"hier performance is  {hier_performance}")
    
    
    
    
    
    
    
    
    
    # # Train hierarchical SVM classifier
    # hier_clf1, hier_clf2 = hierSVM(X_train_sc, y_train_lvl1, y_train_lvl2,
    #                                           number_of_classes_L1, number_of_classes_L2,
    #                                           L2_train_ind, L2_y_col_ind,
    #                                           c_hier, class_weight='balanced', max_iter=max_iter, tol=tol, loss=loss)

    # flat_performance = get_performance(y_test_lvl1, y_test_lvl2,
    #                                    y_pred_lvl1, y_pred_lvl2,
    #                                    encoder_lvl1, encoder_lvl2)

    # print(f"flat performance is  {flat_performance}")

    # hier_clf1, hier_clf2 = hierSVM(X_train_sc
    #                                , y_train_lvl1
    #                                , y_train_lvl2,
    #                                           number_of_classes_L1, number_of_classes_L2,
    #                                           L2_train_ind, L2_y_col_ind,
    #                                           c_hier, class_weight='balanced', max_iter=max_iter, tol=tol, loss=loss)


    # # y_train_L2 is your binarized label matrix for that group
    # pos_per_class = np.asarray(y_train_lvl2.sum(axis=0)).ravel()  # if sparse, use .A1
    # print("positives per L2 class:", pos_per_class)

    # y_pred_lvl1, y_pred_lvl2 = get_predictions(X_test_sc, hier_clf1, hier_clf2, thresh_hier)
    
    # row_equal = np.all(y_test_lvl1 == y_pred_lvl1, axis=1).astype(int)
    # ones=np.sum(row_equal==1)
    # zeros=np.sum(row_equal==0)


    # ###########################################################################################################################
    # # Train flat SVM classifier
    # flat_clf = OneVsRestClassifier(LinearSVC(C=c_flat, class_weight=class_weight, max_iter=max_iter, tol=tol, loss=loss))
    # flat_clf.fit(X_train_sc, y_train_lvl2)

    # y_dec_func = flat_clf.decision_function(X_test_sc)
    # y_bin_pred = csr_matrix(np.where(expit(np.array(y_dec_func)) > thresh_flat, 1, 0))

    # # Evaluate performance
    # macroP, macroR, macroF1, _ = precision_recall_fscore_support(y_test_lvl2, y_bin_pred, average='macro')
    # hP, hR, hF1 = hierarchical_eval(y_test_lvl2, y_bin_pred, encoder_lvl2)
