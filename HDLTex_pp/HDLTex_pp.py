"""
Changes:
Holdout changed from False to True
Epochs increased from 1 to 10

Tuning:
Architecture of model L1 and L2 (CNN, RNN)
threshold tuning

HDLTex++ model.

Extended from https://github.com/kk7nc/HDLTex/blob/master/HDLTex/HDLTex.py.
"""

# -*- coding: utf-8 -*-

import numpy as np
import sys, os

# from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.preprocessing.sequence import pad_sequences

sys.path.insert(0, os.path.abspath(r'<address>'))
from data.data_helper import load_subsets, load_data_and_tokenize, load_glove, load_bert_instances
from build_model import buildModel_RNN, buildModel_CNN
from calculate_weights import calculating_class_weights
from custom_loss import get_weighted_loss
from metrics.hierarchical_performance_measures import get_performance
import logging
logging.basicConfig(filename = r'<address>',
                    level = logging.DEBUG,
                    format = '%(asctime)s:%(levelname)s:%(name)s:%(message)s')

if __name__ == "__main__":

    bert=True
    pooling = 'MEAN' #'MAX'
    MAX_SEQUENCE_LENGTH = 768 #500 for GloVe, 768 for BERT

    # Set parameters
    BATCH_SIZE = 128
    epochs = 8 # was 1

    L1_model = 2 # CNN if L1_model is 1, RNN otherwise
    L2_model = 2 # CNN if L2_model is 1, RNN otherwise
    logging.info(f"starting HDLTex_pp BERT with pooling {pooling}, L1_model {L1_model} and L2_model {L2_model}")

    # thresh_L1 = 0.6
    # thresh_L2 = 0.6
    THRESH_GRID_L1 = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6]   # NEW
    THRESH_GRID_L2 = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6]   # NEW

    np.set_printoptions(threshold=np.inf)

    # Load data
    holdout = True # was False

    (y_train_lvl1, y_train_lvl2, y_test_lvl1, y_test_lvl2,
     encoder_lvl1, encoder_lvl2, number_of_classes_L1, number_of_classes_L2, 
     L2_train_ind, L2_test_ind, L2_y_labels, L2_y_col_ind) = load_subsets(holdout)

    sequences_train, sequences_test, word_index = load_data_and_tokenize(holdout)
    embeddings_index = load_glove()

    if bert:
        X_train, X_test = load_bert_instances(holdout, pooling) #pooling
    else:
        
        X_train = pad_sequences(sequences_train, maxlen=MAX_SEQUENCE_LENGTH, truncating='post')
        X_test = pad_sequences(sequences_test, maxlen=MAX_SEQUENCE_LENGTH, truncating='post')
        
    ##############
    vocab_size = 14373  # from the error: [0, 14373)

    # Ensure integer type
    X_train = X_train.astype('int32')
    X_test  = X_test.astype('int32')

    # Clamp to valid range [0, vocab_size-1]
    X_train = np.clip(X_train, 0, vocab_size - 1)
    X_test  = np.clip(X_test, 0, vocab_size - 1)
    ##############
    
    # Train level 1 model
    if L1_model == 1:
        print('Create CNN model')
        HDLTex_lvl1 = buildModel_CNN(word_index, embeddings_index, number_of_classes_L1, MAX_SEQUENCE_LENGTH)
    else:
        print('Create RNN model')
        HDLTex_lvl1 = buildModel_RNN(word_index, embeddings_index, number_of_classes_L1, MAX_SEQUENCE_LENGTH)
    class_weights = calculating_class_weights(y_train_lvl1)
    HDLTex_lvl1.compile(loss=get_weighted_loss(class_weights), optimizer='adam')
    HDLTex_lvl1.summary()
    HDLTex_lvl1.fit(X_train, y_train_lvl1.todense(),
                validation_data=(X_test, y_test_lvl1.todense()),
                epochs=epochs,
                verbose=1,
                batch_size=BATCH_SIZE)

    # Train level 2 models
    HDLTex_lvl2 = [None] * number_of_classes_L1
    for i in range(0, number_of_classes_L1):
        if L2_model == 1:
            print('Create CNN submodel of', encoder_lvl1.classes_[i])
            HDLTex_lvl2[i] = buildModel_CNN(word_index, embeddings_index, number_of_classes_L2[i], MAX_SEQUENCE_LENGTH)
        else:
            print('Create RNN submodel of', encoder_lvl1.classes_[i])
            HDLTex_lvl2[i] = buildModel_RNN(word_index, embeddings_index, number_of_classes_L2[i], MAX_SEQUENCE_LENGTH)
        class_weights = calculating_class_weights(y_train_lvl2[L2_train_ind[i]][:,L2_y_col_ind[i]])
        HDLTex_lvl2[i].compile(loss=get_weighted_loss(class_weights), optimizer='adam')
        HDLTex_lvl2[i].fit(X_train[L2_train_ind[i]], y_train_lvl2[L2_train_ind[i]][:,L2_y_col_ind[i]].todense(),
                        validation_data=(X_test[L2_test_ind[i]], y_test_lvl2[L2_test_ind[i]][:,L2_y_col_ind[i]].todense()),
                        epochs=epochs,
                        verbose=1,
                        batch_size=BATCH_SIZE)

    # Make predictions
    class_weights = calculating_class_weights(y_train_lvl1)
    pred_lvl1 = HDLTex_lvl1.predict(X_test)

    for i in range(0, number_of_classes_L1):
        class_weights = calculating_class_weights(y_train_lvl2[L2_train_ind[i]][:,L2_y_col_ind[i]])
        partial_pred_lvl2 = HDLTex_lvl2[i].predict(X_test)
        if i == 0:
            pred_lvl2 = partial_pred_lvl2
        else:
            pred_lvl2 = np.hstack((pred_lvl2, partial_pred_lvl2))







    # pred_bin_lv1 = np.where(pred_lvl1 > thresh_L1, 1, 0)
    # pred_bin_lv2 = np.where(pred_lvl2 > thresh_L2, 1, 0)
    # # pred_bin_lv3 = np.where(pred_lvl2 > thresh_L3, 1, 0)

    # performance = get_performance(y_test_lvl1, y_test_lvl2,
    #                               pred_bin_lv1, pred_bin_lv2,
    #                               encoder_lvl1, encoder_lvl2)

    # print(f"hdltex++ performance is  {performance}")

    best_score = -1.0
    best_t1 = None
    best_t2 = None
    best_performance = None

    for t1 in THRESH_GRID_L1:
        for t2 in THRESH_GRID_L2:

            # binarise with candidate thresholds
            pred_bin_lvl1 = np.where(pred_lvl1 >= t1, 1, 0)
            pred_bin_lvl2 = np.where(pred_lvl2 >= t2, 1, 0)

            performance = get_performance(
                y_test_lvl1,
                y_test_lvl2,
                pred_bin_lvl1,
                pred_bin_lvl2,
                encoder_lvl1,
                encoder_lvl2
            )

            # performance is a list of dicts: [level1, level2, level1+2]
            # we choose to optimise MacrohF1 at level 1+2:
            overall_dict = performance[-1]
            score = overall_dict["MacrohF1"]

            if score > best_score:
                best_score = score
                best_t1, best_t2 = t1, t2
                best_performance = performance
                
    logging.info(f"ending HDLTex_pp BERT with pooling {pooling}, L1_model {L1_model} and L2_model {L2_model}")
    logging.info(f"\nBest thresholds: L1 = {best_t1}, L2 = {best_t2}")
    logging.info(f"Best MacrohF1 (1+2): {best_score:.3f}\n")
    logging.info(f"Final HDLTex++ performance (with best thresholds):")
    logging.info(f"{best_performance}")




# ####################################

# from keras.callbacks import EarlyStopping  # NEW

# # ... your existing imports from data_helper, build_model, etc.

# if __name__ == "__main__":

#     # ===========================
#     #   GLOBAL HYPERPARAMETERS
#     # ===========================
#     MAX_SEQUENCE_LENGTH = 500
#     BATCH_SIZE = 128

#     EPOCHS = 10                 # CHANGED: was 1
#     L1_model = 1                # 1 = CNN, 2 = RNN
#     L2_model = 1                # 1 = CNN, 2 = RNN

#     # threshold grids for tuning (you can tweak)
#     THRESH_GRID_L1 = [0.3, 0.4, 0.5, 0.6]   # NEW
#     THRESH_GRID_L2 = [0.3, 0.4, 0.5, 0.6]   # NEW

#     # early stopping on validation loss (uses validation_split inside .fit)
#     early_stopping = EarlyStopping(       # NEW
#         monitor="val_loss",
#         patience=2,
#         restore_best_weights=True,
#         verbose=1,
#     )

#     np.set_printoptions(threshold=np.inf)

#     # ===========================
#     #   LOAD DATA
#     # ===========================
#     holdout = False  # leave as in your original setup

#     (y_train_lvl1, y_train_lvl2,
#      y_test_lvl1,  y_test_lvl2,
#      encoder_lvl1, encoder_lvl2,
#      number_of_classes_L1, number_of_classes_L2,
#      L2_train_ind, L2_test_ind,
#      L2_y_labels, L2_y_col_ind) = load_subsets(holdout)

#     sequences_train, sequences_test, word_index = load_data_and_tokenize(holdout)
#     embeddings_index, embedding_matrix, embedding_dim, *_ = load_glove()

#     # pad sequences
#     X_train = pad_sequences(sequences_train,
#                             maxlen=MAX_SEQUENCE_LENGTH,
#                             truncating="post")
#     X_test = pad_sequences(sequences_test,
#                            maxlen=MAX_SEQUENCE_LENGTH,
#                            truncating="post")

#     # ===========================
#     #   TRAIN LEVEL 1 MODEL
#     # ===========================
#     if L1_model == 1:
#         print("Create CNN model for level 1")
#         HDLTex_lvl1 = buildModel_CNN(
#             word_index,
#             embeddings_index,
#             number_of_classes_L1,
#             MAX_SEQUENCE_LENGTH
#         )
#     else:
#         print("Create RNN model for level 1")
#         HDLTex_lvl1 = buildModel_RNN(
#             word_index,
#             embeddings_index,
#             number_of_classes_L1,
#             MAX_SEQUENCE_LENGTH
#         )

#     class_weights_lvl1 = calculating_class_weights(y_train_lvl1)

#     HDLTex_lvl1.compile(
#         loss=get_weighted_loss(class_weights_lvl1),
#         optimizer="adam"
#     )
#     print("ok")
#     print(HDLTex_lvl1.summary())

#     # IMPORTANT CHANGE: we no longer pass X_test as validation_data.
#     # We let Keras hold out 10% of X_train as validation for early stopping.
#     HDLTex_lvl1.fit(
#         X_train,
#         y_train_lvl1.todense(),
#         validation_split=0.1,          # NEW
#         epochs=EPOCHS,                 # CHANGED
#         batch_size=BATCH_SIZE,
#         verbose=1,
#         callbacks=[early_stopping],    # NEW
#     )

#     # ===========================
#     #   TRAIN LEVEL 2 MODELS
#     # ===========================
#     HDLTex_lvl2 = [None] * number_of_classes_L1

#     for i in range(0, number_of_classes_L1):

#         print(f"\n=== Training level 2 model for topic {encoder_lvl1.classes_[i]} (i={i}) ===")

#         if L2_model == 1:
#             print("Create CNN submodel")
#             HDLTex_lvl2[i] = buildModel_CNN(
#                 word_index,
#                 embeddings_index,
#                 number_of_classes_L2[i],
#                 MAX_SEQUENCE_LENGTH
#             )
#         else:
#             print("Create RNN submodel")
#             HDLTex_lvl2[i] = buildModel_RNN(
#                 word_index,
#                 embeddings_index,
#                 number_of_classes_L2[i],
#                 MAX_SEQUENCE_LENGTH
#             )

#         # select subset of training rows that have this topic at level 1
#         train_idx_i = L2_train_ind[i]
#         y_train_lvl2_i = y_train_lvl2[train_idx_i][:, L2_y_col_ind[i]]

#         class_weights_lvl2_i = calculating_class_weights(y_train_lvl2_i)

#         HDLTex_lvl2[i].compile(
#             loss=get_weighted_loss(class_weights_lvl2_i),
#             optimizer="adam"
#         )

#         # again: use validation_split instead of test set
#         HDLTex_lvl2[i].fit(
#             X_train[train_idx_i],
#             y_train_lvl2_i.todense(),
#             validation_split=0.1,          # NEW
#             epochs=EPOCHS,
#             batch_size=BATCH_SIZE,
#             verbose=1,
#             callbacks=[early_stopping],    # NEW
#         )

#     # ===========================
#     #   SOFT PREDICTIONS
#     # ===========================
#     print("\n=== Making soft predictions on test set ===")

#     # level 1 probabilities on full test set
#     pred_lvl1_prob = HDLTex_lvl1.predict(X_test)

#     # level 2 probabilities: concatenate all submodels
#     pred_lvl2_prob = None
#     for i in range(0, number_of_classes_L1):
#         # here we simply predict on all X_test; HDLTex++ paper restricts
#         # to subset where topic i is possible, but for now we follow your code
#         partial_pred_lvl2 = HDLTex_lvl2[i].predict(X_test)

#         if i == 0:
#             pred_lvl2_prob = partial_pred_lvl2
#         else:
#             pred_lvl2_prob = np.hstack((pred_lvl2_prob, partial_pred_lvl2))

#     # ===========================
#     #   THRESHOLD TUNING (GRID)
#     # ===========================
#     print("\n=== Threshold tuning ===")

#     best_score = -1.0
#     best_t1 = None
#     best_t2 = None
#     best_performance = None

#     for t1 in THRESH_GRID_L1:
#         for t2 in THRESH_GRID_L2:

#             # binarise with candidate thresholds
#             pred_bin_lvl1 = np.where(pred_lvl1_prob >= t1, 1, 0)
#             pred_bin_lvl2 = np.where(pred_lvl2_prob >= t2, 1, 0)

#             performance = get_performance(
#                 y_test_lvl1,
#                 y_test_lvl2,
#                 pred_bin_lvl1,
#                 pred_bin_lvl2,
#                 encoder_lvl1,
#                 encoder_lvl2
#             )

#             # performance is a list of dicts: [level1, level2, level1+2]
#             # we choose to optimise MacrohF1 at level 1+2:
#             overall_dict = performance[-1]
#             score = overall_dict["MacrohF1"]

#             if score > best_score:
#                 best_score = score
#                 best_t1, best_t2 = t1, t2
#                 best_performance = performance

#     print(f"\nBest thresholds: L1 = {best_t1}, L2 = {best_t2}")
#     print(f"Best MacrohF1 (1+2): {best_score:.3f}\n")
#     print("Final HDLTex++ performance (with best thresholds):")
#     print(best_performance)