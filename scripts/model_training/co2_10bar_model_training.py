# ============================================
# TPOT Best Pipeline Code
# ============================================

# This is the best pipeline found by TPOT.
# You can use this code for hyperparameter tuning.

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Pipeline structure:
# Step 1: maxabsscaler - MaxAbsScaler
# Step 2: selectfrommodel - SelectFromModel
# Step 3: featureunion-1 - FeatureUnion
# Step 4: featureunion-2 - FeatureUnion
# Step 5: mlpregressor - MLPRegressor

# Complete pipeline object:
pipeline = Pipeline(steps=[('maxabsscaler', MaxAbsScaler()),
                ('selectfrommodel',
                 SelectFromModel(estimator=ExtraTreesRegressor(bootstrap=np.True_,
                                                               criterion=np.str_('squared_error'),
                                                               max_features=0.714235480775,
                                                               min_samples_leaf=7,
                                                               min_samples_split=10,
                                                               n_jobs=1,
                                                               random_state=42),
                                 threshold=0.0046979842405)),
                ('featureunion-1',
                 FeatureUnion(transformer_list=[('featureuni...
                ('featureunion-2',
                 FeatureUnion(transformer_list=[('skiptransformer',
                                                 SkipTransformer()),
                                                ('passthrough',
                                                 Passthrough())])),
                ('mlpregressor',
                 MLPRegressor(activation=np.str_('tanh'), alpha=0.0004736480099,
                              early_stopping=np.False_,
                              hidden_layer_sizes=[220, 220],
                              learning_rate=np.str_('adaptive'),
                              learning_rate_init=0.0010376871579,
                              n_iter_no_change=32, random_state=42))])

# To use this pipeline:
# 1. Load your data (X_train, X_test, y_train, y_test)
# 2. pipeline.fit(X_train, y_train)
# 3. predictions = pipeline.predict(X_test)
