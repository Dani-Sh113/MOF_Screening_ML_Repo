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
# Step 2: variancethreshold - VarianceThreshold
# Step 3: featureunion-1 - FeatureUnion
# Step 4: featureunion-2 - FeatureUnion
# Step 5: randomforestregressor - RandomForestRegressor

# Complete pipeline object:
pipeline = Pipeline(steps=[('maxabsscaler', MaxAbsScaler()),
                ('variancethreshold',
                 VarianceThreshold(threshold=0.0010992827266)),
                ('featureunion-1',
                 FeatureUnion(transformer_list=[('featureunion',
                                                 FeatureUnion(transformer_list=[('fastica',
                                                                                 FastICA(algorithm=np.str_('parallel'),
                                                                                         n_components=7,
                                                                                         random_state=42)),
                                                                                ('quantiletransformer',
                                                                                 QuantileTransformer(n_quantiles=75...
                                                                                                                                      criterion=np.str_('poisson'),
                                                                                                                                      max_features=0.4573133060826,
                                                                                                                                      min_samples_leaf=9,
                                                                                                                                      min_samples_split=14,
                                                                                                                                      n_jobs=1,
                                                                                                                                      random_state=42)))])),
                                                ('passthrough',
                                                 Passthrough())])),
                ('randomforestregressor',
                 RandomForestRegressor(bootstrap=np.False_,
                                       criterion=np.str_('poisson'),
                                       max_features=0.1490273531136,
                                       min_samples_leaf=2, min_samples_split=5,
                                       n_jobs=1, random_state=42))])

# To use this pipeline:
# 1. Load your data (X_train, X_test, y_train, y_test)
# 2. pipeline.fit(X_train, y_train)
# 3. predictions = pipeline.predict(X_test)
