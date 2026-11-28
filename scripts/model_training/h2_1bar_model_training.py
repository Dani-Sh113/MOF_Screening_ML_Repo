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
# Step 1: passthrough - Passthrough
# Step 2: selectfwe - SelectFwe
# Step 3: featureunion-1 - FeatureUnion
# Step 4: featureunion-2 - FeatureUnion
# Step 5: randomforestregressor - RandomForestRegressor

# Complete pipeline object:
pipeline = Pipeline(steps=[('passthrough', Passthrough()),
                ('selectfwe', SelectFwe(alpha=0.0005115425765)),
                ('featureunion-1',
                 FeatureUnion(transformer_list=[('featureunion',
                                                 FeatureUnion(transformer_list=[('nystroem',
                                                                                 Nystroem(gamma=0.3595601219486,
                                                                                          kernel=np.str_('sigmoid'),
                                                                                          n_components=7,
                                                                                          random_state=42))])),
                                                ('passthrough',
                                                 Passthrough())])),
                ('featureunion-2',
                 Featu...
                                                                                                      estimator=ARDRegression(alpha_1=2.0961343e-06,
                                                                                                                              alpha_2=3.53441e-08,
                                                                                                                              lambda_1=7.51343e-08,
                                                                                                                              lambda_2=2.7810578e-06,
                                                                                                                              threshold_lambda=39284)))])),
                                                ('passthrough',
                                                 Passthrough())])),
                ('randomforestregressor',
                 RandomForestRegressor(bootstrap=np.False_,
                                       criterion=np.str_('friedman_mse'),
                                       max_features=0.160759513148,
                                       min_samples_leaf=3, min_samples_split=5,
                                       n_jobs=1, random_state=42))])

# To use this pipeline:
# 1. Load your data (X_train, X_test, y_train, y_test)
# 2. pipeline.fit(X_train, y_train)
# 3. predictions = pipeline.predict(X_test)
