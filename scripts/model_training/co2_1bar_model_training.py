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
# Step 1: standardscaler - StandardScaler
# Step 2: passthrough - Passthrough
# Step 3: featureunion-1 - FeatureUnion
# Step 4: featureunion-2 - FeatureUnion
# Step 5: mlpregressor - MLPRegressor

# Complete pipeline object:
pipeline = Pipeline(steps=[('standardscaler', StandardScaler()),
                ('passthrough', Passthrough()),
                ('featureunion-1',
                 FeatureUnion(transformer_list=[('featureunion',
                                                 FeatureUnion(transformer_list=[('powertransformer',
                                                                                 PowerTransformer()),
                                                                                ('nystroem',
                                                                                 Nystroem(gamma=0.2479072400387,
                                                                                          kernel=np.str_('linear'),
                                                                                          n_components=2,
                                                                                          random_state=42))])),
                                                ('passthrough',
                                                 Passthrough()...
                                                                                                                             learning_rate_init=0.0338703975162,
                                                                                                                             n_iter_no_change=32,
                                                                                                                             random_state=42)))])),
                                                ('passthrough',
                                                 Passthrough())])),
                ('mlpregressor',
                 MLPRegressor(activation=np.str_('tanh'), alpha=0.000108759039,
                              early_stopping=np.True_,
                              hidden_layer_sizes=[152, 152, 152],
                              learning_rate=np.str_('adaptive'),
                              learning_rate_init=0.0019524308739,
                              n_iter_no_change=32, random_state=42))])

# To use this pipeline:
# 1. Load your data (X_train, X_test, y_train, y_test)
# 2. pipeline.fit(X_train, y_train)
# 3. predictions = pipeline.predict(X_test)
