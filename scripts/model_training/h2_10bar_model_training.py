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
# Step 5: extratreesregressor - ExtraTreesRegressor

# Complete pipeline object:
pipeline = Pipeline(steps=[('passthrough', Passthrough()),
                ('selectfwe', SelectFwe(alpha=0.0005741174074)),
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
                 FeatureUnion(transformer_list=[('skiptransformer',
                                                 SkipTransformer()),
                                                ('passthrough',
                                                 Passthrough())])),
                ('extratreesregressor',
                 ExtraTreesRegressor(bootstrap=np.False_,
                                     criterion=np.str_('squared_error'),
                                     max_features=0.5652457883444,
                                     min_samples_leaf=2, min_samples_split=4,
                                     n_jobs=1, random_state=42))])

# To use this pipeline:
# 1. Load your data (X_train, X_test, y_train, y_test)
# 2. pipeline.fit(X_train, y_train)
# 3. predictions = pipeline.predict(X_test)
