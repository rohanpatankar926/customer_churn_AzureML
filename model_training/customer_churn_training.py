
### Setup
## Import libraries
# Import preprocessing function which is defined in utilities folder
import utilities.preprocess_dataset

# Standard libraries
import pandas as pd
import numpy as np
import joblib
import argparse
import os
import subprocess

# Azure ML libraries
from azureml.core import Run

# Data preprocessing libraries
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# Model training libraries
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, accuracy_score, classification_report
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics import precision_recall_fscore_support
import statsmodels.api as sm

# Visualization libraries
import plotly.graph_objs as go
import plotly.subplots as sp
import plotly.offline as py
import plotly.io as pio
import plotly
import matplotlib.pyplot as plt

## Create outputs folder (to store model)
os.makedirs('outputs', exist_ok=True)

'''## Orca configuration (this is needed for plotly graphs)
pipe = subprocess.Popen("which orca", shell=True, stdout=subprocess.PIPE).stdout
orca_path = pipe.read()[1:-1].decode('UTF-8')
print("\n Orca Path \n: " + orca_path)

# Path of executable
pio.orca.config.executable = "/" + orca_path
# Configure plotly.py to run orca using Xvfb
pio.orca.config.use_xvfb = True
# Save config
pio.orca.config.save()'''

## Get the experiment run context
run = Run.get_context()

## Expose model hyperparameters and cross validation parameters as script arguments
parser = argparse.ArgumentParser()
parser.add_argument('--reg_rate_param_1', type=float, dest='reg_rate_param_1', default=[10])
parser.add_argument('--reg_rate_param_2', type=float, dest='reg_rate_param_2', default=[30])
parser.add_argument('--reg_rate_param_3', type=float, dest='reg_rate_param_3', default=[100])
parser.add_argument('--reg_rate_param_4', type=float, dest='reg_rate_param_4', default=[300])
parser.add_argument('--reg_rate_param_5', type=float, dest='reg_rate_param_5', default=[1000])
parser.add_argument('--cv_scorer', type=str, dest='cv_scorer', default='roc_auc')
parser.add_argument('--cv_folds', type=int, dest='cv_folds', default=5)
args = parser.parse_args()
reg_rate_param_1 = args.reg_rate_param_1
reg_rate_param_2 = args.reg_rate_param_2
reg_rate_param_3 = args.reg_rate_param_3
reg_rate_param_4 = args.reg_rate_param_4
reg_rate_param_5 = args.reg_rate_param_5
cv_scorer = args.cv_scorer
cv_folds = args.cv_folds

# Make a list that contains the different hyperparameters to be tested in cross validation
reg_rate_params = [reg_rate_param_1, reg_rate_param_2, reg_rate_param_3, reg_rate_param_4, reg_rate_param_5]

run.log('Cross Validation Scoring Metric', cv_scorer) # this is retrieved as script argument
run.log('Count of Cross Validation Folds', cv_folds) # this is retrieved as script argument
run.log_list('Tested Regularization Hyperparameters C', reg_rate_params) # this is retrieved as script argument

# Load the dataset
print("\n Loading Data... \n")
telcom = pd.read_csv('data/customer_churn.csv')

print("\n Preprocessing Data... \n")
# Preprocess dataset
X, y  = utilities.preprocess_dataset.run(telcom)

# Get categorical features
categorical_features = X.nunique()[X.nunique() < 6].keys().tolist() # get columns with less than 6 unique values

# Get numerical features
numeric_features = [x for x in X.columns if x not in categorical_features]

# Get all feature columns
features = categorical_features + numeric_features

# Create the preprocessing pipelines for both numeric and categorical features.
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehotencoder', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)])

# Append classifier to preprocessing pipeline.
# Now this is a full prediction pipeline.
clf = Pipeline(steps=[('preprocessor', preprocessor),
                      ('classifier', LogisticRegression(class_weight=None, dual=False, fit_intercept=True,
                                                        intercept_scaling=1, max_iter=100, multi_class='ovr', n_jobs=1,
                                                        penalty='l2', random_state=None, solver='liblinear', tol=0.0001,
                                                        verbose=0, warm_start=False))])

parameters={"classifier__C":reg_rate_params}

# Split dataset into training and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Instantiate the GridSearchCV object: cv
cv = GridSearchCV(clf, parameters, scoring=cv_scorer, cv=cv_folds)

# Fit the cv pipeline
cv.fit(X_train,y_train)

# Get best parameter from cross validation
best_tested_param = cv.best_params_
print ("Best parameter for C : ", best_tested_param)
run.log("Best C parameter", best_tested_param)    

# Take the best classifier of cross validation
clf = cv.best_estimator_

# Fit the best classifier again to retrieve feature importance
clf.fit(X_train,y_train)

## Model evaluation
predictions   = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)

# Create feature importance
features_after_onehot = numeric_features # initialize list with numeric features as first two coefficients are the numeric features

# Add all one-hot-encoded categorical features in the right order
for i in range(len(clf.named_steps['preprocessor'].named_transformers_["cat"].named_steps['onehotencoder'].categories_)):
    for j in clf.named_steps['preprocessor'].named_transformers_["cat"].named_steps['onehotencoder'].categories_[i]:
        features_after_onehot.append(str(categorical_features[i])+ "_" + str(j))
        
# Get coefficients from classifier
coefficients  = pd.DataFrame(clf.named_steps['classifier'].coef_.ravel())

# Create dataframe of  feature columns
column_df     = pd.DataFrame(features_after_onehot)

# Merge feature columns with coefficients
coef_sumry    = (pd.merge(coefficients,column_df,left_index= True,
                          right_index= True, how = "left"))

coef_sumry.columns = ["coefficients", "features"]

# Sort coefficients according to size
coef_sumry    = coef_sumry.sort_values(by = "coefficients",ascending = False)

# Calculate evaluation metrics
class_report = classification_report(y_test,predictions)
class_metrics = precision_recall_fscore_support(y_test, predictions, beta=1.0, average="binary", pos_label=0)
accuracy = accuracy_score(y_test,predictions)
conf_matrix = confusion_matrix(y_test,predictions)
model_roc_auc = roc_auc_score(y_test,predictions)

precision = class_metrics[0]
recall = class_metrics[1]
fscore = class_metrics[2]

# Log and print model evaluation information
print (clf)

print ("\n Classification report : \n", class_report)

print ("Accuracy Score : ", accuracy)
run.log("Accuracy", np.float(accuracy))    

print ("Area Under Curve : ",model_roc_auc,"\n")
run.log("AUC", np.float(model_roc_auc))

print ("Precision : ",precision,"\n")
run.log("Precision", np.float(precision))

print ("Recall : ",recall,"\n")
run.log("Recall", np.float(recall))

print ("F Score : ",fscore,"\n")
run.log("F Score", np.float(fscore))

fpr,tpr,thresholds = roc_curve(y_test,probabilities[:,1])

# Plot confusion matrix
class_names = ["Churn", "Non Churn"]

# trace1 = plot_confusion_matrix(clf, X_test, y_test,
#                                display_labels=class_names,
#                                cmap="inferno",
#                                normalize="true")

# trace1.ax_.set_title("Normalized Confusion Matrix")
# trace1.ax_.grid(False)
# run.log_image("Normalized Confusion Matrix", plot=plt)

# plt.clf()

# # Plot roc curve
# plt.figure()
# lw = 2
# plt.plot(fpr, tpr, color='darkorange',
#          lw=lw, label='ROC curve (area = %0.2f)' % model_roc_auc)
# plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
# plt.xlim([0.0, 1.0])
# plt.ylim([0.0, 1.05])
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.title('Receiver Operating Characteristic')
# plt.legend(loc="lower right")
# run.log_image("Receiver Operating Characteristic", plot=plt)

# plt.clf()

# Plot feature importance
x = coef_sumry["features"]
y = coef_sumry["coefficients"]

mask1 = y >= 0
mask2 = y < 0

objects = coef_sumry["features"]
x_pos = np.arange(len(coef_sumry["features"]))

plt.bar(x[mask1], y[mask1], color = 'green')
plt.bar(x[mask2], y[mask2], color = 'red')
plt.xticks(x_pos, x, rotation='vertical')
plt.yticks(rotation='horizontal')
plt.ylabel('Feature Coefficient')
plt.title('Feature Importance')
plt.tight_layout()
run.log_image("Feature Importance", plot=plt)
    
plt.clf()

# Save the trained model in the outputs folder
joblib.dump(value=clf, filename='outputs/customer_churn_log_reg_model.pkl')

run.complete()
