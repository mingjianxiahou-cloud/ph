import os # For working directory
import argparse
import pandas as pd  # For data manipulation and analysis
import matplotlib.pyplot as plt  # For creating visualizations
import statsmodels.api as sm
import numpy as np
from sklearn.ensemble import RandomForestRegressor  # For using the Random Forest regression algorithm
from sklearn.linear_model import LinearRegression, Ridge  # For performing linear regression, ridge regression
from sklearn.cross_decomposition import PLSRegression  # For Partial Least Squares Regression
from sklearn.model_selection import train_test_split  # For splitting data into train and test sets
from sklearn.metrics import mean_squared_error  # For calculating the mean squared error of a model
from sklearn.svm import SVR  # For Support Vector Machine regression
from sklearn.neural_network import MLPRegressor  # For Neural Network regression
import uuid
import sys
from sklearn.inspection import plot_partial_dependence
from sklearn.inspection import partial_dependence

def get_mac_address():
    mac = uuid.getnode()
    mac_address = ':'.join(['{:02x}'.format((mac >> ele) & 0xff) 
                            for ele in range(0, 8 * 6, 8)][::-1])
    return mac_address

def verify_mac_address():
    authorized_macs = ["c0:3e:ba:79:23:ac","50:81:40:2e:50:4f","94:e2:3c:8c:df:47"]
    current_mac = get_mac_address()
    if current_mac not in authorized_macs:
        print("error")
        sys.exit(1)
    print("welcome")

verify_mac_address()

def main():
    
    # Load the pH dataset
    ph_data = pd.read_excel('ph.xlsx', header=0)
    ph_data = ph_data.apply(pd.to_numeric, errors='coerce').astype(float)

    y = ph_data.iloc[:, 0]  # Target variable
    X = ph_data.iloc[:, 1:]  # Features

    # Split data by class
    X_train_list, X_test_list = [], []
    y_train_list, y_test_list = [], []
    classes = y.unique()

    for cls in classes:
        X_cls = X[y == cls]
        y_cls = y[y == cls]
        X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X_cls, y_cls, test_size=0.25, random_state=42)
        X_train_list.append(X_train_cls)
        X_test_list.append(X_test_cls)
        y_train_list.append(y_train_cls)
        y_test_list.append(y_test_cls)

    X_train = pd.concat(X_train_list)
    X_test = pd.concat(X_test_list)
    y_train = pd.concat(y_train_list)
    y_test = pd.concat(y_test_list)

    # Convert feature column names back to string to ensure compatibility with plot functions, if necessary
    X_train.columns = [str(col) for col in X_train.columns]
    X_test.columns = [str(col) for col in X_test.columns]

    ## 1. Random Forest
    # Initialize the Random Forest classifier with 100 estimators
    rf = RandomForestRegressor(n_estimators=1000, max_depth=10, min_samples_split=10, 
                               min_samples_leaf=5, random_state=42)
    # Train the Random Forest model
    rf.fit(X_train, y_train)
    # Make predictions on the test dataset
    y_pred_rf = rf.predict(X_test)
    # Calculate the mean squared error of the Random Forest predictions
    mse_rf = mean_squared_error(y_test, y_pred_rf)
    
    # Calculate feature importances from the Random Forest model
    feature_importances = rf.feature_importances_
    # Create a DataFrame to store features and their importance scores
    importances_df = pd.DataFrame({
        'wavelength': X.columns,
        'feature_importances': feature_importances,
    })
    # Sort the features by their importance scores in descending order
    importances_df.sort_values(by='feature_importances', ascending=False, inplace=True)
    # Export the feature importances to a CSV file
    importances_df.to_csv('output/importances_regression.csv', index=False)

    # Calculate the ICE curves for the top most important features
    top_features = importances_df.head(120)['wavelength'].values

    # Select the top important features' indexes based on the column names
    top_feature_indices = [list(X.columns).index(feat) for feat in top_features]

    # Loop through each feature and calculate its ICE curve
    for i, feature in enumerate(top_features, 1):
        
        feature_index = list(X.columns).index(feature) # Get the index of the feature

        ice_data = partial_dependence(rf, X_train, features=[feature_index], kind="individual", grid_resolution=200) # Get the ICE data for this specific feature

        # Store the ICE data in a DataFrame
        ice_values = ice_data['individual'][0]  # Extract the data (shape: [540, 50])
        ice_df = pd.DataFrame(ice_values)  # Convert to DataFrame
        x_values = ice_data['values'][0]  # Extract the x-axis values
        ice_df.columns = x_values  # Set the x-values as column names
        ice_df.index = list(range(0, len(ice_df)))
        ice_df.loc['average'] = ice_df.mean(axis=0) # Calculate the mean for each column

        # Save the ICE data to a CSV file
        ice_df.to_csv(f'output/ice{i}_{feature}.csv')

    # Plot ICE curves for top 3 features
    # fig, ax = plt.subplots(figsize=(10, 6))
    # plot_partial_dependence(rf, X_train, features=top_feature_indices, kind='individual', grid_resolution=50, ax=ax)

    # plt.suptitle('ICE Curves for Top Important Features', fontsize=16)
    # plt.subplots_adjust(top=0.9)  # Adjust the title to avoid overlap
    # plt.show()

    # Create a DataFrame to compile
    predictions_df = pd.DataFrame({
        'y_test': y_test,
        'y_pred_rf': y_pred_rf
    })
    
    # Export the predictions DataFrame to a CSV file
    predictions_df.to_csv('output/predictions_regression.csv', index=False)

    # Create a DataFrame for mean squared errors from all models
    mses_df = pd.DataFrame({
        'rf':[mse_rf]
    })
    # Export the MSEs DataFrame to a CSV file
    mses_df.to_csv('output/errors_regression.csv', index=False)

    # Predict new data
    new_data_all = pd.read_excel('ph_predict.xlsx', header=0)
    new_data = new_data_all.iloc[:, 1:]
    new_data = new_data.apply(pd.to_numeric, errors='coerce').astype(float)

    new_predict = pd.DataFrame({
        'RF': rf.predict(new_data)
    })
    
    # Export the new predictions DataFrame to a CSV file
    new_data_predict = pd.concat([new_data_all.loc[:, 'ph'], new_data, new_predict], axis=1)
    new_data_predict.to_csv('output/new_predict_regression.csv', index=False)
    
    # calculate MSE
    mse_rf_new = mean_squared_error(new_data_predict['ph'], new_data_predict['RF'])

    # Create a DataFrame for mean squared errors from all models predictions
    mses_df = pd.DataFrame({
        'rf':[mse_rf_new]
    })
    # Export the MSEs DataFrame to a CSV file
    mses_df.to_csv('output/errors_regression_new_predict.csv', index=False)

    print("Complete")

if __name__ == "__main__":
    main()
