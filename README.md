## About this project
This application was built to satisify the requirements of a school project. It is written in python and utilizies common machine learning tools like Pandas and Scikit-learn. The application trains a model to predict the sale price of a home based on common features that may be available on the MLS or from assessors. The model achieves a respectable R-squared of .95 and an RMSE of $18,460.74. 


## Instructions for running this application:
1. Create and activate a venv
2. Install required libraries (Pandas, Scikit-learn, and NumPy)
3. Run the application using python main.py

Expected output of the application: <br>
A new ames_housing_preprocessed.csv file and the following output on the terminal:<br>

python main.py
Dataframe head:
   Order        PID  MS SubClass MS Zoning  Lot Frontage  Lot Area Street Alley Lot Shape Land Contour Utilities Lot Config Land Slope  ... Enclosed Porch 3Ssn Porch Screen Porch Pool Area Pool QC  Fence  Misc Feature  Misc Val  Mo Sold Yr Sold Sale Type Sale Condition SalePrice
0      1  526301100           20        RL         141.0     31770   Pave   NaN       IR1          Lvl    AllPub     Corner        Gtl  ...              0          0            0         0     NaN    NaN           NaN         0        5    2010       WD          Normal    215000
1      2  526350040           20        RH          80.0     11622   Pave   NaN       Reg          Lvl    AllPub     Inside        Gtl  ...              0          0          120         0     NaN  MnPrv           NaN         0        6    2010       WD          Normal    105000
2      3  526351010           20        RL          81.0     14267   Pave   NaN       IR1          Lvl    AllPub     Corner        Gtl  ...              0          0            0         0     NaN    NaN          Gar2     12500        6    2010       WD          Normal    172000
3      4  526353030           20        RL          93.0     11160   Pave   NaN       Reg          Lvl    AllPub     Corner        Gtl  ...              0          0            0         0     NaN    NaN           NaN         0        4    2010       WD          Normal    244000
4      5  527105010           60        RL          74.0     13830   Pave   NaN       IR1          Lvl    AllPub     Inside        Gtl  ...              0          0            0         0     NaN  MnPrv           NaN         0        3    2010       WD          Normal    189900

[5 rows x 82 columns]
Preprocessing data...

Preprocessed dataset saved to: ames_housing_preprocessed.csv
Final preprocessed DataFrame shape: (2925, 275)
---------------------------
B2: building the model...
B2: model built
Training set size: 2340 samples
Test set size: 585 samples
Training the model...
Model trained!
Testing the model...
Calculating metrics...
Model metrics:
Root Mean Squared Error (RMSE): 19311.7922
R-squared (R²): 0.9475
Setting up cross-validation...
Cross-validation ready
Hyperparameter tuning...
Retraining model...

Final Model Metrics:
Best Hyperparameters: {'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 200}
Final Optimized R2: 0.95
Target RMSE Goal: <= $20,000
Final Optimized RMSE: $18,460.74