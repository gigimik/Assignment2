The initial neural network implementation achieved approximately 69% accuracy. However, the training process revealed unstable behavior, including extremely large loss values during the first epoch, indicating improper preprocessing.

Several weaknesses were identified: the absence of feature scaling, the use of row deletion for handling missing values, and the presence of infinite and extremely large feature values. These issues negatively affected model convergence and generalization.

To address these problems, missing values and infinite values were converted to NaN and handled using median imputation. All numeric features were standardized using StandardScaler, and a stratified train–test split was applied. The test set was excluded from validation during training to prevent data leakage.

After applying these improvements, the training process became stable and the model achieved consistent performance, successfully completing the model improvement task.