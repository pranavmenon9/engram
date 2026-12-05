# Machine Learning Basics

## Overfitting
Overfitting happens when a model learns the noise in the training data instead of the underlying
pattern. It scores very well on training data but poorly on new data. Common remedies are more
training data, regularization (L1/L2), dropout, early stopping and simpler models.

## Cross-validation
Cross-validation splits the data into k folds. The model is trained on k-1 folds and validated on
the remaining fold, repeating k times. The average score estimates how well the model generalizes.

## Gradient descent
Gradient descent minimizes a loss function by repeatedly stepping in the direction of the negative
gradient. The learning rate controls the step size: too large and training diverges, too small and
it is slow.
