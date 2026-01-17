import numpy as np
import util

from p01b_logreg import LogisticRegression

# Character to replace with sub-problem letter in plot_path/pred_path
WILDCARD = 'X'


def main(train_path, valid_path, test_path, pred_path):
    """Problem 2: Logistic regression for incomplete, positive-only labels.

    Run under the following conditions:
        1. on y-labels,
        2. on l-labels,
        3. on l-labels with correction factor alpha.

    Args:
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    pred_path_c = pred_path.replace(WILDCARD, 'c')
    pred_path_d = pred_path.replace(WILDCARD, 'd')
    pred_path_e = pred_path.replace(WILDCARD, 'e')

    # *** START CODE HERE ***
    # Part (c): Train and test on true labels
    # Make sure to save outputs to pred_path_c

    
    x_train_c, t_train_c = util.load_dataset(train_path, label_col='t', add_intercept=True)
    x_test_c, t_test_c= util.load_dataset(test_path, label_col='t', add_intercept=True)
    model_c= LogisticRegression()
    model_c.fit(x_train_c, t_train_c)
    
    pred_c_output = model_c.predict(x_test_c)
    util.plot(x_test_c, t_test_c, model_c.theta, save_path="figure/p02c.png")
    np.savetxt(pred_path_c, pred_c_output >= 0.5, fmt='%d', delimiter=',')

    # Part (d): Train on y-labels and test on true labels
    # Make sure to save outputs to pred_path_d
    
    x_train_d, y_train_d = util.load_dataset(train_path, label_col='y', add_intercept=True)
    x_test_d, y_test_d = util.load_dataset(test_path, label_col='y', add_intercept=True)
    model_d = LogisticRegression()
    model_d.fit(x_train_d, y_train_d)

    pred_d_output = model_d.predict(x_test_d)
    util.plot(x_test_d, y_test_d,model_d.theta, save_path='figure/p02b.png')
    np.savetxt(pred_path_d, pred_d_output>= 0.5, delimiter=',')

    # Part (e): Apply correction factor using validation set and test on true labels
    # Plot and use np.savetxt to save outputs to pred_path_e

    x_valid_e, y_valid_e = util.load_dataset(valid_path, label_col='y', add_intercept=True)

    pred_valid = model_d.predict(x_valid_e)
    
    alpha = np.mean(pred_valid)
    pred_valid = pred_valid / alpha


    correction = (1 + np.log(2/alpha - 1) / model_d.theta[0])

    util.plot(x_test_c, t_test_c, model_d.theta, save_path="figure/p02e.png", correction=correction)


    # *** END CODER HERE
