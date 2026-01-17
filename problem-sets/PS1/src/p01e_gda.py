import numpy as np
import util
from pathlib import Path

from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(e): Gaussian discriminant analysis (GDA)

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load dataset
    x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    old_path = Path(train_path)

    path_with_new_suffix = old_path.with_suffix(".png")
    pic_path = Path("figure") / ("p01e_" + path_with_new_suffix.name)
    x_eval, _ = util.load_dataset(eval_path, add_intercept=True)
    clf = GDA()
    clf.fit(x_train, y_train)
    util.plot(x_train, y_train, clf.theta, save_path=pic_path)
    # *** END CODE HERE ***


class GDA(LinearModel):
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDA()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).

        Returns:
            theta: GDA model parameters.
        """
        # *** START CODE HERE ***
        m,n = x.shape

        y_0 = ( y == 0 )
        y_1 = ( y == 1 )
        y_0_sum = np.sum(y_0)
        y_1_sum = np.sum(y_1)
        self.phi = (1.0 / m) * y_1_sum
        self.mu_0 = ( np.sum(x[y_0], axis=0) ) / ( y_0_sum )
        self.mu_1 = ( np.sum(x[y_1], axis=0) ) / ( y_1_sum )

        x_new = x.copy() 
        x_new[y_0] = x_new[y_0] - self.mu_0
        x_new[y_1] = x_new[y_1] - self.mu_1
        self.sigma = (1.0 / m) * ( x_new.transpose() @ x_new)

        theta_temp_1 = np.linalg.inv(self.sigma) @ (self.mu_1 - self.mu_0)
        theta_temp_0  = (1.0 / 2) * (self.mu_0 + self.mu_1).transpose() @ np.linalg.inv(self.sigma) @ (self.mu_0 - self.mu_1) - np.log( (1 - self.phi) / self.phi )
        self.theta = np.zeros(3)
        self.theta[0] = theta_temp_0
        self.theta[1:] = theta_temp_1
        # *** END CODE HERE ***


    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        def sigmoid_fn(x):
            return ( 1.0 / ( 1 + np.exp(-x) ) )

        outputs = sigmoid_fn( x @ self.theta)
        outputs[outputs >= 0.5] = 1
        outputs[outputs < 0.5] = 0
        return outputs
        # *** END CODE HERE
