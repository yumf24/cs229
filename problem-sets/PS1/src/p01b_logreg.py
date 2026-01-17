from pickle import NONE
import numpy as np
import util
from pathlib import Path

from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(b): Logistic regression with Newton's Method.

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    old_path = Path(train_path)
    path_with_new_suffix = old_path.with_suffix(".png")
    new_dir = Path("figure")
    pic_path = new_dir / ("p01b_" + path_with_new_suffix.name)


    x_eval, _ = util.load_dataset(eval_path, add_intercept=True)
    clf = LogisticRegression()
    clf.fit(x_train, y_train)
    predict_result = clf.predict(x_eval)
    with open(pred_path, "w") as f:
        f.write(str(predict_result))

    util.plot(x_train, y_train, clf.theta, save_path=pic_path)


#    util.plot(x_eval, predict_result, clf.theta, save_path=pic_path)
    # *** END CODE HERE ***


class LogisticRegression(LinearModel):
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***

        m, n  = x.shape
        self.theta = np.zeros(n)

        def sigmoid_fn(x):
            return (1.0 / ( 1 + np.exp(-x) ) )
        while True:
            h = sigmoid_fn(x @ self.theta.transpose())
            delta_J = (1.0 / m) * ( x.transpose() ) @ ( h - y )
            Hession = (1.0 / m) * ( x.transpose() ) @ np.diag(h * (1 - h)) @ x
            theta_new = self.theta - delta_J @ np.linalg.inv(Hession)

            if np.linalg.norm(theta_new - self.theta) < 1e-5:
                self.theta = theta_new
                break
            else:
                self.theta = theta_new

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
            return 1 / ( 1 + np.exp(-x) )
        labels = sigmoid_fn(x @ self.theta)
        return labels
        # *** END CODE HERE ***
