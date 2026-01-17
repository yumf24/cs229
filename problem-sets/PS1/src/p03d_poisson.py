import numpy as np
import util

from linear_model import LinearModel


def main(lr, train_path, eval_path, pred_path):
    """Problem 3(d): Poisson regression with gradient ascent.

    Args:
        lr: Learning rate for gradient ascent.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    # The line below is the original one from Stanford. It does not include the intercept, but this should be added.
    # x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    x_eval, y_eval = util.load_dataset(eval_path, add_intercept=True)
    possion_model = PoissonRegression(step_size=lr)
    possion_model.fit(x_train, y_train)
    pred_output = possion_model.predict(x_eval)
    print(f"x_eval={x_eval}")
    print(f"y_eval={y_eval}")
    print(f"theta={possion_model.theta}")
    print(f"pred_output={pred_output}")
    util.plot(x_eval, y_eval, possion_model.theta, save_path="figure/p03b_possion.png")
    np.savetxt(pred_path,pred_output, fmt="%d", delimiter=',')
    # Fit a Poisson Regression model
    # Run on the validation set, and use np.savetxt to save outputs to pred_path
    # *** END CODE HERE ***


class PoissonRegression(LinearModel):
    """Poisson Regression.

    Example usage:
        > clf = PoissonRegression(step_size=lr)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Run gradient ascent to maximize likelihood for Poisson regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***
        m, n = x.shape
        self.theta = np.zeros(n)
        
        while True:
            # one iteration
            theta_old = self.theta.copy()
            self.theta += self.step_size * ( y - np.exp( self.theta @ x.transpose() ) ) @ x / m

            if np.linalg.norm(self.theta - theta_old) < self.eps:
                # the last update is too small
                break
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Floating-point prediction for each input, shape (m,).
        """
        # *** START CODE HERE ***
        return np.exp(self.theta @ x.transpose())
        # *** END CODE HERE ***
