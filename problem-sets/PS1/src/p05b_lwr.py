import matplotlib.pyplot as plt
import numpy as np
import util

from linear_model import LinearModel


def main(tau, train_path, eval_path):
    """Problem 5(b): Locally weighted regression (LWR)

    Args:
        tau: Bandwidth parameter for LWR.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    x_eval, y_eval = util.load_dataset(eval_path, add_intercept=True)
    loc_model = LocallyWeightedLinearRegression(tau=0.5)
    loc_model.fit(x_train, y_train)
    outputs = loc_model.predict(x_eval)
    MSE = np.mean ((outputs - y_eval) ** 2)
    print(f"MSE = {MSE}")
    print("test")
    
    # Fit a LWR model

    # Get MSE value on the validation set
    # Plot validation predictions on top of training set
    # No need to save predictions
    # Plot data
    plt.figure()
    plt.plot(x_train, y_train, "bx")
    plt.plot(x_eval, outputs, "ro")
    plt.savefig("figure/p05b.png")

    
    # *** END CODE HERE ***


class LocallyWeightedLinearRegression(LinearModel):
    """Locally Weighted Regression (LWR).

    Example usage:
        > clf = LocallyWeightedLinearRegression(tau)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, tau):
        super(LocallyWeightedLinearRegression, self).__init__()
        self.tau = tau
        self.x = None
        self.y = None

    def fit(self, x, y):
        """Fit LWR by saving the training set.

        """
        # *** START CODE HERE ***
        self.x = x
        self.y = y
        # *** END CODE HERE ***

    def predict(self, x):
        """Make predictions given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        m,n = x.shape
        outputs = np.zeros(m)
        for i in range(m):
            omega_matrix = np.diag( np.exp( -np.sum( (self.x - x[i])**2, axis=1 ) / (2 * (self.tau**2)))  )
            matrix_1 = np.linalg.inv( self.x.transpose() @ omega_matrix @ self.x )
            matrix_2 = ( self.x.transpose() @ omega_matrix @ self.y.transpose() )
            theta_temp = ( matrix_1 @ matrix_2 )
            outputs[i] = ( x[i] @ theta_temp )
        return outputs
        # *** END CODE HERE ***
