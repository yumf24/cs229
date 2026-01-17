import matplotlib.pyplot as plt
import numpy as np
import util

from p05b_lwr import LocallyWeightedLinearRegression


def main(tau_values, train_path, valid_path, test_path, pred_path):
    """Problem 5(b): Tune the bandwidth paramater tau for LWR.

    Args:
        tau_values: List of tau values to try.
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    x_valid, y_valid = util.load_dataset(valid_path, add_intercept=True)
    
    tau_of_min_mse = 0 
    min_mse = 0

    loc_model = LocallyWeightedLinearRegression(0)

    # *** START CODE HERE ***
    for index, tau in enumerate(tau_values, start=0):
        loc_model.tau = tau
        loc_model.fit(x_train, y_train)
        outputs = loc_model.predict(x_valid)
        MSE = np.mean((outputs - y_valid) ** 2)
        print(f"MSE for {tau} is {MSE}")
        if index == 1:
            tau_of_min_mse = tau
            min_mse = MSE
        elif MSE < min_mse:
            tau_of_min_mse = tau
            min_mse = MSE
            
    loc_model.tau = tau_of_min_mse
    print(f"min_mse = {min_mse}, tau = {tau_of_min_mse}")
    x_test, y_test = util.load_dataset(test_path, add_intercept=True)
    outputs_test = loc_model.predict(x_test)
    MSE_test = np.mean((outputs_test - y_test) ** 2)
    print(f"MSE_test = {MSE_test}, tau = {loc_model.tau}")

    plt.figure()
    plt.title(f"tau = {loc_model.tau}")
    plt.plot(x_train, y_train, "bx")
    plt.plot(x_test, outputs_test, "ro")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.show()
    plt.savefig("figure/p05c.png")
    # Search tau_values for the best tau (lowest MSE on the validation set)
    # Fit a LWR model with the best tau value
    # Run on the test set to get the MSE value
    # Save predictions to pred_path
    # Plot data
    # *** END CODE HERE ***
