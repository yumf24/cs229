import numpy as np
from matplotlib import pyplot as plt


csv_path_a = "../data/ds1_a.csv"
csv_path_b = "../data/ds1_b.csv"

with open(csv_path_a, "r") as f:
    head_a = f.readline().strip().split(",")
with open(csv_path_b, "r") as f:
    head_b = f.readline().strip().split(",")

x_a_col = [index for index,col in enumerate(head_a) if col.startswith("x")]
y_a_col = [index for index,col in enumerate(head_a) if col.startswith("y")]


x_b_col = [index for index,col in enumerate(head_b) if col.startswith("x")]
y_b_col = [index for index,col in enumerate(head_b) if col.startswith("y")]


inputs_a = np.loadtxt(csv_path_a, dtype=float, delimiter=",", usecols=x_a_col, skiprows=1)
label_a = np.loadtxt(csv_path_a, dtype=float, delimiter=",", usecols=y_a_col, skiprows=1)
inputs_b = np.loadtxt(csv_path_b, dtype=float, delimiter=",", usecols=x_b_col, skiprows=1)
label_b = np.loadtxt(csv_path_b, dtype=float, delimiter=",", usecols=y_b_col, skiprows=1)


# plot
fig, axes = plt.subplots(nrows=2, ncols=1,figsize=(6,14))

axes[0].plot(inputs_a[label_a == 1, 0], inputs_a[label_a == 1, 1], "bx", linewidth=4)
axes[0].plot(inputs_a[label_a == -1, 0], inputs_a[label_a == -1, 1], "go", linewidth=4)

axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].set_title("data_a")



axes[1].plot(inputs_b[label_b == 1, 0], inputs_b[label_b == 1, 1], "bx", linewidth=2)
axes[1].plot(inputs_b[label_b == -1, 0], inputs_b[label_b == -1, 1], "go", linewidth=2)

axes[1].set_xlabel("x1")
axes[1].set_ylabel("x2")
axes[1].set_title("data_b")


plt.tight_layout()
plt.show()
