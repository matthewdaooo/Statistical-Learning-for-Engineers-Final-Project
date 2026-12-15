import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd

from tensorflow import keras
from keras import layers
from sklearn.model_selection import train_test_split
from pathlib import Path

# TASK 1

np.random.seed(10)
tf.random.set_seed(10)

N = 20000

# 1.1 

L1 = 1.0
L2 = 0.5
L3 = 0.2

max_reach = L1 + L2 + L3
min_reach = L1 - L2 - L3

print("Maximum reach:", max_reach, "m")
print("Minimum reach:", min_reach, "m")

# 1.2

jointLimit = np.array([np.pi,3*np.pi/2,2*np.pi])

def forward_kinematics(theta):

    t1 = theta[:,0]
    t2 = theta[:,1]
    t3 = theta[:,2]

    x = L1 * np.cos(t1) + L2 * np.cos(t1 + t2) + L3 * np.cos(t1 + t2 + t3)
    y = L1 * np.sin(t1) + L2 * np.sin(t1 + t2) + L3 * np.sin(t1 + t2 + t3)

    return np.column_stack((x,y))

theta = np.random.uniform(low=0,high=jointLimit,size=(N,3))

X = forward_kinematics(theta)

Y = theta / jointLimit

radius = np.linalg.norm(X, axis=1)

print("Maximum sampled reach:", np.max(radius), "m")
print("Minimum sampled reach:", np.min(radius), "m")

plt.figure(figsize=(10,10))

plt.scatter(X[:,0], X[:,1], s=1, alpha=0.3, label="Reachable Positions")
plt.scatter(0,0,color="blue", label="Robot Base")

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Reachable Workspace of 3R Planar Robot")
plt.axis("equal")
plt.grid()
plt.legend()

# 1.3

X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.30, random_state=10)

X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.50, random_state=10)

print("Training:", X_train.shape, Y_train.shape)
print("Validation:", X_val.shape, Y_val.shape)
print("Test:", X_test.shape, Y_test.shape)

# 1.4

def model_build(hidden):

    model = keras.Sequential()

    model.add(keras.Input(shape=(2,)))

    for neurons in hidden:
        model.add(layers.Dense(neurons, activation='relu'))

    model.add(layers.Dense(3, activation='sigmoid'))

    return model

architectures = {
    "Shallow": [32,32],
    "Medium": [64, 128, 64],
    "Deep": [128, 256, 128, 64]
}

def fk_tensor(theta):

    t1 = theta[:, 0]
    t2 = theta[:, 1]
    t3 = theta[:, 2]

    x = L1 * tf.cos(t1) + L2 * tf.cos(t1 + t2) + L3 * tf.cos(t1 + t2 + t3)
    y = L1 * tf.sin(t1) + L2 * tf.sin(t1 + t2) + L3 * tf.sin(t1 + t2 + t3)

    return tf.stack([x,y], axis=1)

def position_loss(y_true, y_pred):

    limits = tf.constant(jointLimit, dtype=y_pred.dtype)

    theta_true = tf.cast(y_true, y_pred.dtype) * limits
    theta_pred = y_pred * limits

    pos_true = fk_tensor(theta_true)
    pos_pred = fk_tensor(theta_pred)

    return tf.reduce_sum(tf.square(pos_true - pos_pred), axis=1)

# 1.5

def train_model(architecture, optimizer_name="adam", learning_rate=0.001, batch_size=64, loss_function=position_loss):

    model = model_build(architecture)

    if optimizer_name == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name == "sgd":
        optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    elif optimizer_name == "rmsprop":
        optimizer = keras.optimizers.RMSprop(learning_rate=learning_rate)

    model.compile(optimizer=optimizer, loss=loss_function, metrics=[position_loss])

    early_stop = keras.callbacks.EarlyStopping(monitor="val_position_loss", mode="min", patience=20, restore_best_weights=True)

    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_position_loss", mode="min", factor=0.5, patience=5, min_lr=1e-6)

    history = model.fit(X_train, Y_train, validation_data=(X_val,Y_val), epochs=150, batch_size=batch_size, callbacks=[early_stop, reduce_lr], verbose=1)

    return model, history

experiments = [
    ("Shallow", "adam", 0.001, 64),
    ("Medium", "adam", 0.001, 64),
    ("Deep", "adam", 0.001, 64),
    ("Medium", "adam", 0.0001, 64),
    ("Medium", "adam", 0.01, 64),
    ("Medium", "sgd", 0.001, 64),
    ("Medium", "rmsprop", 0.001, 64),
    ("Medium", "adam", 0.001, 32),
    ("Medium", "adam", 0.001, 128),
    ("Medium", "adam", 0.001, 64)
]

models = []
histories = []
results = []

for i, config in enumerate(experiments):

    architecture, optimizer, lr, batch = config

    print(f"Training experiment {i + 1}")

    loss_function = "mse" if i == 9 else position_loss

    model, history = train_model(
        architectures[architecture],
        optimizer_name=optimizer,
        learning_rate=lr,
        batch_size=batch,
        loss_function=loss_function
    )

    val_loss = model.evaluate(
        X_val, Y_val,
        verbose=0,
        return_dict=True
    )["position_loss"]

    models.append(model)
    histories.append(history)
    results.append(val_loss)

    print(f"Validation positioning loss: {val_loss:.6f}")

plt.figure(figsize=(10,10))

for i in range(3):

    history = histories[i].history
    name = experiments[i][0]

    plt.plot(history["loss"], label=f"{name} - Training")

    plt.plot(history["val_loss"], linestyle="--", label=f"{name} - Validation")

plt.xlabel("Epoch")
plt.ylabel("Positioning Loss (m²)")
plt.title("Training and Validation Loss")
plt.yscale("log")
plt.legend()
plt.grid()

# 1.6

results_df = pd.DataFrame(experiments, columns=["architecture", "optimizer", "learning rate", "batch size"])

results_df["loss function"] = ["Position MSE"] * 9 + ["Joint MSE"]

results_df["validation loss"] = results
results_df["validation RMSE (m)"] = np.sqrt(results)

print("\nExperiment Results:")
print(results_df.to_string(index=False))

best_index = np.argmin(results)
best_model = models[best_index]

print("\nBest Experiment:", best_index + 1)
print(results_df.iloc[best_index])

best_model.summary()

plt.figure(figsize=(10,6))

plt.bar(np.arange(1, len(results) + 1), np.sqrt(results))

plt.xticks(np.arange(1, len(results) + 1))
plt.xlabel("Experiment #")
plt.ylabel("Validation RMSE (m)")
plt.title("Model Performance")
plt.grid(axis="y")
plt.yscale("log")

best_history = histories[best_index].history

plt.figure(figsize=(10,6))

plt.plot(best_history["position_loss"], label="Training")
plt.plot(best_history["val_position_loss"], label="Validation")

plt.xlabel("Epoch #")
plt.ylabel("Positioning Loss (m^2)")
plt.title("Best Model Training and Validation Loss")
plt.yscale("log")
plt.legend()
plt.grid()

Y_pred = best_model.predict(X_test, verbose=0)

theta_pred = Y_pred * jointLimit
theta_true = Y_test * jointLimit

X_pred = forward_kinematics(theta_pred)

position_error = np.linalg.norm(X_test - X_pred, axis=1)

print("\nTest Position Results:")

print("Mean Error:", np.mean(position_error), "m")
print("Median Error:", np.median(position_error), "m")
print("RMSE:", np.sqrt(np.mean(position_error**2)), "m")
print("Max Error:", np.max(position_error), "m")
print("Standard Deviation:", np.std(position_error), "m")
print("95-Percentile:", np.percentile(position_error, 95), "m")

plt.figure(figsize=(8,6))

plt.hist(position_error, bins=50, edgecolor="black")

plt.xlabel("Position Error (m)")
plt.ylabel("Frequency")
plt.title("Test Positioning Error Distribution")
plt.grid()

angle_diff = theta_pred - theta_true

angle_error = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))

angle_mae = np.mean(np.abs(angle_error), axis=0)
angle_rmse = np.sqrt(np.mean(angle_error**2, axis=0))

for j in range(3):

    print(f"Join {j+1}")
    print("Mean Absolute Error (rad):", angle_mae[j])
    print("Relative Mean Absolute Error (rad):", angle_rmse[j])

direct_angle_mae = np.mean(np.abs(theta_pred - theta_true), axis=0)

print("Direct Joint Mean Absolute Error (rad):", direct_angle_mae)

plt.figure(figsize=(8,6))

plt.bar(["Joint 1", "Joint 2", "Joint 3"], np.degrees(angle_mae))

plt.ylabel("Mean Absolute Error (deg)")
plt.title("Joint Angle Prediction Error")
plt.grid(axis="y")

plt.figure(figsize=(10,10))

scatter = plt.scatter(
    X_test[:,0],
    X_test[:,1],
    c=position_error,
    cmap="inferno",
    s=10
)

plt.colorbar(scatter, label="Positioning Error (m)")

radius_test = np.linalg.norm(X_test, axis=1)

plt.figure(figsize=(8,6))

plt.scatter(radius_test, position_error, s=15, alpha=0.8, color="black", label="Test Samples")
plt.axvline(0.3, color="red", linestyle="--", label="Minimum Reach")
plt.axvline(1.7, color="blue", linestyle="--", label="Maximum Reach")

plt.xlabel("Distance from Robot Base (m)")
plt.ylabel("Positioning Error (m)")
plt.title("Positioning Error vs. Radial Distance")
plt.legend()
plt.grid()

def joint_positions(theta):

    t1, t2, t3 = theta

    p0 = np.array([0,0])

    p1 = p0 + L1 * np.array([np.cos(t1), np.sin(t1)])

    p2 = p1 + L2 * np.array([np.cos(t1 + t2), np.sin(t1 + t2)])

    p3 = p2 + L3 * np.array([np.cos(t1 + t2 + t3), np.sin(t1 + t2 + t3)])

    return np.array([p0, p1, p2, p3])

sorted_idx = np.argsort(position_error)

indices = [sorted_idx[0], sorted_idx[len(sorted_idx)//2], sorted_idx[-1]]

titles = ["Best Prediction", "Median Prediction", "Worst Prediction"]

fig, axes = plt.subplots(1, 3, figsize=(15,5))

for ax, idx, title in zip(axes, indices, titles):

    actual = joint_positions(theta_true[idx])
    predicted = joint_positions(theta_pred[idx])

    ax.plot(actual[:,0], actual[:,1], "o-", label="Actual")
    ax.plot(predicted[:,0], predicted[:,1], "o--", label="Predicted")

    ax.scatter(X_test[idx,0], X_test[idx,1], color="blue", marker="x", s=100, label="Target")

    ax.set_title(f"{title}\nError = {position_error[idx]:.2f}")

    ax.set_xlim(-1.8,1.8)
    ax.set_ylim(-1.8,1.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid()
    ax.legend()

plt.tight_layout()

t1_boundary = np.linspace(0, np.pi, 200)

theta_outer = np.column_stack([t1_boundary, np.zeros(200), np.zeros(200)])

theta_inner = np.column_stack([t1_boundary, np.full(200, np.pi), np.zeros(200)])

X_outer = forward_kinematics(theta_outer)
X_inner = forward_kinematics(theta_inner)

theta_outer_pred = (best_model.predict(X_outer, verbose=0) * jointLimit)
theta_inner_pred = (best_model.predict(X_inner, verbose=0) * jointLimit)

X_outer_pred = forward_kinematics(theta_outer_pred)
X_inner_pred = forward_kinematics(theta_inner_pred)

outer_error = np.linalg.norm(X_outer - X_outer_pred, axis=1)
inner_error = np.linalg.norm(X_inner - X_inner_pred, axis=1)

print("\nBoundary Test")
print("Outer Boundary Mean Error:", np.mean(outer_error))
print("Outer Boundary Max Error:", np.max(outer_error))
print("Inner Boundary Mean Error:", np.mean(inner_error))
print("Inner Boundary Max Error", np.max(inner_error))

plt.figure(figsize=(10,10))

plt.scatter(X[:,0], X[:,1], s=1, alpha=0.1, label="Workspace")

plt.plot(X_outer[:,0], X_outer[:,1], label="Outer Boundary")
plt.plot(X_inner[:,0], X_inner[:,1], label="Inner Boundary")

plt.scatter(X_outer_pred[:,0], X_outer_pred[:,1], s=5, label="Outer Predictions")
plt.scatter(X_inner_pred[:,0], X_inner_pred[:,1], s=5, label="Inner Predictions")

plt.xlabel("x (m")
plt.ylabel("y (m)")
plt.title("Workspace Boundary Predictions")
plt.axis("equal")
plt.legend()
plt.grid()

# SAVE FIGURES

figure_dir = Path(__file__).resolve().parent / "figures"

figure_dir.mkdir(exist_ok=True)

for file in figure_dir.glob("figure_*.png"):
    file.unlink()

for i, num in enumerate(plt.get_fignums(), start=1):

    fig = plt.figure(num)

    fig.savefig(figure_dir / f"figure_{i:02d}.png", dpi=300, bbox_inches="tight")

print(f"Saveed {len(plt.get_fignums())} figures to {figure_dir}")

plt.show()





