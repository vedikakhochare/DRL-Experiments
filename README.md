# DRL-Experiments

## Exp 03 -  Explore Deep Learning Libraries
import numpy as np
import tensorflow as tf
import keras
import importlib.util

from keras.models import Sequential, Model
from keras.layers import Dense, Activation, Input

print("DEEP LEARNING LIBRARIES EXPLORATION")
print("-----------------------------------")

print("\nLibrary Versions:")
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("NumPy:", np.__version__)

print("\nAvailability of Deep Learning Libraries:")

libraries = ["tensorflow", "theano", "lasagne",
             "keras", "mxnet", "cntk"]

for library in libraries:
    status = "Installed" if importlib.util.find_spec(library) else "Not Installed"
    print(library, ":", status)

print("\nTensorFlow Information:")
print("Available Devices:", tf.config.list_physical_devices())

print("\nKeras Information:")
print("Keras Backend:", keras.backend.backend())

print("\nKERAS SEQUENTIAL MODEL")

model = Sequential([
    Dense(32, input_shape=(784,)),
    Activation('relu'),
    Dense(10),
    Activation('softmax')
])

model.summary()

print("\nSequential Model Layers:")

for layer in model.layers:
    print(layer.name, "-", layer.__class__.__name__)

print("\nKERAS FUNCTIONAL MODEL")

input_layer = Input(shape=(784,))
hidden_layer = Dense(32, activation='relu')(input_layer)
output_layer = Dense(10, activation='softmax')(hidden_layer)

functional_model = Model(
    inputs=input_layer,
    outputs=output_layer
)

functional_model.summary()

print("\nExperiment Completed Successfully!")
print("Deep Learning Libraries Explored.")
print("Sequential and Functional Models Created.")


# Exp 04 - To design and implement a CNN for Multiclass Object classification on image data.
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

print("Libraries Imported Successfully!")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("\nTraining Data Shape:", x_train.shape)
print("Testing Data Shape:", x_test.shape)

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print("\nData Preprocessing Completed!")
print("Training Images:", x_train.shape)
print("Testing Images:", x_test.shape)

plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i].reshape(28, 28), cmap='gray')
    plt.title("Digit: " + str(np.argmax(y_train[i])))
    plt.axis('off')

plt.tight_layout()
plt.show()

model = Sequential([

    # First Convolutional Layer
    Conv2D(32, (3, 3), activation='relu',
           input_shape=(28, 28, 1)),

    # First Max Pooling Layer
    MaxPooling2D(pool_size=(2, 2)),

    # Second Convolutional Layer
    Conv2D(64, (3, 3), activation='relu'),

    # Second Max Pooling Layer
    MaxPooling2D(pool_size=(2, 2)),

    # Dropout Layer
    Dropout(0.25),

    # Flatten Layer
    Flatten(),

    # Fully Connected Layer
    Dense(128, activation='relu'),

    # Dropout to prevent overfitting
    Dropout(0.5),

    # Output Layer for 10 digits
    Dense(10, activation='softmax')
])

print("\nCNN Model Architecture:")
model.summary()

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Compiled Successfully!")

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("\nCNN MODEL EVALUATION")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('CNN Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('CNN Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

predictions = model.predict(x_test[:10])

plt.figure(figsize=(12, 5))

for i in range(10):
    predicted_digit = np.argmax(predictions[i])
    actual_digit = np.argmax(y_test[i])

    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"Actual: {actual_digit}\nPredicted: {predicted_digit}")
    plt.axis('off')

plt.tight_layout()
plt.show()

print("\nExperiment Completed Successfully!")


# Exp 05 -  RNN USING LSTM FOR MULTICLASS TEXT CLASSIFICATION
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

print("Libraries Imported Successfully!")

num_words = 10000
max_length = 200

(x_train, y_train), (x_test, y_test) = keras.datasets.reuters.load_data(
    num_words=num_words
)

print("\nTraining samples :", len(x_train))
print("Testing samples  :", len(x_test))
print("Number of classes:", 46)

print("\nAll Reuters Classes:")

for i in range(46):
    print("Class:", i)

x_train = keras.utils.pad_sequences(
    x_train,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

x_test = keras.utils.pad_sequences(
    x_test,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

print("\nTraining data shape:", x_train.shape)
print("Testing data shape :", x_test.shape)

model = keras.Sequential([

    layers.Input(shape=(max_length,)),

    layers.Embedding(
        input_dim=num_words,
        output_dim=128
    ),

    layers.LSTM(128),

    layers.Dropout(0.5),

    layers.Dense(64, activation="relu"),

    layers.Dense(46, activation="softmax")
])

print("\nMODEL SUMMARY")
model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Compiled Successfully!")

print("\nTRAINING LSTM MODEL")

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\n==============================")
print("LSTM TEST RESULTS")
print("==============================")

print("Test Loss     :", test_loss)
print("Test Accuracy :", test_accuracy * 100, "%")

predictions = model.predict(x_test, verbose=0)

predicted_classes = np.argmax(predictions, axis=1)

print("\nFirst 10 Test Predictions")
print("--------------------------------")

for i in range(10):

    actual = y_test[i]
    predicted = predicted_classes[i]

    print("Actual:", actual, "| Predicted:", predicted)


word_index = keras.datasets.reuters.get_word_index()

def encode_text(text):

    words = text.lower().split()
    encoded = []

    for word in words:

        if word in word_index:

            index = word_index[word] + 3

            if index < num_words:
                encoded.append(index)
            else:
                encoded.append(2)

        else:
            encoded.append(2)

    encoded = keras.utils.pad_sequences(
        [encoded],
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    return encoded

sample_texts = [

    "oil prices increased because of higher demand",

    "the company reported higher profits this quarter",

    "government announced a new economic policy",

    "stock markets rose after strong business results",

    "the bank increased interest rates",

    "wheat production increased this year",

    "gold prices increased in international markets",

    "crude oil production decreased",

    "coffee exports increased significantly",

    "the company announced a new acquisition"

]

print("\n========================================")
print("CUSTOM TEXT CLASSIFICATION - LSTM")
print("========================================")

for text in sample_texts:

    sample = encode_text(text)

    prediction = model.predict(
        sample,
        verbose=0
    )

    predicted_class = np.argmax(prediction, axis=1)[0]

    confidence = np.max(prediction) * 100

    print("\nInput:")
    print(text)

    print("Predicted Class:", predicted_class)

    print("Confidence: {:.2f}%".format(confidence))


print("\n========================================")
print("ALL 46 REUTERS CLASS INDICES")
print("========================================")

for i in range(46):
    print(i, ": Reuters Class", i)


plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("LSTM Training and Validation Accuracy")

plt.legend()
plt.grid()
plt.show()
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("LSTM Training and Validation Loss")

plt.legend()
plt.grid()
plt.show()

print("\n========================================")
print("EXPERIMENT COMPLETED SUCCESSFULLY!")
print("RNN USING LSTM IMPLEMENTED")
print("========================================")

## 5b)To design and implement a RNN(Recurrent Neural Network) by using GRU layer for Multiclass Classification on text data.

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

num_words = 10000
max_length = 200

(x_train, y_train), (x_test, y_test) = keras.datasets.reuters.load_data(
    num_words=num_words
)

print("Training samples:", len(x_train))
print("Testing samples :", len(x_test))
print("Number of classes:", 46)


print("Minimum label:", np.min(y_train))
print("Maximum label:", np.max(y_train))


y_train = np.array(y_train, dtype="int32")
y_test = np.array(y_test, dtype="int32")


x_train = keras.utils.pad_sequences(
    x_train,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

x_test = keras.utils.pad_sequences(
    x_test,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

print("x_train shape:", x_train.shape)
print("y_train shape:", y_train.shape)


model = keras.Sequential([

    layers.Input(shape=(max_length,)),

    layers.Embedding(
        input_dim=num_words,
        output_dim=128
    ),

    layers.GRU(128),

    layers.Dropout(0.5),

    layers.Dense(
        64,
        activation="relu"
    ),

    layers.Dense(
        46,
        activation="softmax"
    )
])


model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nStarting training...\n")

history = model.fit(
    x_train,
    y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=1
)

print("\n==============================")
print("GRU TEST RESULTS")
print("==============================")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

predictions = model.predict(
    x_test,
    verbose=0
)

predicted_classes = np.argmax(
    predictions,
    axis=1
)

print("\nFirst 10 Predictions")
print("==============================")

for i in range(10):

    print(
        "Actual:",
        y_test[i],
        " Predicted:",
        predicted_classes[i]
    )


word_index = keras.datasets.reuters.get_word_index()

def encode_text(text):

    words = text.lower().split()

    encoded = []

    for word in words:

        if word in word_index:

            index = word_index[word] + 3

            if index < num_words:
                encoded.append(index)
            else:
                encoded.append(2)

        else:
            encoded.append(2)

    encoded = keras.utils.pad_sequences(
        [encoded],
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    return encoded


sample_texts = [

    "oil prices increased because of higher demand",

    "the company reported higher profits this quarter",

    "government announced a new economic policy",

    "gold prices increased in international markets",

    "wheat production increased this year"

]

print("\n================================")
print("CUSTOM TEXT PREDICTIONS")
print("================================")

for text in sample_texts:

    sample = encode_text(text)

    prediction = model.predict(
        sample,
        verbose=0
    )

    predicted_class = np.argmax(
        prediction,
        axis=1
    )[0]

    confidence = np.max(prediction) * 100

    print("\nInput Text:")
    print(text)

    print("Predicted Class:", predicted_class)

    print(
        "Confidence: {:.2f}%".format(
            confidence
        )
    )


plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("GRU Training and Validation Accuracy")

plt.legend()
plt.grid()

plt.show()

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GRU Training and Validation Loss")

plt.legend()
plt.grid()

plt.show()

print("\nGRU Experiment Completed Successfully!")

# Exp 06: MULTI-ARMED BANDIT USING EPSILON-GREEDY AGENT
import numpy as np
import matplotlib.pyplot as plt

print("Libraries Imported Successfully!")

true_rewards = [0.1, 0.3, 0.5, 0.7, 0.9]

n_arms = len(true_rewards)
n_steps = 1000
n_runs = 100

print("\nNumber of Arms:", n_arms)
print("Reward Probabilities:", true_rewards)


def epsilon_greedy(epsilon):

    avg_rewards = np.zeros(n_steps)
    optimal_actions = np.zeros(n_steps)
    cumulative_regret = np.zeros(n_steps)

    optimal_arm = np.argmax(true_rewards)

    for run in range(n_runs):

        Q = np.zeros(n_arms)
        counts = np.zeros(n_arms)

        total_reward = 0
        regret = 0

        for step in range(n_steps):

            if np.random.rand() < epsilon:
                action = np.random.randint(n_arms)

            else:
                action = np.argmax(Q)

            reward = np.random.binomial(
                1, true_rewards[action]
            )

            counts[action] += 1

            Q[action] += (reward - Q[action]) / counts[action]

            total_reward += reward
            avg_rewards[step] += reward

            if action == optimal_arm:
                optimal_actions[step] += 1

            regret += max(true_rewards) - true_rewards[action]
            cumulative_regret[step] += regret

    avg_rewards /= n_runs
    optimal_actions = (optimal_actions / n_runs) * 100
    cumulative_regret /= n_runs

    return avg_rewards, optimal_actions, cumulative_regret


epsilons = [0, 0.01, 0.1, 0.2]

results = {}

for epsilon in epsilons:

    results[epsilon] = epsilon_greedy(epsilon)

    print("\nEpsilon:", epsilon)
    print("Average Reward:", np.mean(results[epsilon][0]))
    print("Optimal Action Percentage:",
          np.mean(results[epsilon][1]))
    print("Final Cumulative Regret:",
          results[epsilon][2][-1])


plt.figure(figsize=(10, 5))

for epsilon in epsilons:

    plt.plot(
        np.cumsum(results[epsilon][0]),
        label="Epsilon = " + str(epsilon)
    )

plt.xlabel("Steps")
plt.ylabel("Cumulative Reward")
plt.title("Epsilon-Greedy: Cumulative Rewards")
plt.legend()
plt.grid()
plt.show()


plt.figure(figsize=(10, 5))

for epsilon in epsilons:

    plt.plot(
        results[epsilon][1],
        label="Epsilon = " + str(epsilon)
    )

plt.xlabel("Steps")
plt.ylabel("Optimal Action (%)")
plt.title("Optimal Action Selection Percentage")
plt.legend()
plt.grid()
plt.show()


plt.figure(figsize=(10, 5))

for epsilon in epsilons:

    plt.plot(
        results[epsilon][2],
        label="Epsilon = " + str(epsilon)
    )

plt.xlabel("Steps")
plt.ylabel("Cumulative Regret")
plt.title("Epsilon-Greedy: Cumulative Regret")
plt.legend()
plt.grid()
plt.show()


print("\n========== PERFORMANCE COMPARISON ==========")

print("Epsilon | Average Reward | Optimal Action (%)")

for epsilon in epsilons:

    avg_reward = np.mean(results[epsilon][0])
    optimal_percentage = np.mean(results[epsilon][1])

    print(
        epsilon, " | ",
        round(avg_reward, 4), " | ",
        round(optimal_percentage, 2)
    )

print("\nExperiment Completed Successfully!")


# Exp 07 - MDP returns and discount factor, rewards 
import numpy as np
import matplotlib.pyplot as plt
import keras
print("Keras Version:", keras.__version__)

rewards = [10, 5, 2, 8, 4]
print("\nRewards received:")
print(rewards)

def calculate_return(rewards, gamma):
"""
Calculate discounted return.
G = R1 + gamma*R2 + gamma^2*R3 + ...
Parameters:
rewards : list of rewards
gamma : discount factor

Returns:
total discounted return
"""
total_return = 0
for t, reward in enumerate(rewards):
total_return += (gamma ** t) * reward
return total_return

undiscounted_return = calculate_return(rewards, 1.0)
print("\n------------------------------------------")
print("UNDISCOUNTED RETURN")
print("------------------------------------------")
print("Gamma = 1.0")
print("Return =", undiscounted_return)

gamma = 0.9
discounted_return = calculate_return(rewards, gamma)
print("\n------------------------------------------")
print("DISCOUNTED RETURN")
print("------------------------------------------")
print("Gamma =", gamma)
print("Return =", round(discounted_return, 4))


print("\n------------------------------------------")
print("STEP-BY-STEP CALCULATION")
print("------------------------------------------")
total = 0
for t, reward in enumerate(rewards):
discounted_reward = (gamma ** t) * reward
print(
"Time =", t,
"| Reward =", reward,
"| Discounted Reward =", round(discounted_reward, 4)
)
total += discounted_reward
print("\nTotal Discounted Return =", round(total, 4))

gammas = [0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
returns = []
print("\n------------------------------------------")
print("EFFECT OF DISCOUNT FACTOR")
print("------------------------------------------")
print("Gamma\t\tReturn")
print("------------------------------------------")
for gamma in gammas:
G = calculate_return(rewards, gamma)

returns.append(G)
print(f"{gamma:.2f}\t\t{G:.4f}")

print("\n------------------------------------------")
print("RESULT TABLE")
print("------------------------------------------")
print("+----------------+----------------+")
print("| Discount Factor| Return |")
print("+----------------+----------------+")
for gamma, G in zip(gammas, returns):
print(f"| {gamma:<14.2f} | {G:<14.4f} |")
print("+----------------+----------------+")

plt.figure(figsize=(8, 5))
plt.plot(
gammas,
returns,
marker='o',
linestyle='-',
color='blue',
linewidth=2,
markersize=7
)
plt.xlabel("Discount Factor (γ)")
plt.ylabel("Return")

plt.title("Effect of Discount Factor on Return")
plt.grid(True)
plt.show()

time_steps = np.arange(len(rewards))
plt.figure(figsize=(8, 5))
plt.bar(
time_steps,
rewards,
color='orange'
)
plt.xlabel("Time Step")
plt.ylabel("Reward")
plt.title("Reward Sequence")
plt.xticks(time_steps)
plt.grid(axis='y')
plt.show()

print("\n------------------------------------------")
print("INTERPRETATION")
print("------------------------------------------")
print("Gamma = 0:")
print("Only the immediate reward is considered.")

print("\nGamma = 0.5:")
print("Future rewards are considered but have less importance.")
print("\nGamma = 0.9:")
print("Future rewards have significant importance.")
print("\nGamma = 1:")
print("All rewards are considered equally without discounting.")

print("\n==========================================")
print("FINAL RESULT")
print("==========================================")
print("Rewards:", rewards)
print(
"Undiscounted Return (Gamma = 1):",
round(undiscounted_return, 4)
)
print(
"Discounted Return (Gamma = 0.9):",
round(discounted_return, 4)
)
print("\nObservation:")
print(
"As the discount factor increases, "
"future rewards receive greater importance."
)
print("\nExperiment completed successfully.")

# Exp 08 - MDP value policy and iteration

import numpy as np

states = [(r, c) for r in range(3) for c in range(3)]
actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
terminal_states = {(2, 2)}

def get_transitions(state, action):
    if state in terminal_states:
        return [(1.0, state, 0)]

    r, c = state

    if action == 'UP':
        next_state = (max(r-1, 0), c)
    elif action == 'DOWN':
        next_state = (min(r+1, 2), c)
    elif action == 'LEFT':
        next_state = (r, max(c-1, 0))
    else:
        next_state = (r, min(c+1, 2))

    reward = 10 if next_state == (2, 2) else -1

    return [(1.0, next_state, reward)]


gamma = 0.9
theta = 1e-6
V = {state: 0.0 for state in states}
policy = {state: np.random.choice(actions) for state in states}


def value_iteration(V, theta, gamma):
    iteration = 0

    while True:
        delta = 0
        new_V = V.copy()

        for state in states:
            if state in terminal_states:
                continue

            values = []

            for action in actions:
                value = sum(
                    prob * (reward + gamma * V[next_state])
                    for prob, next_state, reward in get_transitions(state, action)
                )
                values.append(value)

            new_V[state] = max(values)
            delta = max(delta, abs(V[state] - new_V[state]))

        V = new_V
        iteration += 1

        if delta < theta:
            print("Value Iteration converged in", iteration, "cycles.")
            break

    return V


def extract_policy(V, gamma):
    optimal_policy = {}

    for state in states:
        if state in terminal_states:
            optimal_policy[state] = "GOAL"
            continue

        values = {}

        for action in actions:
            values[action] = sum(
                prob * (reward + gamma * V[next_state])
                for prob, next_state, reward in get_transitions(state, action)
            )

        optimal_policy[state] = max(values, key=values.get)

    return optimal_policy


def policy_evaluation(policy, V, theta, gamma):
    while True:
        delta = 0
        new_V = V.copy()

        for state in states:
            if state in terminal_states:
                continue

            action = policy[state]

            value = sum(
                prob * (reward + gamma * V[next_state])
                for prob, next_state, reward in get_transitions(state, action)
            )

            new_V[state] = value
            delta = max(delta, abs(V[state] - value))

        V = new_V

        if delta < theta:
            break

    return V


def policy_iteration(policy, V, theta, gamma):
    iteration = 0

    while True:
        V = policy_evaluation(policy, V, theta, gamma)
        policy_stable = True

        for state in states:
            if state in terminal_states:
                continue

            old_action = policy[state]

            values = {}

            for action in actions:
                values[action] = sum(
                    prob * (reward + gamma * V[next_state])
                    for prob, next_state, reward in get_transitions(state, action)
                )

            policy[state] = max(values, key=values.get)

            if old_action != policy[state]:
                policy_stable = False

        iteration += 1

        if policy_stable:
            print("Policy Iteration converged in", iteration, "cycles.")
            break

    return policy, V


optimal_V = value_iteration(V.copy(), theta, gamma)
best_policy = extract_policy(optimal_V, gamma)

print("\nOptimal Values using Value Iteration:")
for state in states:
    print(state, ":", round(optimal_V[state], 2))

print("\nOptimal Policy using Value Iteration:")
for state in states:
    print(state, ":", best_policy[state])


optimal_policy_pi, optimal_V_pi = policy_iteration(
    policy.copy(), V.copy(), theta, gamma
)

print("\nOptimal Policy using Policy Iteration:")
for state in states:
    print(state, ":", optimal_policy_pi[state])

print("\nOptimal Values using Policy Iteration:")
for state in states:
    print(state, ":", round(optimal_V_pi[state], 2))

print("\nExperiment Completed Successfully!")
