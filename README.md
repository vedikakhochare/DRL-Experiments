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

