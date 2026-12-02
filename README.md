# DRL-Experiments

# Exp 03 -  Explore Deep Learning Libraries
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

# Step 9: Final Result
print("\nExperiment Completed Successfully!")
print("Deep Learning Libraries Explored.")
print("Sequential and Functional Models Created.")
