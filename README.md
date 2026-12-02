# DRL-Experiments
# Exp 03 -  Explore Deep Learning Libraries

# Step 1: Import Libraries
import numpy as np
import tensorflow as tf
import keras
import importlib.util

from keras.models import Sequential, Model
from keras.layers import Dense, Activation, Input

print("DEEP LEARNING LIBRARIES EXPLORATION")
print("-----------------------------------")

# Step 2: Display Library Versions
print("\nLibrary Versions:")
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("NumPy:", np.__version__)

# Step 3: Explore Different Deep Learning Libraries
print("\nAvailability of Deep Learning Libraries:")

libraries = ["tensorflow", "theano", "lasagne",
             "keras", "mxnet", "cntk"]

for library in libraries:
    status = "Installed" if importlib.util.find_spec(library) else "Not Installed"
    print(library, ":", status)

# Step 4: Explore TensorFlow
print("\nTensorFlow Information:")
print("Available Devices:", tf.config.list_physical_devices())

# Step 5: Explore Keras
print("\nKeras Information:")
print("Keras Backend:", keras.backend.backend())

# Step 6: Create Keras Sequential Model
print("\nKERAS SEQUENTIAL MODEL")

model = Sequential([
    Dense(32, input_shape=(784,)),
    Activation('relu'),
    Dense(10),
    Activation('softmax')
])

model.summary()

# Step 7: Display Model Configuration
print("\nSequential Model Layers:")

for layer in model.layers:
    print(layer.name, "-", layer.__class__.__name__)

# Step 8: Create Keras Functional Model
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
