import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from keras import layers

with open("D://coursework//ondevice_ml//archive//train-images.idx3-ubyte", 'rb') as f1:
    x = f1.read(16)
    #print("magic number", x)
    y = f1.read()
    train_x = np.frombuffer(y,dtype=np.uint8).reshape(-1,28,28)

with open("D://coursework//ondevice_ml//archive//train-labels.idx1-ubyte", 'rb') as f3:
    x = f3.read(8)
    #print("magic number", x)
    y = f3.read()
    train_y = np.frombuffer(y,dtype=np.uint8).reshape(-1,1)

with open("D://coursework//ondevice_ml//archive//t10k-images.idx3-ubyte", 'rb') as f2:
    x = f2.read(16)
    #print("magic number", x)
    y = f2.read()
    test_x = np.frombuffer(y,dtype=np.uint8).reshape(-1,28,28)

with open("D://coursework//ondevice_ml//archive//t10k-labels.idx1-ubyte", 'rb') as f4:
    x = f4.read(8)
    #print("magic number", x)
    y = f4.read()
    test_y = np.frombuffer(y,dtype=np.uint8).reshape(-1,1)

# plt.imshow(train_x[0], cmap='gray')
# plt.title(f"Label: {train_y[0]}")
# plt.axis('off')
# plt.show()
print("x_train:", train_x.shape, train_x.dtype)
print("y_train:", train_y.shape, train_y.dtype)
print("x_test: ", test_x.shape)
print("y_test: ", test_y.shape)

train_x = train_x.astype('float32') /255
test_x = test_x.astype('float32') /255 #normalize

train_x = train_x.reshape(-1,28,28,1)
test_x = test_x.reshape(-1,28,28,1)

print(train_x.shape)

model = keras.Sequential()
model.add(keras.Input(shape=(28, 28, 1)))
model.add(layers.Conv2D(filters=32,kernel_size=(3,3),activation = 'relu'))
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Conv2D(filters=64,kernel_size=(3,3),activation = 'relu'))
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Flatten())
model.add(layers.Dense(units=64, activation='relu'))
model.add(layers.Dense(units=10, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    train_x, train_y,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

