import numpy as np

x = np.random.rand(5, 5)
print(x.shape)
x = x[:, :, np.newaxis]
print(x.shape)
