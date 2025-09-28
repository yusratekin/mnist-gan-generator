# %% MNIST GAN — temiz sürüm
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Reshape, Flatten, Conv2D, Conv2DTranspose,
    BatchNormalization, LeakyReLU
)
from tensorflow.keras.optimizers import Adam

# ------------------------- veri hazırlık -------------------------
# Generator çıkışı 'tanh' olduğundan gerçek veriyi [-1, 1]'e ölçekliyoruz
(x_train, _), _ = mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_train = (x_train - 0.5) * 2.0              # [-1, 1]
x_train = np.expand_dims(x_train, -1)        # (60000, 28, 28, 1)

# ------------------------- modeller -------------------------
z_dim = 100  # latent vektör boyutu

def build_discriminator():
    model = Sequential()
    model.add(Conv2D(64, 3, strides=2, padding="same", input_shape=(28, 28, 1)))
    model.add(LeakyReLU(0.2))
    model.add(Conv2D(128, 3, strides=2, padding="same"))
    model.add(LeakyReLU(0.2))
    model.add(Flatten())
    model.add(Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer=Adam(0.0002, 0.5), metrics=["accuracy"])
    return model

def build_generator():
    model = Sequential()
    model.add(Dense(7 * 7 * 128, input_dim=z_dim))
    model.add(LeakyReLU(0.2))
    model.add(Reshape((7, 7, 128)))
    model.add(BatchNormalization())
    model.add(Conv2DTranspose(64, 3, strides=2, padding="same"))
    model.add(LeakyReLU(0.2))
    model.add(BatchNormalization())
    model.add(Conv2DTranspose(1, 3, strides=2, padding="same", activation="tanh"))  # 28x28x1
    return model

def build_gan(generator, discriminator):
    # GAN derlenirken D dondurulur; ardından tekrar açılır
    discriminator.trainable = False
    gan = Sequential([generator, discriminator])
    gan.compile(loss="binary_crossentropy", optimizer=Adam(0.0002, 0.5))
    discriminator.trainable = True
    return gan

D = build_discriminator()
G = build_generator()
GAN = build_gan(G, D)
print(GAN.summary())

# ------------------------- görselleştirme -------------------------
def plot_generated_images(generator, epoch, examples=10, dim=(1, 10)):
    """Latent gürültüden örnek üret ve görselleştir."""
    noise = np.random.normal(0, 1, (examples, z_dim))
    gen_images = generator.predict(noise, verbose=0)

    # Görsel için [-1,1] -> [0,1]
    gen_images = 0.5 * gen_images + 0.5

    plt.figure(figsize=(dim[1], dim[0]))
    for i in range(gen_images.shape[0]):
        plt.subplot(dim[0], dim[1], i + 1)
        plt.imshow(gen_images[i, :, :, 0], cmap="gray")
        plt.axis("off")
    plt.tight_layout()
    plt.suptitle(f"Generated Samples — epoch {epoch}", y=1.02, fontsize=12)
    plt.show()

# ------------------------- eğitim -------------------------
epochs = 10000
batch_size = 64
half_batch = batch_size // 2

for epoch in tqdm(range(epochs), desc="Training Process"):
    # --- D: yarı gerçek + yarı sahte ---
    idx = np.random.randint(0, x_train.shape[0], half_batch)
    real_images = x_train[idx]
    real_labels = np.ones((half_batch, 1))

    noise = np.random.normal(0, 1, (half_batch, z_dim))
    fake_images = G.predict(noise, verbose=0)
    fake_labels = np.zeros((half_batch, 1))

    d_loss_real = D.train_on_batch(real_images, real_labels)  # [loss, acc]
    d_loss_fake = D.train_on_batch(fake_images, fake_labels)  # [loss, acc]
    d_loss = 0.5 * (d_loss_real[0] + d_loss_fake[0])
    d_acc  = 0.5 * (d_loss_real[1] + d_loss_fake[1])

    # --- G: D'yi kandırmaya çalış (etiket=1) ---
    noise = np.random.normal(0, 1, (batch_size, z_dim))
    valid_y = np.ones((batch_size, 1))
    g_loss = GAN.train_on_batch(noise, valid_y)

    if epoch % 100 == 0:
        print(f"\nEpoch {epoch}/{epochs}  D loss: {d_loss:.4f}  D acc: {d_acc*100:.2f}%  G loss: {g_loss:.4f}")

    # örnek görselleri periyodik göster
    if epoch % 1000 == 0:
        plot_generated_images(G, epoch, examples=10, dim=(1, 10))

# eğitim sonunda da bir kez göster
plot_generated_images(G, epochs, examples=10, dim=(1, 10))
