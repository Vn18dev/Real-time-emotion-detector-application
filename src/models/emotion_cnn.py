"""CNN architecture for 48x48 grayscale facial emotion recognition."""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from src.config import INPUT_SHAPE, LEARNING_RATE, NUM_CLASSES


def _conv_block(
    x: tf.Tensor,
    filters: int,
    dropout_rate: float = 0.25,
    block_name: str = "block",
) -> tf.Tensor:
    """Two 3x3 Conv2D+BN+ReLU layers followed by MaxPooling2D and SpatialDropout."""
    x = layers.Conv2D(
        filters, (3, 3), padding="same", use_bias=False, name=f"{block_name}_conv1"
    )(x)
    x = layers.BatchNormalization(name=f"{block_name}_bn1")(x)
    x = layers.Activation("relu", name=f"{block_name}_relu1")(x)

    x = layers.Conv2D(
        filters, (3, 3), padding="same", use_bias=False, name=f"{block_name}_conv2"
    )(x)
    x = layers.BatchNormalization(name=f"{block_name}_bn2")(x)
    x = layers.Activation("relu", name=f"{block_name}_relu2")(x)

    x = layers.MaxPooling2D(pool_size=(2, 2), name=f"{block_name}_pool")(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate, name=f"{block_name}_drop")(x)
    return x


def build_emotion_cnn(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """Build and compile the 4-block CNN for 7-class facial emotion classification."""
    inputs = layers.Input(shape=input_shape, name="face_input")

    x = _conv_block(inputs, filters=32, dropout_rate=0.20, block_name="b1")
    x = _conv_block(x, filters=64, dropout_rate=0.25, block_name="b2")
    x = _conv_block(x, filters=128, dropout_rate=0.30, block_name="b3")
    x = _conv_block(x, filters=256, dropout_rate=0.35, block_name="b4")

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, use_bias=False, name="fc1")(x)
    x = layers.BatchNormalization(name="fc1_bn")(x)
    x = layers.Activation("relu", name="fc1_relu")(x)
    x = layers.Dropout(0.5, name="fc1_drop")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EmotionCNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
