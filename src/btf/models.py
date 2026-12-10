"""The ablation ladder (protocol, Models): L0-M, L0-E, soft voting (SV), L1 concatenation, L2 SE attention,
L3 branch gate, L4 SE + gate. Two-branch variants have ~17.34 M trainable parameters (head width H chosen so).

    h_k = LN(W_k GAP(f_k(x)) + b_k)                       k = M (MobileNetV3-Large), E (EfficientNetV2-B3)
    L2:  [h_M; h_E] <- s * [h_M; h_E],  s = sigmoid(W2 relu(W1 [h_M; h_E]))   (SE, r = 16)
    L3:  (w_M, w_E) = softmax(W_g [h_M; h_E]),  z = w_M h_M + w_E h_E      (W_g = 0 at start: 0.5 / 0.5)
    L4:  SE, then the gate on the re-weighted halves
    head: Dense(H, relu) -> Dropout -> Dense(4) -> softmax (float32 under mixed precision)

Custom layers replace Lambda layers so models save and load cleanly.
"""
from __future__ import annotations

import keras
from keras import layers, ops

D, R, IMG, N_CLASSES = 512, 16, 224, 4
HIDDEN = {"L0_mnv3": 256, "L0_effv2": 256, "L1": 259, "L2": 131, "L3": 512, "L4": 256}
PROTOCOL_TRAINABLE = {"L0_mnv3": 3_597_364, "L0_effv2": 13_741_730, "L1": 17_340_897, "L2": 17_341_345,
                      "L3": 17_341_140, "L4": 17_340_948}
BACKBONE_LAYER = {"mnv3": "backbone_mnv3", "effv2": "backbone_effv2"}


@keras.saving.register_keras_serializable(package="btf")
class SEScale(layers.Layer):
    """Squeeze-and-excitation over a feature vector: x * sigmoid(W2 relu(W1 x))."""

    def __init__(self, ratio: int = R, **kw):
        super().__init__(**kw)
        self.ratio = ratio

    def build(self, input_shape):
        c = int(input_shape[-1])
        self.w1 = layers.Dense(c // self.ratio, activation="relu", name="w1")
        self.w2 = layers.Dense(c, activation="sigmoid", name="w2")
        self.w1.build(input_shape)
        self.w2.build((input_shape[0], c // self.ratio))

    def call(self, x):
        return x * self.w2(self.w1(x))

    def get_config(self):
        return {**super().get_config(), "ratio": self.ratio}


@keras.saving.register_keras_serializable(package="btf")
class BranchGate(layers.Layer):
    """Per-image softmax gate over two branches; weights start at 0.5 / 0.5 (zero kernel and bias).
    Returns [z, w] with z = w_M h_M + w_E h_E and w = (w_M, w_E)."""

    def build(self, input_shape):
        d = int(input_shape[0][-1])
        self.dense = layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros", name="gate_dense")
        self.dense.build((input_shape[0][0], 2 * d))

    def call(self, inputs):
        h1, h2 = inputs
        w = ops.softmax(self.dense(ops.concatenate([h1, h2], axis=-1)), axis=-1)
        return [w[:, 0:1] * h1 + w[:, 1:2] * h2, w]

    def compute_output_shape(self, input_shape):
        return [input_shape[0], (input_shape[0][0], 2)]


@keras.saving.register_keras_serializable(package="btf")
class SplitHalves(layers.Layer):
    def call(self, x):
        d = ops.shape(x)[-1] // 2
        return [x[:, :d], x[:, d:]]

    def compute_output_shape(self, input_shape):
        d = input_shape[-1] // 2
        return [(input_shape[0], d), (input_shape[0], d)]


def backbone(name: str, weights: str | None = "imagenet") -> keras.Model:
    kw = dict(include_top=False, weights=weights, input_shape=(IMG, IMG, 3), include_preprocessing=True)
    m = (keras.applications.MobileNetV3Large(**kw) if name == "mnv3" else keras.applications.EfficientNetV2B3(**kw))
    m.name = BACKBONE_LAYER[name]
    return m


def _proj(x, tag):
    x = layers.GlobalAveragePooling2D(name=f"gap_{tag}")(x)
    x = layers.Dense(D, name=f"proj_{tag}")(x)
    return layers.LayerNormalization(name=f"ln_{tag}")(x)


def _head(z, hidden, dropout):
    z = layers.Dense(hidden, activation="relu", name="head_fc")(z)
    z = layers.Dropout(dropout, name="head_dropout")(z)
    z = layers.Dense(N_CLASSES, name="logits")(z)
    return layers.Activation("softmax", dtype="float32", name="probs")(z)


def build(variant: str, dropout: float = 0.3, weights: str | None = "imagenet", hidden: int | None = None) -> keras.Model:
    """Images in [0, 255], shape (224, 224, 3); each backbone normalises internally."""
    hidden = hidden or HIDDEN[variant]
    inp = keras.Input((IMG, IMG, 3), name="image")
    if variant in ("L0_mnv3", "L0_effv2"):
        b = backbone("mnv3" if variant == "L0_mnv3" else "effv2", weights)
        return keras.Model(inp, _head(_proj(b(inp), "a"), hidden, dropout), name=variant)
    b1, b2 = backbone("mnv3", weights), backbone("effv2", weights)
    h1, h2 = _proj(b1(inp), "mnv3"), _proj(b2(inp), "effv2")
    cat = layers.Concatenate(name="cat")([h1, h2])
    if variant == "L1":
        z = cat
    elif variant == "L2":
        z = SEScale(name="se")(cat)
    elif variant in ("L3", "L4"):
        if variant == "L4":
            h1, h2 = SplitHalves(name="split")(SEScale(name="se")(cat))
        z, _ = BranchGate(name="gate")([h1, h2])
    else:
        raise ValueError(variant)
    return keras.Model(inp, _head(z, hidden, dropout), name=variant)


def gate_model(model: keras.Model) -> keras.Model:
    """Same input, outputs the gate weights (w_M, w_E) of an L3/L4 model."""
    return keras.Model(model.input, model.get_layer("gate").output[1])


def trainable_count(model: keras.Model) -> int:
    return int(sum(int(ops.size(w)) for w in model.trainable_weights))


def set_backbones_trainable(model: keras.Model, trainable: bool) -> None:
    """Stage 1: backbones frozen. Stage 2: all backbone layers trainable, batch norm kept in inference mode
    (in Keras 3 a BatchNormalization layer with trainable=False runs in inference mode)."""
    for name in BACKBONE_LAYER.values():
        try:
            b = model.get_layer(name)
        except ValueError:
            continue
        b.trainable = trainable
        if trainable:
            for layer in b.layers:
                if isinstance(layer, layers.BatchNormalization):
                    layer.trainable = False
