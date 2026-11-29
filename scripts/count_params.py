"""Parameter counts for the ladder variants L0-L4 (weights=None, so no download).

Fusion design (Safura report 2.4.1 + review Sec. III-A):
  h_k = LayerNorm(Dense_d(GAP(backbone_k(x))))            k = 1 (MobileNetV3-L), 2 (EffNetV2-B3)
  L1: z = [h1; h2]                                        operator (1)
  L2: z = s * [h1; h2],  s = sigmoid(W2 relu(W1 [h1;h2]))  operator (2), SE r=16
  L3: z = w1 h1 + w2 h2, (w1,w2) = softmax(Wg [h1;h2])     operator (4)
  L4: SE then gate                                        (2) + (4)
  head: Dense(H, relu) -> Dropout -> Dense(4, softmax)
L4 uses H = 256; L1-L3 get the H that brings their total closest to L4.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
from keras import layers

D, R, H4, C, IMG = 512, 16, 256, 4, 224


def backbone(name):
    if name == "mnv3":
        return keras.applications.MobileNetV3Large(
            include_top=False, weights=None, input_shape=(IMG, IMG, 3),
            include_preprocessing=True)
    return keras.applications.EfficientNetV2B3(
        include_top=False, weights=None, input_shape=(IMG, IMG, 3),
        include_preprocessing=True)


def proj(x, tag):
    x = layers.GlobalAveragePooling2D(name=f"gap_{tag}")(x)
    x = layers.Dense(D, name=f"proj_{tag}")(x)
    return layers.LayerNormalization(name=f"ln_{tag}")(x)


def se(z):
    s = layers.Dense(z.shape[-1] // R, activation="relu", name="se_w1")(z)
    s = layers.Dense(z.shape[-1], activation="sigmoid", name="se_w2")(s)
    return layers.Multiply(name="se_scale")([z, s])


def gate(h1, h2):
    w = layers.Dense(2, activation="softmax", name="gate")(layers.Concatenate()([h1, h2]))
    w1 = layers.Lambda(lambda t: t[:, 0:1])(w)
    w2 = layers.Lambda(lambda t: t[:, 1:2])(w)
    return layers.Add()([layers.Multiply()([w1, h1]), layers.Multiply()([w2, h2])])


def head(z, hidden):
    z = layers.Dense(hidden, activation="relu", name="head_fc")(z)
    z = layers.Dropout(0.3)(z)
    return layers.Dense(C, activation="softmax", name="out")(z)


def build(variant, hidden):
    inp = keras.Input((IMG, IMG, 3))
    if variant in ("L0_mnv3", "L0_effv2"):
        b = backbone("mnv3" if variant == "L0_mnv3" else "effv2")
        return keras.Model(inp, head(proj(b(inp), "a"), hidden))
    b1, b2 = backbone("mnv3"), backbone("effv2")
    h1, h2 = proj(b1(inp), "mnv3"), proj(b2(inp), "effv2")
    cat = layers.Concatenate(name="cat")([h1, h2])
    if variant == "L1":
        z = cat
    elif variant == "L2":
        z = se(cat)
    elif variant in ("L3", "L4"):
        if variant == "L4":
            sc = se(cat)
            h1 = layers.Lambda(lambda t: t[:, :D])(sc)
            h2 = layers.Lambda(lambda t: t[:, D:])(sc)
        z = gate(h1, h2)
    return keras.Model(inp, head(z, hidden))


def count(m):
    return int(sum(keras.ops.size(w) for w in m.trainable_weights)), m.count_params()


if __name__ == "__main__":
    b1, b2 = backbone("mnv3"), backbone("effv2")
    print(f"MobileNetV3-Large (no top): {b1.count_params():,}  out ch {b1.output.shape[-1]}")
    print(f"EfficientNetV2-B3 (no top): {b2.count_params():,}  out ch {b2.output.shape[-1]}")
    print(f"Pair, no heads:             {b1.count_params() + b2.count_params():,}")
    target_tr, target_all = count(build("L4", H4))
    print(f"\nL4 (H={H4}): trainable {target_tr:,}  total {target_all:,}")
    rows = [("L4", H4, target_tr, target_all)]
    for v in ("L1", "L2", "L3"):
        best = None
        for h in range(64, 1025, 1):
            # head params are linear in h, so solve quickly via two probes
            pass
        tr_a, _ = count(build(v, 100)); tr_b, _ = count(build(v, 200))
        slope = (tr_b - tr_a) / 100
        h = round(100 + (target_tr - tr_a) / slope)
        tr, al = count(build(v, h))
        rows.append((v, h, tr, al))
        print(f"{v} (H={h}): trainable {tr:,}  total {al:,}  diff vs L4 {tr - target_tr:+,}")
    for v in ("L0_mnv3", "L0_effv2"):
        tr, al = count(build(v, H4))
        print(f"{v} (H={H4}): trainable {tr:,}  total {al:,}")
