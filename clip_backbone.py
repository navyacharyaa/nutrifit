"""CLIP ViT-B/32 image network (DataComp weights) in plain TensorFlow ops.

Written this way so it converts to a small TFLite file and the server keeps
needing only LiteRT. Weights: huggingface.co/timm/
vit_base_patch32_clip_224.datacompxl (Apache-2.0), saved as
datasets/clip/model.safetensors.
"""
import os

import tensorflow as tf
from safetensors.numpy import load_file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "datasets", "clip", "model.safetensors")
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
DIM, HEADS, DEPTH, TOKENS = 768, 12, 12, 50
FEATURES = DIM


def build_embed():
    """Returns a function from pixels in [0, 1], shape (n, 224, 224, 3), to features."""
    w = load_file(WEIGHTS_PATH)

    def dense(x, name):
        return tf.matmul(x, tf.constant(w[name + ".weight"].T)) + w[name + ".bias"]

    def norm(x, name):
        mean = tf.reduce_mean(x, -1, keepdims=True)
        var = tf.reduce_mean(tf.math.squared_difference(x, mean), -1, keepdims=True)
        return (x - mean) * tf.math.rsqrt(var + 1e-5) * w[name + ".weight"] + w[name + ".bias"]

    def attention(x, name):
        def split(part):
            return tf.transpose(tf.reshape(part, (-1, TOKENS, HEADS, DIM // HEADS)), (0, 2, 1, 3))
        q, k, v = (split(p) for p in tf.split(dense(x, name + ".qkv"), 3, -1))
        weights = tf.nn.softmax(tf.matmul(q, k, transpose_b=True) * (DIM // HEADS) ** -0.5)
        joined = tf.reshape(tf.transpose(tf.matmul(weights, v), (0, 2, 1, 3)), (-1, TOKENS, DIM))
        return dense(joined, name + ".proj")

    def embed(pixels):
        x = (pixels - MEAN) / STD
        x = tf.nn.conv2d(x, w["patch_embed.proj.weight"].transpose(2, 3, 1, 0), 32, "VALID")
        x = tf.reshape(x, (-1, TOKENS - 1, DIM))
        cls = tf.zeros_like(x[:, :1]) + w["cls_token"]
        x = norm(tf.concat([cls, x], 1) + w["pos_embed"], "norm_pre")
        for i in range(DEPTH):
            block = f"blocks.{i}"
            x = x + attention(norm(x, block + ".norm1"), block + ".attn")
            hidden = tf.nn.gelu(dense(norm(x, block + ".norm2"), block + ".mlp.fc1"))
            x = x + dense(hidden, block + ".mlp.fc2")
        return norm(x[:, 0], "norm")

    return embed
