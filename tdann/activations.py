# numpy forward passes for stored MLPs and the mnist_cnn layout

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def mlp_activations(Ws, bs, X):
    # activations after each layer (ReLU hidden layers, raw logits last)
    outs, h = [], np.asarray(X, dtype=float)
    for k, (W, b) in enumerate(zip(Ws, bs, strict=True)):
        h = h @ W + b
        if k < len(Ws) - 1:
            h = np.maximum(h, 0)
        outs.append(h)
    return outs


def _conv_relu_pool(x, W, b, k=5):
    # conv (valid), ReLU and 2x2 max pool: (n, C, H, W) -> (n, C_out, H', W')
    n, c, h, w = x.shape
    patches = sliding_window_view(x, (k, k), axis=(2, 3))  # (n, C, H-k+1, W-k+1, k, k)
    patches = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n, h - k + 1, w - k + 1, c * k * k)
    y = np.maximum(patches @ W + b, 0)  # (n, H', W', C_out)
    hh, ww = y.shape[1] // 2, y.shape[2] // 2
    y = y[:, : 2 * hh, : 2 * ww].reshape(n, hh, 2, ww, 2, -1).max(axis=(2, 4))
    return y.transpose(0, 3, 1, 2)


def cnn_activations(Ws, bs, X, n_conv=2, k=5):
    # activations after each layer of the mnist_cnn, X shape (n, 1, 28, 28)
    outs, h = [], np.asarray(X, dtype=float)
    for W, b in zip(Ws[:n_conv], bs[:n_conv], strict=True):
        h = _conv_relu_pool(h, W, b, k)
        outs.append(h)
    dense = mlp_activations(Ws[n_conv:], bs[n_conv:], h.reshape(len(h), -1))
    return outs + dense


def network_activations(Ws, bs, X, is_cnn):
    return cnn_activations(Ws, bs, X) if is_cnn else mlp_activations(Ws, bs, X)


def accuracy(Ws, bs, X, y, is_cnn=False):
    return float((network_activations(Ws, bs, X, is_cnn)[-1].argmax(axis=1) == y).mean())
