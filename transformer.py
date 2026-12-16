"""One Transformer encoder block for rows of student data, using NumPy."""

import numpy as np
from sklearn.model_selection import train_test_split

WIDTH = 16
HEADS = 2
HEAD_SIZE = WIDTH // HEADS


def normalize(x):
    """Normalize the embedding coordinates of each token."""
    centered = x - x.mean(axis=-1, keepdims=True)
    scale = np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
    return centered / scale, scale


def norm_gradient(grad, normalized, scale):
    """Derivative of layer normalization including the mean and variance terms."""
    projection = (grad * normalized).mean(axis=-1, keepdims=True)
    return (grad - grad.mean(axis=-1, keepdims=True) - normalized * projection) / scale


class TabularTransformer:
    """Encode a student row as feature tokens and predict one risk score."""

    def __init__(self, columns, seed=42):
        self.rng = np.random.default_rng(seed)

        def weights(inputs, outputs):
            return self.rng.normal(size=(inputs, outputs)) / np.sqrt(inputs)

        self.params = {
            "feature": weights(columns, WIDTH),
            "value": weights(columns, WIDTH),
            "cls": weights(1, WIDTH) * 0.1,
            "q": weights(WIDTH, WIDTH),
            "k": weights(WIDTH, WIDTH),
            "v": weights(WIDTH, WIDTH),
            "mix": weights(WIDTH, WIDTH),
            "hidden": weights(WIDTH, 32),
            "output": weights(32, WIDTH),
            "readout": weights(WIDTH, 1),
            "bias": np.zeros(1),
        }

    def forward(self, X, training=False):
        """Return logits; save intermediate values only during training."""
        params = self.params
        # Each encoded column has its own embedding, even when its value is zero.
        feature_tokens = params["feature"] + X[:, :, None] * params["value"]
        class_token = np.broadcast_to(params["cls"], (len(X), 1, WIDTH))
        tokens = np.concatenate([class_token, feature_tokens], axis=1)

        def split_heads(x):
            # Shape: students, heads, tokens, coordinates per head.
            return x.reshape(len(X), -1, HEADS, HEAD_SIZE).transpose(0, 2, 1, 3)

        # Only the first output token reaches the classifier. In a single
        # layer the other query rows can be skipped without changing it.
        query = split_heads(class_token @ params["q"])
        keys = split_heads(tokens @ params["k"])
        values = split_heads(tokens @ params["v"])
        logits = (query @ keys.swapaxes(-1, -2)) / np.sqrt(HEAD_SIZE)
        attention = np.exp(logits - logits.max(axis=-1, keepdims=True))
        attention /= attention.sum(axis=-1, keepdims=True)
        context = (attention @ values).reshape(len(X), WIDTH)
        state, attention_scale = normalize(params["cls"] + context @ params["mix"])
        hidden = np.maximum(0, state @ params["hidden"])
        dropout_mask = 1
        if training:
            dropout_mask = (self.rng.random(hidden.shape) >= 0.1) / 0.9
        final, output_scale = normalize(state + (hidden * dropout_mask) @ params["output"])
        scores = (final @ params["readout"]).ravel() + params["bias"]
        if training:
            self.cache = (
                X,
                tokens,
                query,
                keys,
                values,
                attention,
                context,
                state,
                attention_scale,
                hidden,
                dropout_mask,
                final,
                output_scale,
            )
        return scores

    def backward(self, error):
        """Backpropagate the loss through the classification token."""
        (
            X,
            tokens,
            query,
            keys,
            values,
            attention,
            context,
            state,
            attention_scale,
            hidden,
            dropout_mask,
            final,
            output_scale,
        ) = self.cache
        params = self.params
        grad = {"bias": np.array([error.sum()]), "readout": final.T @ error[:, None]}
        residual = norm_gradient(
            error[:, None] @ params["readout"].T, final, output_scale
        )
        grad["output"] = (hidden * dropout_mask).T @ residual
        active = (residual @ params["output"].T) * dropout_mask * (hidden > 0)
        grad["hidden"] = state.T @ active
        mixed = norm_gradient(
            residual + active @ params["hidden"].T, state, attention_scale
        )
        grad["mix"] = context.T @ mixed

        # Differentiate the weighted average and then the softmax in each head.
        upstream = (mixed @ params["mix"].T).reshape(len(X), HEADS, 1, HEAD_SIZE)
        d_values = attention.swapaxes(-1, -2) @ upstream
        d_attention = upstream @ values.swapaxes(-1, -2)
        average = (attention * d_attention).sum(axis=-1, keepdims=True)
        d_logits = attention * (d_attention - average) / np.sqrt(HEAD_SIZE)
        d_query = (d_logits @ keys).reshape(len(X), WIDTH)
        d_keys = d_logits.swapaxes(-1, -2) @ query
        grad["q"] = params["cls"].T @ d_query.sum(axis=0, keepdims=True)
        d_tokens = np.zeros_like(tokens)
        for name, derivative in [("k", d_keys), ("v", d_values)]:
            joined = derivative.transpose(0, 2, 1, 3).reshape(tokens.shape)
            grad[name] = tokens.reshape(-1, WIDTH).T @ joined.reshape(-1, WIDTH)
            d_tokens += joined @ params[name].T
        d_cls = mixed + d_query @ params["q"].T + d_tokens[:, 0]
        grad["cls"] = d_cls.sum(axis=0, keepdims=True)
        grad["feature"] = d_tokens[:, 1:].sum(axis=0)
        grad["value"] = (d_tokens[:, 1:] * X[:, :, None]).sum(axis=0)
        return grad

    def fit(self, X, y):
        """Train with weighted binary loss and restore the best validation epoch."""
        train_rows, valid_rows = train_test_split(
            np.arange(len(y)), test_size=0.2, stratify=y, random_state=42
        )
        # Give the two classes equal total weight in the training loss.
        counts = np.bincount(y[train_rows])
        class_weights = len(train_rows) / (2 * counts)
        first_moment = {name: 0 for name in self.params}
        second_moment = first_moment.copy()
        best_loss = np.inf
        step = 0
        for epoch in range(60):
            order = self.rng.permutation(train_rows)
            for start in range(0, len(order), 64):
                batch = order[start : start + 64]
                labels = y[batch]
                scores = self.forward(X[batch], training=True)
                error = (1 / (1 + np.exp(-scores)) - labels) * class_weights[labels]
                gradients = self.backward(error / len(batch))
                # The Adam optimizer tracks each gradient and its square to adjust the step size.
                step += 1
                for name, gradient in gradients.items():
                    first_moment[name] = 0.9 * first_moment[name] + 0.1 * gradient
                    second_moment[name] = (
                        0.999 * second_moment[name] + 0.001 * gradient**2
                    )
                    mean = first_moment[name] / (1 - 0.9**step)
                    mean_square = second_moment[name] / (1 - 0.999**step)
                    self.params[name] -= 0.003 * mean / (np.sqrt(mean_square) + 1e-8)

            scores = self.forward(X[valid_rows])
            loss = np.logaddexp(0, scores) - y[valid_rows] * scores
            valid_loss = np.mean(class_weights[y[valid_rows]] * loss)
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_epoch = epoch
                best_params = {k: v.copy() for k, v in self.params.items()}
            elif epoch - best_epoch >= 8:
                break
        self.params = best_params
        return self

    def predict_risk(self, X):
        """Convert logits to scores between zero and one."""
        return 1 / (1 + np.exp(-self.forward(X)))
