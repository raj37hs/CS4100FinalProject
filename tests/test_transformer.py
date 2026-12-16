import copy

import numpy as np

from transformer import TabularTransformer


def test_gradients():
    """Check each parameter group against a small numerical change in loss."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(4, 3))
    y = np.array([1, 0, 1, 0])
    model = TabularTransformer(3)
    # Reuse the dropout mask on both sides of the finite difference.
    state = copy.deepcopy(model.rng.bit_generator.state)

    def loss():
        model.rng.bit_generator.state = state
        scores = model.forward(X, training=True)
        return np.mean(np.logaddexp(0, scores) - y * scores)

    scores = model.forward(X, training=True)
    gradients = model.backward((1 / (1 + np.exp(-scores)) - y) / len(y))
    for name, param in model.params.items():
        direction = rng.normal(size=param.shape)
        direction /= np.linalg.norm(direction)
        original = param.copy()
        delta = 1e-6
        param[:] = original + delta * direction
        plus = loss()
        param[:] = original - delta * direction
        minus = loss()
        param[:] = original
        numerical_gradient = (plus - minus) / (2 * delta)
        analytic_gradient = (gradients[name] * direction).sum()
        np.testing.assert_allclose(
            analytic_gradient, numerical_gradient, atol=1e-7, err_msg=name
        )


def test_prediction_is_independent_of_other_students():
    model = TabularTransformer(3)
    X = np.array([[0, 1, 0], [1, 0, 1]])
    scores = model.predict_risk(X)
    assert np.all((scores >= 0) & (scores <= 1))
    np.testing.assert_allclose(scores[:1], model.predict_risk(X[:1]))
