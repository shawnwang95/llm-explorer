(() => {
  "use strict";

  function defaults() {
    return {
      X: [[1, 2], [2, 1]],
      W1: [[1, -1], [-1, 1]],
      b1: [[0, 0]],
      W2: [[1], [2]],
      b2: [[0]],
      y: [[1], [3]]
    };
  }

  function transpose(matrix) {
    return matrix[0].map((_, j) => matrix.map(row => row[j]));
  }

  function multiply(left, right) {
    return left.map(row => right[0].map((_, j) =>
      row.reduce((sum, value, k) => sum + value * right[k][j], 0)
    ));
  }

  function addBias(matrix, bias) {
    return matrix.map(row => row.map((value, j) => value + bias[0][j]));
  }

  function sumRows(matrix) {
    return [matrix[0].map((_, j) => matrix.reduce((sum, row) => sum + row[j], 0))];
  }

  function compute({X, W1, b1, W2, b2, y}) {
    const batchSize = X.length;
    const Z1 = addBias(multiply(X, W1), b1);
    const H = Z1.map(row => row.map(value => Math.max(0, value)));
    const Yhat = addBias(multiply(H, W2), b2);
    const E = Yhat.map(([value], i) => [value - y[i][0]]);
    const loss = E.reduce((sum, [error]) => sum + error * error, 0) / (2 * batchSize);

    // The batch average enters once, at the loss. Biases were broadcast over rows.
    const dYhat = E.map(([error]) => [error / batchSize]);
    const dW2 = multiply(transpose(H), dYhat);
    const db2 = sumRows(dYhat);
    const dH = multiply(dYhat, transpose(W2));
    const dZ1 = dH.map((row, i) => row.map((value, j) => Z1[i][j] > 0 ? value : 0));
    const dW1 = multiply(transpose(X), dZ1);
    const db1 = sumRows(dZ1);
    const dX = multiply(dZ1, transpose(W1));
    return {Z1, H, Yhat, E, loss, dYhat, dH, dZ1, dW1, db1, dW2, db2, dX};
  }

  function step(params, rate = 0.1) {
    const gradients = compute(params);
    const updated = {
      X: params.X.map(row => row.slice()),
      y: params.y.map(row => row.slice())
    };
    for (const key of ["W1", "b1", "W2", "b2"]) {
      const gradient = gradients["d" + key];
      updated[key] = params[key].map((row, i) =>
        row.map((value, j) => value - rate * gradient[i][j])
      );
    }
    return updated;
  }

  window.networkMath = {defaults, compute, step};
})();
