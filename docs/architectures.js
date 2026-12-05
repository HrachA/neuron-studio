"use strict";

const StudioModels = (() => {
  const relu = x => Math.max(0, x);
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const dot = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
  const add = (left, right) => left.map((value, index) => value + right[index]);
  const dense = (input, weights, bias) => weights.map((row, index) => dot(row, input) + bias[index]);
  const softmax = values => {
    const max = Math.max(...values);
    const exponentials = values.map(value => Math.exp(value - max));
    const total = exponentials.reduce((sum, value) => sum + value, 0);
    return exponentials.map(value => value / total);
  };
  const matrix = (label, values, options = {}) => ({ label, values, ...options });
  const vector = (label, values, options = {}) => matrix(label, [values], options);
  const layer = (name, description, why, reference) => ({ name, description, why, reference });
  const view = (input, output, math, weights = [], controls = []) => ({ input, output, math, weights, controls });
  const control = (name, label, options) => ({ name, label, options });
  const coordinate = (row, col) => "(" + (row + 1) + ", " + (col + 1) + ")";
  const number = value => Number(value.toFixed(3)).toString();
  const equation = (terms, result) => terms.join(" + ") + " = " + number(result);
  const product = (a, b) => "(" + number(a) + " × " + number(b) + ")";
  const references = {
    convolution: ["Conv2d reference", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html"],
    pooling: ["MaxPool2d reference", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.MaxPool2d.html"],
    recurrent: ["RNN reference", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.RNN.html"],
    transformer: ["Read the Transformer paper", "https://arxiv.org/abs/1706.03762"]
  };

  const kernelLabels = ["Vertical edge", "Horizontal edge"];
  const kernels = [
    [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
    [[-1, -1, -1], [0, 0, 0], [1, 1, 1]]
  ];
  const cnnClasses = ["Vertical", "Horizontal"];
  const cnnWeights = [
    [1, 1, 1, 1, -1, -1, -1, -1],
    [-1, -1, -1, -1, 1, 1, 1, 1]
  ];
  const imageSize = 6;
  function image(rule) {
    return Array.from({ length: imageSize }, (_, r) =>
      Array.from({ length: imageSize }, (_, c) => Number(rule(r, c))));
  }

  function patch(grid, row, col, size) {
    return grid.slice(row, row + size).map(values => values.slice(col, col + size));
  }

  function windows(grid, size, stride, calculate) {
    const rows = Math.floor((grid.length - size) / stride) + 1;
    const cols = Math.floor((grid[0].length - size) / stride) + 1;
    return Array.from({ length: rows }, (_, r) =>
      Array.from({ length: cols }, (_, c) => calculate(patch(grid, r * stride, c * stride, size).flat())));
  }

  function cnn(input, state) {
    const convolved = kernels.map(kernel => windows(input, 3, 1, window => dot(window, kernel.flat())));
    const activated = convolved.map(channel => channel.map(row => row.map(relu)));
    const pooled = activated.map(channel => windows(channel, 2, 2, window => Math.max(...window)));
    const flattened = pooled.flat(2);
    const bias = [0, 0];
    const logits = dense(flattened, cnnWeights, bias);
    const probabilities = softmax(logits);
    const { channel, row, col } = state;
    const name = kernelLabels[channel];
    const kernel = kernels[channel];
    const filters = [control("channel", "Feature map", kernelLabels)];
    const featureInput = matrix(name + " responses", convolved[channel], { scale: 3 });
    const featureOutput = matrix(name + " activations", activated[channel], { scale: 3 });
    const point = (label, values, r = row, c = col) =>
      matrix(label, values, { scale: 3, cells: "inspect", region: [r, c, 1] });
    const location = coordinate(row, col);
    const pixelPatch = patch(input, row, col, 3);
    const products = pixelPatch.map((values, y) => values.map((pixel, x) => pixel * kernel[y][x]));
    const response = convolved[channel][row][col];
    const poolRow = Math.min(row, 1);
    const poolCol = Math.min(col, 1);
    const poolValues = patch(activated[channel], poolRow * 2, poolCol * 2, 2).flat();
    const featureNames = flattened.map((_, index) => "f" + (index + 1));
    const flat = vector("Features", flattened, { columns: featureNames, scale: 3 });
    const scores = vector("Class scores", logits, { columns: cnnClasses });

    const stages = [
      view([], [matrix("Grayscale pixels", input, { scale: 1, cells: "pixel" })],
        "Each pixel is 0 (dark) or 1 (bright). Click a pixel to change it, then inspect a later layer."),
      view([matrix("Grayscale pixels", input, { scale: 1, region: [row, col, 3] })],
        [point(name + " response", convolved[channel])],
        "Output cell " + location + "\n" + equation(pixelPatch.flat().map((value, i) => product(value, kernel.flat()[i])), response),
        [matrix(name + " kernel", kernel, { scale: 1 })], filters),
      view([{ ...featureInput, region: [row, col, 1] }], [point(name + " activation", activated[channel])],
        "Output cell " + location + "\nmax(0, " + number(convolved[channel][row][col]) + ") = " +
        number(activated[channel][row][col]), [], filters),
      view([{ ...featureOutput, region: [poolRow * 2, poolCol * 2, 2] }],
        [point(name + " pooled", pooled[channel], poolRow, poolCol)],
        "Output cell " + coordinate(poolRow, poolCol) + "\nmax(" + poolValues.join(", ") + ") = " + pooled[channel][poolRow][poolCol], [], filters),
      view([matrix("Vertical edge pooled", pooled[0], { scale: 3 }), matrix("Horizontal edge pooled", pooled[1], { scale: 3 })],
        [flat], "Read each map row by row. Put the four vertical-edge values first, then the four horizontal-edge values."),
      view([flat], [scores], "For each class\nscore = Σ(weight × feature) + bias",
        [matrix("Classifier weights", cnnWeights, { rows: cnnClasses, columns: featureNames, scale: 1 }),
          vector("Biases", bias, { columns: cnnClasses })]),
      view([scores], [vector("Class probabilities", probabilities, { columns: cnnClasses, scale: 1, percent: true })],
        "For each score sᵢ\npᵢ = exp(sᵢ) / Σⱼ exp(sⱼ)\n" +
        (Math.abs(probabilities[0] - probabilities[1]) < 1e-8 ? "Both classes are equally likely in this example." :
          "Highest probability · " + cnnClasses[probabilities[0] > probabilities[1] ? 0 : 1]))
    ];
    stages[1].scan = { image: input, kernel, products, output: convolved[channel], response };
    for (const [index, maps] of [[1, convolved], [2, activated], [3, pooled]]) {
      stages[index].overview = maps.map(values => matrix("", values, { scale: 3 }));
    }
    return stages;
  }

  function mlp(input) {
    const weights = [[1, 1], [1, 1]];
    const bias = [0, -1];
    const hidden = dense(input, weights, bias);
    const active = hidden.map(relu);
    const outputWeights = [[8, -16]];
    const outputBias = [-4];
    const logit = dense(active, outputWeights, outputBias)[0];
    const p = sigmoid(logit);
    const features = ["x₁", "x₂"];
    const neurons = ["h₁", "h₂"];
    const inputs = vector("Input features", input, { columns: features, scale: 1 });
    const pre = vector("Hidden scores", hidden, { columns: neurons });
    const activations = vector("Hidden activations", active, { columns: neurons });
    const score = vector("Output logit", [logit]);
    return [
      view([], [inputs], "The XOR target is 1 when exactly one input is 1; otherwise it is 0."),
      view([inputs], [pre], "h₁ = x₁ + x₂\nh₂ = x₁ + x₂ − 1",
        [matrix("Hidden weights", weights, { rows: neurons, columns: features }), vector("Hidden biases", bias, { columns: neurons })]),
      view([pre], [activations], "Apply max(0, h) separately to each hidden score."),
      view([activations], [score], "logit = 8 × h₁ − 16 × h₂ − 4",
        [matrix("Output weights", outputWeights, { rows: ["Logit"], columns: neurons }), vector("Output bias", outputBias)]),
      view([score], [vector("Probability of XOR = 1", [p], { scale: 1, percent: true })],
        "p = 1 / (1 + exp(−" + "(" + number(logit) + ")))\nPredicted label · " + Number(p >= 0.5))
    ];
  }

  const wordValue = { good: 1, neutral: 0, bad: -1 };
  function rnn(words, { time }) {
    const inputs = words.map(word => wordValue[word]);
    const inputWeight = 0.8;
    const recurrentWeight = 0.55;
    const bias = 0;
    const states = [0];
    for (const input of inputs) {
      const previous = states.at(-1);
      states.push(Math.tanh(inputWeight * input + recurrentWeight * previous + bias));
    }
    const outputWeight = 2;
    const last = states.at(-1);
    const logit = last * outputWeight;
    const p = sigmoid(logit);
    const tokens = words.map((word, index) => (index + 1) + " · " + word);
    const series = vector("Encoded words", inputs, { columns: words, scale: 1 });
    const output = vector("Sequence logit", [logit]);
    return [
      view([], [series], "good → +1\nneutral → 0\nbad → −1"),
      view([vector("Current token", [inputs[time]], { columns: [words[time]], scale: 1 }),
        vector("Previous hidden state", [states[time]], { scale: 1 })],
        [vector("Hidden states by step", states.slice(1), { columns: words, scale: 1, region: [0, time, 1] })],
        "h" + (time + 1) + " = tanh(0.80 × " + number(inputs[time]) + " + 0.55 × " + number(states[time]) +
        ")\n≈ " + number(states[time + 1]),
        [vector("Shared parameters", [inputWeight, recurrentWeight, bias], { columns: ["Input", "State", "Bias"], scale: 1 })],
        [control("time", "Time step", tokens)]),
      view([vector("Final hidden state", [last], { scale: 1 })], [output], "logit = 2 × final hidden state",
        [vector("Readout weight and bias", [outputWeight, 0], { columns: ["Weight", "Bias"], scale: 2 })]),
      view([output], [vector("Sentiment probabilities", [1 - p, p], { columns: ["Negative", "Positive"], scale: 1, percent: true })],
        "p(positive) = sigmoid(logit)\np(negative) = 1 − p(positive)")
    ];
  }

  const embeddings = {
    red: [1, 0.8, 0.2], apple: [1, 0.9, 0.1], grows: [0.1, 0.3, 1],
    blue: [0.4, 0.1, 1], sky: [0.5, 0.15, 0.9], glows: [0.1, 0.55, 0.5]
  };
  const positions = [[0.15, 0, 0], [0, 0.15, 0], [0, 0, 0.15]];
  const zero = [0, 0, 0];
  const normalize = values => {
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
    return values.map(value => (value - mean) / Math.sqrt(variance + 1e-5));
  };
  const queryMatrix = [[1.2, 0, 0.1], [0.1, 1.1, 0], [0, 0.2, 0.9]];
  const keyMatrix = [[1.1, 0.1, 0], [0, 1, 0.2], [0.1, 0, 1]];
  const valueMatrix = [[0.75, 0.2, 0], [0.1, 0.85, 0.05], [0, 0.15, 0.85]];
  const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const ffIn = [[0.6, -0.3, 0.1], [0.2, 0.5, -0.2], [-0.4, 0.3, 0.7], [0.1, -0.3, 0.8]];
  const ffOut = [[0.5, 0.1, -0.25, 0.15], [0.2, 0.6, 0.1, -0.15], [-0.3, 0.05, 0.55, 0.2]];

  function transformer(words, { token }) {
    const raw = words.map(word => embeddings[word]);
    const x = raw.map((word, index) => add(word, positions[index]));
    const project = weights => x.map(row => dense(row, weights, zero));
    const q = project(queryMatrix);
    const k = project(keyMatrix);
    const v = project(valueMatrix);
    const scores = q.map(query => k.map(key => dot(query, key) / Math.sqrt(query.length)));
    const attention = scores.map(softmax);
    const context = attention.map(row => zero.map((_, dim) => dot(row, v.map(value => value[dim]))));
    const projected = context.map(row => dense(row, identity, zero));
    const normalized = x.map((row, i) => normalize(add(row, projected[i])));
    const hidden = normalized.map(row => dense(row, ffIn, [0, 0, 0, 0]).map(relu));
    const ff = hidden.map(row => dense(row, ffOut, zero));
    const encoded = normalized.map((row, i) => normalize(add(row, ff[i])));
    const forWords = (label, values, options = {}) => matrix(label, values, { rows: words, ...options });
    const params = (label, values) => matrix(label, values, { scale: 1.2 });
    const stream = forWords("Position-aware embeddings", x);
    const normal = forWords("Normalized representations", normalized);
    const ffResult = forWords("Feed-forward result", ff);
    const tokenControls = [control("token", "Query token", words)];
    return [
      view([], [forWords("Token embeddings", raw)], "Look up the three values assigned to each token in the embedding table.",
        [forWords("Embedding weights (selected tokens)", raw)]),
      view([forWords("Token embeddings", raw), matrix("Fixed position vectors", positions, { rows: ["1", "2", "3"] })],
        [stream], "X = token embedding + position vector"),
      view([stream], [forWords("Queries Q", q), forWords("Keys K", k), forWords("Values V", v)],
        "For each token row x\nq = WQ · x,  k = WK · x,  v = WV · x",
        [params("Query weights WQ", queryMatrix), params("Key weights WK", keyMatrix), params("Value weights WV", valueMatrix)]),
      view([vector("Query · " + words[token], q[token]), forWords("Keys", k)],
        [forWords("Scores before softmax", scores, { columns: words }),
          forWords("Attention weights", attention, { columns: words, scale: 1, percent: true, region: [token, 0, 1, words.length] })],
        "scoreᵢⱼ = dot(qᵢ, kⱼ) / √3\nNormalize each query row with softmax.", [], tokenControls),
      view([vector("Attention from " + words[token], attention[token], { columns: words, scale: 1, percent: true }),
        forWords("Values V", v)], [forWords("Context vectors", projected, { region: [token, 0, 1, 3] })],
        "Each context is a weighted sum of the value vectors.\nWeighted sums pass through Wₒ, the identity here.",
        [params("Output projection Wₒ", identity)], tokenControls),
      view([stream, forWords("Context vectors", projected)], [normal],
        "Y = LayerNorm(X + attention output)\nThis example uses a fixed scale of 1 and shift of 0."),
      view([normal], [forWords("Hidden activations", hidden), ffResult],
        "hidden = ReLU(W₁ · y)\noutput = W₂ · hidden\nBoth biases are zero in this example.",
        [params("First projection W₁", ffIn), params("Second projection W₂", ffOut)]),
      view([normal, ffResult], [forWords("Contextual token representations", encoded)],
        "Encoder output = LayerNorm(Y + feed-forward output)\nThe encoder returns one vector per token.")
    ];
  }

  return {
    cnn: {
      short: "CNN", name: "Convolutional neural network", category: "Image patterns", icon: "grid",
      description: "A tiny image classifier that looks for vertical and horizontal edges.",
      initial: 1,
      examples: [
        { label: "Vertical edge", data: image((r, c) => c >= 3) },
        { label: "Horizontal edge", data: image(r => r >= 3) },
        { label: "Diagonal edge", data: image((r, c) => c >= r) },
        { label: "Blank image", data: image(() => false) }
      ],
      layers: [
        layer("Input", "The input is a 6 × 6 grayscale image. Each cell represents one pixel.", "The grid keeps neighboring pixels together so the network can look for local patterns."),
        layer("Convolution", "Slide a 3 × 3 filter across the image. At each position, multiply the pixel values by their matching filter weights and add the nine products.", "Shared weights let the same filter detect an edge anywhere in the image. Each filter produces its own feature map.", references.convolution),
        layer("ReLU", "ReLU keeps positive responses and turns negative responses into zero.", "Nonlinearity lets later layers combine simpler features into more complex patterns."),
        layer("Max pooling", "Take the largest value in each 2 × 2 window. A stride of 2 moves the window two cells at a time.", "Pooling makes the map smaller while retaining the strongest local response. Small shifts of a feature can still produce the same pooled value.", references.pooling),
        layer("Flatten", "Read each 2 × 2 feature map in row order and join the values into one vector.", "The dense classifier in this example expects a list of features, so each pooled position gets its own entry."),
        layer("Dense", "Multiply the eight features by a class-specific set of weights and add a bias to get each raw class score, or logit.", "A classifier can weigh evidence from several filters and positions at once."),
        layer("Softmax", "Convert the two logits to positive values that add up to one.", "The class scores become comparable probabilities within this toy model, including a tie when the evidence is equal.")
      ],
      forward: cnn
    },
    mlp: {
      short: "MLP", name: "Multilayer perceptron", category: "Tabular patterns", icon: "dense",
      description: "A fully connected network that models the XOR rule.",
      initial: 1,
      examples: [[1, 0], [0, 1], [0, 0], [1, 1]].map(data => ({ label: "x₁ = " + data[0] + ", x₂ = " + data[1], data })),
      layers: [
        layer("Input", "Two binary features describe one example.", "The XOR rule combines two inputs. The individual values alone cannot determine the answer."),
        layer("Hidden dense", "Each hidden neuron combines both input features with its own weights and bias.", "A bias can move the point at which a neuron starts responding to its inputs."),
        layer("ReLU", "Apply max(0, x) to each hidden score.", "The nonlinear activation allows this network to represent XOR, whose positive cases cannot be separated by one straight line."),
        layer("Output dense", "Combine the two hidden activations into a single logit.", "The negative second weight cancels the positive response when both input bits are on."),
        layer("Sigmoid", "Map the logit to a value between 0 and 1.", "A threshold of 0.5 converts the probability into the predicted binary label.")
      ],
      forward: mlp
    },
    rnn: {
      short: "RNN", name: "Recurrent neural network", category: "Ordered sequences", icon: "loop",
      description: "Follow a hidden state as a small network reads a sequence of words.",
      initial: 1,
      examples: [["good", "good", "bad"], ["bad", "bad", "good"], ["good", "neutral", "bad"], ["bad", "neutral", "good"]]
        .map(data => ({ label: data.join(" · "), data })),
      layers: [
        layer("Sequence input", "The network reads the words in order. A small lookup encodes each word as a single number.", "Changing the order can change the final state, even when the same words are present."),
        layer("Recurrent cell", "At each step, mix the current input with the previous hidden state and apply tanh. The initial hidden state is zero.", "The network can use information from earlier steps. It reuses the same weights at every position.", references.recurrent),
        layer("Readout", "Use the final hidden state to calculate one score for the sequence.", "For a sequence-level prediction, the readout needs a representation that summarizes the input seen so far."),
        layer("Sigmoid", "Turn the logit into a positive-sentiment probability.", "Both outcomes can be shown on one scale. The example uses a hand-built state and carries recent words more strongly.")
      ],
      forward: rnn
    },
    transformer: {
      short: "Transformer", name: "Transformer encoder", category: "Token relationships", icon: "attention",
      description: "A single attention head builds a contextual vector for each token.",
      initial: 3,
      examples: [["red", "apple", "grows"], ["blue", "sky", "glows"], ["apple", "grows", "red"]]
        .map(data => ({ label: data.join(" "), data })),
      layers: [
        layer("Embedding", "Look up a three-dimensional vector for each token in an embedding table. The values are fixed in this demo.", "The network needs numbers it can transform and compare."),
        layer("Position", "Add a small position vector to each token embedding.", "Position changes the representation of a token when it moves within the sequence."),
        layer("Q, K, V", "Three weight matrices project the inputs into queries, keys, and values. Queries look for information, keys describe what can be matched, and values carry content.", "Separate projections let the model use different features for matching and for the information it will combine."),
        layer("Attention", "Compare each query with every key using a scaled dot product. Softmax turns the scores into weights for that query.", "Each token can distribute its attention across other tokens and itself according to the input.", references.transformer),
        layer("Weighted sum", "Use the attention weights to blend the value vectors. This single-head demo uses an identity output projection.", "Each token can incorporate information from elsewhere in the sequence."),
        layer("Add & norm", "Add the attention output to its input, then normalize across the dimensions of each token.", "A residual connection keeps a direct path for the input. Layer normalization stabilizes the scale of each token's activations."),
        layer("Feed-forward", "Apply the same two dense projections and a ReLU to each token separately.", "Attention mixes tokens. The feed-forward block transforms the features inside each token."),
        layer("Encoder output", "Add the feed-forward result to its input and normalize again.", "The output vectors contain context from attention and can feed another encoder block or a task-specific model.")
      ],
      forward: transformer
    }
  };
})();
