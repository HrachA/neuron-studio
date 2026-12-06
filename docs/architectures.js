"use strict";

function compactNumber(value) {
  const magnitude = Math.abs(value);
  if (magnitude >= 10000 || (magnitude > 0 && magnitude < 0.001)) return value.toExponential(2);
  return Number(value.toFixed(3)).toString();
}

function cnnKernelKey(size, channel, preset) {
  return [size, channel, preset].join(":");
}

const StudioModels = (() => {
  const relu = x => Math.max(0, x);
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const dot = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
  const add = (left, right) => left.map((value, index) => value + right[index]);
  const dense = (input, weights, bias) => weights.map((row, index) => dot(row, input) + bias[index]);
  function softmaxParts(values) {
    const max = Math.max(...values);
    const shifted = values.map(value => value - max);
    const exponentials = shifted.map(Math.exp);
    const total = exponentials.reduce((sum, value) => sum + value, 0);
    return { shifted, exponentials, total };
  }
  const softmax = values => {
    const { exponentials, total } = softmaxParts(values);
    return exponentials.map(value => value / total);
  };
  const matrix = (label, values, options = {}) => ({ label, values, ...options });
  const vector = (label, values, options = {}) => matrix(label, [values], options);
  const layer = (name, description, why, reference) => ({ name, description, why, reference });
  const view = (input, output, math, weights = [], controls = []) => ({ input, output, math, weights, controls });
  const control = (name, label, options) => ({ name, label, options });
  const setting = (name, label, initial, options) => ({ name, label, initial, options });
  const coordinate = (row, col) => "(" + (row + 1) + ", " + (col + 1) + ")";
  const number = compactNumber;
  const frame = (title, description, ...blocks) => ({ title, description, blocks });
  const equation = (terms, result) => terms.join(" + ") + " = " + number(result);
  const product = (a, b) => "(" + number(a) + " × " + number(b) + ")";

  function denseSteps(input, output, weights, bias) {
    const source = input.values[0];
    return weights.flatMap((row, target) => {
      const title = (output.columns?.[target] ?? output.label) + " · ";
      let sum = bias[target];
      return [
        frame(title + "start with bias", "The running total starts at the bias.",
          vector("Running total", [sum])),
        ...row.map((weight, i) => {
          const contribution = source[i] * weight;
          const before = sum;
          sum += contribution;
          const selected = input.columns?.[i] ?? "Input " + (i + 1);
          const complete = i === row.length - 1;
          return frame(title + "add " + selected,
            number(before) + " + " + product(source[i], weight) + " = " + number(sum) +
            (complete ? ". All input contributions are included." : "."),
            { ...input, region: [0, i, 1] }, vector("Weighted contribution", [contribution]),
            vector(complete ? "Output score" : "Running total", [complete ? output.values[0][target] : sum]));
        })
      ];
    });
  }

  function softmaxSteps(input, output) {
    const { shifted, exponentials, total } = softmaxParts(input.values[0]);
    const columns = input.columns;
    return [
      frame("Shift the scores", "Subtract the largest score from each score. This keeps exponentials from overflowing.",
        input, vector("Shifted scores", shifted, { columns })),
      frame("Exponentiate", "Raise e to each shifted score. The largest shifted score, zero, becomes one.",
        vector("Exponential weights", exponentials, { columns })),
      frame("Normalize", "Divide each exponential by their sum so the probabilities add up to one.",
        vector("Sum of exponential weights", [total]), output)
    ];
  }

  function sigmoidSteps(input, output) {
    const logit = input.values[0][0];
    const denominator = 1 + Math.exp(-logit);
    return [
      frame("Read the logit", "The logit is the signed score produced by the model.", input),
      frame("Build the denominator", "Calculate 1 + exp(−logit).", vector("Denominator", [denominator])),
      frame("Convert to probability", "The positive probability is the reciprocal of the denominator.", output)
    ];
  }
  const references = {
    convolution: ["Conv2d reference", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html"],
    pooling: ["MaxPool2d reference", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.MaxPool2d.html"],
    recurrent: ["RNN reference", "https://docs.pytorch.org/docs/2.15/generated/torch.nn.RNN.html"],
    transformer: ["Read the Transformer paper", "https://arxiv.org/abs/1706.03762"]
  };

  const convolutionPresets = {
    vertical: { label: "Vertical edge", description: "Compares pixels on the left and right to find vertical edges." },
    horizontal: { label: "Horizontal edge", description: "Compares pixels above and below to find horizontal edges." },
    blur: { label: "Blur", description: "Averages all the pixels in the window to smooth the image." },
    sharpen: { label: "Sharpen", description: "Boosts the contrast between a pixel and its neighbors while preserving flat areas." },
    edge: { label: "Edge detection", description: "Compares a pixel with its direct neighbors. Flat areas give zero." }
  };
  const presetOptions = Object.entries(convolutionPresets).map(([id, { label }]) => [id, label]);
  const cnnClasses = ["Vertical", "Horizontal"];
  const imageSize = 6;
  const poolWindow = 2;
  const filterSizes = [2, 3, 5];

  function presetKernel(id, size) {
    const middle = (size - 1) / 2;
    const anchor = Math.floor(middle);
    const neighbors = size === 2 ? 2 : 4;
    return Array.from({ length: size }, (_, row) => Array.from({ length: size }, (_, col) => {
      if (id === "vertical") return Math.sign(col - middle);
      if (id === "horizontal") return Math.sign(row - middle);
      if (id === "blur") return 1 / size ** 2;
      const distance = Math.abs(row - anchor) + Math.abs(col - anchor);
      if (distance === 0) return neighbors + (id === "sharpen" ? 1 : 0);
      return distance === 1 ? -1 : 0;
    }));
  }

  function image(rule) {
    return Array.from({ length: imageSize }, (_, r) =>
      Array.from({ length: imageSize }, (_, c) => Number(rule(r, c))));
  }

  function patch(grid, row, col, size) {
    return grid.slice(row, row + size).map(values => values.slice(col, col + size));
  }

  function zeroPad(grid, padding) {
    if (padding === 0) return grid;
    return Array.from({ length: grid.length + 2 * padding }, (_, row) =>
      Array.from({ length: grid[0].length + 2 * padding }, (_, col) =>
        grid[row - padding]?.[col - padding] ?? 0));
  }

  function windows(grid, size, stride, calculate) {
    const rows = Math.floor((grid.length - size) / stride) + 1;
    const cols = Math.floor((grid[0].length - size) / stride) + 1;
    return Array.from({ length: rows }, (_, r) =>
      Array.from({ length: cols }, (_, c) => calculate(patch(grid, r * stride, c * stride, size).flat())));
  }

  function cnn(input, state) {
    const { filterSize = 3, convStride = 1, padding = 0, poolStride = 2 } = state.settings ?? {};
    const padded = zeroPad(input, padding);
    const presets = ["vertical", "horizontal"].map((id, index) => state.filterPresets?.[index] ?? id);
    const customKernels = presets.map((id, index) => state.kernels?.get(cnnKernelKey(filterSize, index, id)));
    const kernels = presets.map((id, index) => customKernels[index] ?? presetKernel(id, filterSize));
    const convolved = kernels.map(kernel => {
      const weights = kernel.flat();
      return windows(padded, filterSize, convStride, window => dot(window, weights));
    });
    const activated = convolved.map(channel => channel.map(row => row.map(relu)));
    const poolingSize = Math.min(poolWindow, activated[0].length, activated[0][0].length);
    const pooled = activated.map(channel => windows(channel, poolingSize, poolStride, window => Math.max(...window)));
    const flattened = pooled.flat(2);
    const poolWidth = pooled[0][0].length;
    const mapLength = pooled[0].length * poolWidth;
    const cnnWeights = cnnClasses.map((_, target) =>
      flattened.map((__, index) => Math.floor(index / mapLength) === target ? 1 : -1));
    const bias = [0, 0];
    const logits = dense(flattened, cnnWeights, bias);
    const probabilities = softmax(logits);
    const { channel } = state;
    const row = Math.min(state.row, convolved[channel].length - 1);
    const col = Math.min(state.col, convolved[channel][0].length - 1);
    const mapLabels = presets.map(id => convolutionPresets[id].label);
    const name = mapLabels[channel];
    const responseScale = Math.max(1, ...kernels.map(weights => {
      let positive = 0;
      let negative = 0;
      for (const weight of weights.flat()) {
        positive += Math.max(0, weight);
        negative += Math.max(0, -weight);
      }
      return Math.max(positive, negative);
    }));
    const filters = [control("channel", "Feature map", mapLabels.map((label, index) =>
      "Map " + (index + 1) + " · " + label))];
    const featureInput = matrix(name + " responses", convolved[channel], { scale: responseScale });
    const featureOutput = matrix(name + " activations", activated[channel], { scale: responseScale });
    const point = (label, values, r = row, c = col) =>
      matrix(label, values, { scale: responseScale, region: [r, c, 1] });
    const location = coordinate(row, col);
    const sourceRow = row * convStride;
    const sourceCol = col * convStride;
    const pixelPatch = patch(padded, sourceRow, sourceCol, filterSize);
    const scans = kernels.map((kernel, index) => {
      const id = presets[index];
      const { label, description } = convolutionPresets[id];
      const anchorNote = filterSize === 2 && (id === "edge" || id === "sharpen") ?
        " In the 2 × 2 window, the top-left pixel is the reference." : "";
      const products = pixelPatch.map((values, y) => values.map((pixel, x) => pixel * kernel[y][x]));
      const output = convolved[index];
      const response = output[row][col];
      const weights = kernel.flat();
      const terms = pixelPatch.flat().map((value, i) => product(value, weights[i]));
      return { kernel, products, output, response, edited: Boolean(customKernels[index]),
        math: "Output cell " + location + "\n" + equation(terms, response),
        preset: { id, label, description: description + anchorNote, options: presetOptions } };
    });
    const poolRow = Math.min(row, pooled[channel].length - 1);
    const poolCol = Math.min(col, poolWidth - 1);
    const poolPatch = patch(activated[channel], poolRow * poolStride, poolCol * poolStride, poolingSize);
    const poolResult = pooled[channel][poolRow][poolCol];
    const unusedBorder = convolved[channel][0].length > (poolWidth - 1) * poolStride + poolingSize;
    const featureNames = flattened.map((_, index) => "f" + (index + 1));
    const flat = vector("Features", flattened, { columns: featureNames, scale: responseScale });
    const scores = vector("Class scores", logits, { columns: cnnClasses });

    const stages = [
      view([], [matrix("Grayscale pixels", input, { scale: 1, cells: "pixel" })],
        "Each pixel is 0 (dark) or 1 (bright). Click a pixel to change it, then inspect a later layer."),
      view([matrix(padding ? "Zero-padded pixels" : "Grayscale pixels", padded,
        { scale: 1, region: [sourceRow, sourceCol, filterSize] })],
        [point(name + " response", convolved[channel])],
        scans[channel].math, [matrix(name + " kernel", kernels[channel], { scale: 1 })], filters),
      view([{ ...featureInput, region: [row, col, 1] }], [point(name + " activation", activated[channel])],
        "Output cell " + location + "\nmax(0, " + number(convolved[channel][row][col]) + ") = " +
        number(activated[channel][row][col]), [], filters),
      view([{ ...featureOutput, region: [poolRow * poolStride, poolCol * poolStride, poolingSize] }],
        [point(name + " pooled", pooled[channel], poolRow, poolCol)],
        "Output cell " + coordinate(poolRow, poolCol) + "\nmax(" + poolPatch.flat().join(", ") + ") = " + poolResult, [], filters),
      view(mapLabels.map((label, index) => matrix("Map " + (index + 1) + " · " + label, pooled[index],
        { scale: responseScale })), [flat], "Read each map row by row. Put the " + mapLength +
        " values from Map 1 first, then the " + mapLength + " values from Map 2."),
      view([flat], [scores], "For each class\nscore = Σ(weight × feature) + bias\n" +
        "The Vertical score adds features from Map 1 and subtracts those from Map 2. The Horizontal score reverses that calculation.",
        [matrix("Classifier weights", cnnWeights, { rows: cnnClasses, columns: featureNames, scale: 1 }),
          vector("Biases", bias, { columns: cnnClasses })]),
      view([scores], [vector("Class probabilities", probabilities, { columns: cnnClasses, scale: 1, percent: true })],
        "For each score sᵢ\npᵢ = exp(sᵢ) / Σⱼ exp(sⱼ)\n" +
        (Math.abs(probabilities[0] - probabilities[1]) < 1e-8 ? "Both classes are equally likely in this example." :
          "Highest probability · " + cnnClasses[probabilities[0] > probabilities[1] ? 0 : 1]))
    ];
    stages[1].description = "Slide a " + filterSize + " × " + filterSize + " filter with stride " + convStride +
      (padding ? " over the input with " + padding + (padding === 1 ? " pixel" : " pixels") +
        " of zero padding on each side." : " across the original image.") +
      " Each feature-map cell is the sum of the pixel–weight products from one position.";
    stages[1].scan = { kind: "convolution", image: padded, window: filterSize, stride: convStride,
      padding, output: convolved[channel], filters: scans };
    stages[2].scan = { kind: "relu", image: convolved[channel], window: 1, stride: 1,
      patch: [[convolved[channel][row][col]]], output: activated[channel], response: activated[channel][row][col] };
    stages[3].description = poolingSize === 1 ?
      "The feature map has only one cell. A 1 × 1 pooling window passes that value through." :
      "Take the largest value in each 2 × 2 window. With stride " + poolStride +
      (poolStride === 1 ? ", adjacent windows overlap." : ", adjacent windows do not overlap.") +
      (unusedBorder ? " The last row and column are skipped because they fall outside the full windows." : "");
    stages[3].scan = { kind: "pooling", image: activated[channel], window: poolingSize, stride: poolStride,
      patch: poolPatch, output: pooled[channel], response: poolResult };
    stages[4].trace = () => flattened.map((_, i) => {
      const mapIndex = Math.floor(i / mapLength);
      const position = i % mapLength;
      const row = Math.floor(position / poolWidth);
      const col = position % poolWidth;
      return frame("Fill feature f" + (i + 1), "Copy row " + (row + 1) + ", column " + (col + 1) +
        " from Map " + (mapIndex + 1) + " into this vector position.",
        matrix("Map " + (mapIndex + 1) + " · " + mapLabels[mapIndex], pooled[mapIndex], { region: [row, col, 1] }),
        { ...flat, region: [0, i, 1], reveal: i + 1 });
    });
    stages[5].trace = () => denseSteps(flat, scores, cnnWeights, bias);
    stages[6].trace = () => softmaxSteps(scores, stages[6].output[0]);
    for (const [index, maps] of [[1, convolved], [2, activated], [3, pooled]]) {
      stages[index].overview = maps.map(values => matrix("", values, { scale: responseScale }));
    }
    return stages;
  }

  const mlpActivations = {
    relu: { label: "ReLU", apply: relu, equation: value => "max(0, " + value + ")",
      description: "ReLU passes positive hidden scores and clips negative scores to zero." },
    tanh: { label: "Tanh", apply: Math.tanh, equation: value => "tanh(" + value + ")",
      description: "Tanh smoothly maps the hidden scores into the range (−1, 1)." },
    linear: { label: "Linear (no activation)", apply: value => value, equation: value => value,
      description: "The linear setting sends each hidden score through unchanged." }
  };

  function mlp(input, { settings } = {}) {
    const activationName = settings?.activation ?? "relu";
    const activation = mlpActivations[activationName];
    const weights = [[1, 1], [1, 1]];
    const bias = [0, -1];
    const hidden = dense(input, weights, bias);
    const active = hidden.map(activation.apply);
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
    const stages = [
      view([], [inputs], "The XOR target is 1 when exactly one input is 1; otherwise it is 0."),
      view([inputs], [pre], "h₁ = x₁ + x₂\nh₂ = x₁ + x₂ − 1",
        [matrix("Hidden weights", weights, { rows: neurons, columns: features }), vector("Hidden biases", bias, { columns: neurons })]),
      view([pre], [activations], activationName === "linear" ? "Output = hidden score." :
        "Apply " + activation.equation("h") + " separately to each hidden score."),
      view([activations], [score], "logit = 8 × h₁ − 16 × h₂ − 4",
        [matrix("Output weights", outputWeights, { rows: ["Logit"], columns: neurons }), vector("Output bias", outputBias)]),
      view([score], [vector("Probability of XOR = 1", [p], { scale: 1, percent: true })],
        "p = 1 / (1 + exp(−" + "(" + number(logit) + ")))\nPredicted label · " + Number(p >= 0.5))
    ];
    stages[2].description = activation.description;
    stages[2].why = activationName === "linear" ?
      "With a linear activation, the dense layers combine into one affine transformation. The classifier cannot separate the XOR inputs with a single straight line." :
      "A nonlinear activation lets the network represent a more complex boundary for XOR. The example weights were chosen for ReLU.";
    stages[1].trace = () => denseSteps(inputs, pre, weights, bias);
    stages[2].trace = () => hidden.map((value, i) =>
      frame(activationName === "linear" ? "Pass through " + neurons[i] : "Activate " + neurons[i],
        activation.equation(number(value)) + " = " + number(active[i]) + ".",
        { ...pre, region: [0, i, 1] }, { ...activations, region: [0, i, 1], reveal: i + 1 }));
    stages[3].trace = () => denseSteps(activations, score, outputWeights, outputBias);
    stages[4].trace = () => sigmoidSteps(score, stages[4].output[0]);
    return stages;
  }

  const wordValue = { good: 1, neutral: 0, bad: -1 };
  function rnn(words, { time, settings }) {
    const inputs = words.map(word => wordValue[word]);
    const inputWeight = 0.8;
    const recurrentWeight = settings?.recurrentWeight ?? 0.55;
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
    const stages = [
      view([], [series], "good → +1\nneutral → 0\nbad → −1"),
      view([vector("Current token", [inputs[time]], { columns: [words[time]], scale: 1 }),
        vector("Previous hidden state", [states[time]], { scale: 1 })],
        [vector("Hidden states by step", states.slice(1), { columns: words, scale: 1, region: [0, time, 1] })],
        "h" + (time + 1) + " = tanh(0.80 × " + number(inputs[time]) + " + " + number(recurrentWeight) + " × " + number(states[time]) +
        ")\n≈ " + number(states[time + 1]),
        [vector("Shared parameters", [inputWeight, recurrentWeight, bias], { columns: ["Input", "State", "Bias"], scale: 1 })],
        [control("time", "Time step", tokens)]),
      view([vector("Final hidden state", [last], { scale: 1 })], [output], "logit = 2 × final hidden state",
        [vector("Readout weight and bias", [outputWeight, 0], { columns: ["Weight", "Bias"], scale: 2 })]),
      view([output], [vector("Sentiment probabilities", [1 - p, p], { columns: ["Negative", "Positive"], scale: 1, percent: true })],
        "p(positive) = sigmoid(logit)\np(negative) = 1 − p(positive)")
    ];
    stages[1].why = recurrentWeight === 0 ?
      "With a recurrent weight of zero, only the current word affects the new hidden state." :
      "The recurrent weight controls how much of the previous hidden state carries into the next step. The same weight is reused at every position.";
    stages[1].traceCursor = "time";
    stages[1].trace = () => words.map((word, i) =>
      frame("Read “" + word + "”", "Weight the word by 0.80 and the previous hidden state by " +
        number(recurrentWeight) + ", then apply tanh.",
        vector("Encoded word and previous hidden state", [inputs[i], states[i]], { columns: ["Word", "State"] }),
        vector("Before tanh", [inputWeight * inputs[i] + recurrentWeight * states[i] + bias]),
        vector("New hidden state", [states[i + 1]])));
    stages[2].trace = () => denseSteps(stages[2].input[0], output, [[outputWeight]], [0]);
    stages[3].trace = () => sigmoidSteps(output, stages[3].output[0]);
    return stages;
  }

  const embeddings = {
    red: [1, 0.8, 0.2], apple: [1, 0.9, 0.1], grows: [0.1, 0.3, 1],
    blue: [0.4, 0.1, 1], sky: [0.5, 0.15, 0.9], glows: [0.1, 0.55, 0.5]
  };
  const positions = [[0.15, 0, 0], [0, 0.15, 0], [0, 0, 0.15]];
  const zero = [0, 0, 0];
  function normalizationStats(values) {
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
    return { mean, variance };
  }
  const normalize = values => {
    const { mean, variance } = normalizationStats(values);
    return values.map(value => (value - mean) / Math.sqrt(variance + 1e-5));
  };
  function normalizationSteps(source, residual, output) {
    const summed = add(source, residual);
    const { mean, variance } = normalizationStats(summed);
    return [
      frame("Add the residual", "Add the layer output and its shortcut input dimension by dimension.",
        vector("Shortcut input", source), vector("Layer output", residual), vector("Sum", summed)),
      frame("Measure the sum", "Find the mean and variance across the dimensions of this token.",
        vector("Sum", summed), vector("Mean and variance", [mean, variance], { columns: ["Mean", "Variance"] })),
      frame("Normalize the token", "Subtract the mean and divide by √(variance + 0.00001).",
        vector("Normalized output", output))
    ];
  }
  const queryMatrix = [[1.2, 0, 0.1], [0.1, 1.1, 0], [0, 0.2, 0.9]];
  const keyMatrix = [[1.1, 0.1, 0], [0, 1, 0.2], [0.1, 0, 1]];
  const valueMatrix = [[0.75, 0.2, 0], [0.1, 0.85, 0.05], [0, 0.15, 0.85]];
  const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const ffIn = [[0.6, -0.3, 0.1], [0.2, 0.5, -0.2], [-0.4, 0.3, 0.7], [0.1, -0.3, 0.8]];
  const ffOut = [[0.5, 0.1, -0.25, 0.15], [0.2, 0.6, 0.1, -0.15], [-0.3, 0.05, 0.55, 0.2]];

  function transformer(words, { token, settings }) {
    const temperature = settings?.temperature ?? 1;
    const raw = words.map(word => embeddings[word]);
    const x = raw.map((word, index) => add(word, positions[index]));
    const project = weights => x.map(row => dense(row, weights, zero));
    const q = project(queryMatrix);
    const k = project(keyMatrix);
    const v = project(valueMatrix);
    const scores = q.map(query => k.map(key => dot(query, key) / (Math.sqrt(query.length) * temperature)));
    const attention = scores.map(softmax);
    const context = attention.map(row => zero.map((_, dim) => dot(row, v.map(value => value[dim]))));
    const projected = context.map(row => dense(row, identity, zero));
    const normalized = x.map((row, i) => normalize(add(row, projected[i])));
    const hiddenScores = normalized.map(row => dense(row, ffIn, [0, 0, 0, 0]));
    const hidden = hiddenScores.map(row => row.map(relu));
    const ff = hidden.map(row => dense(row, ffOut, zero));
    const encoded = normalized.map((row, i) => normalize(add(row, ff[i])));
    const forWords = (label, values, options = {}) => matrix(label, values, { rows: words, ...options });
    const params = (label, values) => matrix(label, values, { scale: 1.2 });
    const stream = forWords("Position-aware embeddings", x);
    const normal = forWords("Normalized representations", normalized);
    const ffResult = forWords("Feed-forward result", ff);
    const tokenControls = [control("token", "Query token", words)];
    const inspectToken = [control("token", "Token", words)];
    const stages = [
      view([], [forWords("Token embeddings", raw)], "Look up the three values assigned to each token in the embedding table.",
        [forWords("Embedding weights (selected tokens)", raw)]),
      view([forWords("Token embeddings", raw), matrix("Fixed position vectors", positions, { rows: ["1", "2", "3"] })],
        [stream], "X = token embedding + position vector"),
      view([stream], [forWords("Queries Q", q), forWords("Keys K", k), forWords("Values V", v)],
        "For each token row x\nq = WQ · x,  k = WK · x,  v = WV · x",
        [params("Query weights WQ", queryMatrix), params("Key weights WK", keyMatrix), params("Value weights WV", valueMatrix)], inspectToken),
      view([vector("Query · " + words[token], q[token]), forWords("Keys", k)],
        [forWords("Scores before softmax", scores, { columns: words }),
          forWords("Attention weights", attention, { columns: words, scale: 1, percent: true, region: [token, 0, 1, words.length] })],
        "scoreᵢⱼ = dot(qᵢ, kⱼ) / (√3 × " + number(temperature) + ")\nNormalize each query row with softmax.", [], tokenControls),
      view([vector("Attention from " + words[token], attention[token], { columns: words, scale: 1, percent: true }),
        forWords("Values V", v)], [forWords("Context vectors", projected, { region: [token, 0, 1, 3] })],
        "Each context is a weighted sum of the value vectors.\nWeighted sums pass through Wₒ, the identity here.",
        [params("Output projection Wₒ", identity)], tokenControls),
      view([stream, forWords("Context vectors", projected)], [normal],
        "Y = LayerNorm(X + attention output)\nThis example uses a fixed scale of 1 and shift of 0.", [], inspectToken),
      view([normal], [forWords("Hidden activations", hidden), ffResult],
        "hidden = ReLU(W₁ · y)\noutput = W₂ · hidden\nBoth biases are zero in this example.",
        [params("First projection W₁", ffIn), params("Second projection W₂", ffOut)], inspectToken),
      view([normal, ffResult], [forWords("Contextual token representations", encoded)],
        "Encoder output = LayerNorm(Y + feed-forward output)\nThe encoder returns one vector per token.", [], inspectToken)
    ];
    stages[3].why = "Lower temperatures make the attention weights more concentrated on the strongest matches. Higher temperatures spread the weights more evenly.";
    stages[0].trace = () => words.map((word, i) =>
      frame("Look up “" + word + "”", "Take the row for this word from the fixed embedding table.",
        forWords("Embedding table", raw, { region: [i, 0, 1, 3] }), vector("Vector for " + word, raw[i])));
    stages[1].trace = () => words.map((word, i) =>
      frame("Add position " + (i + 1) + " to “" + word + "”", "Add the token and position vectors dimension by dimension.",
        vector("Token vector", raw[i]), vector("Position vector", positions[i]), vector("Position-aware vector", x[i])));
    stages[2].trace = () => [
      ["Query Q", queryMatrix, q], ["Key K", keyMatrix, k], ["Value V", valueMatrix, v]
    ].map(([label, weights, projected]) =>
      frame("Project the " + label.toLowerCase(), "Use this projection matrix on the position-aware vector for “" + words[token] + "”.",
        vector("Token vector", x[token]), params(label + " weights", weights), vector(label, projected[token])));
    stages[3].trace = () => [
      ...words.map((word, i) =>
        frame("Compare “" + words[token] + "” with “" + word + "”", "Take the query–key dot product, then divide by √3 × " +
          number(temperature) + ".",
          vector("Query", q[token]), vector("Key", k[i]), vector("Scaled score", [scores[token][i]]))),
      ...softmaxSteps(vector("Scaled scores", scores[token], { columns: words }),
        vector("Attention weights", attention[token], { columns: words, percent: true, scale: 1 }))
    ];
    stages[4].trace = () => {
      let sum = zero;
      return [
        ...words.map((word, i) => {
          const weight = attention[token][i];
          const contribution = v[i].map(value => value * weight);
          sum = add(sum, contribution);
          return frame("Mix in “" + word + "”", "Scale this value vector by its attention weight and add it to the context so far.",
            vector("Attention weight", [weight], { percent: true, scale: 1 }),
            vector("Weighted contribution", contribution), vector("Context so far", sum));
        }),
        frame("Project the context", "The output projection is the identity in this example, so the vector keeps its values.",
          vector("Combined context", context[token]), vector("Projected context", projected[token]))
      ];
    };
    stages[5].trace = () => normalizationSteps(x[token], projected[token], normalized[token]);
    stages[6].trace = () => [
      frame("Expand the token vector", "The first dense projection expands three dimensions to four.",
        vector("Token vector", normalized[token]), vector("First projection", hiddenScores[token])),
      frame("Apply ReLU", "Each negative hidden score becomes zero.",
        vector("Before ReLU", hiddenScores[token]), vector("After ReLU", hidden[token])),
      frame("Project back to three dimensions", "The second dense projection produces the feed-forward output.",
        vector("Feed-forward output", ff[token]))
    ];
    stages[7].trace = () => normalizationSteps(normalized[token], ff[token], encoded[token]);
    return stages;
  }

  return {
    cnn: {
      short: "CNN", name: "Convolutional neural network", category: "Image patterns", icon: "grid",
      description: "A tiny image classifier that looks for vertical and horizontal edges.",
      initial: 1,
      settings: [
        setting("filterSize", "Filter size", 3, filterSizes.map(size => [size, size + " × " + size])),
        setting("convStride", "Convolution stride", 1, [[1, "1 pixel"], [2, "2 pixels"]]),
        setting("padding", "Zero padding", 0, [[0, "None"], [1, "1 pixel per side"], [2, "2 pixels per side"]]),
        setting("poolStride", "Pooling stride", 2, [[1, "1 pixel"], [2, "2 pixels"]])
      ],
      examples: [
        { label: "Vertical edge", data: image((r, c) => c >= 3) },
        { label: "Horizontal edge", data: image(r => r >= 3) },
        { label: "Diagonal edge", data: image((r, c) => c >= r) },
        { label: "Blank image", data: image(() => false) }
      ],
      layers: [
        layer("Input", "The input is a 6 × 6 grayscale image. Each cell represents one pixel.", "The grid keeps neighboring pixels together so the network can look for local patterns."),
        layer("Convolution", "Slide a filter across the image and add the products of the matching pixels and weights.", "Shared weights apply the same operation everywhere in the image. Each filter produces its own feature map.", references.convolution),
        layer("ReLU", "ReLU keeps positive responses and turns negative responses into zero.", "Nonlinearity lets later layers combine simpler features into more complex patterns."),
        layer("Max pooling", "Take the largest value in each window.", "Pooling makes the map smaller while retaining the strongest local response. Small shifts of a feature can still produce the same pooled value.", references.pooling),
        layer("Flatten", "Read each pooled feature map in row order and join the values into one vector.", "The dense classifier in this example expects a list of features, so each pooled position gets its own entry."),
        layer("Dense", "Multiply the features by a class-specific set of weights and add a bias to get each raw class score, or logit.", "A classifier can weigh evidence from several filters and positions at once."),
        layer("Softmax", "Convert the two logits to positive values that add up to one.", "The class scores become comparable probabilities within this toy model, including a tie when the evidence is equal.")
      ],
      forward: cnn
    },
    mlp: {
      short: "MLP", name: "Multilayer perceptron", category: "Tabular patterns", icon: "dense",
      description: "A fully connected network that models the XOR rule.",
      initial: 1,
      settings: [setting("activation", "Hidden activation", "relu",
        Object.entries(mlpActivations).map(([value, spec]) => [value, spec.label]))],
      examples: [[1, 0], [0, 1], [0, 0], [1, 1]].map(data => ({ label: "x₁ = " + data[0] + ", x₂ = " + data[1], data })),
      layers: [
        layer("Input", "Two binary features describe one example.", "The XOR rule combines two inputs. The individual values alone cannot determine the answer."),
        layer("Hidden dense", "Each hidden neuron combines both input features with its own weights and bias.", "A bias can move the point at which a neuron starts responding to its inputs."),
        layer("Hidden activation", "Transform each hidden score separately.", "The activation affects the classification boundary."),
        layer("Output dense", "Combine the two hidden activations into a single logit.", "The negative second weight can cancel a positive contribution from the first hidden unit."),
        layer("Sigmoid", "Map the logit to a value between 0 and 1.", "A threshold of 0.5 converts the probability into the predicted binary label.")
      ],
      forward: mlp
    },
    rnn: {
      short: "RNN", name: "Recurrent neural network", category: "Ordered sequences", icon: "loop",
      description: "Follow a hidden state as a small network reads a sequence of words.",
      initial: 1,
      settings: [setting("recurrentWeight", "Recurrent weight", 0.55,
        [[0, "0 · No carry"], [0.55, "0.55 · Default"], [0.9, "0.9 · More carry"]])],
      examples: [["good", "good", "bad"], ["bad", "bad", "good"], ["good", "neutral", "bad"], ["bad", "neutral", "good"]]
        .map(data => ({ label: data.join(" · "), data })),
      layers: [
        layer("Sequence input", "The network reads the words in order. A small lookup encodes each word as a single number.", "Changing the order can change the final state, even when the same words are present."),
        layer("Recurrent cell", "At each step, mix the current input with the previous hidden state and apply tanh. The initial hidden state is zero.", "The network can use information from earlier steps. It reuses the same weights at every position.", references.recurrent),
        layer("Readout", "Use the final hidden state to calculate one score for the sequence.", "For a sequence-level prediction, the readout needs a representation that summarizes the input seen so far."),
        layer("Sigmoid", "Turn the logit into a positive-sentiment probability.", "Both outcomes can be shown on one scale. The prediction depends on the final state after reading the sequence.")
      ],
      forward: rnn
    },
    transformer: {
      short: "Transformer", name: "Transformer encoder", category: "Token relationships", icon: "attention",
      description: "A single attention head builds a contextual vector for each token.",
      initial: 3,
      settings: [setting("temperature", "Attention temperature", 1,
        [[0.5, "0.5 · Sharper"], [1, "1 · Standard"], [2, "2 · Softer"]])],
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
