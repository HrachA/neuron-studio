"use strict";

function createWindowScan(data, actions) {
  const { image, window: size, output, kernel, padding = 0, stride } = data;
  const convolution = data.kind === "convolution";
  const pooling = data.kind === "pooling";
  const title = convolution ? "Convolution" : pooling ? "Max pooling" : "ReLU";
  const node = element("section", "window-scan");
  node.dataset.operation = data.kind;
  node.dataset.window = size;
  node.toggleAttribute("data-padded", padding > 0);
  node.toggleAttribute("data-wide", image[0].length > 7 || output[0].length > 7);
  node.setAttribute("aria-label", "Animated " + title);
  const moveBy = stride === 1 ? "one cell" : stride + " cells";
  const poolingSummary = size === 1 ? "The 1 × 1 window copies the only value to the output." :
    "The 2 × 2 window moves " + moveBy + " at a time. The outlined maximum is copied to the output.";
  const summary = convolution ?
    "The filter moves " + moveBy + " per step, across each row and down to the next. Select an output cell to jump to it." :
    pooling ? poolingSummary :
      "ReLU visits one cell at a time. Watch negative inputs turn into zero.";
  const boards = element("div", "scan-figures");
  const math = element("div", "scan-work");
  const work = element("div", "scan-calculation");
  const result = element("div", "scan-result");
  const score = element("strong", "scan-score");
  result.append(element("span", "", convolution ? "Sum of products" : pooling ? "Maximum copied" : "ReLU output"), score);
  math.append(work, result);

  function grid(className, width) {
    const result = element("div", "scan-grid " + className);
    result.style.setProperty("--columns", width);
    return result;
  }

  function figure(label, dimensions, content) {
    const result = element("figure", "scan-figure");
    const caption = element("figcaption");
    caption.append(element("strong", "", label));
    if (dimensions) caption.append(element("span", "", dimensions));
    result.append(caption, content);
    return result;
  }

  const shape = values => values.length + " × " + values[0].length;
  const inputLabel = convolution ? (padding ? "Padded input" : "Input image") :
    pooling ? "ReLU activations" : "Convolution responses";
  const source = grid("scan-image", image[0].length);
  source.setAttribute("role", "img");
  const scale = Math.max(1, ...image.flat().map(Math.abs));
  const sourcePixels = image.flat().map((value, index) => {
    const cell = element("span", "scan-pixel", formatValue(value));
    if (convolution) {
      const row = Math.floor(index / image[0].length);
      const col = index % image[0].length;
      cell.dataset.pixel = value;
      cell.toggleAttribute("data-padding", row < padding || row >= image.length - padding ||
        col < padding || col >= image[0].length - padding);
    } else {
      cell.dataset.sign = value < 0 ? "negative" : "positive";
      cell.style.setProperty("--strength", (8 + 60 * Math.abs(value) / scale) + "%");
    }
    source.append(cell);
    return cell;
  });
  const overlay = grid("filter-overlay", size);
  overlay.setAttribute("aria-hidden", "true");
  source.style.setProperty("--filter-width", (size / image[0].length * 100) + "%");
  source.style.setProperty("--filter-height", (size / image.length * 100) + "%");
  source.append(overlay);
  const inputFigure = figure(inputLabel, shape(image), source);
  const origin = element("p", "scan-origin");
  if (padding) inputFigure.append(element("p", "padding-key", "Added zeros"));
  if (convolution) inputFigure.append(origin);
  boards.append(inputFigure);

  const windowGrid = grid(convolution ? "scan-weights scan-weight-editor" : "scan-weights", size);
  const badges = [];
  let weights = kernel?.flat();
  const weightError = element("p", "scan-weight-error", "Enter a smaller finite number.");
  weightError.setAttribute("role", "status");
  weightError.hidden = true;
  const resetFilter = element("button", "step-button reset-filter", "Reset filter");
  const windowCells = Array.from({ length: size ** 2 }, (_, index) => {
    const cell = element(convolution ? "input" : "span", "scan-cell");
    windowGrid.append(cell);
    if (convolution) {
      const row = Math.floor(index / size);
      const col = index % size;
      cell.type = "number";
      cell.step = "any";
      cell.inputMode = "decimal";
      cell.value = compactNumber(weights[index]);
      cell.setAttribute("aria-label", "Filter weight row " + (row + 1) + ", column " + (col + 1));
      cell.addEventListener("focus", () => {
        actions.pause();
        cell.value = weights[index];
      });
      cell.addEventListener("input", () => {
        const value = cell.valueAsNumber;
        // Leave enough headroom for all convolution products, classifier sums, and logit differences.
        const valid = Number.isFinite(value * 10000);
        const showError = !valid && (cell.value !== "" || cell.validity.badInput);
        if (showError) cell.setAttribute("aria-invalid", "true");
        else cell.removeAttribute("aria-invalid");
        weightError.hidden = !showError;
        if (!valid || value === weights[index]) return;
        actions.pause();
        actions.edit(row, col, value);
      });
      cell.addEventListener("blur", () => {
        cell.value = compactNumber(weights[index]);
        cell.removeAttribute("aria-invalid");
        weightError.hidden = true;
      });
      const badge = element("span", "scan-weight-badge");
      badges.push(badge);
      overlay.append(badge);
    }
    return cell;
  });
  const windowFigure = figure(convolution ? "Filter weights" : pooling ? "Window values" : "Current response",
    size + " × " + size, windowGrid);
  if (convolution) {
    resetFilter.type = "button";
    resetFilter.addEventListener("click", () => {
      if (resetFilter.getAttribute("aria-disabled") === "true") return;
      actions.pause();
      actions.reset();
    });
    windowFigure.append(element("p", "scan-weight-help", "Edit a weight to update this map."), weightError, resetFilter);
  }
  boards.append(windowFigure);

  const feature = grid("scan-output", output[0].length);
  const outputCells = output.flatMap((values, row) => values.map((_, col) => {
    const button = element("button", "scan-cell scan-output-cell");
    button.type = "button";
    button.dataset.cell = row + "-" + col;
    button.addEventListener("click", () => actions.select(row, col));
    feature.append(button);
    return button;
  }));
  boards.append(figure(convolution ? "Feature map" : pooling ? "Pooled map" : "ReLU output", shape(output), feature));

  const productCells = [];
  const equation = element("p", "scan-equation");
  const selectionNote = element("p", "scan-selection");
  if (convolution) {
    const products = grid("scan-products", size);
    for (let i = 0; i < size ** 2; i++) {
      const tile = element("span", "scan-product");
      const operands = element("span", "product-operands");
      const value = element("strong", "product-value");
      tile.append(operands, value);
      products.append(tile);
      productCells.push({ operands, value });
    }
    work.append(figure("Pixel × weight", "Pairwise products", products));
  } else {
    work.append(equation);
    if (pooling) work.append(selectionNote);
  }
  node.append(element("p", "scan-instruction", summary));
  let presetSelect;
  let presetDescription;
  if (convolution) {
    const sizing = element("div", "scan-sizing");
    const originalWidth = image[0].length - 2 * padding;
    const featureWidth = output[0].length;
    sizing.append(element("strong", "", "Feature map " + shape(output)),
      element("span", "", "⌊(" + originalWidth + " + 2 × " + padding + " − " + size +
        ") ÷ " + stride + "⌋ + 1 = " + featureWidth + " per side"));
    const presetControls = element("div", "scan-preset");
    const presetLabel = element("label", "layer-control", "Filter preset");
    presetSelect = element("select");
    presetDescription = element("p", "scan-preset-description");
    presetDescription.id = "filter-preset-description";
    presetSelect.setAttribute("aria-describedby", presetDescription.id);
    presetSelect.replaceChildren(...data.preset.options.map(([id, label]) => new Option(label, id)));
    presetSelect.addEventListener("focus", actions.pause);
    presetSelect.addEventListener("change", () => {
      actions.pause();
      actions.preset(presetSelect.value);
    });
    presetLabel.append(presetSelect);
    presetControls.append(presetLabel, presetDescription);
    node.append(sizing, presetControls);
  }
  node.append(boards, math);

  let previousRow = 0;
  let previousCol = 0;
  function update(frame, row, col) {
    const width = output[0].length;
    const position = row * width + col;
    const sourceRow = row * frame.stride;
    const sourceCol = col * frame.stride;
    const shift = 100 / size;
    overlay.toggleAttribute("data-row-jump", row !== previousRow && col !== previousCol);
    overlay.style.transform = "translate(" + (sourceCol * shift) + "%, " + (sourceRow * shift) + "%)";
    previousRow = row;
    previousCol = col;
    if (convolution) origin.textContent = "Starts at row " + (sourceRow + 1) + ", column " + (sourceCol + 1);
    source.setAttribute("aria-label", inputLabel + ", " + shape(image) + ". Window starts at row " +
      (sourceRow + 1) + ", column " + (sourceCol + 1) + ".");

    const outputValues = frame.output.flat();
    const outputTexts = outputValues.map(value => formatValue(value));
    const outputScale = convolution ? Math.max(1, ...outputValues.map(Math.abs)) : 1;
    if (convolution) feature.style.setProperty("--output-digits", Math.max(3, ...outputTexts.map(text => text.length)));
    outputValues.forEach((value, index) => {
      const button = outputCells[index];
      const revealed = index <= position;
      const text = outputTexts[index];
      button.textContent = revealed ? text : "·";
      button.dataset.sign = value < 0 ? "negative" : "positive";
      if (convolution) {
        button.style.setProperty("--strength", (8 + 60 * Math.abs(value) / outputScale) + "%");
        button.title = revealed ? text : "";
      }
      button.toggleAttribute("data-pending", !revealed);
      button.setAttribute("aria-label", "Output cell " + (Math.floor(index / width) + 1) +
        ", " + (index % width + 1) + (revealed ? ", value " + text : ", not yet calculated"));
      button.setAttribute("aria-pressed", index === position);
    });

    if (convolution) {
      if (presetSelect.value !== frame.preset.id) presetSelect.value = frame.preset.id;
      if (presetDescription.textContent !== frame.preset.description) {
        presetDescription.textContent = frame.preset.description;
      }
      weights = frame.kernel.flat();
      weights.forEach((weight, index) => {
        const cell = windowCells[index];
        if (cell !== document.activeElement) cell.value = compactNumber(weight);
        cell.title = String(weight);
        cell.dataset.sign = weight < 0 ? "negative" : "positive";
        badges[index].textContent = formatValue(weight);
      });
      resetFilter.setAttribute("aria-disabled", !frame.edited);
      frame.products.forEach((values, y) => values.forEach((value, x) => {
        const pair = productCells[y * size + x];
        pair.operands.textContent = image[sourceRow + y][sourceCol + x] + " × " + formatValue(frame.kernel[y][x]);
        pair.value.textContent = formatValue(value);
        pair.value.dataset.sign = value < 0 ? "negative" : "positive";
      }));
    } else {
      const values = frame.patch.flat();
      const winner = pooling ? values.indexOf(frame.response) : -1;
      windowCells.forEach((cell, index) => {
        cell.textContent = formatValue(values[index]);
        cell.dataset.sign = values[index] < 0 ? "negative" : "positive";
        cell.toggleAttribute("data-winner", index === winner);
        cell.toggleAttribute("data-tie", pooling && index !== winner && values[index] === frame.response);
      });
      if (pooling) {
        const winnerRow = sourceRow + Math.floor(winner / size);
        const winnerCol = sourceCol + winner % size;
        sourcePixels.forEach((cell, index) =>
          cell.toggleAttribute("data-winner", index === winnerRow * image[0].length + winnerCol));
        const tied = values.filter(value => value === frame.response).length;
        selectionNote.textContent = "Picked row " + (winnerRow + 1) + ", column " + (winnerCol + 1) + "." +
          (tied > 1 ? " " + tied + " values tie for the maximum. The first is shown." : "");
      }
      const operands = (pooling ? values : [0, values[0]]).map(value => formatValue(value));
      equation.textContent = "max(" + operands.join(", ") + ") = " + formatValue(frame.response);
    }
    score.textContent = formatValue(frame.response);
  }

  return { node, update };
}
