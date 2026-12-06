"use strict";

function scanGrid(className, width) {
  const result = element("div", "scan-grid " + className);
  result.style.setProperty("--columns", width);
  return result;
}

function scanFigure(label, dimensions, content) {
  const result = element("figure", "scan-figure");
  const caption = element("figcaption");
  caption.append(element("strong", "", label));
  if (dimensions) caption.append(element("span", "", dimensions));
  result.append(caption, content);
  return result;
}

const scanShape = values => values.length + " × " + values[0].length;

function createScanOutput(output, label, select, mapLabel) {
  const width = output[0].length;
  const grid = scanGrid("scan-output", width);
  const cells = output.flatMap((values, row) => values.map((_, col) => {
    const button = element("button", "scan-cell scan-output-cell");
    button.type = "button";
    button.dataset.cell = row + "-" + col;
    button.addEventListener("click", () => select(row, col));
    grid.append(button);
    return button;
  }));

  function update(values, position, scale) {
    const flat = values.flat();
    const texts = flat.map(value => formatValue(value));
    if (scale !== undefined) grid.style.setProperty("--output-digits", Math.max(3, ...texts.map(text => text.length)));
    flat.forEach((value, index) => {
      const cell = cells[index];
      const revealed = index <= position;
      const text = texts[index];
      cell.textContent = revealed ? text : "·";
      cell.dataset.sign = value < 0 ? "negative" : "positive";
      if (scale !== undefined) {
        cell.style.setProperty("--strength", (8 + 60 * Math.abs(value) / scale) + "%");
        cell.title = revealed ? text : "";
      }
      cell.toggleAttribute("data-pending", !revealed);
      cell.setAttribute("aria-label", (mapLabel ? mapLabel + ", output cell " : "Output cell ") +
        (Math.floor(index / width) + 1) + ", " + (index % width + 1) +
        (revealed ? ", value " + text : ", not yet calculated"));
      cell.setAttribute("aria-pressed", index === position);
    });
  }

  return { node: scanFigure(label, scanShape(output), grid), update };
}

function createScanResult(label) {
  const node = element("div", "scan-result");
  const score = element("strong", "scan-score");
  node.append(element("span", "", label), score);
  return { node, update: value => { score.textContent = formatValue(value); } };
}

function createConvolutionFilter(initial, image, channel, actions, compare) {
  const size = initial.kernel.length;
  const mapLabel = compare ? "Map " + (channel + 1) : "";
  const presetControls = element("div", "scan-preset");
  const presetLabel = element("label", "layer-control", "Filter preset");
  const presetSelect = element("select");
  const presetDescription = element("p", "scan-preset-description");
  presetDescription.id = "filter-preset-description-" + channel;
  presetSelect.setAttribute("aria-describedby", presetDescription.id);
  presetSelect.replaceChildren(...initial.preset.options.map(([id, label]) => new Option(label, id)));
  presetSelect.addEventListener("focus", actions.pause);
  presetSelect.addEventListener("change", () => {
    actions.pause();
    actions.preset(channel, presetSelect.value);
  });
  presetLabel.append(presetSelect);
  presetControls.append(presetLabel);
  if (!compare) presetControls.append(presetDescription);

  const weightGrid = scanGrid("scan-weights scan-weight-editor", size);
  const weightError = element("p", "scan-weight-error", "Enter a smaller finite number.");
  weightError.setAttribute("role", "status");
  weightError.hidden = true;
  const reset = element("button", "step-button reset-filter", "Reset filter");
  reset.type = "button";
  reset.addEventListener("click", () => {
    if (reset.getAttribute("aria-disabled") === "true") return;
    actions.pause();
    actions.reset(channel);
  });

  let weights = initial.kernel.flat();
  const weightCells = weights.map((_, index) => {
    const row = Math.floor(index / size);
    const col = index % size;
    const cell = element("input", "scan-cell");
    cell.type = "number";
    cell.step = "any";
    cell.inputMode = "decimal";
    cell.setAttribute("aria-label", "Filter weight row " + (row + 1) + ", column " + (col + 1));
    cell.addEventListener("focus", () => {
      actions.pause();
      cell.value = weights[index];
    });
    cell.addEventListener("input", () => {
      const value = cell.valueAsNumber;
      // Leave headroom for convolution products, classifier sums, and logit differences.
      const valid = Number.isFinite(value * 10000);
      const showError = !valid && (cell.value !== "" || cell.validity.badInput);
      if (showError) cell.setAttribute("aria-invalid", "true");
      else cell.removeAttribute("aria-invalid");
      weightError.hidden = !showError;
      if (!valid || value === weights[index]) return;
      actions.pause();
      actions.edit(channel, row, col, value);
    });
    cell.addEventListener("blur", () => {
      cell.value = compactNumber(weights[index]);
      cell.removeAttribute("aria-invalid");
      weightError.hidden = true;
    });
    weightGrid.append(cell);
    return cell;
  });
  const weightFigure = scanFigure("Filter weights", size + " × " + size, weightGrid);
  if (!compare) weightFigure.append(element("p", "scan-weight-help", "Edit a weight to update this map."));
  weightFigure.append(weightError, reset);

  const output = createScanOutput(initial.output, "Feature map", actions.select, mapLabel);
  const result = createScanResult("Sum of products");
  const products = scanGrid("scan-products", size);
  const productCells = weights.map(() => {
    const tile = element("span", "scan-product");
    const operands = element("span", "product-operands");
    const value = element("strong", "product-value");
    tile.append(operands, value);
    products.append(tile);
    return { operands, value };
  });
  const productFigure = scanFigure("Pixel × weight", "Pairwise products", products);

  function update(frame, position, sourceRow, sourceCol, scale) {
    if (presetSelect.value !== frame.preset.id) presetSelect.value = frame.preset.id;
    if (presetDescription.textContent !== frame.preset.description) {
      presetDescription.textContent = frame.preset.description;
    }
    weights = frame.kernel.flat();
    weightCells.forEach((cell, index) => {
      const weight = weights[index];
      if (cell !== document.activeElement) cell.value = compactNumber(weight);
      cell.title = String(weight);
      cell.dataset.sign = weight < 0 ? "negative" : "positive";
    });
    reset.setAttribute("aria-disabled", !frame.edited);
    frame.products.forEach((values, y) => values.forEach((value, x) => {
      const pair = productCells[y * size + x];
      pair.operands.textContent = image[sourceRow + y][sourceCol + x] + " × " + formatValue(frame.kernel[y][x]);
      pair.value.textContent = formatValue(value);
      pair.value.dataset.sign = value < 0 ? "negative" : "positive";
    }));
    output.update(frame.output, position, scale);
    result.update(frame.response);
  }

  if (compare) {
    const panel = element("section", "scan-filter-panel");
    panel.setAttribute("aria-label", mapLabel);
    const details = element("details", "scan-filter-products");
    details.append(element("summary", "", "Show pixel × weight"), productFigure);
    panel.append(element("h4", "", mapLabel), presetControls, output.node, result.node,
      presetDescription, weightFigure, details);
    return { panel, update };
  }

  const math = element("div", "scan-work");
  math.append(productFigure, result.node);
  return { presetControls, weightFigure, output: output.node, math, update };
}

function createWindowScan(data, channels, actions) {
  const { image, window: size, output, padding = 0, stride } = data;
  const convolution = data.kind === "convolution";
  const pooling = data.kind === "pooling";
  const compare = convolution && channels.length === 2;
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
  const convolutionSummary = compare ?
    "Both filters use the outlined image patch. Each step fills the same cell in both maps, using a shared color scale." :
    "The filter moves " + moveBy + " per step, across each row and down to the next. Select an output cell to jump to it.";
  const summary = convolution ? convolutionSummary : pooling ? poolingSummary :
    "ReLU visits one cell at a time. Watch negative inputs turn into zero.";
  node.append(element("p", "scan-instruction", summary));

  const inputLabel = convolution ? (padding ? "Padded input" : "Input image") :
    pooling ? "ReLU activations" : "Convolution responses";
  const source = scanGrid("scan-image", image[0].length);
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
  const overlay = scanGrid("filter-overlay", size);
  overlay.setAttribute("aria-hidden", "true");
  source.style.setProperty("--filter-width", (size / image[0].length * 100) + "%");
  source.style.setProperty("--filter-height", (size / image.length * 100) + "%");
  source.append(overlay);
  const inputFigure = scanFigure(inputLabel, scanShape(image), source);
  const origin = element("p", "scan-origin");
  if (padding) inputFigure.append(element("p", "padding-key", "Added zeros"));
  if (convolution) inputFigure.append(origin);

  let updateValues;
  if (convolution) {
    const sizing = element("div", "scan-sizing");
    const originalWidth = image[0].length - 2 * padding;
    sizing.append(element("strong", "", (compare ? "Feature maps " : "Feature map ") + scanShape(output)),
      element("span", "", "⌊(" + originalWidth + " + 2 × " + padding + " − " + size +
        ") ÷ " + stride + "⌋ + 1 = " + output[0].length + " per side"));
    node.append(sizing);
    const filters = channels.map(channel => createConvolutionFilter(data.filters[channel], image, channel, actions, compare));
    const boards = element("div", compare ? "scan-comparison" : "scan-figures");
    boards.append(inputFigure);
    const badges = [];
    if (compare) {
      boards.append(...filters.map(filter => filter.panel));
      node.append(boards);
    } else {
      const [filter] = filters;
      for (let index = 0; index < size ** 2; index++) {
        const badge = element("span", "scan-weight-badge");
        badges.push(badge);
        overlay.append(badge);
      }
      boards.append(filter.weightFigure, filter.output);
      node.append(filter.presetControls, boards, filter.math);
    }
    updateValues = (frame, position, sourceRow, sourceCol) => {
      const activeFilters = channels.map(channel => frame.filters[channel]);
      const outputScale = Math.max(1, ...activeFilters.flatMap(filter => filter.output.flat().map(Math.abs)));
      filters.forEach((filter, index) => filter.update(activeFilters[index], position, sourceRow, sourceCol, outputScale));
      if (!compare) {
        activeFilters[0].kernel.flat().forEach((weight, index) => { badges[index].textContent = formatValue(weight); });
      }
    };
  } else {
    const boards = element("div", "scan-figures");
    const windowGrid = scanGrid("scan-weights", size);
    const windowCells = Array.from({ length: size ** 2 }, () => {
      const cell = element("span", "scan-cell");
      windowGrid.append(cell);
      return cell;
    });
    const windowFigure = scanFigure(pooling ? "Window values" : "Current response", size + " × " + size, windowGrid);
    const feature = createScanOutput(output, pooling ? "Pooled map" : "ReLU output", actions.select);
    boards.append(inputFigure, windowFigure, feature.node);
    const math = element("div", "scan-work");
    const work = element("div", "scan-calculation");
    const equation = element("p", "scan-equation");
    const selectionNote = element("p", "scan-selection");
    const result = createScanResult(pooling ? "Maximum copied" : "ReLU output");
    work.append(equation);
    if (pooling) work.append(selectionNote);
    math.append(work, result.node);
    node.append(boards, math);

    updateValues = (frame, position, sourceRow, sourceCol) => {
      const values = frame.patch.flat();
      const winner = pooling ? values.indexOf(frame.response) : -1;
      windowCells.forEach((cell, index) => {
        const value = values[index];
        cell.textContent = formatValue(value);
        cell.dataset.sign = value < 0 ? "negative" : "positive";
        cell.toggleAttribute("data-winner", index === winner);
        cell.toggleAttribute("data-tie", pooling && index !== winner && value === frame.response);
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
      feature.update(frame.output, position);
      result.update(frame.response);
    };
  }

  let previousRow = 0;
  let previousCol = 0;
  function update(frame, row, col) {
    const position = row * output[0].length + col;
    const sourceRow = row * frame.stride;
    const sourceCol = col * frame.stride;
    const shift = 100 / size;
    overlay.toggleAttribute("data-row-jump", row !== previousRow && col !== previousCol);
    overlay.style.transform = "translate(" + (sourceCol * shift) + "%, " + (sourceRow * shift) + "%)";
    previousRow = row;
    previousCol = col;
    if (convolution) origin.textContent = "Starts at row " + (sourceRow + 1) + ", column " + (sourceCol + 1);
    source.setAttribute("aria-label", inputLabel + ", " + scanShape(image) + ". Window starts at row " +
      (sourceRow + 1) + ", column " + (sourceCol + 1) + ".");
    updateValues(frame, position, sourceRow, sourceCol);
  }

  return { node, update };
}
