"use strict";

function createConvolutionScan({ image, kernel, output }, actions) {
  const node = element("section", "convolution-scan");
  node.setAttribute("aria-label", "Animated convolution");
  const toolbar = element("div", "scan-toolbar");
  const play = element("button", "step-button step-primary", "Play scan");
  const back = element("button", "step-button", "Previous cell");
  const nextCell = element("button", "step-button", "Next cell");
  const reset = element("button", "step-button scan-reset", "Reset");
  const progress = element("p", "scan-progress");
  for (const button of [play, back, nextCell, reset]) button.type = "button";
  play.addEventListener("click", actions.play);
  back.addEventListener("click", () => actions.step(-1));
  nextCell.addEventListener("click", () => actions.step(1));
  reset.addEventListener("click", () => {
    if (reset.getAttribute("aria-disabled") !== "true") actions.select(0, 0);
  });
  toolbar.append(play, back, nextCell, reset, progress);
  node.append(toolbar);

  const summary = element("p", "scan-instruction", "The filter moves left to right across each row. Select a feature map cell to jump to it.");
  node.append(summary);

  const grid = (className, width) => {
    const result = element("div", "scan-grid " + className);
    result.style.setProperty("--columns", width);
    return result;
  };
  const figure = (label, units, content) => {
    const result = element("figure", "scan-figure");
    const caption = element("figcaption");
    caption.append(element("strong", "", label), element("span", "", units));
    result.append(caption, content);
    return result;
  };

  const source = grid("scan-image", image[0].length);
  source.setAttribute("role", "img");
  const sourcePixels = image.flatMap(row => row.map(() => {
    const cell = element("span", "scan-pixel");
    source.append(cell);
    return cell;
  }));
  const overlay = grid("filter-overlay", kernel[0].length);
  overlay.setAttribute("aria-hidden", "true");
  source.style.setProperty("--filter-size", (kernel[0].length / image[0].length * 100) + "%");
  const filter = grid("scan-weights", kernel[0].length);
  filter.setAttribute("role", "img");
  const weightCells = kernel.flat().map(() => {
    const badge = element("span", "scan-weight-badge");
    const tile = element("span", "scan-cell");
    overlay.append(badge);
    filter.append(tile);
    return { badge, tile };
  });
  source.append(overlay);

  const feature = grid("scan-output", output[0].length);
  const outputCells = output.flatMap((values, row) => values.map((_, col) => {
    const button = element("button", "scan-cell scan-output-cell");
    button.type = "button";
    button.dataset.cell = row + "-" + col;
    button.addEventListener("click", () => actions.select(row, col));
    feature.append(button);
    return button;
  }));
  const stages = element("div", "scan-figures");
  const shape = values => values.length + " × " + values[0].length;
  stages.append(figure("Input image", shape(image), source), figure("Filter weights", shape(kernel), filter),
    figure("Feature map", shape(output), feature));
  node.append(stages);

  const calculation = element("div", "scan-work");
  const products = grid("scan-products", kernel[0].length);
  const productCells = kernel.flat().map(() => {
    const tile = element("span", "scan-product");
    const operands = element("span", "product-operands");
    const value = element("strong", "product-value");
    tile.append(operands, value);
    products.append(tile);
    return { operands, value };
  });
  const result = element("div", "scan-result");
  const score = element("strong", "scan-score");
  result.append(element("span", "", "Sum of products"), score);
  calculation.append(figure("Pixel × weight", "Pairwise products", products), result);
  node.append(calculation);

  function update(data, row, col, playing) {
    const width = data.output[0].length;
    const position = row * width + col;
    const isLast = position === outputCells.length - 1;
    back.setAttribute("aria-disabled", position === 0);
    nextCell.setAttribute("aria-disabled", isLast);
    reset.setAttribute("aria-disabled", position === 0 && !playing);
    play.textContent = playing ? "Pause scan" : isLast ? "Replay scan" : "Play scan";
    progress.textContent = "Cell " + (position + 1) + " of " + outputCells.length + " · row " + (row + 1) + ", column " + (col + 1);
    const shift = 100 / data.kernel[0].length;
    overlay.style.transform = "translate(" + (col * shift) + "%, " + (row * shift) + "%)";

    data.image.flat().forEach((pixel, index) => {
      const cell = sourcePixels[index];
      cell.textContent = pixel;
      cell.dataset.pixel = pixel;
    });
    source.setAttribute("aria-label", "Input image " + shape(data.image) + ". Filter starts at row " +
      (row + 1) + ", column " + (col + 1) + ".");

    data.kernel.flat().forEach((weight, index) => {
      const value = formatValue(weight);
      const { badge, tile } = weightCells[index];
      badge.textContent = value;
      tile.textContent = value;
      tile.dataset.sign = weight < 0 ? "negative" : "positive";
    });
    filter.setAttribute("aria-label", "Filter weights by row. " + data.kernel.map(values => values.map(value => formatValue(value)).join(", ")).join("; "));

    data.output.flat().forEach((value, index) => {
      const button = outputCells[index];
      const revealed = index <= position;
      const text = formatValue(value);
      button.textContent = revealed ? text : "·";
      button.dataset.sign = value < 0 ? "negative" : "positive";
      button.toggleAttribute("data-pending", !revealed);
      button.setAttribute("aria-label", "Output cell " + (Math.floor(index / width) + 1) +
        ", " + (index % width + 1) + (revealed ? ", value " + text : ", not yet calculated"));
      button.setAttribute("aria-pressed", index === position);
    });

    data.products.forEach((values, y) => values.forEach((value, x) => {
      const { operands, value: tile } = productCells[y * values.length + x];
      operands.textContent = data.image[row + y][col + x] + " × " + formatValue(data.kernel[y][x]);
      tile.textContent = formatValue(value);
      tile.dataset.sign = value < 0 ? "negative" : "positive";
    }));
    score.textContent = formatValue(data.response);
  }

  return { node, update, cellCount: outputCells.length, columns: output[0].length };
}
