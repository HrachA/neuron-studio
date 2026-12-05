"use strict";

const StudioDiagrams = (() => {
  function miniature(block, style = "grid") {
    const square = element("span", "miniature miniature-" + style);
    const { values, region } = block;
    const width = values[0].length;
    const scale = block.scale ?? Math.max(1, ...values.flat().map(Math.abs));
    square.style.setProperty("--columns", width);
    values.forEach((row, y) => row.forEach((value, x) => {
      const cell = element("i", "miniature-cell");
      const proportion = Math.min(Math.abs(value) / scale, 1);
      cell.style.setProperty("--tint", (10 + proportion * 84) + "%");
      if (value < 0) cell.dataset.negative = "";
      if (region && y >= region[0] && x >= region[1] &&
        y < region[0] + region[2] && x < region[1] + (region[3] ?? region[2])) {
        cell.dataset.highlighted = "";
      }
      square.append(cell);
    }));
    return square;
  }

  function previewStyle(model, block) {
    if (block.percent) return "probabilities";
    if (model === "mlp") return "neurons";
    if (block.values.length === 1) return "vector";
    return "grid";
  }

  function previewBlocks(blocks, model) {
    const preview = element("span", "miniature-stack");
    if (blocks.length > 1) preview.classList.add("shared-maps");
    for (const block of blocks) preview.append(miniature(block, previewStyle(model, block)));
    return preview;
  }

  function updateOverview(buttons, stages, model) {
    buttons.forEach((button, index) => {
      const figure = button.querySelector(".stage-figure");
      const stage = stages[index];
      const blocks = stage.overview ?? [stage.output.at(-1)];
      const block = blocks[0];
      const height = block.values.length;
      const width = block.values[0].length;
      const count = stage.overview?.length ?? stage.output.length;
      const shape = model === "mlp" ? width + (width === 1 ? " value" : " values") :
        model === "rnn" && index === 1 ? width + " time steps" :
          height + " × " + width + (count > 1 ? " × " + count : "");
      const previews = stage.overview ?? stage.output;
      figure.replaceChildren(previewBlocks(previews, model));
      button.querySelector(".stage-shape").textContent = shape;
    });
  }

  function visualCard(label, blocks, model) {
    const card = element("div", "visual-card");
    const pictures = element("div", "visual-card-pictures");
    for (const block of blocks) {
      const picture = element("div", "visual-picture");
      const visual = miniature(block, previewStyle(model, block));
      visual.setAttribute("aria-hidden", "true");
      picture.append(visual, element("span", "", block.label));
      pictures.append(picture);
    }
    card.append(element("span", "visual-label", label), pictures);
    return card;
  }

  function flow(detail, model, lesson) {
    const figure = element("div", "component-visual layer-flow");
    figure.setAttribute("aria-label", lesson + " diagram");
    if (detail.input.length) {
      figure.append(visualCard("Input", detail.input, model), element("span", "visual-arrow", "→"));
    }
    const operation = element("span", "visual-operation", lesson);
    if (detail.input.length) figure.append(operation, element("span", "visual-arrow", "→"));
    figure.append(visualCard("Output", detail.output, model));
    return figure;
  }

  function activation(detail, row, col, pooling) {
    const input = detail.input[0];
    const output = detail.output[0].values[row][col];
    const frame = element("div", "component-visual activation-visual");
    const inputs = element("div", "activation-cells");
    const region = pooling ? input.region : [row, col, 1];
    const [y, x, size] = region;
    for (const values of input.values.slice(y, y + size)) {
      for (const value of values.slice(x, x + size)) {
        const cell = element("span", "activation-value", formatValue(value));
        if (pooling && value === output) cell.dataset.winner = "";
        inputs.append(cell);
      }
    }
    const arrow = element("span", "visual-arrow", "→");
    arrow.setAttribute("aria-hidden", "true");
    frame.append(inputs, element("span", "visual-operation", pooling ? "Take the maximum" : "max(0, x)"),
      arrow, element("strong", "activation-value", formatValue(output)));
    return frame;
  }

  function probabilities(block) {
    const visual = element("div", "component-visual magnitude-plot");
    block.values[0].forEach((value, index) => {
      const row = element("div", "magnitude-row");
      const label = block.columns?.[index] ?? block.label;
      const track = element("span", "magnitude-track");
      const bar = element("span", "magnitude-bar");
      bar.style.width = value * 100 + "%";
      track.setAttribute("aria-hidden", "true");
      track.append(bar);
      row.append(element("span", "", label), track, element("strong", "", formatValue(value, true)));
      visual.append(row);
    });
    return visual;
  }

  function recurrence(detail, time, onTime) {
    const hidden = detail.output[0];
    const chain = element("div", "component-visual recurrent-chain");
    chain.append(element("span", "initial-state", "h₀ = 0"));
    hidden.values[0].forEach((value, i) => {
      const arrow = element("span", "visual-arrow", "→");
      arrow.setAttribute("aria-hidden", "true");
      const button = element("button", "time-node");
      button.type = "button";
      button.dataset.time = i;
      button.setAttribute("aria-pressed", time === i);
      button.append(element("span", "", hidden.columns[i]), element("strong", "", "h" + (i + 1) + " = " + formatValue(value)));
      button.addEventListener("click", () => onTime(i));
      chain.append(arrow, button);
    });
    return chain;
  }

  function dense(detail) {
    const inputs = detail.input[0];
    const outputs = detail.output[0];
    const weights = detail.weights[0].values;
    const diagram = element("div", "component-visual dense-visual");
    const graph = element("div", "neuron-graph");
    const source = inputs.values[0];
    const target = outputs.values[0];
    graph.style.setProperty("--graph-height", Math.max(source.length, target.length) * 39 + 12 + "px");
    diagram.append(graph);
    const position = (index, length) => (index + 0.5) / length;

    source.forEach((_, i) => target.forEach((__, j) => {
      const edge = element("span", "neuron-edge");
      const from = position(i, source.length);
      const to = position(j, target.length);
      const weight = weights[j][i];
      edge.style.setProperty("--from", from * 100 + "%");
      edge.style.setProperty("--to", to * 100 + "%");
      edge.style.setProperty("--weight", (1 + Math.min(Math.abs(weight), 10) * .18) + "px");
      if (weight < 0) edge.dataset.negative = "";
      edge.setAttribute("aria-hidden", "true");
      graph.append(edge);
    }));

    for (const [block, values, side] of [[inputs, source, "left"], [outputs, target, "right"]]) {
      values.forEach((value, i) => {
        const label = block.columns?.[i] ?? block.label;
        const node = element("span", "graph-node graph-node-" + side);
        node.style.top = position(i, values.length) * 100 + "%";
        node.append(element("span", "node-label", label), element("strong", "", formatValue(value)));
        graph.append(node);
      });
    }
    return diagram;
  }

  function component(detail, state, name, onTime) {
    const { model, stage, row, col, time, token } = state;
    if (model === "cnn" && (stage === 2 || stage === 3)) return activation(detail, row, col, stage === 3);
    if (model === "mlp" && (stage === 1 || stage === 3)) return dense(detail);
    if (model === "rnn" && stage === 1) return recurrence(detail, time, onTime);
    if (model === "transformer" && stage === 3) {
      const attention = detail.output.at(-1);
      return probabilities({ ...attention, values: [attention.values[token]] });
    }
    if (detail.output.length === 1 && detail.output[0].percent) return probabilities(detail.output[0]);
    return flow(detail, model, name);
  }

  return { component, updateOverview };
})();
