"use strict";

const $ = id => document.getElementById(id);
const architectureList = $("architectures");
const stageList = $("stages");
const exampleSelect = $("example");
const layerControls = $("layer-controls");
const matrices = $("matrices");
const previous = $("previous");
const next = $("next");
const state = { model: "", stage: 0, input: null, channel: 0, time: 0, token: 0, row: 0, col: 0 };

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const span = element("span", "symbol symbol-" + name);
  span.setAttribute("aria-hidden", "true");
  span.append(element("i"), element("i"), element("i"), element("i"));
  return span;
}

const architectureButtons = new Map();
let stageButtons = [];
let scanView = null;
let scanTimer = null;

function setArchitecture(key) {
  if (state.model === key) return;
  const architecture = StudioModels[key];
  Object.assign(state, { model: key, stage: architecture.initial, channel: 0, token: 0 });
  loadExample(0);
  $("network-title").textContent = architecture.name;
  $("network-description").textContent = architecture.description;
  exampleSelect.replaceChildren(...architecture.examples.map(({ label }, i) => new Option(label, i)));
  for (const [id, button] of architectureButtons) button.setAttribute("aria-pressed", id === key);
  stageButtons = architecture.layers.map(({ name }, index) => {
    const button = element("button", "stage-button");
    button.type = "button";
    const figure = element("span", "stage-figure");
    figure.setAttribute("aria-hidden", "true");
    button.append(figure, element("span", "stage-label", name), element("span", "stage-shape"));
    button.addEventListener("click", () => setStage(index));
    return button;
  });
  stageList.replaceChildren(...stageButtons.map(button => {
    const item = element("li");
    item.append(button);
    return item;
  }));
  render();
  announce(architecture.name + ". " + architecture.layers[state.stage].name + " selected.");
}

function loadExample(index) {
  stopScan();
  state.input = structuredClone(StudioModels[state.model].examples[index].data);
  state.time = state.model === "rnn" ? state.input.length - 1 : 0;
  if (state.model === "cnn") {
    state.row = 0;
    state.col = 0;
  }
}

function setStage(index) {
  if (state.stage === index) return;
  stopScan();
  state.stage = index;
  state.row = 0;
  state.col = 0;
  render();
  announce(StudioModels[state.model].layers[index].name + " selected.");
}

function announce(text) {
  $("announcement").textContent = text;
}

function formatValue(value, percent) {
  if (!percent) return Number(value.toFixed(3)).toString().replace("-", "−");
  const scaled = value * 100;
  if (scaled > 0 && scaled < 0.1) return "<0.1%";
  if (scaled < 100 && scaled > 99.9) return ">99.9%";
  return Number(scaled.toFixed(1)) + "%";
}

function stopScan() {
  clearInterval(scanTimer);
  scanTimer = null;
}

function renderScanFrame() {
  const detail = StudioModels.cnn.forward(state.input, state)[1];
  scanView.update(detail.scan, state.row, state.col, scanTimer !== null);
  $("layer-calculation").textContent = detail.math;
  return detail.scan.response;
}

function focusScanCell(row, col) {
  stopScan();
  state.row = row;
  state.col = col;
  const value = renderScanFrame();
  announce("Output cell " + (row + 1) + ", " + (col + 1) + ". Value " + formatValue(value) + ".");
}

function scanAt(index) {
  return [Math.floor(index / scanView.columns), index % scanView.columns];
}

function scanPosition() {
  return state.row * scanView.columns + state.col;
}

function stepScan(delta) {
  const index = scanPosition() + delta;
  if (index >= 0 && index < scanView.cellCount) focusScanCell(...scanAt(index));
}

function playScan() {
  if (scanTimer !== null) {
    stopScan();
  } else {
    const last = scanView.cellCount - 1;
    if (scanPosition() === last) [state.row, state.col] = [0, 0];
    scanTimer = setInterval(() => {
      const index = scanPosition() + 1;
      [state.row, state.col] = scanAt(index);
      if (index === last) stopScan();
      renderScanFrame();
    }, 780);
  }
  renderScanFrame();
}

function makeMatrix(block) {
  const table = element("table", "matrix");
  const caption = element("caption");
  const nrows = block.values.length;
  const ncols = block.values[0].length;
  caption.append(element("span", "matrix-label", block.label), " ", element("span", "matrix-size", nrows + " × " + ncols));
  table.append(caption);
  const scale = block.scale ?? Math.max(1, ...block.values.flat().map(Math.abs));

  if (block.columns) {
    const head = table.createTHead().insertRow();
    if (block.rows) head.append(element("td"));
    for (const label of block.columns) {
      const cell = element("th", "", label);
      cell.scope = "col";
      head.append(cell);
    }
  }

  const body = table.createTBody();
  block.values.forEach((values, row) => {
    const tr = body.insertRow();
    if (block.rows) {
      const heading = element("th", "", block.rows[row]);
      heading.scope = "row";
      tr.append(heading);
    }
    values.forEach((value, col) => {
      const cell = tr.insertCell();
      const intensity = Math.min(Math.abs(value) / scale, 1);
      const [regionRow, regionCol, height, width = height] = block.region ?? [-1, -1, 0, 0];
      const selected = row >= regionRow && row < regionRow + height && col >= regionCol && col < regionCol + width;
      const text = formatValue(value, block.percent);
      const tile = element(block.cells ? "button" : "span", "tile", text);
      tile.dataset.sign = value < 0 ? "negative" : "positive";
      tile.style.setProperty("--strength", (intensity * 60 + 5) + "%");
      tile.title = (block.percent ? (value * 100).toPrecision(7) + "%" : Number(value.toPrecision(8)).toString());
      if (selected) tile.dataset.selected = "";
      if (block.cells) {
        const editing = block.cells === "pixel";
        tile.type = "button";
        tile.dataset.cell = row + "-" + col;
        tile.setAttribute("aria-label", (editing ? "Pixel " : "Output cell ") +
          (row + 1) + ", " + (col + 1) + ": " + text);
        tile.setAttribute("aria-pressed", editing ? value === 1 : selected);
        tile.addEventListener("click", () => {
          if (editing) {
            state.input[row][col] = 1 - value;
            exampleSelect.value = "";
          } else {
            state.row = row;
            state.col = col;
          }
          render();
          const replacement = matrices.querySelector('[data-cell="' + row + "-" + col + '"]');
          replacement?.focus({ preventScroll: true });
          announce(editing ? "Pixel " + (row + 1) + ", " + (col + 1) + " changed to " + (1 - value) + "." :
            "Selected output " + (row + 1) + ", " + (col + 1) + ". Value " + text + ".");
        });
      } else if (selected) {
        const label = element("span", "visually-hidden", " Highlighted.");
        tile.append(label);
      }
      cell.append(tile);
    });
  });
  const frame = element("div", "matrix-frame");
  frame.append(table);
  return frame;
}

function renderGroup(title, blocks, empty) {
  const group = element("section", "value-group");
  group.append(element("h4", "group-title", title));
  for (const block of blocks) group.append(makeMatrix(block));
  if (!blocks.length) group.append(element("p", "empty-value", empty));
  return group;
}

function renderControls(controls) {
  const focused = document.activeElement?.id;
  layerControls.replaceChildren(...controls.map(({ name, label, options }) => {
    const wrapper = element("label", "layer-control", label);
    const select = element("select");
    select.id = "control-" + name;
    select.replaceChildren(...options.map((option, i) => new Option(option, i)));
    select.value = state[name];
    select.addEventListener("change", () => {
      state[name] = Number(select.value);
      if (scanView) {
        stopScan();
        state.row = 0;
        state.col = 0;
      }
      render();
    });
    wrapper.append(select);
    return wrapper;
  }));
  if (focused?.startsWith("control-")) $(focused)?.focus({ preventScroll: true });
}

function renderValues(detail, lesson) {
  if (detail.scan) {
    if (!scanView) {
      scanView = createConvolutionScan(detail.scan, { play: playScan, step: stepScan, select: focusScanCell });
      matrices.replaceChildren(scanView.node);
    }
    scanView.update(detail.scan, state.row, state.col, scanTimer !== null);
    return;
  }
  scanView = null;

  const data = element("div", "data");
  const input = renderGroup("Input", detail.input, "Start of the network.");
  const output = renderGroup("Output", detail.output);
  const weights = renderGroup("Weights and parameters", detail.weights, "This layer has no learned weights.");
  data.append(input, output);
  weights.classList.add("parameters");
  if (state.model === "cnn" && state.stage === 0 && !exampleSelect.querySelector('option[value=""]')) {
    const custom = new Option("Custom image", "");
    custom.disabled = true;
    exampleSelect.append(custom);
  }
  const interactive = detail.output.find(block => block.cells);
  const hint = interactive && element("p", "value-hint", interactive.cells === "pixel" ?
    "Select a pixel to switch between dark and bright." : "Select an output cell to trace the input that produced it.");
  const diagram = StudioDiagrams.component(detail, state, lesson.name, time => {
    state.time = time;
    render();
    matrices.querySelector('[data-time="' + time + '"]').focus({ preventScroll: true });
    announce("Time step " + (time + 1) + " selected.");
  });
  matrices.replaceChildren(diagram, ...(hint ? [hint] : []), data, weights);
}

function render() {
  const architecture = StudioModels[state.model];
  const stages = architecture.forward(state.input, state);
  const detail = stages[state.stage];
  const lesson = architecture.layers[state.stage];
  renderValues(detail, lesson);
  StudioDiagrams.updateOverview(stageButtons, stages, state.model);
  renderControls(detail.controls);
  $("values-title").textContent = lesson.name + " values";
  $("layer-title").textContent = lesson.name;
  $("layer-description").textContent = lesson.description;
  $("layer-why").textContent = lesson.why;
  $("layer-calculation").textContent = detail.math;
  const reference = $("reference");
  reference.hidden = !lesson.reference;
  if (lesson.reference) [reference.textContent, reference.href] = lesson.reference;
  stageButtons.forEach((button, index) => {
    if (index === state.stage) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  $("step-count").textContent = "Layer " + (state.stage + 1) + " of " + stageButtons.length;
  previous.disabled = state.stage === 0;
  next.disabled = state.stage === stageButtons.length - 1;
}

for (const [key, { short, category, icon: symbol }] of Object.entries(StudioModels)) {
  const button = element("button", "architecture-button");
  const description = element("span", "architecture-text");
  description.append(element("strong", "", short), element("small", "", category));
  button.type = "button";
  button.append(icon(symbol), description);
  button.addEventListener("click", () => setArchitecture(key));
  architectureList.append(button);
  architectureButtons.set(key, button);
}

exampleSelect.addEventListener("change", () => {
  if (exampleSelect.value === "") return;
  loadExample(Number(exampleSelect.value));
  render();
  announce(exampleSelect.selectedOptions[0].textContent + " loaded.");
});
previous.addEventListener("click", () => {
  setStage(state.stage - 1);
  (previous.disabled ? stageButtons[0] : previous).focus({ preventScroll: true });
});
next.addEventListener("click", () => {
  setStage(state.stage + 1);
  (next.disabled ? stageButtons.at(-1) : next).focus({ preventScroll: true });
});
setArchitecture("cnn");
