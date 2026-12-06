"use strict";

const $ = id => document.getElementById(id);
const architectureList = $("architectures");
const stageList = $("stages");
const exampleSelect = $("example");
const layerControls = $("layer-controls");
const matrices = $("matrices");
const state = { model: "", stage: 0, input: null, settings: {}, filterPresets: [], kernels: new Map(),
  compareFilters: false, channel: 0, time: 0, token: 0, row: 0, col: 0 };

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
const settingsByModel = new Map();
let stageButtons = [];
let layerPlayback = null;
let networkPlayback = null;
let layerStarts = [];

function scanDelay(kind) {
  return kind === "pooling" ? 1250 : 850;
}

function syncNetworkPosition(step) {
  networkPlayback?.seek(layerStarts[state.stage] + step, { renderFrame: false });
}

function mountNetworkSettings(architecture) {
  const settings = settingsByModel.get(state.model) ??
    Object.fromEntries(architecture.settings.map(({ name, initial }) => [name, initial]));
  settingsByModel.set(state.model, settings);
  state.settings = settings;
  $("setting-controls").replaceChildren(...architecture.settings.map(({ name, label, options }) => {
    const wrapper = element("label", "setting-label", label);
    const select = element("select");
    select.id = "setting-" + name;
    select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
    select.value = settings[name];
    select.addEventListener("change", () => {
      const [value, text] = options[select.selectedIndex];
      settings[name] = value;
      rebuildNetwork(architecture);
      announce(label + " set to " + text + ". Network calculations updated.");
    });
    wrapper.append(select);
    return wrapper;
  }));
}

function rebuildNetwork(architecture) {
  Object.assign(state, { row: 0, col: 0, time: 0 });
  mountNetworkPlayback(architecture);
  render();
}

function mountNetworkPlayback(architecture) {
  networkPlayback?.stop();
  const layers = architecture.layers;
  const stages = architecture.forward(state.input, state);
  const frames = [];
  layerStarts = stages.map((detail, stage) => {
    const start = frames.length;
    const trace = detail.trace?.();
    const count = detail.scan ? detail.scan.output.length * detail.scan.output[0].length : trace?.length ?? 1;
    const delay = detail.scan ? scanDelay(detail.scan.kind) : trace ? 1250 : 1600;
    const unit = detail.scan ? "Cell" : "Step";
    for (let step = 0; step < count; step++) {
      frames.push({ stage, step, count, unit, delay: delay + (count > 1 && step === count - 1 ? 300 : 0) });
    }
    return start;
  });
  const describe = ({ stage, step, count, unit }) => "Layer " + (stage + 1) + " of " + layers.length +
    " · " + layers[stage].name + (count > 1 ? " · " + unit + " " + (step + 1) + " of " + count : "");
  networkPlayback = createPlayback({
    count: frames.length,
    unit: "calculation",
    initial: layerStarts[state.stage],
    startAtBeginning: true,
    delay: index => frames[index].delay,
    labels: {
      play: "Play network", pause: "Pause network", resume: "Resume network",
      replay: "Replay network", reset: "Reset network"
    },
    describe: index => describe(frames[index]),
    onInteract: () => layerPlayback?.pause(),
    onFrame(index) {
      const { stage, step } = frames[index];
      if (stage === state.stage) {
        layerPlayback?.seek(step);
        return;
      }
      state.stage = stage;
      state.row = 0;
      state.col = 0;
      render(step);
      announce("Layer " + (stage + 1) + " of " + layers.length + ". " + layers[stage].name + ".");
    },
    announceFrame: index => announce(describe(frames[index]))
  });
  $("network-playback").replaceChildren(networkPlayback.node);
}

function setArchitecture(key) {
  if (state.model === key) return;
  const architecture = StudioModels[key];
  Object.assign(state, { model: key, stage: architecture.initial, channel: 0, token: 0 });
  loadExample(0);
  mountNetworkSettings(architecture);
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
    button.addEventListener("click", () => {
      if (index !== state.stage) networkPlayback.select(layerStarts[index]);
      else {
        networkPlayback.pause();
        layerPlayback?.pause();
      }
    });
    return button;
  });
  stageList.replaceChildren(...stageButtons.map(button => {
    const item = element("li");
    item.append(button);
    return item;
  }));
  rebuildNetwork(architecture);
  announce(architecture.name + ". " + architecture.layers[state.stage].name + " selected.");
}

function loadExample(index) {
  state.input = structuredClone(StudioModels[state.model].examples[index].data);
}

function announce(text) {
  $("announcement").textContent = text;
}

function formatValue(value, percent) {
  if (!percent) return compactNumber(value).replaceAll("-", "−");
  const scaled = value * 100;
  if (scaled > 0 && scaled < 0.1) return "<0.1%";
  if (scaled < 100 && scaled > 99.9) return ">99.9%";
  return Number(scaled.toFixed(1)) + "%";
}

function mountWindowScan(detail, step) {
  const { output, kind, window: size } = detail.scan;
  const cols = output[0].length;
  const count = output.length * cols;
  const compare = kind === "convolution" && state.compareFilters;
  const channels = compare ? [0, 1] : [state.channel];
  let activeScan = detail.scan;
  const kernelKey = channel => cnnKernelKey(size, channel, activeScan.filters[channel].preset.id);
  const scan = createWindowScan(detail.scan, channels, {
    select: (row, col) => layerPlayback.select(row * cols + col),
    pause() {
      networkPlayback?.pause();
      layerPlayback?.pause();
    },
    edit(channel, row, col, value) {
      const kernel = activeScan.filters[channel].kernel.map(values => values.slice());
      kernel[row][col] = value;
      state.kernels.set(kernelKey(channel), kernel);
      refresh();
      announceOutput("Filter weight updated.");
    },
    reset(channel) {
      state.kernels.delete(kernelKey(channel));
      refresh();
      announceOutput("Preset filter restored.");
    },
    preset(channel, id) {
      state.filterPresets[channel] = id;
      const stages = refresh();
      if (!compare) renderControls(stages[state.stage]);
      const name = activeScan.filters[channel].preset.label;
      announceOutput((compare ? "Map " + (channel + 1) + ". " : "") + name + " selected.");
    }
  });

  function draw(position) {
    state.row = Math.floor(position / cols);
    state.col = position % cols;
    const stages = StudioModels.cnn.forward(state.input, state);
    const current = stages[state.stage];
    activeScan = current.scan;
    scan.update(activeScan, state.row, state.col);
    $("layer-calculation").textContent = compare ?
      activeScan.filters.map((filter, index) => "Map " + (index + 1) + " · " + filter.preset.label +
        "\n" + filter.math).join("\n\n") : current.math;
    syncNetworkPosition(position);
    return stages;
  }

  function refresh() {
    const stages = draw(state.row * cols + state.col);
    StudioDiagrams.updateOverview(stageButtons, stages, state.model);
    return stages;
  }

  function announceOutput(message) {
    const value = channel => formatValue(activeScan.filters[channel].response);
    const response = compare ? "Map 1 value " + value(0) + ". Map 2 value " + value(1) :
      "Value " + (kind === "convolution" ? value(state.channel) : formatValue(activeScan.response));
    announce(message + " " + response + ".");
  }

  layerPlayback = createPlayback({
    count,
    unit: "cell",
    initial: step ?? 0,
    delay: scanDelay(kind),
    onInteract: () => networkPlayback?.pause(),
    describe: position => "Cell " + (position + 1) + " of " + count + " · row " +
      (Math.floor(position / cols) + 1) + ", column " + (position % cols + 1),
    onFrame: draw,
    announceFrame() {
      announceOutput("Output cell " + (state.row + 1) + ", " + (state.col + 1) + ".");
    }
  });
  scan.node.prepend(layerPlayback.node);
  matrices.replaceChildren(scan.node);
  layerPlayback.show();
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
      const pending = block.reveal !== undefined && row * ncols + col >= block.reveal;
      const tile = element(block.cells === "pixel" ? "button" : "span", "tile", pending ? "·" : text);
      tile.dataset.sign = value < 0 ? "negative" : "positive";
      tile.style.setProperty("--strength", (intensity * 60 + 5) + "%");
      if (pending) {
        tile.dataset.pending = "";
        tile.setAttribute("aria-label", "Not yet copied");
      } else {
        tile.title = block.percent ? (value * 100).toPrecision(7) + "%" : Number(value.toPrecision(8)).toString();
      }
      if (selected) tile.dataset.selected = "";
      if (block.cells === "pixel") {
        tile.type = "button";
        tile.dataset.cell = row + "-" + col;
        tile.setAttribute("aria-label", "Pixel " + (row + 1) + ", " + (col + 1) + ": " + text);
        tile.setAttribute("aria-pressed", value === 1);
        tile.addEventListener("click", () => {
          networkPlayback?.pause();
          state.input[row][col] = 1 - value;
          exampleSelect.value = "";
          render();
          const replacement = matrices.querySelector('[data-cell="' + row + "-" + col + '"]');
          replacement?.focus({ preventScroll: true });
          announce("Pixel " + (row + 1) + ", " + (col + 1) + " changed to " + (1 - value) + ".");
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

function renderControls({ controls, traceCursor, scan }) {
  const focused = document.activeElement?.id;
  const convolution = scan?.kind === "convolution";
  const compare = convolution && state.compareFilters;
  const selects = compare ? [] : controls;
  layerControls.replaceChildren(...selects.map(({ name, label, options }) => {
    const wrapper = element("label", "layer-control", label);
    const select = element("select");
    select.id = "control-" + name;
    select.replaceChildren(...options.map((option, i) => new Option(option, i)));
    select.value = state[name];
    select.addEventListener("change", () => {
      networkPlayback?.pause();
      const index = Number(select.value);
      if (name === traceCursor && layerPlayback) return layerPlayback.select(index);
      state[name] = index;
      state.row = 0;
      state.col = 0;
      render();
    });
    wrapper.append(select);
    return wrapper;
  }));
  if (convolution) {
    const button = element("button", "step-button compare-filters", "Compare filters");
    button.id = "control-compare-filters";
    button.type = "button";
    button.setAttribute("aria-pressed", compare);
    button.addEventListener("click", () => {
      networkPlayback?.pause();
      state.compareFilters = !compare;
      render(state.row * scan.output[0].length + state.col);
      announce(state.compareFilters ? "Comparing both filters." : "Showing one filter.");
    });
    layerControls.append(button);
  }
  if (focused?.startsWith("control-")) $(focused)?.focus({ preventScroll: true });
}

function renderLayerData(content, detail, lesson) {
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
  const hint = detail.output.some(block => block.cells === "pixel") &&
    element("p", "value-hint", "Select a pixel to switch between dark and bright.");
  const diagram = StudioDiagrams.component(detail, state, lesson.name, time => layerPlayback.select(time));
  const focusTime = document.activeElement?.dataset.time;
  content.replaceChildren(diagram, ...(hint ? [hint] : []), data, weights);
  if (focusTime !== undefined) content.querySelector('[data-time="' + focusTime + '"]')?.focus({ preventScroll: true });
}

function mountTrace(detail, lesson, content, step) {
  const timeline = element("section", "trace-player");
  timeline.setAttribute("aria-label", lesson.name + " playback");
  const display = element("div", "trace-display");
  const frames = detail.trace();
  const cursor = detail.traceCursor;
  layerPlayback = createPlayback({
    count: frames.length,
    initial: step ?? (cursor ? state[cursor] : 0),
    onInteract: () => networkPlayback?.pause(),
    onFrame(index) {
      const { title, description, blocks } = frames[index];
      const card = element("div", "trace-frame");
      const values = element("div", "trace-values");
      values.append(...blocks.map(makeMatrix));
      card.append(element("h4", "", title), element("p", "", description), values);
      display.replaceChildren(card);
      if (cursor && state[cursor] !== index) {
        state[cursor] = index;
        const current = StudioModels[state.model].forward(state.input, state)[state.stage];
        renderLayerData(content, current, lesson);
        $("layer-calculation").textContent = current.math;
        const select = $("control-" + cursor);
        if (select) select.value = index;
      }
      syncNetworkPosition(index);
    },
    announceFrame(index) {
      announce("Step " + (index + 1) + ". " + frames[index].title + ".");
    }
  });
  timeline.append(layerPlayback.node, display);
  matrices.replaceChildren(timeline, content);
  layerPlayback.show();
}

function renderValues(detail, lesson, step) {
  layerPlayback?.stop();
  layerPlayback = null;
  if (detail.scan) return mountWindowScan(detail, step);

  const content = element("div");
  renderLayerData(content, detail, lesson);
  if (detail.trace) mountTrace(detail, lesson, content, step);
  else matrices.replaceChildren(content);
}

function render(step) {
  const architecture = StudioModels[state.model];
  const stages = architecture.forward(state.input, state);
  const detail = stages[state.stage];
  const lesson = architecture.layers[state.stage];
  $("inspection").toggleAttribute("data-compare-filters", detail.scan?.kind === "convolution" && state.compareFilters);
  StudioDiagrams.updateOverview(stageButtons, stages, state.model);
  renderControls(detail);
  $("values-title").textContent = lesson.name + " values";
  $("layer-title").textContent = lesson.name;
  $("layer-description").textContent = detail.description ?? lesson.description;
  $("layer-why").textContent = detail.why ?? lesson.why;
  $("layer-calculation").textContent = detail.math;
  const reference = $("reference");
  reference.hidden = !lesson.reference;
  if (lesson.reference) [reference.textContent, reference.href] = lesson.reference;
  stageButtons.forEach((button, index) => {
    if (index === state.stage) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
    button.parentElement.toggleAttribute("data-passed", index < state.stage);
    button.parentElement.toggleAttribute("data-handoff", index === state.stage - 1);
  });
  renderValues(detail, lesson, step);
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
  rebuildNetwork(StudioModels[state.model]);
  announce(exampleSelect.selectedOptions[0].textContent + " loaded.");
});
$("inspection").addEventListener("focusin", () => networkPlayback?.pause());
$("network-settings").addEventListener("focusin", () => {
  networkPlayback?.pause();
  layerPlayback?.pause();
});
setArchitecture("cnn");
