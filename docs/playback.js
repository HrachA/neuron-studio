"use strict";

function createPlayback({ count, unit = "step", delay = 1250, initial = 0, describe, onFrame, announceFrame }) {
  const node = element("div", "scan-toolbar");
  const play = element("button", "step-button step-primary");
  const back = element("button", "step-button", "Previous " + unit);
  const next = element("button", "step-button", "Next " + unit);
  const reset = element("button", "step-button", "Reset");
  const progress = element("p", "scan-progress");
  for (const button of [play, back, next, reset]) button.type = "button";
  node.append(play, back, next, reset, progress);

  let position = initial;
  let timer = null;
  const last = count - 1;
  const scan = unit === "cell";

  function updateControls() {
    play.textContent = timer !== null ? (scan ? "Pause scan" : "Pause") :
      position === last ? (scan ? "Replay scan" : "Replay") : (scan ? "Play scan" : "Play");
    play.setAttribute("aria-disabled", last === 0);
    back.setAttribute("aria-disabled", position === 0);
    next.setAttribute("aria-disabled", position === last);
    reset.setAttribute("aria-disabled", position === 0 && timer === null);
    progress.textContent = describe?.(position) ??
      unit[0].toUpperCase() + unit.slice(1) + " " + (position + 1) + " of " + count;
  }

  function stop() {
    clearInterval(timer);
    timer = null;
  }

  function show() {
    updateControls();
    onFrame(position);
  }

  function select(index) {
    if (index < 0 || index > last) return;
    stop();
    position = index;
    show();
    announceFrame?.(position);
  }

  play.addEventListener("click", () => {
    if (last === 0) return;
    if (timer !== null) {
      stop();
      updateControls();
      return;
    }
    const replay = position === last;
    if (replay) position = 0;
    timer = setInterval(() => {
      position++;
      if (position === last) stop();
      show();
    }, delay);
    if (replay) show();
    else updateControls();
  });
  back.addEventListener("click", () => select(position - 1));
  next.addEventListener("click", () => select(position + 1));
  reset.addEventListener("click", () => {
    if (position !== 0 || timer !== null) select(0);
  });
  updateControls();
  return { node, show, stop, select };
}
