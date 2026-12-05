"use strict";

function createPlayback({
  count, unit = "step", delay = 1250, initial = 0, startAtBeginning = false,
  labels, describe, onInteract, onFrame, announceFrame
}) {
  const node = element("div", "scan-toolbar");
  const play = element("button", "step-button step-primary");
  const back = element("button", "step-button", "Previous " + unit);
  const next = element("button", "step-button", "Next " + unit);
  const reset = element("button", "step-button", labels?.reset ?? "Reset");
  const progress = element("p", "scan-progress");
  for (const button of [play, back, next, reset]) button.type = "button";
  node.append(play, back, next, reset, progress);

  let position = initial;
  let timer = null;
  let started = false;
  const last = count - 1;
  const names = labels ?? (unit === "cell" ?
    { play: "Play scan", pause: "Pause scan", replay: "Replay scan" } :
    { play: "Play", pause: "Pause", replay: "Replay" });

  function updateControls() {
    const waitingForFirstPlay = startAtBeginning && !started;
    play.textContent = timer !== null ? names.pause :
      position === last && !waitingForFirstPlay ? names.replay :
        position > 0 && started && names.resume ? names.resume : names.play;
    play.setAttribute("aria-disabled", last === 0);
    back.setAttribute("aria-disabled", position === 0);
    next.setAttribute("aria-disabled", position === last);
    reset.setAttribute("aria-disabled", position === 0 && timer === null);
    progress.textContent = describe?.(position) ??
      unit[0].toUpperCase() + unit.slice(1) + " " + (position + 1) + " of " + count;
  }

  function stop() {
    clearTimeout(timer);
    timer = null;
  }

  function pause() {
    if (timer === null) return;
    stop();
    updateControls();
  }

  function show() {
    updateControls();
    onFrame(position);
  }

  function select(index) {
    if (index < 0 || index > last) return;
    onInteract?.();
    stop();
    position = index;
    show();
    announceFrame?.(position);
  }

  function seek(index, { renderFrame = true } = {}) {
    if (index === position || index < 0 || index > last) return;
    stop();
    position = index;
    if (renderFrame) show();
    else updateControls();
  }

  function schedule() {
    const interval = typeof delay === "function" ? delay(position) : delay;
    timer = setTimeout(() => {
      position++;
      if (position === last) timer = null;
      else schedule();
      show();
    }, interval);
  }

  play.addEventListener("click", () => {
    if (last === 0) return;
    onInteract?.();
    if (timer !== null) {
      pause();
      return;
    }
    const fromBeginning = position === last || (startAtBeginning && !started);
    if (fromBeginning) position = 0;
    started = true;
    schedule();
    if (fromBeginning) show();
    else updateControls();
  });
  back.addEventListener("click", () => select(position - 1));
  next.addEventListener("click", () => select(position + 1));
  reset.addEventListener("click", () => {
    if (position !== 0 || timer !== null) select(0);
  });
  updateControls();
  return { node, show, stop, pause, select, seek };
}
