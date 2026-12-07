"use strict";

(() => {
  const tray = document.querySelector("#dice-tray");
  const size = document.querySelector("#table-count");
  const rollAll = document.querySelector("#roll-dice");
  const facesReadout = document.querySelector("#table-faces");
  const totalReadout = document.querySelector("#table-total");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const pipPositions = [[4], [0, 8], [0, 4, 8], [0, 2, 6, 8], [0, 2, 4, 6, 8], [0, 2, 3, 5, 6, 8]];
  // Each pair turns the corresponding physical face toward the viewer.
  const angles = [[0, 0], [0, -90], [-90, 0], [90, 0], [0, 90], [0, 180]];
  const randomByte = new Uint8Array(1);
  const dice = [];
  let rolling = false;

  function rollFace() {
    // Accept 252 byte values so each of the six faces has exactly 42 outcomes.
    do {
      crypto.getRandomValues(randomByte);
    } while (randomByte[0] >= 252);
    return (randomByte[0] % 6) + 1;
  }

  function rotation(pitch, yaw) {
    return `rotateX(${pitch}deg) rotateY(${yaw}deg)`;
  }

  function showFace(die, face) {
    die.face = face;
    die.cube.style.transform = rotation(...angles[face - 1]);
    die.button.dataset.face = face;
    die.button.setAttribute("aria-label", `Reroll die ${die.position}, showing ${face}`);
  }

  function makeDie(position) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "table-die";

    const viewport = document.createElement("span");
    viewport.className = "table-die-view";
    viewport.setAttribute("aria-hidden", "true");
    const cube = document.createElement("span");
    cube.className = "table-die-cube";

    for (const positions of pipPositions) {
      const face = document.createElement("span");
      face.className = "table-die-face";
      for (const index of positions) {
        const pip = document.createElement("span");
        pip.className = "table-die-pip";
        pip.style.gridRow = Math.floor(index / 3) + 1;
        pip.style.gridColumn = (index % 3) + 1;
        face.append(pip);
      }
      cube.append(face);
    }

    viewport.append(cube);
    button.append(viewport);
    const die = { button, cube, position, face: 1 };
    showFace(die, rollFace());
    button.addEventListener("click", () => roll([die]));
    return die;
  }

  function updateReadout() {
    const values = dice.map((die) => die.face);
    facesReadout.textContent = `Showing ${values.join(", ")}`;
    totalReadout.textContent = values.reduce((total, value) => total + value, 0);
  }

  function setRolling(active) {
    rolling = active;
    size.disabled = active;
    rollAll.setAttribute("aria-disabled", String(active));
    for (const die of dice) {
      die.button.setAttribute("aria-disabled", String(active));
    }
  }

  async function spin(die, face, index) {
    if (!reducedMotion.matches && die.cube.animate) {
      const [pitch, yaw] = angles[face - 1];
      const direction = index % 2 ? -1 : 1;
      const animation = die.cube.animate([
        { transform: rotation(...angles[die.face - 1]) },
        { transform: rotation(pitch + direction * 360, yaw - direction * 360) },
      ], { duration: 390 + index * 75, easing: "cubic-bezier(.2,.65,.2,1)", fill: "forwards" });
      try {
        await animation.finished;
      } finally {
        showFace(die, face);
        animation.cancel();
      }
      return;
    }
    showFace(die, face);
  }

  async function roll(targets) {
    if (rolling) return;
    setRolling(true);
    try {
      await Promise.allSettled(targets.map((die, index) => spin(die, rollFace(), index)));
      updateReadout();
    } finally {
      setRolling(false);
    }
  }

  function setDiceCount() {
    const count = Number(size.value);
    while (dice.length < count) {
      const die = makeDie(dice.length + 1);
      dice.push(die);
      tray.append(die.button);
    }
    while (dice.length > count) dice.pop().button.remove();
    rollAll.textContent = count === 1 ? "Roll die" : "Roll all dice";
    updateReadout();
  }

  size.addEventListener("change", setDiceCount);
  rollAll.addEventListener("click", () => roll(dice));
  setDiceCount();
})();
