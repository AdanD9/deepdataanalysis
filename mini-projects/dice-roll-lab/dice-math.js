"use strict";

function exactCounts(numberOfDice) {
  let combinations = [1];
  for (let die = 0; die < numberOfDice; die += 1) {
    const next = Array(combinations.length + 6).fill(0);
    combinations.forEach((count, sum) => {
      for (let face = 1; face <= 6; face += 1) next[sum + face] += count;
    });
    combinations = next;
  }
  return combinations;
}

function simulate(numberOfDice, rolls, startingSeed) {
  const counts = Array(6 * numberOfDice + 1).fill(0);
  let state = startingSeed;
  let runningSum = 0;
  for (let roll = 0; roll < rolls; roll += 1) {
    let sum = 0;
    for (let die = 0; die < numberOfDice; die += 1) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      sum += 1 + Math.floor(state / 2 ** 32 * 6);
    }
    counts[sum] += 1;
    runningSum += sum;
  }
  return { counts, mean: runningSum / rolls };
}
