// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris
//
// The screen of the Flipper Zero, 128 x 64 pixels of one color, and the three views of its app:
// the menu of the models, the keyboard and the answer. Everything is at the same pixel as there.
//
// Gradio gives element, props (fonts, longest) and server (models, answer), whose functions return
// undefined when they fail.

const canvas = element.querySelector("canvas");
const said = element.querySelector(".said");
const pen = canvas.getContext("2d");
const INK = "#000";
const PAPER = "#ff8200";
const PIECE_MS = 35; // The Flipper writes about 30 pieces a second.
const LINE = 11;
const LINES = 5; // of an answer that show
const WIDTH = 120; // of the text of an answer

// The key, and where it is. The ones of several characters are drawn apart.
const ROWS = [
  [..."qwertyuiop0123"].map((key, i) => [key, i < 11 ? 2 + 9 * i : [101, 111, 121][i - 11], 37]),
  [...[..."asdfghjkl"].map((key, i) => [key, 2 + 9 * i, 49]), ["delete", 83, 41],
    ["4", 101, 49], ["5", 111, 49], ["6", 121, 49]],
  [...[..."zxcvbnm "].map((key, i) => [key, 2 + 9 * i, 61]), ["ask", 75, 52],
    ["7", 101, 61], ["8", 111, 61], ["9", 121, 61]],
];

const state = {
  view: "menu", models: [], position: 0, first: 0, status: "Loading...",
  text: "", selected: false, row: 0, column: 0, typing: false,
  answer: "", scroll: 0, asked: 0,
};

// Drawing

function box(x, y, width, height, color = INK) {
  pen.fillStyle = color;
  pen.fillRect(x, y, width, height);
}

function roundBox(x, y, width, height) {
  if (width < 3) return box(x, y, width, height);
  box(x + 1, y, width - 2, height);
  box(x, y + 1, width, height - 2);
}

function frame(x, y, width, height) {
  box(x + 1, y, width - 2, 1);
  box(x + 1, y + height - 1, width - 2, 1);
  box(x, y + 1, 1, height - 2);
  box(x + width - 1, y + 1, 1, height - 2);
}

function glyph(font, character) {
  return props.fonts[font][character] ?? props.fonts[font]["?"];
}

function write(font, x, y, text, color = INK) {
  pen.fillStyle = color;
  for (const character of text) {
    const [advance, left, top, rows] = glyph(font, character);
    rows.forEach((row, i) => [...row].forEach((dot, j) => {
      if (dot === "#") pen.fillRect(x + left + j, y + top + i, 1, 1);
    }));
    x += advance;
  }
}

function widthOf(text) {
  if (!text) return 0;
  let width = 0;
  for (const character of text) width += glyph("secondary", character)[0];
  // The last one ends where its picture does.
  const [advance, left, , rows] = glyph("secondary", text.at(-1));
  return rows.length ? width - advance + left + rows[0].length : width;
}

function scrollbar(position, total) {
  box(125, 0, 3, 64, PAPER);
  for (let y = 0; y < 64; y += 2) box(126, y, 1, 1);
  if (total) box(125, Math.trunc((64 / total) * position), 3, Math.trunc(Math.max(64 / total, 1)));
}

function drawMenu() {
  write("primary", 4, 11, state.models.length ? "Ask a model" : state.status);
  state.models.slice(state.first, state.first + 3).forEach((name, i) => {
    const chosen = state.first + i === state.position;
    if (chosen) roundBox(0, 17 + 16 * i, 123, 14);
    write("secondary", 6, 28 + 16 * i, name, chosen ? PAPER : INK);
  });
  scrollbar(state.position, state.models.length);
}

function drawKey(key, x, y, chosen) {
  const color = chosen ? PAPER : INK;
  if (key === "ask" || key === "delete") {
    const [width, height] = key === "ask" ? [24, 11] : [16, 9];
    (chosen ? roundBox : frame)(x, y, width, height);
    if (key === "ask") return write("secondary", x + 5, y + 9, "ask", color);
    box(x + 2, y + 4, 12, 1, color);
    box(x + 3, y + 3, 2, 3, color);
    return box(x + 4, y + 2, 1, 5, color);
  }
  if (chosen) box(x - 1, y - 8, 7, 10);
  if (key === " ") {
    box(x, y - 3, 1, 3, color);
    box(x, y - 1, 5, 1, color);
    return box(x + 4, y - 3, 1, 3, color);
  }
  const upper = state.selected || !state.text;
  write("keyboard", x, y, upper ? key.toUpperCase() : key, color);
}

function drawKeyboard() {
  write("secondary", 2, 8, `Ask ${state.models[state.position]}`);
  frame(1, 12, 126, 15);
  let x = 4;
  let room = 120;
  let text = state.text;
  if (widthOf(text) > room) {
    write("secondary", x, 22, "...");
    x += 6;
    room -= 8;
  }
  while (widthOf(text) > room) text = text.slice(1);
  if (state.selected) roundBox(x - 1, 14, widthOf(text) + 2, 10);
  else for (const i of [1, 2]) write("secondary", x + widthOf(text) + i, 22, "|");
  write("secondary", x, 22, text, state.selected ? PAPER : INK);
  ROWS.forEach((row, i) => row.forEach(([key, left, top], j) => {
    drawKey(key, left, top, i === state.row && j === state.column);
  }));
}

// Words stay whole unless they are longer than a line, and a space may go past the end, where it
// does not show.
function lines() {
  const out = [];
  let rest = state.answer;
  while (rest) {
    let [end, afterWord, used] = [0, 0, 0];
    for (; end < rest.length && rest[end] !== "\n"; end++) {
      used += glyph("secondary", rest[end])[0];
      if (used > WIDTH && rest[end] !== " ") {
        end = afterWord || end;
        break;
      }
      if (rest[end] === " ") afterWord = end + 1;
    }
    out.push(rest.slice(0, end));
    rest = rest.slice(rest[end] === "\n" ? end + 1 : end);
  }
  return out;
}

// The last line that can be the first one of the screen.
function furthest() {
  return Math.max(0, lines().length - LINES);
}

function drawAnswer() {
  frame(0, 0, 124, 64);
  scrollbar(state.scroll, furthest() && furthest() + 1);
  lines().slice(state.scroll, state.scroll + LINES)
    .forEach((line, i) => write("secondary", 3, 11 + LINE * i, line));
}

function draw() {
  box(0, 0, 128, 64, PAPER);
  ({ menu: drawMenu, keyboard: drawKeyboard, answer: drawAnswer })[state.view]();
}

// What the buttons do

function moveMenu(key) {
  const count = state.models.length;
  if (!count) return;
  if (key === "down" && state.position < count - 1) {
    state.position++;
    if (state.position - state.first > 1 && state.first < count - 3) state.first++;
  } else if (key === "down") {
    state.position = state.first = 0;
  } else if (key === "up" && state.position > 0) {
    state.position--;
    if (state.position === state.first && state.first > 0) state.first--;
  } else if (key === "up") {
    state.position = count - 1;
    state.first = Math.max(0, count - 3);
  } else if (key === "ok") {
    Object.assign(state, { view: "keyboard", text: "", selected: true, row: 0, column: 0 });
    state.typing = false;
  }
  say(state.view === "menu" ? state.models[state.position] : `Ask ${state.models[state.position]}`);
}

function press(key) {
  if (key === "ask") return ask();
  if (key === "delete") {
    state.text = state.selected ? "" : state.text.slice(0, -1);
  } else {
    if (state.selected) state.text = "";
    if (state.text.length < props.longest) state.text += state.text ? key : key.toUpperCase();
  }
  state.selected = false;
}

// Goes to the key of another row that is the nearest to the chosen one.
function changeRow(row) {
  if (!ROWS[row]) return;
  const [, x] = ROWS[state.row][state.column];
  const distances = ROWS[row].map(([, left]) => Math.abs(left - x));
  Object.assign(state, { row, column: distances.indexOf(Math.min(...distances)) });
}

function moveKeyboard(key) {
  const size = ROWS[state.row].length;
  if (key === "left") state.column = (state.column + size - 1) % size;
  if (key === "right") state.column = (state.column + 1) % size;
  if (key === "up") changeRow(state.row - 1);
  if (key === "down") changeRow(state.row + 1);
  if (key === "back") state.view = "menu";
  if (key === "ok" && state.typing) return ask();
  state.typing = false;
  if (key === "ok") press(ROWS[state.row][state.column][0]);
}

function moveAnswer(key) {
  if (key === "down") state.scroll = Math.min(state.scroll + 1, furthest());
  if (key === "up") state.scroll = Math.max(state.scroll - 1, 0);
  if (key === "back") {
    state.asked++;
    // The question is there to be edited, or replaced by typing.
    Object.assign(state, { view: "keyboard", selected: true, typing: false });
  }
}

function push(key) {
  ({ menu: moveMenu, keyboard: moveKeyboard, answer: moveAnswer })[state.view](key);
  draw();
}

function type(character) {
  if (state.view !== "keyboard") return;
  ROWS.forEach((row, i) => row.forEach(([key], j) => {
    if (key === character) Object.assign(state, { row: i, column: j });
  }));
  press(character);
  state.typing = true;
  draw();
}

function say(text) {
  said.textContent = text;
}

async function ask() {
  if (!state.text.trim()) return;
  const asked = ++state.asked;
  const question = state.text.toLowerCase().trim().replace(/ +/g, " ");
  Object.assign(state, { view: "answer", answer: `> ${question}\n\n`, scroll: 0 });
  draw();
  try {
    const pieces = await server.answer(state.models[state.position], state.text);
    if (!pieces) throw new Error("no answer");
    if (asked === state.asked) say(pieces.join(""));
    const slow = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    for (const piece of pieces) {
      if (slow) await new Promise((next) => setTimeout(next, PIECE_MS));
      if (asked !== state.asked) return;
      state.answer += piece;
      draw();
    }
  } catch {
    if (asked !== state.asked) return;
    state.answer += "Cannot read the model";
    say("Cannot read the model");
    draw();
  }
}

// The keys of the computer, the buttons of the page, and the screen itself

document.addEventListener("keydown", (event) => {
  if (![document.body, canvas].includes(event.target)) return;
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const buttons = {
    ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right",
    Enter: "ok", Escape: "back",
  };
  const typed = event.key.toLowerCase();
  if (buttons[event.key]) push(buttons[event.key]);
  else if (event.key === "Backspace") type("delete");
  else if (/^[a-z0-9 ]$/.test(typed)) type(typed);
  else return;
  event.preventDefault();
});

for (const button of element.querySelectorAll("button")) {
  button.addEventListener("click", () => push(button.dataset.key));
}

canvas.addEventListener("click", (event) => {
  const area = canvas.getBoundingClientRect();
  const style = getComputedStyle(canvas);
  const [left, top] = [parseFloat(style.paddingLeft), parseFloat(style.paddingTop)];
  const scale = (area.width - 2 * left) / 128;
  const x = (event.clientX - area.left - left) / scale;
  const y = (event.clientY - area.top - top) / scale;
  if (state.view === "menu") {
    const position = state.first + Math.floor((y - 16) / 16);
    if (y < 16 || position >= state.models.length) return;
    state.position = position;
    push("ok");
  } else if (state.view === "keyboard") {
    ROWS.forEach((row, i) => row.forEach(([key, keyX, keyY], j) => {
      const wide = key === "ask" ? 24 : key === "delete" ? 16 : 7;
      const keyTop = 29 + 12 * i;
      if (x < keyX - 1 || x >= keyX - 1 + Math.max(wide, 9) || y < keyTop || y >= keyTop + 12) return;
      Object.assign(state, { row: i, column: j, typing: false });
      push("ok");
    }));
  } else {
    push(y < 32 ? "up" : "down");
  }
});

draw();
server.models().then((names) => {
  if (!names) throw new Error("no list");
  state.models = names;
  state.status = "No model on the Hub";
}).catch(() => {
  state.status = "Cannot read the Hub";
}).finally(draw);
