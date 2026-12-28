const form = document.querySelector("#question-form");
const question = document.querySelector("#question");
const submit = document.querySelector("#submit");
const clear = document.querySelector("#clear");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
const empty = document.querySelector("#empty");
const panel = document.querySelector(".result-panel");
const scoreList = document.querySelector("#scores");
const examples = [...document.querySelectorAll("[data-example]")];

let ready = false;
let busy = false;

function updateInput() {
  document.querySelector("#count").textContent = question.value.length + " / " + question.maxLength;
  submit.disabled = !ready || busy || !question.value.trim();
  clear.disabled = busy || !question.value;
}

function setStatus(message, error = false) {
  status.textContent = message;
  status.classList.toggle("error", error);
}

function resetResult() {
  result.hidden = true;
  empty.hidden = false;
  if (ready && !busy) setStatus("");
}

function showResult(scores) {
  const format = (score) => (score.probability * 100).toFixed(2) + "%";
  document.querySelector("#top-category").textContent = scores[0].category;
  document.querySelector("#top-probability").textContent = format(scores[0]);
  scoreList.replaceChildren(...scores.map((score) => {
    const item = document.createElement("li");
    item.className = "score";
    const name = document.createElement("span");
    name.textContent = score.category;
    const value = document.createElement("bdi");
    value.textContent = format(score);
    const bar = document.createElement("progress");
    bar.max = 1;
    bar.value = score.probability;
    bar.setAttribute("aria-label", score.category);
    item.append(name, value, bar);
    return item;
  }));
  empty.hidden = true;
  result.hidden = false;
}

question.addEventListener("input", () => {
  resetResult();
  updateInput();
});
for (const example of examples) {
  example.addEventListener("click", () => {
    question.value = example.dataset.example;
    resetResult();
    updateInput();
    question.focus();
  });
}
clear.addEventListener("click", () => {
  question.value = "";
  resetResult();
  updateInput();
  question.focus();
});
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submit.disabled) return;
  busy = true;
  panel.setAttribute("aria-busy", "true");
  question.readOnly = true;
  for (const example of examples) example.disabled = true;
  updateInput();
  resetResult();
  setStatus("جارٍ التصنيف… أول سؤال قد يتأخر حتى تتحمّل النماذج.");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: question.value}),
    });
    const data = await response.json();
    if (!response.ok) {
      setStatus(data.error, true);
    } else {
      showResult(data.scores);
      setStatus("تم التصنيف.");
      if (matchMedia("(max-width: 720px)").matches) panel.scrollIntoView({block: "nearest"});
    }
  } catch {
    setStatus("انقطع الاتصال بالتطبيق المحلي. تأكّد إن نافذة التشغيل مفتوحة.", true);
  } finally {
    busy = false;
    panel.setAttribute("aria-busy", "false");
    question.readOnly = false;
    for (const example of examples) example.disabled = false;
    updateInput();
  }
});

async function initialize() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error();
    ({ready} = await response.json());
    setStatus(ready ? "" : "ملفات النماذج غير مكتملة. راجع تعليمات README.", !ready);
  } catch {
    setStatus("تعذّر الاتصال بالتطبيق المحلي.", true);
  }
  updateInput();
}
updateInput();
initialize();
