"use strict";

const tokenKey = "vectra-demo-access";

function loadAccessToken() {
  const fragment = new URLSearchParams(window.location.hash.slice(1));
  if (fragment.has("access")) {
    const token = fragment.get("access");
    window.history.replaceState(
      window.history.state,
      "",
      window.location.pathname + window.location.search,
    );
    try {
      if (token) {
        window.sessionStorage.setItem(tokenKey, token);
      } else {
        window.sessionStorage.removeItem(tokenKey);
      }
    } catch {
      // A browser with unavailable storage can still use the access link once.
    }
    return token;
  }

  try {
    return window.sessionStorage.getItem(tokenKey);
  } catch {
    return null;
  }
}

let accessToken = loadAccessToken();
window.addEventListener("hashchange", () => {
  if (new URLSearchParams(window.location.hash.slice(1)).has("access")) {
    accessToken = loadAccessToken();
  }
});
const form = document.querySelector("#question-form");
const question = document.querySelector("#question");
const submit = document.querySelector("#submit-question");
const answerStatus = document.querySelector("#answer-status");
const errorMessage = document.querySelector("#answer-error");
const result = document.querySelector("#answer-result");
const answerHeading = document.querySelector("#answer-heading");
const answerText = document.querySelector("#answer-text");
const sources = document.querySelector("#answer-sources");
const citations = document.querySelector("#answer-citations");
const examples = [...document.querySelectorAll("[data-question]")];

function setPending(pending) {
  question.readOnly = pending;
  submit.disabled = pending;
  for (const example of examples) {
    example.disabled = pending;
  }
  answerStatus.textContent = pending ? "Looking up your question…" : "";
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function showAnswer(reply) {
  answerHeading.textContent = reply.abstained ? "No matching guidance" : "Answer";
  answerText.textContent = reply.answer;
  citations.replaceChildren();
  for (const id of reply.citations) {
    const item = document.createElement("li");
    item.textContent = id;
    citations.append(item);
  }
  sources.hidden = reply.citations.length === 0;
  result.hidden = false;
  result.focus();
}

question.addEventListener("input", () => question.setCustomValidity(""));

for (const example of examples) {
  example.addEventListener("click", () => {
    question.value = example.dataset.question;
    question.setCustomValidity("");
    question.focus();
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submit.disabled) {
    return;
  }

  const text = question.value.trim();
  if (!text) {
    question.setCustomValidity("Enter a question for the help desk.");
    question.reportValidity();
    return;
  }

  result.hidden = true;
  errorMessage.hidden = true;
  setPending(true);

  try {
    const headers = { "Content-Type": "application/json" };
    if (accessToken) {
      headers.Authorization = `Bearer ${accessToken}`;
    }
    const response = await fetch("/api/answer", {
      method: "POST",
      mode: "same-origin",
      redirect: "error",
      headers,
      body: JSON.stringify({ question: text }),
    });
    if (response.status === 401) {
      showError("This demo needs a private access link. Please reopen the link you were given.");
      return;
    }
    if (!response.ok) {
      showError("The help desk could not answer right now. Please try again.");
      return;
    }

    const reply = await response.json();
    if (typeof reply?.answer !== "string" || !reply.answer.trim()
      || typeof reply.abstained !== "boolean" || !Array.isArray(reply.citations)
      || !reply.citations.every((citation) => typeof citation === "string")) {
      showError("The help desk returned an unreadable answer. Please try again.");
      return;
    }
    showAnswer(reply);
  } catch {
    showError("The help desk could not be reached. Please try again.");
  } finally {
    setPending(false);
  }
});
