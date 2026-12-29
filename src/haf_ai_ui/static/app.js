// Ask Hive demo page. Everything from the server is rendered as text; the only links are the
// source links the server built, and each is checked to point at the configured front end, at the
// configured HAF AI citation resolver (which redirects there) or at a raw report of its node.
"use strict";

const $ = (id) => document.getElementById(id);
let config = null;

function setStatus(text) {
  $("status").textContent = text || "";
}

function safeLink(href) {
  if (!config || typeof href !== "string") return null;
  const frontend = config.frontend.url.replace(/\/+$/, "");
  const community = frontend + "/trending/";
  if (href.startsWith(community) && /^hive-\d{1,10}$/.test(href.slice(community.length))) return href;
  // The path of a raw report: sources.py REPORT_LINK_RE has the same.
  const report =
    /^\/(?:hafbe-api|haf-stats-api)(?:\/[a-z0-9][a-z0-9.-]{0,40}){1,5}(?:\?[A-Za-z0-9=&%+._-]{1,300})?$/;
  if (href.startsWith(config.reports + "/") && report.test(href.slice(config.reports.length))) return href;
  const bases = [frontend + "/@"];
  if (config.resolver) bases.push(config.resolver.replace(/\/+$/, "") + "/go/@");
  return bases.some((base) => href.startsWith(base)) ? href : null;
}

// The answer text with [n] citations turned into links to the matching source below it.
function renderAnswer(text, cited) {
  const box = $("answer");
  box.replaceChildren();
  for (const paragraph of text.split(/\n{2,}/)) {
    const p = document.createElement("p");
    const lines = paragraph.split("\n");
    lines.forEach((line, i) => {
      if (i > 0) p.appendChild(document.createElement("br"));
      let last = 0;
      for (const m of line.matchAll(/\[(\d{1,3})\]/g)) {
        p.appendChild(document.createTextNode(line.slice(last, m.index)));
        const n = Number(m[1]);
        if (cited.has(n)) {
          const a = document.createElement("a");
          a.href = "#sources-" + n;
          a.className = "cite";
          a.textContent = "[" + n + "]";
          p.appendChild(a);
        }
        last = m.index + m[0].length;
      }
      p.appendChild(document.createTextNode(line.slice(last)));
    });
    box.appendChild(p);
  }
}

// Fills the list with this id, and returns the numbers shown.
function renderSources(sources, listId) {
  const list = $(listId);
  list.replaceChildren();
  const cited = new Set();
  for (const s of sources) {
    const href = safeLink(s.link);
    if ((!href && s.link !== "") || !Number.isInteger(s.n)) continue;
    cited.add(s.n);
    const li = document.createElement("li");
    li.id = listId + "-" + s.n;
    li.value = s.n;
    const label = document.createElement(href ? "a" : "span"); // a report may have no public address
    if (href) {
      label.href = href;
      label.target = "_blank";
      label.rel = "noopener noreferrer nofollow ugc";
    }
    label.textContent = s.title || "Untitled post";
    li.appendChild(label);
    if (s.author) { // a profile, a community or a report has none
      const by = document.createElement("span");
      by.className = "muted";
      by.textContent = " by @" + s.author;
      li.appendChild(by);
    }
    list.appendChild(li);
  }
  return cited;
}

async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return null; // a proxy error page, not this server's JSON
  }
}

// The server's events, one JSON object each, as they arrive.
async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) yield JSON.parse(event.replace(/^data: /, ""));
  }
}

// While the answer is written: what the searches have found, cited or not.
function showFound(found) {
  const n = renderSources(found, "found-list").size;
  if (!n) return;
  setStatus("Found " + n + (n === 1 ? " source." : " sources.") + " Working on the answer…");
  $("found").hidden = false;
}

function waitText(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return "";
  if (seconds < 90) return " Try again in " + Math.ceil(seconds) + " seconds.";
  if (seconds < 5400) return " Try again in " + Math.ceil(seconds / 60) + " minutes.";
  return " Try again in " + Math.ceil(seconds / 3600) + " hours.";
}

async function loadConfig() {
  try {
    const r = await fetch("/api/config", { headers: { Accept: "application/json" } });
    config = r.ok ? await readJson(r) : null;
  } catch {
    config = null;
  }
  if (!config) {
    setStatus("The demo is not reachable right now. Reload the page to try again.");
    return;
  }
  $("links-on").textContent = "Source links open on " + config.frontend.name + "; a report opens as raw data from the node.";
  $("limits").textContent = "Each visitor can ask " + config.limits.per_10min +
    " questions per 10 minutes and " + config.limits.per_day + " per day.";
  $("connect-link").hidden = !config.connect;
  if (config.model.kind === "fake") {
    $("mode").textContent = "Demo mode: no AI model is connected. Answers list the posts a search found.";
    $("mode").hidden = false;
  }
  if (!config.budget_left) {
    setStatus("The demo's daily budget is used up. It resets at 00:00 UTC.");
  }
  $("ask-button").disabled = false;
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question.length < 3) {
    setStatus("Please type a question.");
    return;
  }
  const button = $("ask-button");
  button.disabled = true;
  $("ask-form").ariaBusy = "true";
  $("result").hidden = true;
  setStatus("Searching Hive…");
  try {
    const r = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ question }),
    });
    let data = null;
    if (r.ok) {
      for await (const event of readEvents(r)) {
        if (event.found) showFound(event.found);
        else data = event;
      }
    } else {
      data = await readJson(r);
    }
    if (!data || data.error) {
      const error = data && data.error;
      setStatus(error ? error.message + waitText(error.retry_after_s) : "Something went wrong. Please try again.");
      return;
    }
    if (data.status !== "ok") {
      setStatus(data.answer);
      return;
    }
    const cited = renderSources(data.sources || [], "sources");
    renderAnswer(data.answer, cited);
    $("result").hidden = false;
    const n = cited.size;
    setStatus("Answer ready, with " + n + (n === 1 ? " source." : " sources."));
    $("answer-heading").focus();
  } catch {
    setStatus("The demo is not reachable right now.");
  } finally {
    $("found").hidden = true;
    $("ask-form").ariaBusy = "false";
    button.disabled = false;
  }
}

function updateCount() {
  const n = $("question").value.length;
  $("char-count").textContent = n > 400 ? n + " / 500" : "";
}

// An example fills the box; asking stays the visitor's own click, as each question counts.
function useExample(event) {
  if (event.target.tagName !== "BUTTON") return;
  $("question").value = event.target.textContent;
  updateCount();
  $("question").focus();
}

document.addEventListener("DOMContentLoaded", () => {
  $("ask-form").addEventListener("submit", ask);
  $("question").addEventListener("input", updateCount);
  $("examples").addEventListener("click", useExample);
  loadConfig();
});
