// Ask Hive demo page. Everything from the server is rendered as text; the only links are the
// source links the server built, and each is checked to point at the configured front end, at the
// configured HAF AI citation resolver (which redirects there) or at a raw report of its node.
"use strict";

const $ = (id) => document.getElementById(id);
let config = null;
const answered = []; // this visit's {question, data}, kept in this page only
let current = null; // the one of them on the page
let closed = ""; // why no question can be sent until the page is loaded again

function setStatus(text) {
  $("status").textContent = text.trim();
}

// Only when few are left. "For now": the 10-minute limit refills within minutes.
function leftText(questionsLeft) {
  if (!(questionsLeft <= 2)) return ""; // or not known
  return (questionsLeft || "No") + (questionsLeft === 1 ? " question" : " questions") + " left for now.";
}

function safeLink(href) {
  if (!config || typeof href !== "string") return null;
  const frontend = config.frontend.url.replace(/\/+$/, "");
  const community = frontend + "/trending/";
  if (href.startsWith(community) && /^hive-\d{1,10}$/.test(href.slice(community.length))) return href;
  // The path of a raw report: sources.py REPORT_LINK_RE has the same.
  const report =
    /^\/(?:hafbe-api|haf-stats-api|hafah-api)(?:\/[a-z0-9][a-z0-9.-]{0,40}){1,5}(?:\?[A-Za-z0-9=&%+._-]{1,300})?$/;
  if (href.startsWith(config.reports + "/") && report.test(href.slice(config.reports.length))) return href;
  const bases = [frontend + "/@"];
  if (config.resolver) bases.push(config.resolver.replace(/\/+$/, "") + "/go/@");
  return bases.some((base) => href.startsWith(base)) ? href : null;
}

function openInNewTab(a, href) {
  a.href = href;
  a.target = "_blank";
  a.rel = "noopener noreferrer nofollow ugc";
}

// One line of the answer, its [n] citations turned into links: to the post itself, or, for a source
// that is no post (a report opens as raw data) or has no link, to its place in the list.
function renderLine(line, cited) {
  const parts = [];
  let last = 0;
  for (const m of line.matchAll(/\[(\d{1,3})\]/g)) {
    parts.push(line.slice(last, m.index));
    const source = cited.get(Number(m[1]));
    if (source) {
      const a = document.createElement("a");
      const href = source.author && safeLink(source.link);
      if (href) openInNewTab(a, href);
      else a.href = "#sources-" + source.n;
      a.className = "cite";
      a.title = source.title;
      a.textContent = m[0];
      parts.push(a);
    }
    last = m.index + m[0].length;
  }
  parts.push(line.slice(last));
  return parts;
}

// Paragraphs, and lists of the lines that start with "- " or a number. Nothing else is markup.
function renderAnswer(text, cited) {
  const box = $("answer");
  box.replaceChildren();
  let block = null;
  let blockTag = "";
  for (const line of text.split("\n")) {
    if (!line.trim()) {
      if (blockTag === "p") block = null; // a list goes on over a blank line, a paragraph does not
      continue;
    }
    // "- 1. name" is one item of a ranking, not a bullet and a number.
    const ranked = /^(?:[-*•]\s+)?(\d{1,2})[.)]\s+(.+)$/.exec(line);
    const item = ranked || /^[-*•]\s+()(.+)$/.exec(line);
    const tag = ranked ? "ol" : item ? "ul" : "p";
    if (!block || blockTag !== tag) {
      blockTag = tag;
      block = document.createElement(tag);
      box.append(block);
    } else if (!item) {
      block.append(document.createElement("br"));
    }
    if (item) {
      const li = document.createElement("li");
      if (ranked) li.value = Number(ranked[1]);
      li.append(...renderLine(item[2], cited));
      block.append(li);
    } else {
      block.append(...renderLine(line, cited));
    }
  }
}

// Fills the list with this id, and returns the sources shown, by number.
function renderSources(sources, listId) {
  const list = $(listId);
  list.replaceChildren();
  const shown = new Map();
  for (const s of sources) {
    const href = safeLink(s.link);
    if ((!href && s.link !== "") || !Number.isInteger(s.n)) continue;
    shown.set(s.n, s);
    const li = document.createElement("li");
    li.id = listId + "-" + s.n;
    li.value = s.n;
    const label = document.createElement(href ? "a" : "span"); // a report may have no public address
    if (href) openInNewTab(label, href);
    label.textContent = s.title || "Untitled post";
    li.append(label);
    // A profile, a community or a report has none of these.
    const about = [s.author && "@" + s.author, s.date, s.community].filter(Boolean).join(" · ");
    if (about) {
      const line = document.createElement("span");
      line.className = "about";
      line.textContent = about;
      li.append(line);
    }
    list.append(li);
  }
  return shown;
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
  $("found-heading").textContent = "Found so far";
  setStatus("Found " + n + (n === 1 ? " source." : " sources.") + " Working on the answer…");
  $("found").hidden = false;
}

function waitText(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return "";
  if (seconds < 90) return " Try again in " + Math.ceil(seconds) + " seconds.";
  if (seconds < 5400) return " Try again in " + Math.ceil(seconds / 60) + " minutes.";
  return " Try again in " + Math.ceil(seconds / 3600) + " hours.";
}

function stopAsking(text) {
  closed = text;
  setHint("");
  setStatus(text);
}

async function loadConfig() {
  try {
    const r = await fetch("/api/config", { headers: { Accept: "application/json" } });
    config = r.ok ? await readJson(r) : null;
  } catch {
    config = null;
  }
  if (!config) {
    stopAsking("The demo is not reachable right now. Reload the page to try again.");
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
    stopAsking("The demo's daily budget is used up. It resets at 00:00 UTC.");
    return;
  }
  setStatus(leftText(config.questions_left));
  $("ask-button").disabled = false;
}

// Once a question is asked, it stands on one line in place of the headline and the examples.
function showStart(shown) {
  $("start").hidden = $("examples").hidden = !shown;
  $("asked").hidden = shown;
}

// The answers this visit got, except the one on the page: reading one again costs no question.
function showEarlier() {
  const others = answered.filter((entry) => entry !== current);
  $("earlier-list").replaceChildren(...others.map((entry) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quiet";
    button.textContent = entry.question;
    button.addEventListener("click", () => {
      showAnswer(entry);
      setStatus(closed);
      $("asked-question").focus();
    });
    return button;
  }));
  $("earlier").hidden = !others.length;
}

function showAnswer(entry) {
  current = entry;
  const cited = renderSources(entry.data.sources, "sources");
  renderAnswer(entry.data.answer, cited);
  $("asked-question").textContent = entry.question;
  showStart(false);
  $("result").hidden = $("actions").hidden = false;
  $("found").hidden = true;
  $("ask-form").className = "docked"; // stays in reach at the bottom of the window
  $("question").placeholder = "Ask another question";
  showEarlier();
  return cited.size;
}

// The logo leads to the start of the page without a reload, which would lose the earlier answers.
function goHome(event) {
  // A new tab is the browser's to open, and a question being answered is left by a real reload.
  if (event.ctrlKey || event.metaKey || event.shiftKey || $("status").className === "busy") return;
  event.preventDefault();
  current = null;
  $("result").hidden = $("found").hidden = true;
  $("ask-form").className = "";
  showEarlier();
  showStart(true);
  setStatus(closed);
  scrollTo(0, 0);
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question.length < 3) {
    setHint("Please type a question."); // beside the box: the status may be out of view
    $("question").focus();
    return;
  }
  const button = $("ask-button");
  button.disabled = true;
  $("status").className = "busy";
  for (const id of ["result", "found", "earlier", "actions", "ask-form"]) $(id).hidden = true;
  let keepFound = false;
  setHint("");
  setStatus("Searching Hive…");
  $("asked-question").textContent = question;
  showStart(false);
  $("asked-question").focus();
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
      closed = error && error.code === "budget" ? error.message : "";
      setStatus(error ? error.message + waitText(error.retry_after_s) : "Something went wrong. Please try again.");
      return;
    }
    if (data.status !== "ok") {
      closed = data.status === "budget" ? data.answer : "";
      setStatus(data.answer + " " + (closed ? "" : leftText(data.questions_left)));
      // What was found is still worth a look, unless the model refused the question.
      keepFound = data.status !== "refused";
      $("found-heading").textContent = "Found, but not an answer";
      return;
    }
    const entry = { question, data };
    answered.push(entry);
    const n = showAnswer(entry);
    setStatus("Answer ready, with " + n + (n === 1 ? " source. " : " sources. ") + leftText(data.questions_left));
    $("answer-heading").focus();
  } catch {
    setStatus("The demo is not reachable right now.");
  } finally {
    if (!keepFound) $("found").hidden = true;
    $("status").className = "";
    button.disabled = Boolean(closed);
    $("ask-form").hidden = false;
    if ($("result").hidden) {
      $("ask-form").className = $("found").hidden ? "" : "docked"; // in reach below a long list
      current = null;
      showEarlier();
      showStart(true); // no answer: the question is there to change or send again
      (closed ? $("question") : button).focus({ preventScroll: true });
      $("status").scrollIntoView({ block: "nearest" }); // why there is no answer
    } else {
      $("question").value = "";
      updateCount();
    }
  }
}

function setHint(text) {
  $("hint").textContent = text;
}

function updateCount() {
  const n = $("question").value.length;
  $("char-count").textContent = n > 400 ? n + " / 500" : "";
}

// An example or a shared link fills the box; asking stays the visitor's own act, as each question counts.
function fillQuestion(text) {
  $("question").value = text.slice(0, 500);
  updateCount();
  if (!closed) setHint("Press Ask to send it. It uses one question.");
  $("question").focus();
}

async function copy(write, done) {
  try {
    await navigator.clipboard.writeText(write());
    setStatus(done);
  } catch {
    setStatus("Could not copy.");
  }
}

// The question goes after the #, which browsers do not send to any server.
function copyLink() {
  return copy(() => location.origin + "/#q=" + encodeURIComponent($("asked-question").textContent),
    "Link copied. It opens this page with the question filled in, not yet asked.");
}

function copyAnswer() {
  const { question, data } = current;
  const sources = data.sources.map((s) => "[" + s.n + "] " + s.title + (safeLink(s.link) ? " " + s.link : ""));
  return copy(() => [question, data.answer, sources.join("\n")].join("\n\n"), "Answer copied, with its sources.");
}

function followHash() {
  if (location.hash === "#explore") $("explore").open = true;
  if (!location.hash.startsWith("#q=")) return;
  let question = "";
  try {
    // Cleaned as the server does, so the box shows what will be asked: no hidden characters or lines.
    question = decodeURIComponent(location.hash.slice(3)).replace(/[^\P{C}\s]/gu, "").replace(/\s+/g, " ").trim();
  } catch {
    // a broken link
  }
  // Used once: Back must not bring it again, over an answer or a changed question.
  history.replaceState(null, "", location.pathname + location.search);
  if (!question || $("status").className === "busy") return;
  fillQuestion(question);
}

// Enter sends, on a touch keyboard too (its key says so); Shift + Enter starts a new line.
function sendOnEnter(event) {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  // Not while the key is held down: it may be from the page before, which opened a shared link.
  if (!event.repeat && !$("ask-button").disabled) $("ask-form").requestSubmit();
}

document.addEventListener("DOMContentLoaded", () => {
  $("ask-form").addEventListener("submit", ask);
  $("question").addEventListener("input", () => {
    updateCount();
    setHint("");
  });
  $("question").addEventListener("keydown", sendOnEnter);
  $("examples").addEventListener("click", (event) => {
    const example = event.target.closest("button");
    if (example) fillQuestion(example.lastElementChild.textContent);
  });
  $("home").addEventListener("click", goHome);
  $("edit").addEventListener("click", () => fillQuestion($("asked-question").textContent));
  $("copy-link").addEventListener("click", copyLink);
  $("copy-answer").addEventListener("click", copyAnswer);
  $("copy-link").hidden = $("copy-answer").hidden = !(navigator.clipboard && window.isSecureContext);
  // On a phone the list is longer than the rest of the page.
  if (matchMedia("(max-width: 36rem)").matches) $("explore").open = false;
  // The link in the header opens it each time, also when the address already ends in #explore.
  document.querySelector('nav a[href="#explore"]').addEventListener("click", () => {
    $("explore").open = true;
  });
  window.addEventListener("hashchange", followHash);
  followHash();
  loadConfig();
});
