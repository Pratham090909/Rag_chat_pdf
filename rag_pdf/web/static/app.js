// RAG PDF Chat: browser side. No framework, no build step.
// Security: text from the server or the document is only ever inserted with
// textContent / createTextNode, never innerHTML, so a PDF cannot inject markup.
"use strict";

const HEADERS = { "X-Requested-With": "rag-pdf" };
const CITATION = /\[(\d+(?:\s*[,;]\s*\d+)*)\]/g;
const POLL_MS = 1500;

const $ = (id) => document.getElementById(id);
const el = {
  documents: $("documents"),
  noDocuments: $("no-documents"),
  upload: $("upload"),
  uploadStatus: $("upload-status"),
  conversationsPanel: $("conversations-panel"),
  conversations: $("conversations"),
  noConversations: $("no-conversations"),
  docTitle: $("doc-title"),
  docStatus: $("doc-status"),
  newChat: $("new-chat"),
  messages: $("messages"),
  emptyState: $("empty-state"),
  form: $("ask-form"),
  question: $("question"),
  send: $("send"),
  stop: $("stop"),
  sourcePanel: $("source-panel"),
  sourceTitle: $("source-title"),
  sourcePage: $("source-page"),
  sourceText: $("source-text"),
  sourceOpen: $("source-open"),
  dropOverlay: $("drop-overlay"),
  closeSource: $("close-source"),
  template: $("message-template"),
  chat: document.querySelector(".chat"),
  docCount: $("doc-count"),
  suggestions: $("suggestions"),
  themeToggle: $("theme-toggle"),
  username: $("username"), // only on the page when accounts are on
  heading: document.querySelector(".chat-heading"),
  toasts: $("toasts"),
  scrollDown: $("scroll-down"),
  citePreview: $("cite-preview"),
};

const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  documents: [],
  conversations: [],
  selectedId: null,
  sessionId: null,
  busy: false,
  controller: null, // aborts the answer being streamed (Stop)
  pollTimer: null,
  seen: new Set(), // ids of list items already shown: only new ones animate in
  justReady: new Set(), // documents that just finished indexing: their card flashes once
  countedKey: null, // the header numbers count up once per document
  resumeId: null, // a saved conversation to reopen once the document is ready
};

// The open document and conversation are remembered in the browser, so a reload (or a
// server restart) reopens them where you left off. Per user when accounts are on.
const LAST_KEY = `rag-pdf-last:${el.username ? el.username.textContent : ""}`;
function rememberPlace() {
  try {
    localStorage.setItem(
      LAST_KEY,
      JSON.stringify({ documentId: state.selectedId, sessionId: state.sessionId }),
    );
  } catch (_) { /* storage blocked: nothing is restored on reload */ }
}
function lastPlace() {
  try {
    return JSON.parse(localStorage.getItem(LAST_KEY) || "null");
  } catch (_) {
    return null;
  }
}

// ------------------------------------------------------------------ motion helpers

// A short notification in the bottom-right corner. kind: "ok", "info" or "error".
function toast(message, kind = "ok") {
  const node = document.createElement("div");
  node.className = `toast ${kind}`;
  node.textContent = message;
  el.toasts.append(node);
  setTimeout(() => {
    node.classList.add("leaving");
    node.addEventListener("animationend", () => node.remove(), { once: true });
    setTimeout(() => node.remove(), 600); // in case animations are off
  }, 3200);
}

// Restart a CSS animation that is attached to a class.
function replay(node, className) {
  node.classList.remove(className);
  void node.offsetWidth; // reflow, so adding the class again starts the animation over
  node.classList.add(className);
}

// Count the numbers in a status line up from zero, e.g. "17 pages · 51 passages".
function countUp(node, parts, suffix) {
  const total = (t) => parts.map(([n, word]) => `${Math.round(n * t)} ${word}`).join(" · ") + suffix;
  if (REDUCED_MOTION) {
    node.textContent = total(1);
    return;
  }
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / 700);
    node.textContent = total(1 - (1 - t) ** 3); // ease out
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// Items that are new to the page slide in; re-rendered ones (every poll) stay still.
function markNew(node, id) {
  if (state.seen.has(id)) return;
  state.seen.add(id);
  node.classList.add("enter");
}

// The thin moving bar under the header: while indexing the open document or answering.
function updateLoading() {
  const doc = currentDocument();
  el.chat.classList.toggle("loading", state.busy || Boolean(doc && doc.status === "indexing"));
}

// ------------------------------------------------------------------ API helpers

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { ...HEADERS, ...(options.headers || {}) },
  });
  if (response.status === 401) {
    // signed out (session expired, password changed): back to the sign-in page
    window.location.assign("/login");
    throw new Error("Please sign in.");
  }
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      message = (await response.json()).error || message;
    } catch (_) { /* not JSON */ }
    throw new Error(message);
  }
  return response;
}

const postJSON = (path, body, extra = {}) =>
  api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
    ...extra,
  });

// ------------------------------------------------------------------ documents

async function loadDocuments() {
  const data = await (await api("/api/documents")).json();
  const before = new Map(state.documents.map((d) => [d.id, d.status]));
  state.documents = data.documents;
  for (const doc of state.documents) {
    if (before.get(doc.id) === "indexing" && doc.status === "ready") justFinished(doc);
  }
  renderDocuments();
  const selected = currentDocument();
  if (selected) renderDocumentStatus(selected);
  schedulePollIfIndexing();
}

function justFinished(doc) {
  toast(`${doc.name} is ready: ask away`);
  state.justReady.add(doc.id);
  setTimeout(() => state.justReady.delete(doc.id), 1500);
}

function currentDocument() {
  return state.documents.find((d) => d.id === state.selectedId) || null;
}

const STATUS_LABEL = {
  new: "Not indexed",
  indexing: "Indexing…",
  ready: "Ready",
  error: "Error",
};

function renderDocuments() {
  el.documents.replaceChildren();
  el.noDocuments.hidden = state.documents.length > 0;
  el.docCount.hidden = state.documents.length === 0;
  el.docCount.textContent = String(state.documents.length);
  for (const doc of state.documents) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "doc" + (doc.id === state.selectedId ? " selected" : "");
    if (state.justReady.has(doc.id)) button.classList.add("just-ready");
    button.setAttribute("aria-pressed", String(doc.id === state.selectedId));

    const icon = document.createElement("span");
    icon.className = "doc-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = "PDF";
    const text = document.createElement("span");
    text.className = "doc-text";
    const name = document.createElement("span");
    name.className = "doc-name";
    name.textContent = doc.name;
    name.title = doc.name;
    const meta = document.createElement("span");
    meta.className = "doc-meta";
    const badge = document.createElement("span");
    badge.className = `badge ${doc.status}`;
    badge.textContent = STATUS_LABEL[doc.status] || doc.status;
    meta.append(badge);
    if (doc.status === "ready" && doc.pages) {
      const pages = document.createElement("span");
      pages.className = "muted small";
      pages.textContent = doc.pages === 1 ? "1 page" : `${doc.pages} pages`;
      meta.append(pages);
    }
    text.append(name, meta);

    button.append(icon, text);
    button.addEventListener("click", () => {
      openPreview(doc);
      selectDocument(doc.id);
    });
    item.append(button);
    markNew(item, `doc:${doc.id}`);
    el.documents.append(item);
  }
}

// The PDF in a popup on the page, shown by the browser's own PDF viewer.
const preview = {
  dialog: $("preview"),
  title: $("preview-title"),
  frame: $("preview-frame"),
  open: $("preview-open"),
};
function openPreview(doc) {
  const url = `/api/documents/${encodeURIComponent(doc.id)}/file`;
  preview.title.textContent = doc.name;
  preview.title.title = doc.name;
  preview.open.href = url;
  if (preview.frame.getAttribute("src") !== url) preview.frame.src = url; // keep the page
  if (!preview.dialog.open) preview.dialog.showModal();
}
$("preview-close").addEventListener("click", () => preview.dialog.close());
// a click on the dimmed area around the popup closes it
preview.dialog.addEventListener("click", (event) => {
  if (event.target === preview.dialog) preview.dialog.close();
});

function renderDocumentStatus(doc) {
  updateLoading();
  el.docTitle.textContent = doc.name;
  if (doc.status === "ready") {
    const cache = doc.from_cache ? " · loaded from cache" : "";
    const parts = [[doc.pages, "pages"], [doc.chunks, "passages"]];
    const key = `${doc.id}:${doc.chunks}`;
    if (state.countedKey !== key) {
      state.countedKey = key;
      countUp(el.docStatus, parts, cache);
    } else {
      el.docStatus.textContent = `${doc.pages} pages · ${doc.chunks} passages${cache}`;
    }
  } else if (doc.status === "indexing") {
    el.docStatus.textContent =
      "Indexing… the first time takes a minute or two for a long PDF; later it loads from the cache.";
  } else if (doc.status === "error") {
    el.docStatus.textContent = `Indexing failed: ${doc.error}`;
  } else {
    el.docStatus.textContent = "Not indexed yet.";
  }
}

// resumeId: a saved conversation of this document to reopen instead of starting a new one
async function selectDocument(id, resumeId = null) {
  if (state.busy) return;
  if (id !== state.selectedId) replay(el.heading, "swap");
  state.selectedId = id;
  state.sessionId = null;
  state.resumeId = resumeId;
  rememberPlace();
  state.conversations = [];
  renderConversations();
  clearMessages();
  closeSource();
  setChatEnabled(false);
  renderDocuments();

  let doc = currentDocument();
  renderDocumentStatus(doc);
  if (doc.status === "new" || doc.status === "error") {
    doc = await (await postJSON(`/api/documents/${doc.id}/index`)).json();
    updateDocument(doc);
  }
  if (doc.status === "ready") {
    await resumeOrStart();
  } else {
    schedulePollIfIndexing();
  }
}

// Reopen the conversation to resume, if any; a new one if it is gone or was never saved
// (a chat is saved with its first answer).
async function resumeOrStart() {
  const resumeId = state.resumeId;
  state.resumeId = null;
  if (resumeId) {
    try {
      await startSession(resumeId);
      return;
    } catch (_) { /* deleted, or never saved: start fresh */ }
  }
  await startSession();
}

function updateDocument(doc) {
  const i = state.documents.findIndex((d) => d.id === doc.id);
  if (i >= 0) state.documents[i] = doc;
  else state.documents.push(doc);
  renderDocuments();
  if (doc.id === state.selectedId) renderDocumentStatus(doc);
}

function schedulePollIfIndexing() {
  clearTimeout(state.pollTimer);
  if (!state.documents.some((d) => d.status === "indexing")) return;
  state.pollTimer = setTimeout(async () => {
    try {
      const before = currentDocument();
      await loadDocuments();
      const after = currentDocument();
      if (after && before && before.status !== "ready" && after.status === "ready") {
        await resumeOrStart();
      }
    } catch (error) {
      el.docStatus.textContent = `Lost contact with the server: ${error.message}`;
    }
  }, POLL_MS);
}

async function uploadFile(file) {
  if (!file) return;
  el.uploadStatus.textContent = `Uploading ${file.name}…`;
  el.uploadStatus.classList.add("uploading");
  const form = new FormData();
  form.append("file", file);
  try {
    const doc = await (await api("/api/documents", { method: "POST", body: form })).json();
    el.uploadStatus.textContent = "";
    toast(`Uploaded ${doc.name}`);
    updateDocument(doc);
    await selectDocument(doc.id);
  } catch (error) {
    el.uploadStatus.textContent = error.message;
    toast(`Upload failed: ${error.message}`, "error");
  } finally {
    el.uploadStatus.classList.remove("uploading");
    el.upload.value = "";
  }
}

// ------------------------------------------------------------------ conversation

// A new conversation, or with conversationId a saved one, reopened with its messages.
async function startSession(conversationId = null) {
  const doc = currentDocument();
  if (!doc || doc.status !== "ready") return;
  const body = { document_id: doc.id };
  if (conversationId) body.conversation_id = conversationId;
  const data = await (await postJSON("/api/sessions", body)).json();
  state.sessionId = data.session_id;
  rememberPlace();
  updateDocument(data.document);
  clearMessages();
  closeSource();
  for (const message of data.messages) {
    addMessage("user").body.textContent = message.question;
    renderAnswer(addMessage("assistant"), message.answer);
  }
  scrollToBottom();
  setChatEnabled(true);
  el.question.focus();
  await loadConversations();
}

// ------------------------------------------------------------------ saved conversations

async function loadConversations() {
  const doc = currentDocument();
  if (!doc) return;
  const query = new URLSearchParams({ document_id: doc.id });
  const data = await (await api(`/api/conversations?${query}`)).json();
  if (state.selectedId !== doc.id) return; // another document was picked meanwhile
  state.conversations = data.conversations;
  renderConversations();
}

const WHEN = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function renderConversations() {
  el.conversations.replaceChildren();
  el.conversationsPanel.hidden = !state.selectedId;
  el.noConversations.hidden = state.conversations.length > 0;
  for (const conversation of state.conversations) {
    const item = document.createElement("li");
    item.className = "conv" + (conversation.id === state.sessionId ? " selected" : "");

    const open = document.createElement("button");
    open.type = "button";
    open.className = "conv-open";
    open.setAttribute("aria-current", String(conversation.id === state.sessionId));
    const title = document.createElement("span");
    title.className = "conv-title";
    title.textContent = conversation.title;
    const when = document.createElement("span");
    when.className = "muted small";
    const count = conversation.messages === 1 ? "1 question" : `${conversation.messages} questions`;
    when.textContent = `${WHEN.format(new Date(conversation.updated * 1000))} · ${count}`;
    open.append(title, when);
    open.addEventListener("click", () => openConversation(conversation.id));

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "icon-button conv-delete";
    remove.textContent = "×";
    remove.title = "Delete conversation";
    remove.setAttribute("aria-label", `Delete conversation: ${conversation.title}`);
    remove.addEventListener("click", () => deleteConversation(conversation));

    item.append(open, remove);
    markNew(item, `conv:${conversation.id}`);
    el.conversations.append(item);
  }
}

async function openConversation(id) {
  if (state.busy || id === state.sessionId) return;
  try {
    await startSession(id);
  } catch (error) {
    el.docStatus.textContent = error.message;
    await loadConversations();
  }
}

async function deleteConversation(conversation) {
  if (state.busy) return;
  if (!window.confirm(`Delete "${conversation.title}"? This can't be undone.`)) return;
  try {
    await postJSON(`/api/conversations/${conversation.id}/delete`);
    toast("Conversation deleted", "info");
  } catch (error) {
    el.docStatus.textContent = error.message;
  }
  if (conversation.id === state.sessionId) await startSession();
  else await loadConversations();
}

function setChatEnabled(enabled) {
  el.question.disabled = !enabled;
  el.send.disabled = !enabled || state.busy;
  el.newChat.disabled = !enabled;
  el.emptyState.classList.toggle("ready", enabled); // starter questions instead of the steps
}

function clearMessages() {
  el.messages.replaceChildren(el.emptyState);
  el.emptyState.hidden = false;
}

function addMessage(role) {
  el.emptyState.hidden = true;
  const node = el.template.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  node.querySelector(".role").textContent = role === "user" ? "You" : "Answer";
  const avatar = node.querySelector(".avatar");
  if (role === "user") {
    avatar.textContent = el.username ? el.username.textContent.slice(0, 1).toUpperCase() : "You";
  } else {
    avatar.textContent = "✦";
  }
  el.messages.append(node);
  return {
    node,
    body: node.querySelector(".body"),
    sources: node.querySelector(".sources"),
  };
}

function scrollToBottom() {
  el.messages.scrollTop = el.messages.scrollHeight;
}

async function ask(question) {
  state.busy = true;
  state.controller = new AbortController();
  setChatEnabled(true);
  el.send.hidden = true;
  el.stop.hidden = false;
  addMessage("user").body.textContent = question;
  const reply = addMessage("assistant");
  reply.node.classList.add("pending");
  reply.body.replaceChildren(thinkingIndicator());
  updateLoading();
  scrollToBottom();

  const words = wordStream(reply.body);
  try {
    const response = await postJSON(
      `/api/sessions/${state.sessionId}/ask`,
      { question },
      { signal: state.controller.signal },
    );
    await readEvents(response, {
      token: (data) => words.push(data.text),
      // not in the document, so the web or general knowledge is tried next: the text
      // so far belonged to the "not found" answer
      status: () => {
        words.reset();
        reply.body.replaceChildren(thinkingIndicator());
      },
      done: async (data) => {
        // an answer that was not streamed (study questions) is shown word by word too
        if (!words.text && data.found) words.push(data.text);
        await words.finish();
        renderAnswer(reply, data);
      },
      error: (data) => renderError(reply, data.message),
    });
  } catch (error) {
    if (error.name === "AbortError") renderStopped(reply, words.text);
    else renderError(reply, error.message);
  } finally {
    words.stop();
    reply.node.classList.remove("pending");
    state.busy = false;
    state.controller = null;
    updateLoading();
    el.stop.hidden = true;
    el.send.hidden = false;
    setChatEnabled(true);
    el.question.focus();
    scrollToBottom();
  }
  loadConversations().catch(() => {}); // the answer is saved: show it in the list
}

const ORIGIN_BADGES = {
  web: "Not in your PDF · answered from a web search",
  general: "Not in your PDF · answered from general knowledge",
};

// Until the first words arrive: three soft dots, nothing else.
function thinkingIndicator() {
  const dots = document.createElement("span");
  dots.className = "thinking";
  dots.setAttribute("role", "status");
  dots.setAttribute("aria-label", "Thinking");
  dots.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
  return dots;
}

// The answer appears word by word as the model writes it, each word fading in. Text
// that arrives in bursts is let out at an even pace, faster when there is a backlog,
// so the display never falls far behind. Half-written words wait for their end.
const FRAME_MS = 16;
function wordStream(body) {
  let target = ""; // all text received
  let shown = 0; // characters on screen
  let finished = false;
  let frame = null;
  let last = 0;
  let idle = null; // resolves finish() once everything is on screen

  function append(text) {
    for (const part of text.split(/(\s+)/)) {
      if (!part) continue;
      if (/^\s+$/.test(part)) {
        body.append(document.createTextNode(part));
      } else {
        const word = document.createElement("span");
        word.className = "w";
        word.textContent = part.replace(/\*\*/g, ""); // bold markers: shown as bold at the end
        body.append(word);
      }
    }
  }

  function step() {
    frame = null;
    const now = performance.now();
    // only whole words, unless the text is complete
    const limit = finished ? target.length : target.search(/\s\S*$/) + 1;
    if (shown >= limit) {
      if (finished && idle) {
        idle();
        idle = null;
      }
      return;
    }
    const elapsed = last ? Math.min(100, now - last) : 16;
    last = now;
    const backlog = target.length - shown;
    // a hidden tab (or reduced motion) gets everything at once
    const instant = REDUCED_MOTION || document.hidden;
    const perSecond = instant ? Infinity : Math.max(120, backlog / 0.6);
    let next = Math.min(limit, shown + Math.max(1, Math.round((perSecond * elapsed) / 1000)));
    next = Math.min(limit, next + (/^\S*/.exec(target.slice(next))[0].length)); // end of word
    if (body.firstChild && !body.querySelector(".w")) body.replaceChildren(); // the dots
    append(target.slice(shown, next));
    shown = next;
    scrollToBottom();
    frame = setTimeout(step, FRAME_MS);
  }

  function kick() {
    if (frame === null) frame = setTimeout(step, 0);
  }

  return {
    get text() {
      return target;
    },
    push(text) {
      target += text;
      kick();
    },
    reset() {
      target = "";
      shown = 0;
      last = 0;
    },
    // resolves once every word is on screen
    finish() {
      finished = true;
      if (shown >= target.length) return Promise.resolve();
      return new Promise((resolve) => {
        idle = resolve;
        kick();
      });
    },
    stop() {
      if (frame !== null) clearTimeout(frame);
      frame = null;
      if (idle) idle();
    },
  };
}

// Server-Sent Events over a POST response: "event: name\ndata: {json}\n\n" blocks.
async function readEvents(response, handlers) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (handlers[event]) await handlers[event](JSON.parse(data));
    }
  }
}

function renderAnswer(reply, answer) {
  const byRef = new Map(answer.sources.filter((s) => s.ref).map((s) => [s.ref, s]));
  reply.body.replaceChildren(...formatAnswer(answer.text, byRef));
  reply.body.classList.add("rich");
  reply.node.classList.toggle("not-found", !answer.found);
  const badgeText = answer.found ? ORIGIN_BADGES[answer.origin] : undefined;
  reply.node.classList.toggle("from-web", Boolean(badgeText));
  if (badgeText) {
    const badge = document.createElement("p");
    badge.className = "web-badge";
    badge.textContent = badgeText;
    reply.body.prepend(badge);
  }

  reply.sources.replaceChildren();
  if (answer.sources.length) {
    const label = document.createElement("span");
    label.className = "muted small";
    label.textContent = "Sources:";
    reply.sources.append(label);
  }
  for (const source of answer.sources) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    const where = sourceLabel(source);
    chip.textContent = source.ref ? `[${source.ref}] ${where}` : where;
    chip.addEventListener("click", () => openSource(source));
    chip.style.animationDelay = `${Math.min(reply.sources.children.length, 8) * 50}ms`;
    reply.sources.append(chip);
  }
  if (answer.found && answer.text) reply.sources.append(copyButton(answer.text));
}

// The model may answer with short lists, **bold** or "### headings". Build those as
// elements (never via innerHTML): paragraphs, bullet and numbered lists, bold text.
const LIST_ITEM = /^\s*(?:([-*•])|(\d+)[.)])\s+(.*)$/;
const HEADING = /^#{1,6}\s+(.*)$/;

function formatAnswer(text, byRef) {
  const nodes = [];
  let list = null;
  let paragraph = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const item = line.match(LIST_ITEM);
    if (!line) {
      list = null;
      paragraph = null;
    } else if (item) {
      paragraph = null;
      const tag = item[1] ? "UL" : "OL";
      if (!list || list.tagName !== tag) {
        list = document.createElement(tag);
        if (tag === "OL" && item[2] !== "1") list.start = Number(item[2]);
        nodes.push(list);
      }
      const li = document.createElement("li");
      li.append(...inlineText(item[3], byRef));
      list.append(li);
    } else {
      list = null;
      const heading = line.match(HEADING);
      if (heading) {
        const strong = document.createElement("strong");
        strong.append(...inlineText(heading[1], byRef));
        const p = document.createElement("p");
        p.append(strong);
        nodes.push(p);
        paragraph = null;
        continue;
      }
      if (paragraph) paragraph.append(document.createElement("br"));
      else {
        paragraph = document.createElement("p");
        nodes.push(paragraph);
      }
      paragraph.append(...inlineText(line, byRef));
    }
  }
  return nodes;
}

// **bold** spans, then citations inside each piece.
function inlineText(text, byRef) {
  const nodes = [];
  text.split(/\*\*(.+?)\*\*/g).forEach((part, i) => {
    if (!part) return;
    if (i % 2 === 1) {
      const strong = document.createElement("strong");
      strong.append(...withCitations(part, byRef));
      nodes.push(strong);
    } else {
      nodes.push(...withCitations(part, byRef));
    }
  });
  return nodes;
}

function copyButton(text) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "chip copy";
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied ✓";
      button.classList.add("done");
      toast("Answer copied to the clipboard");
    } catch (_) {
      button.textContent = "Couldn't copy"; // e.g. a plain-HTTP page that isn't localhost
    }
    setTimeout(() => {
      button.textContent = "Copy";
      button.classList.remove("done");
    }, 1500);
  });
  return button;
}

const citeSources = new WeakMap(); // citation button -> its source, for the hover preview

// Turn "fact [1] and [2, 3]." into text nodes and clickable citation buttons.
function withCitations(text, byRef) {
  const nodes = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    if (match.index > last) nodes.push(document.createTextNode(text.slice(last, match.index)));
    const refs = match[1].split(/[,;]/).map((r) => Number(r.trim()));
    for (const ref of refs) {
      const source = byRef.get(ref);
      if (!source) {
        nodes.push(document.createTextNode(`[${ref}]`));
        continue;
      }
      const cite = document.createElement("button");
      cite.type = "button";
      cite.className = "cite";
      cite.textContent = String(ref);
      cite.title = capitalize(sourceLabel(source));
      cite.setAttribute("aria-label", `Source ${ref}, ${sourceLabel(source)}`);
      cite.addEventListener("click", () => openSource(source));
      citeSources.set(cite, source);
      nodes.push(cite);
    }
    last = match.index + match[0].length;
  }
  if (last < text.length) nodes.push(document.createTextNode(text.slice(last)));
  return nodes;
}

function renderError(reply, message) {
  reply.node.classList.add("error");
  reply.body.textContent = message;
}

function renderStopped(reply, streamed) {
  reply.node.classList.add("stopped");
  reply.body.textContent = streamed;
  const note = document.createElement("span");
  note.className = "muted small";
  note.textContent = streamed ? " (stopped)" : "Stopped.";
  reply.body.append(note);
}

// ------------------------------------------------------------------ source panel

// A web result's address, only if it is an http(s) link (the server checks this too).
function webUrl(source) {
  if (!source.url) return null;
  try {
    const url = new URL(source.url);
    return url.protocol === "https:" || url.protocol === "http:" ? url : null;
  } catch (error) {
    return null;
  }
}

// "page 3" for a PDF passage, the site's name for a web result.
function sourceLabel(source) {
  const url = webUrl(source);
  return url ? url.hostname.replace(/^www\./, "") : `page ${source.page}`;
}

function capitalize(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function openSource(source) {
  const url = webUrl(source);
  el.sourceTitle.textContent = source.ref ? `Source [${source.ref}]` : "Source";
  el.sourceText.textContent = source.text || source.snippet;
  if (url) {
    el.sourcePage.textContent = source.title || sourceLabel(source);
    el.sourceOpen.href = url.href;
    el.sourceOpen.rel = "noopener noreferrer";
    el.sourceOpen.textContent = `Open ${sourceLabel(source)}`;
  } else {
    el.sourcePage.textContent = `Page ${source.page}`;
    el.sourceOpen.href = `/api/documents/${encodeURIComponent(state.selectedId)}/file#page=${source.page}`;
    el.sourceOpen.rel = "noopener";
    el.sourceOpen.textContent = `Open page ${source.page} in the PDF`;
  }
  el.sourcePanel.hidden = false;
  el.closeSource.focus();
}

function closeSource() {
  el.sourcePanel.hidden = true;
}

// ------------------------------------------------------------------ wiring

el.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = el.question.value.trim();
  if (!question || state.busy || !state.sessionId) return;
  el.question.value = "";
  autoSize();
  ask(question);
});

el.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    el.form.requestSubmit();
  }
});

function autoSize() {
  el.question.style.height = "auto";
  el.question.style.height = `${Math.min(el.question.scrollHeight, 200)}px`;
}
el.question.addEventListener("input", autoSize);

// New chat: a fresh conversation; the current one stays in the saved list.
el.newChat.addEventListener("click", async () => {
  if (!state.sessionId || state.busy) return;
  try {
    await startSession();
  } catch (error) {
    el.docStatus.textContent = error.message;
  }
});

// ------------------------------------------------------------------ layout wiring

// On narrow screens the sidebar is a drawer, opened from the header.
const layout = document.querySelector(".layout");
const navToggle = $("nav-toggle");
function setNav(open) {
  layout.classList.toggle("nav-open", open);
  navToggle.setAttribute("aria-expanded", String(open));
}
navToggle.addEventListener("click", () => setNav(!layout.classList.contains("nav-open")));
$("nav-scrim").addEventListener("click", () => setNav(false));
// picking a document or a conversation closes the drawer
$("sidebar").addEventListener("click", (event) => {
  if (event.target.closest(".doc, .conv-open")) setNav(false);
});
// widening the window past the breakpoint leaves no drawer open behind
window.matchMedia("(max-width: 820px)").addEventListener("change", (event) => {
  if (!event.matches) setNav(false);
});

// The jump-to-latest button appears when the conversation is scrolled up.
el.messages.addEventListener("scroll", () => {
  const fromBottom = el.messages.scrollHeight - el.messages.scrollTop - el.messages.clientHeight;
  el.scrollDown.hidden = fromBottom < 200;
});
el.scrollDown.addEventListener("click", () => {
  el.messages.scrollTop = el.messages.scrollHeight;
});

// Hovering (or focusing) a citation previews the passage above it.
function showPreview(cite) {
  const source = citeSources.get(cite);
  if (!source) return;
  el.citePreview.querySelector(".cite-preview-page").textContent =
    `Source [${source.ref}] · ${sourceLabel(source)}`;
  el.citePreview.querySelector(".cite-preview-text").textContent = source.snippet || source.text || "";
  el.citePreview.hidden = false;
  const box = cite.getBoundingClientRect();
  const width = el.citePreview.offsetWidth;
  const height = el.citePreview.offsetHeight;
  const left = Math.max(12, Math.min(window.innerWidth - width - 12, box.left + box.width / 2 - width / 2));
  const top = box.top - height - 10 < 12 ? box.bottom + 10 : box.top - height - 10;
  el.citePreview.style.left = `${left}px`;
  el.citePreview.style.top = `${top}px`;
}
function hidePreview() {
  el.citePreview.hidden = true;
}
for (const type of ["mouseover", "focusin"]) {
  el.messages.addEventListener(type, (event) => {
    const cite = event.target.closest(".cite");
    if (cite) showPreview(cite);
  });
}
for (const type of ["mouseout", "focusout"]) {
  el.messages.addEventListener(type, (event) => {
    if (event.target.closest(".cite")) hidePreview();
  });
}
el.messages.addEventListener("scroll", hidePreview);
el.messages.addEventListener("click", hidePreview);

// The empty question box cycles through example questions.
const EXAMPLES = [
  "Ask a question about the document…",
  "e.g. What are the key figures?",
  "e.g. Summarize section 2",
  "e.g. What does it say about risks?",
  "e.g. Make 5 practice questions from this PDF",
];
let example = 0;
setInterval(() => {
  if (el.question.disabled || el.question.value || document.activeElement === el.question) return;
  example = (example + 1) % EXAMPLES.length;
  el.question.placeholder = EXAMPLES[example];
}, 3500);

// Starter questions in the empty state.
el.suggestions.addEventListener("click", (event) => {
  const button = event.target.closest(".suggestion");
  if (!button || state.busy || !state.sessionId) return;
  ask(button.dataset.question);
});

// Light / dark: light unless the toggle has been used, then the remembered choice.
const THEME_KEY = "rag-pdf-theme";
function applyTheme(theme) {
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
}
function currentTheme() {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}
try {
  applyTheme(localStorage.getItem(THEME_KEY));
} catch (_) { /* storage blocked */ }
el.themeToggle.addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  applyTheme(next);
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (_) { /* storage blocked */ }
});

el.upload.addEventListener("change", () => uploadFile(el.upload.files[0]));

el.stop.addEventListener("click", () => {
  if (state.controller) state.controller.abort();
});

// Drag and drop a PDF anywhere on the page. Counting enter/leave keeps the overlay up
// while the pointer moves over child elements.
let dragDepth = 0;
const draggingFiles = (event) =>
  Boolean(event.dataTransfer) && Array.from(event.dataTransfer.types).includes("Files");
document.addEventListener("dragenter", (event) => {
  if (!draggingFiles(event)) return;
  dragDepth += 1;
  el.dropOverlay.hidden = false;
});
document.addEventListener("dragleave", (event) => {
  if (!draggingFiles(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) el.dropOverlay.hidden = true;
});
document.addEventListener("dragover", (event) => {
  if (draggingFiles(event)) event.preventDefault(); // allow dropping
});
document.addEventListener("drop", (event) => {
  if (!draggingFiles(event)) return;
  event.preventDefault();
  dragDepth = 0;
  el.dropOverlay.hidden = true;
  const files = Array.from(event.dataTransfer.files);
  const pdf = files.find((f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf"));
  if (pdf) uploadFile(pdf);
  else el.uploadStatus.textContent = "Only PDF files can be uploaded.";
});

const logoutButton = $("logout"); // only on the page when accounts are on
if (logoutButton) {
  logoutButton.addEventListener("click", async () => {
    try {
      await postJSON("/logout");
    } finally {
      window.location.assign("/login");
    }
  });
}
el.closeSource.addEventListener("click", closeSource);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeSource();
    setNav(false);
  }
});

loadDocuments()
  .then(() => {
    // reopen the document and conversation that were open before the reload
    const last = lastPlace();
    if (last && state.documents.some((d) => d.id === last.documentId)) {
      return selectDocument(last.documentId, last.sessionId);
    }
    return undefined;
  })
  .catch((error) => {
    el.docStatus.textContent = `Could not reach the server: ${error.message}`;
  });
