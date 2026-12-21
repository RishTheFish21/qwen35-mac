"use strict";
const $ = id => document.getElementById(id);
const input = $("prompt");
const scroller = $("scroller");
const conversation = $("messages");
const small = matchMedia("(max-width: 930px)");
const historyRows = [];
let current = null;
let control = null;
let resetting = false;
const think = $("think");
const wantsTime = () => think.getAttribute("aria-pressed") === "true";
think.addEventListener("click", () => {
  think.setAttribute("aria-pressed", String(!wantsTime()));
  input.focus();
});

function element(tag, style, value) {
  const node = document.createElement(tag);
  if (style) node.className = style;
  if (value !== undefined) node.textContent = value;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

// A static halftone landscape, drawn only once. No remote assets.
function landscape() {
  const svg = $("wave");
  for (let i = 0; i < 77; i++) {
    const t = i / 76;
    for (let j = 0; j < 13; j++) {
      const u = j / 12;
      const a = Math.exp(-Math.pow((t - .35 - u*.24) * 6, 2));
      const b = Math.exp(-Math.pow((t - .67 + u*.08) * 9, 2));
      const y = 61 + 24*u - 53*a*(1-u*.58) - 30*b*(1-u) + 4*Math.sin(t*18 + u*3);
      const dot = document.createElementNS(svg.namespaceURI, "circle");
      dot.setAttribute("cx", 4+i*4.43);
      dot.setAttribute("cy", y);
      dot.setAttribute("r", .7+Math.sin(Math.PI*t)*.77);
      dot.setAttribute("fill", j > 8 ? "#3d8568" : "#194f40");
      dot.setAttribute("opacity", (.12+.88*Math.sin(Math.PI*t))*(1-.58*u));
      svg.append(dot);
    }
  }
}
landscape();

function inspector(open) {
  $("details").hidden = !open;
  $("shade").hidden = !open || !small.matches;
  $("inspector").setAttribute("aria-expanded", open.toString());
  document.querySelector("main").inert = open && small.matches;
}
inspector(!small.matches);
small.addEventListener("change", () => inspector(!small.matches));
$("inspector").onclick = () => inspector($("details").hidden);
$("shade").onclick = $("close-details").onclick = () => inspector(false);
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && small.matches) inspector(false);
});

const gib = bytes => (bytes / 2**30).toFixed(2) + " GiB";
const number = value => value.toLocaleString("en-US");

function progress(tokens) {
  const meter = $("context-track");
  meter.replaceChildren();
  const limit = current.context;
  for (let i = 0; i < 30; i++) {
    meter.append(element("span", i < 30*tokens/limit ? "filled" : ""));
  }
  meter.setAttribute("aria-valuemax", limit);
  meter.setAttribute("aria-valuenow", tokens);
  $("used").textContent = number(tokens)+" tokens";
  $("available").textContent = "of " + number(limit);
}

function metrics(row) {
  const visible = row ? (row.timings.answer_tokens ?? row.usage.completion_tokens) : 0;
  const privateCount = row?.usage.completion_tokens_details?.reasoning_tokens || 0;
  $("thought-row").hidden = !privateCount;
  $("thought-count").textContent = number(privateCount) + (row?.timings.reasoning_limited ? " (limit)" : "");
  progress(row ? row.usage.total_tokens : 0);
  $("latency").textContent = row ? row.timings.time_to_first_token.toFixed(2)+" s" : "—";
  $("rate").textContent = row && visible>1
    ? row.timings.tokens_per_second.toFixed(1)+" tok/s" : "—";
  $("generated").textContent = row ? number(visible) : "—";
  $("cached").textContent = row ? number(row.usage.prompt_tokens_details.cached_tokens) : "—";
  $("peak").textContent = row ? gib(row.timings.peak_mlx_bytes) : "—";
  $("reads").textContent = row ? gib(row.timings.weight_read_bytes || 0) : "—";
}

function showError(message) {
  $("error").hidden = !message;
  $("error").textContent = message;
}

function refresh() {
  const busy = control !== null;
  const submit = $("submit");
  submit.disabled = resetting || !current || (!busy && !input.value.trim());
  submit.replaceChildren(icon(busy ? "stop" : "send"));
  submit.title = busy ? "Stop generating" : "Send message";
  submit.setAttribute("aria-label", submit.title);
  $("new-chat").disabled = resetting || busy;
  think.disabled = resetting || busy || !current;
  input.required = !busy;
}

function resize() {
  input.style.height = "";
  input.style.height = Math.max(input.clientHeight, input.scrollHeight)+"px";
  refresh();
}
input.addEventListener("input", resize);
input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!control && !$("submit").disabled) $("composer").requestSubmit();
  }
});
for (const suggestion of document.querySelectorAll("[data-prompt]")) {
  suggestion.onclick = () => {
    input.value = suggestion.dataset.prompt;
    resize();
    input.focus();
  };
}

function copyButton(text) {
  const button = element("button", "copy");
  button.append(icon("copy"),"Copy");
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text);
      button.replaceChildren(icon("check"), "Copied");
    } catch {
      button.textContent = "Select the text to copy";
    }
    setTimeout(() => button.replaceChildren(icon("copy"), "Copy"), 1700);
  });
  return button;
}

// Model text is never interpreted as HTML, remote links, images or scripts.
function renderText(target, message) {
  target.replaceChildren();
  const tick = String.fromCharCode(96);
  const chunks = message.split(tick.repeat(3));
  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i];
    if (i%2 === 1) {
      const end = chunk.indexOf("\n");
      const label = end >= 0 ? chunk.slice(0,end).trim() : "";
      const hasLabel = end >= 0 && /^[\w.+-]{0,24}$/.test(label);
      const code = hasLabel ? chunk.slice(end+1) : chunk;
      const wrapper = element("div", "code-block");
      const head = element("div", "code-head", hasLabel && label || "Code");
      head.append(copyButton(code));
      const pre = element("pre");
      pre.append(element("code","",code));
      wrapper.append(head,pre);
      target.append(wrapper);
    } else {
      const pattern = /(\*\*[^*\n]+\*\*|\x60[^\x60\n]+\x60|^#{1,5} [^\n]+)/gm;
      for (const part of chunk.split(pattern)) {
        if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
          target.append(element("strong","",part.slice(2,-2)));
        } else if (part.startsWith(tick) && part.endsWith(tick) && part.length > 2) {
          target.append(element("code","",part.slice(1,-1)));
        } else if (/^#{1,5} /.test(part)) {
          target.append(element("strong","",part.replace(/^#+ /,"")));
        } else target.append(part);
      }
    }
  }
}

function scrollIfNeeded(force=false) {
  if (force || scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120)
    scroller.scrollTop = scroller.scrollHeight;
}

async function receive(response, onEvent) {
  if (!response.ok) {
    const data = await response.json();
    throw Error(data.error.message);
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const result = await reader.read();
    if (result.done) throw Error("The server stopped before completing this reply.");
    buffer += result.value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const entry of events) {
      if (entry === "data: [DONE]") return;
      if (!entry.startsWith("data: ")) continue;
      const row = JSON.parse(entry.slice(6));
      if (row.error) throw Error(row.error.message);
      onEvent(row);
    }
  }
}

function post(url, body, signal) {
  return fetch(url, {method:"POST", signal, headers:{"Content-Type":"application/json"},
                     body: JSON.stringify(body)});
}

$("composer").addEventListener("submit", async event => {
  event.preventDefault();
  if (control) {
    control.abort();
    return;
  }
  const text = input.value.trim();
  if (!current || !text || resetting) return;
  control = new AbortController();
  const user = element("article","user",text);
  const bot = element("article","assistant");
  const title = element("div","bot-label");
  const mark = element("img");
  mark.src = "/mark.svg";
  mark.alt = "";
  title.append(mark,current.short_name || "Gemma");
  const message = element("div","text");
  const result = element("div","result");
  bot.append(title,message,result);
  conversation.append(user,bot);
  $("welcome").hidden = true;
  input.value = "";
  resize();
  showError("");
  $("activity").textContent = wantsTime() ? "Thinking…" : "Reading…";
  historyRows.push({role:"user",content:text});
  scrollIfNeeded(true);
  let answer = "", status = "", stats = null;
  try {
    const response = await post("/v1/chat/completions", {
      model: current.id, stream:true, stream_options:{include_usage:true}, messages: historyRows,
      thinking_tokens:wantsTime() ? current.thinkBudget : 0,
    }, control.signal);
    await receive(response, row => {
      if (row.usage) stats = row;
      const part = row.choices[0];
      if (part && part.delta.content) {
        $("activity").textContent = "Generating…";
        answer += part.delta.content;
        message.textContent = answer;
        scrollIfNeeded();
      }
      if (part && part.finish_reason === "length") status = "Reply limit reached";
    });
    if (!answer.trim() || !stats) throw Error("The model returned no complete answer. Try rephrasing.");
    metrics(stats);
    const visible = stats.timings.answer_tokens ?? stats.usage.completion_tokens;
    if (!status) status = visible === 1
      ? "1 token · "+$("latency").textContent+" to first token"
      : number(visible)+" tokens · "+$("rate").textContent;
  } catch (err) {
    if (err.name === "AbortError") status = "Stopped";
    else {
      showError(err instanceof TypeError ?
        "Can’t reach the local model. Check the terminal and restart ./mac --serve if needed." : err.message);
      status = "Interrupted";
    }
    if (!answer.trim() && !input.value) input.value = text;
  } finally {
    if (answer.trim()) {
      renderText(message, answer);
      result.append(copyButton(answer), status);
      historyRows.push({role:"assistant",content:answer});
    } else {
      user.remove();
      bot.remove();
      historyRows.pop();
      $("welcome").hidden = historyRows.length > 0;
    }
    control = null;
    $("activity").textContent = "";
    resize();
    scrollIfNeeded();
    if (!small.matches) input.focus();
  }
});

$("new-chat").onclick = async () => {
  resetting = true;
  refresh();
  historyRows.length = 0;
  conversation.replaceChildren();
  $("welcome").hidden = false;
  input.value = "";
  resize();
  showError("");
  if (small.matches) inspector(false);
  if (current) metrics(null);
  try {
    if (!(await post("/api/reset",{})).ok) throw Error("Reset failed");
  } catch {
    showError("Chat cleared here. The local server couldn’t confirm the cache reset.");
  }
  resetting = false;
  refresh();
  input.focus();
};

async function init() {
  try {
    const res = await fetch("/v1/models");
    current = (await res.json()).data[0];
    current.thinkBudget = current.thinking_tokens || Math.min(176, current.max_thinking_tokens || 0);
    think.hidden = !current.thinkBudget;
    think.setAttribute("aria-pressed",String(!!current.thinking_tokens));
    think.title = "Use up to "+current.thinkBudget+" extra tokens before replying. This takes longer and clears the turn cache.";
    const [family, mode] = current.id.split("-");
    const size = family.replace("gemma","")+"B";
    const model = current.display_name || "Gemma 4 " + size;
    const label = current.profile_label || ({"4bit":"4-bit", sparse:"Sparse · 4B active",pocket:"Pocket · 2-bit experts",
                    blend:"Blend · 2/3-bit experts",
                    middle:"Middle",compact:"Compact",lite:"Lite",
                    quality:"Quality",balanced:"Balanced"})[mode] || mode;
    $("model-label").textContent = model+" · "+label;
    $("model").textContent = model;
    $("prompt").placeholder = "Message " + (current.short_name || "Gemma") + "…";
    $("profile").textContent = current.profile_label || label + (["sparse","blend","pocket"].includes(mode) ? "" : " · Dense");
    if (current.source_and_tables_bytes) {
      $("weights").previousElementSibling.textContent = "Packed weights";
      $("weights").title = gib(current.source_and_tables_bytes)+" for the shared source files and grids";
    }
    $("weights").textContent = gib(current.weight_bytes);
    if (current.idle_minutes) {
      document.querySelector(".aside-note").textContent +=
        " The local server closes after "+current.idle_minutes+
        (current.idle_minutes === 1 ? " idle minute." : " idle minutes.");
    }
    $("kv").textContent = current.kv_bits + "-bit";
    $("depth").textContent = current.lookup
      ? [current.draft || "", "Lookup " + current.lookup].filter(Boolean).join(" + ")
      : current.draft || "Off";
    if (current.streamed_blocks || current.streamed_experts) {
      if (current.retained_bytes) {
        $("retained-row").hidden = false;
        $("retained").textContent = gib(current.retained_bytes);
        $("reads-row").hidden = false;
        $("reads").title = "Bytes requested from model files for the prompt and reply";
      }
      const n = current.streamed_blocks || current.streamed_experts;
      const unit = (n===1 ? "layer reads " : "layers read ")+(current.streamed_experts ? "experts" : "weights");
      $("stream-note").hidden = false;
      $("stream-note").textContent = n+" "+unit+" from disk to save memory.";
    }
    $("signal").className = "online";
    metrics(null);
  } catch {
    current = null;
    $("model-label").textContent = "Offline";
    showError("Couldn’t connect. Start ./mac --serve and reload this page.");
  }
  refresh();
}
init();
