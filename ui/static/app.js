(() => {
  const $ = (id) => document.getElementById(id);

  const els = {
    chat: $("chat"),
    messages: $("messages"),
    empty: $("emptyState"),
    form: $("composer"),
    input: $("input"),
    send: $("sendBtn"),
    attachBtn: $("attachBtn"),
    fileInput: $("fileInput"),
    attachment: $("attachment"),
    attachmentImg: $("attachmentImg"),
    removeAttachment: $("removeAttachment"),
    overlay: $("dropOverlay"),
    toast: $("toast"),
    statusPill: $("statusPill"),
    statusText: $("statusText"),
    newChat: $("newChatBtn"),
    settingsBtn: $("settingsBtn"),
    settingsPanel: $("settingsPanel"),
    maxTokens: $("maxTokens"),
    doSample: $("doSample"),
    temperature: $("temperature"),
    topP: $("topP"),
    tempOut: $("tempOut"),
    topPOut: $("topPOut"),
  };

  const state = {
    pendingImage: null,   // data URL attached in the composer, not yet sent
    lastImage: null,      // most recent image sent in this chat
    busy: false,
    modelStatus: "loading",
  };

  /* ---------- Settings (remembered per browser) ---------- */
  const SETTINGS_KEY = "paligemma-ui-settings";
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    if (saved.maxTokens) els.maxTokens.value = saved.maxTokens;
    if (typeof saved.doSample === "boolean") els.doSample.checked = saved.doSample;
    if (saved.temperature) els.temperature.value = saved.temperature;
    if (saved.topP) els.topP.value = saved.topP;
  } catch (_) { /* storage unavailable: use defaults */ }

  function syncSettings() {
    els.tempOut.textContent = Number(els.temperature.value).toFixed(2);
    els.topPOut.textContent = Number(els.topP.value).toFixed(2);
    els.temperature.disabled = els.topP.disabled = !els.doSample.checked;
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify({
        maxTokens: els.maxTokens.value,
        doSample: els.doSample.checked,
        temperature: els.temperature.value,
        topP: els.topP.value,
      }));
    } catch (_) { /* ignore */ }
  }
  [els.maxTokens, els.doSample, els.temperature, els.topP].forEach((el) => el.addEventListener("input", syncSettings));
  syncSettings();

  els.settingsBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = els.settingsPanel.hidden;
    els.settingsPanel.hidden = !open;
    els.settingsBtn.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (e) => {
    if (!els.settingsPanel.hidden && !els.settingsPanel.contains(e.target)) {
      els.settingsPanel.hidden = true;
      els.settingsBtn.setAttribute("aria-expanded", "false");
    }
  });

  /* ---------- Model status ---------- */
  async function pollStatus() {
    let delay = 2000;
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      const s = await res.json();
      state.modelStatus = s.status;
      els.statusPill.dataset.state = s.status;
      if (s.status === "ready") {
        els.statusText.textContent = `Ready · ${s.device}${s.dtype ? ` · ${s.dtype}` : ""}`;
        els.statusPill.title = `${s.model_path} loaded in ${s.load_seconds} s`;
        delay = 15000;
      } else if (s.status === "error") {
        els.statusText.textContent = "Model failed to load";
        els.statusPill.title = s.error || "";
        delay = 15000;
      } else {
        els.statusText.textContent = "Loading model…";
      }
    } catch (_) {
      state.modelStatus = "offline";
      els.statusPill.dataset.state = "offline";
      els.statusText.textContent = "Server offline";
      delay = 4000;
    }
    updateSendState();
    setTimeout(pollStatus, delay);
  }
  pollStatus();

  /* ---------- Toast ---------- */
  let toastTimer;
  function toast(msg) {
    els.toast.textContent = msg;
    els.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { els.toast.hidden = true; }, 3500);
  }

  /* ---------- Attaching images ---------- */
  function readImage(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      toast("That file isn’t an image.");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      toast("Image is larger than 20 MB.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      state.pendingImage = reader.result;
      els.attachmentImg.src = reader.result;
      els.attachment.hidden = false;
      updateSendState();
      els.input.focus();
    };
    reader.onerror = () => toast("Couldn’t read that image.");
    reader.readAsDataURL(file);
  }

  function clearAttachment() {
    state.pendingImage = null;
    els.attachment.hidden = true;
    els.attachmentImg.removeAttribute("src");
    els.fileInput.value = "";
    updateSendState();
  }

  els.attachBtn.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", () => readImage(els.fileInput.files[0]));
  els.removeAttachment.addEventListener("click", clearAttachment);

  // Paste an image from the clipboard
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) {
      e.preventDefault();
      readImage(item.getAsFile());
    }
  });

  // Drag & drop anywhere on the page
  let dragDepth = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  window.addEventListener("dragenter", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth++;
    els.overlay.hidden = false;
  });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("dragleave", (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) els.overlay.hidden = true;
  });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    els.overlay.hidden = true;
    readImage(e.dataTransfer.files[0]);
  });

  /* ---------- Composer ---------- */
  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 200) + "px";
  }

  function updateSendState() {
    const hasContent = els.input.value.trim() || state.pendingImage;
    els.send.disabled = state.busy || !hasContent || state.modelStatus !== "ready";
    if (state.modelStatus !== "ready") {
      els.send.title = state.modelStatus === "loading" ? "Waiting for the model to load" : "Model unavailable";
    } else {
      els.send.title = "Send";
    }
  }

  els.input.addEventListener("input", () => { autosize(); updateSendState(); });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      els.form.requestSubmit();
    }
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      els.input.value = chip.dataset.prompt;
      autosize();
      updateSendState();
      els.input.focus();
    });
  });

  /* ---------- Rendering messages ---------- */
  function scrollToBottom() {
    els.chat.scrollTop = els.chat.scrollHeight;
  }

  function openLightbox(src) {
    const box = document.createElement("div");
    box.className = "lightbox";
    const img = document.createElement("img");
    img.src = src;
    img.alt = "Full-size image";
    box.appendChild(img);
    box.addEventListener("click", () => box.remove());
    document.body.appendChild(box);
  }

  function addUserMessage(text, image) {
    els.empty.hidden = true;
    const msg = document.createElement("div");
    msg.className = "msg user";
    if (image) {
      const img = document.createElement("img");
      img.src = image;
      img.alt = "Uploaded image";
      img.addEventListener("click", () => openLightbox(image));
      msg.appendChild(img);
    }
    if (text) {
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = text;
      msg.appendChild(bubble);
    }
    els.messages.appendChild(msg);
    scrollToBottom();
  }

  function addAssistantMessage() {
    const msg = document.createElement("div");
    msg.className = "msg assistant";
    msg.innerHTML = `
      <div class="avatar" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><circle cx="12" cy="12" r="5"/></svg>
      </div>
      <div class="assistant-body">
        <div class="typing" aria-label="Thinking"><span></span><span></span><span></span></div>
        <div class="meta"><span class="live">0.0 s</span></div>
      </div>`;
    els.messages.appendChild(msg);
    scrollToBottom();

    // Live client-side timer while waiting
    const live = msg.querySelector(".live");
    const started = performance.now();
    const timer = setInterval(() => {
      live.textContent = `${((performance.now() - started) / 1000).toFixed(1)} s`;
    }, 100);

    return {
      done(result) {
        clearInterval(timer);
        const body = msg.querySelector(".assistant-body");
        body.innerHTML = "";

        const text = document.createElement("div");
        text.className = "assistant-text";
        if (result.reply) {
          text.textContent = result.reply;
        } else {
          text.textContent = "(the model returned an empty reply)";
          text.classList.add("empty-reply");
        }
        body.appendChild(text);

        const roundTrip = (performance.now() - started) / 1000;
        const meta = document.createElement("div");
        meta.className = "meta";

        const time = document.createElement("span");
        time.className = "time";
        time.title = "Server-side inference time (test_inference)";
        time.textContent = `⏱ Inference ${formatSeconds(result.seconds)}`;
        meta.appendChild(time);

        const tokens = document.createElement("span");
        tokens.textContent = `${result.tokens} tokens${result.tokens_per_second ? ` · ${result.tokens_per_second} tok/s` : ""}`;
        meta.appendChild(tokens);

        const rt = document.createElement("span");
        rt.title = "Including upload and image preprocessing";
        rt.textContent = `Round trip ${formatSeconds(roundTrip)}`;
        meta.appendChild(rt);

        const dev = document.createElement("span");
        dev.textContent = result.device;
        meta.appendChild(dev);

        if (result.reply) {
          const copy = document.createElement("button");
          copy.className = "copy";
          copy.type = "button";
          copy.textContent = "Copy";
          copy.addEventListener("click", async () => {
            try {
              await navigator.clipboard.writeText(result.reply);
              copy.textContent = "Copied";
              setTimeout(() => { copy.textContent = "Copy"; }, 1500);
            } catch (_) { toast("Couldn’t copy to clipboard."); }
          });
          meta.appendChild(copy);
        }

        body.appendChild(meta);
        scrollToBottom();
      },
      fail(message) {
        clearInterval(timer);
        const body = msg.querySelector(".assistant-body");
        body.innerHTML = "";
        const text = document.createElement("div");
        text.className = "assistant-text error";
        text.textContent = message;
        body.appendChild(text);
        scrollToBottom();
      },
    };
  }

  function formatSeconds(s) {
    if (s < 1) return `${Math.round(s * 1000)} ms`;
    if (s < 60) return `${s.toFixed(2)} s`;
    const m = Math.floor(s / 60);
    return `${m} min ${Math.round(s - m * 60)} s`;
  }

  /* ---------- Sending ---------- */
  els.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (els.send.disabled) return;

    const text = els.input.value.trim();
    const newImage = state.pendingImage;
    const image = newImage || state.lastImage;
    if (!image) {
      toast("Attach an image first — drop one, paste one, or press +.");
      return;
    }

    addUserMessage(text, newImage);
    if (newImage) state.lastImage = newImage;
    els.input.value = "";
    autosize();
    clearAttachment();

    state.busy = true;
    updateSendState();
    const reply = addAssistantMessage();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image,
          prompt: text,
          max_tokens: Number(els.maxTokens.value) || 100,
          do_sample: els.doSample.checked,
          temperature: Number(els.temperature.value),
          top_p: Number(els.topP.value),
        }),
      });
      const data = await res.json().catch(() => ({ error: `Server returned ${res.status}` }));
      if (!res.ok) throw new Error(data.error || `Server returned ${res.status}`);
      reply.done(data);
    } catch (err) {
      reply.fail(err.message === "Failed to fetch" ? "Couldn’t reach the server. Is UI/server.py running?" : err.message);
    } finally {
      state.busy = false;
      updateSendState();
      els.input.focus();
    }
  });

  /* ---------- New chat ---------- */
  els.newChat.addEventListener("click", () => {
    if (state.busy) return;
    els.messages.innerHTML = "";
    els.empty.hidden = false;
    state.lastImage = null;
    clearAttachment();
    els.input.value = "";
    autosize();
    els.input.focus();
  });

  els.input.focus();
})();
