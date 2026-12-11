(() => {
  const shell = document.getElementById("building-chat");
  const form = document.getElementById("chat-form");
  const selector = document.getElementById("building-selector");
  const messageInput = document.getElementById("chat-message");
  const sendButton = document.getElementById("chat-send");
  const messages = document.getElementById("chat-messages");
  const status = document.getElementById("chat-status");
  const emptyState = document.getElementById("chat-empty");
  let activeBuildingId = selector.value;

  function appendMessage(role, text, sources, actions) {
    emptyState?.remove();
    const article = document.createElement("article");
    article.className = `chat-message ${role}`;

    const heading = document.createElement("strong");
    heading.textContent = role === "user" ? "You" : "Assistant";
    article.appendChild(heading);

    const body = document.createElement("p");
    body.textContent = text;
    article.appendChild(body);

    if (sources.length) {
      const sourceSection = document.createElement("section");
      sourceSection.className = "chat-sources";
      const sourceHeading = document.createElement("strong");
      sourceHeading.textContent = "Sources";
      sourceSection.appendChild(sourceHeading);
      const list = document.createElement("ul");
      sources.forEach((source) => {
        const item = document.createElement("li");
        const demoLabel = source.is_demo ? " · synthetic demo" : "";
        const files = Array.isArray(source.source_files) ? source.source_files.join(", ") : "";
        item.textContent = `${source.title} · ${source.source_label} [${source.id}]${demoLabel}${files ? ` · ${files}` : ""}`;
        list.appendChild(item);
      });
      sourceSection.appendChild(list);
      article.appendChild(sourceSection);
    }

    if (actions.length) {
      const actionList = document.createElement("ul");
      actionList.className = "chat-actions";
      actions.forEach((action) => {
        const item = document.createElement("li");
        item.textContent = `${action.action}: ${action.status} — ${action.detail}`;
        actionList.appendChild(item);
      });
      article.appendChild(actionList);
    }

    messages.appendChild(article);
    article.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  selector.addEventListener("change", () => {
    if (selector.value === activeBuildingId) return;
    activeBuildingId = selector.value;
    messages.replaceChildren();
    const notice = document.createElement("p");
    notice.className = "empty";
    notice.textContent = activeBuildingId
      ? "Building changed. This conversation starts with a separate context."
      : "Choose a building and ask a question to begin.";
    messages.appendChild(notice);
    status.textContent = "";
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = messageInput.value.trim();
    if (!message) return;

    appendMessage("user", message, [], []);
    messageInput.value = "";
    sendButton.disabled = true;
    status.textContent = "Preparing a building-scoped response…";

    try {
      const response = await fetch(shell.dataset.endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          building_id: selector.value,
          message,
        }),
      });
      const result = await response.json();
      if (!response.ok && !result.reply && !result.error) {
        throw new Error("The chat request could not be completed.");
      }

      const reply = result.reply || result.error || "The chat request could not be completed.";
      appendMessage("assistant", reply, result.sources || [], result.actions || []);
      status.textContent = result.status === "ok"
        ? "Response received."
        : `Status: ${result.status || "unavailable"}`;
    } catch (error) {
      const detail = error instanceof Error ? error.message : "The chat service is unavailable.";
      appendMessage("assistant", detail, [], []);
      status.textContent = "Request failed.";
    } finally {
      sendButton.disabled = false;
      messageInput.focus();
    }
  });
})();
