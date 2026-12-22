// Connect page: a Copy button for the connector address, shown only where the clipboard works.
"use strict";

const button = document.getElementById("copy-button");
const status = document.getElementById("copy-status");
const url = document.getElementById("mcp-url").textContent.trim();

if (navigator.clipboard && window.isSecureContext) {
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(url);
      status.textContent = "Copied.";
    } catch {
      status.textContent = "Could not copy: select the address and copy it.";
    }
  });
}
