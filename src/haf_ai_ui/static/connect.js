// Connect page: Copy buttons, shown only where the clipboard works.
"use strict";

const status = document.getElementById("copy-status");

if (navigator.clipboard && window.isSecureContext) {
  for (const button of document.querySelectorAll("button[data-copy]")) {
    button.hidden = false;
    button.addEventListener("click", async () => {
      button.after(status); // beside the button pressed: there is one status for both
      try {
        await navigator.clipboard.writeText(document.getElementById(button.dataset.copy).textContent.trim());
        status.textContent = "Copied.";
      } catch {
        status.textContent = "Could not copy: select the text and copy it.";
      }
    });
  }
}
