// Preserve the position in a long scenario list when HTMX replaces the inspector.
let listScroll = 0;
let focusSelector;

document.addEventListener("htmx:beforeSwap", (event) => {
  if (event.detail.target?.id !== "inspection") return;
  const list = event.detail.target.querySelector(".scenario-list");
  listScroll = list.scrollTop;
  const active = document.activeElement;
  if (list.contains(active)) {
    focusSelector = ".scenario-list [aria-current]";
  } else if (active.closest(".tabs")) {
    focusSelector = ".tabs [aria-current]";
  } else {
    focusSelector = null;
  }
});

document.addEventListener("htmx:afterSettle", (event) => {
  if (event.detail.target?.id !== "inspection") return;
  const inspector = document.getElementById("inspection");
  if (!inspector) return;
  inspector.querySelector(".scenario-list").scrollTop = listScroll;
  if (focusSelector) inspector.querySelector(focusSelector)?.focus({preventScroll: true});
});

document.addEventListener("keydown", (event) => {
  const row = event.target.closest(".scenario-list a");
  if (!row || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  const next = event.key === "ArrowDown" ? row.nextElementSibling :
    event.key === "ArrowUp" ? row.previousElementSibling : null;
  if (next) {
    event.preventDefault();
    next.focus();
  }
});
