/* "On this page": an expand/collapse chevron on every entry that has
   sub-entries. The theme shows a deeper level only while its section is
   scrolled into view; this lets the reader open any of them.
   No inline script: this file is loaded by conf.py's html_js_files. */
document.addEventListener("DOMContentLoaded", () => {
  const nav = document.getElementById("pst-page-toc-nav");
  if (!nav) return;
  nav.querySelectorAll("li.toc-entry").forEach((li) => {
    const sub = li.querySelector(":scope > ul");
    if (!sub) return;
    const link = li.querySelector(":scope > a");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "evie-toc-toggle";
    button.setAttribute("aria-expanded", "false");
    button.setAttribute("aria-label",
      "Show the entries under " + (link ? link.textContent.trim() : "this entry"));
    const icon = document.createElement("i");
    icon.className = "fa-solid fa-chevron-down";
    icon.setAttribute("aria-hidden", "true");
    button.appendChild(icon);
    button.addEventListener("click", () => {
      const open = li.classList.toggle("evie-open");
      button.setAttribute("aria-expanded", String(open));
    });
    li.classList.add("evie-has-sub");
    li.insertBefore(button, li.firstChild);
  });
});
