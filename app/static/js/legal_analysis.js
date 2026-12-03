/* Phase 2A.2: Legal Analysis results page interactions.
   Vanilla JS, no dependencies, no animations. The only network
   request is the Agent 2 progress poll on a running analysis.
   Everything starts collapsed (hidden in the HTML). */
(function () {
    "use strict";

    var page = document.querySelector(".la-page");
    if (!page) {
        return;
    }

    /* ---------- Agent 2: poll a running analysis, then reload ---------- */

    var progress = document.getElementById("la-progress");
    if (progress) {
        var status = progress.getAttribute("data-status");
        if (status === "queued" || status === "running") {
            var url = progress.getAttribute("data-status-url");
            var text = document.getElementById("la-progress-text");
            var bar = document.getElementById("la-progress-bar");
            var poll = function () {
                fetch(url, { cache: "no-store", credentials: "same-origin" })
                    .then(function (response) { return response.json(); })
                    .then(function (job) {
                        if (job.status !== "queued" && job.status !== "running") {
                            // done, failed, expired or the role question
                            window.location.reload();
                            return;
                        }
                        if (job.progress && text) {
                            text.textContent = job.progress.text;
                        }
                        if (job.progress && bar) {
                            bar.style.width = Math.max(3, job.progress.percent) + "%";
                        }
                        // Step markers: done / current / upcoming (visual only)
                        var current = job.phase === "finishing" ? 2
                            : (job.phase === "checking" || job.phase === "role") ? 1 : 0;
                        Array.prototype.forEach.call(
                            document.querySelectorAll("#la-steps .la-step"),
                            function (item) {
                                var index = parseInt(item.getAttribute("data-step"), 10);
                                item.classList.toggle("is-done", index < current);
                                item.classList.toggle("is-current", index === current);
                                item.classList.toggle("is-upcoming", index > current);
                                var state = item.querySelector(".la-step-state");
                                if (state) {
                                    state.textContent = index < current ? "done"
                                        : (index === current ? "in progress" : "upcoming");
                                }
                            });
                        window.setTimeout(poll, 3000);
                    })
                    .catch(function () { window.setTimeout(poll, 5000); });
            };
            window.setTimeout(poll, 2000);
        }
        return;
    }

    var cards = Array.prototype.slice.call(
        page.querySelectorAll(".la-flag-card")
    );
    var hint = document.getElementById("la-select-hint");

    function setExpanded(button, expanded) {
        button.setAttribute("aria-expanded", expanded ? "true" : "false");
        var target = document.getElementById(
            button.getAttribute("aria-controls")
        );
        if (target) {
            target.hidden = !expanded;
        }
    }

    /* ---------- Flag categories (one open at a time) ---------- */

    function selectCategory(card) {
        var opening = card.getAttribute("aria-expanded") !== "true";

        cards.forEach(function (other) {
            setExpanded(other, false);
        });

        if (opening) {
            setExpanded(card, true);
        }
        if (hint) {
            hint.hidden = opening;
        }
    }

    cards.forEach(function (card, index) {
        card.addEventListener("click", function () {
            selectCategory(card);
        });

        // Arrow keys move between the three cards (Enter/Space are
        // handled natively by <button>)
        card.addEventListener("keydown", function (event) {
            var step = 0;
            if (event.key === "ArrowRight" || event.key === "ArrowDown") {
                step = 1;
            } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
                step = -1;
            } else if (event.key === "Home") {
                cards[0].focus();
                event.preventDefault();
                return;
            } else if (event.key === "End") {
                cards[cards.length - 1].focus();
                event.preventDefault();
                return;
            }
            if (step) {
                cards[(index + step + cards.length) % cards.length].focus();
                event.preventDefault();
            }
        });
    });

    /* ---------- Findings and evidence (independent toggles) ---------- */

    page.addEventListener("click", function (event) {
        var toggle = event.target.closest(
            ".la-finding-toggle, .la-evidence-toggle"
        );
        if (!toggle || !page.contains(toggle)) {
            return;
        }
        setExpanded(toggle, toggle.getAttribute("aria-expanded") !== "true");
    });

    // Escape inside an open category closes it and returns focus to
    // its card
    page.addEventListener("keydown", function (event) {
        if (event.key !== "Escape") {
            return;
        }
        var panel = event.target.closest(".la-panel");
        if (!panel) {
            return;
        }
        var card = document.querySelector(
            '.la-flag-card[aria-controls="' + panel.id + '"]'
        );
        if (card && card.getAttribute("aria-expanded") === "true") {
            selectCategory(card);
            card.focus();
        }
    });
}());
