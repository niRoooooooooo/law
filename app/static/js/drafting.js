/*
 * Create agreement (Drafting Agent): guided form and preview editing.
 * No browser dialogs (alert/confirm) are used; confirmations are inline.
 * Field values are never written to the console.
 */
(function () {
    "use strict";

    // ------------------------------------------------------------
    // Shared helpers
    // ------------------------------------------------------------

    async function sendJSON(url, method, body) {
        const response = await fetch(url, {
            method: method,
            headers: { "Content-Type": "application/json", "Accept": "application/json" },
            body: JSON.stringify(body || {}),
            credentials: "same-origin",
        });
        let data = {};
        try { data = await response.json(); } catch (e) { data = {}; }
        if (!response.ok && !data.error) {
            data.error = data.detail || "Something went wrong. Please try again.";
        }
        data.status = response.status;
        return data;
    }

    function showBox(box, message) {
        if (!box) { return; }
        box.textContent = message;
        box.classList.toggle("d-none", !message);
        if (message) { box.focus(); }
    }

    // ------------------------------------------------------------
    // Step 2: guided form
    // ------------------------------------------------------------

    const form = document.getElementById("drForm");
    if (form) { initForm(form); }

    function initForm(form) {
        const errorBox = document.getElementById("drFormError");

        // --- conditional fields ---
        function fieldValue(name) {
            const el = form.querySelector('[name="' + CSS.escape(name) + '"]');
            if (!el) { return ""; }
            return el.type === "checkbox" ? (el.checked ? "on" : "") : el.value;
        }
        function isShown(wrapper) {
            const target = wrapper.dataset.showIf;
            const expected = wrapper.dataset.showValue;
            const targetWrapper = form.querySelector('[name="' + CSS.escape(target) + '"]');
            const parentHidden = targetWrapper && targetWrapper.closest("[data-show-if]") &&
                targetWrapper.closest("[data-show-if]").hidden;
            const value = fieldValue(target);
            const match = expected === "*" ? value !== "" : value === expected;
            return match && !parentHidden;
        }
        function applyConditions() {
            // Twice: a field can depend on a field that is itself conditional
            for (let pass = 0; pass < 2; pass++) {
                form.querySelectorAll("[data-show-if]").forEach(function (wrapper) {
                    wrapper.hidden = !isShown(wrapper);
                });
            }
        }

        // --- repeatable groups ---
        function renumber(group) {
            const items = group.querySelectorAll("[data-group-items] > [data-group-item]");
            const prefix = group.dataset.group;
            items.forEach(function (item, index) {
                const label = item.querySelector("[data-item-number]");
                if (label) { label.textContent = String(index + 1); }
                item.querySelectorAll("[name]").forEach(function (el) {
                    const rest = el.name.slice(prefix.length + 1).replace(/^[^.]+\./, "");
                    const newName = prefix + "." + index + "." + rest;
                    const newId = "f-" + newName.replace(/\./g, "-");
                    const label = item.querySelector('label[for="' + CSS.escape(el.id) + '"]');
                    const help = item.querySelector("#" + CSS.escape(el.id + "-help"));
                    const err = el.parentElement.querySelector("[data-error-for]");
                    el.name = newName;
                    if (label) { label.htmlFor = newId; }
                    if (help) { help.id = newId + "-help"; el.setAttribute("aria-describedby", help.id); }
                    if (err) { err.dataset.errorFor = newName; }
                    el.id = newId;
                });
                const remove = item.querySelector("[data-remove-item]");
                if (remove) { remove.disabled = items.length <= Number(group.dataset.min || 1); }
            });
        }
        form.querySelectorAll("[data-group]").forEach(function (group) {
            const list = group.querySelector("[data-group-items]");
            const template = group.querySelector("template[data-group-template]");
            group.querySelector("[data-add-item]").addEventListener("click", function () {
                const fragment = template.content.cloneNode(true);
                list.appendChild(fragment);
                renumber(group);
                const added = list.lastElementChild;
                const first = added && added.querySelector("input, select, textarea");
                if (first) { first.focus(); }
                updateProgress();
            });
            list.addEventListener("click", function (event) {
                const button = event.target.closest("[data-remove-item]");
                if (!button) { return; }
                button.closest("[data-group-item]").remove();
                renumber(group);
                updateProgress();
            });
            renumber(group);
        });

        // --- inline validation ---
        function errorSlot(el) {
            return form.querySelector('[data-error-for="' + CSS.escape(el.name) + '"]');
        }
        function setError(el, message) {
            const slot = errorSlot(el);
            el.classList.toggle("is-invalid", Boolean(message));
            if (message) { el.setAttribute("aria-invalid", "true"); } else { el.removeAttribute("aria-invalid"); }
            if (slot) { slot.textContent = message || ""; }
        }
        function clientMessage(el) {
            if (el.closest("[data-show-if]") && el.closest("[data-show-if]").hidden) { return ""; }
            const v = el.validity;
            if (v.valueMissing) { return "This field is required."; }
            if (v.badInput) { return el.type === "date" ? "Enter a valid date." : "Enter a valid number."; }
            if (v.patternMismatch) { return "Enter an amount like 7000 or 7,000.50."; }
            if (v.rangeUnderflow) { return "Enter a number of at least " + el.min + "."; }
            if (v.rangeOverflow) { return "Enter a number no more than " + el.max + "."; }
            if (v.stepMismatch) { return "Enter a whole number."; }
            if (v.tooLong) { return "This text is too long."; }
            return "";
        }
        function checkField(el) {
            const message = clientMessage(el);
            setError(el, message);
            return !message;
        }
        form.addEventListener("focusout", function (event) {
            const el = event.target;
            if (el.name && el.dataset.kind !== "check") { checkField(el); updateProgress(); }
        });
        form.addEventListener("input", function (event) {
            const el = event.target;
            if (el.classList && el.classList.contains("is-invalid")) { checkField(el); }
        });
        form.addEventListener("change", function () { applyConditions(); updateProgress(); });

        // --- progress indicator ---
        function sectionState(section) {
            let complete = true, error = false;
            section.querySelectorAll("[name]").forEach(function (el) {
                if (el.closest("[data-show-if]") && el.closest("[data-show-if]").hidden) { return; }
                if (el.classList.contains("is-invalid")) { error = true; }
                if (el.required && !el.value) { complete = false; }
            });
            if (section.querySelector('.invalid-feedback.d-block:not(:empty)')) { error = true; }
            return error ? "error" : (complete ? "done" : "");
        }
        function updateProgress() {
            const sections = form.querySelectorAll("[data-section]");
            let done = 0;
            sections.forEach(function (section) {
                const state = sectionState(section);
                const link = document.querySelector('[data-progress-for="' + section.id + '"]');
                if (state === "done") { done++; }
                if (link) {
                    link.classList.toggle("is-done", state === "done");
                    link.classList.toggle("is-error", state === "error");
                }
            });
            const fill = document.getElementById("drProgressFill");
            const text = document.getElementById("drProgressText");
            if (fill) { fill.style.width = Math.round(100 * done / sections.length) + "%"; }
            if (text) { text.textContent = done + " of " + sections.length + " sections complete"; }
        }

        // --- serialise to nested JSON ---
        function setPath(target, parts, value) {
            let node = target;
            for (let i = 0; i < parts.length - 1; i++) {
                if (!(parts[i] in node)) { node[parts[i]] = {}; }
                node = node[parts[i]];
            }
            node[parts[parts.length - 1]] = value;
        }
        function toArrays(node) {
            if (node === null || typeof node !== "object") { return node; }
            const keys = Object.keys(node);
            keys.forEach(function (k) { node[k] = toArrays(node[k]); });
            if (keys.length && keys.every(function (k) { return /^\d+$/.test(k); })) {
                return keys.map(Number).sort(function (a, b) { return a - b; })
                    .map(function (k) { return node[String(k)]; });
            }
            return node;
        }
        function serialise() {
            const out = {};
            form.querySelectorAll("[name]").forEach(function (el) {
                if (el.closest("[data-show-if]") && el.closest("[data-show-if]").hidden) { return; }
                const value = el.type === "checkbox" ? el.checked : el.value;
                setPath(out, el.name.split("."), value);
            });
            // Groups with every item removed still send an empty list
            form.querySelectorAll("[data-group]").forEach(function (group) {
                const parts = group.dataset.group.split(".");
                let node = out;
                for (let i = 0; i < parts.length - 1; i++) { node = node[parts[i]] = node[parts[i]] || {}; }
                if (!(parts[parts.length - 1] in node)) { node[parts[parts.length - 1]] = []; }
            });
            return toArrays(out);
        }

        function showServerErrors(errors) {
            let first = null;
            Object.keys(errors).forEach(function (path) {
                const el = form.querySelector('[name="' + CSS.escape(path) + '"]');
                const slot = form.querySelector('[data-error-for="' + CSS.escape(path) + '"]');
                if (el) { setError(el, errors[path]); first = first || el; }
                else if (slot) { slot.textContent = errors[path]; first = first || slot; }
            });
            return first;
        }

        form.addEventListener("submit", async function (event) {
            event.preventDefault();
            showBox(errorBox, "");
            form.querySelectorAll("[data-group] > [data-error-for]").forEach(function (s) { s.textContent = ""; });
            let firstBad = null;
            form.querySelectorAll("[name]").forEach(function (el) {
                if (el.dataset.kind === "check") { return; }
                if (!checkField(el) && !firstBad) { firstBad = el; }
            });
            updateProgress();
            if (firstBad) {
                showBox(errorBox, "Please correct the highlighted fields.");
                firstBad.focus();
                return;
            }
            const submit = document.getElementById("drSubmit");
            submit.disabled = true;
            const draftId = form.dataset.draftId;
            const result = draftId
                ? await sendJSON("/create-agreement/api/drafts/" + draftId + "/form", "PUT", { form: serialise() })
                : await sendJSON("/create-agreement/api/drafts", "POST", { type: form.dataset.type, form: serialise() });
            submit.disabled = false;
            if (result.ok) { window.location.assign(result.next); return; }
            const first = result.errors ? showServerErrors(result.errors) : null;
            updateProgress();
            showBox(errorBox, result.error || "Please correct the highlighted fields.");
            if (first && first.focus) { first.focus(); }
        });

        applyConditions();
        updateProgress();
    }

    // ------------------------------------------------------------
    // Step 3: preview editing
    // ------------------------------------------------------------

    const pages = document.getElementById("drPages");
    if (pages) { initPreview(pages); }

    function initPreview(pages) {
        const draftId = pages.dataset.draftId;
        const errorBox = document.getElementById("drPreviewError");
        const base = "/create-agreement/api/drafts/" + draftId;

        async function change(body, focusId) {
            const result = await sendJSON(base + "/conditions", "POST", body);
            if (!result.ok) { showBox(errorBox, result.error); return false; }
            if (focusId) { sessionStorage.setItem("drFocus", focusId); }
            window.location.reload();
            return true;
        }

        // Restore focus after a reload (keyboard users keep their place)
        const focusId = sessionStorage.getItem("drFocus");
        if (focusId) {
            sessionStorage.removeItem("drFocus");
            const el = pages.querySelector('[data-cond="' + CSS.escape(focusId) + '"]');
            if (el) { el.scrollIntoView({ block: "center" }); el.focus({ preventScroll: true }); }
        }

        pages.addEventListener("click", async function (event) {
            const button = event.target.closest("[data-action]");
            if (!button) { return; }
            const cond = button.closest("[data-cond]");
            const id = cond ? cond.dataset.cond : null;
            const action = button.dataset.action;
            showBox(errorBox, "");

            if (action === "edit") {
                cond.querySelector(".dr-cond-text").hidden = true;
                const editor = cond.querySelector(".dr-editor");
                editor.hidden = false;
                editor.querySelector("textarea").focus();
            } else if (action === "cancel") {
                cond.querySelector(".dr-editor").hidden = true;
                cond.querySelector(".dr-cond-text").hidden = false;
                const result = cond.querySelector(".dr-ai-result");
                if (result) { result.hidden = true; }
            } else if (action === "save") {
                await change({ op: "edit", id: id, text: cond.querySelector("textarea").value }, id);
            } else if (action === "reset") {
                await change({ op: "reset", id: id }, id);
            } else if (action === "remove") {
                await change({ op: "remove", id: id });
            } else if (action === "include") {
                await change({ op: "include", id: id }, id);
            } else if (action === "move") {
                await change({ op: "move", id: id, direction: button.dataset.direction }, id);
            } else if (action === "improve") {
                await improve(cond, id, button);
            } else if (action === "use-suggestion") {
                cond.querySelector("textarea").value = button.dataset.text;
                await change({ op: "edit", id: id, text: button.dataset.text }, id);
            } else if (action === "add-open" || action === "add-cancel") {
                const box = button.closest("[data-add-group]");
                const editor = box.querySelector(".dr-editor");
                editor.hidden = action === "add-cancel";
                box.querySelector('[data-action="add-open"]').hidden = action === "add-open";
                if (action === "add-open") { editor.querySelector("textarea").focus(); }
            } else if (action === "add-save") {
                const box = button.closest("[data-add-group]");
                await change({ op: "add", group: box.dataset.addGroup,
                               text: box.querySelector("textarea").value });
            }
        });

        async function improve(cond, id, button) {
            const box = cond.querySelector(".dr-ai-result");
            button.disabled = true;
            box.hidden = false;
            box.classList.remove("is-note");
            box.textContent = "Asking the AI for clearer wording…";
            const result = await sendJSON(base + "/improve", "POST", { id: id });
            button.disabled = false;
            box.textContent = "";
            if (!result.ok) {
                box.classList.add("is-note");
                box.textContent = result.error;
                return;
            }
            if (!result.improved) {
                box.classList.add("is-note");
                box.textContent = result.note;
                return;
            }
            const label = document.createElement("p");
            label.className = "small fw-semibold mb-1";
            label.textContent = "Suggested wording (checked: no new numbers, dates, names or legal claims):";
            const text = document.createElement("p");
            text.className = "mb-2";
            text.textContent = result.text;
            const use = document.createElement("button");
            use.type = "button";
            use.className = "btn btn-primary btn-sm me-2";
            use.dataset.action = "use-suggestion";
            use.dataset.text = result.text;
            use.textContent = "Use this wording";
            const keep = document.createElement("button");
            keep.type = "button";
            keep.className = "btn btn-outline-primary btn-sm";
            keep.textContent = "Keep mine";
            keep.addEventListener("click", function () { box.hidden = true; });
            box.append(label, text, use, keep);
        }

        // --- delete (inline confirmation, no browser dialog) ---
        const del = document.getElementById("drDelete");
        if (del) {
            del.addEventListener("click", async function (event) {
                const button = event.target.closest("[data-action]");
                if (!button) { return; }
                const confirmBox = del.querySelector(".dr-confirm");
                if (button.dataset.action === "delete-open") {
                    confirmBox.hidden = false;
                    confirmBox.querySelector('[data-action="delete-confirm"]').focus();
                } else if (button.dataset.action === "delete-cancel") {
                    confirmBox.hidden = true;
                } else if (button.dataset.action === "delete-confirm") {
                    button.disabled = true;
                    const result = await sendJSON(base + "/delete", "POST", {});
                    if (result.ok) { window.location.assign(result.next + "?deleted=1"); return; }
                    button.disabled = false;
                    showBox(errorBox, result.error);
                }
            });
        }
    }
})();
