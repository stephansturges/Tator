/* Server health indicator for signed-in pages: is the server answering, can its
   assistance tools run, and is this tab's work saved? It also says when the
   server runs another release than the one this page came from. */
(() => {
    "use strict";
    const POLL_MS = 10000, RETRY_MS = 3000, SLOW_MS = 3000, UNSAVED_WARN_MS = 20000, UNSAVED_RISK_MS = 60000;
    const RANK = { ok: 0, update: 1, checking: 2, warn: 3, risk: 4 };
    const mounts = [];
    let server = { state: "checking", failures: 0, status: 0, ms: null, checks: null, build: null }, inFlight = null, timer = null, ticker = null;
    // The build a reload was already tried for: a page that is still older
    // afterwards came from some cache, and asking again would not help.
    const TRIED = "tator.hosted.reloadedFor";
    let dismissed = null, offered = null, reloading = false, reloadNote = "", pointerHeld = false;

    function seconds(ms) {
        const total = Math.round(ms / 1000);
        return total < 60 ? `${total} s` : `${Math.floor(total / 60)} min${total % 60 ? ` ${total % 60} s` : ""}`;
    }
    function poll() {
        if (mounts.length) inFlight ||= ask().finally(() => { inFlight = null; });
        return inFlight;
    }
    async function ask() {
        clearTimeout(timer);
        const started = performance.now(), controller = new AbortController(), abort = setTimeout(() => controller.abort(), 8000);
        try {
            const response = await fetch("/health", { credentials: "same-origin", cache: "no-store", signal: controller.signal });
            const body = await response.json().catch(() => ({}));
            server = { state: response.ok ? "up" : "down", status: response.status, ms: performance.now() - started,
                checks: body.checks || null, build: body.release?.build || null, failures: response.ok ? 0 : server.failures + 1 };
        } catch (_) {
            server = { ...server, state: "down", status: 0, ms: null, failures: server.failures + 1 };
        } finally {
            clearTimeout(abort); render();
            // A hidden tab asks nothing; returning to it checks at once.
            timer = document.hidden ? null : setTimeout(poll, server.state === "up" ? POLL_MS : RETRY_MS);
        }
    }
    // The server's build when it is not this page's. Both must be known (a
    // development checkout has none), and the server must be answering.
    function newBuild() {
        const mine = window.TatorRelease?.build, current = server.state === "up" ? server.build : null;
        if (!mine || !current || mine === current) return null;
        try { if (sessionStorage.getItem(TRIED) === current) return null; } catch (_) { /* Then it is offered again. */ }
        return current;
    }
    // Only a click reloads, and only when the page's own check (on the canvas:
    // save this image) passed. Otherwise the page stays and says why.
    async function reload(mount) {
        if (reloading) return;
        reloading = true; reloadNote = mount.editing ? "Saving, then reloading…" : "Reloading…"; render();
        try {
            await poll();
            if (server.state !== "up") throw new Error("The server is not answering right now. Try again in a moment.");
            await mount.beforeReload?.();
            try { if (server.build) sessionStorage.setItem(TRIED, server.build); } catch (_) { /* Convenience only. */ }
            location.reload();
        } catch (error) {
            const note = reloadNote = `Not reloaded. ${error.message || error}`;
            setTimeout(() => { if (reloadNote === note) { reloadNote = ""; render(); } }, 10000);
        }
        finally { reloading = false; render(); }
    }
    function reloadButton(mount) {
        const button = document.createElement("button"); button.type = "button"; button.textContent = "Reload";
        // A mouse click leaves the keyboard with the canvas.
        button.onmousedown = event => event.preventDefault();
        button.onclick = () => reload(mount);
        return button;
    }
    function drawToast(mount) {
        const build = newBuild();
        offered = build || offered;
        const show = Boolean(reloadNote || (build && build !== dismissed));
        // Never appear under a pointer that is drawing a box.
        if (mount.toast.hidden && show && pointerHeld) return;
        const text = reloadNote || `New version available: please reload.${mount.editing ? " Your work is saved first." : ""}`;
        if (mount.toastText.textContent !== text) mount.toastText.textContent = text;
        if (mount.toast.hidden === show) mount.toast.hidden = !show;
        for (const button of mount.toast.querySelectorAll("button")) button.disabled = reloading;
    }
    // Problems, most severe first; each is {level, label, detail}.
    function assess(local, editing) {
        const problems = [], keep = editing ? " Keep this tab open: unsaved edits stay in it." : "";
        if (!navigator.onLine) problems.push({ level: "risk", label: "This device is offline", detail: "Nothing reaches the server until the connection returns." + keep });
        else if (server.state === "down" && server.failures >= 2) problems.push(server.status === 503
            ? { level: "risk", label: "Server can't save right now", detail: "The server answers but its database is unavailable." + keep }
            : { level: "risk", label: "Server not answering", detail: `No answer for ${server.failures} checks in a row.` + keep });
        else if (server.state === "down") problems.push({ level: "checking", label: "Checking the server…", detail: "The last check got no answer; trying again." });
        const mine = local?.();
        if (mine?.unsavedSince) {
            const age = Date.now() - mine.unsavedSince;
            if (age >= UNSAVED_WARN_MS) problems.push({ level: age >= UNSAVED_RISK_MS ? "risk" : "warn", label: `Not saved for ${seconds(age)}`,
                detail: (mine.reason || "Changes on this image have not reached the server yet.") + keep });
        }
        const checks = server.state === "up" ? server.checks || {} : {};
        const named = { assist: "Assist tools unavailable", memory: "Server memory low", disk: "Server disk nearly full" };
        for (const [key, label] of Object.entries(named)) {
            if (checks[key] && checks[key].state !== "ok") problems.push({ level: "warn", label, detail: checks[key].detail || "" });
        }
        if (server.state === "up" && server.ms > SLOW_MS) problems.push({ level: "warn", label: `Server slow (${(server.ms / 1000).toFixed(1)} s)`, detail: "Saves and tools may lag." });
        if (newBuild()) problems.push({ level: "update", label: "New version available: please reload", detail: editing ? "Your work is saved first." : "" });
        return problems.sort((a, b) => RANK[b.level] - RANK[a.level]);
    }
    function render() {
        for (const mount of mounts) {
            if (!mount.root.isConnected) continue;
            drawToast(mount);
            const problems = assess(mount.local, mount.editing);
            const first = problems[0];
            const level = first ? first.level : server.state === "checking" ? "checking" : "ok";
            const label = first ? first.label + (problems.length > 1 ? ` (+${problems.length - 1})` : "") : level === "checking" ? "Checking the server…" : "Server healthy";
            const summary = problems.length ? problems.map(item => `${item.label}: ${item.detail}`).join("\n") : "The server is answering, its database and assistance tools are ready.";
            // Most ticks change nothing: leave the page, and a screen reader, alone.
            const drawn = `${level}\n${label}\n${summary}`;
            if (mount.drawn === drawn) continue;
            mount.drawn = drawn;
            mount.root.dataset.level = level;
            mount.text.textContent = label;
            mount.button.title = summary;
            mount.button.setAttribute("aria-label", `Server health: ${label}`);
            mount.details.replaceChildren(...(problems.length ? problems : [{ label: "Server healthy", detail: "The server is answering, and its database and assistance tools are ready." }]).map(item => {
                const row = document.createElement("p"), strong = document.createElement("strong");
                strong.textContent = item.label; row.append(strong, document.createTextNode(item.detail ? ` ${item.detail}` : ""));
                if (item.level === "update") row.append(" ", reloadButton(mount));
                return row;
            }));
        }
    }
    function mount(parent, { local = null, editing = false, before = null, beforeReload = null } = {}) {
        const root = document.createElement("div"), button = document.createElement("button"), dot = document.createElement("span"), text = document.createElement("span"), details = document.createElement("div");
        root.className = "hosted-health"; root.dataset.level = "checking";
        button.type = "button"; button.className = "hosted-health-button"; button.setAttribute("aria-expanded", "false");
        dot.className = "hosted-health-dot"; dot.setAttribute("aria-hidden", "true"); text.className = "hosted-health-label";
        details.className = "hosted-health-details"; details.hidden = true; details.setAttribute("role", "status");
        const toast = document.createElement("div"), toastText = document.createElement("span"), later = document.createElement("button");
        toast.className = "hosted-update"; toast.hidden = true; toast.setAttribute("role", "status");
        later.type = "button"; later.textContent = "Later"; later.onmousedown = event => event.preventDefault();
        later.onclick = () => { dismissed = server.build || offered || dismissed; reloadNote = ""; render(); };
        button.append(dot, text); root.append(button, toast, details);
        button.onclick = () => { details.hidden = !details.hidden; button.setAttribute("aria-expanded", String(!details.hidden)); };
        parent.insertBefore(root, before);
        const mounted = { root, button, text, details, toast, toastText, local, editing, beforeReload };
        toast.append(toastText, reloadButton(mounted), later);
        mounts.push(mounted);
        // The reload worked: an older page this tab still holds may ask for its own.
        try { if (sessionStorage.getItem(TRIED) === window.TatorRelease?.build) sessionStorage.removeItem(TRIED); } catch (_) { /* Convenience only. */ }
        render();
        if (!timer && !inFlight) poll();
        if (!ticker) ticker = setInterval(render, 1000);
        return root;
    }
    window.addEventListener("online", poll);
    window.addEventListener("offline", render);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
    // A page restored by Back may be from before an update.
    window.addEventListener("pageshow", event => { if (event.persisted) poll(); });
    window.addEventListener("pointerdown", () => { pointerHeld = true; }, true);
    for (const type of ["pointerup", "pointercancel"]) window.addEventListener(type, () => { pointerHeld = false; }, true);
    window.TatorHostedHealth = { mount };
})();
