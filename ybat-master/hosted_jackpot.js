/* Jackpot game for annotators. Every so many handed-in boxes earn a spin on this
   three-reel machine; a win makes boxes count more for some minutes. The server
   counts, draws and times everything: this file only asks and shows it. The card
   never takes the keyboard or blocks the image, and "Later" keeps the spin. */
(() => {
    "use strict";
    const SPINNING = "tator.jackpot.spin", LATER = "tator.jackpot.later", CELL = 84, TURNS = [14, 20, 28];
    let api = null, state = null, endsAt = 0, badge = null, banner = null, card = null, ticker = 0, opener = 0, busy = false, mounted = 0;

    const fx = () => window.TatorHostedEarnings?.effects;
    const el = (tag, cls, text) => { const node = document.createElement(tag); if (cls) node.className = cls; if (text != null) node.textContent = text; return node; };
    const number = (value) => Number(value).toLocaleString(undefined, { maximumFractionDigits: 2 });
    const minutes = (value) => `${number(value)} minute${value === 1 ? "" : "s"}`;
    const session = { get(key) { try { return JSON.parse(sessionStorage.getItem(key)); } catch (_) { return null; } },
        set(key, value) { try { value === null ? sessionStorage.removeItem(key) : sessionStorage.setItem(key, JSON.stringify(value)); } catch (_) { /* Kept for this page only. */ } } };
    const secondsLeft = () => Math.max(0, Math.ceil((endsAt - performance.now()) / 1000));
    const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;

    const DRAWINGS = {
        seven: '<path d="M9 9h30v8L27 40H16l12-22H18v4H9z" fill="#e8322b" stroke="#7d0f0b" stroke-width="2" stroke-linejoin="round"/><path d="M12 12h23" stroke="#ff9d8a" stroke-width="2" stroke-linecap="round"/>',
        coin: '<circle cx="24" cy="24" r="17" fill="#f5b921" stroke="#8d5d00" stroke-width="2"/><circle cx="24" cy="24" r="12" fill="none" stroke="#b37c05" stroke-width="2"/><path d="m24 15 2.7 5.7 6.3.8-4.6 4.3 1.2 6.2-5.6-3.1-5.6 3.1 1.2-6.2-4.6-4.3 6.3-.8z" fill="#8d5d00"/><path d="M12 17a14 14 0 0 1 9-6" fill="none" stroke="#fff3b8" stroke-width="2.5" stroke-linecap="round"/>',
        cherry: '<path d="M17 30C18 20 24 12 34 8c-2 8-2 14-1 21" fill="none" stroke="#3b7d2b" stroke-width="2.5" stroke-linecap="round"/><path d="M34 8c-7-3-13 0-15 5 7 2 12 0 15-5z" fill="#58a83f" stroke="#2e6420" stroke-width="1.5"/><circle cx="16" cy="33" r="8" fill="#d3203b" stroke="#770d1e" stroke-width="2"/><circle cx="33" cy="34" r="8" fill="#d3203b" stroke="#770d1e" stroke-width="2"/><path d="M12 31a4 4 0 0 1 3-3M29 32a4 4 0 0 1 3-3" stroke="#ff9fae" stroke-width="2" stroke-linecap="round" fill="none"/>',
        bell: '<path d="M24 8c8 0 11 6 11 14 0 7 2 9 5 12H8c3-3 5-5 5-12 0-8 3-14 11-14z" fill="#f3c332" stroke="#8a6200" stroke-width="2" stroke-linejoin="round"/><path d="M20 34a4 4 0 0 0 8 0" fill="#8a6200"/><circle cx="24" cy="7" r="2.5" fill="#8a6200"/><path d="M18 14c-2 3-2 7-2 10" fill="none" stroke="#fff2b0" stroke-width="2.5" stroke-linecap="round"/>',
        diamond: '<path d="M14 11h20l8 10-18 20L6 21z" fill="#49c6ee" stroke="#0b5d7d" stroke-width="2" stroke-linejoin="round"/><path d="M6 21h36M14 11l4 10 6 20 6-20 4-10M18 21l6-10 6 10" fill="none" stroke="#0b5d7d" stroke-width="1.5" stroke-linejoin="round"/><path d="m15 14 2 5" stroke="#dff7ff" stroke-width="2.5" stroke-linecap="round"/>',
        clover: '<path d="M25 25c2 6 3 11 8 15" fill="none" stroke="#2c6b22" stroke-width="3" stroke-linecap="round"/><g fill="#46ab3a" stroke="#22601a" stroke-width="1.8"><circle cx="17" cy="16" r="7.5"/><circle cx="31" cy="16" r="7.5"/><circle cx="17" cy="29" r="7.5"/><circle cx="31" cy="29" r="7.5"/></g><circle cx="24" cy="22.5" r="4" fill="#46ab3a"/><path d="M13 14a4 4 0 0 1 3-2M27 14a4 4 0 0 1 3-2" stroke="#b9f0a8" stroke-width="2" stroke-linecap="round" fill="none"/>',
    };
    const NAMES = Object.keys(DRAWINGS);
    function drawing(name) {
        const cell = el("span", "tj-cell"); cell.innerHTML = `<svg viewBox="0 0 48 48" aria-hidden="true">${DRAWINGS[name] || DRAWINGS.coin}</svg>`;
        return cell;
    }

    // ---- What the server says ----
    function accept(next) {
        const boosted = secondsLeft() > 0;
        state = next?.enabled || next?.boost ? next : null;
        endsAt = next?.boost ? performance.now() + next.boost.seconds * 1000 : 0;
        clearInterval(ticker); ticker = 0;
        if (secondsLeft() > 0) ticker = setInterval(tick, 500);
        draw();
        return boosted;
    }
    async function refresh() {
        const turn = mounted;
        try {
            const next = await api("/api/hosted/me/jackpot");
            if (turn !== mounted || busy) return;
            accept(next); offer();
        } catch (_) { /* The game is a bonus; never interrupt work for it. */ }
    }
    function tick() {
        if (secondsLeft() > 0) { draw(); return; }
        clearInterval(ticker); ticker = 0; draw(); refresh();
    }
    function draw() {
        if (!badge) return;
        const left = secondsLeft(), playable = state?.enabled && state.spins > 0;
        badge.hidden = !state?.enabled;
        if (state?.enabled) {
            badge.classList.toggle("tj-ready", playable);
            badge.style.setProperty("--tj-progress", `${playable ? 100 : Math.min(100, 100 * state.progress / state.spin_boxes)}%`);
            badge.querySelector("span").textContent = playable ? `Spin!${state.spins > 1 ? ` ×${state.spins}` : ""}` : `${state.progress.toLocaleString()} / ${state.spin_boxes.toLocaleString()}`;
            badge.title = `${playable ? "Click to play your spin." : `${(state.spin_boxes - state.progress).toLocaleString()} more handed-in boxes until the next spin.`} Each spin has a ${number(state.win_chance)}% chance: then every box you hand in during the next ${minutes(state.boost_minutes)} counts ×${number(state.multiplier)}.`;
        }
        if (left > 0 && !card?.classList.contains("tj-turning")) {
            if (!banner) { banner = el("div", "tj-banner"); banner.append(el("b"), el("span", null, "boxes"), el("time")); document.body.append(banner); }
            banner.querySelector("b").textContent = `×${number(state.boost.multiplier)}`;
            banner.querySelector("time").textContent = clock(left);
            banner.classList.toggle("tj-ending", left <= 30);
            banner.title = "Boxes you hand in now count more, until the time runs out.";
        } else if (banner && left <= 0) { banner.remove(); banner = null; }
    }

    // ---- The machine ----
    function offer(delay = 0) {
        clearTimeout(opener);
        if (!state?.enabled) { close(); return; }
        if (card) {
            // Earned while the last result is still shown: offer it on the same card.
            if (!busy && state.spins > 0 && (card.querySelector(".tj-spin").hidden || card.querySelector(".tj-spin").disabled)) { clearTimeout(card.closing); ready(); }
            return;
        }
        const pending = session.get(SPINNING);
        if (pending?.user === state.user_id) { open(); play(pending.id); return; }
        const later = session.get(LATER);
        if (state.spins > (later?.user === state.user_id ? later.spins : 0)) opener = setTimeout(open, delay);
    }
    function close(keep = false) {
        if (!card || busy) return;
        if (keep && state) session.set(LATER, { user: state.user_id, spins: state.spins });
        const leaving = card; card = null;
        clearTimeout(leaving.closing);
        leaving.classList.add("tj-out"); setTimeout(() => leaving.remove(), 260);
        draw();
    }
    function open() {
        if (card || !badge || !state?.enabled) return;
        card = el("section", "tj-card"); card.setAttribute("aria-label", "Jackpot spin");
        card.append(el("div", "tj-lights"), el("h2", null, "Jackpot"), el("div", "tj-window"), el("p", "tj-text"), el("div", "tj-buttons"));
        card.querySelector(".tj-lights").append(...Array.from({ length: 18 }, () => el("i")));
        card.querySelector(".tj-text").setAttribute("role", "status");
        for (let i = 0; i < 3; i++) {
            const reel = el("div", "tj-reel"), strip = el("div", "tj-strip");
            strip.append(drawing(["seven", "coin", "diamond"][i])); reel.append(strip); card.querySelector(".tj-window").append(reel);
        }
        const spin = el("button", "tj-spin", "Spin"), later = el("button", "tj-later", "Later");
        spin.type = later.type = "button";
        // Focus left on a button would take the canvas's Space and Enter keys.
        spin.onclick = () => { spin.blur(); fx()?.unlock(); play(spinId()); };
        later.onclick = () => { later.blur(); close(true); };
        card.querySelector(".tj-buttons").append(spin, later);
        document.body.append(card);
        ready();
    }
    // A spin whose answer was lost keeps its id, so its result is shown, not a new one played.
    function spinId() {
        const pending = session.get(SPINNING);
        return pending && pending.user === state?.user_id ? pending.id : crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;
    }
    function ready() {
        if (!card || !state) return;
        const playable = state.spins > 0, spin = card.querySelector(".tj-spin");
        spin.hidden = !playable; spin.disabled = false;
        spin.textContent = state.spins > 1 ? `Spin (${state.spins} left)` : "Spin";
        card.querySelector(".tj-later").textContent = playable ? "Later" : "Close";
        if (!card.classList.contains("tj-won") && !card.classList.contains("tj-lost"))
            card.querySelector(".tj-text").textContent = playable
                ? `${number(state.win_chance)}% chance: three of a kind makes every box count ×${number(state.multiplier)} for ${minutes(state.boost_minutes)}.`
                : `${(state.spin_boxes - state.progress).toLocaleString()} more boxes until your next spin. ${number(state.win_chance)}% chance to win ×${number(state.multiplier)} for ${minutes(state.boost_minutes)}.`;
    }
    async function turn(symbols) {
        const reels = [...card.querySelectorAll(".tj-reel")], sound = fx()?.sounds();
        if (fx()?.reduced()) { reels.forEach((reel, i) => reel.firstChild.replaceChildren(drawing(symbols[i]))); return; }
        sound?.spin((1500 + 2 * 750) / 1000);
        await Promise.all(reels.map(async (reel, i) => {
            const strip = reel.firstChild, first = strip.lastChild, offset = Math.floor(Math.random() * NAMES.length);
            strip.replaceChildren(first, ...Array.from({ length: TURNS[i] - 1 }, (_, k) => drawing(NAMES[(k + offset) % NAMES.length])), drawing(symbols[i]));
            const travel = strip.animate([{ transform: "translateY(0)" }, { transform: `translateY(${-TURNS[i] * CELL}px)` }],
                { duration: 1500 + i * 750, easing: "cubic-bezier(.15,.55,.25,1.04)", fill: "forwards" });
            await travel.finished.catch(() => {});
            strip.replaceChildren(drawing(symbols[i])); travel.cancel(); sound?.clunk(); fx()?.buzz(18);
        }));
    }
    async function play(id) {
        if (busy || !card || !state) return;
        busy = true;
        const turnId = mounted;
        const spin = card.querySelector(".tj-spin"), later = card.querySelector(".tj-later"), text = card.querySelector(".tj-text");
        clearTimeout(card.closing); spin.disabled = later.disabled = true;
        card.classList.remove("tj-won", "tj-lost"); card.classList.add("tj-turning"); text.textContent = "Good luck!";
        // The same id asked again after a lost answer shows the same result.
        session.set(SPINNING, { user: state.user_id, id });
        let answer;
        try { answer = await api("/api/hosted/me/jackpot/spin", { operation_id: id }); }
        catch (error) {
            if (turnId !== mounted) return;
            const refused = error.status >= 400 && error.status < 500;
            if (refused) session.set(SPINNING, null);
            busy = false; later.disabled = false; card.classList.remove("tj-turning");
            if (error.stale) { close(); return; }
            text.textContent = refused ? error.message : "The server did not answer. Your spin is safe: try again.";
            spin.disabled = refused;
            if (refused) refresh();
            return;
        }
        if (turnId !== mounted) return;
        const { result } = answer;
        accept(answer); spin.disabled = true;
        try { await turn(result.symbols); } catch (_) { /* The result counts without its animation. */ }
        if (turnId !== mounted) return;
        session.set(SPINNING, null); session.set(LATER, null);
        busy = false; later.disabled = false;
        if (!card) return;
        card.classList.remove("tj-turning"); card.classList.add(result.won ? "tj-won" : "tj-lost");
        if (result.won) {
            text.textContent = result.extended ? `Jackpot! ${minutes(result.minutes)} more at ×${number(result.multiplier)}.` : `Jackpot! Every box you hand in counts ×${number(result.multiplier)} for ${minutes(result.minutes)}.`;
            const box = card.querySelector(".tj-window").getBoundingClientRect(), effects = fx(), sound = effects?.sounds();
            sound?.kaching(1.2); sound?.jackpot(); effects?.buzz([60, 40, 60, 40, 60, 80, 400]);
            if (effects && !effects.reduced()) { effects.burst(box.left + box.width / 2, box.top + box.height / 2, "★", 40); effects.rain("★", 110); setTimeout(() => effects.rain("★", 70), 900); }
        } else text.textContent = `No three of a kind this time. ${!state ? "" : state.spins ? "You have another spin." : `Next spin in ${(state.spin_boxes - state.progress).toLocaleString()} boxes.`}`;
        ready(); draw(); refresh(); // A hand-in during the spin is not in its answer.
        if (!state?.spins) card.closing = setTimeout(close, result.won ? 6500 : 3200);
    }

    // The canvas and the queue note call this (through the earnings toast) after
    // the server accepted a hand-in; the card waits for that toast to land.
    async function submitted() {
        if (!api) return;
        const turn = mounted;
        try { const next = await api("/api/hosted/me/jackpot"); if (turn !== mounted || busy) return; accept(next); offer(fx()?.reduced() ? 0 : 2200); }
        catch (_) { /* Shown with the next hand-in or page. */ }
    }
    // mount(null) removes everything, for administrators and on sign-out.
    function mount(parent, { api: call = null, before = null } = {}) {
        mounted++; clearInterval(ticker); clearTimeout(opener); ticker = 0; busy = false;
        for (const node of [badge, banner, card]) node?.remove();
        badge = banner = card = state = null; endsAt = 0; api = parent ? call : null;
        if (!api) return;
        badge = el("button", "tj-badge"); badge.type = "button"; badge.hidden = true; badge.append(el("i"), el("span"));
        badge.onclick = () => { badge.blur(); fx()?.unlock(); if (card) close(true); else open(); };
        parent.insertBefore(badge, before && before.parentNode === parent ? before : null);
        refresh();
    }
    document.addEventListener("visibilitychange", () => { if (!document.hidden && api && !busy) refresh(); });
    window.TatorHostedJackpot = { mount, submitted, boost: () => secondsLeft() > 0 ? state?.boost?.multiplier || 0 : 0 };
})();
