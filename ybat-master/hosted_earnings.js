/* Earnings toast for paid annotators. When images are handed in, a slot-machine
   counter in the top right rolls up to what the person's handed-in boxes are
   worth since the administrator's last reset, then lands with a cash-register
   "ka-ching", a buzz and a shower of coins. A small wallet chip keeps the total
   in view. Nothing here changes any work: it only reads the server's figure. */
(() => {
    "use strict";
    const STORE = "tator.earnings.v1", MUTED = "tator.earnings.muted";
    const PENDING_MS = 120000, STREAK_GAP_MS = 10 * 60 * 1000, HOLD_MS = 5200, LINE = 1.15;
    let current = null, chip = null, fetching = null, again = false;
    let toast = null, hideTimer = 0, chain = Promise.resolve();
    let audio = null, master = null, noise = null;

    const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
    const el = (tag, cls, text) => { const node = document.createElement(tag); if (cls) node.className = cls; if (text != null) node.textContent = text; return node; };
    const boxesText = (info) => `${count(info.boxes, "box", "boxes")}${info.bonus_boxes ? ` + ${Number(info.bonus_boxes).toLocaleString(undefined, { maximumFractionDigits: 1 })} bonus` : ""}`;
    const count = (n, one, many = `${one}s`) => `${Number(n || 0).toLocaleString()} ${n === 1 ? one : many}`;
    function saved() { try { return JSON.parse(sessionStorage.getItem(STORE)) || {}; } catch (_) { return {}; } }
    function remember(patch) { try { sessionStorage.setItem(STORE, JSON.stringify({ ...saved(), ...patch })); } catch (_) { /* Private mode: no replay. */ } }
    function muted() { try { return localStorage.getItem(MUTED) === "1"; } catch (_) { return false; } }

    function formatter(currency, { digits = 1, min = 2, max = 2 } = {}) {
        const base = { style: "currency", currency, numberingSystem: "latn", minimumFractionDigits: min, maximumFractionDigits: max, minimumIntegerDigits: digits };
        for (const options of [{ ...base, currencyDisplay: "narrowSymbol" }, base, { ...base, currency: "EUR" }]) {
            try { return new Intl.NumberFormat(undefined, options); } catch (_) { /* Try the next. */ }
        }
        return new Intl.NumberFormat(undefined, { minimumFractionDigits: min, maximumFractionDigits: max });
    }
    const money = (value, currency, digits = 1) => formatter(currency, { digits }).format(value);
    const whole = (value, currency) => formatter(currency, { min: 0, max: 0 }).format(value);
    const rate = (value, currency) => formatter(currency, { max: 6 }).format(value);
    const symbol = (currency) => formatter(currency).formatToParts(1).find(part => part.type === "currency")?.value || "¤";
    const integerDigits = (value) => Math.max(1, String(Math.floor(Math.abs(Math.round(value * 100) / 100))).length);

    // ---- Sound: synthesised, so no audio files are fetched. ----
    function context() {
        if (!audio) {
            const Context = window.AudioContext || window.webkitAudioContext;
            if (!Context) return null;
            audio = new Context();
            const compressor = audio.createDynamicsCompressor();
            master = audio.createGain(); master.gain.value = 0.55;
            master.connect(compressor).connect(audio.destination);
            noise = audio.createBuffer(1, audio.sampleRate, audio.sampleRate);
            const data = noise.getChannelData(0);
            for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
        }
        if (audio.state === "suspended") audio.resume().catch(() => {});
        return audio;
    }
    // Browsers allow sound only after the person has interacted with the page.
    const unlock = () => { if (current && !muted()) context(); };
    addEventListener("pointerdown", unlock, true); addEventListener("keydown", unlock, true);

    function sounds() {
        if (muted()) return null;
        const ctx = context();
        if (!ctx || ctx.state !== "running") return null;
        const envelope = (gain, t, peak, attack, duration) => {
            gain.gain.setValueAtTime(0.0001, t);
            gain.gain.exponentialRampToValueAtTime(peak, t + attack);
            gain.gain.exponentialRampToValueAtTime(0.0001, t + duration);
        };
        const tone = (t, freq, duration, peak, { type = "sine", to = null, attack = 0.003 } = {}) => {
            const osc = ctx.createOscillator(), gain = ctx.createGain();
            osc.type = type; osc.frequency.setValueAtTime(freq, t);
            if (to) osc.frequency.exponentialRampToValueAtTime(to, t + duration);
            envelope(gain, t, peak, attack, duration);
            osc.connect(gain).connect(master); osc.start(t); osc.stop(t + duration + 0.05);
        };
        const hiss = (t, duration, peak, { type = "bandpass", freq = 2000, q = 1, attack = 0.002 } = {}) => {
            const source = ctx.createBufferSource(), filter = ctx.createBiquadFilter(), gain = ctx.createGain();
            source.buffer = noise; source.loop = true;
            filter.type = type; filter.frequency.value = freq; filter.Q.value = q;
            envelope(gain, t, peak, attack, duration);
            source.connect(filter).connect(gain).connect(master); source.start(t, Math.random() * 0.5); source.stop(t + duration + 0.05);
        };
        const bell = (t, freq, peak = 1) => {
            for (const [ratio, gain, decay] of [[1, 0.3, 1.5], [1.004, 0.12, 1.3], [2, 0.09, 0.9], [2.76, 0.14, 1.0], [4.07, 0.06, 0.5], [5.4, 0.035, 0.3]])
                tone(t, freq * ratio, decay, gain * peak, { attack: 0.002 });
        };
        const coins = (t, span, n, peak = 1) => {
            for (let i = 0; i < n; i++) {
                const at = t + Math.random() * span, freq = 2600 + Math.random() * 4600, duration = 0.05 + Math.random() * 0.14, gain = (0.025 + Math.random() * 0.05) * peak;
                tone(at, freq, duration, gain); tone(at, freq * 1.48, duration * 0.7, gain * 0.5);
            }
        };
        const now = () => ctx.currentTime + 0.01;
        return {
            // Reels rattling: ticks that slow down as the reels settle.
            spin(seconds) {
                let t = now(); const end = t + seconds;
                for (let gap = 0.04; t < end; t += gap, gap = Math.min(0.12, gap * 1.07)) {
                    hiss(t, 0.018, 0.1, { freq: 3400, q: 5 }); tone(t, 1900, 0.02, 0.02, { type: "square" });
                }
            },
            clunk() { const t = now(); tone(t, 170, 0.13, 0.32, { to: 55 }); hiss(t, 0.05, 0.22, { type: "lowpass", freq: 900, q: 0.7 }); },
            // The drawer slams, the bell rings twice and coins crash into the till.
            kaching(lift = 1) {
                const t = now();
                hiss(t, 0.09, 0.5, { freq: 1300, q: 0.9 }); tone(t, 95, 0.17, 0.5, { to: 48 });
                hiss(t + 0.03, 0.07, 0.25, { type: "highpass", freq: 4200 });
                bell(t + 0.07, 1568 * lift); bell(t + 0.2, 2093 * lift, 0.9);
                hiss(t + 0.1, 0.65, 0.09, { type: "highpass", freq: 6000, attack: 0.01 });
                coins(t + 0.1, 0.55, 22);
            },
            jackpot() {
                const t = now() + 0.55;
                [1047, 1319, 1568, 2093, 2637, 3136].forEach((freq, i) => tone(t + i * 0.075, freq, 0.2, 0.07, { type: "square" }));
                for (const freq of [2093, 2637, 3136]) bell(t + 0.5, freq, 0.7);
                coins(t + 0.45, 1.8, 60, 0.9);
            },
            clink() { const t = now(); tone(t, 3600, 0.08, 0.05); tone(t + 0.04, 5200, 0.07, 0.035); },
        };
    }
    function buzz(pattern) { try { if (!muted()) navigator.vibrate?.(pattern); } catch (_) { /* Not supported. */ } }

    // ---- Coins and sparkles ----
    function layer() {
        let fx = document.getElementById("tatorEarningsFx");
        if (!fx) { fx = el("div"); fx.id = "tatorEarningsFx"; fx.setAttribute("aria-hidden", "true"); document.body.append(fx); }
        return fx;
    }
    function fling(node, frames, duration, delay = 0) {
        layer().append(node);
        const animation = node.animate(frames, { duration, delay, easing: "linear", fill: "both" });
        animation.finished.then(() => node.remove(), () => node.remove());
    }
    function coin(sign) { const node = el("i", "te-coin"); node.append(el("b", null, sign)); return node; }
    // A ballistic path: launched at (x, y) with velocity (vx, vy) px/s under gravity g.
    function arc(x, y, vx, vy, g, seconds, size, flips) {
        const frames = [];
        for (let s = 0; s <= 18; s++) {
            const t = seconds * s / 18;
            frames.push({ transform: `translate(${x + vx * t}px,${y + vy * t + 0.5 * g * t * t}px) scale(${size}) rotateY(${flips * 360 * s / 18}deg)`, opacity: s > 13 ? (18 - s) / 5 : 1 });
        }
        return frames;
    }
    function burst(x, y, sign, n = 16) {
        for (let i = 0; i < n; i++) {
            const angle = -Math.PI / 2 + (Math.random() - 0.5) * Math.PI * 0.95, speed = 360 + Math.random() * 460, seconds = 1.05 + Math.random() * 0.6;
            fling(coin(sign), arc(x, y, Math.cos(angle) * speed, Math.sin(angle) * speed, 1500, seconds, 0.65 + Math.random() * 0.55, 2 + Math.random() * 4), seconds * 1000, Math.random() * 110);
        }
        for (let i = 0; i < 12; i++) {
            const spark = el("i", "te-spark"), angle = Math.random() * Math.PI * 2, reach = 40 + Math.random() * 90;
            fling(spark, [{ transform: `translate(${x}px,${y}px) scale(.2) rotate(0deg)`, opacity: 1 },
                { transform: `translate(${x + Math.cos(angle) * reach}px,${y + Math.sin(angle) * reach}px) scale(${0.8 + Math.random()}) rotate(${90 + Math.random() * 180}deg)`, opacity: 0 }],
            500 + Math.random() * 400, Math.random() * 80);
        }
    }
    function rain(sign, n = 44) {
        const width = innerWidth;
        for (let i = 0; i < n; i++) {
            const seconds = 1.5 + Math.random() * 0.9;
            fling(coin(sign), arc(width * (0.3 + Math.random() * 0.7), -40, (Math.random() - 0.5) * 160, 120 + Math.random() * 260, 900, seconds, 0.8 + Math.random() * 0.7, 3 + Math.random() * 5), seconds * 1000, Math.random() * 1100);
        }
    }
    // A few coins fly from the toast into the wallet chip, which then counts up.
    function collect(from, sign, done) {
        const target = chip?.isConnected ? chip.getBoundingClientRect() : null;
        if (!target?.width || reduced()) { done(); return; }
        const x1 = target.left + target.width / 2, y1 = target.top + target.height / 2;
        for (let i = 0; i < 6; i++) {
            const frames = [], cx = (from.x + x1) / 2 + 80, cy = Math.min(from.y, y1) - 60;
            for (let s = 0; s <= 14; s++) {
                const t = s / 14, u = 1 - t, x = u * u * from.x + 2 * u * t * cx + t * t * x1, y = u * u * from.y + 2 * u * t * cy + t * t * y1;
                frames.push({ transform: `translate(${x}px,${y}px) scale(${0.9 - 0.4 * t}) rotateY(${t * 540}deg)`, opacity: t > 0.9 ? 0 : 1 });
            }
            fling(coin(sign), frames, 650, 200 + i * 70);
        }
        setTimeout(done, 200 + 5 * 70 + 650);
    }

    // ---- The toast ----
    const SPEAKER = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9h4l5-4v14l-5-4H4z" fill="currentColor"/><path d="M16 8.5a5 5 0 0 1 0 7M18.5 6a8.5 8.5 0 0 1 0 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
    const SILENT = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9h4l5-4v14l-5-4H4z" fill="currentColor"/><path d="M16.5 9.5l5 5m0-5l-5 5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
    function drawMute(button) {
        const off = muted();
        button.innerHTML = off ? SILENT : SPEAKER;
        button.setAttribute("aria-label", off ? "Turn sound and vibration on" : "Turn sound and vibration off");
        button.title = button.getAttribute("aria-label");
    }
    function ensureToast() {
        if (toast?.isConnected) return toast;
        let dock = document.getElementById("tatorEarningsDock");
        if (!dock) { dock = el("div"); dock.id = "tatorEarningsDock"; document.body.append(dock); }
        toast = el("div", "te-toast");
        toast.innerHTML = '<div class="te-lights" aria-hidden="true">' + "<i></i>".repeat(16) + '</div>'
            + '<div class="te-head"><span class="te-title">Earned</span><span class="te-streak" hidden></span><button type="button" class="te-mute"></button></div>'
            + '<div class="te-window" aria-hidden="true"><div class="te-reels"></div><div class="te-payline"></div></div>'
            + '<div class="te-jackpot" aria-hidden="true" hidden></div>'
            + '<div class="te-foot"><span class="te-delta"></span><span class="te-note"></span></div><span class="te-sr" aria-live="polite"></span>';
        const mute = toast.querySelector(".te-mute");
        drawMute(mute);
        mute.onclick = (event) => {
            // Focus left on a button would take the canvas's Space and Enter keys.
            event.stopPropagation(); mute.blur();
            try { localStorage.setItem(MUTED, muted() ? "0" : "1"); } catch (_) { /* Kept for this page only. */ }
            drawMute(mute);
            if (!muted()) sounds()?.clink();
        };
        toast.onclick = () => hide(0);
        toast.onpointerenter = () => clearTimeout(hideTimer);
        toast.onpointerleave = () => { if (!toast.classList.contains("te-spinning")) hide(1600); };
        dock.append(toast);
        return toast;
    }
    function hide(after) {
        clearTimeout(hideTimer);
        hideTimer = setTimeout(() => {
            const leaving = toast; if (!leaving) return;
            leaving.classList.add("te-out");
            setTimeout(() => { if (leaving.classList.contains("te-out")) { leaving.remove(); if (toast === leaving) toast = null; } }, 450);
        }, after);
    }
    function buildReels(box, fromText, toText) {
        box.replaceChildren();
        const aligned = fromText.length === toText.length, reels = [];
        [...toText].forEach((character, i) => {
            if (!/\d/.test(character)) { box.append(el("span", "te-sym", character)); return; }
            const reel = el("span", "te-reel"), strip = el("span", "te-strip");
            reel.append(strip); box.append(reel);
            reels.push({ reel, strip, start: aligned && /\d/.test(fromText[i]) ? Number(fromText[i]) : 0, end: Number(character) });
        });
        return reels;
    }
    // Every reel spins; they stop one after another from the left, like a slot
    // machine, each landing on its digit of the new total with a small bounce.
    function spinReels(reels, onStop) {
        const still = reduced();
        return Promise.all(reels.map((r, k) => {
            const steps = still ? 0 : (r.end - r.start + 10) % 10 + 10 * (1 + Math.ceil(k / 2)), first = still ? r.end : r.start;
            r.strip.replaceChildren(...Array.from({ length: steps + 1 }, (_, j) => el("span", "te-digit", String((first + j) % 10))));
            if (still) return Promise.resolve();
            const duration = 700 + k * 190;
            r.strip.animate([{ filter: "blur(0)" }, { filter: "blur(1.8px)", offset: 0.12 }, { filter: "blur(1.4px)", offset: 0.7 }, { filter: "blur(0)" }], { duration, fill: "forwards" });
            const travel = r.strip.animate([{ transform: "translateY(0)" }, { transform: `translateY(${-steps * LINE}em)` }],
                { duration, easing: "cubic-bezier(.17,.67,.3,1.12)", fill: "forwards" });
            return travel.finished.then(() => {
                onStop(k);
                r.reel.animate([{ transform: "translateY(0)" }, { transform: "translateY(.07em)" }, { transform: "translateY(0)" }], { duration: 160 });
            }, () => {});
        }));
    }
    function milestone(from, to) {
        let best = null;
        for (let power = 1; power <= to; power *= 10)
            for (const k of [1, 2, 5]) if (k * power > from && k * power <= to) best = k * power;
        return best;
    }
    async function play(from, to, info) {
        const t = ensureToast(), currency = info.currency, sign = symbol(currency);
        clearTimeout(hideTimer);
        t.classList.remove("te-out", "te-win", "te-jackpot-on");
        if (!t.classList.contains("te-shown")) { void t.offsetWidth; t.classList.add("te-shown"); }
        const digits = integerDigits(to), toText = money(to, currency, digits), fromText = money(from, currency, digits);
        const streak = t.querySelector(".te-streak"), note = t.querySelector(".te-note"), delta = t.querySelector(".te-delta");
        const boost = info.replay ? 0 : window.TatorHostedJackpot?.boost() || 0;
        streak.hidden = !(info.streak > 1 || boost); streak.textContent = [boost && `Boxes ×${boost}`, info.streak > 1 && `Streak ×${info.streak}`].filter(Boolean).join(" · ");
        delta.textContent = ""; delta.classList.remove("te-pop");
        note.textContent = `${boxesText(info)} · ${count(info.images, "image")}`;
        t.querySelector(".te-sr").textContent = "";
        const reels = buildReels(t.querySelector(".te-reels"), fromText, toText);
        const jackpot = info.replay ? null : milestone(from, to);
        const sound = sounds(), still = reduced();
        t.classList.add("te-spinning");
        const spinSeconds = still ? 0 : (700 + Math.max(0, reels.length - 1) * 190) / 1000;
        if (spinSeconds) sound?.spin(spinSeconds);
        const stops = reels.map((_, k) => 700 + k * 190);
        if (!still) buzz(stops.flatMap((at, k) => [k ? 12 : 0, at - (k ? stops[k - 1] + 12 : 0)]).concat([14]));
        await spinReels(reels, () => sound?.clunk());
        t.classList.remove("te-spinning"); void t.offsetWidth; t.classList.add("te-win");
        sound?.kaching(info.replay ? 0.8 : 2 ** (Math.min(Math.max(info.streak - 1, 0), 7) / 12));
        buzz(jackpot ? [60, 40, 60, 40, 60, 80, 400] : [35, 45, 35, 60, 160]);
        if (to > from && !info.replay) { delta.textContent = `+${money(to - from, currency)}`; void delta.offsetWidth; delta.classList.add("te-pop"); }
        t.querySelector(".te-sr").textContent = `${info.replay ? "Earned so far" : "Handed in"}: ${money(to, currency)} for ${boxesText(info)}.`;
        const box = t.querySelector(".te-window").getBoundingClientRect(), centre = { x: box.left + box.width / 2, y: box.top + box.height / 2 };
        if (!still) burst(centre.x, centre.y, sign, info.replay ? 10 : 18);
        if (jackpot) {
            const banner = t.querySelector(".te-jackpot");
            banner.hidden = false; banner.textContent = `${whole(jackpot, currency)} reached!`;
            t.classList.add("te-jackpot-on"); sound?.jackpot();
            if (!still) rain(sign);
        } else t.querySelector(".te-jackpot").hidden = true;
        collect(centre, sign, () => { drawChip(to); chip?.classList.remove("te-chip-bump"); void chip?.offsetWidth; chip?.classList.add("te-chip-bump"); if (chip?.isConnected) sound?.clink(); });
        if (!t.matches(":hover")) hide(HOLD_MS + (jackpot ? 2500 : 0));
    }
    function celebrate(from, to, info) {
        chain = chain.then(() => play(from, to, info)).catch(() => {});
        return chain;
    }

    // ---- Wallet chip and server figure ----
    function drawChip(value = current?.value) {
        if (!chip) return;
        chip.hidden = !current;
        if (!current) return;
        chip.querySelector(".te-chip-value").textContent = money(value, current.currency);
        const since = current.counted_since ? `since ${new Date(current.counted_since * 1000).toLocaleDateString()}` : "so far";
        chip.title = `Earned ${since}: ${boxesText(current)} in ${count(current.images, "handed-in image")}`
            + `${current.waiting ? ` (${current.waiting.toLocaleString()} waiting for review)` : ""}, at ${rate(current.rate, current.currency)} per box. Click to see it roll.`;
    }
    function settle(next) {
        if (!next?.rate) { current = null; drawChip(); return; }
        const memory = saved(), mine = memory.user === next.user_id;
        const before = mine && Number.isFinite(memory.value) ? memory.value : null;
        const pending = mine && memory.pending && Date.now() - memory.pending.at < PENDING_MS ? memory.pending : null;
        const celebrating = Boolean(pending);
        current = next;
        remember({ user: next.user_id, value: next.value, pending: null });
        if (celebrating) {
            let from = before;
            // An unchanged total means this hand-in added nothing; a lower one, that the count restarted.
            if (from === null || from > next.value) from = Math.max(0, next.value - pending.boxes * next.rate);
            if (from < next.value) {
                drawChip(before ?? from);
                celebrate(from, next.value, { ...next, streak: pending.streak || 1 });
                return;
            }
        }
        drawChip();
    }
    async function refresh() {
        if (fetching) { again = true; return fetching; }
        fetching = (async () => {
            try {
                const response = await fetch("/api/hosted/me/earnings", { credentials: "same-origin", cache: "no-store" });
                if (response.ok) settle(await response.json());
            } catch (_) { /* The total is a bonus; never interrupt work for it. */ }
        })();
        await fetching;
        fetching = null;
        if (again) { again = false; return refresh(); }
    }
    // The canvas calls this after the server accepted a hand-in. The pending
    // mark survives a page change, so the next page plays it if this one cannot.
    function submitted(boxes = 0) {
        const memory = saved(), now = Date.now(), streak = memory.streak && now - memory.streak.at < STREAK_GAP_MS ? memory.streak.count + 1 : 1;
        const pending = memory.pending && now - memory.pending.at < PENDING_MS ? memory.pending : { boxes: 0 };
        remember({ pending: { at: now, boxes: pending.boxes + (Number(boxes) || 0), streak }, streak: { count: streak, at: now } });
        window.TatorHostedJackpot?.submitted();
        return refresh();
    }
    // A wallet chip in `parent` (the annotation panel or the workspace header);
    // mount(null) removes it, for administrators and on sign-out.
    function mount(parent, { before = null } = {}) {
        chip?.remove(); chip = null;
        if (!parent) { current = null; return; }
        chip = el("button", "te-chip"); chip.type = "button"; chip.hidden = true;
        chip.append(el("i", "te-chip-coin"), el("span", "te-chip-value"));
        chip.onclick = () => { chip.blur(); if (current) celebrate(0, current.value, { ...current, replay: true, streak: 1 }); };
        parent.insertBefore(chip, before && before.parentNode === parent ? before : null);
        refresh();
    }
    // The jackpot game (hosted_jackpot.js) uses the same sounds and coins.
    const effects = { reduced, muted, sounds, buzz, burst, rain, unlock: () => { if (!muted()) context(); } };
    window.TatorHostedEarnings = { mount, submitted, refresh, effects };
})();
