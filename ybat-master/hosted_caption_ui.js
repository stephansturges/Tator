/* Administrator caption runs use the same prompt pipeline on a frozen dataset. */
(() => {
    "use strict";
    const canvas = window.TatorHosted;
    if (!canvas || window.TatorHostedBoot?.user.role !== "admin") return;
    const app = {
        get datasetId() { return canvas.datasetId; },
        get session() { return canvas.session; },
        api(path, options = {}) { return canvas.api(`/api/hosted${path}`, options.body, options.method || "GET"); },
    };
    const node = (tag, text) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; return e; };
    const button = node("button", "Caption whole dataset…"); button.id = "hostedCaptionJobs"; button.type = "button"; button.className = "training-button secondary";
    document.getElementById("qwenCaptionBuildInstructionDataset")?.insertAdjacentElement("afterend", button);
    const dialog = node("dialog"), form = node("section"), history = node("section"), detail = node("section"), notice = node("p");
    dialog.id = "hostedCaptionDialog"; notice.setAttribute("role", "status");
    const close = node("button", "Close"); close.onclick = () => dialog.close();
    dialog.append(node("h2", "Dataset captions"), node("p", "Generate captions from confirmed images and their approved boxes. A pilot checks a sample before a larger run. Results stay as proposals until you choose to use them. Local dataset runs pause annotation assistance; manual editing stays available."), notice, form, history, detail, close);
    document.body.append(dialog);
    const exportButton = node("button", "Export confirmed captions for training");
    exportButton.type = "button";
    exportButton.onclick = () => canvas.leaveFor(`/?dataset=${encodeURIComponent(app.datasetId)}&tool=caption_export`).catch(error => { notice.textContent = error.message; });
    dialog.insertBefore(exportButton, close);
    let epoch = 0, datasetId = "", selected = null, timer = null, shown = null;
    const valid = (ticket) => ticket === epoch && dialog.open && app.datasetId === datasetId && app.session?.user.role === "admin";
    const api = (path, body) => app.api(path, body === undefined ? {} : {method: "POST", body});
    function action(parent, title, callback) {
        const ticket = epoch; const b = node("button", title); b.type = "button";
        b.onclick = async () => { if (!valid(ticket)) return; b.disabled = true; try { await callback(); } catch (e) { if (valid(ticket) && !e.stale) notice.textContent = e.message; } finally { b.disabled = false; } };
        parent.append(b); return b;
    }
    function field(parent, title, input) { const label = node("label", title); label.append(input); parent.append(label); return input; }
    // Pilot checks in plain words; the code name stays in the saved result.
    function checkText(check) {
        const hours = value => Number.isFinite(value) ? `${value < 1 ? value.toFixed(2) : value.toFixed(1)} h` : "unknown";
        return {
            health: "every sampled image was captioned within the failure and recovery limits",
            generated_sample: `${check.actual ?? 0} of the ${check.required ?? "required"} sample captions needed`,
            runtime_projection: `projected full run ${hours(check.projected_hours)} (limit ${hours(check.maximum_hours)})`,
            runtime_tail: "the slowest captions keep the full run within its time limit",
            prompt_budget: "prompt sizes were recorded for every caption",
            deterministic_recovery_confidence: "enough clean captions to be confident that fallback recoveries stay rare",
        }[check.name] || check.name.replaceAll("_", " ");
    }
    const restarted = ["control_restarted", "caption_control_stopped", "supervisor_closed"];
    const errorText = code => !code ? "" : restarted.includes(code) ? " The server restarted. Finished captions are kept; resume the run to continue." : ` Reason: ${code.replaceAll("_", " ")}.`;
    function textInput(value, type = "text") { const e = node("input"); e.type = type; e.value = value; return e; }
    async function refresh(ticket) {
        const rows = await api("/tools/caption-batches");
        if (!valid(ticket)) return;
        history.replaceChildren(node("h3", "Saved runs"));
        const jobs = rows.filter(row => row.request.dataset_id === datasetId);
        if (!jobs.length) history.append(node("p", "No caption runs for this dataset yet."));
        for (const job of jobs) {
            const row = node("div"); row.className = "hosted-analysis-job";
            row.append(node("span", `${job.request.pilot ? "Pilot" : "Caption run"} · ${job.status.replaceAll("_", " ")} · ${new Date(job.created_at * 1000).toLocaleString()}`));
            action(row, "Inspect", () => { shown = null; return show(job.job_id, ticket); }); history.append(row);
        }
    }
    // A failed check says nothing about the run, which goes on in the server: keep asking.
    const lost = "Connection lost; still checking…", temporary = error => !error.stale && (!error.status || error.status >= 500);
    function follow(id, ticket, delay = 1500) {
        clearTimeout(timer);
        timer = setTimeout(async () => {
            if (!valid(ticket) || selected !== id) return;
            if (document.hidden) { follow(id, ticket); return; }
            try { await show(id, ticket); if (notice.textContent === lost) notice.textContent = ""; }
            catch (e) {
                if (!valid(ticket) || selected !== id || e.stale) return;
                notice.textContent = temporary(e) ? lost : e.message;
                if (temporary(e)) follow(id, ticket, 5000);
            }
        }, delay);
    }
    async function show(id, ticket) {
        if (selected !== id) clearTimeout(timer);
        selected = id;
        const job = await api(`/tools/caption-batches/${id}`);
        if (!valid(ticket) || selected !== id) return;
        clearTimeout(timer);
        // The summary follows the run; the captions stay, with the pages the reader has loaded.
        if (shown?.id !== id || !shown.gallery.isConnected) {
            const summary = node("div"), gallery = node("div"); gallery.className = "hosted-caption-proposals";
            detail.replaceChildren(summary, gallery);
            shown = {id, summary, gallery, page: proposals(gallery, id, ticket), state: null, captions: null};
        }
        const stopped = ["completed", "failed", "cancelled", "interrupted", "waiting_for_admin"].includes(job.status);
        const state = JSON.stringify([job.status, job.result, job.error]), captions = `${job.result.processed}:${job.result.failed}:${stopped}`;
        if (shown.state !== state) { summarize(shown.summary, job, id, ticket, stopped); shown.state = state; }
        // The saved-runs list was drawn when the run started; show its final state.
        if (stopped && history.dataset.shownState !== `${id}:${job.status}`) { history.dataset.shownState = `${id}:${job.status}`; refresh(ticket).catch(() => {}); }
        if (!stopped) follow(id, ticket);
        const view = shown;
        if (view.captions !== captions) { await view.page(false, job.result.processed || 0); view.captions = captions; }
    }
    function summarize(detail, job, id, ticket, stopped) {
        detail.replaceChildren(node("h3", `Caption run · ${job.status.replaceAll("_", " ")}`));
        detail.append(node("p", `${job.result.processed || 0} of ${job.result.total_cases || 0} images processed. ${job.result.failed || 0} failed. Existing annotations have not been replaced.${errorText(job.error)}`));
        const certification = job.result.certification;
        if (certification) {
            detail.append(node("strong", certification.status === "certified" ? "Pilot passed its checks" : "Pilot has not passed all checks"));
            const list = node("ul");
            for (const check of certification.checks) list.append(node("li", `${check.passed ? "Passed" : "Needs attention"}: ${checkText(check)}`));
            detail.append(list);
            const sample = certification.checks.find(check => check.name === "generated_sample");
            if (sample && !sample.passed) detail.append(node("p", `A pilot needs at least ${sample.required} captioned images; this run captioned ${sample.actual}. Use a larger pilot sample, or, when the dataset has fewer confirmed images, “Run full dataset without a pilot…” under Prompt stages, retry settings and pilot limits. Results stay proposals either way.`));
            if (certification.status === "certified") action(detail, "Run this recipe on the full saved snapshot", async () => {
                const next = await api("/tools/caption-batches", {...job.request, operation_id: crypto.randomUUID(), sample_size: 0, pilot: null, certified_pilot_id: id});
                await refresh(ticket); await show(next.job_id, ticket);
            });
        }
        if (!stopped) action(detail, "Cancel run", async () => { await api(`/tools/caption-batches/${id}/cancel`, {operation_id: crypto.randomUUID()}); await show(id, ticket); });
        else if (job.status !== "completed") action(detail, "Resume retained work", async () => { await api(`/tools/caption-batches/${id}/resume`, {operation_id: crypto.randomUUID()}); shown = null; await show(id, ticket); });
    }
    function proposals(gallery, id, ticket) {
        const rows = [];
        let offset = 0;
        const moreButton = () => action(gallery, "Load more captions", () => page(true));
        async function page(more, processed = 0) {
            // Captions are listed in the order they were made: new ones only add to the end.
            if (!more && offset > 12) { if (processed > offset && !gallery.querySelector("button")) moreButton(); return; }
            const start = more ? offset : 0, result = await api(`/tools/caption-batches/${id}/captions?offset=${start}&limit=12`);
            if (!valid(ticket) || !gallery.isConnected || (!more && offset > 12)) return;
            gallery.querySelector("button")?.remove();
            for (const [index, item] of result.captions.entries()) {
                const old = rows[start + index], text = JSON.stringify(item);
                if (old?.text === text) continue;
                const card = node("article"), image = node("img"); image.decoding = "async"; image.onerror = () => { image.onerror = null; image.src = `/api/hosted/images/${encodeURIComponent(item.image_id)}/media`; }; image.src = `/api/hosted/images/${encodeURIComponent(item.image_id)}/thumbnail`; image.alt = item.row.image_name; image.loading = "lazy";
                const inspect = node("a", "Review on image"); inspect.href = `/annotate?image=${encodeURIComponent(item.image_id)}&caption_batch=${encodeURIComponent(id)}`;
                inspect.onclick = event => { event.preventDefault(); canvas.leaveFor(inspect.href).catch(error => { notice.textContent = error.message; }); };
                card.append(image, node("strong", item.row.image_name), node("p", item.caption || "No accepted caption for this attempt."), inspect);
                if (old) old.card.replaceWith(card); else gallery.append(card);
                rows[start + index] = {text, card};
            }
            offset = start + result.captions.length;
            if (offset < result.total) moreButton();
        }
        return page;
    }
    async function open(id) {
        clearTimeout(timer); const ticket = ++epoch; datasetId = app.datasetId; selected = null;
        notice.textContent = ""; form.replaceChildren(); history.replaceChildren(); detail.replaceChildren(); dialog.showModal();
        if (!datasetId) { notice.textContent = "Choose a dataset first."; return; }
        const catalog = await api(`/tools/catalog?dataset_id=${datasetId}`);
        if (!valid(ticket)) return;
        const defaults = catalog.caption_batch_defaults;
        if (!defaults) { notice.textContent = "The server has not enabled dataset caption runs."; return; }
        const provider = node("select"); provider.add(new Option("Local Qwen", "local_qwen"));
        if (catalog.paid_caption?.models.length) provider.add(new Option("OpenAI · metered calls", "openai"));
        field(form, "Caption provider", provider);
        const model = field(form, "Caption model", node("select")), paid = node("section"); form.append(paid);
        paid.append(node("p", "This runs the same caption stages through the configured provider. Each stage is billed; the server checks its spending limits before sending it. Local sampling settings do not apply."));
        const detailChoice = field(paid, "Image detail", node("select"));
        const effort = field(paid, "Reasoning effort", node("select"));
        for (const value of ["", "none", "minimal", "low", "medium", "high", "xhigh"]) effort.add(new Option(value || "Model default", value));
        const limit = field(paid, "Maximum output tokens per stage", textInput(2048, "number")); limit.min = "16";
        function modelChanged() {
            const chosen = catalog.paid_caption?.models.find(item => item.id === model.value);
            if (!chosen) return;
            const previous = detailChoice.value; detailChoice.replaceChildren(...chosen.image_details.map(value => new Option(value, value)));
            detailChoice.value = chosen.image_details.includes(previous) ? previous : chosen.image_details.includes("high") ? "high" : chosen.image_details[0];
            limit.max = String(chosen.max_output_tokens); if (Number(limit.value) > chosen.max_output_tokens) limit.value = chosen.max_output_tokens;
        }
        function providerChanged() {
            model.replaceChildren(); paid.hidden = provider.value !== "openai";
            if (paid.hidden) { model.add(new Option("Server default", "active")); for (const id of catalog.qwen?.allowed_model_ids || []) model.add(new Option(id, id)); }
            else for (const item of catalog.paid_caption.models) model.add(new Option(item.id, item.id));
            modelChanged();
        }
        provider.onchange = providerChanged; model.onchange = modelChanged; providerChanged();
        const prompt = node("textarea"); prompt.rows = 3; prompt.value = defaults.caption_request.user_prompt || ""; field(form, "Caption instructions", prompt);
        const count = field(form, "Pilot sample size", textInput(defaults.sample_size, "number")); count.min = "1";
        const advanced = node("details"); advanced.append(node("summary", "Prompt stages, retry settings and pilot limits")); form.append(advanced);
        advanced.append(node("p", "These are the server's exact caption-pipeline defaults. Edit only the options you want to change. The model and instructions above take precedence."));
        const recipes = {};
        for (const key of ["caption_request", "settings", "pilot"]) {
            const input = node("textarea"); input.rows = 8; input.value = JSON.stringify(defaults[key], null, 2); recipes[key] = field(advanced, key.replaceAll("_", " "), input);
        }
        async function start(pilot) {
            const settings = Object.fromEntries(Object.entries(recipes).map(([key, input]) => [key, JSON.parse(input.value)]));
            settings.caption_request.model_id = model.value; settings.caption_request.user_prompt = prompt.value;
            const providerFields = {provider: provider.value};
            if (provider.value === "openai") {
                if (!limit.reportValidity()) return;
                providerFields.provider_options = {model: model.value, detail: detailChoice.value, reasoning_effort: effort.value || null, max_output_tokens: Number(limit.value), service_tier: "standard"};
                for (const key of ["temperature", "top_p", "top_k", "presence_penalty"]) delete settings.caption_request[key];
                settings.caption_request.max_new_tokens = Number(limit.value);
                settings.caption_request.refinement_model_id = model.value; settings.caption_request.caption_fallback_model_id = model.value;
            }
            if (!pilot && !confirm("Run on all confirmed images without a passing pilot? Results remain proposals. Paid runs incur provider charges; local runs use server compute.")) return;
            await canvas.prepareDatasetCaptionRun();
            if (!valid(ticket)) return;
            const snapshot = await api(`/datasets/${datasetId}/snapshots`, {operation_id: crypto.randomUUID(), name: "Caption run"});
            if (!valid(ticket)) return;
            const job = await api("/tools/caption-batches", {dataset_id: datasetId, snapshot_id: snapshot.id || snapshot.snapshot_id,
                operation_id: crypto.randomUUID(), ...settings, ...providerFields, pilot: pilot ? settings.pilot : null, sample_size: pilot ? Number(count.value) : 0, sample_seed: defaults.sample_seed});
            if (!valid(ticket)) return;
            await refresh(ticket); await show(job.job_id, ticket);
        }
        action(form, "Run pilot", () => start(true));
        action(advanced, "Run full dataset without a pilot…", () => start(false));
        await refresh(ticket);
        if (id) { await show(id, ticket); if (valid(ticket)) detail.scrollIntoView({block: "start"}); }
    }
    function openDialog(id) { const ticket = epoch + 1; open(id).catch(e => { if (valid(ticket) && !e.stale) notice.textContent = e.message; }); }
    // A failed-job notice links straight to its run.
    window.addEventListener("load", async () => {
        const id = new URLSearchParams(location.search).get("caption_run"); if (!id) return;
        const began = Date.now();
        while (!window.TatorHostedCanvas?.ready()) { if (Date.now() - began > 30000) return; await new Promise(resolve => setTimeout(resolve, 100)); }
        openDialog(id);
    }, {once: true});
    button.onclick = () => openDialog();
    dialog.addEventListener("close", () => { ++epoch; clearTimeout(timer); });
    window.addEventListener("tator:hosted-session", () => { button.hidden = app.session?.user.role !== "admin"; if (button.hidden) { ++epoch; clearTimeout(timer); dialog.close(); form.replaceChildren(); history.replaceChildren(); detail.replaceChildren(); } });
    window.addEventListener("storage", event => { if (event.key === "tator.hosted.session-event") { ++epoch; clearTimeout(timer); dialog.close(); button.hidden = true; } });
})();
