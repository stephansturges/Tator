/* Dataset model settings and private tool status; shared by workspace and canvas. */
(() => {
    "use strict";
    const node = (tag, text) => { const element = document.createElement(tag); if (text !== undefined) element.textContent = text; return element; };
    let dialog, title, content, notice, button, stateLabel, epoch = 0, pendingPoll = false;
    // A model to propose when the dialog is opened for it, e.g. a just-installed trained detector.
    let proposed = {};
    const IGNORE_LABEL = "__ignore__";
    const canvas = () => window.TatorHosted;
    const dashboard = () => window.TatorHostedDashboard;
    const datasetId = () => canvas()?.datasetId || dashboard()?.datasetId;
    const user = () => window.TatorHostedBoot?.user || dashboard()?.session?.user;
    function api(path, body) {
        if (canvas()) return canvas().api(`/api/hosted${path}`, body);
        return dashboard().api(path, body === undefined ? {} : { method: "POST", body });
    }
    function errorText(error) { notice.textContent = error.message; notice.hidden = false; }
    function action(parent, label, callback) {
        const control = node("button", label); control.type = "button";
        const current = epoch, id = datasetId(), session = dashboard()?.session;
        const valid = () => current === epoch && id === datasetId() && session === dashboard()?.session && dialog.open && control.isConnected;
        control.onclick = async () => {
            if (!valid() || control.disabled) return;
            control.disabled = true; notice.hidden = true;
            try { await callback(valid); }
            catch (error) { if (valid() && !error.stale) errorText(error); }
            finally { control.disabled = false; }
        };
        parent.append(control); return control;
    }
    function section(title, explanation) {
        const result = node("section"); result.append(node("h3", title), node("p", explanation)); content.append(result); return result;
    }
    function choices(parent, label, models, selected, none = "Choose a model") {
        const wrap = node("label", label), select = node("select");
        select.setAttribute("aria-label", label);
        const empty = node("option", none); empty.value = ""; select.append(empty);
        for (const model of models) { const option = node("option", model.model_id); option.value = model.model_id; select.append(option); }
        select.value = selected || ""; wrap.append(select); parent.append(wrap); return select;
    }
    async function render() {
        const generation = ++epoch, id = datasetId();
        content.replaceChildren(); notice.hidden = true;
        if (!id) { content.append(node("p", "Choose a dataset first.")); return; }
        try {
            const [catalog, dataset] = await Promise.all([api(`/tools/catalog?dataset_id=${encodeURIComponent(id)}`), api(`/datasets/${encodeURIComponent(id)}`)]);
            if (generation !== epoch || datasetId() !== id || !dialog.open) return;
            title.textContent = `Tools & models · ${dataset.name}`;
            for (const [modelId, reason] of Object.entries(catalog.unavailable_models || {})) {
                const problem = node("p", `${modelId} is installed but cannot be used. ${reason}`); problem.setAttribute("role", "alert"); content.append(problem);
            }
            const sam = section("Your segmentation model", "Installed SAM1 and SAM3 models are available in every dataset. Your choice and image cache follow your account, without changing anyone else's tools. Your tools run in your own worker on the server: it loads when you first use a tool and unloads after 15 minutes unused. By default the server runs at most five workers per GPU; when all are in use, your request waits until one is free.");
            const allowed = catalog.sam_allowed_model_ids;
            const candidates = catalog.models.filter(model => ["sam1", "sam3"].includes(model.kind) && (!Array.isArray(allowed) || allowed.includes(model.model_id)));
            if (!candidates.length && !catalog.sam?.model_id) {
                // Nothing installed is not a lost choice: say so plainly, with no saved-model alarm.
                const none = node("p", user()?.role === "admin" ? "No SAM model is installed on this server. Install one under Add a configured model below; manual annotation works without it." : "No SAM model is installed on this server. Manual annotation works without it.");
                none.id = "hostedSamNone"; none.setAttribute("role", "status"); sam.append(none);
            }
            const select = candidates.length || catalog.sam?.model_id ? choices(sam, "SAM model", candidates, catalog.sam?.model_id) : null;
            if (select && catalog.sam?.available === false && catalog.sam.model_id) {
                const unavailable = node("option", `${catalog.sam.model_id} · unavailable on this server`);
                unavailable.value = catalog.sam.model_id; unavailable.disabled = true; select.append(unavailable); select.value = unavailable.value;
                const explanation = node("p", `${catalog.sam.unavailable_reason || "Your saved segmentation model cannot run on this server. Your selection has been preserved."} Choose an available model, then click Use this SAM model.`);
                explanation.id = "hostedSamUnavailable"; explanation.setAttribute("role", "status"); sam.append(explanation);
            }
            if (select) action(sam, "Use this SAM model", async (valid) => {
                if (!select.value || !candidates.some(model => model.model_id === select.value)) throw new Error("Choose a model available on this server.");
                await api("/tools/sam", { model_id: select.value, expected_revision: catalog.sam?.revision || 0, operation_id: crypto.randomUUID() });
                if (!valid()) return; await render(); await poll();
            });
            for (const [kind, title, explanation] of [
                ["detector", "Dataset detector", "Everyone working on this dataset uses this detector. Requests run one at a time on its shared instance."],
                ["classifier", "Dataset class predictor", "Each person's tools load their own copy of this trained class predictor. Its labels are linked to the dataset's classes below."],
                ["edr", "Dataset detection recipe", "Run the dataset's saved detection recipe, including its trained ensemble and selected model stages. Requests share the dataset's inference queue."],
            ]) {
                const panel = section(title, explanation);
                const current = catalog[kind]?.model_id, predictor = kind === "classifier";
                panel.append(node("p", `Current model: ${current || (predictor ? "No class predictor; Auto Class is off" : "Not selected")}`));
                if (user()?.role !== "admin") continue;
                const models = catalog.models.filter((model) => kind === "detector" ? ["yolo", "rfdetr"].includes(model.kind) : model.kind === kind);
                const setLabel = {detector: "Set dataset detector", classifier: "Set dataset class predictor", edr: "Set detection recipe"}[kind];
                const offered = models.some((model) => model.model_id === proposed[kind]) && proposed[kind] !== catalog[kind]?.model_id ? proposed[kind] : null;
                const choice = choices(panel, `${title} model`, models, offered || current, predictor ? "No class predictor" : undefined), mapping = node("div"); mapping.className = "hosted-model-mapping";
                if (current && !models.some((model) => model.model_id === current)) {
                    // Never show a lost model as "no model".
                    const lost = node("option", `${current} · unavailable on this server`); lost.value = current; lost.disabled = true; choice.append(lost);
                    if (!offered) choice.value = current;
                }
                const origin = node("p"); panel.append(origin, mapping);
                if (offered) {
                    panel.append(node("p", `${offered} is proposed, not yet in use. Check that each of its labels links to the right dataset class, then select ${setLabel}.`));
                    requestAnimationFrame(() => panel.scrollIntoView({block: "start"}));
                }
                function drawMapping() {
                    mapping.replaceChildren(); origin.hidden = true;
                    const model = models.find((item) => item.model_id === choice.value);
                    if (predictor && current && !choice.value) mapping.append(node("p", "Auto Class will be off for everyone on this dataset. The class predictor stays installed and can be set again."));
                    if (!model) return;
                    // A model trained by a server job says where it came from, and links
                    // its labels to the classes it was trained on while they still exist.
                    const source = model.source, trained = source?.dataset_id === id ? source.dataset_class_ids || [] : [];
                    origin.hidden = !source;
                    if (source) origin.textContent = `Trained by a server job on ${source.dataset_name || "a dataset"}, finished ${new Date(source.completed_at * 1000).toLocaleString()}.`;
                    for (const [index, label] of (model.labels || []).entries()) {
                        const row = node("label", `${label} → `), select = node("select"); select.dataset.modelLabel = label;
                        select.setAttribute("aria-label", `Dataset class for ${label}`);
                        const empty = node("option", "Choose dataset class"); empty.value = ""; select.append(empty);
                        for (const cls of dataset.classes.filter((cls) => !cls.retired)) { const option = node("option", cls.name); option.value = cls.id; select.append(option); }
                        // An ignored label: the model's results for it are dropped (for example after its class was retired).
                        const ignore = node("option", "Ignore this label"); ignore.value = IGNORE_LABEL; select.append(ignore);
                        const saved = catalog[kind]?.model_id === choice.value ? catalog[kind]?.class_mapping : null;
                        select.value = (saved && Object.hasOwn(saved, label) && saved[label] === null ? IGNORE_LABEL : saved?.[label])
                            || dataset.classes.find((cls) => !cls.retired && cls.id === trained[index])?.id
                            || dataset.classes.find((cls) => !cls.retired && cls.name === label)?.id || "";
                        row.append(select); mapping.append(row);
                    }
                }
                choice.onchange = drawMapping; drawMapping();
                action(panel, setLabel, async (valid) => {
                    if (predictor && !choice.value) {
                        if (!current) throw new Error("This dataset has no class predictor. Choose an installed one to set it.");
                        await api(`/tools/datasets/${encodeURIComponent(id)}/classifier/clear`, { expected_revision: catalog.dataset_revision, operation_id: crypto.randomUUID() });
                        if (!valid()) return; await render(); await poll(); return;
                    }
                    if (!models.some((model) => model.model_id === choice.value)) throw new Error("Choose an installed model.");
                    const pairs = [...mapping.querySelectorAll("select")].map((item) => [item.dataset.modelLabel, item.value]);
                    if (pairs.some(([, value]) => !value)) throw new Error("Link every model label to a dataset class, or choose “Ignore this label”.");
                    if (pairs.every(([, value]) => value === IGNORE_LABEL)) throw new Error("Link at least one model label to a dataset class.");
                    await api(`/tools/datasets/${encodeURIComponent(id)}/${kind}`, { model_id: choice.value, expected_revision: catalog.dataset_revision, class_mapping: Object.fromEntries(pairs.map(([label, value]) => [label, value === IGNORE_LABEL ? null : value])), operation_id: crypto.randomUUID() });
                    if (!valid()) return; await render(); await poll();
                });
                if (predictor && models.length) action(panel, "Remove from server…", async (valid) => {
                    const model_id = choice.value;
                    if (!models.some((model) => model.model_id === model_id)) throw new Error("Choose the installed class predictor to remove.");
                    if (!window.confirm(`Remove the class predictor "${model_id}" from this server?\n\nThis is refused while any dataset uses it. The training result it came from is kept.`)) return;
                    await api(`/tools/models/${encodeURIComponent(model_id)}/remove`, { operation_id: crypto.randomUUID() });
                    if (!valid()) return; await render(); await poll();
                });
            }
            const recipes = section("Saved SAM3 recipes", "An administrator attaches installed recipes to this dataset. You can combine them into your own cascade presets in the annotation pane. Each recipe keeps its saved model and classifier settings.");
            const attached = new Set(catalog.sam3_recipes?.model_ids || []);
            recipes.append(node("p", attached.size ? `Available recipes: ${[...attached].join(", ")}` : "No saved SAM3 recipes are attached yet."));
            if (user()?.role === "admin") {
                const list = node("div"); recipes.append(list);
                for (const model of catalog.models.filter((item) => item.kind === "sam3_recipe")) {
                    const label = node("label"), check = node("input"); check.type = "checkbox"; check.value = model.model_id; check.checked = attached.has(model.model_id);
                    label.append(check, document.createTextNode(model.model_id)); list.append(label);
                }
                action(recipes, "Save available recipes", async (valid) => {
                    await api(`/tools/datasets/${encodeURIComponent(id)}/sam3-recipes`, { model_ids: [...list.querySelectorAll("input:checked")].map((item) => item.value),
                        expected_revision: catalog.dataset_revision, operation_id: crypto.randomUUID() });
                    if (!valid()) return; await render(); await poll();
                });
            }
            const qwen = section("Local Qwen captioning and detection", "Your requests use a private worker. Choose among installed models in the caption controls; the server defines the default and permitted models.");
            qwen.append(node("p", `Default: ${catalog.qwen?.default_model_id || "Not configured"}`));
            const qwenModels = catalog.models.filter((model) => model.kind === "qwen" && catalog.qwen?.allowed_model_ids?.includes(model.model_id));
            qwen.append(node("p", qwenModels.length ? `Installed choices: ${qwenModels.map((model) => model.model_id).join(", ")}` : "No permitted Qwen weights have been installed yet."));
            if (user()?.role === "admin") {
                const installed = new Set(catalog.models.map((model) => model.model_id));
                const configured = catalog.available_to_install || [], pending = configured.filter((model_id) => !installed.has(model_id));
                const install = section("Add a configured model", "The server's model configuration can list model files that are not in use yet. Installing one copies its exact weights into Tator's verified storage, after which it can be chosen above. Installed models are not listed here.");
                if (!configured.length) install.append(node("p", "No server model files have been configured yet."));
                else if (!pending.length) install.append(node("p", "Every model configured on this server is already installed."));
                else {
                    const choice = choices(install, "Configured model", pending.map((model_id) => ({ model_id })));
                    const row = node("div"); row.className = "hosted-tools-action"; install.append(row);
                    action(row, "Install model", async (valid) => {
                        if (!choice.value) throw new Error("Choose a configured server model.");
                        await api(`/tools/models/${encodeURIComponent(choice.value)}/install`, { operation_id: crypto.randomUUID() }); if (!valid()) return; await render(); await poll();
                    });
                }
            }
        } catch (error) { if (generation === epoch && datasetId() === id && dialog.open && !error.stale) errorText(error); }
    }
    async function poll() {
        const id = datasetId(), current = epoch;
        // Nothing to update where the status line is not shown (the administrator's workspace).
        if (!id || !user() || pendingPoll || document.hidden || !stateLabel || stateLabel.hidden) return;
        pendingPoll = true;
        try {
            const value = await api(`/tools/state?dataset_id=${encodeURIComponent(id)}`);
            if (current !== epoch || datasetId() !== id) return;
            // Something is on its way while the server is not simply available or this person's tools are loading or working.
            settled = value.phase === "available" && !["loading", "busy"].includes(value.user?.state) && !(value.user?.queued > 0);
            const phase = { pausing: "Pausing assistance for administrator compute", draining: "Finishing active tools before administrator compute", unloading: "Unloading assistance for administrator compute", heavy: "Assistance paused for administrator compute", restoring: "Reloading your annotation tools", failed: "Assistance recovery failed; an administrator needs to check the runtime", closed: "Annotation assistance is offline" }[value.phase];
            stateLabel.textContent = phase ? `${phase}. You can still annotate and save manually.` : ({ loading: "Loading your annotation tools…", busy: "Your annotation tool is working…", unloaded: "Tools load when you first use them", ready: "Annotation tools ready", failed: "A tool failed to load. Open Tools & models for its settings." }[value.user.state] || "Annotation tools available");
            const configured = Object.values(value.capabilities || {}).some((item) => item.configured);
            if (!configured && value.phase === "available") stateLabel.textContent = "No assistance models configured · manual annotation is available";
            if (canvas()) {
                canvas().setToolsState(value);
                // The catalog is read again only when what it describes changed.
                const described = JSON.stringify([id, value.phase, value.capabilities, value.sam, value.detector, value.classifier, value.edr, value.qwen]);
                if (described === lastDescribed) return;
                const catalog = await api(`/tools/catalog?dataset_id=${encodeURIComponent(id)}`);
                if (current === epoch && datasetId() === id) lastDescribed = described;
                // Only a saved choice that cannot run here is an alarm; no installed SAM model is not.
                if (current === epoch && datasetId() === id) { window.TatorHostedCanvas?.configureTools(catalog, value); if (catalog.sam?.available === false && catalog.sam?.model_id && !phase) stateLabel.textContent = "Your saved SAM model is unavailable here. Open Tools & models to choose a compatible model."; }
            }
        } catch (error) { if (current === epoch && datasetId() === id && !error.stale) stateLabel.textContent = `Tool status unavailable: ${error.message}`; }
        finally { pendingPoll = false; }
    }
    // Administrators reach this dialog from the navigation strip on the workspace page.
    const hide = () => !user() || (!canvas() && user()?.role === "admin");
    function mount() {
        if (button) { button.hidden = stateLabel.hidden = hide(); return; }
        const parent = document.querySelector(".hosted-canvas-feedback") || document.querySelector(".hosted-actions");
        if (!parent) return;
        button = node("button", "Tools & models"); button.type = "button"; button.id = "hostedTools";
        stateLabel = node("span"); stateLabel.id = "hostedToolsState"; stateLabel.setAttribute("role", "status"); parent.append(button, stateLabel);
        dialog = node("dialog"); dialog.id = "hostedToolsDialog"; title = node("h2", "Tools & models"); dialog.append(title);
        notice = node("p"); notice.setAttribute("role", "alert"); notice.hidden = true;
        content = node("div"); dialog.append(notice, content);
        const close = node("button", "Close"); close.type = "button"; close.onclick = () => dialog.close();
        const closeRow = node("div"); closeRow.className = "dialog-actions"; closeRow.append(close); dialog.append(closeRow); document.body.append(dialog);
        dialog.addEventListener("close", () => { epoch++; proposed = {}; });
        button.onclick = () => { title.textContent = "Tools & models"; dialog.showModal(); render(); };
        button.hidden = stateLabel.hidden = hide(); poll();
    }
    // Open the dialog proposing a model, e.g. {detector: model_id}; nothing is selected until the administrator confirms.
    window.TatorHostedTools = { open(options = {}) { mount(); if (!button) return; proposed = {...options}; button.click(); } };
    window.addEventListener("tator:hosted-canvas", mount);
    window.addEventListener("tator:hosted-session", () => { epoch++; dialog?.close(); content?.replaceChildren(); if (stateLabel) stateLabel.textContent = ""; mount(); });
    window.addEventListener("DOMContentLoaded", mount);
    // Ask every 5 s only while something is changing or a tool was just used; otherwise twice a minute.
    let settled = false, lastDescribed = "", pollTimer = null, activeUntil = 0;
    function schedule() {
        clearTimeout(pollTimer);
        pollTimer = setTimeout(async () => { try { await poll(); } finally { schedule(); } }, settled && Date.now() > activeUntil ? 30000 : 5000);
    }
    function pollSoon() { activeUntil = Date.now() + 60000; settled = false; poll().finally(schedule); }
    window.addEventListener("tator:hosted-tool-activity", pollSoon);
    window.addEventListener("tator:hosted-session", () => { lastDescribed = ""; settled = false; });
    document.addEventListener("visibilitychange", () => { if (!document.hidden) poll().finally(schedule); });
    schedule();
})();
