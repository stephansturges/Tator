/* Administrator entry to snapshot-bound analysis and retained native results. */
(() => {
    "use strict";
    const app = window.TatorHostedDashboard;
    if (!app) return;
    const node = (tag, text) => { const element = document.createElement(tag); if (text !== undefined) element.textContent = text; return element; };
    const count = (value, one, many = `${one}s`) => `${Number(value || 0).toLocaleString()} ${value === 1 ? one : many}`;
    // Opened from the administrator navigation: "Server jobs" or one named tool.
    const dialog = node("dialog"); dialog.id = "hostedAnalysisDialog";
    const notice = node("p"); notice.setAttribute("role", "status");
    const controls = node("section"), history = node("section"), content = node("section");
    const close = node("button", "Close"); close.onclick = () => dialog.close();
    const title = node("h2", "Server jobs");
    const progressBar = node("progress"); progressBar.max = 1; progressBar.hidden = true; progressBar.setAttribute("aria-label", "Task progress");
    dialog.append(title, node("p", "Every run uses a fixed copy of the confirmed image list and annotation versions. Incoming work is excluded. Heavy compute pauses annotation assistance; manual editing and saving continue."), notice, progressBar, controls, history, content, close);
    document.body.append(dialog);
    let epoch = 0, datasetId = "", currentJob = null, timer = null, activeRequest = null, cancel = null, selectedOperation = null;
    const operationNames = {dqe: "Data Quality Explorer", pruning: "Dataset pruning", ingestion: "Data ingestion", clip_training: "Train class predictor", yolo_training: "Train YOLO", rfdetr_training: "Train RF-DETR", qwen_training: "Train Qwen", salad_training: "Train SALAD descriptor", caption_export: "Export captions for training"};
    const consumerNames = {...operationNames, statistics: "Dataset statistics", dqe_review: "Qwen visual review"};
    // Trainers whose upstream licence must be accepted for each run, as in the workbench.
    const licences = {yolo_training: "I have read and accept the Ultralytics YOLO licence terms", rfdetr_training: "I have read and accept the RF-DETR licence terms"};
    // Launcher order: the quick, read-only tasks first; exports last.
    const taskOrder = ["statistics", "dqe", "pruning", "ingestion", "clip_training", "yolo_training", "rfdetr_training", "qwen_training", "salad_training", "caption_export"];
    // Not offered any more; their saved results stay readable.
    const hiddenTasks = new Set(["yolo_training", "rfdetr_training", "qwen_training"]);
    const trainingTasks = new Set(["clip_training", "yolo_training", "rfdetr_training", "qwen_training"]);
    // Trainers whose result can be installed as a model, and what it becomes.
    const installable = {yolo_training: {kind: "detector", noun: "detector", short: "yolo"}, rfdetr_training: {kind: "detector", noun: "detector", short: "rfdetr"},
        clip_training: {kind: "classifier", noun: "class predictor", short: "class-predictor"}};
    const stateNames = {admitting: "Preparing inputs", queued: "Waiting for its turn", running: "Running", completed: "Complete", complete: "Complete", captured: "Started", failed: "Failed", cancelled: "Cancelled", interrupted: "Interrupted", stale: "Out of date", unavailable: "Unavailable"};
    const computeErrors = {native_engine_failed: "The analysis engine stopped with an error; its log is kept on the server.", worker_timeout: "The task ran past its time limit and was stopped.",
        worker_operation_failed: "The task failed on the server; its log is kept on the server.", worker_failed: "The task failed on the server; its log is kept on the server.", worker_disconnected: "The compute worker stopped unexpectedly; its log is kept on the server.", worker_protocol_invalid: "The compute worker sent an unreadable reply; its log is kept on the server.", worker_termination_failed: "The compute worker could not be stopped cleanly; an administrator should check the server.",
        runtime_cancelled: "The task was cancelled.", request_cancelled: "The task was cancelled.", runtime_closed: "The compute service shut down before the task finished. Start it again.", control_restarted: "The server restarted while the task ran. Start it again.", supervisor_closed: "The server restarted while the task ran. Start it again.", runtime_queue_full: "Too many tasks are waiting. Try again when the current task finishes.", runtime_heavy_window_busy: "Another administrator task is running. Try again when it finishes.", runtime_configuration_changed: "The server's model configuration changed. Start the task again.", runtime_authority_changed: "Your account changed while the task ran. Sign in again and restart it.", runtime_owner_limit: "You already have the maximum number of running tasks.", runtime_payload_budget_exceeded: "The task's input is too large for this server's limits.",
        heavy_disk_insufficient: "The server does not have enough free scratch disk space for this task.", heavy_tool_not_configured: "This task is not configured on this server.", heavy_job_interrupted: "The task was interrupted, for example by a server restart. Start it again.", native_analysis_interrupted: "The task was interrupted, for example by a server restart. Start it again.", heavy_job_authority_revoked: "Your administrator access changed while the task ran.",
        native_model_not_verified: "A model file failed verification. An administrator must reinstall it.", native_cache_input_missing: "A model file listed for this task is missing on the server. Ask the operator to install it or correct the task's file list.", native_cache_input_mismatch: "A model file listed for this task does not match the size or checksum in the server configuration. Ask the operator to correct the task's file list.", native_cache_source_not_allowed: "A model file listed for this task is outside the task's allowed folders. Ask the operator to correct the task's file list.", native_parameters_not_allowed: "This task's server configuration does not allow one of the chosen settings.", native_model_environment_invalid: "A model's runtime environment is not set up correctly on this server.", analysis_validation_split_required: "Training needs both training and validation images. Set some images to Validation, or leave images from more than one capture group unsplit, so that some can be held out.",
        analysis_snapshot_stale: "The confirmed images changed since this run was prepared. Start a new run.", analysis_snapshot_identity_changed: "The confirmed images changed while the task was preparing. Start it again.", analysis_media_changed: "An image file changed while the task was preparing. Start it again.", analysis_manifest_changed: "The confirmed images changed while the task was preparing. Start it again.", analysis_materialization_changed: "The task's prepared images changed. Start it again.", native_annotation_identity_changed: "Annotations changed while the task was running. Start it again.", native_cache_input_changed: "A cached input changed while the task was running. Start it again.",
        native_yolo_terms_required: "YOLO training needs the Ultralytics licence accepted: tick the licence box when you start the task.", native_rfdetr_terms_required: "RF-DETR training needs the RF-DETR licence accepted: tick the licence box when you start the task.",
        native_gpu_unavailable: "The task needs a GPU, but none is available to it on the server. Ask the operator to check the GPU or the task's device setting.", native_classifier_classes_missing: "The class predictor needs confirmed objects of at least two classes in its training images.", native_dqe_scope_required: "This Data Quality Explorer task needs a class, or all classes, in its server configuration.", native_model_unavailable: "A model this task needs is not installed for server jobs. Ask the operator to add it to the task's verified model files.",
        analysis_result_unavailable: "This result is no longer available on the server.", dqe_result_unavailable: "This result is no longer available on the server.", analysis_manifest_too_large: "This dataset is too large for this task's limits.", ingestion_salad_head_not_attached: "Attach a whole-image SALAD descriptor in Analysis presets first.", ingestion_candidate_not_unassigned_incoming: "Some selected images are no longer Not assigned in Incoming. Select them again.",
        ingestion_object_mode_unavailable: "Comparing detected objects is not available for this dataset and task.", ingestion_object_detector_not_attached: "The dataset's detector was not available to this run. Start it again.", ingestion_object_detector_failed: "The dataset's detector could not run on the selected images; its log is kept on the server.", ingestion_object_encoder_failed: "The detected objects could not be described; the model files may be missing from this task. Its log is kept on the server.",
        ingestion_object_recipe_unsupported: "This dataset's object recipe has no DINOv3 crop part, so objects cannot be compared yet.", ingestion_object_reference_too_small: "Comparing objects needs confirmed boxes in at least two confirmed images that differ from each other."};
    const computeError = code => !code ? "" : computeErrors[code] || app.errorText?.(code) || String(code).replaceAll("_", " ");
    const error = (problem) => { notice.textContent = problem.message; notice.dataset.error = "true"; };
    function act(parent, title, callback) {
        const ticket = epoch; const b = node("button", title); b.type = "button";
        b.onclick = async () => { if (!valid(ticket)) return; b.disabled = true; try { await callback(); } catch (problem) { if (valid(ticket) && !problem.stale) error(problem); } finally { b.disabled = false; } };
        parent.append(b); return b;
    }
    function field(parent, label, input) { const wrap = node("label"); input.id = input.id || `analysis-field-${crypto.randomUUID()}`; wrap.htmlFor = input.id; wrap.append(node("span", label), input); input.setAttribute("aria-label", label); parent.append(wrap); return input; }
    function select(values) { const element = node("select"); for (const [value, label] of values) element.add(new Option(label, value)); return element; }
    const api = (path, body) => app.api(path, body === undefined ? {} : { method: "POST", body });
    const valid = (ticket) => ticket === epoch && dialog.open && datasetId === app.datasetId && app.session?.user.role === "admin";
    async function refreshHistory(ticket, offset = 0) {
        const result = await api(`/analysis/jobs?dataset_id=${encodeURIComponent(datasetId)}&offset=${offset}&limit=50`);
        if (!valid(ticket)) return;
        history.querySelector('[data-older-analyses]')?.remove();
        if (!offset) history.replaceChildren(node("h3", "Saved analyses"));
        const allRows = result.jobs || [], rows = allRows.filter(row => !selectedOperation || row.consumer === selectedOperation);
        if (!rows.length && !offset) history.append(node("p", selectedOperation ? "No saved results for this tool in the most recent jobs." : "No saved results for this dataset yet."));
        for (const row of rows) {
            const item = node("div"); item.className = "hosted-analysis-job";
            item.append(node("strong", `${consumerNames[row.consumer] || row.consumer.replaceAll("_", " ")} · ${stateNames[row.state] || row.state}`), node("small", `${Number.isFinite(row.confirmed_count) ? count(row.confirmed_count, "confirmed image") : "—"} · ${new Date(row.created_at * 1000).toLocaleString()}${row.stale && row.state === "complete" ? " · earlier dataset version" : ""}${row.error ? ` · ${computeError(row.error)}` : ""}`));
            if (row.state === "complete") act(item, "Open results", () => showResult(row.id || row.job_id, ticket));
            else if (row.state === "captured" && row.runtime_request_id) act(item, "Follow this task", () => track(row.runtime_request_id, ticket));
            history.append(item);
        }
        if (allRows.length === 50) act(history, "Show older analyses", () => refreshHistory(ticket, offset + 50)).dataset.olderAnalyses = "";
    }
    // A failed check says nothing about the task, which goes on in the server: keep asking.
    const temporary = problem => !problem.stale && (!problem.status || problem.status >= 500);
    function watchAgain(requestId, ticket, delay = 1000) {
        timer = setTimeout(() => watch(requestId, ticket).catch(e => {
            if (!valid(ticket) || e.stale) return;
            if (!temporary(e) || activeRequest !== requestId) { error(e); return; }
            error(new Error("Connection lost; still checking…")); watchAgain(requestId, ticket, 5000);
        }), delay);
    }
    async function watch(requestId, ticket) {
        const state = await api(`/tools/requests/${encodeURIComponent(requestId)}`);
        if (!valid(ticket) || activeRequest !== requestId) return;
        const progress = state.state === "admitting" && state.progress?.total ? ` · ${state.progress.done.toLocaleString()} of ${state.progress.total.toLocaleString()} images` : "";
        notice.textContent = state.state === "admitting"
            ? `Preparing inputs: ${(state.phase || "snapshot").replaceAll("_", " ")}${progress}. You can cancel until the run starts.`
            : `${stateNames[state.state] || state.state.replaceAll("_", " ")}${state.error ? ": " + computeError(state.error) : state.progress ? ` · ${Math.round(state.progress.fraction * 100)}% · ${state.progress.message}` : ""}`;
        progressBar.hidden = state.state !== "running" || !state.progress;
        if (!progressBar.hidden) progressBar.value = state.progress.fraction;
        notice.dataset.error = String(Boolean(state.error) || ["failed", "interrupted", "unavailable"].includes(state.state));
        if (["completed", "failed", "cancelled", "interrupted", "stale", "unavailable"].includes(state.state)) {
            activeRequest = null; cancel?.remove(); cancel = null;
            await refreshHistory(ticket);
            if (state.state === "completed" && state.analysis_job_id) await showResult(state.analysis_job_id, ticket);
        } else watchAgain(requestId, ticket);
    }
    async function track(requestId, ticket) {
        clearTimeout(timer); activeRequest = requestId; cancel?.remove(); progressBar.hidden = true;
        cancel = act(controls, "Cancel this compute task", async () => {
            if (activeRequest !== requestId) return;
            await api(`/tools/requests/${encodeURIComponent(requestId)}/cancel`, {});
            if (valid(ticket)) notice.textContent = "Cancellation requested. Waiting for assistance to be restored.";
        });
        await watch(requestId, ticket);
    }
    function parameterControl(parent, key, value, operation) {
        const labels = { quality_recipe: "Object feature recipe", epochs: "Training epochs", batch_size: "Batch size", imgsz: "Training image size", device: "Device", model: "Starting model", object_weight: "Object contribution", object_threshold: "Minimum object similarity", scene_threshold: "Minimum whole-image similarity", index_threshold: "Minimum combined similarity", neighbor_k: "Candidate neighbors per branch", qa_mix: "Question mix", answer_format: "Answer style", lr: "Learning rate", learning_rate: "Learning rate", patience: "Early-stopping patience", workers: "Data loader workers", seed: "Random seed" };
        let input;
        if (key === "quality_recipe") input = select([["thorough_quality_v1", "DQE Thorough · DINOv3 + SAM3 + crop SALAD + C-RADIO"], ["precise_compact_v1", "DQE Compact · DINOv3 + SAM3 + crop SALAD"], ["fast_map_v1", "DQE Fast · DINOv3"]]);
        else if (typeof value === "boolean") { input = node("input"); input.type = "checkbox"; input.checked = value; }
        else if (value && typeof value === "object") { input = node("textarea"); input.rows = 3; input.value = JSON.stringify(value, null, 2); }
        else { input = node("input"); input.type = typeof value === "number" ? "number" : "text"; input.value = value ?? ""; if (input.type === "number") input.step = "any"; }
        if (key === "quality_recipe") input.value = value || "thorough_quality_v1";
        const captionLabels = {accept_tos: licences[operation] || "I accept the model licence terms", include_caption0_in_training: "Include primary captions", include_generated_qa_in_training: "Include generated questions and answers", include_deterministic_metadata_qa: "Include questions derived from labels", instruction_qa_restrict_speculative_language: "Reject speculative answers", require_ready_instruction_export: "Require readiness checks to pass before creating a training bundle"};
        const text = labels[key] || captionLabels[key] || `${key.charAt(0).toUpperCase()}${key.slice(1).replaceAll("_", " ")}`;
        if (input.type === "checkbox") {
            // A checkbox sits in front of its label, on one line.
            const wrap = node("label"); wrap.className = "hosted-checkbox"; input.id = `analysis-field-${crypto.randomUUID()}`; wrap.htmlFor = input.id;
            wrap.append(input, node("span", text)); parent.append(wrap);
        } else field(parent, text, input);
        return () => input.type === "checkbox" ? input.checked : typeof value === "number" ? Number(input.value) : value && typeof value === "object" ? JSON.parse(input.value) : input.value;
    }
    // Incoming diversity: compare whole images only, or whole images and the objects the dataset's detector finds.
    function objectControls(parent, readers, mode) {
        if (!mode) return;
        const compare = field(parent, "Compare", select([["scene", "Whole image only"], ["objects", `Whole image and detected objects${mode.detector ? ` (uses ${mode.detector.model_id})` : ""}`]]));
        compare.options[1].disabled = !mode.available; compare.parentElement.className = "hosted-diversity-compare";
        const note = node("p"), settings = node("div"); settings.className = "hosted-analysis-parameters hosted-diversity-objects";
        const balance = node("input"); balance.type = "range"; balance.min = "0"; balance.max = "100"; balance.step = "5"; balance.value = String(Math.round((mode.defaults?.object_weight ?? 0.5) * 100));
        const balanceText = node("small");
        const balanceWrap = node("label"); balance.id = `analysis-field-${crypto.randomUUID()}`; balanceWrap.htmlFor = balance.id; balance.setAttribute("aria-label", "Balance between whole image and objects");
        balanceWrap.append(node("span", "Whole image ↔ Objects"), balance, balanceText); settings.append(balanceWrap);
        const confidence = field(settings, "Detection confidence", node("input")); confidence.type = "number"; confidence.min = "0.05"; confidence.max = "0.99"; confidence.step = "0.05"; confidence.value = String(mode.defaults?.detector_confidence ?? 0.5);
        settings.append(node("p", `Only boxes the detector is at least this sure of are compared, at most ${mode.max_boxes_per_image || 50} per image. The boxes are kept with the result as evidence; they are not saved as annotations, and an image with no such box is scored on the whole image alone.`));
        const draw = () => {
            const objects = Number(balance.value);
            balanceText.textContent = `${100 - objects}% whole image · ${objects}% objects`;
            settings.hidden = compare.value !== "objects";
            note.textContent = mode.available ? (compare.value === "objects" ? "" : "The whole-image comparison cannot tell a familiar scene with a new object from one without.") : `Comparing detected objects is not available: ${mode.reason}`;
            note.hidden = !note.textContent;
        };
        balance.oninput = draw; compare.onchange = draw; draw();
        parent.append(note, settings);
        readers.object_aware = () => compare.value === "objects";
        readers.object_weight = () => Number(balance.value) / 100;
        readers.detector_confidence = () => {
            const value = Number(confidence.value);
            if (compare.value === "objects" && !(value >= 0.05 && value <= 0.99)) throw new Error("Detection confidence must be between 0.05 and 0.99.");
            return value;
        };
    }
    async function open(preferredOperation) {
        if (app.session?.user.role !== "admin") return;
        selectedOperation = operationNames[preferredOperation] ? preferredOperation : null;
        const name = app.datasetName;
        title.textContent = `${operationNames[selectedOperation] || "Server jobs"}${name ? ` · ${name}` : ""}`;
        disposeGraph?.(); disposeGraph = null;
        clearTimeout(timer); currentJob = null; activeRequest = null; cancel?.remove(); cancel = null; const ticket = ++epoch; datasetId = app.datasetId;
        notice.textContent = ""; progressBar.hidden = true; content.replaceChildren(); controls.replaceChildren(); history.replaceChildren(); dialog.showModal();
        if (!datasetId) { notice.textContent = "Choose a dataset first."; return; }
        const catalog = await api(`/tools/catalog?dataset_id=${encodeURIComponent(datasetId)}`);
        if (!valid(ticket)) return;
        const rank = value => { const index = taskOrder.indexOf(value.operation); return index < 0 ? taskOrder.length : index; };
        const options = Object.entries(catalog.heavy_job_options || {}).filter(([, value]) => value.operation !== "dqe_review" && !hiddenTasks.has(value.operation) && (!selectedOperation || value.operation === selectedOperation))
            .sort(([, a], [, b]) => rank(a) - rank(b));
        const profiles = options.some(([, value]) => value.operation === "ingestion") ? await api(`/datasets/${datasetId}/salad-profiles`) : null;
        if (!valid(ticket)) return;
        const candidates = app.selectedImages.filter(image => image.dataset_id === datasetId && image.state === "unassigned");
        if (!options.length) controls.append(node("p", "This server has no configured runtime for this task yet. Saved results remain available below."));
        else {
            // A task configured without a label (the catalog then repeats its ID) is named by its operation, in words.
            const taskName = (id, value) => (value.label && value.label !== id ? value.label : consumerNames[value.operation]) || value.label || value.operation;
            const recipe = field(controls, "Compute task", select(options.map(([id, value]) => [id, taskName(id, value)])));
            const preferred = options.find(([, value]) => value.operation === preferredOperation);
            if (preferred) recipe.value = preferred[0];
            const parameters = node("div"); parameters.className = "hosted-analysis-parameters"; controls.append(parameters);
            let readers = {};
            function render() {
                parameters.replaceChildren(); readers = {};
                const definition = catalog.heavy_job_options[recipe.value];
                if (definition.description) parameters.append(node("p", definition.description));
                if (definition.unavailable) { const problem = node("p", definition.unavailable); problem.setAttribute("role", "alert"); parameters.append(problem); }
                for (const key of definition.allowed_parameters || []) {
                    if (definition.operation === "ingestion" && ["candidate_image_ids", "salad_head_id", "object_aware", "object_weight", "detector_confidence"].includes(key)) continue;
                    const value = key === "accept_tos" ? Boolean(definition.defaults?.[key]) : definition.defaults?.[key];
                    if (value !== undefined || key === "quality_recipe") readers[key] = parameterControl(parameters, key, value, definition.operation);
                }
                if (licences[definition.operation] && !(definition.allowed_parameters || []).includes("accept_tos")) {
                    parameters.append(node("p", "This trainer runs only after its licence is accepted, and this task's server configuration has no licence setting, so the run would be refused. Ask the operator to allow accept_tos for this task."));
                }
                if (definition.operation === "ingestion") {
                    parameters.append(node("p", `${count(candidates.length, "selected Incoming image")} will be compared with confirmed images. To change this set, close this dialog and select images in Incoming. Results are suggestions; images still need annotation and approval.`));
                    const heads = (profiles?.heads || []).filter(head => !head.archived && head.representation_scope === "whole_image" && profiles.dataset.head_ids.includes(head.id));
                    const selectedHead = field(parameters, "Trained whole-image SALAD descriptor", select(heads.map(head => [head.id, head.display_label || head.label || head.id])));
                    readers.salad_head_id = () => { if (!selectedHead.value) throw new Error("Attach a whole-image SALAD descriptor in Analysis presets, or train one first."); return selectedHead.value; };
                    readers.candidate_image_ids = () => { if (!candidates.length) throw new Error("Select Not assigned images in Incoming before starting this comparison."); return candidates.map(image => image.id); };
                    objectControls(parameters, readers, definition.object_mode);
                }
                if (trainingTasks.has(definition.operation)) parameters.append(node("p", "Splits set on the dataset are used. Unsplit images are split for this run only (about 10% validation, capture groups kept together); the dataset is not changed."));
                if (definition.operation === "salad_training") parameters.append(node("p", "Train a whole-image descriptor on confirmed images. After training, open Analysis presets to register and attach the saved descriptor."));
                if (definition.operation === "caption_export") parameters.append(node("p", "Build the existing Tator caption and question-answer training archive from confirmed annotations. The original readiness checks still apply. Uncheck the readiness requirement only to download a diagnostic bundle; this does not make its contents ready for training."));
                if (!Object.keys(readers).length) parameters.append(node("p", "This task uses its server-configured recipe. The saved result records the resolved settings."));
            }
            recipe.onchange = render; render();
            act(controls, "Start task", async () => {
                const parameters = Object.fromEntries(Object.entries(readers).map(([key, read]) => [key, read()]));
                const definition = catalog.heavy_job_options[recipe.value];
                if (definition.unavailable) throw new Error(definition.unavailable);
                // A whole-image run sends no object settings at all.
                if (!parameters.object_aware) for (const key of ["object_aware", "object_weight", "detector_confidence"]) delete parameters[key];
                if (licences[definition.operation] && readers.accept_tos && !parameters.accept_tos) throw new Error("Tick the licence box to start this training.");
                const dataset = await api(`/datasets/${encodeURIComponent(datasetId)}`);
                if (!valid(ticket)) return;
                // Every task except the Incoming comparison works on the confirmed images.
                if (definition.operation !== "ingestion" && !dataset.counts?.confirmed) throw new Error(`${dataset.name} has no confirmed images yet. Confirm images in the dataset workspace before starting this task.`);
                const scope = definition.operation === "ingestion" ? `${count(candidates.length, "selected Incoming image")}, compared with ${count(dataset.counts?.confirmed || 0, "confirmed image")}${parameters.object_aware ? " and their boxes" : ""}`
                    : `all ${count(dataset.counts?.confirmed || 0, "confirmed image")}`;
                if (!window.confirm(`Start "${taskName(recipe.value, definition)}" on ${scope} of ${dataset.name}?\n\nLarge datasets can take hours. Annotation assistance pauses for everyone while it runs, and the server needs scratch disk space roughly the size of these images. You can cancel it from this dialog.`)) return;
                const body = { dataset_id: datasetId, job: recipe.value, operation_id: crypto.randomUUID(), parameters };
                // Preparing a large dataset can take minutes. An exact replay of the
                // same command returns its ID and progress at once, so it can be
                // followed and cancelled while preparation continues.
                const first = api("/tools/heavy", body); first.catch(() => {});
                const early = await Promise.race([first.then(value => ({value}), problem => ({problem})), new Promise(resolve => setTimeout(() => resolve(null), 1500))]);
                if (early?.problem?.status) throw early.problem;
                const result = early?.value || await api("/tools/heavy", body);
                if (!valid(ticket)) return;
                notice.textContent = "Preparing inputs. You can cancel until the run starts.";
                await refreshHistory(ticket); await track(result.id, ticket);
            });
        }
        await refreshHistory(ticket);
    }
    async function showResult(jobId, ticket) {
        await renderResult(jobId, ticket);
        // The result opens below the saved list; bring it into view once drawn.
        if (valid(ticket) && currentJob === jobId) content.scrollIntoView({block: "start"});
    }
    async function renderResult(jobId, ticket) {
        disposeGraph?.(); disposeGraph = null; currentJob = jobId;
        const job = await api(`/analysis/jobs/${jobId}`);
        if (!valid(ticket) || currentJob !== jobId) return;
        content.replaceChildren(node("h3", job.consumer === "dqe" ? "Data Quality Explorer" : "Analysis result"));
        content.append(node("p", job.stale ? "Confirmed data has changed since this run. These results remain available as history; create a new run before applying changes." : "This result describes the current confirmed dataset."));
        if (["failed", "interrupted", "cancelled"].includes(job.state)) {
            content.replaceChildren(node("h3", `${consumerNames[job.consumer] || job.consumer} · ${stateNames[job.state]}`),
                node("p", computeError(job.error) || "This task did not finish."), node("p", `Started ${new Date(job.created_at * 1000).toLocaleString()}. It has no results.`)); return;
        }
        if (job.consumer === "pruning") {
            const a = node("a", "Open Dataset pruning →"); a.href = `/pruning?job=${encodeURIComponent(jobId)}`; a.className = "hosted-download"; content.append(a); return;
        }
        if (job.consumer === "dqe") { await showGraph(jobId, ticket); return; }
        const response = await api(`/analysis/jobs/${jobId}/result`);
        if (!valid(ticket) || currentJob !== jobId) return;
        const result = response.result?.engine_result || response.result?.result || response.result || response;
        if (job.consumer === "statistics") {
            content.append(node("p", count(result.image_count ?? job.confirmed_count, "confirmed image")));
            if (result.splits) {
                const names = [["train", "training"], ["val", "validation"], ["test", "test"], ["unsplit", "not split"]];
                content.append(node("p", `Splits set on the dataset: ${names.map(([key, name]) => `${Number(result.splits[key] || 0).toLocaleString()} ${name}`).join(" · ")}`));
            }
            content.append(node("h4", "Objects per class"));
            const list = node("dl");
            for (const [label, count] of Object.entries(result.object_counts || {})) list.append(node("dt", label), node("dd", String(count)));
            content.append(list);
        } else if (job.consumer === "caption_export") {
            const summary = result.summary || {};
            content.append(node("strong", result.blocked_reason ? "Training readiness needs attention" : "Training readiness checks passed"));
            content.append(node("p", `${count(result.image_count, "confirmed image")} · ${count(summary.instruction_training_row_count || 0, "training example")} · ${count(summary.manual_review_required_count || 0, "row")} to review.`));
            if (result.blocked_reason) content.append(node("p", `The original export check reported: ${result.blocked_reason.replaceAll("_", " ")}. The readiness report contains the affected examples and checks.`));
            if (result.diagnostic_export) content.append(node("strong", "Diagnostic bundle — readiness checks have not passed."));
            for (const [path, title] of [[result.bundle_path, result.diagnostic_export ? "Download diagnostic bundle" : "Download caption training bundle"], [result.report_path, "Download readiness report"], [result.export_path, "Download captions and questions"]]) {
                if (!path) continue;
                const link = node("a", title); link.className = "hosted-download"; link.href = `/api/hosted/analysis/jobs/${encodeURIComponent(jobId)}/artifact?path=${encodeURIComponent(path)}`; link.download = ""; content.append(link);
            }
        } else if (job.consumer === "ingestion") {
            const measured = result.result || result, items = measured.items || [];
            const summary = measured.summary || {}, suggested = items.filter(item => item.keep && item.hosted_identity), cutoff = Number(summary.novelty_cutoff);
            const objectAware = Boolean(summary.object_aware), spacing = Number(summary.scene_spacing), evidence = summary.object_evidence || {};
            // "× typical spacing": 1.0 is as far as a typical confirmed image (or box) is from its nearest neighbour.
            const times = value => `${Number(value) >= 10 ? Number(value).toFixed(0) : Number(value).toFixed(1)}×`;
            const share = Math.round(Number(summary.object_weight || 0) * 100);
            if (objectAware) {
                const stop = summary.novelty_cutoff_mode === "keep_fraction" ? `The ${Math.round(Number(summary.keep_fraction || 0) * 100)}% with the highest mixed score are suggested, whatever that score is.`
                    : `An image is suggested while its mixed score is at least ${times(cutoff)} against the confirmed images and the images suggested before it.`;
                content.append(node("p", `${suggested.length} of ${count(items.length, "Incoming image")} suggested. Each image has a whole-image score and an object score, mixed ${100 - share}% / ${share}%. ${stop} These images remain in Incoming.`));
                content.append(node("p", `Scores count typical spacings: 1.0× is as far from the nearest confirmed image, or confirmed box, as confirmed ones usually are from each other. ${evidence.detector ? `${evidence.detector.model_id} proposed the boxes (confidence ${Number(evidence.confidence_threshold).toFixed(2)} or more, at most ${evidence.max_boxes_per_image} per image). ` : ""}Each box is compared with the confirmed boxes of every class, and an image's object score is the mean of its ${summary.object_top_count || 3} most novel boxes, the ones furthest from any confirmed box. Orange boxes are those most novel boxes; blue boxes are the other detections. The boxes are evidence for this result only and are not saved as annotations.`));
                const without = Number(summary.candidates_without_detections || 0);
                if (without) content.append(node("p", `${count(without, "image")} had no confident detection and ${without === 1 ? "is" : "are"} scored on the whole image only. That does not mean ${without === 1 ? "it contains" : "they contain"} no objects.`));
                if (!suggested.length && items.length) content.append(node("p", "None of these images is new enough to suggest: their scenes and objects are closer to confirmed ones than confirmed ones usually are to each other."));
            } else {
                const rule = summary.novelty_cutoff_mode === "reference_spacing" ? `An image is suggested while it is at least ${cutoff.toFixed(3)} away from every confirmed image and every image suggested before it. That distance is how far a typical confirmed image is from its nearest confirmed neighbour.`
                    : summary.novelty_cutoff_mode === "fixed" ? `An image is suggested while it is at least ${cutoff.toFixed(3)} away from every confirmed image and every image suggested before it.`
                    : `The most different ${Math.round(Number(summary.keep_fraction || 0) * 100)}% are suggested, whatever their distance.`;
                content.append(node("p", `${suggested.length} of ${count(items.length, "Incoming image")} suggested. ${rule} Distances run from 0 (same whole-image features) upward${spacing > 0 ? `; the number in brackets counts typical spacings between confirmed images (${spacing.toFixed(3)} each)` : ""}. Only whole images were compared, not the objects in them. These images remain in Incoming.`));
                if (!suggested.length && items.length) content.append(node("p", "None of these images is new enough to suggest: each is closer to a confirmed image than confirmed images usually are to each other."));
            }
            const failed = items.filter(item => item.descriptor_failed).length;
            if (failed) content.append(node("p", `${count(failed, "image")} could not be measured and ${failed === 1 ? "is" : "are"} not suggested.`));
            if (suggested.length) act(content, `Select the ${count(suggested.length, "suggested image")} in Incoming`, async () => { await app.selectImages(suggested.map(item => item.hosted_identity.id)); dialog.close(); });
            if (measured.distribution?.points?.length) {
                const Plotly = await window.TatorHostedDQE.loadPlotly();
                if (!valid(ticket) || currentJob !== jobId) return;
                const layout = node("div"), graph = node("div"), selected = node("aside"); layout.className = "hosted-analysis-graph";
                graph.setAttribute("aria-label", "Incoming and confirmed image features");
                selected.append(node("p", "Click a dot to see its image. Gray dots are confirmed images, orange dots are suggested Incoming images and blue dots are the other Incoming images. Nearby dots have similar whole-image features in this two-dimensional view."));
                layout.append(graph, selected); content.append(layout);
                const points = measured.distribution.points.filter(point => point.hosted_identity && point.projection?.length === 2 && point.projection.every(Number.isFinite));
                const css = getComputedStyle(document.documentElement);
                const traces = [["reference", "Confirmed images", css.getPropertyValue("--muted") || "#8997a8", null], ["candidate", "Other Incoming images", "#3d7fc4", false], ["candidate", "Suggested Incoming images", "#d47433", true]].map(([kind, name, color, keep]) => {
                    const rows = points.filter(point => point.kind === kind && (keep === null || Boolean(point.keep) === keep));
                    return {type: "scattergl", mode: "markers", name, x: rows.map(point => point.projection[0]), y: rows.map(point => point.projection[1]), customdata: rows,
                        text: rows.map(point => point.filename), hovertemplate: "%{text}<extra></extra>", marker: {size: kind === "candidate" ? 10 : 5, opacity: .75, color}};
                });
                await Plotly.newPlot(graph, traces, {height: 380, margin: {l: 40, r: 10, t: 10, b: 45}, paper_bgcolor: css.getPropertyValue("--surface"), plot_bgcolor: css.getPropertyValue("--surface"), font: {color: css.getPropertyValue("--text")}, legend: {orientation: "h"}, xaxis: {title: "Feature direction 1"}, yaxis: {title: "Feature direction 2"}}, {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage"]});
                if (!valid(ticket) || currentJob !== jobId) { Plotly.purge(graph); return; }
                graph.on("plotly_click", event => {
                    if (!valid(ticket) || currentJob !== jobId) return;
                    const point = event.points?.[0]?.customdata; if (!point) return;
                    const image = node("img"), link = node("a", "Open image →");
                    image.src = `/api/hosted/analysis/jobs/${jobId}/images/${encodeURIComponent(point.hosted_identity.id)}/media`; image.alt = point.filename;
                    link.href = `/annotate?image=${encodeURIComponent(point.hosted_identity.id)}`;
                    selected.replaceChildren(image, node("strong", point.filename), node("p", point.kind === "candidate" ? "Incoming image · awaiting annotation and approval" : "Confirmed reference image"), link);
                });
                disposeGraph = () => Plotly.purge(graph);
                content.append(node("small", measured.distribution.summary?.projection_fit_basis === "reference"
                    ? "These two axes were fitted on confirmed images only, so an Incoming image that differs from them can still appear inside the gray cloud. The selection uses the full descriptors; this plot is a view of them."
                    : "These two axes are fitted on confirmed and Incoming images together, each set weighted equally. The selection uses the full descriptors; two axes cannot show every difference."));
            }
            const grid = node("div"); grid.className = "hosted-caption-proposals"; content.append(grid);
            let offset = 0;
            function page() {
                grid.querySelector("button")?.remove();
                for (const item of items.slice(offset, offset + 24)) {
                    if (!item.hosted_identity) continue;
                    const card = node("article"), image = node("img"), link = node("a", "Inspect and annotate →"), thumb = node("div");
                    image.src = `/api/hosted/analysis/jobs/${jobId}/images/${encodeURIComponent(item.hosted_identity.id)}/media`; image.alt = item.filename; image.loading = "lazy";
                    link.href = `/annotate?image=${encodeURIComponent(item.hosted_identity.id)}`;
                    thumb.className = "hosted-diversity-thumb"; thumb.append(image); card.className = "hosted-diversity-card";
                    if (objectAware && item.detections?.length && item.width > 0 && item.height > 0) drawDetections(thumb, item);
                    const unranked = summary.novelty_cutoff_mode === "keep_fraction" || !summary.novelty_cutoff_mode;
                    const lines = [];
                    let title;
                    if (item.descriptor_failed) { title = "Could not be measured"; lines.push("The descriptor for this image was empty."); }
                    else if (objectAware) {
                        const why = {scene: "new scene", objects: "new objects", both: "new scene and new objects"}[item.suggestion_reason];
                        title = item.keep ? `Suggested addition · rank ${item.rank}${why ? ` · ${why}` : ""}` : unranked ? "Lower priority in this selection" : "Not suggested · too close to what is already covered";
                        const detected = item.object_score !== null && item.object_score !== undefined;
                        lines.push(detected ? `Whole image ${times(item.scene_score)} · Objects ${times(item.object_score)} · Mixed ${times(item.combined_score)}` : `Whole image ${times(item.scene_score)}`);
                        lines.push(detected ? `${count(item.detection_count, "detected box", "detected boxes")}${item.confident_detection_total > item.detection_count ? ` of ${item.confident_detection_total} confident ones` : ""}` : "No confident detections — scored on the whole image only");
                        if (!item.keep && Number.isFinite(item.coverage_combined_score) && item.coverage_combined_score < item.combined_score - 0.05) lines.push(`${times(item.coverage_combined_score)} once the earlier suggestions are counted`);
                    } else {
                        // Two different distances: to the nearest confirmed image, and to the
                        // nearest of confirmed images plus the suggestions made before this one.
                        const novelty = Number.isFinite(item.reference_novelty_score) ? item.reference_novelty_score : Number(item.diversity_score);
                        const inSpacings = value => spacing > 0 ? ` (${times(value / spacing)})` : "";
                        title = item.keep ? `Suggested addition · rank ${item.rank}` : unranked ? "Lower priority in this selection" : "Not suggested · too close to what is already covered";
                        lines.push(`From nearest confirmed image: ${novelty.toFixed(3)}${inSpacings(novelty)}`);
                        if (Number.isFinite(item.coverage_score)) lines.push(`From confirmed and earlier suggestions: ${item.coverage_score.toFixed(3)}${inSpacings(item.coverage_score)}`);
                    }
                    card.append(thumb, node("strong", title), ...lines.map(line => node("p", line)), node("small", item.filename), link); grid.append(card);
                }
                offset += 24; if (offset < items.length) act(grid, "Show more incoming images", page);
            }
            page();
        } else if (job.consumer === "salad_training") {
            const head = result.result?.summary || result.summary || {};
            content.append(node("p", `SALAD training complete${head.label ? ": " + head.label : ""}. The weights and training settings are retained with this snapshot.`));
            act(content, "Register descriptor in Analysis presets", () => { dialog.close(); document.getElementById("hostedProfiles").click(); });
        } else if (job.consumer === "dqe_review") {
            content.append(node("p", "Qwen's visual review is a proposal. Inspect the image and its evidence before making a correction."));
            const pre = node("pre", JSON.stringify(result.result || result, null, 2)); pre.className = "hosted-dqe-evidence"; content.append(pre);
        } else {
            content.append(node("p", "The completed model, logs and recipe are retained with this snapshot."));
            // Training runs record the train/validation split they used.
            const split = result.run_split;
            const placed = split ? split.train_images + split.validation_images + split.test_images - split.images_split_for_run : 0;
            if (split) content.append(node("p", `This run trained on ${count(split.train_images, "image")} and validated on ${count(split.validation_images, "image")}${split.test_images ? `, leaving ${count(split.test_images, "test image")} out` : ""}. `
                + (placed > 0 ? `${count(placed, "image")} kept the split set on the dataset; the other ${count(split.images_split_for_run, "image")} ${split.images_split_for_run === 1 ? "was" : "were"} split for this run only.`
                    : "The dataset has no splits, so this run chose them; the dataset is not changed.")));
            else if (trainingTasks.has(job.consumer)) content.append(node("p", "This run used the splits set on the dataset."));
            // Trainers fall back to the CPU when the configured GPU is not available; say where it ran.
            const device = (result.status?.logs || []).map(entry => String(entry?.message || "")).find(message => message.startsWith("Training device:"));
            if (device) content.append(node("p", `${device}.`));
            if (job.consumer === "clip_training") classifierScores(result);
            if (installable[job.consumer]) await installDetector(job, jobId, ticket);
            if (!valid(ticket) || currentJob !== jobId) return;
        }
        const download = node("a", "Download result and provenance"); download.href = `/api/hosted/analysis/jobs/${jobId}/result`; download.download = `${job.consumer}-${jobId}.json`; content.append(download);
    }
    // Detected boxes over a result thumbnail, fitted like the image (object-fit: contain).
    // The newest objects, which set the image's object score, are drawn last and stronger.
    function drawDetections(thumb, item) {
        const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg");
        svg.setAttribute("viewBox", `0 0 ${item.width} ${item.height}`); svg.setAttribute("aria-hidden", "true");
        for (const top of [false, true]) for (const box of item.detections) {
            if (Boolean(box.top) !== top || box.bbox?.length !== 4) continue;
            const rect = document.createElementNS(NS, "rect"), label = document.createElementNS(NS, "title");
            rect.setAttribute("x", box.bbox[0]); rect.setAttribute("y", box.bbox[1]); rect.setAttribute("width", box.bbox[2]); rect.setAttribute("height", box.bbox[3]);
            if (top) rect.setAttribute("class", "newest");
            label.textContent = `${box.class_name || "object"} · confidence ${Number(box.score).toFixed(2)} · ${Number(box.novelty) >= 10 ? Number(box.novelty).toFixed(0) : Number(box.novelty).toFixed(1)}× typical spacing from the nearest confirmed box`;
            rect.append(label); svg.append(rect);
        }
        thumb.append(svg);
    }
    // How well the class predictor named each class on validation boxes it did not train on.
    function classifierScores(result) {
        const measured = result.artifacts || {}, rows = (measured.per_class_metrics || []).filter(row => !String(row.label).startsWith("__bg_"));
        const backgrounds = (measured.background_classes || []).length;
        if (measured.device) content.append(node("p", `Training device: ${measured.device}${measured.encoder_model ? ` · image encoder ${measured.encoder_model}` : ""}.`));
        if (Number.isFinite(measured.accuracy)) content.append(node("p", `On the validation boxes, which it did not train on, it named ${Math.round(measured.accuracy * 1000) / 10}% correctly${backgrounds ? ", counting the empty-ground samples it also learned" : ""}.`));
        if (backgrounds) content.append(node("p", `It also learned ${count(backgrounds, "kind")} of empty ground from areas sampled away from the boxes. Auto Class still always proposes one of the dataset's classes.`));
        if (!rows.length) return;
        const table = node("table"), head = node("tr");
        for (const title of ["Class", "Validation boxes", "Named correctly (recall)", "Correct when named (precision)"]) head.append(node("th", title));
        table.append(head);
        const percent = value => Number.isFinite(value) ? `${Math.round(value * 1000) / 10}%` : "—";
        for (const row of rows) {
            const line = node("tr");
            for (const value of [String(row.label), String(row.support ?? "—"), percent(row.recall), percent(row.precision)]) line.append(node("td", value));
            table.append(line);
        }
        table.className = "hosted-classifier-scores"; content.append(node("h4", "Per class"), table);
    }
    // The server installs the exact weights this run published; making it the
    // dataset's detector or class predictor is a separate choice in Tools & models.
    async function installDetector(job, jobId, ticket) {
        const target = installable[job.consumer];
        const box = node("section"), status = node("p"); status.className = "dialog-notice"; status.setAttribute("role", "status");
        box.append(node("h4", `Use as a ${target.noun}`)); content.append(box);
        const catalog = await api("/tools/catalog");
        if (!valid(ticket) || currentJob !== jobId) return;
        const offer = (modelId) => act(box, `Set as this dataset's ${target.noun}…`, () => { dialog.close(); window.TatorHostedTools?.open({[target.kind]: modelId}); });
        const installed = (catalog.models || []).find(model => model.source?.analysis_job_id === jobId);
        if (installed) { box.append(node("p", `Installed as ${target.noun} ${installed.model_id}. The dataset uses it only after you choose it in Tools & models.`)); offer(installed.model_id); return; }
        box.append(node("p", `Install the weights this run produced as a ${target.noun} model. The dataset keeps its current ${target.noun} until you choose the new one and check how its labels link to the dataset's classes.`));
        // Default name: dataset name, model type and the day the run finished.
        const taken = new Set([...(catalog.models || []).map(model => model.model_id), ...(catalog.available_to_install || [])]);
        const finished = new Date((job.updated_at || job.created_at) * 1000), pad = value => String(value).padStart(2, "0");
        const base = `${(app.datasetName || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80) || "dataset"}-${target.short}-${finished.getFullYear()}-${pad(finished.getMonth() + 1)}-${pad(finished.getDate())}`;
        let suggestion = base;
        for (let index = 2; taken.has(suggestion); index++) suggestion = `${base}-${index}`;
        const fields = node("div"); fields.className = "hosted-analysis-parameters"; box.append(fields);
        const name = field(fields, "Model name", node("input")); name.value = suggestion; name.maxLength = 128; name.spellcheck = false;
        box.append(status);
        const install = node("button", `Install as ${target.noun}`); install.type = "button"; box.append(install);
        install.onclick = async () => {
            if (!valid(ticket) || currentJob !== jobId) return;
            const modelId = name.value.trim();
            status.textContent = ""; status.dataset.error = "false";
            if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(modelId)) { status.textContent = "Name the model with up to 128 letters, digits, dots, dashes or underscores, starting with a letter or digit."; status.dataset.error = "true"; return; }
            if (!window.confirm(`Install the weights of this ${operationNames[job.consumer]} run as ${target.noun} "${modelId}"?\n\nThe dataset keeps its current ${target.noun} until you choose this one.`)) return;
            install.disabled = name.disabled = true;
            try {
                const done = await api("/tools/models/from-analysis", {analysis_job_id: jobId, model_id: modelId, operation_id: crypto.randomUUID()});
                if (!valid(ticket) || currentJob !== jobId) return;
                fields.remove(); install.remove();
                status.textContent = `Installed as ${target.noun} ${done.model_id}, with ${count(done.labels.length, "label")}: ${done.labels.join(", ")}.`;
                offer(done.model_id);
            } catch (problem) {
                if (problem.stale || !valid(ticket) || currentJob !== jobId) return;
                status.textContent = problem.message; status.dataset.error = "true";
                install.disabled = name.disabled = false;
            }
        };
    }
    let disposeGraph = null;
    async function showGraph(jobId, ticket) {
        disposeGraph?.(); disposeGraph = null;
        const cleanup = await window.TatorHostedDQE({app, jobId, datasetId, container: content,
            valid: () => valid(ticket) && currentJob === jobId, report: error});
        if (valid(ticket) && currentJob === jobId) disposeGraph = cleanup;
        else cleanup?.();
    }
    let openedLink = false;
    window.addEventListener("tator:hosted-workspace", async () => {
        const query = new URLSearchParams(location.search), jobId = query.get("analysis");
        if (openedLink || !jobId || app.session?.user.role !== "admin") return;
        openedLink = true;
        try {
            const job = await api(`/analysis/jobs/${encodeURIComponent(jobId)}`);
            // Open the result in its own dataset, and keep the address in step with it.
            await app.selectDataset(job.dataset_id);
            app.dropRouteParams?.("analysis", "panel");
            if (query.get("panel") === "profiles") document.getElementById("hostedProfiles")?.click();
            else { await open(job.consumer); await showResult(jobId, epoch); }
        } catch (e) { app.dropRouteParams?.("analysis", "panel"); if (!e.stale) app.notice(e.message, true); }
    });
    window.TatorHostedAnalysis = {open};
    window.addEventListener("tator:caption-export", () => {
        if (app.session?.user.role !== "admin") return;
        const ticket = epoch + 1;
        open("caption_export").catch(e => { if (valid(ticket) && !e.stale) error(e); });
    });
    dialog.addEventListener("close", () => { ++epoch; clearTimeout(timer); disposeGraph?.(); disposeGraph = null; });
    window.addEventListener("tator:hosted-session", () => {
        if (app.session?.user.role !== "admin") { ++epoch; clearTimeout(timer); dialog.close(); controls.replaceChildren(); history.replaceChildren(); content.replaceChildren(); }
    });
})();
