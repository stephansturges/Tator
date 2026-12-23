/* Authenticated hosting adapter for reviewing one finished pruning analysis. */
(async () => {
    "use strict";
    // Follow the theme chosen in the dataset workspace (same stored keys); Dark when nothing is stored.
    try {
        const stored = localStorage.getItem("tator.themeMode"), root = document.documentElement;
        const mode = ["light", "pipboy"].includes(stored) ? stored : "dark";
        root.dataset.theme = mode;
        if (mode !== "light") root.classList.add("theme-dark");
        if (mode === "pipboy" && localStorage.getItem("tator.pipboyAccent") === "amber") root.dataset.pipboyAccent = "amber";
    } catch (_error) { /* storage unavailable: the page's own Dark default applies */ }
    const boot = window.TatorPruningBoot, notice = document.getElementById("hostedPruningNotice");
    let context, instance;
    // The recipe setup is hidden here (see [data-review-only]); its place offers a new server job.
    const host = document.getElementById("datasetPruning"), part = name => host.querySelector(`[data-pruning="${name}"]`);
    const node = (tag, cls, text) => { const item = document.createElement(tag); item.className = cls; item.textContent = text; return item; };
    const start = node("a", "pruning-download", "Start a new pruning analysis"), used = node("details", "pruning-disclosure", "");
    start.id = "hostedPruningStart"; start.href = "/?" + new URLSearchParams({ dataset: boot.dataset_id, tool: "pruning_job" });
    document.getElementById("pruningRulesTitle").textContent = "This analysis";
    for (const id of ["pruningQuantityTitle", "pruningReviewTitle"]) { const title = document.getElementById(id); title.textContent = title.textContent.replace(/^\d+\. /, ""); }
    used.append(node("summary", "", "Recipe used by this analysis"), part("components"), part("sizeDiagnostics"));
    part("run").before(start);
    part("status").after(node("p", "pruning-help", "This page reviews one finished analysis. Its recipe and matching rules are fixed. A new analysis runs as a server job on the images that are confirmed then."), used);
    part("status").textContent = "Loading the saved review …";
    const base = `/api/hosted/analysis/jobs/${encodeURIComponent(boot.job_id)}`;
    async function scopedFetch(url, options = {}) {
        const target = new URL(url, location.href);
        if (target.origin !== location.origin) throw new Error("Use this Tator server for pruning.");
        const headers = new Headers(options.headers);
        headers.set("x-tator-csrf", boot.csrf); headers.set("x-tator-instance", boot.instance_id);
        return fetch(target, { ...options, headers, credentials: "same-origin" });
    }
    async function json(path) {
        const response = await scopedFetch(path), value = await response.json();
        if (!response.ok) throw new Error(value.detail || value.error || "Could not load the analysis.");
        return value;
    }
    async function verify() {
        const session = await json("/api/hosted/session");
        if (session.user.user_id !== boot.user_id || session.instance_id !== boot.instance_id || session.csrf !== boot.csrf) {
            throw new Error("Your session changed. Reopen pruning from the dataset workspace.");
        }
    }
    try {
        const [job, meta] = await Promise.all([json(base), json(base + "/view")]);
        const dataset = await json(`/api/hosted/datasets/${encodeURIComponent(job.dataset_id)}`);
        context = { apiRoot: location.origin + base, backendId: `${boot.instance_id}:${boot.user_id}`, backendName: "the saved server analysis",
            annotationSource: { kind: "dataset", id: dataset.id }, revision: job.request.dataset_revision,
            datasetName: dataset.name, imageCount: job.confirmed_count, inventory: { image_count: job.confirmed_count } };
        if (job.stale) notice.textContent = "This analysis describes an earlier confirmed version. You can inspect it; run a new analysis before changing its removal plan.";
        instance = window.TatorDatasetPruning.create({ context: () => context, fetch: scopedFetch,
            initialJobId: meta.native_job_id, verifyBackend: verify,
            checkpoint: async () => {
                await verify();
                const current = await json(base);
                if (current.stale) throw new Error("The confirmed images changed after this analysis. Start a new pruning analysis to change or export a plan.");
            },
            getRecipe: () => job.request?.settings?.dqe_recipe || {},
        });
        await instance.activate();
    } catch (error) { notice.textContent = error.message; notice.dataset.error = "true"; part("status").textContent = "The saved review did not load."; }
    window.addEventListener("pagehide", () => instance?.destroy(), { once: true });
})();
