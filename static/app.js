(function () {
    "use strict";

    const form = document.getElementById("search-form");
    const queryInput = document.getElementById("query-input");
    const clearBtn = document.getElementById("clear-btn");
    const searchBtn = document.getElementById("search-btn");
    const statusMsg = document.getElementById("status-msg");
    const resultsEl = document.getElementById("results");

    const DEFAULT_STATUS = "Masukkan keahlian, pengalaman, atau posisi pekerjaan yang Anda cari.";

    function escapeHtml(str) {
        return String(str ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function updateClearButton() {
        clearBtn.classList.toggle("hidden", !queryInput.value.length);
    }

    function renderResults(items) {
        statusMsg.textContent = `Menampilkan ${items.length} lowongan paling sesuai:`;

        resultsEl.innerHTML = items
            .map((item) => {
                const scoreLabel = Number(item.score_pct || 0).toFixed(1);
                const desc = String(item.description || "");
                const needsClamp = desc.length > 240;

                const subParts = [item.category, item.job_type, item.experience_level]
                    .filter((v) => v && v !== "Tidak dicantumkan")
                    .map(escapeHtml);
                if (item.salary_range && item.salary_range !== "Tidak dicantumkan") {
                    subParts.push(escapeHtml(item.salary_range));
                }

                const terms = (item.shared_terms || []).slice(0, 4);
                const termsHtml = terms.length
                    ? `<div class="job-terms">Kata cocok: ${terms
                          .map((t) => `<code>${escapeHtml(t.feature)}</code>`)
                          .join(" ")}</div>`
                    : "";

                return `
                    <article class="job-item">
                        <div class="job-header">
                            <h2 class="job-title">${escapeHtml(item.title)}</h2>
                            <span class="job-score">Cocok ${scoreLabel}%</span>
                        </div>
                        <div class="job-meta"><strong>${escapeHtml(item.company)}</strong> &middot; ${escapeHtml(item.location)}</div>
                        <div class="job-submeta">${subParts.join(" &middot; ")}</div>
                        <p class="job-desc ${needsClamp ? "clamped" : ""}">${escapeHtml(desc)}</p>
                        ${needsClamp ? '<button type="button" class="toggle-desc-btn">Selengkapnya</button>' : ""}
                        ${termsHtml}
                    </article>
                `;
            })
            .join("");
    }

    async function searchJobs(rawQuery) {
        const query = rawQuery.trim();
        if (!query) {
            statusMsg.textContent = DEFAULT_STATUS;
            resultsEl.innerHTML = "";
            return;
        }

        searchBtn.disabled = true;
        searchBtn.textContent = "Mencari...";
        statusMsg.textContent = "Mencari lowongan yang sesuai...";

        try {
            const res = await fetch("/api/recommend", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query }),
            });
            const data = await res.json();
            const items = data.results || [];

            if (!items.length) {
                statusMsg.textContent = "Tidak ditemukan lowongan yang cocok. Coba kata kunci lain dalam Bahasa Indonesia.";
                resultsEl.innerHTML = "";
            } else {
                renderResults(items);
            }
        } catch (err) {
            statusMsg.textContent = "Gagal terhubung ke server lokal. Pastikan app.py sedang berjalan.";
            resultsEl.innerHTML = "";
        } finally {
            searchBtn.disabled = false;
            searchBtn.textContent = "Cari";
        }
    }

    queryInput.addEventListener("input", updateClearButton);

    clearBtn.addEventListener("click", () => {
        queryInput.value = "";
        updateClearButton();
        statusMsg.textContent = DEFAULT_STATUS;
        resultsEl.innerHTML = "";
        queryInput.focus();
    });

    form.addEventListener("submit", (e) => {
        e.preventDefault();
        searchJobs(queryInput.value);
    });

    resultsEl.addEventListener("click", (e) => {
        const btn = e.target.closest(".toggle-desc-btn");
        if (!btn) return;
        const descEl = btn.previousElementSibling;
        if (!descEl) return;
        const isClamped = descEl.classList.toggle("clamped");
        btn.textContent = isClamped ? "Selengkapnya" : "Tutup";
    });
})();
