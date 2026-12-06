(function () {
    "use strict";

    const form = document.getElementById("search-form");
    const queryInput = document.getElementById("query-input");
    const clearBtn = document.getElementById("clear-btn");
    const searchBtn = document.getElementById("search-btn");
    const resultsHeader = document.getElementById("results-header");
    const statusMsg = document.getElementById("status-msg");
    const emptyState = document.getElementById("empty-state");
    const emptyTitle = document.getElementById("empty-title");
    const emptyDesc = document.getElementById("empty-desc");
    const resultsEl = document.getElementById("results");
    const exampleBtns = document.querySelectorAll(".example-btn");

    const DEFAULT_EMPTY_TITLE = "Mulai Cari Lowongan yang Cocok";
    const DEFAULT_EMPTY_DESC = "Ketik keahlian atau pengalaman Anda di kolom pencarian, atau pilih salah satu contoh di atas.";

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

    function setActiveExample(query) {
        exampleBtns.forEach((btn) => {
            btn.classList.toggle("active", (btn.dataset.query || "") === query);
        });
    }

    function showEmptyState(title, desc) {
        emptyTitle.textContent = title;
        emptyDesc.textContent = desc;
        emptyState.classList.remove("hidden");
        resultsHeader.classList.add("hidden");
        resultsEl.innerHTML = "";
    }

    function renderResults(items) {
        emptyState.classList.add("hidden");
        resultsHeader.classList.remove("hidden");
        statusMsg.textContent = `Ditemukan ${items.length} lowongan kerja yang paling sesuai`;

        resultsEl.innerHTML = items
            .map((item, idx) => {
                const rank = idx + 1;
                const scorePct = Number(item.score_pct || 0);
                const scoreLabel = scorePct.toFixed(1);
                const barWidth = Math.min(100, Math.max(8, scorePct * 2.2));
                const desc = String(item.description || "");
                const needsClamp = desc.length > 220;
                const salaryHtml =
                    item.salary_range && item.salary_range !== "Tidak dicantumkan"
                        ? `<span class="card-salary">${escapeHtml(item.salary_range)}</span>`
                        : "";
                const terms = (item.shared_terms || []).slice(0, 3);
                const kwHtml = terms.length
                    ? `<div class="kw-footer"><span class="kw-label">Kata cocok:</span>${terms
                          .map((t) => `<span class="kw-pill">${escapeHtml(t.feature)}</span>`)
                          .join("")}</div>`
                    : "";

                return `
                    <article class="card ${rank === 1 ? "card-top-match" : ""}" style="animation-delay: ${idx * 45}ms;">
                        <div class="card-meta-top">
                            <div class="badge-group">
                                <span class="rank-pill">#${rank}</span>
                                <span class="cat-pill">${escapeHtml(item.category)}</span>
                            </div>
                            <div class="score-wrap">
                                <span class="score-text">${scoreLabel}% cocok</span>
                                <div class="score-bar"><div class="score-fill" style="width:${barWidth.toFixed(1)}%"></div></div>
                            </div>
                        </div>
                        <h3 class="card-title">${escapeHtml(item.title)}</h3>
                        <div class="card-company">${escapeHtml(item.company)} &middot; ${escapeHtml(item.location)}</div>
                        ${salaryHtml}
                        <p class="card-desc ${needsClamp ? "clamped" : ""}">${escapeHtml(desc)}</p>
                        ${needsClamp ? '<button type="button" class="read-more-btn">Selengkapnya</button>' : ""}
                        ${kwHtml}
                    </article>
                `;
            })
            .join("");
    }

    async function searchRecommendations(rawQuery) {
        const query = rawQuery.trim();
        if (!query) {
            showEmptyState(DEFAULT_EMPTY_TITLE, DEFAULT_EMPTY_DESC);
            return;
        }

        searchBtn.disabled = true;
        searchBtn.textContent = "Mencari...";

        try {
            const res = await fetch("/api/recommend", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query }),
            });
            const data = await res.json();
            const items = data.results || [];

            if (!items.length) {
                showEmptyState(
                    "Tidak Ada Lowongan yang Cocok",
                    "Coba gunakan kata kunci keahlian atau posisi pekerjaan lain dalam Bahasa Indonesia."
                );
            } else {
                renderResults(items);
            }
        } catch (err) {
            showEmptyState(
                "Gagal Memuat Rekomendasi",
                "Terjadi gangguan koneksi ke server lokal. Silakan coba lagi."
            );
        } finally {
            searchBtn.disabled = false;
            searchBtn.textContent = "Cari Lowongan";
        }
    }

    queryInput.addEventListener("input", () => {
        updateClearButton();
        setActiveExample(queryInput.value.trim());
    });

    clearBtn.addEventListener("click", () => {
        queryInput.value = "";
        updateClearButton();
        setActiveExample("");
        showEmptyState(DEFAULT_EMPTY_TITLE, DEFAULT_EMPTY_DESC);
        queryInput.focus();
    });

    form.addEventListener("submit", (e) => {
        e.preventDefault();
        searchRecommendations(queryInput.value);
    });

    exampleBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
            const q = btn.dataset.query || "";
            queryInput.value = q;
            updateClearButton();
            setActiveExample(q);
            searchRecommendations(q);
        });
    });

    resultsEl.addEventListener("click", (e) => {
        const btn = e.target.closest(".read-more-btn");
        if (!btn) return;
        const descEl = btn.previousElementSibling;
        if (!descEl) return;
        const isClamped = descEl.classList.toggle("clamped");
        btn.textContent = isClamped ? "Selengkapnya" : "Ringkas";
    });
})();
