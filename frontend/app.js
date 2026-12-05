const state = {
  selectedCandidateId: null,
  candidates: [],
};

const healthPill = document.getElementById("healthPill");
const searchHealthBadge = document.getElementById("searchHealthBadge");
const rebuildIndexBtn = document.getElementById("rebuildIndexBtn");
const searchForm = document.getElementById("searchForm");
const searchQueryInput = document.getElementById("searchQueryInput");
const searchModeSelect = document.getElementById("searchModeSelect");
const topKInput = document.getElementById("topKInput");
const searchBtn = document.getElementById("searchBtn");
const searchBanner = document.getElementById("searchBanner");
const searchResults = document.getElementById("searchResults");

const uploadForm = document.getElementById("uploadForm");
const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const processAllBtn = document.getElementById("processAllBtn");
const refreshBtn = document.getElementById("refreshBtn");
const statusBanner = document.getElementById("statusBanner");
const candidateCount = document.getElementById("candidateCount");
const candidateList = document.getElementById("candidateList");
const selectedFilename = document.getElementById("selectedFilename");
const inspectorEmpty = document.getElementById("inspectorEmpty");
const inspectorBody = document.getElementById("inspectorBody");
const textTab = document.getElementById("textTab");
const sectionsTab = document.getElementById("sectionsTab");
const chunksTab = document.getElementById("chunksTab");

function showBanner(message, type = "success", target = statusBanner) {
  target.textContent = message;
  target.className = `banner ${type}`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function checkHealth() {
  try {
    const data = await apiJson("/health");
    healthPill.textContent = `Connected · DB: ${data.database || "chromadb"}`;
    healthPill.classList.add("ok");
  } catch {
    healthPill.textContent = "Backend unreachable";
    healthPill.classList.remove("ok");
  }
}

async function loadSearchHealth() {
  try {
    const h = await apiJson("/search/health");
    searchHealthBadge.textContent =
      `Indexed: ${h.indexed_candidates} candidate(s), ${h.stored_chunks} chunk(s) · BM25: ${h.bm25_index_status}`;
  } catch {
    searchHealthBadge.textContent = "Search health unavailable";
  }
}

async function loadCandidates() {
  try {
    const data = await apiJson("/resumes");
    state.candidates = data.candidates || [];
    candidateCount.textContent = data.total ?? state.candidates.length;
    renderCandidateList();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

function renderCandidateList() {
  if (!state.candidates.length) {
    candidateList.innerHTML = `<p class="empty-state">No resumes uploaded yet.</p>`;
    return;
  }

  candidateList.innerHTML = state.candidates
    .map((c) => {
      const isSelected = c.id === state.selectedCandidateId;
      const ts = new Date(c.upload_timestamp).toLocaleString();
      return `
        <div class="candidate-item ${isSelected ? "selected" : ""}">
          <div class="candidate-title">${escapeHtml(c.original_filename)}</div>
          <div class="candidate-meta">
            <span class="badge ${escapeHtml(c.extraction_status)}">${escapeHtml(c.extraction_status)}</span>
            · ${c.total_pages} page(s) · ${escapeHtml(ts)}
          </div>
          <div class="actions-row">
            <button class="btn btn-outline btn-sm" onclick="selectCandidate('${c.id}')">Inspect</button>
            <button class="btn btn-secondary btn-sm" onclick="processCandidate('${c.id}')">Process</button>
            <button class="btn btn-danger btn-sm" onclick="deleteCandidate('${c.id}')">Delete</button>
          </div>
        </div>
      `;
    })
    .join("");
}

window.selectCandidate = async function selectCandidate(candidateId) {
  state.selectedCandidateId = candidateId;
  renderCandidateList();

  const match = state.candidates.find((c) => c.id === candidateId);
  selectedFilename.textContent = match ? match.original_filename : candidateId;
  inspectorEmpty.classList.add("hidden");
  inspectorBody.classList.remove("hidden");

  textTab.innerHTML = `<p class="muted">Loading extracted text...</p>`;
  sectionsTab.innerHTML = `<p class="muted">Loading detected sections...</p>`;
  chunksTab.innerHTML = `<p class="muted">Loading ChromaDB chunks...</p>`;

  try {
    const [detail, sections, chunks] = await Promise.all([
      apiJson(`/resumes/${candidateId}`),
      apiJson(`/resumes/${candidateId}/sections`),
      apiJson(`/resumes/${candidateId}/chunks`),
    ]);
    renderTextTab(detail);
    renderSectionsTab(sections);
    renderChunksTab(chunks);
  } catch (err) {
    showBanner(err.message, "error");
  }
};

function renderTextTab(detail) {
  const pagesHtml = (detail.pages || [])
    .map(
      (p) => `
      <div class="item-card">
        <div class="item-card-header">
          <strong>Page ${p.page_number}</strong>
        </div>
        <pre class="text-block">${escapeHtml(p.page_text || "(empty page)")}</pre>
      </div>`
    )
    .join("");

  textTab.innerHTML = `
    <div class="item-card">
      <div class="item-card-header">
        <strong>Cleaned Text</strong>
        <span class="muted">SHA-256: <code>${escapeHtml(detail.file_hash.slice(0, 16))}...</code></span>
      </div>
      <pre class="text-block">${escapeHtml(detail.cleaned_text || "(no extractable text)")}</pre>
    </div>
    ${pagesHtml}
  `;
}

function renderSectionsTab(sectionsData) {
  const sections = sectionsData.sections || [];
  if (!sections.length) {
    sectionsTab.innerHTML = `<p class="empty-state">No sections detected.</p>`;
    return;
  }

  sectionsTab.innerHTML = sections
    .map(
      (s) => `
      <div class="item-card">
        <div class="item-card-header">
          <span class="badge section">${escapeHtml(s.section_name)}</span>
          <span class="muted">Order #${s.section_order} · Pages ${s.page_start}-${s.page_end} · ${s.word_count} words</span>
        </div>
        <pre class="text-block">${escapeHtml(s.content)}</pre>
      </div>`
    )
    .join("");
}

function renderChunksTab(chunksData) {
  const chunks = chunksData.chunks || [];
  if (!chunks.length) {
    chunksTab.innerHTML = `
      <p class="empty-state">
        No chunks stored in ChromaDB yet. Click <strong>Process</strong> on this candidate to run semantic chunking and local embedding generation.
      </p>`;
    return;
  }

  chunksTab.innerHTML = `
    <p class="muted" style="margin-top:0;">Retrieved ${chunks.length} chunk(s) from ChromaDB collection <code>resume_chunks</code> via <code>candidate_id</code> metadata filtering.</p>
    ${chunks
      .map(
        (ch) => `
        <div class="item-card">
          <div class="item-card-header">
            <span class="badge section">${escapeHtml(ch.metadata.section_name)}</span>
            <span class="muted">
              Chunk #${ch.metadata.chunk_order} · Pages ${ch.metadata.page_start}-${ch.metadata.page_end}
              · ${ch.metadata.word_count} words · Dim: ${ch.embedding_dimension ?? "N/A"}
            </span>
          </div>
          <div class="muted" style="font-size:0.75rem; margin-bottom:6px;">
            ID: <code>${escapeHtml(ch.chunk_id)}</code>
          </div>
          <pre class="text-block">${escapeHtml(ch.text)}</pre>
        </div>`
      )
      .join("")}
  `;
}

function renderSearchResults(data) {
  const results = data.results || [];
  if (!results.length) {
    searchResults.innerHTML = `<p class="empty-state">No matching candidates found for "${escapeHtml(data.query)}" (${escapeHtml(data.retrieval_mode)}).</p>`;
    return;
  }

  searchResults.innerHTML = `
    <p class="muted" style="margin:0;">
      Showing <strong>${results.length}</strong> of <strong>${data.total_candidates}</strong> candidate(s) · Mode: <code>${escapeHtml(data.retrieval_mode)}</code>
    </p>
    ${results
      .map((r) => {
        const matchedBadges = (r.matched_skills || [])
          .map((s) => `<span class="badge skill-matched">${escapeHtml(s)}</span>`)
          .join("");
        const missingBadges = (r.missing_skills || [])
          .map((s) => `<span class="badge skill-missing">missing: ${escapeHtml(s)}</span>`)
          .join("");
        const sectionBadges = (r.matching_sections || [])
          .map((sec) => `<span class="badge section">${escapeHtml(sec)}</span>`)
          .join("");
        const chunksHtml = (r.matching_chunks || [])
          .map(
            (ch) => `
            <div class="item-card" style="margin-bottom:6px;">
              <div class="item-card-header">
                <span class="badge section">${escapeHtml(ch.section)}</span>
                <span class="muted">Score: ${ch.retrieval_score} · Pages ${ch.page_start ?? 1}-${ch.page_end ?? 1}</span>
              </div>
              <pre class="text-block">${escapeHtml(ch.text)}</pre>
            </div>`
          )
          .join("");

        return `
          <div class="result-card">
            <div class="result-header">
              <div class="actions-row" style="align-items:center;">
                <span class="rank-pill">#${r.rank}</span>
                <strong>${escapeHtml(r.original_filename || r.candidate_id)}</strong>
                <span class="score-pill">Relevance: ${(r.relevance_score * 100).toFixed(1)}%</span>
              </div>
              <button class="btn btn-outline btn-sm" onclick="inspectFromSearch('${r.candidate_id}')">Inspect Candidate</button>
            </div>
            <div class="skill-row">
              ${matchedBadges}
              ${missingBadges}
              ${sectionBadges}
            </div>
            <div class="explanation-box">${escapeHtml(r.explanation)}</div>
            <details>
              <summary class="muted" style="cursor:pointer;">View ${r.matching_chunks.length} matching chunk(s)</summary>
              <div style="margin-top:8px;">${chunksHtml}</div>
            </details>
          </div>
        `;
      })
      .join("")}
  `;
}

window.inspectFromSearch = async function inspectFromSearch(candidateId) {
  await selectCandidate(candidateId);
  inspectorBody.scrollIntoView({ behavior: "smooth", block: "start" });
};

searchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = searchQueryInput.value.trim();
  if (!query) {
    showBanner("Please enter a search query.", "error", searchBanner);
    return;
  }

  const mode = searchModeSelect.value;
  const endpoint =
    mode === "vector"
      ? "/search/vector"
      : mode === "keyword"
      ? "/search/keyword"
      : "/search/resumes";

  const selectedSections = Array.from(
    document.querySelectorAll('input[name="sectionFilter"]:checked')
  ).map((el) => el.value);

  const payload = {
    query,
    top_k: Math.max(1, Math.min(100, Number(topKInput.value) || 10)),
  };
  if (selectedSections.length) {
    payload.filters = { sections: selectedSections };
  }

  searchBtn.disabled = true;
  searchBanner.classList.add("hidden");
  try {
    const data = await apiJson(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderSearchResults(data);
  } catch (err) {
    showBanner(err.message, "error", searchBanner);
  } finally {
    searchBtn.disabled = false;
  }
});

rebuildIndexBtn.addEventListener("click", async () => {
  rebuildIndexBtn.disabled = true;
  try {
    const data = await apiJson("/search/rebuild-index", { method: "POST" });
    showBanner(
      `BM25 index rebuilt: ${data.indexed_chunks} chunk(s) across ${data.indexed_candidates} candidate(s).`,
      "success",
      searchBanner
    );
    await loadSearchHealth();
  } catch (err) {
    showBanner(err.message, "error", searchBanner);
  } finally {
    rebuildIndexBtn.disabled = false;
  }
});

window.processCandidate = async function processCandidate(candidateId) {
  try {
    showBanner("Processing sections, semantic chunks, and local embeddings...", "success");
    const res = await apiJson(`/resumes/${candidateId}/process`, { method: "POST" });
    showBanner(
      `Processed "${res.original_filename}": ${res.total_sections} section(s), ${res.total_chunks} chunk(s), embedding dim ${res.embedding_dimension}.`,
      "success"
    );
    await Promise.all([selectCandidate(candidateId), loadSearchHealth()]);
  } catch (err) {
    showBanner(err.message, "error");
  }
};

window.deleteCandidate = async function deleteCandidate(candidateId) {
  try {
    await apiJson(`/resumes/${candidateId}`, { method: "DELETE" });
    showBanner(`Deleted candidate ${candidateId} and all ChromaDB records.`, "success");
    if (state.selectedCandidateId === candidateId) {
      state.selectedCandidateId = null;
      selectedFilename.textContent = "Select a candidate";
      inspectorBody.classList.add("hidden");
      inspectorEmpty.classList.remove("hidden");
    }
    await Promise.all([loadCandidates(), loadSearchHealth()]);
  } catch (err) {
    showBanner(err.message, "error");
  }
};

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = Array.from(fileInput.files || []);
  if (!files.length) {
    showBanner("Please select at least one PDF file.", "error");
    return;
  }

  uploadBtn.disabled = true;
  try {
    if (files.length === 1) {
      const formData = new FormData();
      formData.append("file", files[0]);
      const data = await apiJson("/resumes/upload", { method: "POST", body: formData });
      const msg =
        data.total_resumes_detected > 1
          ? data.message
          : `Uploaded "${data.original_filename}" (${data.extraction_status}, ${data.total_pages} page(s)).`;
      showBanner(msg, "success");
      await loadCandidates();
      await selectCandidate(data.candidate_id);
    } else {
      const formData = new FormData();
      files.forEach((f) => formData.append("files", f));
      const data = await apiJson("/resumes/bulk-upload", { method: "POST", body: formData });
      showBanner(`Bulk upload complete: ${data.succeeded} succeeded, ${data.failed} failed.`, data.failed ? "error" : "success");
      await loadCandidates();
    }
    fileInput.value = "";
  } catch (err) {
    showBanner(err.message, "error");
  } finally {
    uploadBtn.disabled = false;
  }
});

processAllBtn.addEventListener("click", async () => {
  processAllBtn.disabled = true;
  try {
    showBanner("Processing all eligible resumes...", "success");
    const data = await apiJson("/resumes/process-all", { method: "POST" });
    showBanner(
      `Process All finished: ${data.succeeded}/${data.total_resumes} succeeded, ${data.failed} failed.`,
      data.failed ? "error" : "success"
    );
    await loadSearchHealth();
    if (state.selectedCandidateId) {
      await selectCandidate(state.selectedCandidateId);
    }
  } catch (err) {
    showBanner(err.message, "error");
  } finally {
    processAllBtn.disabled = false;
  }
});

refreshBtn.addEventListener("click", () => {
  loadCandidates();
  loadSearchHealth();
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

checkHealth();
loadSearchHealth();
loadCandidates();
