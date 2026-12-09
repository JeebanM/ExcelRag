/**
 * Reusable FastAPI client for ExcelRAG.
 * All data is fetched directly from backend endpoints without hardcoded fallbacks.
 */

export class ApiError extends Error {
  constructor(message, status, detail = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const contentType = response.headers.get("content-type") || "";
  let body = null;
  if (contentType.includes("application/json")) {
    body = await response.json();
  } else {
    const text = await response.text();
    body = text ? { detail: text } : null;
  }

  if (!response.ok) {
    const message =
      (body && typeof body.detail === "string" && body.detail) ||
      `Request failed with status ${response.status}`;
    throw new ApiError(message, response.status, body);
  }

  return body;
}

export function fetchHealth() {
  return request("/api/health");
}

export function fetchDriveStatus() {
  return request("/api/drive/status");
}

export function fetchOAuthLoginUrl() {
  return request("/api/drive/oauth/login?redirect=false");
}

export function disconnectDriveOAuth() {
  return request("/api/drive/oauth/disconnect", { method: "POST" });
}

export function saveDriveFolderConfig(folderId) {
  return request("/api/drive/config", {
    method: "PUT",
    body: JSON.stringify({ folder_id: folderId }),
  });
}

export function syncGoogleDrive() {
  return request("/api/drive/sync", { method: "POST" });
}

export function createDriveFolder(
  folderName = "ExcelRAG Source Files",
  saveAsActive = true
) {
  return request("/api/drive/folder/create", {
    method: "POST",
    body: JSON.stringify({
      folder_name: folderName,
      save_as_active: saveAsActive,
    }),
  });
}

export function migrateLocalToDrive({
  folderId = null,
  createFolderIfMissing = false,
  folderName = "ExcelRAG Source Files",
  deleteLocalAfterVerify = false,
} = {}) {
  return request("/api/drive/migrate-local", {
    method: "POST",
    body: JSON.stringify({
      folder_id: folderId,
      create_folder_if_missing: createFolderIfMissing,
      folder_name: folderName,
      delete_local_after_verify: deleteLocalAfterVerify,
    }),
  });
}

export function cleanupLocalVerifiedFiles(confirm = false) {
  return request("/api/drive/cleanup-local", {
    method: "POST",
    body: JSON.stringify({ confirm }),
  });
}

export function fetchDriveFiles({ includeDeleted = true, limit = 500 } = {}) {
  const params = new URLSearchParams();
  params.set("include_deleted", String(includeDeleted));
  params.set("limit", String(limit));
  return request(`/api/drive/files?${params.toString()}`);
}

export function fetchIngestionLogs({ limit = 100, action = "", status = "" } = {}) {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (action) params.set("action", action);
  if (status) params.set("status", status);
  return request(`/api/ingestion/logs?${params.toString()}`);
}

export function retryFailedDriveFiles() {
  return request("/api/drive/retry-failed", { method: "POST" });
}

export function generateSampleFiles() {
  return request("/api/ingestion/generate-sample", { method: "POST" });
}

export function syncLocalDirectory() {
  return request("/api/ingestion/sync-local", { method: "POST" });
}

export function fetchIngestionStatus() {
  return request("/api/ingestion/status");
}

export function fetchIndexedRecords({
  startDate = "",
  endDate = "",
  limit = 50,
  offset = 0,
} = {}) {
  const params = new URLSearchParams();
  if (startDate) params.set("start_date", startDate);
  if (endDate) params.set("end_date", endDate);
  params.set("limit", String(limit));
  params.set("offset", String(offset));
  return request(`/api/records?${params.toString()}`);
}

export function submitFinancialQuery(query, enableLlmPhrasing = true) {
  return request("/api/query", {
    method: "POST",
    body: JSON.stringify({ query, enable_llm_phrasing: enableLlmPhrasing }),
  });
}

export function fetchTokenAnalytics({
  limit = 50,
  status = "",
  search = "",
} = {}) {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (status) params.set("status", status);
  if (search) params.set("search", search);
  return request(`/api/analytics?${params.toString()}`);
}

export function fetchLLMUsage({
  startDate = "",
  endDate = "",
  model = "",
  operationType = "",
  status = "",
  limit = 100,
} = {}) {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (startDate) params.set("start_date", startDate);
  if (endDate) params.set("end_date", endDate);
  if (model) params.set("model", model);
  if (operationType) params.set("operation_type", operationType);
  if (status) params.set("status", status);
  return request(`/api/llm/usage?${params.toString()}`);
}

// --- Dynamic Pipeline Settings & Monitoring APIs ---

export function fetchPipelineConfig() {
  return request("/api/pipeline/config");
}

export function savePipelineConfig(config, { note = null, confirmReindex = false } = {}) {
  return request("/api/pipeline/config", {
    method: "PUT",
    body: JSON.stringify({
      config,
      note,
      confirm_reindex: confirmReindex,
    }),
  });
}

export function resetPipelineConfig(profile = "balanced") {
  return request("/api/pipeline/config/reset", {
    method: "POST",
    body: JSON.stringify({ profile }),
  });
}

export function previewProfilePreset(profile) {
  return request("/api/pipeline/config/profile", {
    method: "POST",
    body: JSON.stringify({ profile }),
  });
}

export function validatePipelineConfig(config) {
  return request("/api/pipeline/config/validate", {
    method: "POST",
    body: JSON.stringify(config),
  });
}

export function exportPipelineConfig() {
  return request("/api/pipeline/config/export", { method: "POST" });
}

export function importPipelineConfig(config, { note = null, confirmReindex = false } = {}) {
  return request("/api/pipeline/config/import", {
    method: "POST",
    body: JSON.stringify({ config, note, confirm_reindex: confirmReindex }),
  });
}

export function fetchPipelineConfigHistory(limit = 30) {
  return request(`/api/pipeline/config/history?limit=${limit}`);
}

export function activatePipelineConfigVersion(version, { confirmReindex = false } = {}) {
  return request(`/api/pipeline/config/activate/${version}`, {
    method: "POST",
    body: JSON.stringify({ confirm_reindex: confirmReindex }),
  });
}

export function updateGeminiApiKey(apiKey) {
  return request("/api/pipeline/api-key", {
    method: "PUT",
    body: JSON.stringify({ api_key: apiKey }),
  });
}

export function testGeminiConnection() {
  return request("/api/pipeline/test-connection", { method: "POST" });
}

export function testGeminiModel(model) {
  return request("/api/pipeline/test-model", {
    method: "POST",
    body: JSON.stringify({ model }),
  });
}

export function testEmbeddingPipeline(text, embeddingConfig = null) {
  return request("/api/pipeline/test-embedding", {
    method: "POST",
    body: JSON.stringify({ text, embedding_config: embeddingConfig }),
  });
}

export function testChunkingPipeline(chunkingConfig = null, sampleLimit = 5) {
  return request("/api/pipeline/test-chunking", {
    method: "POST",
    body: JSON.stringify({ chunking_config: chunkingConfig, sample_limit: sampleLimit }),
  });
}

export function testRetrievalPipeline(
  query,
  retrievalConfig = null,
  hybridConfig = null,
  temporalFilteringConfig = null
) {
  return request("/api/pipeline/test-retrieval", {
    method: "POST",
    body: JSON.stringify({
      query,
      retrieval_config: retrievalConfig,
      hybrid_config: hybridConfig,
      temporal_filtering_config: temporalFilteringConfig,
    }),
  });
}

export function testRerankingPipeline(
  query,
  rerankingConfig = null,
  retrievalConfig = null,
  temporalFilteringConfig = null
) {
  return request("/api/pipeline/test-reranking", {
    method: "POST",
    body: JSON.stringify({
      query,
      reranking_config: rerankingConfig,
      retrieval_config: retrievalConfig,
      temporal_filtering_config: temporalFilteringConfig,
    }),
  });
}

export function testQueryPipeline(
  query,
  {
    temporalFilteringConfig = null,
    retrievalConfig = null,
    rerankingConfig = null,
  } = {}
) {
  return request("/api/pipeline/test-query", {
    method: "POST",
    body: JSON.stringify({
      query,
      temporal_filtering_config: temporalFilteringConfig,
      retrieval_config: retrievalConfig,
      reranking_config: rerankingConfig,
    }),
  });
}

export function reindexDocuments() {
  return request("/api/pipeline/reindex", { method: "POST" });
}

export function fetchPipelineMetrics() {
  return request("/api/pipeline/metrics");
}

export function fetchPipelineTraces(limit = 25, status = "") {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (status) params.set("status", status);
  return request(`/api/pipeline/traces?${params.toString()}`);
}

export function fetchPipelineModelStatus() {
  return request("/api/pipeline/model-status");
}

export function resetCircuitBreakers() {
  return request("/api/pipeline/circuit-breaker/reset", { method: "POST" });
}
