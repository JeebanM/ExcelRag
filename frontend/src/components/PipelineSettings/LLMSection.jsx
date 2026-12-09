import { useState } from "react";
import {
  Cpu,
  KeyRound,
  PlugZap,
  Play,
  Save,
  ShieldCheck,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";
import StatusBadge from "../StatusBadge.jsx";
import {
  testGeminiConnection,
  testGeminiModel,
  updateGeminiApiKey,
} from "../../services/api.js";

const DEFAULT_KNOWN_MODELS = [
  "gemini-3.8-flash",
  "gemini-3.5-flash-lite",
  "gemini-3.5-flash",
  "gemini-3.1-flash-lite",
  "gemini-3.7-flash",
  "gemini-3.6-flash",
  "gemini-4-hydrogen",
];

export default function LLMSection({
  llm,
  apiKeyConfigured,
  apiKeyMasked,
  modelStatus,
  onChange,
  onSaveConfig,
  onApiKeyUpdated,
  addToast,
}) {
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [savingKey, setSavingKey] = useState(false);
  const [testingConn, setTestingConn] = useState(false);
  const [connResult, setConnResult] = useState(null);
  const [testingModelRole, setTestingModelRole] = useState(null);
  const [modelProbeResult, setModelProbeResult] = useState(null);

  const discoveredModels = (connResult?.available_models || []).map((m) => m.id);
  const modelOptions = Array.from(
    new Set([
      llm.primary_model,
      llm.fallback_model,
      ...discoveredModels,
      ...DEFAULT_KNOWN_MODELS,
    ].filter(Boolean))
  );

  async function handleTestConnection() {
    setTestingConn(true);
    try {
      const res = await testGeminiConnection();
      setConnResult(res);
      addToast({
        type: res.connected ? "success" : "error",
        title: res.connected ? "Gemini API connected" : "Gemini connection failed",
        message: res.detail,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Connection check error",
        message: err instanceof Error ? err.message : "Failed to check connection.",
      });
    } finally {
      setTestingConn(false);
    }
  }

  async function handleTestModel(modelName, role) {
    if (!modelName) return;
    setTestingModelRole(role);
    try {
      const res = await testGeminiModel(modelName);
      setModelProbeResult({ role, ...res });
      addToast({
        type: res.available ? "success" : "warning",
        title: res.available
          ? `${role === "primary" ? "Primary" : "Fallback"} model healthy`
          : `${role === "primary" ? "Primary" : "Fallback"} model unavailable`,
        message: res.detail,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Model test failed",
        message: err instanceof Error ? err.message : "Unable to test model.",
      });
    } finally {
      setTestingModelRole(null);
    }
  }

  async function handleSaveApiKey(e) {
    e.preventDefault();
    const cleaned = apiKeyInput.trim();
    if (cleaned.length < 8) {
      addToast({
        type: "error",
        title: "Invalid API key",
        message: "Enter a valid Gemini API key (at least 8 characters).",
      });
      return;
    }
    setSavingKey(true);
    try {
      const res = await updateGeminiApiKey(cleaned);
      setApiKeyInput("");
      addToast({
        type: "success",
        title: "API key updated",
        message: res.detail,
      });
      if (onApiKeyUpdated) onApiKeyUpdated();
    } catch (err) {
      addToast({
        type: "error",
        title: "API key update failed",
        message: err instanceof Error ? err.message : "Unable to store key.",
      });
    } finally {
      setSavingKey(false);
    }
  }

  const circuitMap = Object.fromEntries(
    (modelStatus?.circuit_breakers || []).map((cb) => [cb.model_name, cb])
  );

  return (
    <div className="space-y-6">
      {/* Provider & Active Model Header */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2.5">
            <Cpu className="h-4 w-4 text-slate-500" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                LLM Provider &amp; Model Routing
              </h2>
              <p className="text-xs text-slate-500">
                Google Gemini via Google GenAI Interactions API (only implemented provider shown).
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <StatusBadge tone="info" showIcon={false}>
              Active: {llm.primary_model}
            </StatusBadge>
            {circuitMap[llm.primary_model] && (
              <StatusBadge
                tone={
                  circuitMap[llm.primary_model].state === "CLOSED"
                    ? "success"
                    : circuitMap[llm.primary_model].state === "HALF_OPEN"
                    ? "warning"
                    : "error"
                }
                showIcon={false}
              >
                Breaker: {circuitMap[llm.primary_model].state}
              </StatusBadge>
            )}
          </div>
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <div>
            <label className="block text-xs font-medium text-slate-700">
              LLM Provider
            </label>
            <select
              value={llm.provider}
              onChange={(e) => onChange({ ...llm, provider: e.target.value })}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-brand-600 focus:outline-none"
            >
              <option value="google_gemini">Google Gemini (Interactions API)</option>
            </select>
          </div>

          <div className="flex items-end gap-2">
            <button
              type="button"
              onClick={handleTestConnection}
              disabled={testingConn}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
            >
              <PlugZap className="h-3.5 w-3.5" />
              <span>{testingConn ? "Testing..." : "Test Connection"}</span>
            </button>

            <button
              type="button"
              onClick={onSaveConfig}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800"
            >
              <Save className="h-3.5 w-3.5" />
              <span>Save Model Configuration</span>
            </button>
          </div>
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <div>
            <div className="flex items-center justify-between">
              <label className="block text-xs font-medium text-slate-700">
                Primary Gemini Model
              </label>
              <button
                type="button"
                onClick={() => handleTestModel(llm.primary_model, "primary")}
                disabled={testingModelRole === "primary"}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-brand-600 hover:underline disabled:opacity-50"
              >
                <Play className="h-3 w-3" />
                <span>
                  {testingModelRole === "primary" ? "Testing..." : "Test Primary Model"}
                </span>
              </button>
            </div>
            <select
              value={llm.primary_model}
              onChange={(e) => onChange({ ...llm, primary_model: e.target.value })}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-brand-600 focus:outline-none"
            >
              {modelOptions.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="flex items-center justify-between">
              <label className="block text-xs font-medium text-slate-700">
                Fallback Gemini Model
              </label>
              <button
                type="button"
                onClick={() => handleTestModel(llm.fallback_model, "fallback")}
                disabled={!llm.fallback_model || testingModelRole === "fallback"}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-brand-600 hover:underline disabled:opacity-50"
              >
                <Play className="h-3 w-3" />
                <span>
                  {testingModelRole === "fallback" ? "Testing..." : "Test Fallback Model"}
                </span>
              </button>
            </div>
            <select
              value={llm.fallback_model}
              onChange={(e) => onChange({ ...llm, fallback_model: e.target.value })}
              disabled={!llm.fallback_enabled}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-brand-600 focus:outline-none disabled:bg-slate-50 disabled:text-slate-400"
            >
              <option value="">None (disabled)</option>
              {modelOptions.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-6 border-t border-slate-100 pt-4 text-xs">
          <label className="inline-flex items-center gap-2 font-medium text-slate-700">
            <input
              type="checkbox"
              checked={llm.fallback_enabled}
              onChange={(e) =>
                onChange({ ...llm, fallback_enabled: e.target.checked })
              }
              className="h-4 w-4 rounded border-slate-300 text-brand-600"
            />
            <span>Enable Automatic Dynamic Fallback (on 503 / 429 / Timeout)</span>
          </label>

          <label className="inline-flex items-center gap-2 font-medium text-slate-700">
            <input
              type="checkbox"
              checked={llm.streaming}
              onChange={(e) => onChange({ ...llm, streaming: e.target.checked })}
              className="h-4 w-4 rounded border-slate-300 text-brand-600"
            />
            <span>Streaming Response Preference</span>
          </label>
        </div>

        {modelProbeResult && (
          <div
            className={`mt-4 flex items-start gap-2 rounded-lg border p-3 text-xs ${
              modelProbeResult.available
                ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                : "border-red-200 bg-red-50 text-red-900"
            }`}
          >
            {modelProbeResult.available ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            )}
            <div className="min-w-0 flex-1">
              <p className="font-semibold">
                {modelProbeResult.model} ({modelProbeResult.latency_ms} ms) —{" "}
                {modelProbeResult.detail}
              </p>
              {modelProbeResult.output_preview && (
                <pre className="mt-1.5 overflow-x-auto rounded border border-emerald-200 bg-white p-2 font-mono text-[11px] text-slate-800">
                  {modelProbeResult.output_preview}
                </pre>
              )}
            </div>
          </div>
        )}
      </section>

      {/* Generation Sampling & Retry Policy */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <h3 className="border-b border-slate-100 pb-3 text-sm font-semibold text-slate-900">
          Generation Sampling &amp; Retry Policy
        </h3>
        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <NumberField
            label="Temperature"
            value={llm.temperature}
            min={0}
            max={2}
            step={0.1}
            onChange={(v) => onChange({ ...llm, temperature: v })}
          />
          <NumberField
            label="Top P"
            value={llm.top_p}
            min={0.05}
            max={1}
            step={0.05}
            onChange={(v) => onChange({ ...llm, top_p: v })}
          />
          <NumberField
            label="Generation Top K"
            value={llm.top_k}
            min={1}
            max={100}
            step={1}
            integer
            onChange={(v) => onChange({ ...llm, top_k: v })}
          />
          <NumberField
            label="Max Output Tokens"
            value={llm.max_output_tokens}
            min={64}
            max={8192}
            step={64}
            integer
            onChange={(v) => onChange({ ...llm, max_output_tokens: v })}
          />
          <NumberField
            label="Request Timeout (s)"
            value={llm.timeout_seconds}
            min={1}
            max={300}
            step={5}
            onChange={(v) => onChange({ ...llm, timeout_seconds: v })}
          />
          <NumberField
            label="Max Retries"
            value={llm.max_retries}
            min={1}
            max={10}
            step={1}
            integer
            onChange={(v) => onChange({ ...llm, max_retries: v })}
          />
          <NumberField
            label="Initial Backoff (s)"
            value={llm.initial_backoff_seconds}
            min={0.5}
            max={60}
            step={0.5}
            onChange={(v) => onChange({ ...llm, initial_backoff_seconds: v })}
          />
          <NumberField
            label="Max Backoff (s)"
            value={llm.max_backoff_seconds}
            min={1}
            max={300}
            step={1}
            onChange={(v) => onChange({ ...llm, max_backoff_seconds: v })}
          />
        </div>
      </section>

      {/* Server-side API Key Management */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-slate-500" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Backend API Key Management
              </h3>
              <p className="text-xs text-slate-500">
                Stored strictly on backend; never returned raw in responses or logs.
              </p>
            </div>
          </div>
          <StatusBadge tone={apiKeyConfigured ? "success" : "warning"}>
            {apiKeyConfigured
              ? `Configured (${apiKeyMasked || "hidden"})`
              : "Key Missing"}
          </StatusBadge>
        </div>

        <form onSubmit={handleSaveApiKey} className="mt-4 flex flex-col gap-2 sm:flex-row">
          <input
            type="password"
            value={apiKeyInput}
            onChange={(e) => setApiKeyInput(e.target.value)}
            placeholder="Paste new GEMINI_API_KEY to update runtime backend key..."
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-brand-600 focus:outline-none"
          />
          <button
            type="submit"
            disabled={savingKey}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            <span>{savingKey ? "Updating..." : "Update Key on Backend"}</span>
          </button>
        </form>
      </section>
    </div>
  );
}

function NumberField({ label, value, min, max, step, integer = false, onChange }) {
  return (
    <div>
      <label className="block text-xs font-medium text-slate-700">{label}</label>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          const parsed = integer
            ? parseInt(e.target.value, 10)
            : parseFloat(e.target.value);
          if (!Number.isNaN(parsed)) {
            onChange(parsed);
          }
        }}
        className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 tabular-nums focus:border-brand-600 focus:outline-none"
      />
    </div>
  );
}
