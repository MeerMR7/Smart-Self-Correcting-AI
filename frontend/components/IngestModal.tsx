"use client";

import { useRef, useState } from "react";
import { X, UploadCloud, FileText, Loader2, CheckCircle2 } from "lucide-react";
import { ingestFile, ingestText } from "@/lib/api";

export default function IngestModal({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [text, setText] = useState("");
  const [sourceName, setSourceName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "success" | "error">(
    "idle"
  );
  const [message, setMessage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  if (!open) return null;

  const reset = () => {
    setText("");
    setSourceName("");
    setFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    setStatus("idle");
    setMessage(null);
  };

  const handleClose = () => {
    reset();
    onClose();
  };

  const handleSubmit = async () => {
    if (!text.trim() && !file) {
      setStatus("error");
      setMessage("Add some text or choose a file first.");
      return;
    }
    setStatus("loading");
    setMessage(null);
    try {
      const result = file
        ? await ingestFile(file, sourceName)
        : await ingestText(text, sourceName || "manual-input");
      setStatus("success");
      setMessage(
        `Ingested ${result.chunks_added} chunk(s) from "${result.source_name}". Index now has ${result.total_vectors} vectors.`
      );
      setText("");
      setSourceName("");
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } catch (err) {
      setStatus("error");
      setMessage(err instanceof Error ? err.message : "Ingestion failed.");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm px-4">
      <div className="w-full max-w-lg rounded-2xl border border-base-700 bg-base-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-base-700 px-5 py-4">
          <div className="flex items-center gap-2">
            <UploadCloud size={16} className="text-signal" />
            <h2 className="font-mono text-sm uppercase tracking-wider text-base-100">
              Ingest into FAISS
            </h2>
          </div>
          <button
            onClick={handleClose}
            className="rounded-md p-1 text-base-500 hover:text-base-100 hover:bg-base-800 transition-colors"
          >
            <X size={16} />
          </button>
        </div>

        <div className="space-y-4 px-5 py-5">
          <div>
            <label className="mb-1.5 block text-xs font-mono uppercase tracking-wide text-base-500">
              Source name (optional)
            </label>
            <input
              value={sourceName}
              onChange={(e) => setSourceName(e.target.value)}
              placeholder="e.g. product-faq.md"
              className="w-full rounded-lg border border-base-700 bg-base-850 px-3 py-2 text-sm text-base-100 outline-none placeholder:text-base-600 focus:border-signal/50"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-mono uppercase tracking-wide text-base-500">
              Paste text
            </label>
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={6}
              placeholder="Paste raw text or document content to embed and store…"
              className="w-full resize-none rounded-lg border border-base-700 bg-base-850 px-3 py-2 text-sm text-base-100 outline-none placeholder:text-base-600 focus:border-signal/50"
              disabled={!!file}
            />
          </div>

          <div className="flex items-center gap-3">
            <div className="h-px flex-1 bg-base-700" />
            <span className="text-[11px] font-mono uppercase text-base-600">or</span>
            <div className="h-px flex-1 bg-base-700" />
          </div>

          <button
            onClick={() => fileInputRef.current?.click()}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-base-600 px-4 py-4 text-sm text-base-500 hover:border-signal/40 hover:text-signal transition-colors"
          >
            <FileText size={16} />
            {file ? file.name : "Upload a .pdf, .txt, or .md file"}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md"
            className="hidden"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />

          {message && (
            <div
              className={`flex items-start gap-2 rounded-lg border px-3 py-2 text-xs ${
                status === "error"
                  ? "border-rose/30 bg-rose/10 text-rose"
                  : "border-signal/30 bg-signal/10 text-signal"
              }`}
            >
              {status === "success" && <CheckCircle2 size={14} className="mt-0.5 shrink-0" />}
              <span>{message}</span>
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2 border-t border-base-700 px-5 py-4">
          <button
            onClick={handleClose}
            className="rounded-lg px-4 py-2 text-sm text-base-500 hover:text-base-100 transition-colors"
          >
            Close
          </button>
          <button
            onClick={handleSubmit}
            disabled={status === "loading"}
            className="flex items-center gap-2 rounded-lg bg-signal px-4 py-2 text-sm font-medium text-base-950 hover:bg-signal-dim disabled:opacity-60 transition-colors"
          >
            {status === "loading" && <Loader2 size={14} className="animate-spin" />}
            Ingest document
          </button>
        </div>
      </div>
    </div>
  );
}
