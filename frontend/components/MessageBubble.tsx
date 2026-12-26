"use client";

import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ChevronDown, Globe, FileText, RefreshCcw, ShieldAlert } from "lucide-react";
import clsx from "clsx";
import type { ChatMessage } from "@/lib/types";

export default function MessageBubble({ message }: { message: ChatMessage }) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="flex justify-end animate-slideIn">
        <div className="max-w-[75%] rounded-2xl rounded-tr-sm bg-signal/10 border border-signal/20 px-4 py-3 text-[15px] leading-relaxed text-base-100">
          <p className="whitespace-pre-wrap">{message.content}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start animate-slideIn">
      <div className="w-full max-w-[85%] min-w-0">
        <div className="rounded-2xl rounded-tl-sm border border-base-700 bg-base-850 px-4 py-3 break-words">
          {message.pending ? (
            <div className="flex items-center gap-2 text-base-500 text-sm">
              <span className="h-1.5 w-1.5 rounded-full bg-signal animate-pulseDot" />
              <span
                className="h-1.5 w-1.5 rounded-full bg-signal animate-pulseDot"
                style={{ animationDelay: "0.2s" }}
              />
              <span
                className="h-1.5 w-1.5 rounded-full bg-signal animate-pulseDot"
                style={{ animationDelay: "0.4s" }}
              />
              <span className="ml-1 font-mono text-xs uppercase tracking-wider">
                running pipeline…
              </span>
            </div>
          ) : (
            <>
              <div className="prose-invert-tight text-[15px] text-base-100 leading-relaxed">
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    table: ({ node: _node, ...props }) => (
                      <div className="my-2 w-full overflow-x-auto rounded-lg border border-base-700 bg-base-900/60">
                        <table {...props} />
                      </div>
                    ),
                  }}
                >
                  {message.content}
                </ReactMarkdown>
              </div>

              {(message.usedWebSearch || message.hallucinationFlagged || (message.selfRagRetries ?? 0) > 0) && (
                <div className="mt-3 flex flex-wrap gap-2">
                  {message.usedWebSearch && (
                    <span className="inline-flex items-center gap-1 rounded-full border border-flare/30 bg-flare/10 px-2 py-0.5 text-[11px] font-mono uppercase tracking-wide text-flare">
                      <Globe size={11} /> web fallback used
                    </span>
                  )}
                  {(message.selfRagRetries ?? 0) > 0 && (
                    <span className="inline-flex items-center gap-1 rounded-full border border-amber/30 bg-amber/10 px-2 py-0.5 text-[11px] font-mono uppercase tracking-wide text-amber">
                      <RefreshCcw size={11} /> {message.selfRagRetries} self-rag {message.selfRagRetries === 1 ? "retry" : "retries"}
                    </span>
                  )}
                  {message.hallucinationFlagged && (
                    <span className="inline-flex items-center gap-1 rounded-full border border-rose/30 bg-rose/10 px-2 py-0.5 text-[11px] font-mono uppercase tracking-wide text-rose">
                      <ShieldAlert size={11} /> low-confidence answer
                    </span>
                  )}
                </div>
              )}

              {message.sources && message.sources.length > 0 && (
                <div className="mt-3 border-t border-base-700 pt-2">
                  <button
                    onClick={() => setSourcesOpen((v) => !v)}
                    className="flex items-center gap-1.5 text-xs font-mono uppercase tracking-wide text-base-500 hover:text-signal transition-colors"
                  >
                    <ChevronDown
                      size={13}
                      className={clsx("transition-transform", sourcesOpen && "rotate-180")}
                    />
                    {message.sources.length} source{message.sources.length !== 1 ? "s" : ""}
                  </button>

                  {sourcesOpen && (
                    <div className="mt-2 space-y-2">
                      {message.sources.map((src, i) => (
                        <div
                          key={i}
                          className="rounded-lg border border-base-700 bg-base-900 px-3 py-2"
                        >
                          <div className="flex items-center justify-between gap-2 mb-1">
                            <span className="flex items-center gap-1.5 text-[11px] font-mono text-base-500">
                              {src.origin === "web" ? (
                                <Globe size={11} className="text-flare" />
                              ) : (
                                <FileText size={11} className="text-signal" />
                              )}
                              <span className="truncate max-w-[280px]">{src.source}</span>
                            </span>
                            {typeof src.score === "number" && (
                              <span className="text-[10px] font-mono text-base-500">
                                {src.score.toFixed(2)}
                              </span>
                            )}
                          </div>
                          <p className="text-xs text-base-100/70 leading-relaxed line-clamp-3">
                            {src.content}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
