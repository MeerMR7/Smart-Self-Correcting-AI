"use client";

import clsx from "clsx";
import {
  CheckCircle2,
  CircleDashed,
  AlertTriangle,
  XCircle,
  Activity,
  X,
} from "lucide-react";
import type { GraphStep } from "@/lib/types";

const STATUS_STYLES: Record<
  GraphStep["status"],
  { icon: React.ElementType; color: string; ring: string }
> = {
  running: { icon: CircleDashed, color: "text-signal", ring: "border-signal/40" },
  done: { icon: CheckCircle2, color: "text-signal", ring: "border-signal/30" },
  warning: { icon: AlertTriangle, color: "text-amber", ring: "border-amber/30" },
  error: { icon: XCircle, color: "text-rose", ring: "border-rose/30" },
};

export default function ExecutionGraph({
  steps,
  open,
  onClose,
}: {
  steps: GraphStep[];
  open: boolean;
  onClose: () => void;
}) {
  return (
    <aside
      className={clsx(
        "fixed inset-y-0 right-0 z-40 w-full max-w-sm border-l border-base-700 bg-base-900/[0.98] backdrop-blur-sm transition-transform duration-300 ease-out lg:translate-x-0",
        open ? "translate-x-0" : "translate-x-full"
      )}
    >
      <div className="flex items-center justify-between border-b border-base-700 px-5 py-4">
        <div className="flex items-center gap-2">
          <Activity size={16} className="text-signal" />
          <h2 className="font-mono text-sm uppercase tracking-wider text-base-100">
            Execution Trace
          </h2>
        </div>
        <button
          onClick={onClose}
          className="rounded-md p-1 text-base-500 hover:text-base-100 hover:bg-base-800 transition-colors lg:hidden"
        >
          <X size={16} />
        </button>
      </div>

      <div className="h-[calc(100%-57px)] overflow-y-auto px-5 py-5">
        {steps.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center text-base-500">
            <Activity size={28} className="mb-3 opacity-40" />
            <p className="text-sm">Ask a question to watch the CRAG / Self-RAG pipeline run live.</p>
          </div>
        ) : (
          <ol className="relative space-y-0">
            {steps.map((step, i) => {
              const style = STATUS_STYLES[step.status];
              const Icon = style.icon;
              const isLast = i === steps.length - 1;
              return (
                <li key={`${step.node}-${i}`} className="relative flex gap-3 pb-6">
                  {!isLast && (
                    <span className="absolute left-[11px] top-6 h-full w-px bg-base-700" />
                  )}
                  <span
                    className={clsx(
                      "relative z-10 flex h-6 w-6 shrink-0 items-center justify-center rounded-full border bg-base-900",
                      style.ring
                    )}
                  >
                    <Icon size={13} className={style.color} />
                  </span>
                  <div className="pt-0.5">
                    <p className="text-sm font-medium text-base-100">{step.label}</p>
                    <p className="mt-0.5 font-mono text-[11px] text-base-500">{step.node}</p>
                    {step.detail && (
                      <p className="mt-1 text-xs leading-relaxed text-base-500/90">
                        {step.detail}
                      </p>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </div>
    </aside>
  );
}
