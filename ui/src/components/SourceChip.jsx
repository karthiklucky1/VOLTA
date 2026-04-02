import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

function cleanSource(source) {
  try {
    const url = new URL(source);
    return url.hostname.replace("www.", "");
  } catch {
    return source.length > 40 ? source.slice(0, 38) + "…" : source;
  }
}

function isUrl(source) {
  try { new URL(source); return true; } catch { return false; }
}

export default function SourceChip({ source, text, confidence }) {
  const [expanded, setExpanded] = useState(false);
  const label  = cleanSource(source);
  const pct    = Math.round((confidence ?? 0) * 100);
  const href   = isUrl(source) ? source : null;

  return (
    <div className="rounded-lg border border-white/5 bg-white/[0.02] overflow-hidden">
      <button
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-white/[0.04] transition-colors"
      >
        {/* favicon */}
        {href && (
          <img
            src={`https://www.google.com/s2/favicons?sz=16&domain=${new URL(href).hostname}`}
            className="w-4 h-4 rounded-sm opacity-70 flex-shrink-0"
            onError={(e) => { e.target.style.display = "none"; }}
            alt=""
          />
        )}
        {!href && (
          <span className="w-4 h-4 flex items-center justify-center text-[10px] text-gray-500 flex-shrink-0">
            📎
          </span>
        )}
        <span className="text-xs text-gray-300 font-medium flex-1 truncate">{label}</span>
        <span className="text-[10px] font-mono text-gray-500 flex-shrink-0">{pct}%</span>
        <svg
          className={`w-3 h-3 text-gray-600 flex-shrink-0 transition-transform ${expanded ? "rotate-180" : ""}`}
          viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
        >
          <path d="M6 9l6 6 6-6" />
        </svg>
      </button>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            <div className="px-3 pb-3 border-t border-white/5">
              <p className="text-xs text-gray-400 leading-relaxed mt-2">{text}</p>
              {href && (
                <a
                  href={href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 mt-2 text-[10px] text-blue-400 hover:text-blue-300 transition-colors"
                >
                  Open source ↗
                </a>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
