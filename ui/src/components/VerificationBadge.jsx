import { motion, AnimatePresence } from "framer-motion";

const STATE_CONFIG = {
  CHECKING:         { label: "Checking",          icon: null,  spin: true,  color: "text-gray-400",  bg: "bg-gray-800",   border: "border-gray-700"  },
  VERIFIED:         { label: "Verified",           icon: "✦",   spin: false, color: "text-green-400", bg: "bg-green-950",  border: "border-green-800" },
  UPDATED:          { label: "Updated",            icon: "↑",   spin: false, color: "text-blue-400",  bg: "bg-blue-950",   border: "border-blue-800"  },
  CONFLICTING:      { label: "Conflicting",        icon: "⚡",  spin: false, color: "text-amber-400", bg: "bg-amber-950",  border: "border-amber-800" },
  UNABLE_TO_VERIFY: { label: "Unable to Verify",   icon: "?",   spin: false, color: "text-slate-400", bg: "bg-slate-900",  border: "border-slate-700" },
  UNVERIFIED:       { label: "Unverified",         icon: "~",   spin: false, color: "text-slate-400", bg: "bg-slate-900",  border: "border-slate-700" },
  LOW_CONFIDENCE:   { label: "Low Confidence",     icon: "⚠",   spin: false, color: "text-red-400",   bg: "bg-red-950",    border: "border-red-900"   },
  SPECULATIVE:      { label: "Speculative",        icon: "≈",   spin: false, color: "text-indigo-300",bg: "bg-indigo-950", border: "border-indigo-800" },
  REASONING_SHOWN:  { label: "Reasoned",           icon: "∴",   spin: false, color: "text-cyan-300",  bg: "bg-cyan-950",   border: "border-cyan-800"  },
  GUIDELINE_ALIGNED:{ label: "Guideline Aligned",  icon: "✓",   spin: false, color: "text-emerald-300", bg: "bg-emerald-950", border: "border-emerald-800" },
  GENERATED:        { label: "Generated",          icon: "✦",   spin: false, color: "text-fuchsia-300", bg: "bg-fuchsia-950", border: "border-fuchsia-800" },
  COMMUNITY_PENDING:{ label: "Community Pending",  icon: "…",   spin: false, color: "text-violet-300", bg: "bg-violet-950", border: "border-violet-800" },
  COMMUNITY_VERIFIED:{ label: "Community Verified", icon: "✓",  spin: false, color: "text-green-300", bg: "bg-green-950",  border: "border-green-800" },
  ERROR:            { label: "Error",              icon: "✕",   spin: false, color: "text-red-400",   bg: "bg-red-950",    border: "border-red-900"   },
};

function SpinnerIcon({ color }) {
  return (
    <svg
      className={`w-3 h-3 animate-spin ${color}`}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.5"
    >
      <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />
    </svg>
  );
}

export default function VerificationBadge({ state }) {
  const cfg = STATE_CONFIG[state] ?? STATE_CONFIG.CHECKING;

  return (
    <AnimatePresence mode="wait">
      <motion.span
        key={state}
        initial={{ opacity: 0, scale: 0.85 }}
        animate={{ opacity: 1, scale: 1 }}
        exit={{ opacity: 0, scale: 0.85 }}
        transition={{ duration: 0.2, ease: "easeOut" }}
        className={`
          inline-flex items-center gap-1.5 px-2.5 py-1
          rounded-full text-xs font-semibold tracking-wide
          border ${cfg.bg} ${cfg.color} ${cfg.border}
        `}
      >
        {cfg.spin ? (
          <SpinnerIcon color={cfg.color} />
        ) : (
          <span className="text-[10px] leading-none">{cfg.icon}</span>
        )}
        {cfg.label}
      </motion.span>
    </AnimatePresence>
  );
}
