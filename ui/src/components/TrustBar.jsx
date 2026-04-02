import { motion } from "framer-motion";

const STATE_COLOR = {
  VERIFIED:         "#22c55e",
  UPDATED:          "#3b82f6",
  CONFLICTING:      "#f59e0b",
  UNABLE_TO_VERIFY: "#64748b",
  UNVERIFIED:       "#64748b",
  LOW_CONFIDENCE:   "#ef4444",
  SPECULATIVE:      "#818cf8",
  REASONING_SHOWN:  "#67e8f9",
  GUIDELINE_ALIGNED:"#34d399",
  GENERATED:        "#e879f9",
  COMMUNITY_PENDING:"#a78bfa",
  COMMUNITY_VERIFIED:"#22c55e",
  CHECKING:         "#374151",
  ERROR:            "#ef4444",
};

export default function TrustBar({ trust, state }) {
  const pct   = Math.round((trust ?? 0) * 100);
  const color = STATE_COLOR[state] ?? "#374151";

  return (
    <div className="flex items-center gap-3">
      {/* Bar */}
      <div className="flex-1 h-1.5 rounded-full bg-white/5 overflow-hidden">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.6, ease: "easeOut", delay: 0.1 }}
          className="h-full rounded-full"
          style={{ background: color }}
        />
      </div>
      {/* Label */}
      <span className="text-xs font-mono font-medium w-8 text-right" style={{ color }}>
        {state === "CHECKING" ? "—" : `${pct}%`}
      </span>
    </div>
  );
}
