import { motion } from "framer-motion";
import VerificationBadge from "./VerificationBadge";

const STATE_GLOW = {
  VERIFIED:         "glow-green",
  UPDATED:          "glow-blue",
  CONFLICTING:      "glow-amber",
  LOW_CONFIDENCE:   "glow-red",
  SPECULATIVE:      "glow-blue",
  REASONING_SHOWN:  "glow-blue",
  GUIDELINE_ALIGNED:"glow-green",
  COMMUNITY_VERIFIED:"glow-green",
};

function cleanSourceLabel(source) {
  try {
    const url = new URL(source);
    return url.hostname.replace("www.", "");
  } catch {
    return String(source || "");
  }
}

function UserBubble({ text }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="flex justify-end"
    >
      <div className="max-w-[75%] px-4 py-2.5 rounded-2xl rounded-tr-sm bg-white/[0.08] text-sm text-gray-100 leading-relaxed">
        {text}
      </div>
    </motion.div>
  );
}

function AssistantBubble({ msg, onFeedback }) {
  const isChecking = msg.state === "CHECKING";
  const glowClass  = STATE_GLOW[msg.state] ?? "";
  const confidence = Number.isFinite(msg.confidence) ? msg.confidence : (msg.trust ?? 0);
  const sourceList = msg.sourcesUsed || [];
  const ignoredList = msg.ignoredSources || [];
  const showReason = !["VERIFIED", "UPDATED"].includes(msg.state) && (msg.conflictReason || msg.warningNote || msg.reasoning);

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="flex justify-start"
    >
      <div
        className={`
          max-w-[82%] rounded-2xl rounded-tl-sm border border-white/[0.07]
          bg-[#18181f] overflow-hidden ${glowClass}
        `}
      >
        {/* Top bar — badge + meta */}
        <div className="flex items-center justify-between px-4 pt-3 pb-2 gap-3">
          <VerificationBadge state={msg.state} />
          {!isChecking && (
            <span className="text-xs font-mono text-gray-400">
              ({confidence.toFixed(2)})
            </span>
          )}
        </div>

        {/* Answer text */}
        <div className="px-4 pb-3">
          {isChecking ? (
            <div className="flex items-center gap-2 py-1">
              <div className="flex gap-1">
                {[0, 1, 2].map((i) => (
                  <motion.div
                    key={i}
                    className="w-1.5 h-1.5 rounded-full bg-gray-600"
                    animate={{ opacity: [0.3, 1, 0.3] }}
                    transition={{ duration: 1.2, repeat: Infinity, delay: i * 0.2 }}
                  />
                ))}
              </div>
              <span className="text-sm text-gray-500">Verifying answer…</span>
            </div>
          ) : (
            <p className="text-sm text-gray-100 leading-relaxed">{msg.text}</p>
          )}
        </div>

        {/* Sources */}
        {!isChecking && sourceList.length > 0 && (
          <div className="px-4 pb-3">
            <p className="text-[10px] uppercase tracking-widest text-gray-500 font-semibold mb-1.5">
              Sources
            </p>
            <div className="flex flex-col gap-1">
              {sourceList.map((source) => (
                <div key={source} className="text-xs text-gray-300 leading-relaxed">
                  - {cleanSourceLabel(source)}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Ignored sources */}
        {!isChecking && ignoredList.length > 0 && (
          <div className="px-4 pb-3">
            <p className="text-[10px] uppercase tracking-widest text-amber-400 font-semibold mb-1.5">
              Ignored Sources
            </p>
            <div className="flex flex-col gap-1">
              {ignoredList.map((source) => (
                <div key={source} className="text-xs text-amber-300 leading-relaxed">
                  - {cleanSourceLabel(source)}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Warning / conflict note */}
        {showReason && !isChecking && (
          <div className="mx-4 mb-3 px-3 py-2 rounded-lg bg-amber-950/40 border border-amber-900/40">
            <p className="text-xs text-amber-400 leading-relaxed">
              {msg.conflictReason || msg.warningNote || msg.reasoning}
            </p>
          </div>
        )}

        {/* Footer — feedback + latency */}
        {!isChecking && msg.queryId && (
          <div className="flex items-center justify-between px-4 py-2.5 border-t border-white/[0.05]">
            {/* Feedback */}
            <div className="flex items-center gap-1">
              <button
                onClick={() => onFeedback(msg.queryId, 1, msg.id)}
                className={`
                  p-1.5 rounded-lg text-sm transition-all
                  ${msg.feedback === 1
                    ? "bg-green-900/60 text-green-400"
                    : "text-gray-600 hover:text-green-400 hover:bg-green-900/30"}
                `}
                title="Correct"
              >
                👍
              </button>
              <button
                onClick={() => onFeedback(msg.queryId, -1, msg.id)}
                className={`
                  p-1.5 rounded-lg text-sm transition-all
                  ${msg.feedback === -1
                    ? "bg-red-900/60 text-red-400"
                    : "text-gray-600 hover:text-red-400 hover:bg-red-900/30"}
                `}
                title="Wrong"
              >
                👎
              </button>
              {msg.feedback !== null && msg.feedback !== undefined && (
                <span className="text-[10px] text-gray-600 ml-1">
                  {msg.feedback === 1 ? "Marked correct" : "Marked wrong"}
                </span>
              )}
            </div>

            {/* Latency */}
            {msg.latency != null && (
              <span className="text-[10px] font-mono text-gray-700">
                {msg.latency}ms
              </span>
            )}
          </div>
        )}
      </div>
    </motion.div>
  );
}

export default function MessageBubble({ msg, onFeedback }) {
  if (msg.role === "user") return <UserBubble text={msg.text} />;
  return <AssistantBubble msg={msg} onFeedback={onFeedback} />;
}
