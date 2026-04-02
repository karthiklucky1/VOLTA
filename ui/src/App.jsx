import { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useVolta } from "./hooks/useVolta";
import MessageBubble from "./components/MessageBubble";
import ChatInput from "./components/ChatInput";

function VoltaLogo() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center shadow-lg">
        <span className="text-white text-xs font-bold">V</span>
      </div>
      <span className="text-sm font-semibold text-gray-200 tracking-wide">VOLTA</span>
    </div>
  );
}

function StatusDot() {
  const [status, setStatus] = useState("checking");

  useEffect(() => {
    fetch("/health")
      .then((r) => r.ok ? setStatus("online") : setStatus("error"))
      .catch(() => setStatus("error"));
  }, []);

  return (
    <div className="flex items-center gap-1.5">
      <span
        className={`
          w-1.5 h-1.5 rounded-full
          ${status === "online"   ? "bg-green-400" :
            status === "error"    ? "bg-red-400"   : "bg-gray-500"}
          ${status === "online"   ? "shadow-[0_0_6px_rgba(74,222,128,0.8)]" : ""}
        `}
      />
      <span className="text-[10px] text-gray-600 uppercase tracking-wider">
        {status === "online" ? "Live" : status === "error" ? "Offline" : "…"}
      </span>
    </div>
  );
}

const SUGGESTIONS = [
  "What is the current price of AAPL?",
  "IPL 2025 points table",
  "Who is the CEO of Apple?",
  "Who won the last NBA game?",
  "Latest news on AI breakthroughs",
  "What is the capital of Japan?",
];

function EmptyState({ onAsk }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.1 }}
      className="flex flex-col items-center justify-center flex-1 text-center px-6 pb-16"
    >
      <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-blue-500/20 to-purple-600/20 border border-white/[0.08] flex items-center justify-center mb-5 shadow-xl">
        <span className="text-2xl font-bold bg-gradient-to-br from-blue-400 to-purple-400 bg-clip-text text-transparent">
          V
        </span>
      </div>
      <h1 className="text-xl font-semibold text-gray-100 mb-2">
        Ask anything
      </h1>
      <p className="text-sm text-gray-500 max-w-sm leading-relaxed">
        VOLTA verifies every answer in real time — you'll see the trust score
        and source before you rely on it.
      </p>

      {/* Suggestion pills */}
      <div className="mt-7 flex flex-wrap justify-center gap-2 max-w-md">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => onAsk(s)}
            className="px-3 py-1.5 text-xs text-gray-400 border border-white/[0.08] rounded-full bg-white/[0.03] hover:bg-white/[0.07] hover:text-gray-200 hover:border-white/20 transition-all duration-150"
          >
            {s}
          </button>
        ))}
      </div>

      {/* State legend */}
      <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
        {[
          { dot: "#22c55e", label: "Verified"         },
          { dot: "#3b82f6", label: "Updated"          },
          { dot: "#f59e0b", label: "Conflicting"      },
          { dot: "#64748b", label: "Unable to verify" },
        ].map(({ dot, label }) => (
          <div key={label} className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full" style={{ background: dot, boxShadow: `0 0 6px ${dot}66` }} />
            <span className="text-xs text-gray-500">{label}</span>
          </div>
        ))}
      </div>
    </motion.div>
  );
}

export default function App() {
  const { messages, loading, ask, sendFeedback, clear } = useVolta();
  const bottomRef   = useRef(null);
  const hasMessages = messages.length > 0;

  // Scroll to bottom on new messages
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  return (
    <div className="flex flex-col h-screen bg-surface">
      {/* Header */}
      <header className="flex-shrink-0 flex items-center justify-between px-5 py-3 border-b border-border">
        <VoltaLogo />
        <div className="flex items-center gap-4">
          <StatusDot />
          {hasMessages && (
            <button
              onClick={clear}
              className="text-[10px] text-gray-600 hover:text-gray-400 uppercase tracking-wider transition-colors"
            >
              Clear
            </button>
          )}
        </div>
      </header>

      {/* Messages */}
      <main className="flex-1 overflow-y-auto px-4 py-6">
        <div className="max-w-2xl mx-auto w-full">
          {!hasMessages ? (
            <EmptyState onAsk={ask} />
          ) : (
            <div className="flex flex-col gap-4">
              <AnimatePresence initial={false}>
                {messages.map((msg) => (
                  <MessageBubble
                    key={msg.id}
                    msg={msg}
                    onFeedback={sendFeedback}
                  />
                ))}
              </AnimatePresence>
              <div ref={bottomRef} />
            </div>
          )}
        </div>
      </main>

      {/* Input */}
      <footer className="flex-shrink-0 border-t border-border px-4 py-4">
        <div className="max-w-2xl mx-auto">
          <ChatInput
            onSubmit={ask}
            loading={loading}
            hasMessages={hasMessages}
          />
        </div>
      </footer>
    </div>
  );
}
