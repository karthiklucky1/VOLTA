import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";

const SUGGESTIONS = [
  "What is the boiling point of water?",
  "What is the Apple stock price today?",
  "What is the latest news about AI?",
  "Who founded OpenAI?",
  "What is the capital of France?",
  "What is the chemical formula for water?",
];

export default function ChatInput({ onSubmit, loading, hasMessages }) {
  const [value, setValue]           = useState("");
  const [showSuggestions, setShow]  = useState(!hasMessages);
  const textareaRef                 = useRef(null);

  useEffect(() => {
    if (!hasMessages) setShow(true);
    else setShow(false);
  }, [hasMessages]);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }, [value]);

  const submit = () => {
    const q = value.trim();
    if (!q || loading) return;
    setValue("");
    onSubmit(q);
    setShow(false);
  };

  const handleKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const useSuggestion = (s) => {
    setValue(s);
    textareaRef.current?.focus();
    setShow(false);
  };

  return (
    <div className="w-full">
      {/* Suggestion pills — shown only before first message */}
      <AnimatePresence>
        {showSuggestions && !hasMessages && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 10 }}
            className="flex flex-wrap gap-2 justify-center mb-4"
          >
            {SUGGESTIONS.map((s) => (
              <button
                key={s}
                onClick={() => useSuggestion(s)}
                className="
                  px-3 py-1.5 text-xs text-gray-400 border border-white/[0.08]
                  rounded-full bg-white/[0.03] hover:bg-white/[0.07]
                  hover:text-gray-200 hover:border-white/[0.15]
                  transition-all duration-150
                "
              >
                {s}
              </button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Input box */}
      <div className="relative flex items-end gap-2 p-1 rounded-2xl border border-white/[0.08] bg-[#1e1e27] focus-within:border-white/[0.18] transition-colors">
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKey}
          placeholder="Ask anything…"
          disabled={loading}
          className="
            flex-1 resize-none bg-transparent px-4 py-3 text-sm text-gray-100
            placeholder:text-gray-600 outline-none leading-relaxed
            disabled:opacity-50
          "
        />
        <button
          onClick={submit}
          disabled={!value.trim() || loading}
          className="
            flex-shrink-0 m-1 w-9 h-9 rounded-xl flex items-center justify-center
            transition-all duration-150
            bg-white/[0.08] hover:bg-white/[0.15]
            disabled:opacity-30 disabled:cursor-not-allowed
            text-gray-300 hover:text-white
          "
          title="Send (Enter)"
        >
          {loading ? (
            <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />
            </svg>
          ) : (
            <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M5 12h14M12 5l7 7-7 7" />
            </svg>
          )}
        </button>
      </div>
      <p className="text-center text-[10px] text-gray-700 mt-2">
        Enter to send · Shift+Enter for new line
      </p>
    </div>
  );
}
