import { useState, useCallback } from "react";

const USER_ID = "user_" + Math.random().toString(36).slice(2, 10);

export function useVolta() {
  const [messages, setMessages]   = useState([]);
  const [loading,  setLoading]    = useState(false);

  const ask = useCallback(async (query) => {
    const userMsg = { id: Date.now(), role: "user", text: query };
    // Add user message + a CHECKING placeholder for the answer
    const placeholderId = Date.now() + 1;
    setMessages((prev) => [
      ...prev,
      userMsg,
      {
        id:      placeholderId,
        role:    "assistant",
        state:   "CHECKING",
        text:    "",
        trust:   0,
        confidence: 0,
        evidence: [],
        sourcesUsed: [],
        ignoredSources: [],
        reasoning: null,
        recommendation: null,
        queryProfile: {},
        strategy: null,
        verificationSummary: {},
        factType: null,
        relationType: null,
        latency:  null,
        cacheHit: false,
        cacheTier: null,
        queryId:  null,
        feedback: null,
      },
    ]);
    setLoading(true);

    try {
      const res  = await fetch("/query", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ query, user_id: USER_ID }),
      });
      const data = await res.json();

      setMessages((prev) =>
        prev.map((m) =>
              m.id === placeholderId
            ? {
                ...m,
                state:        data.state,
                text:         data.answer,
                trust:        data.confidence ?? data.trust_score,
                confidence:   data.confidence ?? data.trust_score,
                evidence:     data.evidence || [],
                sourcesUsed:  data.sources_used || [],
                ignoredSources: data.ignored_sources || [],
                reasoning:    data.reasoning || null,
                recommendation: data.recommendation || null,
                queryProfile: data.query_profile || {},
                strategy:     data.strategy || null,
                verificationSummary: data.verification_summary || {},
                factType:     data.fact_type,
                relationType: data.relation_type,
                latency:      data.latency_ms,
                cacheHit:     data.cache_hit,
                cacheTier:    data.cache_tier,
                queryId:      data.query_id,
                conflictReason: data.conflict_reason,
                warningNote:  data.warning_note,
              }
            : m
        )
      );
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === placeholderId
            ? { ...m, state: "ERROR", text: "Could not reach VOLTA server. Is it running?" }
            : m
        )
      );
    } finally {
      setLoading(false);
    }
  }, []);

  const sendFeedback = useCallback(async (queryId, rating, msgId) => {
    try {
      await fetch("/feedback", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ query_id: queryId, rating }),
      });
      setMessages((prev) =>
        prev.map((m) => (m.id === msgId ? { ...m, feedback: rating } : m))
      );
    } catch (_) {}
  }, []);

  const clear = useCallback(() => setMessages([]), []);

  return { messages, loading, ask, sendFeedback, clear };
}
