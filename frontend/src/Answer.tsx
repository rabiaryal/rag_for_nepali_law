import { useState } from "react";
import type { AskResponse } from "./api";

interface Props {
  data: AskResponse;
  onFeedback: (traceId: string, score: 0 | 1) => Promise<unknown>;
}

export default function Answer({ data, onFeedback }: Props) {
  const [feedback, setFeedback] = useState("");

  async function rate(score: 0 | 1) {
    try {
      await onFeedback(data.trace_id!, score);
      setFeedback("Thanks for the feedback.");
    } catch (e) {
      setFeedback(e instanceof Error ? e.message : "Could not send feedback.");
    }
  }

  return (
    <article>
      <h2>Answer</h2>
      <p className="answer">{data.answer}</p>
      {data.refused && <p className="note">No answer was found in the indexed laws.</p>}

      {data.citations.length > 0 && (
        <>
          <h2>Sources</h2>
          <ul className="citations">
            {data.citations.map((c) => {
              const title = [
                c.law_name,
                c.section_number && `§${c.section_number}`,
                c.page && `p.${c.page}`,
              ]
                .filter(Boolean)
                .join(" · ");
              // Only link to web URLs.
              const link = c.source_url?.startsWith("http") ? c.source_url : null;
              return (
                <li key={c.doc_id}>
                  {link ? (
                    <a href={link} target="_blank" rel="noreferrer">
                      {title}
                    </a>
                  ) : (
                    <strong>{title}</strong>
                  )}
                  <p>{c.snippet}</p>
                </li>
              );
            })}
          </ul>
        </>
      )}

      <p className="meta">
        {(data.latency_ms / 1000).toFixed(1)} s · {data.usage.total_tokens} tokens · $
        {data.usage.cost_usd.toFixed(5)}
        {data.route && ` · route: ${data.route}`}
        {data.cached && " · cached"}
      </p>

      {data.tool_calls && data.tool_calls.length > 0 && (
        <details>
          <summary>Tool calls ({data.tool_calls.length})</summary>
          <pre>{JSON.stringify(data.tool_calls, null, 2)}</pre>
        </details>
      )}

      {data.trace_id && (
        <div className="feedback">
          {feedback ? (
            <span>{feedback}</span>
          ) : (
            <>
              <button onClick={() => rate(1)}>👍 Helpful</button>
              <button onClick={() => rate(0)}>👎 Not helpful</button>
            </>
          )}
        </div>
      )}
    </article>
  );
}
