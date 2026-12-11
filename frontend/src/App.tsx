import { useEffect, useState, type FormEvent } from "react";
import { askStream, getHealth, sendFeedback, type AskResponse, type Health, type Language } from "./api";
import Answer from "./Answer";

const EXAMPLES = [
  "What does Article 17 of the Constitution guarantee?",
  "How many days of annual leave does a worker get?",
  "उपभोक्ताका अधिकारहरू के के हुन्?",
];

export default function App() {
  const [question, setQuestion] = useState("");
  const [language, setLanguage] = useState<Language>("auto");
  const [result, setResult] = useState<AskResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [draft, setDraft] = useState("");
  const [elapsed, setElapsed] = useState(0);
  const [timing, setTiming] = useState<{ total: number; firstToken: number | null } | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthChecked, setHealthChecked] = useState(false);

  useEffect(() => {
    const check = () =>
      getHealth()
        .then(setHealth)
        .catch(() => setHealth(null))
        .finally(() => setHealthChecked(true));
    check();
    const timer = setInterval(check, 30_000);
    return () => clearInterval(timer);
  }, []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    setDraft("");
    setTiming(null);
    setElapsed(0);

    const started = performance.now();
    const seconds = () => (performance.now() - started) / 1000;
    const ticker = setInterval(() => setElapsed(seconds()), 100);
    let firstToken: number | null = null;
    try {
      const response = await askStream(question.trim(), language, (text) => {
        firstToken ??= seconds();
        setDraft((previous) => previous + text);
      });
      setResult(response);
      setTiming({ total: seconds(), firstToken });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      clearInterval(ticker);
      setLoading(false);
    }
  }

  const online = health?.status === "ok";

  return (
    <main>
      <header>
        <h1>⚖️ Nepal Law RAG</h1>
        <p>Ask about Nepal's Constitution and Acts in Nepali or English.</p>
        {healthChecked && (
          <span className={`status ${online ? "ok" : "down"}`}>
            {online ? `API ready · ${health.experiment}` : "API unavailable"}
          </span>
        )}
      </header>

      <form onSubmit={submit}>
        <label htmlFor="question">Your question</label>
        <textarea
          id="question"
          rows={3}
          maxLength={2000}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="कामदारलाई वार्षिक बिदा कति दिन मिल्छ? / How many days of annual leave am I entitled to?"
        />
        <div className="controls">
          <select
            aria-label="Language"
            value={language}
            onChange={(e) => setLanguage(e.target.value as Language)}
          >
            <option value="auto">Auto language</option>
            <option value="en">English</option>
            <option value="ne">नेपाली</option>
          </select>
          <button type="submit" disabled={loading || !question.trim()}>
            {loading ? "Searching…" : "Ask"}
          </button>
        </div>
        <div className="examples">
          {EXAMPLES.map((example) => (
            <button type="button" key={example} onClick={() => setQuestion(example)}>
              {example}
            </button>
          ))}
        </div>
      </form>

      {loading && (
        <p role="status" className="meta">
          {draft ? "Writing the answer…" : "Searching the laws…"} {elapsed.toFixed(1)} s
        </p>
      )}
      {loading && draft && (
        <article aria-live="polite">
          <h2>Answer</h2>
          <p className="answer">
            {draft}
            <span className="cursor">▍</span>
          </p>
        </article>
      )}
      {timing && (
        <p className="timing">
          ⏱ Answer received in <strong>{timing.total.toFixed(1)} s</strong>
          {timing.firstToken !== null && ` · first words after ${timing.firstToken.toFixed(1)} s`}
        </p>
      )}
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      {result && <Answer key={result.trace_id ?? result.answer} data={result} onFeedback={sendFeedback} />}
    </main>
  );
}
