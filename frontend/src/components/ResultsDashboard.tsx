import { Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Bar, BarChart } from "recharts";
import type { AnalyzeResponse } from "../types";

const EMOTION_COLORS: Record<string, string> = {
  confident: "#22c55e",
  nervous: "#f97316",
  neutral: "#94a3b8",
};

type Props = {
  data: AnalyzeResponse | null;
  loading?: boolean;
  stepText?: string;
  error?: string | null;
};

export function ResultsDashboard({ data, loading, stepText, error }: Props) {
  if (loading) {
    return (
      <section className="card dashboard">
        <h2>Results</h2>
        <p className="loading-text">{stepText || "Running face, voice, and scoring pipelines…"}</p>
        <p className="muted small">This may take a minute on first run while heavy weights populate.</p>
        <div className="skeleton" />
      </section>
    );
  }


  if (error) {
    return (
      <section className="card dashboard">
        <h2>Results</h2>
        <p className="error">{error}</p>
      </section>
    );
  }

  if (!data) {
    return (
      <section className="card dashboard">
        <h2>Results</h2>
        <p className="muted">Record a clip to see your interview performance dashboard.</p>
      </section>
    );
  }

  const emb = data.face.emotion_breakdown;
  const pieData = [
    { name: "Confident", value: Math.round(emb.confident * 100), key: "confident" },
    { name: "Nervous", value: Math.round(emb.nervous * 100), key: "nervous" },
    { name: "Neutral", value: Math.round(emb.neutral * 100), key: "neutral" },
  ].filter((d) => d.value > 0);

  const barData = [
    { name: "Eye contact", value: Math.round(data.face.eye_contact_rate * 100) },
    { name: "Face in frame", value: Math.round(data.face.face_detection_rate * 100) },
    { name: "Stability", value: Math.round(data.face.landmark_stability_score) },
  ];

  const meta = data.meta || {};

  return (
    <section className="card dashboard">
      <h2>Interview dashboard</h2>
      <div className="score-banner">
        <div>
          <p className="muted">Overall score</p>
          <p className="big-score">{data.overall_score.toFixed(1)}</p>
          {data.detailed_feedback && (
            <p className="detailed-feedback">{data.detailed_feedback}</p>
          )}
        </div>

        <div className="voice-quick">
          <p>
            <strong>WPM:</strong> {data.voice.words_per_minute.toFixed(0)}
          </p>
          <p>
            <strong>Fillers:</strong> {data.voice.filler_count} ({(data.voice.filler_ratio * 100).toFixed(1)}%)
          </p>
          <p>
            <strong>Pauses:</strong> {data.voice.pauses.length} ({data.voice.total_pause_sec.toFixed(1)}s)
          </p>
          <p>
            <strong>Dominant affect:</strong> {emb.dominant}
          </p>
          <p>
            <strong>Emotion confidence:</strong> {(emb.confidence * 100).toFixed(1)}%
          </p>
        </div>


      </div>

      {(meta.video_warning as string | undefined) || (meta.audio_warning as string | undefined) ? (
        <div className="warn-banner">
          {meta.video_warning ? <p>Video: {String(meta.video_warning)}</p> : null}
          {meta.audio_warning ? <p>Audio: {String(meta.audio_warning)}</p> : null}
        </div>
      ) : null}

      <div className="grid-charts">
        <div className="chart-box">
          <h3>Emotion-style mix (sampled frames)</h3>
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie dataKey="value" data={pieData} innerRadius={60} outerRadius={90} paddingAngle={3}>
                {pieData.map((entry) => (
                  <Cell key={entry.key} fill={EMOTION_COLORS[entry.key] || "#64748b"} />
                ))}
              </Pie>
              <Tooltip />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div className="chart-box">
          <h3>Presence signals</h3>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={barData}>
              <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 12 }} />
              <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8" }} />
              <Tooltip />
              <Bar dataKey="value" fill="#38bdf8" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="transcript-box">
        <h3>Transcript (Whisper)</h3>
        <p className="transcript">{data.voice.transcript || "—"}</p>
      </div>

      <div className="suggestions">
        <h3>Suggestions</h3>
        <ul>
          {data.suggestions.map((s, i) => (
            <li key={i} className={`prio-${s.priority}`}>
              <span className="tag">{s.category}</span>
              {s.message}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
