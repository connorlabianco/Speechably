import React, { useState } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, ReferenceArea, ReferenceLine
} from 'recharts';
import Card from './layout/Card';
import '../styles/components/AffectTimeline.css';

const DIMENSIONS = [
  { key: 'arousal', label: 'Energy', low: 'calm', high: 'energetic' },
  { key: 'valence', label: 'Positivity', low: 'negative', high: 'positive' },
  { key: 'dominance', label: 'Assurance', low: 'hesitant', high: 'assured' },
];

const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

const RESID_DIMS = [['valence', 'positivity'], ['arousal', 'energy'], ['dominance', 'assurance']];
const signed = (v) => `${v >= 0 ? '+' : ''}${Number(v).toFixed(1)}`;

const STATUS_TEXT = {
  congruent: 'Tone matched words',
  incongruent: 'Tone and words disagree',
  uncertain: 'Possible mismatch (low confidence)',
  voice_adds: "Voice adds feeling the words don't",
  single_channel: 'Only one signal available',
};

function AffectTimeline({ affect }) {
  const [dim, setDim] = useState('arousal');
  const utts = (affect && affect.utterances) || [];
  if (!utts.length) {
    return (
      <Card className="affect-timeline-card">
        <p>No voice-vs-words data for this analysis. Re-analyze the recording to see it.</p>
      </Card>
    );
  }
  const d = DIMENSIONS.find((x) => x.key === dim);
  const data = utts.map((u) => ({
    t: (u.start + u.end) / 2,
    start: u.start,
    end: u.end,
    voice: u.voice ? u.voice[dim] : null,
    words: u.words ? u.words[dim] : null,
    perceived: u.perceived ? u.perceived[dim] : null,
    text: u.text,
    status: u.status,
    conflict: u.conflict,
    label: u.label,
    residual_z: u.residual_z,
    distance: u.distance,
  }));
  const conflicts = data.filter((x) => x.status === 'incongruent');
  const uncertain = data.filter((x) => x.status === 'uncertain');
  const voiceAdds = data.filter((x) => x.status === 'voice_adds');

  const TooltipBox = ({ active, payload }) => {
    if (!active || !payload || !payload.length) return null;
    const p = payload[0].payload;
    return (
      <div className="affect-tooltip">
        <div className="affect-tooltip-time">{fmt(p.start)} to {fmt(p.end)} · {p.label}</div>
        {p.text && <div className="affect-tooltip-text">“{p.text}”</div>}
        <div>Voice: {p.voice != null ? p.voice.toFixed(2) : 'n/a'} · Words: {p.words != null ? p.words.toFixed(2) : 'n/a'}</div>
        <div className={`affect-tooltip-status status-${p.status}`}>{STATUS_TEXT[p.status] || p.status}</div>
        {p.residual_z ? (
          <div className="affect-tooltip-resid">
            Voice vs. what these words predict (z): {RESID_DIMS.map(([k, name]) => `${name} ${signed(p.residual_z[k])}`).join(' · ')}
          </div>
        ) : p.distance != null && (
          <div className="affect-tooltip-resid">Distance between voice and words: {p.distance.toFixed(2)}</div>
        )}
        {p.conflict && <div className="affect-tooltip-msg">{p.conflict.message}</div>}
      </div>
    );
  };

  return (
    <Card className="affect-timeline-card">
      <div className="affect-header">
        <div className="affect-dims">
          {DIMENSIONS.map((x) => (
            <button key={x.key} type="button" className={`view-mode-btn ${dim === x.key ? 'active' : ''}`}
                    onClick={() => setDim(x.key)}>{x.label}</button>
          ))}
        </div>
        <div className="affect-legend-note">
          <span className="swatch swatch-conflict" /> mismatch
          <span className="swatch swatch-uncertain" /> possible mismatch
          <span className="swatch swatch-voice-adds" /> voice adds feeling the words don't
        </div>
      </div>
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={data} margin={{ top: 10, right: 20, bottom: 20, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={fmt}
                 label={{ value: 'Time', position: 'insideBottom', offset: -10 }} />
          <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]}
                 tickFormatter={(v) => (v === 0 ? d.low : v === 1 ? d.high : v)} width={80} />
          {conflicts.map((c, i) => (
            <ReferenceArea key={`c${i}`} x1={c.start} x2={c.end} fill="rgba(247, 37, 133, 0.14)" strokeOpacity={0} />
          ))}
          {voiceAdds.map((c, i) => (
            <ReferenceArea key={`v${i}`} x1={c.start} x2={c.end} fill="rgba(108, 117, 125, 0.12)" strokeOpacity={0} />
          ))}
          {uncertain.map((c, i) => (
            <ReferenceArea key={`u${i}`} x1={c.start} x2={c.end} fill="rgba(255, 209, 102, 0.18)" strokeOpacity={0} />
          ))}
          <ReferenceLine y={0.5} stroke="#adb5bd" strokeDasharray="4 4" />
          <Tooltip content={<TooltipBox />} />
          <Legend verticalAlign="top" height={30} />
          <Line type="monotone" dataKey="voice" name="Voice (audio only)" stroke="#4361ee" strokeWidth={2}
                dot={{ r: 3 }} connectNulls isAnimationActive={false} />
          <Line type="monotone" dataKey="words" name="Words (transcript only)" stroke="#f72585" strokeWidth={2}
                strokeDasharray="6 3" dot={{ r: 3 }} connectNulls isAnimationActive={false} />
          <Line type="monotone" dataKey="perceived" name="How it likely came across" stroke="#06d6a0"
                strokeWidth={1.5} dot={false} connectNulls isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      {affect.warnings && affect.warnings.length > 0 && (
        <p className="affect-warning">{affect.warnings.join(' ')}</p>
      )}
    </Card>
  );
}

export default AffectTimeline;
