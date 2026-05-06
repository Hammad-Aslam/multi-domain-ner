'use client';
import { useState } from 'react';
import axios from 'axios';
import styles from './page.module.css';

interface Entity {
  text: string;
  label: string;
  start: number;
  end: number;
  negated: boolean;
  confidence: number;
}

interface ExtractionResult {
  text: string;
  expanded_text: string;
  entities: Entity[];
  entity_count: number;
  negated_count: number;
}

const ENTITY_COLORS: Record<string, { bg: string; border: string; text: string }> = {
  Disease   : { bg: '#FAECE7', border: '#D85A30', text: '#712B13' },
  Drug      : { bg: '#EEEDFE', border: '#7F77DD', text: '#3C3489' },
  Symptom   : { bg: '#FAEEDA', border: '#BA7517', text: '#633806' },
  Treatment : { bg: '#E1F5EE', border: '#1D9E75', text: '#085041' },
  Body_Part : { bg: '#EAF3DE', border: '#639922', text: '#27500A' },
};

const SAMPLE_TEXTS = [
  "Patient was prescribed metformin for type 2 diabetes. She complained of chest pain and shortness of breath. Coronary bypass surgery was performed on the left ventricle.",
  "Pt c/o SOB and CP. Hx of DM2, HTN, CAD. No fever. Denies N/V. Started aspirin and lisinopril.",
  "Patient diagnosed with breast cancer and Alzheimer disease. No evidence of Parkinson disease. Chemotherapy was recommended.",
];

export default function Home() {
  const [text, setText]       = useState<string>(SAMPLE_TEXTS[0]);
  const [result, setResult]   = useState<ExtractionResult | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError]     = useState<string | null>(null);
  const [activeLabels, setActiveLabels] = useState<Set<string>>(
    new Set(Object.keys(ENTITY_COLORS))
  );

  const extract = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await axios.post('http://127.0.0.1:8001/extract', {
        text,
        expand_abbrevs  : true,
        detect_negation : true,
      });
      setResult(res.data);
    } catch {
      setError('Could not connect to backend. Make sure FastAPI is running on port 8001.');
    } finally {
      setLoading(false);
    }
  };

  const toggleLabel = (label: string) => {
    setActiveLabels(prev => {
      const next = new Set(prev);
      next.has(label) ? next.delete(label) : next.add(label);
      return next;
    });
  };

  const filteredEntities = result?.entities.filter(e => activeLabels.has(e.label)) ?? [];

  const renderHighlighted = () => {
    const displayText = result?.expanded_text || text;
    if (!filteredEntities.length) return <p>{displayText}</p>;

    const sorted = [...filteredEntities].sort((a, b) => a.start - b.start);
    const parts: React.ReactNode[] = [];
    let cursor = 0;

    sorted.forEach((ent, i) => {
      if (ent.start > cursor) {
        parts.push(<span key={`t${i}`}>{displayText.slice(cursor, ent.start)}</span>);
      }
      const colors = ENTITY_COLORS[ent.label] || { bg: '#f0f0f0', border: '#999', text: '#333' };
      parts.push(
        <mark key={`e${i}`} style={{
          backgroundColor: ent.negated ? '#f0f0f0' : colors.bg,
          borderBottom   : `2px solid ${ent.negated ? '#999' : colors.border}`,
          color          : ent.negated ? '#999' : colors.text,
          borderRadius   : '3px',
          padding        : '1px 3px',
          fontWeight     : 500,
          textDecoration : ent.negated ? 'line-through' : 'none',
          cursor         : 'help',
        }}
        title={`${ent.label} | Confidence: ${ent.confidence}% ${ent.negated ? '| NEGATED' : ''}`}
        >
          {displayText.slice(ent.start, ent.end)}
          <sup style={{ fontSize: '9px', marginLeft: '2px', fontWeight: 400 }}>
            {ent.label}
          </sup>
        </mark>
      );
      cursor = ent.end;
    });

    if (cursor < displayText.length) {
      parts.push(<span key="last">{displayText.slice(cursor)}</span>);
    }
    return <p style={{ lineHeight: 2.2 }}>{parts}</p>;
  };

  return (
    <main className={styles.main}>
      <div className={styles.container}>

        <div className={styles.header}>
          <h1>Multi-Domain NER</h1>
          <p>Clinical Named Entity Recognition · BioBERT · 5 entity types</p>
        </div>

        {/* Legend */}
        <div className={styles.legend}>
          {Object.entries(ENTITY_COLORS).map(([label, colors]) => (
            <button
              key={label}
              onClick={() => toggleLabel(label)}
              style={{
                background  : activeLabels.has(label) ? colors.bg : 'transparent',
                border      : `1px solid ${colors.border}`,
                color       : activeLabels.has(label) ? colors.text : '#999',
                padding     : '4px 12px',
                borderRadius: '20px',
                fontSize    : '12px',
                fontWeight  : 500,
                cursor      : 'pointer',
                transition  : 'all 0.15s',
              }}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Samples */}
        <div className={styles.samples}>
          {SAMPLE_TEXTS.map((s, i) => (
            <button key={i} className={styles.sampleBtn}
              onClick={() => { setText(s); setResult(null); }}>
              Sample {i + 1}
            </button>
          ))}
        </div>

        <textarea
          className={styles.textarea}
          value={text}
          onChange={e => { setText(e.target.value); setResult(null); }}
          rows={5}
          placeholder="Paste clinical text here..."
        />

        <button
          className={styles.extractBtn}
          onClick={extract}
          disabled={loading || !text.trim()}>
          {loading ? 'Extracting...' : 'Extract Entities'}
        </button>

        {error && <div className={styles.error}>{error}</div>}

        {result && (
          <div className={styles.results}>

            {/* Stats bar */}
            <div className={styles.statsBar}>
              <span>Total: <strong>{result.entity_count}</strong></span>
              {result.negated_count > 0 && (
                <span>Negated: <strong>{result.negated_count}</strong></span>
              )}
              {Object.keys(ENTITY_COLORS).map(label => {
                const count = result.entities.filter(e => e.label === label).length;
                if (!count) return null;
                const colors = ENTITY_COLORS[label];
                return (
                  <span key={label} style={{
                    background: colors.bg, color: colors.text,
                    padding: '2px 8px', borderRadius: '20px', fontSize: '11px',
                  }}>
                    {label}: {count}
                  </span>
                );
              })}
            </div>

            {/* Highlighted text */}
            <div className={styles.highlighted}>
              {renderHighlighted()}
            </div>

            {/* Entity table */}
            {filteredEntities.length > 0 && (
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>Entity</th>
                    <th>Label</th>
                    <th>Confidence</th>
                    <th>Negated</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredEntities.map((e, i) => {
                    const colors = ENTITY_COLORS[e.label] || { bg:'#f0f0f0', text:'#333' };
                    return (
                      <tr key={i} style={{ opacity: e.negated ? 0.5 : 1 }}>
                        <td style={{ textDecoration: e.negated ? 'line-through' : 'none' }}>
                          {e.text}
                        </td>
                        <td>
                          <span style={{
                            background: colors.bg, color: colors.text,
                            padding: '2px 8px', borderRadius: '20px',
                            fontSize: '11px', fontWeight: 500,
                          }}>
                            {e.label}
                          </span>
                        </td>
                        <td>
                          <div style={{ display:'flex', alignItems:'center', gap:'6px' }}>
                            <div style={{
                              width: `${e.confidence}%`, maxWidth: '80px',
                              height: '4px', background: colors.border,
                              borderRadius: '2px',
                            }}/>
                            <span style={{ fontSize:'11px', color:'#666' }}>
                              {e.confidence}%
                            </span>
                          </div>
                        </td>
                        <td style={{ fontSize:'11px', color: e.negated ? '#c0392b' : '#999' }}>
                          {e.negated ? '✗ negated' : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </main>
  );
}