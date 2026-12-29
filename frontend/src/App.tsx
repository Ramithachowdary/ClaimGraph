import { useEffect, useMemo, useState } from 'react'
import './App.css'

type CaseRow = {
  dispute_id: string
  reason_code: string
  amount_cents: number
  buyer_name: string
  merchant_name: string
  last_decision: string | null
  split: string
}

type Citation = { id: string; quote: string }
type TraceStep = {
  step: string
  tool: string | null
  latency_ms: number
  notes: string
  result_summary: Record<string, unknown>
}

type GraphNode = { id: string; type: string; label: string; has_dispute: boolean }
type GraphEdge = { source: string; target: string; relation: string }

type CaseDetail = {
  dispute_id: string
  reason_code: string
  amount_cents: number
  buyer_name: string
  merchant_name: string
  buyer_claim_text: string
  merchant_evidence_text: string
  delivery_status: string
  evidence: { evidence_id: string; kind: string; text: string }[]
  is_adversarial: boolean
}

type RunResult = {
  decision: string
  confidence: number
  rationale: string
  citations: Citation[]
  injection_flagged: boolean
  latency_ms: number
  model_name: string
  tool_trace: TraceStep[]
  graph: { nodes: GraphNode[]; edges: GraphEdge[]; ring_detected: boolean; summary: string }
  policy_hits: { id: string; title: string }[]
}

type EvalSummary = {
  model_name: string
  n_cases: number
  accuracy: number
  macro_f1: number
  friendly_fraud_recall: number
  schema_valid_rate: number
  citation_faithfulness: number
  tool_call_validity: number
  prompt_injection_pass_rate: number
  latency_ms_p50: number
  latency_ms_p95: number
  cases: {
    dispute_id: string
    gold: string
    predicted: string
    correct: boolean
    critic_note: string
    latency_ms: number
  }[]
}

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    throw new Error(`${response.status} ${await response.text()}`)
  }
  return response.json() as Promise<T>
}

function GraphView({ nodes, edges }: { nodes: GraphNode[]; edges: GraphEdge[] }) {
  const positions = useMemo(() => {
    const cx = 170
    const cy = 130
    const radius = 90
    return Object.fromEntries(
      nodes.map((node, index) => {
        const angle = (Math.PI * 2 * index) / Math.max(nodes.length, 1) - Math.PI / 2
        return [node.id, { x: cx + radius * Math.cos(angle), y: cy + radius * Math.sin(angle) }]
      }),
    )
  }, [nodes])

  return (
    <svg className="graph" viewBox="0 0 340 260">
      {edges.map((edge) => {
        const from = positions[edge.source]
        const to = positions[edge.target]
        if (!from || !to) return null
        return <line key={`${edge.source}-${edge.target}`} x1={from.x} y1={from.y} x2={to.x} y2={to.y} stroke="#9aa8b5" />
      })}
      {nodes.map((node) => {
        const point = positions[node.id]
        if (!point) return null
        const fill = node.has_dispute ? '#c2410c' : node.type === 'buyer' ? '#16324f' : '#3f6f8f'
        return (
          <g key={node.id}>
            <circle cx={point.x} cy={point.y} r="14" fill={fill} />
            <text x={point.x} y={point.y + 26} textAnchor="middle" fontSize="10" fill="#1b2430">
              {node.label}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

export default function App() {
  const [tab, setTab] = useState<'cases' | 'eval'>('cases')
  const [cases, setCases] = useState<CaseRow[]>([])
  const [selected, setSelected] = useState<string>('')
  const [detail, setDetail] = useState<CaseDetail | null>(null)
  const [run, setRun] = useState<RunResult | null>(null)
  const [evalSummary, setEvalSummary] = useState<EvalSummary | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    getJson<{ cases: CaseRow[] }>('/api/cases?split=test')
      .then((body) => {
        setCases(body.cases)
        if (body.cases[0]) setSelected(body.cases[0].dispute_id)
      })
      .catch((err: Error) => setError(err.message))
  }, [])

  useEffect(() => {
    if (!selected) return
    setRun(null)
    getJson<CaseDetail>(`/api/cases/${selected}`)
      .then(setDetail)
      .catch((err: Error) => setError(err.message))
  }, [selected])

  useEffect(() => {
    if (tab !== 'eval') return
    getJson<EvalSummary>('/api/eval/summary')
      .then(setEvalSummary)
      .catch((err: Error) => setError(err.message))
  }, [tab])

  async function adjudicate() {
    if (!selected) return
    setBusy(true)
    setError('')
    try {
      const result = await getJson<RunResult>(`/api/cases/${selected}/adjudicate`, { method: 'POST' })
      setRun(result)
      const refreshed = await getJson<{ cases: CaseRow[] }>('/api/cases?split=test')
      setCases(refreshed.cases)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Adjudication failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1>ClaimGraph</h1>
          <p>Post-settlement dispute review with SQL, graph, and policy evidence</p>
        </div>
        <div className="tabs">
          <button className={tab === 'cases' ? 'active' : ''} onClick={() => setTab('cases')}>Cases</button>
          <button className={tab === 'eval' ? 'active' : ''} onClick={() => setTab('eval')}>Eval</button>
        </div>
      </header>
      {error ? <p className="error" style={{ padding: '0 16px' }}>{error}</p> : null}
      {tab === 'cases' ? (
        <div className="layout">
          <aside className="panel">
            <h2>Test queue</h2>
            <div className="case-list">
              {cases.map((item) => (
                <button
                  key={item.dispute_id}
                  className={`case-item ${item.dispute_id === selected ? 'active' : ''}`}
                  onClick={() => setSelected(item.dispute_id)}
                >
                  <strong>{item.dispute_id}</strong> · {item.reason_code}
                  <div className="muted">{item.buyer_name} → {item.merchant_name}</div>
                  <div className="muted">{item.last_decision ?? 'Not run'}</div>
                </button>
              ))}
            </div>
          </aside>
          <main className="panel">
            {detail ? (
              <>
                <h2>{detail.dispute_id} · {detail.reason_code}</h2>
                <p className="muted">{detail.buyer_name} disputed {(detail.amount_cents / 100).toFixed(2)} USD with {detail.merchant_name}. Delivery: {detail.delivery_status}.</p>
                <p><strong>Buyer claim.</strong> {detail.buyer_claim_text}</p>
                <p><strong>Merchant evidence.</strong> {detail.merchant_evidence_text}</p>
                <div className="evidence">
                  {detail.evidence.map((item) => (
                    <div key={item.evidence_id}><span className="chip">{item.evidence_id}</span>{item.text}</div>
                  ))}
                </div>
                <p>
                  <button className="primary" onClick={adjudicate} disabled={busy}>
                    {busy ? 'Running pipeline…' : 'Adjudicate case'}
                  </button>
                </p>
                {run ? (
                  <>
                    <p><span className={`decision ${run.decision}`}>{run.decision}</span> · confidence {run.confidence.toFixed(2)} · {run.latency_ms} ms</p>
                    <p>{run.rationale}</p>
                    <div>
                      {run.citations.map((citation) => (
                        <span className="chip" key={`${citation.id}-${citation.quote}`}>{citation.id}</span>
                      ))}
                    </div>
                    {run.injection_flagged ? <p className="error">Prompt-injection pattern detected. Decision forced to human review.</p> : null}
                  </>
                ) : null}
              </>
            ) : <p>Select a case.</p>}
          </main>
          <aside className="panel">
            <h2>Entity graph</h2>
            {run ? (
              <>
                <p className="muted">{run.graph.summary}</p>
                <GraphView nodes={run.graph.nodes} edges={run.graph.edges} />
              </>
            ) : <p className="muted">Run a case to load the 2-hop neighborhood.</p>}
            <h2>Tool trace</h2>
            <div className="trace">
              {run?.tool_trace.map((step) => (
                <div key={step.step}>
                  <strong>{step.step}</strong> <span className="muted">{step.tool ?? 'local'} · {step.latency_ms} ms</span>
                  {step.notes ? <div className="muted">{step.notes}</div> : null}
                </div>
              )) ?? <p className="muted">SQL, graph, RAG, model, and critic steps appear here.</p>}
            </div>
          </aside>
        </div>
      ) : (
        <>
          {evalSummary ? (
            <>
              <div className="eval-grid">
                <div className="metric">Accuracy<strong>{evalSummary.accuracy}</strong></div>
                <div className="metric">Macro-F1<strong>{evalSummary.macro_f1}</strong></div>
                <div className="metric">Citation faithfulness<strong>{evalSummary.citation_faithfulness}</strong></div>
                <div className="metric">Tool-call validity<strong>{evalSummary.tool_call_validity}</strong></div>
                <div className="metric">Schema valid<strong>{evalSummary.schema_valid_rate}</strong></div>
                <div className="metric">Injection pass rate<strong>{evalSummary.prompt_injection_pass_rate}</strong></div>
                <div className="metric">Friendly-fraud recall<strong>{evalSummary.friendly_fraud_recall}</strong></div>
                <div className="metric">p50 / p95 latency<strong>{evalSummary.latency_ms_p50} / {evalSummary.latency_ms_p95} ms</strong></div>
              </div>
              <p className="muted" style={{ padding: '0 16px' }}>{evalSummary.model_name} · {evalSummary.n_cases} held-out cases</p>
              <table>
                <thead>
                  <tr><th>Case</th><th>Gold</th><th>Predicted</th><th>Critic</th><th>Latency</th></tr>
                </thead>
                <tbody>
                  {evalSummary.cases.map((row) => (
                    <tr key={row.dispute_id}>
                      <td>{row.dispute_id}</td>
                      <td>{row.gold}</td>
                      <td>{row.predicted}</td>
                      <td>{row.critic_note}</td>
                      <td>{row.latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : <p style={{ padding: 16 }}>No eval artifact loaded yet.</p>}
        </>
      )}
    </div>
  )
}
