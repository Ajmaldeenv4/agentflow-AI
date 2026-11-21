import { Background, type Edge, MarkerType, type Node, ReactFlow } from '@xyflow/react'
import '@xyflow/react/dist/style.css'

const WORKERS = [
  { id: 'researcher', label: 'Researcher', x: 0 },
  { id: 'analyzer', label: 'Analyzer', x: 220 },
  { id: 'validator', label: 'Validator', x: 440 },
  { id: 'reporter', label: 'Reporter', x: 660 },
]

interface Props {
  activeAgent: string | null
  agentsSeen: string[]
  hierarchical?: boolean
}

function nodeStyle(active: boolean, seen: boolean) {
  return {
    width: 150,
    padding: 10,
    borderRadius: 12,
    fontWeight: 600,
    fontSize: 13,
    border: active ? '2px solid #4f46e5' : '1px solid #cbd5e1',
    background: active ? '#eef2ff' : seen ? '#f8fafc' : '#ffffff',
    color: seen || active ? '#0f172a' : '#64748b',
    boxShadow: active ? '0 0 0 6px rgba(79, 70, 229, 0.15)' : 'none',
    transition: 'all 200ms ease',
  }
}

export function AgentGraph({ activeAgent, agentsSeen, hierarchical = false }: Props) {
  const y = hierarchical ? 120 : 30
  const nodes: Node[] = WORKERS.map((w) => ({
    id: w.id,
    position: { x: w.x, y },
    data: { label: activeAgent === w.id ? `● ${w.label}` : w.label },
    style: nodeStyle(activeAgent === w.id, agentsSeen.includes(w.id)),
    draggable: false,
    connectable: false,
  }))
  const arrow = { type: MarkerType.ArrowClosed, color: '#94a3b8' }
  const edges: Edge[] = [
    { id: 'r-a', source: 'researcher', target: 'analyzer' },
    { id: 'a-v', source: 'analyzer', target: 'validator', label: 'draft' },
    { id: 'v-a', source: 'validator', target: 'analyzer', label: 'feedback', type: 'smoothstep' },
    { id: 'v-r', source: 'validator', target: 'reporter', label: 'validated' },
  ].map((edge) => ({
    ...edge,
    markerEnd: arrow,
    animated: activeAgent === edge.target,
    style: { stroke: '#94a3b8' },
  }))

  if (hierarchical) {
    nodes.push({
      id: 'manager',
      position: { x: 330, y: 0 },
      data: { label: activeAgent === 'manager' ? '● Manager' : 'Manager' },
      style: nodeStyle(activeAgent === 'manager', agentsSeen.includes('manager')),
      draggable: false,
      connectable: false,
    })
    for (const worker of ['researcher', 'analyzer', 'reporter']) {
      edges.push({
        id: `m-${worker}`,
        source: 'manager',
        target: worker,
        markerEnd: arrow,
        style: { stroke: '#cbd5e1', strokeDasharray: '4 4' },
      })
    }
  }

  return (
    <div
      className="h-56 w-full rounded-xl border border-slate-200 bg-white dark:border-slate-800"
      aria-label="Agent graph"
    >
      <ReactFlow
        nodes={nodes}
        edges={edges}
        fitView
        nodesDraggable={false}
        nodesConnectable={false}
        zoomOnScroll={false}
        panOnDrag={false}
        proOptions={{ hideAttribution: true }}
      >
        <Background gap={20} color="#e2e8f0" />
      </ReactFlow>
    </div>
  )
}
