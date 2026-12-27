// src/api.ts
// Typed FastAPI client matching real results/*.json schemas.

export interface FLRound {
  round: number;
  strategy?: string;
  loss?: number;
  accuracy: number;
  f1: number;
  attack_recall?: number;
  fpr?: number;
  pr_auc?: number;
  roc_auc?: number;
  rejected_clients?: number[];
  clients: number;
  timestamp: string;
}

export interface FLMetrics {
  strategy?: string;
  rounds: FLRound[];
}

export interface BaselineMetrics {
  final_metrics?: {
    loss?: number;
    accuracy: number;
    f1_weighted: number;
    precision_weighted: number;
    recall_weighted: number;
    attack_recall?: number;
    attack_precision?: number;
    fpr?: number;
    roc_auc?: number;
    pr_auc?: number;
    confusion_matrix: number[][];
    per_class_recall: number[];
    n_samples: number;
  };
  history?: {
    train_loss: number[];
    train_acc: number[];
    val_loss: number[];
    val_acc: number[];
  };
  class_names?: Record<string, string>;
}

export interface TwinEvent {
  tick: number;
  substation: string;
  true_class: string;
  predicted_class: string;
  confidence: number;
  risk: number;
  was_injected: boolean;
  dynamic_threshold: number;
  relative_threshold_per_tick?: number;
  peak_branch_pu?: number;
  physically_safe?: boolean;
  flagged: boolean;
}

export interface ARAAction {
  tick: number;
  substation: string;
  from_state: string;
  to_state: string;
  reason: string;
  mitre_ics?: { tactic: string; technique: string } | null;
  was_attack_tick: boolean;
  evidence: Record<string, unknown>;
  timestamp: string;
}

export interface NodeInfo {
  id: string;
  location: string;
  type: string;
  status: 'online' | 'offline' | 'unknown';
  accuracy: number | null;
  f1: number | null;
  attack_recall?: number | null;
  last_seen: string | null;
}

export interface NodeStatus {
  nodes: NodeInfo[];
  fl_rounds_done: number;
}

const BASE = '/api';

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`HTTP ${res.status} ${path}`);
  return res.json() as Promise<T>;
}

export const api = {
  flMetrics:  () => get<FLMetrics>('/fl-metrics'),
  baseline:   () => get<BaselineMetrics>('/baseline'),
  twinEvents: (limit = 4500) => get<TwinEvent[]>(`/twin-events?limit=${limit}`),
  araActions: () => get<ARAAction[]>('/ara-actions'),
  nodeStatus: () => get<NodeStatus>('/node-status'),
  health:     () => get<{ status: string; time: string }>('/health'),
};
