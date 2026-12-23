import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  Download,
  GitBranch,
  Image as ImageIcon,
  Loader2,
} from "lucide-react";
import { api } from "../api";
import type { ConditionSpec, QuestionSpec, QuestionType, TaxonomyResponse } from "../types";

interface TaxonomyGraphProps {
  taxonomy: TaxonomyResponse;
  onSelectQuestion?: (questionId: string) => void;
}

type Direction = "LR" | "TD";

interface TypePalette {
  bg: string;
  stroke: string;
  badgeBg: string;
  badgeText: string;
  text: string;
}

const TYPE_PALETTES: Record<QuestionType, TypePalette> = {
  multilabel: {
    bg: "#171738",
    stroke: "#818cf8",
    badgeBg: "#312e81",
    badgeText: "#c7d2fe",
    text: "#e0e7ff",
  },
  choice: {
    bg: "#0b2938",
    stroke: "#22d3ee",
    badgeBg: "#164e63",
    badgeText: "#a5f3fc",
    text: "#cffafe",
  },
  boolean: {
    bg: "#34101f",
    stroke: "#fb7185",
    badgeBg: "#881337",
    badgeText: "#fecdd3",
    text: "#ffe4e6",
  },
  score: {
    bg: "#301d07",
    stroke: "#fbbf24",
    badgeBg: "#78350f",
    badgeText: "#fde68a",
    text: "#fef3c7",
  },
};

function collectReferencedQuestions(cond: ConditionSpec, out: Set<string>): void {
  if (cond.all) {
    cond.all.forEach((child) => collectReferencedQuestions(child, out));
  } else if (cond.any) {
    cond.any.forEach((child) => collectReferencedQuestions(child, out));
  } else if (cond.not) {
    collectReferencedQuestions(cond.not, out);
  } else if (cond.question) {
    out.add(cond.question);
  }
}

function getReferencedQuestions(cond: ConditionSpec): string[] {
  const refs = new Set<string>();
  collectReferencedQuestions(cond, refs);
  return Array.from(refs);
}

function collectTriggeredAnswers(cond: ConditionSpec, out: Map<string, Set<string>>): void {
  if (cond.all) {
    cond.all.forEach((child) => collectTriggeredAnswers(child, out));
    return;
  }
  if (cond.any) {
    cond.any.forEach((child) => collectTriggeredAnswers(child, out));
    return;
  }
  if (cond.not) {
    // Only highlight positive triggers inside direct conditions.
    return;
  }
  if (!cond.question) return;
  let bucket = out.get(cond.question);
  if (!bucket) {
    bucket = new Set<string>();
    out.set(cond.question, bucket);
  }
  if (cond.equals !== undefined) bucket.add(String(cond.equals));
  if (cond.in) cond.in.forEach((v) => bucket!.add(String(v)));
  if (cond.contains_all) cond.contains_all.forEach((v) => bucket!.add(String(v)));
}

function formatNumber(val: number): string {
  return Number.isInteger(val) ? String(val) : String(val);
}

function shortLeafLabel(cond: ConditionSpec): string {
  if (cond.equals !== undefined) return `= ${cond.equals}`;
  if (cond.not_equals !== undefined) return `!= ${cond.not_equals}`;
  if (cond.in) {
    return cond.in.length === 1 ? `in: ${cond.in[0]}` : `in: [${cond.in.join(", ")}]`;
  }
  if (cond.not_in) {
    return cond.not_in.length === 1
      ? `not in: ${cond.not_in[0]}`
      : `not in: [${cond.not_in.join(", ")}]`;
  }
  if (cond.contains_all) return `has all: [${cond.contains_all.join(", ")}]`;
  if (cond.gte !== undefined) return `>= ${formatNumber(cond.gte)}`;
  if (cond.gt !== undefined) return `> ${formatNumber(cond.gt)}`;
  if (cond.lte !== undefined) return `<= ${formatNumber(cond.lte)}`;
  if (cond.lt !== undefined) return `< ${formatNumber(cond.lt)}`;
  return cond.question ?? "";
}

function describeConditionFallback(cond: ConditionSpec): string {
  if (cond.all) {
    return cond.all
      .map((c) => (c.any ? `(${describeConditionFallback(c)})` : describeConditionFallback(c)))
      .join(" AND ");
  }
  if (cond.any) {
    return cond.any
      .map((c) => (c.all ? `(${describeConditionFallback(c)})` : describeConditionFallback(c)))
      .join(" OR ");
  }
  if (cond.not) {
    return `NOT (${describeConditionFallback(cond.not)})`;
  }
  return `${cond.question ?? ""} ${shortLeafLabel(cond)}`.trim();
}

function shortAnswerIds(question: QuestionSpec): string[] {
  if (question.type === "boolean") return ["true", "false"];
  return question.options.map((opt) => opt.id);
}

interface PillLayout {
  text: string;
  x: number;
  y: number;
  width: number;
  height: number;
  triggered: boolean;
}

interface GraphQuestionNode {
  kind: "question";
  id: string;
  question: QuestionSpec;
  layer: number;
  x: number;
  y: number;
  width: number;
  height: number;
  pills: PillLayout[];
  typeBadgeWidth: number;
  defaultLabel: string | null;
}

interface GraphGateNode {
  kind: "gate";
  id: string;
  label: "AND" | "OR" | "NOT";
  layer: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

type GraphNode = GraphQuestionNode | GraphGateNode;

interface GraphEdge {
  id: string;
  from: string;
  to: string;
  label: string | null;
  sourceQuestionIds: string[];
}

interface GraphLayout {
  nodes: GraphNode[];
  nodeMap: Map<string, GraphNode>;
  edges: GraphEdge[];
  width: number;
  height: number;
  dividerY: number | null;
}

function estimateMonoWidth(text: string, fontSize = 10): number {
  return Math.ceil(text.length * fontSize * 0.62);
}

function computeQuestionWaves(questions: QuestionSpec[]): Map<string, number> {
  const visibleSet = new Set(questions.map((q) => q.id));
  const inDegree = new Map<string, number>();
  const children = new Map<string, string[]>();

  for (const q of questions) {
    children.set(q.id, []);
    const deps = q.when
      ? getReferencedQuestions(q.when).filter((dep) => visibleSet.has(dep))
      : [];
    inDegree.set(q.id, deps.length);
  }
  for (const q of questions) {
    if (!q.when) continue;
    for (const dep of getReferencedQuestions(q.when)) {
      if (visibleSet.has(dep)) {
        children.get(dep)!.push(q.id);
      }
    }
  }

  const waves = new Map<string, number>();
  const remaining = new Set(questions.map((q) => q.id));
  let waveIdx = 0;

  while (remaining.size > 0) {
    const ready = questions
      .map((q) => q.id)
      .filter((id) => remaining.has(id) && (inDegree.get(id) ?? 0) === 0);
    if (ready.length === 0) {
      // Defensive fallback if an unvalidated cycle ever appears.
      for (const id of remaining) {
        waves.set(id, waveIdx);
      }
      break;
    }
    for (const id of ready) {
      waves.set(id, waveIdx);
      remaining.delete(id);
      for (const childId of children.get(id) ?? []) {
        inDegree.set(childId, (inDegree.get(childId) ?? 1) - 1);
      }
    }
    waveIdx += 1;
  }
  return waves;
}

function measureQuestionNode(
  question: QuestionSpec,
  layer: number,
  triggeredSet: Set<string> | undefined
): GraphQuestionNode {
  const padX = 12;
  const padTop = 10;
  const padBottom = 10;
  const pillGapX = 5;
  const pillGapY = 5;
  const pillHeight = 19;
  const headerHeight = 22;
  const typeBadgeWidth = Math.max(44, estimateMonoWidth(question.type.toUpperCase(), 9) + 12);
  const titleWidth = estimateMonoWidth(question.id, 11.5) + 12 + typeBadgeWidth;

  const ansIds = shortAnswerIds(question);
  const rawPillWidths = ansIds.map((ans) => estimateMonoWidth(ans, 10) + (triggeredSet?.has(ans) ? 18 : 12));
  const totalInlineWidth =
    rawPillWidths.reduce((sum, w) => sum + w, 0) + Math.max(0, ansIds.length - 1) * pillGapX;
  const maxContentWidth = Math.max(210, Math.min(280, Math.max(titleWidth, totalInlineWidth)));

  const defaultLabel =
    question.default_answer && question.default_answer.length > 0
      ? `default: ${question.default_answer.join(", ")}`
      : null;
  const defaultWidth = defaultLabel ? estimateMonoWidth(defaultLabel, 9.5) + 14 : 0;

  const contentWidth = Math.max(
    titleWidth,
    defaultWidth,
    Math.min(maxContentWidth, Math.max(180, totalInlineWidth))
  );

  // Wrap short answer pills cleanly inside contentWidth (zero dropped classes).
  const pills: PillLayout[] = [];
  let cursorX = padX;
  let cursorY = padTop + headerHeight + 8;
  let actualMaxRight = padX + Math.max(titleWidth, defaultWidth);

  ansIds.forEach((ans, idx) => {
    const w = rawPillWidths[idx];
    if (cursorX > padX && cursorX + w > padX + contentWidth) {
      cursorX = padX;
      cursorY += pillHeight + pillGapY;
    }
    pills.push({
      text: ans,
      x: cursorX,
      y: cursorY,
      width: w,
      height: pillHeight,
      triggered: Boolean(triggeredSet?.has(ans)),
    });
    actualMaxRight = Math.max(actualMaxRight, cursorX + w);
    cursorX += w + pillGapX;
  });

  let bottomY = cursorY + pillHeight;
  if (defaultLabel) {
    bottomY += 22;
  }

  return {
    kind: "question",
    id: question.id,
    question,
    layer,
    x: 0,
    y: 0,
    width: Math.max(200, actualMaxRight + padX),
    height: bottomY + padBottom,
    pills,
    typeBadgeWidth,
    defaultLabel,
  };
}

function buildGraphLayout(
  taxonomy: TaxonomyResponse,
  direction: Direction,
  relationsOnly: boolean
): GraphLayout {
  const participating = new Set<string>();
  const triggeredAnswersByParent = new Map<string, Set<string>>();

  for (const q of taxonomy.questions) {
    if (!q.when) continue;
    participating.add(q.id);
    for (const ref of getReferencedQuestions(q.when)) {
      participating.add(ref);
    }
    collectTriggeredAnswers(q.when, triggeredAnswersByParent);
  }

  const visibleQuestions = taxonomy.questions.filter(
    (q) => !relationsOnly || participating.has(q.id)
  );
  if (visibleQuestions.length === 0) {
    return { nodes: [], nodeMap: new Map(), edges: [], width: 0, height: 0, dividerY: null };
  }

  const relationalQuestions = visibleQuestions.filter((q) => participating.has(q.id));
  const standaloneQuestions = visibleQuestions.filter((q) => !participating.has(q.id));

  const outerPad = 28;
  const bandGap = 44;
  const relNodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];
  let relWidth = 0;
  let relHeight = 0;

  // Band 1: Relational DAG laid out in wave columns (LR) or rows (TD) from local (0, 0).
  if (relationalQuestions.length > 0) {
    const waves = computeQuestionWaves(relationalQuestions);
    let gateSeq = 0;

    for (const q of relationalQuestions) {
      const rawLayer = (waves.get(q.id) ?? 0) * 2;
      relNodes.push(measureQuestionNode(q, rawLayer, triggeredAnswersByParent.get(q.id)));
    }

    const emitCondition = (
      cond: ConditionSpec,
      targetId: string,
      targetRawLayer: number
    ): void => {
      const refs = getReferencedQuestions(cond);
      if (refs.length === 1) {
        const parentId = refs[0];
        let label: string;
        if (cond.question) {
          label = shortLeafLabel(cond);
        } else if (cond.not && cond.not.question) {
          label = `NOT (${shortLeafLabel(cond.not)})`;
        } else {
          label = describeConditionFallback(cond);
        }
        edges.push({
          id: `e_${edges.length}_${parentId}_${targetId}`,
          from: parentId,
          to: targetId,
          label,
          sourceQuestionIds: [parentId],
        });
        return;
      }

      gateSeq += 1;
      const gateId = `gate_${gateSeq}`;
      const gateLabel: "AND" | "OR" | "NOT" = cond.all ? "AND" : cond.any ? "OR" : "NOT";
      const gateRawLayer = Math.max(1, targetRawLayer - 1);
      relNodes.push({
        kind: "gate",
        id: gateId,
        label: gateLabel,
        layer: gateRawLayer,
        x: 0,
        y: 0,
        width: 58,
        height: 46,
      });

      const children = cond.all ?? cond.any ?? (cond.not ? [cond.not] : []);
      for (const child of children) {
        emitCondition(child, gateId, gateRawLayer);
      }
      edges.push({
        id: `e_${edges.length}_${gateId}_${targetId}`,
        from: gateId,
        to: targetId,
        label: null,
        sourceQuestionIds: refs,
      });
    };

    for (const q of relationalQuestions) {
      if (q.when) {
        emitCondition(q.when, q.id, (waves.get(q.id) ?? 0) * 2);
      }
    }

    // Compress raw layer indices to contiguous 0..L-1 while preserving order.
    const distinctLayers = Array.from(new Set(relNodes.map((n) => n.layer))).sort((a, b) => a - b);
    const layerIndexMap = new Map(distinctLayers.map((raw, idx) => [raw, idx]));
    const layers: GraphNode[][] = distinctLayers.map(() => []);
    for (const node of relNodes) {
      const idx = layerIndexMap.get(node.layer) ?? 0;
      node.layer = idx;
      layers[idx].push(node);
    }

    const layerGap = direction === "LR" ? 112 : 76;
    const nodeGap = direction === "LR" ? 20 : 24;

    const layerPrimarySizes = layers.map((group) =>
      Math.max(...group.map((n) => (direction === "LR" ? n.width : n.height)))
    );
    const layerCrossSizes = layers.map((group) => {
      const sum = group.reduce((acc, n) => acc + (direction === "LR" ? n.height : n.width), 0);
      return sum + Math.max(0, group.length - 1) * nodeGap;
    });

    const maxCross = Math.max(...layerCrossSizes);
    let primaryCursor = 0;

    layers.forEach((group, idx) => {
      const primarySize = layerPrimarySizes[idx];
      const crossTotal = layerCrossSizes[idx];
      let crossCursor = (maxCross - crossTotal) / 2;

      for (const node of group) {
        if (direction === "LR") {
          node.x = primaryCursor + (primarySize - node.width) / 2;
          node.y = crossCursor;
          crossCursor += node.height + nodeGap;
        } else {
          node.x = crossCursor;
          node.y = primaryCursor + (primarySize - node.height) / 2;
          crossCursor += node.width + nodeGap;
        }
      }
      primaryCursor += primarySize + layerGap;
    });

    const totalPrimary = primaryCursor - layerGap;
    relWidth = direction === "LR" ? totalPrimary : maxCross;
    relHeight = direction === "LR" ? maxCross : totalPrimary;
  }

  // Band 2: Standalone questions arranged in a balanced multi-column grid (max 4 cols).
  const standaloneNodes = standaloneQuestions.map((q) => measureQuestionNode(q, 0, undefined));
  const standaloneRows: GraphNode[][] = [];
  const rowWidths: number[] = [];
  const rowHeights: number[] = [];
  const gridGapX = 20;
  const gridGapY = 20;
  let standaloneWidth = 0;
  let standaloneHeight = 0;

  if (standaloneNodes.length > 0) {
    const n = standaloneNodes.length;
    const rowCount = Math.max(1, Math.ceil(n / 4));
    const cols = Math.ceil(n / rowCount);
    for (let i = 0; i < n; i += cols) {
      const row = standaloneNodes.slice(i, i + cols);
      standaloneRows.push(row);
      const rw =
        row.reduce((sum, node) => sum + node.width, 0) + Math.max(0, row.length - 1) * gridGapX;
      const rh = Math.max(...row.map((node) => node.height));
      rowWidths.push(rw);
      rowHeights.push(rh);
    }
    standaloneWidth = Math.max(...rowWidths);
    standaloneHeight =
      rowHeights.reduce((sum, h) => sum + h, 0) + Math.max(0, rowHeights.length - 1) * gridGapY;
  }

  // Combine both bands and center each horizontally inside the shared canvas width.
  const innerWidth = Math.max(360, relWidth, standaloneWidth);
  const totalWidth = innerWidth + outerPad * 2;
  const allNodes: GraphNode[] = [];

  if (relNodes.length > 0) {
    const relOffsetX = outerPad + (innerWidth - relWidth) / 2;
    const relOffsetY = outerPad;
    for (const node of relNodes) {
      node.x += relOffsetX;
      node.y += relOffsetY;
      allNodes.push(node);
    }
  }

  const dividerY =
    relNodes.length > 0 && standaloneNodes.length > 0
      ? outerPad + relHeight + bandGap / 2
      : null;

  let totalHeight = outerPad * 2 + relHeight;
  if (standaloneNodes.length > 0) {
    let rowY = relNodes.length > 0 ? outerPad + relHeight + bandGap : outerPad;
    standaloneRows.forEach((row, rIdx) => {
      const rw = rowWidths[rIdx];
      const rh = rowHeights[rIdx];
      let cursorX = outerPad + (innerWidth - rw) / 2;
      for (const node of row) {
        node.x = cursorX;
        node.y = rowY + (rh - node.height) / 2;
        cursorX += node.width + gridGapX;
        allNodes.push(node);
      }
      rowY += rh + gridGapY;
    });
    totalHeight =
      (relNodes.length > 0 ? outerPad + relHeight + bandGap : outerPad) +
      standaloneHeight +
      outerPad;
  }

  const nodeMap = new Map(allNodes.map((n) => [n.id, n]));

  return {
    nodes: allNodes,
    nodeMap,
    edges,
    width: totalWidth,
    height: Math.max(160, totalHeight),
    dividerY,
  };
}

function collectConnectedSubgraph(
  startId: string,
  edges: GraphEdge[]
): { nodes: Set<string>; edges: Set<string> } {
  const activeNodes = new Set<string>([startId]);
  const activeEdges = new Set<string>();

  const outgoing = new Map<string, GraphEdge[]>();
  const incoming = new Map<string, GraphEdge[]>();
  for (const edge of edges) {
    if (!outgoing.has(edge.from)) outgoing.set(edge.from, []);
    outgoing.get(edge.from)!.push(edge);
    if (!incoming.has(edge.to)) incoming.set(edge.to, []);
    incoming.get(edge.to)!.push(edge);
  }

  // Walk upstream.
  const upStack = [startId];
  const seenUp = new Set<string>([startId]);
  while (upStack.length > 0) {
    const cur = upStack.pop()!;
    for (const edge of incoming.get(cur) ?? []) {
      activeEdges.add(edge.id);
      activeNodes.add(edge.from);
      if (!seenUp.has(edge.from)) {
        seenUp.add(edge.from);
        upStack.push(edge.from);
      }
    }
  }

  // Walk downstream.
  const downStack = [startId];
  const seenDown = new Set<string>([startId]);
  while (downStack.length > 0) {
    const cur = downStack.pop()!;
    for (const edge of outgoing.get(cur) ?? []) {
      activeEdges.add(edge.id);
      activeNodes.add(edge.to);
      if (!seenDown.has(edge.to)) {
        seenDown.add(edge.to);
        downStack.push(edge.to);
      }
    }
  }

  return { nodes: activeNodes, edges: activeEdges };
}

function buildEdgeGeometry(
  edge: GraphEdge,
  nodeMap: Map<string, GraphNode>,
  direction: Direction
): { path: string; labelX: number; labelY: number } | null {
  const src = nodeMap.get(edge.from);
  const dst = nodeMap.get(edge.to);
  if (!src || !dst) return null;

  if (direction === "LR") {
    const x1 = src.x + src.width;
    const y1 = src.y + src.height / 2;
    const x2 = dst.x - 2;
    const y2 = dst.y + dst.height / 2;
    const dx = Math.max(36, Math.abs(x2 - x1) * 0.5);
    const cx1 = x1 + dx;
    const cx2 = x2 - dx;
    const path = `M ${x1} ${y1} C ${cx1} ${y1}, ${cx2} ${y2}, ${x2} ${y2}`;
    return {
      path,
      labelX: 0.125 * x1 + 0.375 * cx1 + 0.375 * cx2 + 0.125 * x2,
      labelY: 0.125 * y1 + 0.375 * y1 + 0.375 * y2 + 0.125 * y2,
    };
  }

  const x1 = src.x + src.width / 2;
  const y1 = src.y + src.height;
  const x2 = dst.x + dst.width / 2;
  const y2 = dst.y - 2;
  const dy = Math.max(32, Math.abs(y2 - y1) * 0.5);
  const cy1 = y1 + dy;
  const cy2 = y2 - dy;
  const path = `M ${x1} ${y1} C ${x1} ${cy1}, ${x2} ${cy2}, ${x2} ${y2}`;
  return {
    path,
    labelX: 0.125 * x1 + 0.375 * x1 + 0.375 * x2 + 0.125 * x2,
    labelY: 0.125 * y1 + 0.375 * cy1 + 0.375 * cy2 + 0.125 * y2,
  };
}

export function TaxonomyGraph({ taxonomy, onSelectQuestion }: TaxonomyGraphProps) {
  const [direction, setDirection] = useState<Direction>("LR");
  const [relationsOnly, setRelationsOnly] = useState(false);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [showMermaid, setShowMermaid] = useState(false);
  const [mermaidText, setMermaidText] = useState("");
  const [mermaidLoading, setMermaidLoading] = useState(false);
  const [mermaidError, setMermaidError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const layout = useMemo(
    () => buildGraphLayout(taxonomy, direction, relationsOnly),
    [taxonomy, direction, relationsOnly]
  );

  const activeHighlight = useMemo(() => {
    if (!hoveredId) return null;
    return collectConnectedSubgraph(hoveredId, layout.edges);
  }, [hoveredId, layout.edges]);

  useEffect(() => {
    let cancelled = false;
    setMermaidLoading(true);
    setMermaidError(null);
    api
      .getTaxonomyMermaid({ direction, relationsOnly, format: "mmd" })
      .then((text) => {
        if (!cancelled) setMermaidText(text);
      })
      .catch((err) => {
        if (!cancelled) {
          setMermaidError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        if (!cancelled) setMermaidLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [taxonomy.content_hash, direction, relationsOnly]);

  const handleCopyMermaid = async () => {
    try {
      const text =
        mermaidText ||
        (await api.getTaxonomyMermaid({ direction, relationsOnly, format: "mmd" }));
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch (err) {
      setMermaidError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDownloadSvg = () => {
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const cloned = svgEl.cloneNode(true) as SVGSVGElement;
    cloned.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const serializer = new XMLSerializer();
    const raw = serializer.serializeToString(cloned);
    const blob = new Blob([`<?xml version="1.0" encoding="UTF-8"?>\n${raw}`], {
      type: "image/svg+xml;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "taxonomy-graph.svg";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const mmdDownloadUrl = `/api/taxonomy/mermaid?direction=${direction}&relations_only=${relationsOnly}&format=mmd&download=true`;
  const mdDownloadUrl = `/api/taxonomy/mermaid?direction=${direction}&relations_only=${relationsOnly}&format=md&download=true`;

  const hasRelations = useMemo(
    () => taxonomy.questions.some((q) => Boolean(q.when)),
    [taxonomy.questions]
  );

  return (
    <div className="rounded-xl border border-slate-800 bg-surface-800">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <GitBranch className="h-4 w-4 text-indigo-400" />
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Taxonomy Graph
            </h3>
            <p className="text-[11px] text-slate-400">
              Short class IDs &amp; <code className="font-mono text-slate-300">when</code> relations
              (hover to trace paths, click a node to jump to its card)
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {/* Direction toggle */}
          <div className="inline-flex overflow-hidden rounded-md border border-slate-700 bg-surface-900 text-[11px]">
            {(["LR", "TD"] as const).map((dir) => (
              <button
                key={dir}
                type="button"
                onClick={() => setDirection(dir)}
                className={`px-2.5 py-1 font-mono font-medium transition ${
                  direction === dir
                    ? "bg-indigo-500 text-white"
                    : "text-slate-300 hover:bg-surface-700"
                }`}
                title={dir === "LR" ? "Left-to-right waves" : "Top-to-bottom waves"}
              >
                {dir}
              </button>
            ))}
          </div>

          {/* Scope toggle */}
          <div className="inline-flex overflow-hidden rounded-md border border-slate-700 bg-surface-900 text-[11px]">
            <button
              type="button"
              onClick={() => setRelationsOnly(false)}
              className={`px-2.5 py-1 font-medium transition ${
                !relationsOnly
                  ? "bg-indigo-500 text-white"
                  : "text-slate-300 hover:bg-surface-700"
              }`}
            >
              All questions
            </button>
            <button
              type="button"
              onClick={() => setRelationsOnly(true)}
              className={`px-2.5 py-1 font-medium transition ${
                relationsOnly
                  ? "bg-indigo-500 text-white"
                  : "text-slate-300 hover:bg-surface-700"
              }`}
            >
              Relations only
            </button>
          </div>

          <button
            type="button"
            onClick={() => void handleCopyMermaid()}
            disabled={mermaidLoading}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-surface-700 px-2.5 py-1 text-[11px] font-medium text-slate-100 hover:bg-surface-600 disabled:opacity-50"
          >
            {copied ? (
              <>
                <Check className="h-3 w-3 text-emerald-300" /> Copied
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" /> Copy Mermaid
              </>
            )}
          </button>

          <a
            href={mmdDownloadUrl}
            download="taxonomy.mmd"
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-surface-700 px-2.5 py-1 text-[11px] font-medium text-slate-100 hover:bg-surface-600"
          >
            <Download className="h-3 w-3" /> .mmd
          </a>
          <a
            href={mdDownloadUrl}
            download="taxonomy.md"
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-surface-700 px-2.5 py-1 text-[11px] font-medium text-slate-100 hover:bg-surface-600"
          >
            <Download className="h-3 w-3" /> .md
          </a>
          <button
            type="button"
            onClick={handleDownloadSvg}
            disabled={layout.nodes.length === 0}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-surface-700 px-2.5 py-1 text-[11px] font-medium text-slate-100 hover:bg-surface-600 disabled:opacity-40"
          >
            <ImageIcon className="h-3 w-3" /> .svg
          </button>
          <button
            type="button"
            onClick={() => setShowMermaid((prev) => !prev)}
            className="inline-flex items-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 text-[11px] font-medium text-indigo-200 hover:bg-indigo-500/25"
          >
            <Code2 className="h-3 w-3" />
            Mermaid Source
            {showMermaid ? (
              <ChevronDown className="h-3 w-3" />
            ) : (
              <ChevronRight className="h-3 w-3" />
            )}
          </button>
        </div>
      </div>

      {/* SVG Canvas */}
      <div className="overflow-auto bg-[#0b1120] px-4 py-3">
        {layout.nodes.length === 0 ? (
          <div className="flex flex-col items-center justify-center gap-2 py-12 text-center text-xs text-slate-400">
            <p>
              {hasRelations
                ? "No questions match the current filter."
                : "This taxonomy has no conditional 'when' relations yet."}
            </p>
            {relationsOnly && (
              <button
                type="button"
                onClick={() => setRelationsOnly(false)}
                className="rounded-md border border-slate-700 bg-surface-800 px-3 py-1 text-slate-200 hover:bg-surface-700"
              >
                Show all questions
              </button>
            )}
          </div>
        ) : (
          <svg
            ref={svgRef}
            width={layout.width}
            height={layout.height}
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            className="mx-auto block shrink-0"
            role="img"
            aria-label={`${taxonomy.name} question dependency graph`}
          >
            <defs>
              <marker
                id="tg-arrow"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#818cf8" />
              </marker>
              <marker
                id="tg-arrow-dim"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
              </marker>
            </defs>

            {/* Solid background so downloaded SVGs render cleanly anywhere */}
            <rect
              x="0"
              y="0"
              width={layout.width}
              height={layout.height}
              rx="10"
              fill="#0b1120"
            />

            {/* Optional subtle divider between relational DAG and standalone questions grid */}
            {layout.dividerY !== null && (
              <g>
                <line
                  x1={28}
                  y1={layout.dividerY}
                  x2={layout.width - 28}
                  y2={layout.dividerY}
                  stroke="#334155"
                  strokeWidth="1"
                  strokeDasharray="4 4"
                />
                <rect
                  x={layout.width / 2 - 74}
                  y={layout.dividerY - 9}
                  width={148}
                  height={18}
                  rx={9}
                  fill="#0b1120"
                />
                <text
                  x={layout.width / 2}
                  y={layout.dividerY}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fontFamily="ui-sans-serif, system-ui, sans-serif"
                  fontSize="9"
                  fontWeight="600"
                  letterSpacing="0.08em"
                  fill="#64748b"
                >
                  STANDALONE QUESTIONS
                </text>
              </g>
            )}

            {/* Edges */}
            <g>
              {layout.edges.map((edge) => {
                const geom = buildEdgeGeometry(edge, layout.nodeMap, direction);
                if (!geom) return null;
                const isLit = !activeHighlight || activeHighlight.edges.has(edge.id);
                const labelWidth = edge.label ? estimateMonoWidth(edge.label, 9.5) + 14 : 0;
                return (
                  <g
                    key={edge.id}
                    opacity={isLit ? 1 : 0.2}
                    style={{ transition: "opacity 140ms ease" }}
                  >
                    <path
                      d={geom.path}
                      fill="none"
                      stroke={isLit && activeHighlight ? "#a5b4fc" : "#6366f1"}
                      strokeWidth={isLit && activeHighlight ? 2.2 : 1.6}
                      markerEnd={isLit ? "url(#tg-arrow)" : "url(#tg-arrow-dim)"}
                    />
                    {edge.label && (
                      <g transform={`translate(${geom.labelX}, ${geom.labelY})`}>
                        <rect
                          x={-labelWidth / 2}
                          y={-9.5}
                          width={labelWidth}
                          height={19}
                          rx={9.5}
                          fill="#0f172a"
                          stroke={isLit && activeHighlight ? "#a5b4fc" : "#4f46e5"}
                          strokeWidth="1"
                        />
                        <text
                          textAnchor="middle"
                          dominantBaseline="central"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
                          fontSize="9.5"
                          fill="#e0e7ff"
                        >
                          {edge.label}
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}
            </g>

            {/* Nodes */}
            <g>
              {layout.nodes.map((node) => {
                const isLit = !activeHighlight || activeHighlight.nodes.has(node.id);
                if (node.kind === "gate") {
                  const cx = node.x + node.width / 2;
                  const cy = node.y + node.height / 2;
                  const points = `${cx},${node.y} ${node.x + node.width},${cy} ${cx},${node.y + node.height} ${node.x},${cy}`;
                  return (
                    <g
                      key={node.id}
                      opacity={isLit ? 1 : 0.2}
                      style={{ transition: "opacity 140ms ease" }}
                    >
                      <polygon
                        points={points}
                        fill="#1e293b"
                        stroke={isLit && activeHighlight ? "#cbd5e1" : "#64748b"}
                        strokeWidth="1.5"
                      />
                      <text
                        x={cx}
                        y={cy}
                        textAnchor="middle"
                        dominantBaseline="central"
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
                        fontSize="10"
                        fontWeight="700"
                        fill="#f8fafc"
                      >
                        {node.label}
                      </text>
                    </g>
                  );
                }

                const palette = TYPE_PALETTES[node.question.type];
                const isHovered = hoveredId === node.id;
                return (
                  <g
                    key={node.id}
                    transform={`translate(${node.x}, ${node.y})`}
                    opacity={isLit ? 1 : 0.22}
                    style={{ cursor: "pointer", transition: "opacity 140ms ease" }}
                    onMouseEnter={() => setHoveredId(node.id)}
                    onMouseLeave={() => setHoveredId((prev) => (prev === node.id ? null : prev))}
                    onClick={() => onSelectQuestion?.(node.id)}
                  >
                    <rect
                      x={0}
                      y={0}
                      width={node.width}
                      height={node.height}
                      rx={8}
                      fill={palette.bg}
                      stroke={isHovered ? "#f8fafc" : palette.stroke}
                      strokeWidth={isHovered ? 2.2 : 1.4}
                    />

                    {/* Question ID header */}
                    <text
                      x={12}
                      y={21}
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
                      fontSize="11.5"
                      fontWeight="700"
                      fill={palette.text}
                    >
                      {node.question.id}
                    </text>

                    {/* Type badge */}
                    <rect
                      x={node.width - node.typeBadgeWidth - 10}
                      y={9}
                      width={node.typeBadgeWidth}
                      height={17}
                      rx={4}
                      fill={palette.badgeBg}
                    />
                    <text
                      x={node.width - node.typeBadgeWidth / 2 - 10}
                      y={17.5}
                      textAnchor="middle"
                      dominantBaseline="central"
                      fontFamily="ui-sans-serif, system-ui, sans-serif"
                      fontSize="8.5"
                      fontWeight="600"
                      fill={palette.badgeText}
                    >
                      {node.question.type.toUpperCase()}
                    </text>

                    {/* Divider */}
                    <line
                      x1={10}
                      y1={32}
                      x2={node.width - 10}
                      y2={32}
                      stroke={palette.stroke}
                      strokeOpacity="0.25"
                      strokeWidth="1"
                    />

                    {/* Short answer ID pills */}
                    {node.pills.map((pill) => (
                      <g key={`${node.id}-${pill.text}`} transform={`translate(${pill.x}, ${pill.y})`}>
                        <rect
                          x={0}
                          y={0}
                          width={pill.width}
                          height={pill.height}
                          rx={4}
                          fill={pill.triggered ? "#312e81" : "#0f172a"}
                          stroke={pill.triggered ? "#fbbf24" : "#334155"}
                          strokeWidth={pill.triggered ? 1.2 : 1}
                        />
                        {pill.triggered && (
                          <circle cx={6.5} cy={pill.height / 2} r={2.2} fill="#fbbf24" />
                        )}
                        <text
                          x={pill.triggered ? 12 : 6}
                          y={pill.height / 2}
                          dominantBaseline="central"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
                          fontSize="10"
                          fill={pill.triggered ? "#fef3c7" : "#cbd5e1"}
                        >
                          {pill.text}
                        </text>
                      </g>
                    ))}

                    {/* Optional default_answer badge */}
                    {node.defaultLabel && (
                      <text
                        x={12}
                        y={node.height - 11}
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
                        fontSize="9.5"
                        fill="#94a3b8"
                      >
                        {node.defaultLabel}
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          </svg>
        )}
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 px-4 py-2 text-[10px] text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm border border-indigo-400 bg-indigo-950" />
            multilabel
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm border border-cyan-400 bg-cyan-950" />
            choice
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm border border-rose-400 bg-rose-950" />
            boolean
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm border border-amber-400 bg-amber-950" />
            score
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-full bg-amber-400" />
            triggers follow-up
          </span>
        </div>
        <span>Pure schema · {layout.nodes.filter((n) => n.kind === "question").length} question(s)</span>
      </div>

      {/* Collapsible Mermaid Source Preview */}
      {showMermaid && (
        <div className="border-t border-slate-800 bg-surface-900/90 p-4">
          <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
            <span>Mermaid flowchart preview ({direction}{relationsOnly ? ", relations only" : ""})</span>
            {mermaidLoading && (
              <span className="inline-flex items-center gap-1 text-slate-300">
                <Loader2 className="h-3 w-3 animate-spin" /> Updating...
              </span>
            )}
          </div>
          {mermaidError ? (
            <div className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {mermaidError}
            </div>
          ) : (
            <pre className="max-h-80 overflow-auto rounded-lg bg-surface-900 p-3 font-mono text-[11px] leading-relaxed text-slate-300">
              {mermaidText}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
