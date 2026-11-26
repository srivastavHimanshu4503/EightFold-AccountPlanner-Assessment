"use client";

import { useSyncExternalStore, type ReactNode } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BarChart3, Info } from "lucide-react";
import type { ChartBundle, Level } from "@/lib/schemas";
import { Badge, Card, cn, levelTone } from "./ui";

const subscribe = () => () => undefined;
/** True only in the browser. Recharts needs real dimensions, so charts render after hydration. */
const useIsClient = () => useSyncExternalStore(subscribe, () => true, () => false);

const SERIES = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)"];
const LEVEL_COLOR: Record<Level, string> = { HIGH: "var(--success)", MEDIUM: "var(--warning)", LOW: "var(--danger)" };
const KIND_COLOR: Record<string, string> = {
  filing: "var(--chart-4)",
  news: "var(--chart-1)",
  official: "var(--chart-2)",
  reference: "var(--chart-3)",
  other: "var(--muted-foreground)",
};

const axis = { stroke: "var(--muted-foreground)", fontSize: 11, tickLine: false, axisLine: false } as const;
const tooltipStyle = {
  contentStyle: { background: "var(--card)", border: "1px solid var(--border)", borderRadius: 10, fontSize: 12, color: "var(--card-foreground)" },
  labelStyle: { color: "var(--muted-foreground)" },
  itemStyle: { color: "var(--card-foreground)" },
};

const compact = (n: number, cur = "") => {
  const a = Math.abs(n);
  const [d, u] = a >= 1e12 ? [1e12, "T"] : a >= 1e9 ? [1e9, "B"] : a >= 1e6 ? [1e6, "M"] : [1, ""];
  return `${cur}${(n / d).toFixed(d === 1 ? 0 : 1)}${u}`;
};

function ChartCard({ title, subtitle, children, className }: { title: string; subtitle?: string; children: ReactNode; className?: string }) {
  return (
    <Card className={cn("flex flex-col gap-3 p-4", className)}>
      <div>
        <h3 className="text-sm font-semibold">{title}</h3>
        {subtitle ? <p className="text-xs text-muted-foreground">{subtitle}</p> : null}
      </div>
      <div className="min-h-0 flex-1">{children}</div>
    </Card>
  );
}

function Box({ h = 260, children }: { h?: number; children: ReactNode }) {
  const client = useIsClient();
  return (
    <div style={{ height: h }} className="w-full">
      {client ? (
        <ResponsiveContainer width="100%" height="100%" minWidth={0}>
          {children as React.ReactElement}
        </ResponsiveContainer>
      ) : null}
    </div>
  );
}

export function PriceChart({ data }: { data: NonNullable<ChartBundle["priceHistory"]> }) {
  const first = data.points[0]?.close ?? 0;
  const last = data.points.at(-1)?.close ?? 0;
  const change = first ? ((last - first) / first) * 100 : 0;
  return (
    <ChartCard
      title={`${data.ticker} share price`}
      subtitle={`5 years, monthly close (${data.currency}) · ${change >= 0 ? "+" : ""}${change.toFixed(0)}% over the period. Source: Yahoo Finance`}
    >
      <Box>
        <AreaChart data={data.points} margin={{ left: 0, right: 8, top: 8 }}>
          <defs>
            <linearGradient id="px" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--chart-1)" stopOpacity={0.35} />
              <stop offset="100%" stopColor="var(--chart-1)" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis dataKey="date" {...axis} minTickGap={36} />
          <YAxis {...axis} width={44} domain={["auto", "auto"]} tickFormatter={(v: number) => String(Math.round(v))} />
          <Tooltip {...tooltipStyle} formatter={(v) => [`${Number(v).toFixed(2)} ${data.currency}`, "Close"]} />
          <Area type="monotone" dataKey="close" stroke="var(--chart-1)" strokeWidth={2} fill="url(#px)" />
        </AreaChart>
      </Box>
    </ChartCard>
  );
}

export function AnnualChart({ data }: { data: NonNullable<ChartBundle["annual"]> }) {
  const rows = data.rows.map((r) => ({ year: r.year, Revenue: r.revenue, "Net income": r.netIncome }));
  return (
    <ChartCard title="Revenue and net income" subtitle={`Annual, ${data.currency}. Source: Yahoo Finance`}>
      <Box>
        <BarChart data={rows} margin={{ left: 0, right: 8, top: 8 }}>
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis dataKey="year" {...axis} />
          <YAxis {...axis} width={48} tickFormatter={(v: number) => compact(v)} />
          <Tooltip {...tooltipStyle} cursor={{ fill: "var(--muted)", opacity: 0.5 }} formatter={(v) => compact(Number(v), "$")} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey="Revenue" fill="var(--chart-1)" radius={[4, 4, 0, 0]} />
          <Bar dataKey="Net income" fill="var(--chart-4)" radius={[4, 4, 0, 0]} />
        </BarChart>
      </Box>
    </ChartCard>
  );
}

export function RadarCard({ data, title = "Competitive strength", note = "Relative 0-10 scores. These are analyst estimates by the model, not measured data." }: { data: NonNullable<ChartBundle["radar"]>; title?: string; note?: string }) {
  const rows = data.dimensions.map((d, i) => Object.fromEntries([["dim", d], ...data.series.map((s) => [s.name, s.values[i]])]));
  return (
    <ChartCard title={title} subtitle={note}>
      <Box h={300}>
        <RadarChart data={rows} outerRadius="72%">
          <PolarGrid stroke="var(--grid)" />
          <PolarAngleAxis dataKey="dim" tick={{ fill: "var(--muted-foreground)", fontSize: 11 }} />
          <PolarRadiusAxis domain={[0, 10]} tick={false} axisLine={false} />
          {data.series.map((s, i) => (
            <Radar key={s.name} name={s.name} dataKey={s.name} stroke={SERIES[i % SERIES.length]} fill={SERIES[i % SERIES.length]} fillOpacity={s.isTarget ? 0.28 : 0.08} strokeWidth={s.isTarget ? 2.5 : 1.5} />
          ))}
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Tooltip {...tooltipStyle} />
        </RadarChart>
      </Box>
    </ChartCard>
  );
}

export function MarketCapChart({ data }: { data: NonNullable<ChartBundle["marketCaps"]> }) {
  const rows = data.rows.map((r) => ({ name: r.name.replace(/\b(Inc|Corporation|Corp|Company|Holdings|Ltd|plc)\.?,?$/i, "").trim(), ticker: r.ticker, cap: r.marketCap, isTarget: r.isTarget }));
  return (
    <ChartCard title="Market capitalisation" subtitle="Listed companies only (USD). Real quotes from Yahoo Finance">
      <Box h={Math.max(200, rows.length * 44 + 30)}>
        <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 56, top: 4 }}>
          <CartesianGrid stroke="var(--grid)" horizontal={false} />
          <XAxis type="number" {...axis} tickFormatter={(v: number) => compact(v, "$")} />
          <YAxis type="category" dataKey="name" {...axis} width={120} />
          <Tooltip {...tooltipStyle} cursor={{ fill: "var(--muted)", opacity: 0.5 }} formatter={(v) => compact(Number(v), "$")} />
          <Bar dataKey="cap" radius={[0, 4, 4, 0]} label={{ position: "right", fill: "var(--muted-foreground)", fontSize: 11, formatter: (v: unknown) => compact(Number(v), "$") }}>
            {rows.map((r) => (
              <Cell key={r.ticker} fill={r.isTarget ? "var(--chart-1)" : "var(--chart-2)"} fillOpacity={r.isTarget ? 1 : 0.7} />
            ))}
          </Bar>
        </BarChart>
      </Box>
    </ChartCard>
  );
}

export function ConfidenceChart({ data }: { data: ChartBundle["confidence"] }) {
  const pie = (["HIGH", "MEDIUM", "LOW"] as Level[]).map((l) => ({ name: l, value: data.counts[l] })).filter((d) => d.value > 0);
  return (
    <ChartCard title="Data confidence" subtitle="How well each section is supported by evidence">
      <div className="flex flex-col items-center gap-4 sm:flex-row">
        <div className="w-40 shrink-0">
          <Box h={160}>
            <PieChart>
              <Pie data={pie} dataKey="value" nameKey="name" innerRadius={44} outerRadius={70} paddingAngle={3} stroke="none">
                {pie.map((d) => (
                  <Cell key={d.name} fill={LEVEL_COLOR[d.name as Level]} />
                ))}
              </Pie>
              <Tooltip {...tooltipStyle} />
            </PieChart>
          </Box>
        </div>
        <ul className="grid flex-1 grid-cols-1 gap-x-4 gap-y-1.5 text-sm sm:grid-cols-2">
          {data.sections.map((s) => (
            <li key={s.key} className="flex items-center justify-between gap-2">
              <span className="truncate">{s.title}</span>
              <Badge tone={levelTone(s.level)}>{s.level}</Badge>
            </li>
          ))}
        </ul>
      </div>
    </ChartCard>
  );
}

const KIND_LABEL: Record<string, string> = { filing: "Filings / IR", news: "News", official: "Company site", reference: "Reference", other: "Other" };

export function SourceMixChart({ data }: { data: ChartBundle["sourceMix"] }) {
  if (!data.length) return null;
  const total = data.reduce((a, b) => a + b.count, 0);
  const rows = data.map((d) => ({ name: KIND_LABEL[d.kind] ?? d.kind, kind: d.kind, value: d.count }));
  return (
    <ChartCard title="Source mix" subtitle={`${total} sources cited`}>
      <div className="flex flex-col items-center gap-4 sm:flex-row">
        <div className="w-40 shrink-0">
          <Box h={160}>
            <PieChart>
              <Pie data={rows} dataKey="value" nameKey="name" innerRadius={44} outerRadius={70} paddingAngle={3} stroke="none">
                {rows.map((d) => (
                  <Cell key={d.kind} fill={KIND_COLOR[d.kind] ?? "var(--muted-foreground)"} />
                ))}
              </Pie>
              <Tooltip {...tooltipStyle} />
            </PieChart>
          </Box>
        </div>
        <ul className="flex-1 space-y-1.5 text-sm">
          {rows.map((r) => (
            <li key={r.kind} className="flex items-center gap-2">
              <span className="size-2.5 rounded-full" style={{ background: KIND_COLOR[r.kind] }} aria-hidden />
              <span className="flex-1">{r.name}</span>
              <span className="tabular-nums text-muted-foreground">{r.value}</span>
            </li>
          ))}
        </ul>
      </div>
    </ChartCard>
  );
}

export function ChartsView({ charts }: { charts: ChartBundle }) {
  const any = charts.priceHistory || charts.annual || charts.radar || charts.marketCaps;
  return (
    <div className="space-y-4">
      {charts.notes.length > 0 && (
        <div className="flex gap-2 rounded-lg border bg-muted/50 p-3 text-xs text-muted-foreground">
          <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
          <ul className="space-y-0.5">
            {charts.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </div>
      )}
      <div className="grid gap-4" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 420px), 1fr))" }}>
        {charts.priceHistory && <PriceChart data={charts.priceHistory} />}
        {charts.annual && <AnnualChart data={charts.annual} />}
        {charts.radar && <RadarCard data={charts.radar} />}
        {charts.marketCaps && <MarketCapChart data={charts.marketCaps} />}
        <ConfidenceChart data={charts.confidence} />
        <SourceMixChart data={charts.sourceMix} />
      </div>
      {!any && (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <BarChart3 className="size-4" aria-hidden /> Only the confidence and source charts are available for this company.
        </p>
      )}
    </div>
  );
}
