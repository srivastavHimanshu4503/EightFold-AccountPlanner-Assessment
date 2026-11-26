"use client";

import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from "recharts";
import { ExternalLink, Trophy } from "lucide-react";
import type { Comparison } from "@/lib/schemas";
import { RadarCard } from "./Charts";
import { Badge, Card, cn } from "./ui";
import { useSyncExternalStore } from "react";
import { ResponsiveContainer } from "recharts";

const subscribe = () => () => undefined;
const useIsClient = () => useSyncExternalStore(subscribe, () => true, () => false);

function MetricChart({ m, a, b }: { m: Comparison["metrics"][number]; a: string; b: string }) {
  const client = useIsClient();
  const row = [{ name: m.label, [a]: m.a ?? 0, [b]: m.b ?? 0 }];
  return (
    <Card className="p-4">
      <h4 className="mb-2 text-sm font-semibold">
        {m.label} <span className="font-normal text-muted-foreground">({m.unit})</span>
      </h4>
      <div className="h-36">
        {client && (
          <ResponsiveContainer width="100%" height="100%" minWidth={0}>
            <BarChart data={row} layout="vertical" margin={{ left: 0, right: 40 }}>
              <CartesianGrid stroke="var(--grid)" horizontal={false} />
              <XAxis type="number" stroke="var(--muted-foreground)" fontSize={11} tickLine={false} axisLine={false} />
              <YAxis type="category" dataKey="name" hide />
              <Tooltip
                cursor={{ fill: "var(--muted)", opacity: 0.5 }}
                contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 10, fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey={a} fill="var(--chart-1)" radius={[0, 4, 4, 0]} label={{ position: "right", fontSize: 11, fill: "var(--muted-foreground)" }} />
              <Bar dataKey={b} fill="var(--chart-3)" radius={[0, 4, 4, 0]} label={{ position: "right", fontSize: 11, fill: "var(--muted-foreground)" }} />
            </BarChart>
          </ResponsiveContainer>
        )}
      </div>
    </Card>
  );
}

export function CompareView({ data }: { data: Comparison }) {
  return (
    <div className="space-y-4">
      <Card className="space-y-3 p-4">
        <h3 className="text-base font-semibold">
          {data.companyA} <span className="text-muted-foreground">vs</span> {data.companyB}
        </h3>
        <p className="text-sm leading-relaxed">{data.summary}</p>
        <div className="flex gap-2 rounded-lg bg-accent px-3 py-2.5 text-sm text-accent-foreground">
          <Trophy className="mt-0.5 size-4 shrink-0" aria-hidden />
          <p>{data.recommendation}</p>
        </div>
      </Card>

      <Card className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[560px] text-sm">
            <thead>
              <tr className="border-b bg-muted/50 text-left text-xs uppercase tracking-wide text-muted-foreground">
                <th className="px-4 py-2.5 font-semibold">Dimension</th>
                <th className="px-4 py-2.5 font-semibold">{data.companyA}</th>
                <th className="px-4 py-2.5 font-semibold">{data.companyB}</th>
              </tr>
            </thead>
            <tbody>
              {data.dimensions.map((d) => (
                <tr key={d.name} className="border-b last:border-0 align-top">
                  <th scope="row" className="px-4 py-3 text-left font-medium">{d.name}</th>
                  <td className={cn("px-4 py-3", d.winner === "A" && "bg-success/10")}>
                    {d.a} {d.winner === "A" && <Badge tone="success" className="ml-1">Edge</Badge>}
                  </td>
                  <td className={cn("px-4 py-3", d.winner === "B" && "bg-success/10")}>
                    {d.b} {d.winner === "B" && <Badge tone="success" className="ml-1">Edge</Badge>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid gap-4" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 380px), 1fr))" }}>
        {data.radar && <RadarCard data={data.radar} title="Relative strength" note="0-10 analyst estimates by the model, not measured data." />}
        {data.metrics.map((m) => (
          <MetricChart key={m.label} m={m} a={data.companyA} b={data.companyB} />
        ))}
      </div>

      <Card className="p-4">
        <h3 className="mb-2 text-sm font-semibold">Sources</h3>
        <ul className="grid gap-1 text-sm" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 320px), 1fr))" }}>
          {data.sources.map((s) => (
            <li key={s.url}>
              <a href={s.url} target="_blank" rel="noreferrer noopener" className="inline-flex max-w-full items-center gap-1 text-primary hover:underline">
                <span className="truncate">{s.title}</span>
                <ExternalLink className="size-3 shrink-0" aria-hidden />
              </a>
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}
