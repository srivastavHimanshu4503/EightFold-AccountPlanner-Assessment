"use client";

import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ExternalLink } from "lucide-react";
import { useSyncExternalStore } from "react";
import type { Comparison } from "@/lib/schemas";
import { diffOf, leader, showMetric, type Metric } from "@/lib/compare";
import { RadarCard } from "./Charts";
import { Panel, cn } from "./ui";

const subscribe = () => () => undefined;
const useIsClient = () => useSyncExternalStore(subscribe, () => true, () => false);

const EDGE_PILL = "rounded-full bg-edge-bg px-2 py-0.5 text-xs font-semibold leading-4 text-edge";
const edgePill = <span className={`${EDGE_PILL} ml-2 inline-block align-middle`}>Edge</span>;
/** For wrapping sentences: the pill goes on its own line below the text, so it never lands in a different place per row. */
const edgeBelow = (
  <span className="mt-1.5 block">
    <span className={EDGE_PILL}>Edge</span>
  </span>
);

/**
 * A figure with room reserved for its Edge pill, so the numbers in a column line up whether or not a pill is shown.
 * (Text cells use the inline pill above instead: their sentences wrap.)
 */
function Fig({ text, edge }: { text: string; edge: boolean }) {
  return (
    <span className="inline-flex items-center justify-end gap-2 whitespace-nowrap">
      <span>{text}</span>
      <span className="inline-flex w-11 justify-start" aria-hidden={!edge}>
        {edge && <span className={EDGE_PILL}>Edge</span>}
      </span>
    </span>
  );
}
const deltaClass = (sign: number) => (sign > 0 ? "text-edge" : sign < 0 ? "text-danger" : "text-muted-foreground");

function MetricChart({ m, a, b }: { m: Metric; a: string; b: string }) {
  const client = useIsClient();
  const row = [{ name: m.label, [a]: m.a ?? 0, [b]: m.b ?? 0 }];
  return (
    <Panel>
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
              <Tooltip cursor={{ fill: "var(--muted)", opacity: 0.6 }} contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey={a} fill="var(--chart-1)" radius={[0, 3, 3, 0]} label={{ position: "right", fontSize: 11, fill: "var(--muted-foreground)" }} />
              <Bar dataKey={b} fill="var(--chart-4)" radius={[0, 3, 3, 0]} label={{ position: "right", fontSize: 11, fill: "var(--muted-foreground)" }} />
            </BarChart>
          </ResponsiveContainer>
        )}
      </div>
    </Panel>
  );
}

const th = "px-3 py-2.5 text-xs font-semibold text-[#475569]";
/** The figure cells reserve room for an Edge pill (w-11 + gap-2), so their headers reserve it too and stay aligned. */
const thFig = `${th} text-right pr-[calc(0.75rem+2.75rem+0.5rem)]`;

export function CompareView({ data }: { data: Comparison }) {
  const A = data.companyA;
  const B = data.companyB;
  const metrics = data.metrics;

  return (
    <div className="space-y-6">
      <div className="space-y-3">
        <h2 className="text-lg font-bold tracking-[-0.01em]">
          {A} vs {B}
        </h2>
        <p className="max-w-[75ch] text-sm leading-[1.6] text-ink-2">{data.summary}</p>
      </div>

      <div className="rounded-r-lg border-l-4 border-primary bg-accent p-4 text-sm leading-[1.6] text-foreground">
        <p className="max-w-[75ch]">
          <strong className="font-semibold">Recommendation:</strong> {data.recommendation}
        </p>
      </div>

      {metrics.length > 0 && (
        <section aria-labelledby="cmp-metrics" className="space-y-2">
          <h3 id="cmp-metrics" className="text-sm font-semibold">
            Key metrics
          </h3>
          {/* ≥640px: a table. Below that: one stacked block per metric, so nothing scrolls sideways. */}
          <div className="hidden overflow-x-auto rounded-lg border @2xl:block">
            <table className="w-full text-[13.5px] leading-normal">
              <thead>
                <tr className="border-b bg-muted text-left">
                  <th scope="col" className={th}>
                    Metric
                  </th>
                  <th scope="col" className={thFig}>
                    {A}
                  </th>
                  <th scope="col" className={thFig}>
                    {B}
                  </th>
                  <th scope="col" className={cn(th, "text-right")}>
                    Diff
                  </th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((m) => {
                  const lead = leader(m);
                  const d = diffOf(m);
                  return (
                    <tr key={m.label} className="border-b last:border-0">
                      <th scope="row" className="whitespace-nowrap px-3 py-2.5 text-left font-medium text-foreground">
                        {m.label}
                      </th>
                      <td className="px-3 py-2.5 text-right tabular-nums">
                        <Fig text={showMetric(m.a, m.unit)} edge={lead === "A"} />
                      </td>
                      <td className="px-3 py-2.5 text-right tabular-nums">
                        <Fig text={showMetric(m.b, m.unit)} edge={lead === "B"} />
                      </td>
                      <td className={cn("whitespace-nowrap px-3 py-2.5 text-right tabular-nums", d ? deltaClass(d.sign) : "text-muted-foreground")}>{d ? d.text : "n/a"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <ul className="space-y-2 @2xl:hidden">
            {metrics.map((m) => {
              const lead = leader(m);
              const d = diffOf(m);
              return (
                <li key={m.label} className="rounded-lg border p-3 text-[13.5px]">
                  <p className="font-medium">{m.label}</p>
                  <dl className="mt-1.5 space-y-1 tabular-nums">
                    <div className="flex justify-between gap-3">
                      <dt className="text-muted-foreground">{A}</dt>
                      <dd>
                        {showMetric(m.a, m.unit)}
                        {lead === "A" && edgePill}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-3">
                      <dt className="text-muted-foreground">{B}</dt>
                      <dd>
                        {showMetric(m.b, m.unit)}
                        {lead === "B" && edgePill}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-3">
                      <dt className="text-muted-foreground">Diff</dt>
                      <dd className={d ? deltaClass(d.sign) : "text-muted-foreground"}>{d ? d.text : "n/a"}</dd>
                    </div>
                  </dl>
                </li>
              );
            })}
          </ul>
        </section>
      )}

      <section aria-labelledby="cmp-dims" className="space-y-2">
        <h3 id="cmp-dims" className="text-sm font-semibold">
          How they compare
        </h3>
        <div className="hidden overflow-x-auto rounded-lg border @2xl:block">
          <table className="w-full table-fixed text-[13.5px] leading-normal">
            <colgroup>
              <col className="w-[24%]" />
              <col />
              <col />
            </colgroup>
            <thead>
              <tr className="border-b bg-muted text-left">
                <th scope="col" className={th}>
                  Dimension
                </th>
                <th scope="col" className={th}>
                  {A}
                </th>
                <th scope="col" className={th}>
                  {B}
                </th>
              </tr>
            </thead>
            <tbody>
              {data.dimensions.map((d) => (
                <tr key={d.name} className="border-b align-top last:border-0">
                  <th scope="row" className="px-3 py-3 text-left font-medium text-foreground">
                    {d.name}
                  </th>
                  <td className="px-3 py-3 text-ink-2">
                    {d.a}
                    {d.winner === "A" && edgeBelow}
                  </td>
                  <td className="px-3 py-3 text-ink-2">
                    {d.b}
                    {d.winner === "B" && edgeBelow}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <ul className="space-y-2 @2xl:hidden">
          {data.dimensions.map((d) => (
            <li key={d.name} className="rounded-lg border p-3 text-[13.5px]">
              <p className="font-medium">{d.name}</p>
              <p className="mt-1.5 text-ink-2">
                <span className="font-medium text-foreground">{A}:</span> {d.a}
                {d.winner === "A" && edgePill}
              </p>
              <p className="mt-1.5 text-ink-2">
                <span className="font-medium text-foreground">{B}:</span> {d.b}
                {d.winner === "B" && edgePill}
              </p>
            </li>
          ))}
        </ul>
      </section>

      {(data.radar || metrics.length > 0) && (
        <div className="grid gap-x-6 gap-y-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))" }}>
          {data.radar && <RadarCard data={data.radar} title="Relative strength" note="0-10 analyst estimates by the model, not measured data." />}
          {metrics.map((m) => (
            <MetricChart key={m.label} m={m} a={A} b={B} />
          ))}
        </div>
      )}

      <Panel>
        <h3 className="mb-2 text-sm font-semibold">Sources</h3>
        <ul className="grid gap-x-6 gap-y-1 text-sm" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 320px), 1fr))" }}>
          {data.sources.map((s) => (
            <li key={s.url} className="min-w-0">
              {/^https?:\/\//i.test(s.url) ? (
                <a href={s.url} target="_blank" rel="noreferrer noopener" className="inline-flex max-w-full items-center gap-1 text-primary hover:underline">
                  <span className="truncate">{s.title}</span>
                  <ExternalLink className="size-3 shrink-0" aria-hidden />
                </a>
              ) : (
                <span className="truncate">{s.title}</span>
              )}
            </li>
          ))}
        </ul>
      </Panel>
    </div>
  );
}
