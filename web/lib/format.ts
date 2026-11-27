/** Small formatting helpers with no dependencies, safe to import anywhere. */

export function formatMoney(n: number | undefined, currency = "USD"): string {
  if (n === undefined) return "n/a";
  const abs = Math.abs(n);
  const unit = abs >= 1e12 ? [1e12, "T"] : abs >= 1e9 ? [1e9, "B"] : abs >= 1e6 ? [1e6, "M"] : [1, ""];
  const sym = currency === "USD" ? "$" : `${currency} `;
  return `${n < 0 ? "-" : ""}${sym}${(abs / (unit[0] as number)).toFixed(unit[1] ? 2 : 0)}${unit[1]}`;
}
