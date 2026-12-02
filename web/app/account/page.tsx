import type { Metadata } from "next";
import { AccountPanel } from "./AccountPanel";

export const metadata: Metadata = { title: "Account | Account Planner" };

export default function AccountPage() {
  return (
    <main className="min-h-dvh bg-background p-4 sm:p-8">
      <AccountPanel />
    </main>
  );
}
