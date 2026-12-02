import type { Metadata } from "next";
import { UsersAdmin } from "./UsersAdmin";

export const metadata: Metadata = { title: "Users | Account Planner" };

export default function UsersPage() {
  return (
    <main className="min-h-dvh bg-background p-4 sm:p-8">
      <UsersAdmin />
    </main>
  );
}
