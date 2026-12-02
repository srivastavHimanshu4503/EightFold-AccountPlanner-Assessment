import type { Metadata } from "next";
import { ProfileForm } from "./ProfileForm";

export const metadata: Metadata = { title: "What you sell | Account Planner" };

export default function ProfilePage() {
  return (
    <main className="min-h-dvh bg-background p-4 sm:p-8">
      <ProfileForm />
    </main>
  );
}
