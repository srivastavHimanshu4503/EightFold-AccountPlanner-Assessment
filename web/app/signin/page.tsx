import { Suspense } from "react";
import type { Metadata } from "next";
import { SignInForm } from "./SignInForm";

export const metadata: Metadata = { title: "Sign in | Account Planner" };

export default function SignInPage() {
  return (
    <main className="grid min-h-dvh place-items-center bg-background p-4">
      <Suspense fallback={null}>
        <SignInForm />
      </Suspense>
    </main>
  );
}
