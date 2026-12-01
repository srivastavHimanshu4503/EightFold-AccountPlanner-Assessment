"use client";

import Link from "next/link";
import { LogOut, UserRound } from "lucide-react";
import { signOut, type Me } from "@/lib/client/auth";
import { Popover } from "./Popover";

/** Who is using the app. A guest is offered sign-in; a signed-in user gets their account, administration, and sign-out. */
export function AccountMenu({ me }: { me: Me | null }) {
  const user = me?.user ?? null;
  return (
    <Popover
      up
      align="start"
      title={user ? `Account: ${user.email}` : "Guest. Sign in or create an account"}
      panelClassName="w-64"
      icon={<UserRound className="size-4.5" aria-hidden />}
      triggerClassName="relative grid size-9 place-items-center rounded-lg text-sidebar-muted transition-colors hover:bg-sidebar-active hover:text-sidebar-text"
    >
      {({ close }) => (
        <div className="space-y-1 p-1 text-sm">
          {user ? (
            <>
              <div className="px-2 py-1.5">
                <p className="truncate font-medium" title={user.email}>
                  {user.email}
                </p>
                <p className="text-xs text-muted-foreground">{user.role === "admin" ? "Administrator" : "Member"}</p>
              </div>
              <Link href="/profile" className="block rounded-md px-2 py-2 hover:bg-muted" onClick={close}>
                What you sell
              </Link>
              <Link href="/account" className="block rounded-md px-2 py-2 hover:bg-muted" onClick={close}>
                Account settings
              </Link>
              {user.role === "admin" && (
                <Link href="/admin/users" className="block rounded-md px-2 py-2 hover:bg-muted" onClick={close}>
                  Manage users
                </Link>
              )}
              <button type="button" onClick={() => void signOut(!!me?.requireAccount)} className="flex w-full items-center gap-2 rounded-md px-2 py-2 text-left hover:bg-muted">
                <LogOut className="size-4 text-muted-foreground" aria-hidden /> Sign out
              </button>
            </>
          ) : (
            <>
              <div className="px-2 py-1.5">
                <p className="font-medium">Guest</p>
                <p className="text-xs leading-snug text-muted-foreground">Your plans stay in this browser. An account keeps them, and works on any device.</p>
              </div>
              <Link href="/profile" className="block rounded-md px-2 py-2 hover:bg-muted" onClick={close}>
                What you sell
              </Link>
              <Link href="/signin" className="block rounded-md px-2 py-2 font-medium text-primary hover:bg-muted" onClick={close}>
                Sign in
              </Link>
              {me?.registrationOpen !== false && (
                <Link href="/signin?mode=signup" className="block rounded-md px-2 py-2 hover:bg-muted" onClick={close}>
                  Create account
                </Link>
              )}
            </>
          )}
        </div>
      )}
    </Popover>
  );
}