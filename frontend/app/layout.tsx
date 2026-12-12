import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "ReplayLens AI — Agent Trace Recorder",
  description:
    "Black-box recorder for AI agents: replay traces, judge groundedness against retrieved evidence, and turn failures into regression tests.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
